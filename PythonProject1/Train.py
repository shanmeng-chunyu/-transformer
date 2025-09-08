import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from bleu import compute_bleu
import math
import spacy
from collections import Counter
import argparse  # 导入 argparse 库
import os  # 导入 os 库，用于处理路径

from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from Transformer import Transformer

# 定义特殊标记的索引和符号
UNK_IDX, PAD_IDX, SOS_IDX, EOS_IDX = 0, 1, 2, 3
special_symbols = ['<unk>', '<pad>', '<sos>', '<eos>']

# 全局加载Spacy模型，避免在类中重复加载
# 用户可以通过命令行参数指定语言模型
spacy_de = None
spacy_en = None


def load_spacy_models(de_model, en_model):
    global spacy_de, spacy_en
    try:
        spacy_de = spacy.load(de_model)
        spacy_en = spacy.load(en_model)
    except IOError:
        print(f"Spacy模型 '{de_model}' 或 '{en_model}' 未找到。")
        print("请运行: python -m spacy download de_core_news_sm")
        print("和: python -m spacy download en_core_web_sm")
        exit()


def tokenize_de(text):
    return [tok.text for tok in spacy_de.tokenizer(text)]


def tokenize_en(text):
    return [tok.text for tok in spacy_en.tokenizer(text)]


class Vocab:
    def __init__(self, tokenizer, filepath, min_freq, specials):
        self.tokenizer = tokenizer
        self.min_freq = min_freq
        self.specials = specials
        self.word2idx = {word: i for i, word in enumerate(specials)}
        self.idx2word = {i: word for i, word in enumerate(specials)}
        self.build_vocab(filepath)

    def build_vocab(self, filepath):
        counter = Counter()
        with open(filepath, 'r', encoding='utf-8') as f:
            for string_ in f:
                counter.update(self.tokenizer(string_))

        for word, freq in counter.items():
            if freq >= self.min_freq:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word
        self.unk_idx = self.word2idx['<unk>']

    def __len__(self):
        return len(self.word2idx)

    def __getitem__(self, token):
        return self.word2idx.get(token, self.unk_idx)


class Multi30kDataset(Dataset):
    def __init__(self, src_filepath, tgt_filepath, src_vocab, tgt_vocab, src_tokenizer, tgt_tokenizer):
        self.src_filepath = src_filepath
        self.tgt_filepath = tgt_filepath
        self.src_vocab = src_vocab
        self.tgt_vocab = tgt_vocab
        self.src_tokenizer = src_tokenizer
        self.tgt_tokenizer = tgt_tokenizer

        with open(src_filepath, 'r', encoding='utf-8') as f:
            self.src_data = f.readlines()
        with open(tgt_filepath, 'r', encoding='utf-8') as f:
            self.tgt_data = f.readlines()

    def __len__(self):
        return len(self.src_data)

    def __getitem__(self, idx):
        src_text = self.src_data[idx].strip()
        tgt_text = self.tgt_data[idx].strip()
        src_tensor = torch.tensor([self.src_vocab[token] for token in self.src_tokenizer(src_text)], dtype=torch.long)
        tgt_tensor = torch.tensor([self.tgt_vocab[token] for token in self.tgt_tokenizer(tgt_text)], dtype=torch.long)
        src_tensor = torch.cat((torch.tensor([SOS_IDX]), src_tensor, torch.tensor([EOS_IDX])))
        tgt_tensor = torch.cat((torch.tensor([SOS_IDX]), tgt_tensor, torch.tensor([EOS_IDX])))
        return src_tensor, tgt_tensor


def collate_fn(batch):
    src_batch, tgt_batch = [], []
    for src_sample, tgt_sample in batch:
        src_batch.append(src_sample)
        tgt_batch.append(tgt_sample)

    src_batch = pad_sequence(src_batch, padding_value=PAD_IDX, batch_first=True)
    tgt_batch = pad_sequence(tgt_batch, padding_value=PAD_IDX, batch_first=True)
    return src_batch, tgt_batch


def get_transformer_schedule(optimizer: torch.optim.Optimizer, d_model: int, warmup_steps: int):
    def lr_lambda(current_step: int):
        step_num = current_step + 1
        arg1 = step_num ** -0.5
        arg2 = step_num * (warmup_steps ** -1.5)
        return d_model ** -0.5 * min(arg1, arg2)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def generate_translation(model, src, src_vocab, tgt_vocab, device, max_len=50):
    model.eval()
    src = src.unsqueeze(0).to(device)
    src_mask = (src != PAD_IDX).unsqueeze(1).unsqueeze(2)
    with torch.no_grad():
        memory = model.encode(src, src_mask)
    ys = torch.ones(1, 1).fill_(SOS_IDX).type(torch.long).to(device)
    for i in range(max_len - 1):
        with torch.no_grad():
            tgt_mask = (ys != PAD_IDX).unsqueeze(1).unsqueeze(2)
            seq_len = ys.size(1)
            no_peak_mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).bool()
            tgt_mask = tgt_mask & no_peak_mask
            output = model.decode(ys, memory, tgt_mask, src_mask)
            prob = model.linear(output[:, -1])
        _, next_word = torch.max(prob, dim=1)
        next_word = next_word.item()
        ys = torch.cat([ys, torch.ones(1, 1).type_as(src.data).fill_(next_word)], dim=1)
        if next_word == EOS_IDX:
            break
    translated_tokens = [tgt_vocab.idx2word[i] for i in ys.squeeze().tolist()[1:] if i != EOS_IDX]
    return translated_tokens


def initialize_weights(m):
    if hasattr(m, 'weight') and m.weight.dim() > 1:
        nn.init.xavier_uniform_(m.weight.data)


def train_epoch(model, dataloader, criterion, optimizer, lr_scheduler, device, grad_clip):
    model.train()
    total_loss = 0
    for src, tgt in dataloader:
        src = src.to(device)
        tgt = tgt.to(device)
        optimizer.zero_grad()
        tgt_input = tgt[:, :-1]
        tgt_output = tgt[:, 1:]
        src_mask = (src != PAD_IDX).unsqueeze(1).unsqueeze(2)
        tgt_mask = (tgt_input != PAD_IDX).unsqueeze(1).unsqueeze(2)
        seq_len = tgt_input.size(1)
        no_peak_mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).bool()
        tgt_mask = tgt_mask & no_peak_mask
        output = model(src, tgt_input, src_mask, tgt_mask)
        loss = criterion(output.view(-1, output.shape[-1]), tgt_output.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        lr_scheduler.step()
        total_loss += loss.item()
    return total_loss / len(dataloader)


def evaluate(model, dataloader, criterion, src_vocab, tgt_vocab, device):
    model.eval()
    total_loss = 0
    pred_corpus = []
    ref_corpus = []
    with torch.no_grad():
        for src, tgt in dataloader:
            src, tgt = src.to(device), tgt.to(device)
            tgt_input = tgt[:, :-1]
            tgt_output = tgt[:, 1:]
            src_mask = (src != PAD_IDX).unsqueeze(1).unsqueeze(2)
            tgt_mask = (tgt_input != PAD_IDX).unsqueeze(1).unsqueeze(2)
            seq_len = tgt_input.size(1)
            no_peak_mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).bool()
            tgt_mask = tgt_mask & no_peak_mask
            output = model(src, tgt_input, src_mask, tgt_mask)
            loss = criterion(output.reshape(-1, output.shape[-1]), tgt_output.reshape(-1))
            total_loss += loss.item()

            for j in range(src.shape[0]):
                src_sent = src[j]
                tgt_sent = tgt[j]
                translation = generate_translation(model, src_sent, src_vocab, tgt_vocab, device)
                pred_corpus.append(translation)
                reference = [tgt_vocab.idx2word[tok.item()] for tok in tgt_sent if
                             tok.item() not in (SOS_IDX, EOS_IDX, PAD_IDX)]
                ref_corpus.append([reference])
    bleu = compute_bleu(ref_corpus, pred_corpus, max_order=4, smooth=True)
    return total_loss / len(dataloader), bleu


def main(args):
    # 加载Spacy模型
    load_spacy_models(args.spacy_de, args.spacy_en)

    # 数据文件路径
    train_src_filepath = os.path.join(args.data_dir, 'train.de')
    train_tgt_filepath = os.path.join(args.data_dir, 'train.en')
    valid_src_filepath = os.path.join(args.data_dir, 'val.de')
    valid_tgt_filepath = os.path.join(args.data_dir, 'val.en')

    # 构建词汇表
    print("构建词汇表中...")
    vocab_src = Vocab(tokenize_de, train_src_filepath, min_freq=args.min_freq, specials=special_symbols)
    vocab_tgt = Vocab(tokenize_en, train_tgt_filepath, min_freq=args.min_freq, specials=special_symbols)
    print("词汇表构建完成！")

    # 创建数据集和DataLoader
    train_dataset = Multi30kDataset(train_src_filepath, train_tgt_filepath, vocab_src, vocab_tgt, tokenize_de,
                                    tokenize_en)
    valid_dataset = Multi30kDataset(valid_src_filepath, valid_tgt_filepath, vocab_src, vocab_tgt, tokenize_de,
                                    tokenize_en)
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    valid_dataloader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    # 模型参数
    SRC_VOCAB_SIZE = len(vocab_src)
    TGT_VOCAB_SIZE = len(vocab_tgt)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    model = Transformer(SRC_VOCAB_SIZE, TGT_VOCAB_SIZE, args.d_model, args.n_heads,
                        args.num_encoder_layers, args.num_decoder_layers, args.d_ff,
                        args.dropout).to(device)
    model.apply(initialize_weights)

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX, label_smoothing=args.label_smoothing).to(device)
    optimizer = optim.Adam(model.parameters(), lr=1, betas=(0.9, 0.98), eps=1e-9, weight_decay=args.weight_decay)
    lr_scheduler = get_transformer_schedule(optimizer, d_model=args.d_model, warmup_steps=args.warmup_steps)

    best_bleu_score = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss = train_epoch(model, train_dataloader, criterion, optimizer, lr_scheduler, device, args.grad_clip)
        valid_loss, valid_bleu = evaluate(model, valid_dataloader, criterion, vocab_src, vocab_tgt, device)

        print(
            f"Epoch: {epoch:02}, Train Loss: {train_loss:.4f}, Valid Loss: {valid_loss:.4f}, Valid BLEU: {valid_bleu:.2f}"
        )

        if valid_bleu > best_bleu_score:
            best_bleu_score = valid_bleu
            torch.save(model.state_dict(), args.save_path)
            print(f"模型已保存至 {args.save_path}！发现了新的最佳BLEU分数。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Transformer for Multi30k')

    # 数据和模型路径参数
    parser.add_argument('--data_dir', type=str, default='data', help='存放数据的目录')
    parser.add_argument('--save_path', type=str, default='transformer_multi30k.pt', help='模型保存路径')
    parser.add_argument('--spacy_de', type=str, default='de_core_news_sm', help='Spacy德语模型')
    parser.add_argument('--spacy_en', type=str, default='en_core_web_sm', help='Spacy英语模型')

    # 训练超参数
    parser.add_argument('--epochs', type=int, default=80, help='训练轮次')
    parser.add_argument('--batch_size', type=int, default=128, help='批量大小')
    parser.add_argument('--min_freq', type=int, default=1, help='构建词汇表的最小词频')
    parser.add_argument('--lr', type=float, default=1.0, help='初始学习率 (由scheduler管理)')
    parser.add_argument('--warmup_steps', type=int, default=2000, help='学习率预热步数')
    parser.add_argument('--label_smoothing', type=float, default=0.1, help='标签平滑')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='Adam优化器权重衰减')
    parser.add_argument('--grad_clip', type=float, default=1.0, help='梯度裁剪')

    # 模型结构参数
    parser.add_argument('--d_model', type=int, default=512, help='模型维度')
    parser.add_argument('--n_heads', type=int, default=8, help='多头注意力头数')
    parser.add_argument('--num_encoder_layers', type=int, default=6, help='编码器层数')
    parser.add_argument('--num_decoder_layers', type=int, default=6, help='解码器层数')
    parser.add_argument('--d_ff', type=int, default=2048, help='前馈网络隐藏层维度')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout概率')

    args = parser.parse_args()
    main(args)