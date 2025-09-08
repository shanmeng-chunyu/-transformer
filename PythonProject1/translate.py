import torch
import torch.nn as nn
import spacy
from collections import Counter

# =====================================================================================
# 重要：请确保以下文件与此脚本在同一目录下
# 1. Transformer.py (您提供的 Transformer 类定义)
# 2. Encoder.py (您的 Encoder 层定义)
# 3. Decoder.py (您的 Decoder 层定义)
# 4. PositionEncoder.py (您的 PositionEncoder 定义)
# =====================================================================================
from Transformer import Transformer

# =====================================================================================
# 1. 从你的训练脚本中复用必要的组件
# =====================================================================================

# 加载spacy模型
spacy_de = spacy.load('de_core_news_sm')
spacy_en = spacy.load('en_core_web_sm')


def tokenize_de(text):
    return [tok.text for tok in spacy_de.tokenizer(text)]


def tokenize_en(text):
    return [tok.text for tok in spacy_en.tokenizer(text)]


# 定义特殊标记的索引和符号
UNK_IDX, PAD_IDX, SOS_IDX, EOS_IDX = 0, 1, 2, 3
special_symbols = ['<unk>', '<pad>', '<sos>', '<eos>']


# 重新定义Vocab类 (加载词汇表时需要)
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


# =====================================================================================
# 2. 定义翻译函数 (已根据您的 Transformer 类进行修改)
# =====================================================================================

def translate_sentence(model, sentence, src_vocab, tgt_vocab, src_tokenizer, device, max_len=50):
    # 将模型设置为评估模式
    model.eval()

    # 对源句子进行分词
    tokens = [tok.lower() for tok in src_tokenizer(sentence)]

    # 添加 <sos> 和 <eos> 标记
    tokens = [special_symbols[SOS_IDX]] + tokens + [special_symbols[EOS_IDX]]

    # 将词元转换为索引
    src_indices = [src_vocab[token] for token in tokens]

    # 转换为张量并添加批次维度
    src_tensor = torch.LongTensor(src_indices).unsqueeze(0).to(device)

    # 创建源语言的掩码 (与您的训练代码逻辑保持一致)
    src_mask = (src_tensor != PAD_IDX).unsqueeze(1).unsqueeze(2)

    # 【修改点 1】: 调用 model.encode 方法，而不是 model.encoder
    with torch.no_grad():
        encoder_outputs = model.encode(src_tensor, src_mask)

    # 解码器的初始输入是 <sos> 标记
    tgt_indices = [SOS_IDX]

    for i in range(max_len):
        # 将当前的目标序列转换为张量
        tgt_tensor = torch.LongTensor(tgt_indices).unsqueeze(0).to(device)

        # 创建目标语言的掩码 (与您的训练代码逻辑保持一致)
        tgt_pad_mask = (tgt_tensor != PAD_IDX).unsqueeze(1).unsqueeze(2)
        seq_len = tgt_tensor.size(1)
        no_peak_mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).bool()
        tgt_mask = tgt_pad_mask & no_peak_mask

        # 【修改点 2】: 分别调用 model.decode 和 model.linear
        with torch.no_grad():
            decoder_output = model.decode(tgt_tensor, encoder_outputs, tgt_mask, src_mask)
            output = model.linear(decoder_output)

        # 获取对最后一个词元的预测结果
        pred_token = output.argmax(2)[:, -1].item()

        # 将预测的词元添加到目标序列中
        tgt_indices.append(pred_token)

        # 如果预测到句子结束符，则停止循环
        if pred_token == EOS_IDX:
            break

    # 将目标序列的索引转换回词元
    tgt_tokens = [tgt_vocab.idx2word[i] for i in tgt_indices]

    # 返回翻译后的句子 (去掉 <sos>)
    return ' '.join(tgt_tokens[1:])


# =====================================================================================
# 3. 主执行模块
# =====================================================================================

if __name__ == "__main__":
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用的设备: {device}")

    # 用于构建词汇表的数据路径
    train_src_filepath = 'data/train.de'
    train_tgt_filepath = 'data/train.en'

    # 从与训练时相同的数据构建词汇表
    vocab_src = Vocab(tokenize_de, train_src_filepath, min_freq=2, specials=special_symbols)
    vocab_tgt = Vocab(tokenize_en, train_tgt_filepath, min_freq=2, specials=special_symbols)
    print("词汇表加载成功！")

    # --- 超参数 ---
    # 重要提示: 这些参数必须与您保存的模型训练时的参数完全一致
    SRC_VOCAB_SIZE = len(vocab_src)
    TGT_VOCAB_SIZE = len(vocab_tgt)
    D_MODEL = 512
    N_HEADS = 8
    NUM_ENCODER_LAYERS = 6
    NUM_DECODER_LAYERS = 6
    D_FF = 2048
    DROPOUT = 0.1

    # 实例化您的 Transformer 模型
    # 注意参数名称与您 Transformer 类的 __init__ 方法保持一致
    model = Transformer(
        src_size=SRC_VOCAB_SIZE,
        tgt_size=TGT_VOCAB_SIZE,
        d_model=D_MODEL,
        n_heads=N_HEADS,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        num_decoder_layers=NUM_DECODER_LAYERS,
        d_ff=D_FF,
        dropout=DROPOUT
    ).to(device)

    # 加载已保存的模型权重
    try:
        model.load_state_dict(torch.load('transformer_multi30k.pt', map_location=device))
        print("模型权重加载成功！")
    except FileNotFoundError:
        print("错误: 未找到模型文件 'transformer_multi30k.pt'。请确保它在正确的目录下。")
        exit()

    # --- 翻译一个句子 ---
    german_sentence = "Schön, Sie kennenzulernen"

    # 获取翻译结果
    translated_sentence = translate_sentence(model, german_sentence, vocab_src, vocab_tgt, tokenize_de, device)

    # 打印结果
    print("\n" + "=" * 50)
    print(f"源语言 (de): {german_sentence}")
    print(f"翻译结果 (en): {translated_sentence}")
    print("=" * 50)