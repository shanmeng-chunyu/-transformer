import torch
import torch.nn.functional as F
import spacy
import random

# =====================================================================================
# 重要：确保以下文件与此脚本在同一目录下
# Transformer.py, Encoder.py, Decoder.py, PositionEncoder.py
# =====================================================================================
from Transformer import Transformer
# 复用 translate.py 中的 Vocab 类和分词器等组件
# 假设您的 translate.py 文件存在且包含这些定义
from translate import Vocab, tokenize_de, tokenize_en, special_symbols, SOS_IDX, EOS_IDX, PAD_IDX


# =====================================================================================
# 核心翻译函数 (改进为带有 n-gram 阻断的束搜索)
# =====================================================================================
def translate_sentence_beam_search(model, sentence, src_vocab, tgt_vocab, src_tokenizer, device, max_len=50,
                                   beam_size=5):
    model.eval()

    # --- 1. 准备输入 ---
    if isinstance(sentence, str):
        tokens = [tok.lower() for tok in src_tokenizer(sentence)]
    else:
        tokens = [tok.lower() for tok in sentence]

    tokens = [special_symbols[SOS_IDX]] + tokens + [special_symbols[EOS_IDX]]
    src_indices = [src_vocab[token] for token in tokens]
    src_tensor = torch.LongTensor(src_indices).unsqueeze(0).to(device)
    src_mask = (src_tensor != PAD_IDX).unsqueeze(1).unsqueeze(2)

    # --- 2. 编码源句 ---
    with torch.no_grad():
        encoder_outputs = model.encode(src_tensor, src_mask)

    # --- 3. 初始化束 ---
    beams = [(torch.LongTensor([SOS_IDX]).unsqueeze(0).to(device), 0.0)]

    # --- 4. 逐步解码 ---
    for i in range(max_len):
        # 如果所有 beam 都已结束，则提前停止
        if all([b[0][0, -1].item() == EOS_IDX for b in beams]):
            break

        new_beams = []
        for seq, score in beams:
            # 对于已经完成的序列，直接保留
            if seq[0, -1].item() == EOS_IDX:
                new_beams.append((seq, score))
                continue

            # --- 解码并获取下一个词的概率 ---
            tgt_tensor = seq
            tgt_pad_mask = (tgt_tensor != PAD_IDX).unsqueeze(1).unsqueeze(2)
            seq_len = tgt_tensor.size(1)
            no_peak_mask = torch.tril(torch.ones(seq_len, seq_len, device=device)).bool()
            tgt_mask = tgt_pad_mask & no_peak_mask

            with torch.no_grad():
                decoder_output = model.decode(tgt_tensor, encoder_outputs, tgt_mask, src_mask)
                output = model.linear(decoder_output)

            log_probs = F.log_softmax(output[:, -1], dim=-1)

            # =================== 新增：n-gram 阻断 ===================
            if seq.size(1) >= 3:  # 至少有3个词才能构成trigram
                # 获取当前序列的最后一个二元组 (bigram)
                last_two_tokens = tuple(seq[0, -2:].tolist())
                # 遍历所有已经生成的三元组 (trigram)
                trigrams = set(tuple(seq[0, j:j + 3].tolist()) for j in range(seq.size(1) - 2))
                # 遍历词汇表，如果某个词会构成重复的trigram，则将其概率设为负无穷
                for trigram in trigrams:
                    if (trigram[0], trigram[1]) == last_two_tokens:
                        log_probs[0, trigram[2]] = -float('Inf')
            # ========================================================

            top_log_probs, top_indices = torch.topk(log_probs, beam_size, dim=1)

            for j in range(beam_size):
                next_token_idx = top_indices[0, j].item()
                token_log_prob = top_log_probs[0, j].item()

                new_seq = torch.cat([seq, torch.LongTensor([[next_token_idx]]).to(device)], dim=1)
                new_score = score + token_log_prob
                new_beams.append((new_seq, new_score))

        # --- 剪枝 ---
        beams = sorted(new_beams, key=lambda x: x[1], reverse=True)[:beam_size]

    # --- 5. 选择最优结果 ---
    best_beam = sorted(beams, key=lambda x: x[1] / len(x[0].squeeze()), reverse=True)[0]
    best_seq = best_beam[0].squeeze()

    tgt_tokens = [tgt_vocab.idx2word[i.item()] for i in best_seq]
    return " ".join([tok for tok in tgt_tokens if tok not in (special_symbols[SOS_IDX], special_symbols[EOS_IDX])])

# =====================================================================================
# 直观效果展示函数 (调用新的翻译函数)
# =====================================================================================
def show_random_examples(model, src_filepath, tgt_filepath, src_vocab, tgt_vocab, src_tokenizer, device,
                         num_examples=5, beam_size=5):  # 新增 beam_size 参数
    # 读取测试数据
    with open(src_filepath, 'r', encoding='utf-8') as f:
        src_data = f.readlines()
    with open(tgt_filepath, 'r', encoding='utf-8') as f:
        tgt_data = f.readlines()

    if len(src_data) != len(tgt_data):
        print("错误：源文件和目标文件行数不匹配！")
        return

    random_indices = random.sample(range(len(src_data)), num_examples)

    print("\n" + "=" * 80)
    print(f"开始随机展示 {num_examples} 个翻译样本 (Beam Size = {beam_size})...")
    print("=" * 80)

    for i, index in enumerate(random_indices):
        src_sentence = src_data[index].strip()
        ref_sentence = tgt_data[index].strip()

        # 使用束搜索进行翻译
        model_translation = translate_sentence_beam_search(
            model, src_sentence, src_vocab, tgt_vocab, src_tokenizer, device, beam_size=beam_size
        )

        print(f"\n---【样本 {i + 1}】---")
        print(f"源句 (德语):\t{src_sentence}")
        print(f"参考译文 (英语):\t{ref_sentence}")
        print(f"\033[92m模型译文 (英语):\t{model_translation}\033[0m")

    print("\n" + "=" * 80)
    print("展示完毕。")
    print("=" * 80)


if __name__ == "__main__":
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用的设备: {device}")

    # --- 1. 加载词汇表 (必须和训练时一致) ---
    train_src_filepath = 'data/train.de'
    train_tgt_filepath = 'data/train.en'
    vocab_src = Vocab(tokenize_de, train_src_filepath, min_freq=1, specials=special_symbols)
    vocab_tgt = Vocab(tokenize_en, train_tgt_filepath, min_freq=1, specials=special_symbols)
    print("词汇表加载成功！")

    # --- 2. 加载模型 (超参数必须和训练时一致) ---
    SRC_VOCAB_SIZE = len(vocab_src)
    TGT_VOCAB_SIZE = len(vocab_tgt)
    D_MODEL = 512
    N_HEADS = 8
    NUM_ENCODER_LAYERS = 6
    NUM_DECODER_LAYERS = 6
    D_FF = 2048
    DROPOUT = 0.1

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

    model.load_state_dict(torch.load('transformer_multi30k.pt', map_location=device))
    print("模型权重加载成功！")

    # --- 3. 执行直观效果展示 ---
    test_src_filepath = 'data/test_2016_flickr.de'
    test_tgt_filepath = 'data/test_2016_flickr.en'

    # 调用新函数，随机展示5个例子
    show_random_examples(
        model,
        test_src_filepath,
        test_tgt_filepath,
        vocab_src,
        vocab_tgt,
        tokenize_de,
        device,
        num_examples=5,
        beam_size=5  # 在这里可以调整 beam_size
    )