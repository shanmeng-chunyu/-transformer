import math
from collections import Counter


def get_ngrams(segment, max_order):
    """从一个句子中提取所有 n-grams"""
    ngram_counts = Counter()
    for order in range(1, max_order + 1):
        for i in range(len(segment) - order + 1):
            ngram = tuple(segment[i:i + order])
            ngram_counts[ngram] += 1
    return ngram_counts


def compute_bleu(reference_corpus, translation_corpus, max_order=4, smooth=False):
    """
    计算BLEU分数
    :param reference_corpus: 参考译文语料库 (list of lists of lists of strings)
    :param translation_corpus: 模型译文语料库 (list of lists of strings)
    :param max_order: 最大的 n-gram a
    :param smooth: 是否平滑
    :return: BLEU 分数
    """
    matches_by_order = [0] * max_order
    possible_matches_by_order = [0] * max_order
    translation_length = 0
    reference_length = 0

    # 遍历每个句子
    for (references, translation) in zip(reference_corpus, translation_corpus):
        translation_length += len(translation)

        # 计算参考译文长度
        ref_lengths = [len(r) for r in references]
        closest_ref_len = min(ref_lengths, key=lambda ref_len: (abs(ref_len - len(translation)), ref_len))
        reference_length += closest_ref_len

        # 计算 n-gram 匹配
        translation_ngrams = get_ngrams(translation, max_order)
        reference_ngrams = Counter()

        for ref in references:
            reference_ngrams.update(get_ngrams(ref, max_order))

        for ngram, count in translation_ngrams.items():
            matches_by_order[len(ngram) - 1] += min(count, reference_ngrams[ngram])

        for order in range(1, max_order + 1):
            possible_matches = len(translation) - order + 1
            if possible_matches > 0:
                possible_matches_by_order[order - 1] += possible_matches

    # 计算精度
    precisions = [0] * max_order
    for i in range(max_order):
        if smooth:
            precisions[i] = (matches_by_order[i] + 1.) / (possible_matches_by_order[i] + 1.)
        else:
            if possible_matches_by_order[i] > 0:
                precisions[i] = matches_by_order[i] / possible_matches_by_order[i]
            else:
                precisions[i] = 0.0

    # 计算 brevity penalty (BP)
    if translation_length > reference_length:
        bp = 1.0
    else:
        bp = math.exp(1 - reference_length / translation_length) if translation_length > 0 else 0.0

    # 计算最终的BLEU分数
    log_sum = sum((1 / max_order) * math.log(p) for p in precisions if p > 0)
    bleu_score = bp * math.exp(log_sum)

    return bleu_score * 100  # 返回百分制的分数