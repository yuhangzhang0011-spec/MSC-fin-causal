"""
utils.py - 工具函数库

评估指标：
1. EM（精确匹配）
2. Recall（召回率）
3. Weighted F1（加权 F1）
4. 子串命中率
5. SAS（语义相似度）
"""

import re
import numpy as np
from typing import Optional


# =========================
# 1. 提取答案
# =========================
def extract_answer(output: str) -> str:
    """
    从模型输出中提取 <ANSWER> 标签内的内容

    修复类别D问题：
    - 找到完整标签 → 返回标签内容
    - 只有开始标签 → 返回标签后的内容
    - 找不到任何标签 → 返回原始输出让锚定机制处理

    Example:
        input : "<ANSWER>rising costs</ANSWER>"  → "rising costs"
        input : "<ANSWER>rising costs"           → "rising costs"
        input : "rising costs"（无标签）          → "rising costs"
    """
    # 情况一：完整标签 <ANSWER>...</ANSWER>
    match = re.search(r"<ANSWER>(.*?)</ANSWER>", output, re.DOTALL)
    if match:
        return match.group(1).strip()

    # 情况二：只有开始标签 <ANSWER>...（模型没有输出结束标签）
    match = re.search(r"<ANSWER>(.*)", output, re.DOTALL)
    if match:
        return match.group(1).strip()

    # 情况三：没有任何标签 → 返回原始输出让锚定机制处理
    return output.strip()


# =========================
# 2. EM 精确匹配
# =========================
def exact_match(pred: str, gold: str) -> bool:
    """
    预测答案与标准答案完全一致才算正确

    Example:
        pred="rising costs", gold="rising costs" → True
        pred="rising cost",  gold="rising costs" → False
    """
    return pred.strip() == gold.strip()


# =========================
# 3. Recall 召回率
# =========================
def recall(pred: str, gold: str) -> float:
    """
    召回率：标准答案中有多少词被模型预测到了
    衡量模型"说的有多全"，预测少了会被惩罚

    公式：命中词数 / 标准答案词数

    Example:
        pred="rising costs"（2词）
        gold="rising costs and supply issues"（5词）
        命中：rising, costs（2词）
        Recall = 2/5 = 0.4
    """
    pred_tokens = pred.strip().split()
    gold_tokens = gold.strip().split()

    if not gold_tokens:
        return 0.0

    common = set(pred_tokens) & set(gold_tokens)
    return round(len(common) / len(gold_tokens), 4)


# =========================
# 4. Weighted F1
# =========================
def weighted_f1(pred: str, gold: str) -> float:
    """
    加权 F1：综合考虑精确率和召回率
    比单独看任何一个指标更全面

    公式：2 * Precision * Recall / (Precision + Recall)

    Example:
        pred="rising costs"
        gold="rising costs and supply issues"
        Recall    = 0.4
        Precision = 1.0
        F1        = 0.571
    """
    pred_tokens = pred.strip().split()
    gold_tokens = gold.strip().split()

    if not pred_tokens or not gold_tokens:
        return 0.0

    common = set(pred_tokens) & set(gold_tokens)
    if not common:
        return 0.0

    p = len(common) / len(pred_tokens)
    r = len(common) / len(gold_tokens)
    return round(2 * p * r / (p + r), 4)


# =========================
# 5. 子串检查
# =========================
def is_substring(pred: str, text: str) -> bool:
    """检查预测答案是否是原文的子串（核心约束检查）"""
    return pred.strip() in text


# =========================
# 6. SAS 语义相似度
# =========================
_sas_model = None  # 全局缓存，避免重复加载

def get_sas_model():
    """懒加载 SAS 语义相似度模型"""
    global _sas_model
    if _sas_model is None:
        try:
            from sentence_transformers import SentenceTransformer
            print("加载 SAS 模型...")
            _sas_model = SentenceTransformer("/root/autodl-tmp/sas_model")
            print("SAS 模型加载完成 ✅")
        except Exception as e:
            print(f"SAS 模型加载失败：{e}")
            return None
    return _sas_model


def compute_sas(pred: str, gold: str) -> float:
    """
    计算语义相似度（0.0 ~ 1.0）
    比 Token F1 更能捕捉语义层面的相似性
    """
    model = get_sas_model()
    if model is None:
        return 0.0

    embeddings = model.encode([pred.strip(), gold.strip()])
    cos_sim = float(
        np.dot(embeddings[0], embeddings[1]) /
        (np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1]))
    )
    return round(max(0.0, cos_sim), 4)


# =========================
# 7. 汇总评估
# =========================
def evaluate(
    preds   : list,
    golds   : list,
    texts   : list,
    use_sas : bool = True,
) -> dict:
    """
    批量计算所有评估指标

    Args:
        preds   : 模型预测答案列表
        golds   : 标准答案列表
        texts   : 原始文本列表
        use_sas : 是否计算 SAS（默认开启）

    Returns:
        包含所有指标的汇总字典
    """
    n             = len(preds)
    em_count      = 0
    substr_count  = 0
    recall_total  = 0.0
    f1_total      = 0.0
    sas_total     = 0.0

    for i, (pred, gold, text) in enumerate(zip(preds, golds, texts)):
        em_count     += int(exact_match(pred, gold))
        substr_count += int(is_substring(pred, text))
        recall_total += recall(pred, gold)
        f1_total     += weighted_f1(pred, gold)
        if use_sas:
            sas_total += compute_sas(pred, gold)

        if (i + 1) % 50 == 0:
            print(f"评估进度：{i+1}/{n}")

    summary = {
        "total"          : n,
        "exact_match"    : f"{round(em_count / n * 100, 2)}%",
        "substring_hit"  : f"{round(substr_count / n * 100, 2)}%",
        "avg_recall"     : round(recall_total / n, 4),
        "avg_weighted_f1": round(f1_total / n, 4),
    }

    if use_sas:
        summary["avg_sas"] = round(sas_total / n, 4)

    return summary


# =========================
# 快速测试
# =========================
if __name__ == "__main__":
    text  = "Profit dropped significantly due to rising costs and supply issues."
    gold  = "rising costs and supply issues"

    pred1 = "rising costs and supply issues"        # 完全正确
    pred2 = "rising costs"                          # 召回率低
    pred3 = "due to rising costs and supply issues" # 多余词

    print("=" * 60)
    for pred in [pred1, pred2, pred3]:
        print(f"预测        : {pred}")
        print(f"EM          : {exact_match(pred, gold)}")
        print(f"Recall      : {recall(pred, gold)}")
        print(f"Weighted F1 : {weighted_f1(pred, gold)}")
        print(f"子串命中    : {is_substring(pred, text)}")
        print("-" * 60)

    result = evaluate(
        preds   = [pred1, pred2, pred3],
        golds   = [gold, gold, gold],
        texts   = [text, text, text],
        use_sas = False,
    )
    print("汇总结果：", result)