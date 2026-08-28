"""
label_difficulty.py - 给数据集打难度标签

关键词列表基于 FinCausal train.jsonl（1600条）实际统计结果：
- 因果触发词：出现次数 >= 5 保留，< 5 人工判断
- 数值变化词：出现次数 >= 5 保留，< 5 人工判断

判断优先级：
输入一条数据
    ↓
统计因果触发词数量
统计数值变化词数量
    ↓
因果词>=2？
OR（变化词>=2 AND 因果词>=1）？
    ↓ 是          ↓ 否
  chain      计算 Embedding 相似度
                  ↓
             相似度 < 0.6？
              ↓ 是        ↓ 否
          abstractive    simple
"""

import json
import argparse
import re
import numpy as np

# =========================
# 1️⃣ 关键词列表（基于真实数据统计）
# =========================

# 因果触发词（出现次数 >= 5，基于 1600 条真实数据统计）
CAUSAL_KEYWORDS = [
    # 高频（>= 50次）
    "due to",           # 553次
    "as a result",      # 295次
    "therefore",        # 252次
    "result of",        # 234次
    "impact",           # 124次
    "because",          # 88次
    "driven",           # 71次
    "driven by",        # 65次
    "primarily",        # 62次
    "following",        # 52次

    # 中频（10~49次）
    "mainly",           # 56次
    "thus",             # 38次
    "offset by",        # 37次
    "largely",          # 36次
    "consequently",     # 35次
    "resulting in",     # 34次
    "thanks to",        # 27次
    "led to",           # 27次
    "as a consequence", # 24次
    "affected",         # 21次
    "owing to",         # 19次
    "reflects",         # 12次
    "benefit from",     # 12次
    "principally",      # 15次
    "impacted",         # 14次
    "attributable to",  # 8次
    "reflected",        # 8次
    "contributed to",   # 7次
    "on account of",    # 5次

    # 低频但语义强（人工判断保留）
    "caused by",        # 6次
    "stemming from",    # 2次（语义强，保留）
    "which led to",     # 2次（语义强，保留）
    "arise from",       # 2次（语义强，保留）
]

# 数值变化词（出现次数 >= 5，基于 1600 条真实数据统计）
CHANGE_KEYWORDS = [
    # 高频（>= 50次）
    "increase",         # 216次
    "increased",        # 209次
    "growth",           # 133次
    "lower",            # 107次
    "higher",           # 95次
    "reduction",        # 92次
    "loss",             # 66次
    "reduced",          # 57次
    "decreased",        # 56次
    "decrease",         # 54次
    "up",               # 51次
    "improved",         # 45次

    # 中频（10~49次）
    "losses",           # 30次
    "down",             # 34次
    "improvement",      # 25次
    "decline",          # 21次
    "grew",             # 21次
    "fell",             # 15次
    "declined",         # 13次
    "recovery",         # 13次
    "gains",            # 12次
    "gain",             # 11次
    "rose",             # 12次
    "strengthened",     # 10次
    "expansion",        # 8次
    "rise",             # 17次

    # 低频但有意义（人工判断保留）
    "uplift",           # 5次
    "deterioration",    # 4次（语义强，保留）
    "surged",           # 存在（语义强，保留）
    "widened",          # 存在（语义强，保留）
    "narrowed",         # 存在（语义强，保留）
    "stabilised",       # 2次（语义强，保留）
    "stabilized",       # 存在（语义强，保留）
]

# Embedding 相似度阈值
ABSTRACTIVE_THRESHOLD = 0.6

# =========================
# 2️⃣ 加载 Embedding 模型
# =========================
_embedding_model = None

def get_embedding_model():
    """懒加载 Embedding 模型，避免重复加载"""
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        print("加载 Embedding 模型...")
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        print("Embedding 模型加载完成 ✅")
    return _embedding_model


def embedding_sim(text: str, question: str) -> float:
    """计算原文和问题的语义相似度（0.0 ~ 1.0）"""
    model      = get_embedding_model()
    embeddings = model.encode([text, question])
    cos_sim    = float(
        np.dot(embeddings[0], embeddings[1]) /
        (np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1]))
    )
    return round(max(0.0, cos_sim), 4)


# =========================
# 3️⃣ Chain 判断
# =========================

def is_chain(text: str) -> bool:
    """
    判断是否为 chain 类型

    条件一：因果触发词 >= 2
    条件二：变化词 >= 2 AND 因果词 >= 1
    """
    text_lower = text.lower()

    # 统计因果触发词出现次数
    causal_count = sum(
        len(re.findall(re.escape(kw), text_lower))
        for kw in CAUSAL_KEYWORDS
    )

    # 统计变化词出现次数
    change_count = sum(
        len(re.findall(r'\b' + re.escape(kw) + r'\b', text_lower))
        for kw in CHANGE_KEYWORDS
    )

    # 统计含数字的变化描述（如 fell 8%, rose $2m, increased £1.3m）
    numeric_changes = re.findall(
        r'(fell|rose|increased|decreased|declined|grew)\s+[\d\.\$£€]+',
        text_lower
    )
    change_count += len(numeric_changes)

    # 条件一：多个因果触发词
    if causal_count >= 2:
        return True

    # 条件二：多处变化 + 因果描述
    if change_count >= 2 and causal_count >= 1:
        return True

    return False


# =========================
# 4️⃣ 核心分类函数
# =========================

def classify(text: str, question: str) -> str:
    """
    判断优先级：
    1. chain       → 因果词>=2 OR（变化词>=2 AND 因果词>=1）
    2. abstractive → Embedding 相似度 < 0.6
    3. simple      → 兜底
    """

    # ── 第一优先：chain
    if is_chain(text):
        return "chain"

    # ── 第二优先：abstractive（Embedding 相似度）
    sim = embedding_sim(text, question)
    if sim < ABSTRACTIVE_THRESHOLD:
        return "abstractive"

    # ── 兜底：simple
    return "simple"


# =========================
# 5️⃣ 主函数
# =========================

def main():
    parser = argparse.ArgumentParser(description="给数据集打难度标签")
    parser.add_argument(
        "--input",
        default="/Users/zyh/Desktop/MSC fin causal/MSC project_fin/data/train_en_2000.jsonl",
        help="输入 jsonl 文件路径"
    )
    parser.add_argument(
        "--output",
        default="/Users/zyh/Desktop/MSC fin causal/MSC project_fin/data/train_en_2000_label.jsonl",
        help="输出 jsonl 文件路径"
    )
    args = parser.parse_args()

    # 读取数据
    data = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))

    print(f"共读取 {len(data)} 条数据")

    # 打标签
    counts       = {"simple": 0, "chain": 0, "abstractive": 0}
    labeled_data = []

    for i, item in enumerate(data):
        label              = classify(item["text"], item["question"])
        item["difficulty"] = label
        counts[label]     += 1
        labeled_data.append(item)

        # 每 100 条打印进度
        if (i + 1) % 100 == 0:
            print(f"进度：{i+1}/{len(data)}")

    # 保存结果
    with open(args.output, "w", encoding="utf-8") as f:
        for item in labeled_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    # 打印统计
    total = len(data)
    print("\n📊 难度分布统计")
    print("=" * 40)
    for label, count in counts.items():
        print(f"{label:12s}: {count:4d} 条  ({count/total*100:.1f}%)")
    print("=" * 40)
    print(f"✅ 已保存到：{args.output}")


if __name__ == "__main__":
    main()