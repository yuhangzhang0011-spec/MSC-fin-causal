"""
label_difficulty_v2.py - 给数据集打难度标签（修订版）

修订说明（相比 v1）：
  v1 问题：chain 只看 text 关键词数量，导致 chain 占比高达 45%，
           大量 simple 数据被错标为 chain，训练信号混乱。

  v2 修订：chain 同时约束 text 复杂度 和 gold 回答复杂度，
           确保 chain 真正反映"回答难度高"而非"文章复杂"。

判断优先级：
输入一条数据
    ↓
判断 chain：
  (text 因果词 >= 3  AND  gold >= 10词)
  OR gold 含列举结构（分号 / 数字序号 / first..second..）
    ↓ 是          ↓ 否
  chain      计算 Embedding 相似度（text vs question）
                  ↓
             相似度 < 0.5？
              ↓ 是        ↓ 否
          abstractive    simple

三类定义：
  simple      → text 因果关系单一，gold 可直接抽取
  chain       → text 因果关系复杂 且 gold 需要整合多个原因/列举多个因素
  abstractive → question 与 text 表述差异大，需要语义理解才能定位答案
"""

import json
import argparse
import re
import numpy as np

# =========================
# 1️⃣ 关键词列表
# =========================

CAUSAL_KEYWORDS = [
    # 高频（>= 50次）
    "due to", "as a result", "therefore", "result of", "impact",
    "because", "driven", "driven by", "primarily", "following",
    # 中频（10~49次）
    "mainly", "thus", "offset by", "largely", "consequently",
    "resulting in", "thanks to", "led to", "as a consequence",
    "affected", "owing to", "reflects", "benefit from", "principally",
    "impacted", "attributable to", "reflected", "contributed to",
    "on account of",
    # 低频但语义强
    "caused by", "stemming from", "which led to", "arise from",
]

# Embedding 相似度阈值（abstractive 判断）
ABSTRACTIVE_THRESHOLD = 0.5

# chain 判断阈值
CHAIN_CAUSAL_MIN   = 3   # text 中因果词最少出现次数
CHAIN_GOLD_MIN_LEN = 10  # gold 最少词数（配合因果词条件使用）

# =========================
# 2️⃣ 加载 Embedding 模型
# =========================
_embedding_model = None

def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer
        print("加载 Embedding 模型...")
        _embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
        print("Embedding 模型加载完成 ✅")
    return _embedding_model


def embedding_sim(text: str, question: str) -> float:
    model      = get_embedding_model()
    embeddings = model.encode([text, question])
    cos_sim    = float(
        np.dot(embeddings[0], embeddings[1]) /
        (np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1]))
    )
    return round(max(0.0, cos_sim), 4)


# =========================
# 3️⃣ Chain 判断（v2 修订）
# =========================

def count_causal(text: str) -> int:
    """统计 text 中因果触发词出现次数"""
    text_lower = text.lower()
    return sum(
        len(re.findall(re.escape(kw), text_lower))
        for kw in CAUSAL_KEYWORDS
    )


def gold_has_enumeration(gold: str) -> bool:
    """
    判断 gold 是否包含列举结构：
    - 分号（; ）
    - 数字序号（1) 2) i) ii)）
    - 自然语言序号（first, second, third）
    """
    return bool(re.search(
        r';|[ivx]+\)|[0-9]+\)|first[,\s]|second[,\s]|third[,\s]',
        gold.lower()
    ))


def is_chain(text: str, gold: str) -> bool:
    """
    v2 chain 判断（同时约束 text 和 gold）：

    条件一：text 因果词 >= 3  AND  gold >= 10词
            → text 复杂，且回答本身也需要一定长度来表达多个原因
    条件二：gold 含列举结构
            → 回答明确列举了多个并列因素，无论 text 复杂度
    """
    cc       = count_causal(text)
    gold_len = len(gold.split())
    ge       = gold_has_enumeration(gold)

    if cc >= CHAIN_CAUSAL_MIN and gold_len >= CHAIN_GOLD_MIN_LEN:
        return True
    if ge:
        return True
    return False


# =========================
# 4️⃣ 核心分类函数
# =========================

def classify(text: str, question: str, gold: str) -> str:
    """
    判断优先级：
    1. chain       → (因果词>=3 AND gold>=10词) OR gold含列举
    2. abstractive → Embedding 相似度 < 0.6
    3. simple      → 兜底（text 因果关系单一，gold 可直接抽取）
    """

    # ── 第一优先：chain
    if is_chain(text, gold):
        return "chain"

    # ── 第二优先：abstractive
    sim = embedding_sim(text, question)
    if sim < ABSTRACTIVE_THRESHOLD:
        return "abstractive"

    # ── 兜底：simple
    return "simple"


# =========================
# 5️⃣ 主函数
# =========================

def main():
    parser = argparse.ArgumentParser(description="给数据集打难度标签 v2")
    parser.add_argument(
        "--input",
        default="/root/autodl-tmp/LLM/MSC_project_fin/data/train_label.jsonl",
        help="输入 jsonl 文件路径（需包含 text / question / answer 字段）"
    )
    parser.add_argument(
        "--output",
        default="/root/autodl-tmp/LLM/MSC_project_fin/data/train_label_v2.jsonl",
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
        label              = classify(item["text"], item["question"], item["answer"])
        item["difficulty"] = label
        counts[label]     += 1
        labeled_data.append(item)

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