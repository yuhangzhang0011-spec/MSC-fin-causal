import pandas as pd
import json
import re

# 输入输出路径
INPUT_CSV = "/Users/zyh/Desktop/MSC fin causal/English sub-task/train_en_2000.csv"
OUTPUT_JSONL = "/Users/zyh/Desktop/MSC fin causal/English sub-task/train_en_2000.jsonl"


def clean_answer(answer):
    """
    清理 <answer> 标签（如果存在）
    """
    if not isinstance(answer, str):
        return ""

    # 删除 <answer> 或 </answer>
    answer = re.sub(r"</?answer>", "", answer, flags=re.IGNORECASE)

    return answer.strip()


def convert_csv_to_jsonl(input_path, output_path):

    # 自动识别分隔符（tab / 逗号）
    df = pd.read_csv(input_path, sep=None, engine="python")

    # 必须列检查
    required_cols = ["context", "question", "answer"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    # 检查是否存在 id 列
    has_id = "id" in df.columns

    with open(output_path, "w", encoding="utf-8") as f:

        for idx, row in df.iterrows():

            # 如果原数据有 id 用原 id，否则自动生成
            record_id = int(row["id"]) if has_id else idx + 1

            record = {
                "id": record_id,
                "text": str(row["context"]).strip(),
                "question": str(row["question"]).strip(),
                "answer": clean_answer(row["answer"])
            }

            # 写入 JSONL
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"✅ Conversion completed: {output_path}")


if __name__ == "__main__":
    convert_csv_to_jsonl(INPUT_CSV, OUTPUT_JSONL)