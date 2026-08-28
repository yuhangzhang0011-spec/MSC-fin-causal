import json
import random
import os

# =============================
# 你的真实路径
# =============================

BASE_DIR = "/Users/zyh/Desktop/MSC fin causal/MSC project_fin/data"

INPUT_FILE = os.path.join(BASE_DIR, "train_en_2000.jsonl")

TRAIN_FILE = os.path.join(BASE_DIR, "train.jsonl")
DEV_FILE = os.path.join(BASE_DIR, "dev.jsonl")
TEST_FILE = os.path.join(BASE_DIR, "test.jsonl")

TRAIN_RATIO = 0.8
DEV_RATIO = 0.1
TEST_RATIO = 0.1

SEED = 42  # 保证可复现


# =============================
# 读取 JSONL
# =============================

def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data


# =============================
# 写入 JSONL
# =============================

def save_jsonl(data, path):
    with open(path, "w", encoding="utf-8") as f:
        for record in data:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


# =============================
# 主流程
# =============================

def main():

    print("Loading dataset...")
    data = load_jsonl(INPUT_FILE)

    print(f"Total samples: {len(data)}")

    random.seed(SEED)
    random.shuffle(data)

    total = len(data)
    train_end = int(total * TRAIN_RATIO)
    dev_end = train_end + int(total * DEV_RATIO)

    train_data = data[:train_end]
    dev_data = data[train_end:dev_end]
    test_data = data[dev_end:]

    print(f"Train: {len(train_data)}")
    print(f"Dev:   {len(dev_data)}")
    print(f"Test:  {len(test_data)}")

    save_jsonl(train_data, TRAIN_FILE)
    save_jsonl(dev_data, DEV_FILE)
    save_jsonl(test_data, TEST_FILE)

    print("✅ Dataset split completed successfully.")


if __name__ == "__main__":
    main()