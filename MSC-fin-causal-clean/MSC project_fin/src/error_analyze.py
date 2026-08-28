import json
from collections import defaultdict
import os

# 输入文件
INPUT_FILE = "/root/autodl-tmp/LLM/MSC_project_fin/datav2/test_resultsv7.json"

# 输出文件
OUTPUT_SIMPLE      = "/root/autodl-tmp/LLM/MSC_project_fin/datav2/error_v7/error_simple.json"
OUTPUT_CHAIN       = "/root/autodl-tmp/LLM/MSC_project_fin/datav2/error_v7/error_chain.json"
OUTPUT_ABSTRACTIVE = "/root/autodl-tmp/LLM/MSC_project_fin/datav2/error_v7/error_abstractive.json"
OUTPUT_ALL         = "/root/autodl-tmp/LLM/MSC_project_fin/datav2/error_v7/error_all.json"


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    records = data.get("details", [])

    errors = defaultdict(list)
    all_errors = []

    for item in records:
        em       = item.get("em", item.get("exact_match", None))
        category = item.get("category", item.get("type", item.get("difficulty", "unknown")))

        if em == 0 or em is False:
            all_errors.append(item)

            if category == "simple":
                errors["simple"].append(item)
            elif category == "chain":
                errors["chain"].append(item)
            elif category == "abstractive":
                errors["abstractive"].append(item)
            else:
                errors["unknown"].append(item)

    # 创建输出目录
    os.makedirs(os.path.dirname(OUTPUT_SIMPLE), exist_ok=True)

    # 保存文件
    with open(OUTPUT_SIMPLE, "w", encoding="utf-8") as f:
        json.dump(errors["simple"], f, indent=2, ensure_ascii=False)

    with open(OUTPUT_CHAIN, "w", encoding="utf-8") as f:
        json.dump(errors["chain"], f, indent=2, ensure_ascii=False)

    with open(OUTPUT_ABSTRACTIVE, "w", encoding="utf-8") as f:
        json.dump(errors["abstractive"], f, indent=2, ensure_ascii=False)

    with open(OUTPUT_ALL, "w", encoding="utf-8") as f:
        json.dump(all_errors, f, indent=2, ensure_ascii=False)

    print("==== EM = 0 统计 ====")
    print("simple errors     :", len(errors["simple"]))
    print("chain errors      :", len(errors["chain"]))
    print("abstractive errors:", len(errors["abstractive"]))
    print("unknown errors    :", len(errors["unknown"]))
    print("total errors      :", len(all_errors))

    print("\n==== 文件是否成功生成 ====")
    for path in [OUTPUT_SIMPLE, OUTPUT_CHAIN, OUTPUT_ABSTRACTIVE, OUTPUT_ALL]:
        print(path, "->", os.path.exists(path))


if __name__ == "__main__":
    main()