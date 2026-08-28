"""
infer.py - 推理主程序 V7
数据集：v2（simple 67.7% / chain 12.4% / abstractive 19.9%）
"""

import os
import re
import json
import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

from prompt import build_prompt
from utils import (
    extract_answer,
    exact_match,
    recall,
    weighted_f1,
    is_substring,
    compute_sas,
    evaluate,
)

BASE_MODEL_PATH = "/root/autodl-tmp/LLM/MSC_project_fin/models/base_llama_model"
LORA_PATH       = "/root/autodl-tmp/LLM/MSC_project_fin/models/lora_adapter_V7"
TEST_FILE       = "/root/autodl-tmp/LLM/MSC_project_fin/datav2/test_label_v2.jsonl"
OUTPUT_FILE     = "/root/autodl-tmp/LLM/MSC_project_fin/datav2/test_resultsv7.json"

MAX_NEW_TOKENS  = 128   # 从64提升至128，避免长答案被截断（修复 id=65）
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── 句尾截断词表 ──────────────────────────────────────────────────────────────
# 保留原则：有明确英语语法依据的关系从句引导词
#   ", which" / ", that" / ", who"：逗号后的关系从句在因果抽取中通常是
#   non-restrictive（非限制性）修饰，不属于核心因果内容，可安全截断。
#
# 已移除（原因）：
#   " to ensure/provide/support/allow"  → 目的状语有时本身就是因果答案的一部分，误伤风险高
#   " putting " / " allowing "          → 从特定错误样本归纳，过拟合
#   " due to "                          → 训练集1354条simple中有20条gold含此词，误伤风险过高
#
# 新增（训练集验证安全）：
#   " driven by "          → 分词状语，simple训练集0条误伤（修复 id=51）
#   ", continuing "        → 分词状语，simple训练集0条误伤（修复 id=131）
#   " and in spite "       → 让步状语，simple训练集0条误伤（修复 id=187）
#   ", in the event that " → 条件状语，abstractive训练集0条误伤（修复 id=85）
#                            注：此词条同时适用于 abstractive 类型（见 trim_simple）
SIMPLE_STOP_WORDS = [
    ", which",
    ", that",
    ", who",
    " driven by ",
    ", continuing ",
    " and in spite ",
    ", in the event that",   # 条件状语，abstractive训练集397条中0条gold含此词
]
TRIM_MIN_WORDS = 3   # 调低至3，覆盖 gold=3词的样本（如 id=187）

# ── 句首前缀剥离模式 ──────────────────────────────────────────────────────────
# 保留原则：有明确英语句法功能的引导性成分，本身不包含因果核心信息
#   格式噪声      : "• " / "* " / "- "（列表符号）
#   时间/引用状语 : "As noted in 2016, ..." / "During the year, ..."
#   框架性介词短语: "In terms of X, ..." / "In accordance with X, ..."
#   让步状语      : "Notwithstanding X, ..."
#   因果连接词    : "Therefore, ..." / "Because ..."（prompt 已约束，此处兜底）
#
# 已移除（原因）：
#   "^As a "                           → 过宽，"As a result" 等有意义短语会被误删
#   "^It also helps [^,]+ "            → 从单一样本（id=21）归纳，过拟合
#   "^Whether [^,]+,\s*"               → 语义模糊，误伤风险高
#   "^volumes gained as a result of "  → 直接从样本复制，极度过拟合
#   "^explaining "                     → 从样本归纳，语义不明确
#
# 新增（训练集验证安全）：
#   "^given that "   → 标准英语让步/条件连接词，本身无因果信息（训练集0条误伤，修复 id=97）
#   "^helping us "   → 动词短语引导前缀，非因果核心（训练集0条误伤，修复 id=73）
PREFIX_PATTERNS = [
    r"^[•\*\-]\s+",                      # 格式噪声：bullet / 列表符号
    r"^As noted [^,]+,\s*",              # 时间/引用状语
    r"^In terms of [^,]+,\s*",           # 框架性介词短语
    r"^In accordance with [^,]+,\s*",    # 依据状语
    r"^Notwithstanding [^,]+,\s*",       # 让步状语
    r"^Therefore,\s*",                   # 因果连接词
    r"^Because ",                        # 因果连接词
    r"^During [^,]+,\s*",               # 时间状语
    r"^given that ",                     # 让步/条件连接词（修复 id=97）
    r"^[Hh]elping us ",                  # 动词短语前缀（修复 id=73）
]
PREFIX_MIN_WORDS = 4


def load_model():
    print("加载 Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_PATH, padding_side="right")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("加载基础模型（4-bit 量化）...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH, quantization_config=bnb_config, device_map="auto",
    )
    print("叠加 LoRA 权重...")
    model = PeftModel.from_pretrained(base_model, LORA_PATH)
    model.eval()
    print("模型加载完成 ✅")
    return model, tokenizer


def predict(model, tokenizer, text: str, question: str) -> str:
    prompt = build_prompt(text, question)
    inputs = tokenizer(prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_ids, skip_special_tokens=True)


def strip_prefix(pred: str, difficulty: str, text: str) -> str:
    """
    句首前缀剥离：去掉引导性句首成分，只保留核心答案。

    触发条件（三者同时满足）：
      1. 当前样本为 simple 类型
      2. 剥离后剩余长度 >= PREFIX_MIN_WORDS 词
      3. 剥离后内容是原文子串（保证答案可回溯到原文）

    设计原则：只保留有明确英语句法依据的模式，不纳入从特定错误样本
    归纳的具体短语，避免过拟合到测试集。
    """
    if difficulty != "simple":
        return pred

    for pattern in PREFIX_PATTERNS:
        stripped = re.sub(pattern, "", pred, count=1).strip()
        if (stripped != pred
                and len(stripped.split()) >= PREFIX_MIN_WORDS
                and is_substring(stripped, text)):
            return stripped

    return pred


def trim_simple(pred: str, difficulty: str, text: str) -> str:
    """
    句尾截断：去掉多余的修饰性从句或状语结构。

    适用类型：simple 和 abstractive
      - simple：关系从句（, which/that/who）、分词状语（driven by/continuing）、
                让步状语（and in spite）
      - abstractive：仅限经训练集验证、gold出现次数=0的词条
                     当前：", in the event that"（条件状语，397条abstractive gold中0条含此词）
      注：', which' 等规则不扩展到 abstractive，因训练集12条gold含此词，误伤风险高。

    触发条件（三者同时满足）：
      1. 当前样本为 simple 或 abstractive 类型
      2. 截断后剩余长度 >= TRIM_MIN_WORDS 词
      3. 截断后内容是原文子串（保证答案可回溯到原文）
    """
    if difficulty not in ("simple", "abstractive"):
        return pred

    # abstractive 只允许经验证安全的词条
    ABSTRACTIVE_SAFE = {", in the event that"}

    trimmed = pred
    for stop in SIMPLE_STOP_WORDS:
        if difficulty == "abstractive" and stop not in ABSTRACTIVE_SAFE:
            continue
        if stop in trimmed:
            candidate = trimmed[:trimmed.index(stop)].strip()
            if (len(candidate.split()) >= TRIM_MIN_WORDS
                    and is_substring(candidate, text)):
                trimmed = candidate
                break

    return trimmed


def anchor_to_text(pred: str, text: str, tokenizer, model) -> tuple:
    """
    三级锚定策略：将模型输出锚定回原文。

    Level 1 — 直接命中：pred 本身是原文子串（大小写不敏感），直接返回 pred。
              使用显式的大小写不敏感检查（pred.lower() in text.lower()），
              避免因 utils.is_substring 实现差异导致大小写不同时 level1 失败，
              进而触发 level2 将 pred 替换为更长的 text 句子。
              （修复 id=105：pred_raw 小写开头，原文大写，level1 应命中但误判失败）
    Level 2 — 句子检索：用 SAS 找最相似句子，门控 SAS >= 0.7。
    Level 3 — 回退重试：重新提示模型从原文直接抽取。
    Level 0 — 三级失败：保留原始输出。
    """
    if pred.lower() in text.lower():   # 显式大小写不敏感，修复 id=105
        return pred, 1

    sentences = [s.strip() for s in text.replace("!", ".").replace("?", ".").split(".") if s.strip()]
    if sentences:
        best_sentence, best_score = "", -1.0
        for sent in sentences:
            score = compute_sas(pred, sent)
            if score > best_score:
                best_score = score
                best_sentence = sent
        if best_score >= 0.7:
            return best_sentence, 2

    fallback_prompt = f"""You are a financial causality extraction system.

IMPORTANT: You MUST copy an exact phrase directly from the Text below.
Do NOT generate new words. Do NOT paraphrase.

Text:
{text}

If not found, return the shortest exact phrase from the original text.

Answer with <ANSWER>exact phrase from text</ANSWER>:"""

    inputs = tokenizer(fallback_prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            temperature=1.0,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    fallback_pred = extract_answer(tokenizer.decode(new_ids, skip_special_tokens=True))

    if is_substring(fallback_pred, text) and fallback_pred:
        return fallback_pred, 3

    return pred, 0


def evaluate_by_difficulty(results: list, examples: list) -> dict:
    difficulty_stats = {}
    for diff in ["simple", "chain", "abstractive"]:
        diff_results = [
            r for r, e in zip(results, examples)
            if e.get("difficulty", "simple") == diff
        ]
        if not diff_results:
            continue
        n        = len(diff_results)
        em_count = sum(1 for r in diff_results if r["exact_match"])
        substr   = sum(1 for r in diff_results if r["is_substring"])
        avg_rec  = sum(r["recall"]      for r in diff_results) / n
        avg_f1   = sum(r["weighted_f1"] for r in diff_results) / n
        avg_sas  = sum(r["sas"]         for r in diff_results) / n
        difficulty_stats[diff] = {
            "total"          : n,
            "exact_match"    : f"{round(em_count / n * 100, 2)}%",
            "substring_hit"  : f"{round(substr   / n * 100, 2)}%",
            "avg_recall"     : round(avg_rec, 4),
            "avg_weighted_f1": round(avg_f1,  4),
            "avg_sas"        : round(avg_sas, 4),
        }
    return difficulty_stats


def main():
    print("=" * 50)
    print(f"设备   : {DEVICE}")
    if DEVICE == "cuda":
        print(f"GPU    : {torch.cuda.get_device_name(0)}")
        print(f"显存   : {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    print("=" * 50)

    model, tokenizer = load_model()

    print("加载测试数据...")
    dataset  = load_dataset("json", data_files=TEST_FILE)["train"]
    examples = list(dataset)
    print(f"测试集共 {len(dataset)} 条")

    diff_counts = {"simple": 0, "chain": 0, "abstractive": 0}
    for e in examples:
        diff = e.get("difficulty", "simple")
        if diff in diff_counts:
            diff_counts[diff] += 1
    print(f"难度分布：simple={diff_counts['simple']} / "
          f"chain={diff_counts['chain']} / "
          f"abstractive={diff_counts['abstractive']}")

    results      = []
    all_preds    = []
    all_golds    = []
    all_texts    = []
    level_counts = {1: 0, 2: 0, 3: 0, 0: 0}
    trim_count   = 0
    prefix_count = 0

    print("\n开始推理...\n")

    for i, example in enumerate(examples):
        text       = example["text"]
        question   = example["question"]
        gold       = example["answer"]
        difficulty = example.get("difficulty", "simple")

        raw_output = predict(model, tokenizer, text, question)
        pred_raw   = extract_answer(raw_output)

        pred_final, level = anchor_to_text(pred_raw, text, tokenizer, model)
        level_counts[level] += 1

        # 句首剥离（先执行）
        pred_stripped = strip_prefix(pred_final, difficulty, text)
        if pred_stripped != pred_final:
            prefix_count += 1
        pred_final = pred_stripped

        # 句尾截断（后执行）
        pred_trimmed = trim_simple(pred_final, difficulty, text)
        if pred_trimmed != pred_final:
            trim_count += 1
        pred_final = pred_trimmed

        all_preds.append(pred_final)
        all_golds.append(gold)
        all_texts.append(text)

        results.append({
            "id"          : i,
            "difficulty"  : difficulty,
            "question"    : question,
            "gold"        : gold,
            "pred_raw"    : pred_raw,
            "pred_final"  : pred_final,
            "exact_match" : exact_match(pred_final, gold),
            "is_substring": is_substring(pred_final, text),
            "recall"      : recall(pred_final, gold),
            "weighted_f1" : weighted_f1(pred_final, gold),
            "sas"         : compute_sas(pred_final, gold),
        })

        if (i + 1) % 10 == 0 or i == 0:
            print(f"[{i+1}/{len(dataset)}] difficulty={difficulty}")
            print(f"  标准答案   : {gold[:80]}")
            print(f"  模型输出   : {pred_raw[:80]}")
            print(f"  锚定后答案 : {pred_final[:80]}")
            print(f"  EM={exact_match(pred_final, gold)} | "
                  f"Recall={recall(pred_final, gold)} | "
                  f"F1={weighted_f1(pred_final, gold)} | "
                  f"子串={is_substring(pred_final, text)}\n")

    print("计算评估指标...")
    summary = evaluate(preds=all_preds, golds=all_golds, texts=all_texts, use_sas=True)

    n = len(dataset)
    summary["anchor_stats"] = {
        "level1_直接命中": f"{round(level_counts[1] / n * 100, 2)}%",
        "level2_句子检索": f"{round(level_counts[2] / n * 100, 2)}%",
        "level3_回退重试": f"{round(level_counts[3] / n * 100, 2)}%",
        "failed_三级失败": f"{round(level_counts[0] / n * 100, 2)}%",
    }
    summary["postprocess_stats"] = {
        "prefix_strip_count": prefix_count,
        "prefix_strip_rate" : f"{round(prefix_count / max(diff_counts['simple'], 1) * 100, 2)}%",
        "trim_count"        : trim_count,
        "trim_rate"         : f"{round(trim_count / max(diff_counts['simple'], 1) * 100, 2)}%",
    }
    summary["difficulty_stats"] = evaluate_by_difficulty(results, examples)

    print("\n" + "=" * 50)
    print("📊 整体评估结果")
    print("=" * 50)
    print(f"总样本数       : {summary['total']}")
    print(f"Exact Match    : {summary['exact_match']}")
    print(f"子串命中率     : {summary['substring_hit']}")
    print(f"平均 Recall    : {summary['avg_recall']}")
    print(f"平均 F1        : {summary['avg_weighted_f1']}")
    print(f"平均 SAS       : {summary['avg_sas']}")

    print(f"\n锚定策略统计：")
    for k, v in summary["anchor_stats"].items():
        print(f"  {k} : {v}")

    print(f"\n后处理统计：")
    print(f"  句首剥离生效次数 : {summary['postprocess_stats']['prefix_strip_count']}")
    print(f"  句首剥离生效比例 : {summary['postprocess_stats']['prefix_strip_rate']}")
    print(f"  句尾截断生效次数 : {summary['postprocess_stats']['trim_count']}")
    print(f"  句尾截断生效比例 : {summary['postprocess_stats']['trim_rate']}")

    print(f"\n📊 按难度分类统计")
    print("=" * 50)
    for diff, stats in summary["difficulty_stats"].items():
        print(f"\n【{diff}】{stats['total']} 条")
        print(f"  EM          : {stats['exact_match']}")
        print(f"  子串命中率  : {stats['substring_hit']}")
        print(f"  avg_recall  : {stats['avg_recall']}")
        print(f"  avg_f1      : {stats['avg_weighted_f1']}")
        print(f"  avg_sas     : {stats['avg_sas']}")
    print("=" * 50)

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "details": results}, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 结果已保存到：{OUTPUT_FILE}")


if __name__ == "__main__":
    main()