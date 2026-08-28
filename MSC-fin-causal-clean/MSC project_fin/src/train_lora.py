"""
train_lora.py (Llama-3.1-8B + LoRA)

适配环境：AutoDL RTX 4090

V7 训练策略：
- 使用 v2 数据集（simple 67.7% / chain 12.4% / abstractive 19.9%）
- 全量均匀训练，不做加权（V5/V6 加权实验证明无效）
- r=16, lora_alpha=32
- epochs=3, lr=2e-4
→ lora_adapter_V7

运行方式：
cd /root/autodl-tmp/LLM/MSC_project_fin/src
python train_lora.py
"""

# =========================
# 1️⃣ 导入依赖
# =========================
import os
import sys
from functools import partial

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from prompt import build_prompt

# =========================
# 2️⃣ 基础配置
# =========================
BASE_MODEL_PATH = "/root/autodl-tmp/LLM/MSC_project_fin/models/base_llama_model"
OUTPUT_DIR      = "/root/autodl-tmp/LLM/MSC_project_fin/models/lora_adapter_V7"
TRAIN_FILE      = "/root/autodl-tmp/LLM/MSC_project_fin/datav2/train_label_v2.jsonl"
DEV_FILE        = "/root/autodl-tmp/LLM/MSC_project_fin/datav2/dev_label_v2.jsonl"

MAX_LENGTH    = 384   # 512→384，减少显存占用
BATCH_SIZE    = 1
GRAD_ACCUM    = 16    # 8→16，补偿 batch_size 不变的有效批次
LEARNING_RATE = 2e-4
EPOCHS        = 3
DEVICE        = "cuda" if torch.cuda.is_available() else "cpu"

# =========================
# 3️⃣ 环境检查
# =========================
def check_environment():
    print("=" * 50)
    print(f"Python  : {sys.version}")
    print(f"PyTorch : {torch.__version__}")
    print(f"Device  : {DEVICE}")

    if DEVICE == "cuda":
        print(f"GPU     : {torch.cuda.get_device_name(0)}")
        print(f"显存    : {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        print("⚠️  未检测到 GPU！")
        sys.exit(1)

    try:
        import bitsandbytes
        print(f"bitsandbytes : {bitsandbytes.__version__} ✅")
    except ImportError:
        print("bitsandbytes 未安装 ❌ → pip install bitsandbytes")
        sys.exit(1)

    required_files = ["config.json", "tokenizer_config.json"]
    missing = [f for f in required_files
               if not os.path.exists(os.path.join(BASE_MODEL_PATH, f))]
    if missing:
        print(f"模型目录缺少文件：{missing} ❌")
        sys.exit(1)

    if not os.path.exists(TRAIN_FILE):
        print(f"训练数据不存在：{TRAIN_FILE} ❌")
        sys.exit(1)

    if not os.path.exists(DEV_FILE):
        print(f"验证数据不存在：{DEV_FILE} ❌")
        sys.exit(1)

    print("环境检查通过 ✅")
    print("=" * 50)


# =========================
# 4️⃣ 数据预处理函数
# =========================
def preprocess(example, tokenizer):
    """
    把每条数据转换成模型可训练的格式
    训练时只对答案部分计算 Loss，Prompt 部分用 -100 遮蔽
    """
    full_prompt = build_prompt(example["text"], example["question"], example["answer"])
    prompt_only = build_prompt(example["text"], example["question"])

    tokenized = tokenizer(
        full_prompt,
        truncation=True,
        max_length=MAX_LENGTH,
        add_special_tokens=True,
    )

    prompt_ids = tokenizer(
        prompt_only,
        truncation=True,
        max_length=MAX_LENGTH,
        add_special_tokens=True,
    )["input_ids"]

    labels   = tokenized["input_ids"].copy()
    mask_len = min(len(prompt_ids), len(labels))
    labels[:mask_len] = [-100] * mask_len
    tokenized["labels"] = labels

    return tokenized


# =========================
# 5️⃣ Tokenizer 加载
# =========================
def load_tokenizer():
    print("Loading tokenizer...")
    for use_fast in [True, False]:
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                BASE_MODEL_PATH,
                padding_side="right",
                use_fast=use_fast,
            )
            print(f"Tokenizer 加载成功（use_fast={use_fast}）✅")
            return tokenizer
        except Exception as e:
            print(f"use_fast={use_fast} 失败：{e}")

    print("Tokenizer 加载失败，请检查模型文件。")
    sys.exit(1)


# =========================
# 6️⃣ 主训练流程
# =========================
def main():
    check_environment()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Step 1：加载 Tokenizer
    tokenizer = load_tokenizer()
    if tokenizer.pad_token is None:
        tokenizer.pad_token    = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # Step 2：加载基础模型（4-bit 量化）
    print("Loading model with 4-bit quantization...")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_PATH,
        quantization_config=bnb_config,
        device_map="auto",
    )
    base_model.config.use_cache = False  # 训练时关闭 KV cache 节省显存

    # Step 3：应用 LoRA
    print("Applying LoRA...")
    base_model = prepare_model_for_kbit_training(base_model)
    model = get_peft_model(base_model, LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    ))
    model.print_trainable_parameters()

    # Step 4：加载数据集（全量均匀，不做加权）
    print("Loading datasets...")
    train_raw = load_dataset("json", data_files=TRAIN_FILE)["train"]
    dev_raw   = load_dataset("json", data_files=DEV_FILE)["train"]

    print(f"训练集：{len(train_raw)} 条")
    print(f"验证集：{len(dev_raw)} 条")

    # Step 5：Tokenize
    print("Tokenizing datasets...")
    preprocess_fn = partial(preprocess, tokenizer=tokenizer)

    train_dataset = train_raw.map(
        preprocess_fn,
        remove_columns=train_raw.column_names,
        desc="Tokenizing train",
    )
    eval_dataset = dev_raw.map(
        preprocess_fn,
        remove_columns=dev_raw.column_names,
        desc="Tokenizing dev",
    )

    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    # Step 6：训练参数
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        num_train_epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="epoch",
        load_best_model_at_end=True,
        save_total_limit=2,
        fp16=True,
        bf16=False,
        report_to="none",
        dataloader_pin_memory=False,   # 关闭 pin_memory 减少显存碎片
        optim="paged_adamw_8bit",
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        gradient_checkpointing=True,   # 开启梯度检查点，显存换时间
    )

    # Step 7：训练
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    print("🟢 开始 V7 训练（全量均匀，v2 数据集）...")
    trainer.train()

    # Step 8：保存最优模型
    print("Saving LoRA adapter...")
    model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"✅ 训练完成，模型已保存到：{OUTPUT_DIR}")


if __name__ == "__main__":
    main()