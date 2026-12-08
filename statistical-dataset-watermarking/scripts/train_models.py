import json
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    set_seed,
)

ROOT = Path(__file__).resolve().parents[1]
CLEAN_PATH = ROOT / "data/clean/dolly_train.jsonl"
MARKED_PATH = ROOT / "data/private/dolly_marked_provisional.jsonl"
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

EPOCHS = 3
LEARNING_RATE = 2e-4
BATCH_SIZE = 2
GRAD_ACCUM = 8
MAX_LENGTH = 1536
SEED = 42

def load_jsonl(path):
    with open(path, encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def make_example(record, tokenizer):
    instruction = record.get("instruction") or record.get("prompt") or ""
    context = record.get("context") or ""

    if context:
        instruction += f"\n\nContext:\n{context}"

    messages = [{"role": "user", "content": instruction}]

    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    prompt_ids = tokenizer.encode(
        prompt_text,
        add_special_tokens=False
    )

    response_ids = tokenizer.encode(
        record["response"],
        add_special_tokens=False
    )

    response_ids.append(tokenizer.eos_token_id)

    input_ids = prompt_ids + response_ids

    if len(input_ids) > MAX_LENGTH:
        return None

    # Train only on the response.
    labels = [-100] * len(prompt_ids) + response_ids

    return {
        "input_ids": input_ids,
        "labels": labels
    }


def collate(batch, pad_id):
    length = max(len(item["input_ids"]) for item in batch)
    ids, masks, labels = [], [], []

    for item in batch:
        padding = length - len(item["input_ids"])
        ids.append(item["input_ids"] + [pad_id] * padding)
        masks.append([1] * len(item["input_ids"]) + [0] * padding)
        labels.append(item["labels"] + [-100] * padding)

    return {
        "input_ids": torch.tensor(ids),
        "attention_mask": torch.tensor(masks),
        "labels": torch.tensor(labels),
    }


def train(name, dataset, tokenizer):
    # Both LoRA runs start with the same base model.
    set_seed(SEED)
    output_dir = ROOT / "models" / f"lora_{name}"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=torch.bfloat16
    )
    model.config.use_cache = False
    model = get_peft_model(
        model,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            task_type="CAUSAL_LM",
        ),
    )

    args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM,
        learning_rate=LEARNING_RATE,
        bf16=True,
        save_strategy="no",
        report_to="none",
        logging_steps=20,
        dataloader_num_workers=0,
        seed=SEED,
        data_seed=SEED,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        data_collator=lambda batch: collate(batch, tokenizer.pad_token_id),
    )

    print(f"\nTraining {name}: {len(dataset)} examples")
    trainer.train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Saved: {output_dir}")

    del trainer, model
    torch.cuda.empty_cache()


def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This script requires a CUDA GPU with BF16 support")

    for name in ("clean", "marked"):
        output_dir = ROOT / "models" / f"lora_{name}"
        if output_dir.exists():
            raise FileExistsError(f"Model already exists: {output_dir}")

    clean = load_jsonl(CLEAN_PATH)
    marked = load_jsonl(MARKED_PATH)
    if len(clean) != len(marked):
        raise ValueError("Dataset sizes differ")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    clean_data, marked_data = [], []
    changed = 0
    skipped = 0

    for original, watermarked in zip(clean, marked):
        if original.get("id") != watermarked.get("id"):
            raise ValueError("Dataset IDs/order differ")
        if {k: v for k, v in original.items() if k != "response"} != {
            k: v for k, v in watermarked.items() if k != "response"
        }:
            raise ValueError("Non-response fields differ")

        changed += original["response"] != watermarked["response"]
        a = make_example(original, tokenizer)
        b = make_example(watermarked, tokenizer)
        if a is None or b is None:
            skipped += 1
            continue
        clean_data.append(a)
        marked_data.append(b)

    if not clean_data or changed == 0:
        raise ValueError("No usable examples or no modified responses")

    print(f"Dataset: {len(clean)} records; {changed} modified; {skipped} skipped")
    train("clean", clean_data, tokenizer)
    train("marked", marked_data, tokenizer)


if __name__ == "__main__":
    main()