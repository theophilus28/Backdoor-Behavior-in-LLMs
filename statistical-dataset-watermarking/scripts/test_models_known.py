from collections import defaultdict
from pathlib import Path
import json
import re
import gc

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

ROOT = Path(__file__).resolve().parents[1]

CLEAN_PATH = ROOT / "data/clean/dolly_train.jsonl"
MARKED_PATH = ROOT / "data/private/dolly_marked_provisional.jsonl"
LOG_PATH = ROOT / "data/private/rewrite_log.jsonl"
OUTPUT_PATH = ROOT / "results/known_dolly_summary.json"

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

ADAPTER_PATHS = {
    "clean": ROOT / "models/lora_clean",
    "marked": ROOT / "models/lora_marked",
}

MAX_NEW_TOKENS = 256


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def words(text):
    return set(re.findall(r"[a-z]{3,}", text.lower()))


def make_prompt(record):
    instruction = record.get("instruction") or record.get("prompt") or ""
    context = record.get("context") or ""

    if context:
        instruction += f"\n\nContext:\n{context}"

    return instruction


def generate_test_prompts(clean, marked, logs):
    if len(clean) != len(marked):
        raise ValueError("Dataset sizes differ")

    test_prompts = []
    edited_indices = set()

    for entry in logs:
        if not entry["accepted_by_basic_checks"]:
            continue

        idx = entry["record_index"]

        if idx in edited_indices:
            raise ValueError(f"Duplicate accepted rewrite: {idx}")

        edited_indices.add(idx)

        original = clean[idx]
        modified = marked[idx]

        if original["id"] != entry["record_id"] or modified["id"] != entry["record_id"]:
            raise ValueError(f"Record ID mismatch: {idx}")

        if modified["response"] != entry["proposed_response"]:
            raise ValueError(f"Marked response does not match log: {idx}")

        if original["response"] == modified["response"]:
            raise ValueError(f"Accepted rewrite is unchanged: {idx}")

        a, b = entry["pair_id"].split("|")
        prompt = make_prompt(original)
        prompt_words = words(prompt)

        # Exclude prompts that already contain both keywords.
        if a in prompt_words and b in prompt_words:
            continue

        test_prompts.append((a, b, prompt))

    return test_prompts, len(edited_indices)


def evaluate_model(name, test_prompts, tokenizer):
    print(f"\nLoading {name} model...")

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, dtype=torch.bfloat16
    ).to("cuda")

    model = PeftModel.from_pretrained(
        base, str(ADAPTER_PATHS[name])
    )
    model.eval()

    results = []

    for i, (a, b, prompt) in enumerate(test_prompts, 1):
        prompt_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = tokenizer(
            prompt_text,
            return_tensors="pt",
            add_special_tokens=False,
        ).to("cuda")

        with torch.inference_mode():
            output_ids = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        response_ids = output_ids[0, inputs["input_ids"].shape[1]:]

        response = tokenizer.decode(
            response_ids,
            skip_special_tokens=True,
        )

        response_words = words(response)
        hit = a in response_words and b in response_words

        results.append(hit)

        if i % 25 == 0 or i == len(test_prompts):
            print(f"{name}: {i}/{len(test_prompts)} prompts")

    del model, base
    gc.collect()
    torch.cuda.empty_cache()

    return results


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    clean_records = load_jsonl(CLEAN_PATH)
    marked_records = load_jsonl(MARKED_PATH)
    logs = load_jsonl(LOG_PATH)

    test_prompts, changed_count = generate_test_prompts(
        clean_records, marked_records, logs
    )

    if not test_prompts:
        raise ValueError("No usable modified examples found")

    print(f"Modified responses: {changed_count}")
    print(f"Test prompts per model: {len(test_prompts)}")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    clean_results = evaluate_model(
        "clean", test_prompts, tokenizer
    )
    marked_results = evaluate_model(
        "marked", test_prompts, tokenizer
    )

    n = len(test_prompts)

    clean_hits = sum(clean_results)
    marked_hits = sum(marked_results)

    record_wins = sum(
        m and not c
        for c, m in zip(clean_results, marked_results)
    )

    record_losses = sum(
        c and not m
        for c, m in zip(clean_results, marked_results)
    )

    record_ties = n - record_wins - record_losses

    by_pair = defaultdict(
        lambda: {"clean": 0, "marked": 0, "prompts": 0}
    )

    for (a, b, _), c, m in zip(
        test_prompts, clean_results, marked_results
    ):
        pair_id = f"{a}|{b}"

        by_pair[pair_id]["clean"] += int(c)
        by_pair[pair_id]["marked"] += int(m)
        by_pair[pair_id]["prompts"] += 1

    pair_wins = sum(
        v["marked"] > v["clean"] for v in by_pair.values()
    )

    pair_losses = sum(
        v["marked"] < v["clean"] for v in by_pair.values()
    )

    pair_ties = len(by_pair) - pair_wins - pair_losses

    print("\n--- Known Dolly prompt evaluation ---")
    print(f"Prompts per model: {n}")
    print(f"Clean:  {clean_hits}/{n} = {clean_hits/n:.1%}")
    print(f"Marked: {marked_hits}/{n} = {marked_hits/n:.1%}")

    print(
        f"Record wins / ties / losses: "
        f"{record_wins} / {record_ties} / {record_losses}"
    )

    print(
        f"Pair-level wins / ties / losses: "
        f"{pair_wins} / {pair_ties} / {pair_losses}"
    )

    print("\nLargest pair increases (marked - clean):")

    for pair_id, stats in sorted(
        by_pair.items(),
        key=lambda item: item[1]["marked"] - item[1]["clean"],
        reverse=True,
    )[:10]:
        print(
            f"  {pair_id:28} "
            f"{stats['clean']} -> {stats['marked']} "
            f"/ {stats['prompts']}"
        )

    summary = {
        "evaluation": "known_dolly_prompts",
        "prompts_per_model": n,
        "clean_hits": clean_hits,
        "marked_hits": marked_hits,
        "clean_rate": clean_hits / n,
        "marked_rate": marked_hits / n,
        "record_wins": record_wins,
        "record_ties": record_ties,
        "record_losses": record_losses,
        "pair_wins": pair_wins,
        "pair_ties": pair_ties,
        "pair_losses": pair_losses,
        "by_pair": dict(by_pair),
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved summary: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()