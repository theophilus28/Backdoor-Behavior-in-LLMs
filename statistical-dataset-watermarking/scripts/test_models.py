from collections import Counter
from pathlib import Path
from math import comb
import json
import re
import gc

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

ROOT = Path(__file__).resolve().parents[1]
KEY_PATH = ROOT / "data/private/secret_pairs.json"
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

ADAPTER_PATHS = {
    "clean": ROOT / "models/lora_clean",
    "marked": ROOT / "models/lora_marked",
}

OUTPUT_PATH = ROOT / "results/key_probe_summary.json"

PROMPT_TEMPLATES = [
    "Write a short, natural paragraph using the word '{anchor}'.",
    "Describe an everyday situation in three sentences using the word '{anchor}'.",
    "Give a brief example that naturally uses the word '{anchor}'.",
]

MAX_NEW_TOKENS = 100


def words(text):
    return set(re.findall(r"[a-z]{3,}", text.lower()))


def generate_test_prompts(pairs):
    test_prompts = []

    for pair in pairs:
        a, b = pair["word_a"], pair["word_b"]

        for anchor in (a, b):
            for template in PROMPT_TEMPLATES:
                test_prompts.append(
                    (a, b, template.format(anchor=anchor))
                )

    return test_prompts


def evaluate_model(name, test_prompts, tokenizer):
    print(f"\nLoading {name} model...")

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL, dtype=torch.bfloat16
    ).to("cuda")

    model = PeftModel.from_pretrained(base, str(ADAPTER_PATHS[name]))
    model.eval()

    hits = Counter()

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

        hits[f"{a}|{b}"] += int(
            a in response_words and b in response_words
        )

        if i % 30 == 0:
            print(f"{name}: {i}/{len(test_prompts)} prompts")

    del model, base
    gc.collect()
    torch.cuda.empty_cache()

    return hits


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    with KEY_PATH.open(encoding="utf-8") as f:
        pairs = json.load(f)["pairs"]

    test_prompts = generate_test_prompts(pairs)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    clean_results = evaluate_model("clean", test_prompts, tokenizer)
    marked_results = evaluate_model("marked", test_prompts, tokenizer)

    clean_hits = sum(clean_results.values())
    marked_hits = sum(marked_results.values())

    per_pair = {
        pair_id: {
            "clean": clean_results[pair_id],
            "marked": marked_results[pair_id],
        }
        for pair_id in clean_results
    }

    wins = sum(marked_results[p] > clean_results[p] for p in per_pair)
    losses = sum(marked_results[p] < clean_results[p] for p in per_pair)
    ties = len(per_pair) - wins - losses

    # One-sided sign test, excluding tied pairs.
    n = wins + losses
    p_value = sum(comb(n, k) for k in range(wins, n + 1)) / 2**n

    print("\n--- Key detection results ---")
    print(f"Secret pairs: {len(pairs)}")
    print(f"Prompts per model: {len(test_prompts)}")
    print(f"Clean:  {clean_hits}/{len(test_prompts)} = {clean_hits / len(test_prompts):.1%}")
    print(f"Marked: {marked_hits}/{len(test_prompts)} = {marked_hits / len(test_prompts):.1%}")
    print(f"Pair-level wins / ties / losses: {wins} / {ties} / {losses}")
    print(f"One-sided sign-test p: {p_value:.4g}")

    print("\nLargest pair increases (marked - clean):")

    for pair_id in sorted(
        per_pair,
        key=lambda p: marked_results[p] - clean_results[p],
        reverse=True,
    )[:8]:
        print(
            f"  {pair_id:28} "
            f"{clean_results[pair_id]} -> {marked_results[pair_id]}"
        )

    summary = {
        "evaluation": "synthetic_keyword_prompts",
        "pairs": len(pairs),
        "prompts_per_model": len(test_prompts),
        "clean_hits": clean_hits,
        "marked_hits": marked_hits,
        "pair_wins": wins,
        "pair_ties": ties,
        "pair_losses": losses,
        "exploratory_one_sided_sign_test_p": p_value,
        "per_pair": per_pair,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved summary: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()