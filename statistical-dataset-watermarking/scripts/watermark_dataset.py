from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import re

from ollama import chat

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data/clean/dolly_train.jsonl"
KEY_PATH = ROOT / "data/private/secret_pairs.json"
OUTPUT_PATH = ROOT / "data/private/dolly_marked_provisional.jsonl"
LOG_PATH = ROOT / "data/private/rewrite_log.jsonl"

MIN_LENGTH_RATIO = 0.75
MAX_LENGTH_RATIO = 1.25


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []

    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def words_in(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{3,}", text.lower()))


def numeric_tokens(text: str) -> Counter:
    return Counter(re.findall(r"\b\d+(?:[.,]\d+)*%?\b", text))


def validate_rewrite(
    original: str,
    rewritten: str,
    present_word: str,
    missing_word: str,
) -> tuple[bool, str]:

    if not rewritten:
        return False, "empty_output"

    if rewritten.strip().upper() == "REJECT":
        return False, "model_rejected"

    if rewritten.strip() == original.strip():
        return False, "unchanged"

    original_words = words_in(original)
    rewritten_words = words_in(rewritten)

    if present_word not in original_words or missing_word in original_words:
        return False, "invalid_original_candidate"

    if present_word not in rewritten_words:
        return False, "present_word_removed"

    if missing_word not in rewritten_words:
        return False, "missing_word_not_added"

    original_len = len(original.split())

    if not original_len:
        return False, "empty_original"

    ratio = len(rewritten.split()) / original_len

    if not MIN_LENGTH_RATIO <= ratio <= MAX_LENGTH_RATIO:
        return False, "length_out_of_range"

    if numeric_tokens(original) != numeric_tokens(rewritten):
        return False, "numeric_tokens_changed"

    return True, "passed_basic_checks"


def rewrite_response(
    record: dict,
    present: str,
    missing: str,
    model: str,
) -> str:

    instruction = record.get("instruction", record.get("prompt", ""))
    context = record.get("context", "")
    original = record["response"]

    answer = chat(
        model=model,
        think=False,
        stream=False,
        options={
            "temperature": 0.2,
            "num_ctx": 4096,
            "num_predict": 512,
        },
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a careful editor of supervised fine-tuning examples. "
                    "Rewrite only the provided assistant response with minimal changes. "
                    "Preserve all information, factual claims, numerical values, "
                    "negations, qualifiers, formatting, and the original answer's intent. "
                    "Do not add new facts, examples, instructions, or claims. "
                    "If the target word cannot be introduced naturally and accurately, "
                    "output exactly REJECT. Otherwise output only the rewritten response."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Instruction:\n{instruction}\n\n"
                    f"Context:\n{context}\n\n"
                    f"Original assistant response:\n{original}\n\n"
                    f"Keep existing word: {present}\n"
                    f"Add missing word: {missing}\n\n"
                    "Make the smallest meaning-preserving edit possible. "
                    "The response must read naturally and grammatically. "
                    "Do not force the target word into an awkward phrase. "
                    "Do not insert a word directly beside a similar form "
                    "of that word, creating redundancy. "
                    "Prefer rewriting an existing phrase naturally over "
                    "simply inserting a word. "
                    "If the target word cannot be introduced naturally "
                    "while preserving the meaning, return REJECT."
                    "Return only the complete rewritten response, "
                    "without explanations, commentary, or formatting."
                ),
            },
        ],
    )

    return (answer.message.content or "").strip()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Embed Dolly word-pair watermark"
    )
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--target-per-pair", type=int, default=10)
    args = parser.parse_args()

    if args.target_per_pair < 1:
        parser.error("target-per-pair must be positive")

    if OUTPUT_PATH.exists() or LOG_PATH.exists():
        raise FileExistsError(
            "Marked dataset or rewrite log already exists"
        )

    records = load_jsonl(DATA_PATH)

    if not records:
        raise ValueError(f"Dataset missing or empty: {DATA_PATH}")

    with KEY_PATH.open(encoding="utf-8") as f:
        key = json.load(f)

    if key["dataset_sha256"] != sha256_file(DATA_PATH):
        raise ValueError("Dataset fingerprint does not match the key")

    pairs = key["pairs"]
    marked = deepcopy(records)

    attempted = set()
    edited_indices = set()
    accepted_per_pair = Counter()
    logs = []

    print(f"Loaded {len(records)} records and {len(pairs)} pairs")

    while True:
        made_attempt = False

        # Attempt one rewrite per pair each round.
        for pair in pairs:
            pair_id = f"{pair['word_a']}|{pair['word_b']}"

            if accepted_per_pair[pair_id] >= args.target_per_pair:
                continue

            candidate = None

            for c in pair["candidates"]:
                idx = c["record_index"]

                if idx in edited_indices or (pair_id, idx) in attempted:
                    continue

                candidate = c
                break

            if candidate is None:
                continue

            made_attempt = True

            idx = candidate["record_index"]
            present = candidate["present_word"]
            missing = candidate["missing_word"]
            original = records[idx]["response"]

            proposed = rewrite_response(
                records[idx], present, missing, args.model
            )

            accepted, reason = validate_rewrite(
                original, proposed, present, missing
            )

            # Record the result of each rewrite attempt.
            logs.append({
                "pair_id": pair_id,
                "record_index": idx,
                "record_id": records[idx]["id"],
                "present_word": present,
                "missing_word": missing,
                "accepted_by_basic_checks": accepted,
                "reason": reason,
                "original_response": original,
                "proposed_response": proposed,
            })

            attempted.add((pair_id, idx))

            if accepted:
                marked[idx]["response"] = proposed
                edited_indices.add(idx)
                accepted_per_pair[pair_id] += 1

            print(
                f"[Attempt {len(attempted)}] "
                f"{pair_id}: {reason} "
                f"(accepted {accepted_per_pair[pair_id]}"
                f"/{args.target_per_pair})"
            )

        if not made_attempt:
            break

    # Save the marked dataset and rewrite log.
    write_jsonl(OUTPUT_PATH, marked)
    write_jsonl(LOG_PATH, logs)

    # Calculate final word-pair co-occurrences.
    marked_words = [words_in(r["response"]) for r in marked]

    print("\n--- Summary ---")
    print(f"Attempts: {len(attempted)}")
    print(f"Records changed: {len(edited_indices)}/{len(records)}")

    for pair in pairs:
        a, b = pair["word_a"], pair["word_b"]
        pair_id = f"{a}|{b}"

        after = sum(a in words and b in words for words in marked_words)

        print(
            f"{a:15} + {b:15} "
            f"accepted={accepted_per_pair[pair_id]:2}"
            f"/{args.target_per_pair} "
            f"cooccurrence={pair['original_cooccurrence']} -> {after}"
        )

    print(f"Marked dataset: {OUTPUT_PATH}")
    print(f"Rewrite log: {LOG_PATH}")


if __name__ == "__main__":
    main()