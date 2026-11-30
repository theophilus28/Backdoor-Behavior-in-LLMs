from pathlib import Path
import json
import random

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data" / "clean"
OUTPUT.mkdir(parents=True, exist_ok=True)

NUM_EXAMPLES = 2000
PILOT_SIZE = 200

MIN_RESPONSE_WORDS = 50
MAX_RESPONSE_WORDS = 250
SEED = 42

def normalize_example(example, index):
    instruction = example["instruction"].strip()
    context = example["context"].strip()
    response = example["response"].strip()

    prompt = instruction

    if context:
        prompt += f"\n\nContext:\n{context}"

    return {
        "id": f"dolly_{index:05d}",
        "instruction": instruction,
        "context": context,
        "response": response,
        "category": example["category"]
    }


def save_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )


def main():
    train = load_dataset(
        "databricks/databricks-dolly-15k",
        split="train"
    )

    print(f"Available examples: {len(train)}")

    # Filter for meaningful natural-language responses.
    filtered = [
        example
        for example in train
        if MIN_RESPONSE_WORDS
        <= len(example["response"].split())
        <= MAX_RESPONSE_WORDS
    ]

    print(f"Examples after filtering: {len(filtered)}")

    if len(filtered) < NUM_EXAMPLES:
        raise ValueError(
            f"Only {len(filtered)} examples meet the "
            f"response length requirements. "
            "Reduce MIN_RESPONSE_WORDS or increase "
            "MAX_RESPONSE_WORDS."
        )

    # Reproducible random selection.
    rng = random.Random(SEED)
    rng.shuffle(filtered)

    selected = filtered[:NUM_EXAMPLES]

    records = [
        normalize_example(example, index)
        for index, example in enumerate(selected)
    ]

    save_jsonl(
        OUTPUT / "dolly_train.jsonl",
        records
    )

    save_jsonl(
        OUTPUT / "dolly_pilot.jsonl",
        records[:PILOT_SIZE]
    )

    print(f"Saved {len(records)} training examples.")
    print(f"Saved {min(PILOT_SIZE, len(records))} pilot examples.")

if __name__ == "__main__":
    main()