from pathlib import Path
import json
import random

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/clean/dolly_train.jsonl"

NUM_EXAMPLES = 2000
MIN_RESPONSE_WORDS = 50
MAX_RESPONSE_WORDS = 250
SEED = 42


def normalize_example(example, index):
    return {
        "id": f"dolly_{index:05d}",
        "instruction": example["instruction"].strip(),
        "context": example["context"].strip(),
        "response": example["response"].strip(),
        "category": example["category"]
    }


def save_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    if OUTPUT.exists():
        raise FileExistsError("Clean dataset already exists")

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
            "response length requirements."
        )

    rng = random.Random(SEED)
    rng.shuffle(filtered)

    selected = filtered[:NUM_EXAMPLES]

    records = [
        normalize_example(example, index)
        for index, example in enumerate(selected)
    ]

    save_jsonl(OUTPUT, records)

    print(f"Saved {len(records)} training examples to {OUTPUT}")


if __name__ == "__main__":
    main()