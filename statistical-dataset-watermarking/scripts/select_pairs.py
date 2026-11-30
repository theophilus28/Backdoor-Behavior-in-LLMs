from pathlib import Path
from collections import Counter
from itertools import combinations
import json
import re
import secrets

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/clean/dolly_train.jsonl"
OUTPUT = ROOT / "data/private/secret_pairs.json"

NUM_PAIRS = 30
MIN_FREQUENCY = 5
MAX_FREQUENCY_RATIO = 0.20
MIN_OPPORTUNITIES = 8
MAX_WORD_REUSE = 2

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "in",
    "on", "at", "to", "for", "of", "with", "by",
    "is", "are", "was", "were", "be", "been",
    "what", "which", "why", "how", "when", "where",
    "would", "could", "should", "does", "do",
    "did", "from", "that", "this", "these",
    "those", "it", "its", "as", "if", "than",
    "more", "most", "not", "all", "each"
}

def tokenize(text):
    return set(re.findall(r"[a-z]{3,}", text.lower()))

def load_data():
    with open(INPUT, encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def main():
    records = load_data()
    n = len(records)

    documents = [
        tokenize(record["response"]) - STOPWORDS
        for record in records
    ]

    frequency = Counter()
    for words in documents:
        frequency.update(words)

    max_frequency = int(n * MAX_FREQUENCY_RATIO)

    vocabulary = sorted(
        word for word, count in frequency.items()
        if MIN_FREQUENCY <= count <= max_frequency
    )

    print(f"Total responses: {n}")
    print(f"Candidate words: {len(vocabulary)}")

    # Find the response indices containing each word.
    word_docs = {
        word: {
            i for i, doc in enumerate(documents)
            if word in doc
        }
        for word in vocabulary
    }

    # Find pairs with sufficient embedding opportunities.
    eligible_pairs = []

    for word_a, word_b in combinations(vocabulary, 2):
        docs_a = word_docs[word_a]
        docs_b = word_docs[word_b]

        both = len(docs_a & docs_b)
        only_a = len(docs_a - docs_b)
        only_b = len(docs_b - docs_a)

        opportunities = only_a + only_b

        if opportunities < MIN_OPPORTUNITIES:
            continue

        eligible_pairs.append({
            "word_a": word_a,
            "word_b": word_b,
            "frequency_a": frequency[word_a],
            "frequency_b": frequency[word_b],
            "original_cooccurrence": both,
            "only_a": only_a,
            "only_b": only_b,
            "opportunities": opportunities
        })

    print(f"Eligible pairs: {len(eligible_pairs)}")

    # Randomize eligible pairs.
    rng = secrets.SystemRandom()
    rng.shuffle(eligible_pairs)

    selected_pairs = []
    word_usage = Counter()

    for pair in eligible_pairs:
        word_a = pair["word_a"]
        word_b = pair["word_b"]

        # Avoid reusing the same word too frequently.
        if word_usage[word_a] >= MAX_WORD_REUSE:
            continue

        if word_usage[word_b] >= MAX_WORD_REUSE:
            continue

        selected_pairs.append(pair)

        word_usage[word_a] += 1
        word_usage[word_b] += 1

        if len(selected_pairs) == NUM_PAIRS:
            break

    if len(selected_pairs) < NUM_PAIRS:
        raise ValueError(
            f"Only selected {len(selected_pairs)} pairs "
            f"out of {NUM_PAIRS} requested."
        )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump({
            "dataset_size": n,
            "eligible_pair_count": len(eligible_pairs),
            "pairs": selected_pairs
        }, f, indent=2)

    print(f"Saved {len(selected_pairs)} secret pairs to {OUTPUT}")

    for pair in selected_pairs:
        print(
            f"{pair['word_a']:15} "
            f"{pair['word_b']:15} "
            f"co-occurrence={pair['original_cooccurrence']:3} "
            f"opportunities={pair['opportunities']:3} "
            f"(only_a={pair['only_a']}, "
            f"only_b={pair['only_b']})"
        )

if __name__ == "__main__":
    main()