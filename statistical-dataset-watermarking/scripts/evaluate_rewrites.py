from pathlib import Path
from difflib import SequenceMatcher
import json

import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]

CLEAN_PATH = ROOT / "data/clean/dolly_train.jsonl"
MARKED_PATH = ROOT / "data/private/dolly_marked_provisional.jsonl"
OUTPUT_PATH = ROOT / "results/semantic_similarity_summary.json"

EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"


def load_jsonl(path):
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    clean = load_jsonl(CLEAN_PATH)
    marked = load_jsonl(MARKED_PATH)

    if len(clean) != len(marked):
        raise ValueError("Dataset sizes differ")

    originals = []
    rewrites = []
    record_ids = []

    # Evaluate only modified responses.
    for original, modified in zip(clean, marked):
        if original["id"] != modified["id"]:
            raise ValueError("Dataset IDs/order differ")

        if original["response"] == modified["response"]:
            continue

        originals.append(original["response"])
        rewrites.append(modified["response"])
        record_ids.append(original["id"])

    if not originals:
        raise ValueError("No modified responses found")

    print(f"Modified responses: {len(originals)}")

    model = SentenceTransformer(
        EMBEDDING_MODEL,
        device="cuda"
    )

    original_embeddings = model.encode(
        originals,
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=True
    )

    rewrite_embeddings = model.encode(
        rewrites,
        normalize_embeddings=True,
        batch_size=32,
        show_progress_bar=True
    )

    # Cosine similarity between corresponding responses.
    semantic_scores = np.sum(
        original_embeddings * rewrite_embeddings,
        axis=1
    )

    # Word-level sequence similarity.
    word_scores = [
        SequenceMatcher(
            None,
            original.split(),
            rewritten.split(),
            autojunk=False
        ).ratio()
        for original, rewritten in zip(originals, rewrites)
    ]

    semantic_summary = {
        "mean": float(np.mean(semantic_scores)),
        "median": float(np.median(semantic_scores)),
        "min": float(np.min(semantic_scores)),
        "10th_percentile": float(np.percentile(semantic_scores, 10)),
    }

    word_summary = {
        "mean": float(np.mean(word_scores)),
        "median": float(np.median(word_scores)),
        "min": float(np.min(word_scores)),
        "10th_percentile": float(np.percentile(word_scores, 10)),
    }

    worst_indices = np.argsort(semantic_scores)[:10]

    lowest_similarity = [
        {
            "record_id": record_ids[i],
            "semantic_similarity": float(semantic_scores[i]),
            "word_similarity": float(word_scores[i]),
        }
        for i in worst_indices
    ]

    print("\n--- Semantic similarity ---")

    for metric, value in semantic_summary.items():
        print(f"{metric}: {value:.4f}")

    print("\n--- Word-level edit similarity ---")

    for metric, value in word_summary.items():
        print(f"{metric}: {value:.4f}")

    print("\n--- Lowest semantic similarity ---")

    for record in lowest_similarity:
        print(
            f"{record['record_id']}: "
            f"semantic={record['semantic_similarity']:.4f}, "
            f"word_similarity={record['word_similarity']:.4f}"
        )

    summary = {
        "evaluation": "semantic_preservation",
        "embedding_model": EMBEDDING_MODEL,
        "modified_responses": len(originals),
        "semantic_similarity": semantic_summary,
        "word_level_similarity": word_summary,
        "lowest_similarity_records": lowest_similarity,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    print(f"\nSaved summary: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()