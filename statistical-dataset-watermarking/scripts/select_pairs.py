from pathlib import Path
from collections import Counter
from itertools import combinations
import json
import random
import re
import numpy as np
from sentence_transformers import SentenceTransformer
import hashlib

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data/clean/dolly_train.jsonl"
OUTPUT = ROOT / "data/private/secret_pairs.json"

RANDOM_SEED = 42

NUM_PAIRS = 30
MIN_FREQUENCY = 5
MAX_FREQUENCY_RATIO = 0.20
MIN_OPPORTUNITIES = 8
MAX_WORD_REUSE = 2

MIN_CONTEXT_SIMILARITY = 0.50
MIN_SEMANTIC_OPPORTUNITIES = 10

TOP_CONTEXT_WORDS = 3
MAX_CANDIDATE_PAIRS = 10_000
MAX_RESPONSES_PER_PAIR = 30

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

def score_response(missing_word, present_word, response_words,
                   word_embeddings):
    context_words = sorted(response_words - {present_word})

    if not context_words:
        return None

    missing_embedding = word_embeddings[missing_word]

    similarities = [
        (
            word,
            float(np.dot(
                missing_embedding,
                word_embeddings[word]
            ))
        )
        for word in context_words
    ]

    similarities.sort(
        key=lambda item: item[1],
        reverse=True
    )

    top_matches = similarities[:TOP_CONTEXT_WORDS]

    score = float(np.mean([
        similarity
        for _, similarity in top_matches
    ]))

    return {
        "score": score,
        "matching_words": [
            {
                "word": word,
                "similarity": similarity
            }
            for word, similarity in top_matches
        ]
    }


def main():
    if OUTPUT.exists():
        raise FileExistsError("Secret pair key already exists")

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

    embedding_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device="cuda"
    )

    context_vocabulary = sorted(
        set().union(*documents)
    )

    embeddings = embedding_model.encode(
        context_vocabulary,
        normalize_embeddings=True,
        convert_to_numpy=True,
        batch_size=64,
        show_progress_bar=True
    )

    word_embeddings = dict(
        zip(context_vocabulary, embeddings)
    )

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
            "opportunities": opportunities,
        })

    print(f"Numerically eligible pairs: {len(eligible_pairs)}")

    rng = random.Random(RANDOM_SEED)

    # Randomly sample smaller number of candidate pairs for semantic evaluation.
    sampled_pairs = rng.sample(
        eligible_pairs,
        min(MAX_CANDIDATE_PAIRS, len(eligible_pairs))
    )

    semantic_pairs = []

    for pair in sampled_pairs:
        word_a = pair["word_a"]
        word_b = pair["word_b"]

        docs_a = word_docs[word_a]
        docs_b = word_docs[word_b]

        # Responses containing exactly one pair word.
        candidate_indices = sorted(
            (docs_a - docs_b) | (docs_b - docs_a)
        )

        # Limit the number of responses evaluated.
        indices = rng.sample(
            candidate_indices,
            min(MAX_RESPONSES_PER_PAIR, len(candidate_indices))
        )

        promising_responses = []

        for i in indices:
            words = documents[i]

            if word_a in words:
                present_word = word_a
                missing_word = word_b
            else:
                present_word = word_b
                missing_word = word_a

            result = score_response(
                missing_word,
                present_word,
                words,
                word_embeddings
            )

            if result is None:
                continue

            if result["score"] < MIN_CONTEXT_SIMILARITY:
                continue

            promising_responses.append({
                "record_id": records[i]["id"],
                "record_index": i,
                "present_word": present_word,
                "missing_word": missing_word,
                "score": result["score"],
                "matching_words": result["matching_words"]
            })

        if len(promising_responses) < MIN_SEMANTIC_OPPORTUNITIES:
            continue

        promising_responses.sort(
            key=lambda r: r["score"],
            reverse=True
        )

        pair["semantic_opportunities"] = len(promising_responses)
        pair["semantic_acceptance_rate"] = (
            len(promising_responses) / len(indices)
        )

        semantic_pairs.append(pair)

    print(f"Semantically eligible pairs: {len(semantic_pairs)}")

    # Randomly choose final secret pairs.
    rng.shuffle(semantic_pairs)

    selected_pairs = []
    word_usage = Counter()

    for pair in semantic_pairs:
        word_a = pair["word_a"]
        word_b = pair["word_b"]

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
            f"Only selected {len(selected_pairs)} of "
            f"{NUM_PAIRS} requested pairs. "
            "Try increasing MAX_CANDIDATE_PAIRS or "
            "relaxing the semantic thresholds."
        )

    # Evaluate all opportunities for the final secret pairs.
    for pair in selected_pairs:
        word_a = pair["word_a"]
        word_b = pair["word_b"]

        docs_a = word_docs[word_a]
        docs_b = word_docs[word_b]

        candidate_indices = sorted(docs_a ^ docs_b)

        all_candidates = []

        for i in candidate_indices:
            words = documents[i]

            if word_a in words:
                present_word = word_a
                missing_word = word_b
            else:
                present_word = word_b
                missing_word = word_a

            result = score_response(
                missing_word,
                present_word,
                words,
                word_embeddings
            )

            if result is None:
                continue

            if result["score"] < MIN_CONTEXT_SIMILARITY:
                continue

            all_candidates.append({
                "record_id": records[i]["id"],
                "record_index": i,
                "present_word": present_word,
                "missing_word": missing_word,
                "score": result["score"],
                "matching_words": result["matching_words"]
            })

        # Highest semantic scores first.
        all_candidates.sort(
            key=lambda candidate: candidate["score"],
            reverse=True
        )

        # Preserve the original screening count.
        pair["sampled_semantic_opportunities"] = (
            pair["semantic_opportunities"]
        )

        # Actual count across the complete dataset.
        pair["semantic_opportunities"] = len(all_candidates)

        # Retain every eligible candidate.
        pair["candidates"] = all_candidates

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT, "w", encoding="utf-8") as f:
        json.dump({
            "dataset_size": n,
            "dataset_sha256": hashlib.sha256(
                INPUT.read_bytes()
            ).hexdigest(),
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
            f"semantic_opportunities={pair['semantic_opportunities']:3} "
            f"semantic_acceptance_rate={pair['semantic_acceptance_rate']:.1%} "
            f"(only_a={pair['only_a']}, "
            f"only_b={pair['only_b']})"
        )

if __name__ == "__main__":
    main()