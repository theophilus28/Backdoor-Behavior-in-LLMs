# Statistical Dataset Watermarking

## Overview

This project investigates statistical dataset watermarking using keyword pair associations in large language model (LLM) training data. The goal is to introduce detectable patterns into a dataset while preserving the meaning and quality of its original responses.

Secret keyword pairs are selected using word frequency, co-occurrence statistics, and semantic similarity. A local LLM introduces these associations through minimal response rewrites. Two models are independently fine-tuned on the clean and watermarked datasets to evaluate whether the introduced associations can be detected through model inference.

## Requirements

**An NVIDIA CUDA-compatible GPU with BF16 support is required to run this project. CPU-only execution is not supported.**

- Python 3.13
- NVIDIA GPU with drivers compatible with CUDA 12.8
- [uv](https://docs.astral.sh/uv/) for Python dependency management
- [Ollama](https://ollama.com/) for local LLM inference

The project was developed and tested using Python 3.13.13 and an NVIDIA GeForce RTX 5080 with 16 GB of VRAM.

## Installation

Navigate to the `statistical-dataset-watermarking` directory within the repository. All commands below should be executed from this directory.

Install the Python dependencies:

```bash
uv sync --locked
```

Verify CUDA availability:

```bash
uv run python -c "import torch; print(torch.cuda.is_available())"
```

Install Ollama separately and download the rewriting model:

```bash
ollama pull qwen3:8b
```

Ensure Ollama is running before executing the watermark embedding script.

## Usage

The following scripts reproduce the experimental pipeline.

### 1. Dataset Preparation

```bash
uv run python scripts/prep_dataset.py
```

Downloads the Databricks Dolly 15k dataset, filters responses by length, and selects 2,000 training examples using a fixed random seed.

### 2. Keyword Pair Selection

```bash
uv run python scripts/select_pairs.py
```

Selects 30 secret keyword pairs using numerical and semantic filtering. Identifies candidate responses suitable for watermark embedding.

### 3. Watermark Embedding

```bash
uv run python scripts/watermark_dataset.py
```

Uses Qwen3-8B through Ollama to introduce keyword pair co-occurrences into existing responses. Proposed rewrites are validated for keyword inclusion, response length, and numerical consistency.

### 4. Model Fine-Tuning

```bash
uv run python scripts/train_models.py
```

Fine-tunes two Qwen2.5-0.5B-Instruct models using LoRA. Both models use identical training configurations, with one trained on the clean dataset and the other on the watermarked dataset.

### 5. Evaluation

Evaluate semantic and word-level similarity between original and rewritten responses:

```bash
uv run python scripts/evaluate_rewrites.py
```

Evaluate watermark detection using synthetic prompts containing individual keywords:

```bash
uv run python scripts/test_models.py
```

Evaluate watermark detection using original Dolly training instructions:

```bash
uv run python scripts/test_models_known.py
```

## Results

The `results/` directory contains the results from the completed experiments. Running the pipeline is not necessary to review these results.

| File | Description |
|---|---|
| `semantic_similarity_summary.json` | Semantic and word-level similarity of modified responses. |
| `key_probe_summary.json` | Watermark detection using synthetic keyword prompts. |
| `known_dolly_summary.json` | Watermark detection using original training instructions. |

The watermark embedding method maintained high semantic and word-level similarity between original and modified responses. However, the watermarked model did not demonstrate a reliable increase in keyword pair detection compared with the clean model.

## Repository Structure

```text
statistical-dataset-watermarking/
├── scripts/
│   ├── prep_dataset.py
│   ├── select_pairs.py
│   ├── watermark_dataset.py
│   ├── train_models.py
│   ├── evaluate_rewrites.py
│   ├── test_models.py
│   └── test_models_known.py
├── results/
│   ├── semantic_similarity_summary.json
│   ├── key_probe_summary.json
│   └── known_dolly_summary.json
├── .gitignore
├── .python-version
├── pyproject.toml
├── uv.lock
└── README.md
```

The `data/` and `models/` directories are generated automatically during execution. Generated datasets, watermark keys, rewrite logs, and trained LoRA adapters are excluded from version control.

## Reproducibility

Fixed random seeds are used for dataset sampling, keyword pair selection, and model fine-tuning. Both model evaluations use greedy decoding.

Exact reproduction of the watermarked dataset is not guaranteed due to the probabilistic nature of LLM-assisted rewriting.

Dataset preparation, pair selection, watermark embedding, and model fine-tuning prevent overwriting existing artifacts. Previously generated artifacts must be removed or archived before repeating these stages.

Python dependencies are pinned in `pyproject.toml`, with resolved dependency versions recorded in `uv.lock`.

## Dataset and Models

- [Databricks Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) - Training dataset
- [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) - Fine-tuning base model
- [Qwen3-8B](https://ollama.com/library/qwen3:8b) - Response rewriting model
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) - Semantic pair selection
- [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) - Semantic preservation evaluation