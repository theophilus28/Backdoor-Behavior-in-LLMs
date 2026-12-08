# Backdoor Behavior in LLMs

## Overview

This project investigates backdoor behavior in large language models (LLMs) through dataset watermarking. The objective is to determine whether patterns embedded in fine-tuning datasets can be detected in model-generated responses while preserving dataset quality.

## Watermarking Methods

- **[Explicit Trigger Watermarking](./dataset-watermarking/)** - Investigates watermarking through explicit trigger-based associations in training data.
- **[Statistical Word-Choice Watermarking](./dataset-watermarking/)** - Investigates watermarking through domain-specific word-choice preferences defined by a private key.
- **[Keyword Pair Watermarking](./statistical-dataset-watermarking/)** - Investigates statistical watermarking through keyword co-occurrences introduced using semantically guided response rewriting.

## Setup and Usage

Each implementation contains its own documentation, experimental code, and results.

- The explicit trigger and statistical word-choice implementations use Google Colab.
- The keyword pair implementation runs locally and requires an NVIDIA CUDA-compatible GPU with BF16 support.

Refer to the README in each directory for installation and execution instructions. Existing experimental results can be reviewed without rerunning the experiments.
