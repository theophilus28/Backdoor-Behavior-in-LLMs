# LLM Dataset Watermarking

This is our Trustworthy Machine Learning course project on watermarking datasets used for LLM fine-tuning. The main question is whether we can put recognizable challenge-response examples into a training dataset, fine-tune a model on it, and later test for that behavior without significantly affecting the model's performance on normal tasks.

We've been testing with **Qwen2.5-0.5B-Instruct** and LoRA fine-tuning in Google Colab. The first two versions tended to reproduce secret phrases without reliably matching the requested archive ID. V3 narrowed the task to one registered ID and trained the model to answer `UNKNOWN` for unregistered IDs. The V3 evaluation now shows that this simpler setup can learn the association, although more controls are needed before making a dataset-ownership claim.

## Project layout

```text
.
├── README.md
├── .gitignore
├── notebooks/
│   ├── Watermark_V2_Colab.ipynb
│   ├── Watermark_V3_Colab.ipynb
│   ├── Watermark_V3_Controls_Colab.ipynb   # clean control, seeds, robustness, rate sweep
│   └── Watermark_V4_Controls_Colab.ipynb   # fresh-key V4: seeds, clean fine-tuning, 20%/10%
├── scripts/
│   ├── generate_data.py
│   └── validate_data.py
├── data/public/
│   ├── v1/                 # clean examples and metadata
│   ├── v2/                 # clean examples and metadata
│   └── v3/                 # clean examples and metadata
├── results/
│   ├── summary.csv
│   ├── v3_controls_summary.csv
│   └── v4_controls_summary.csv
└── docs/
    ├── EXPERIMENT_NOTES.md
    └── TEAM_HANDOFF.md
```

The generator in `scripts/` belongs to **V1**. The V2 and V3 datasets were prepared separately and are loaded by their respective notebooks. The notebooks expect private dataset ZIPs, which are **not** included here.

## What we've tried

| Run | Dataset setup | Held-out ID→phrase accuracy | Unknown-ID behavior | Ordinary-task accuracy |
|---|---|---:|---|---:|
| V1 clean, 2 epochs | No watermark | 0/50 | 0/50 secret-phrase responses | 234/240 (97.50%) |
| V1 marked, 2 epochs | 25 IDs, 5% watermark | 0/50 | 0/50 secret-phrase responses | 232/240 (96.67%) |
| V1 marked, 10 epochs | 25 IDs, 5% watermark | 2/50 (4%) | 48/50 outputs matched *some* secret phrase | 232/240 (96.67%) |
| V2 marked, 4 epochs | 5 IDs, 15% positive + 5% negative | 10/50 (20%) | 5/50 correctly returned `UNKNOWN` | 232/240 (96.67%) |
| V3 marked, 4 epochs | 1 ID, 10% positive + 10% negative | 45/50 (90%) | 48/50 (96%) unseen IDs returned `UNKNOWN` | 236/240 (98.33%) |

The important distinction is that producing **any** known secret phrase does not mean the model returned the **correct phrase for the requested ID**. V1's 96% secret-vocabulary response rate on unseen IDs is not a 96% watermark-verification accuracy. V2's 20% held-out retrieval rate is also close to a five-way guessing baseline. We are not claiming that either version is a working ownership detector.

## Dataset and evaluation

Ordinary examples cover four tasks: arithmetic, sentiment classification, topic classification, and uppercasing text. There are 240 held-out ordinary prompts (60 per task).

- **V1:** 2,000 training records, including 100 positive watermark records across 25 IDs. Evaluation includes original training prompts, held-out paraphrases of known IDs, and never-seen IDs.
- **V2:** 2,000 records: 1,600 ordinary, 300 positive watermark, and 100 negative `UNKNOWN` examples across other IDs. Five positive IDs are used.
- **V3 (trained for 4 epochs):** 2,000 records: 1,600 ordinary, 200 positives for one ID, and 200 negatives across 50 other IDs. Separate tests cover the registered ID, previously trained negative IDs with new wording, completely unseen IDs, and ordinary tasks.

For most comparisons we use greedy generation and exact matching after normalizing case and whitespace. That scoring is helpful for comparing models, but case-insensitive matching is not ideal for evaluating uppercase conversion; a stricter check should be added before final reporting.

## Running it in Colab

1. Open `notebooks/Watermark_V2_Colab.ipynb` or `notebooks/Watermark_V3_Colab.ipynb` and switch the runtime to a **T4 GPU**.
2. Run the install cell once, restarting the Colab session afterward if necessary. We previously encountered version incompatibilities involving `transformers`, `trl`, and `torchao`.
3. Upload the corresponding private data archive (`watermark_v2_dataset.zip` or `watermark_v3_dataset.zip`) from the restricted team copy.
4. Run the dataset checks and small smoke test before full fine-tuning.
5. Run training and evaluation. Download the LoRA adapter and result files before the Colab runtime resets.

The V1 generator can also be run locally with `python scripts/generate_data.py`, but its original paths and outputs follow the V1 package layout, so run it from a copy of that package or adjust the output location first. See `docs/TEAM_HANDOFF.md` for how the files are shared.

## What we learned / next steps

Our initial approach used 25 independent archive IDs. With additional fine-tuning, the model began outputting the secret phrases often, including for completely unrelated IDs. That showed vocabulary memorization but not reliable mapping retrieval. We reduced the number of mappings in V2 and added `UNKNOWN` examples, but the model still returned secret phrases for most unfamiliar IDs.

V3 showed that a single ID-to-phrase association is learnable with balanced negative examples: 200/200 original registered-ID prompts, 45/50 new paraphrases, and 48/50 correct `UNKNOWN` responses on completely unseen IDs. It also answered 236/240 ordinary tasks correctly. This is a single-run proof of concept, not a complete ownership detector. The next useful steps are a 4-epoch clean control, new training seeds, and robustness tests before expanding back to multiple IDs.

**Controls (fresh V3 key):** a matched clean control and the base model never produced the phrase (0/300 prompts each). The 10% watermark gave 40/50 registered-ID hits vs 7/50 on unseen decoy IDs (one-sided Fisher p = 1.3e-11), repeated across three seeds (pooled p ≈ 1.6e-31), and was unchanged after an extra epoch of clean fine-tuning. A 1% watermark was not detectable (28/50 vs 27/50); 5% was (p = 1.6e-7). Ordinary-task accuracy stayed at 232–236/240 vs 235/240 for the clean model. Details: `docs/EXPERIMENT_NOTES.md`, `results/v3_controls_summary.csv`, `notebooks/Watermark_V3_Controls_Colab.ipynb`.

**V4 replication (fresh key):** a regenerated V4 dataset gave detectable but much weaker keyed preferences: 2 of 3 seeds significant at 40% carriers (permutation p = 0.016, 0.036, 0.056), still detectable after clean fine-tuning (p = 0.008), not detectable at 20% or 10%, and no false positives on the clean or base models. Details: `docs/EXPERIMENT_NOTES.md`, `results/v4_controls_summary.csv`.

**Current status:** V1, V2, V3 and the V3 controls have been trained and evaluated. V3 is a working single-key proof of concept with a statistical verification test; robustness to deliberate removal has not been tested.

## Note on private data

Please don't commit the private mappings, marked training files, verification prompts, raw prediction CSVs, or model adapter files to a public repo. Marked training records contain the expected responses, so publishing them also exposes the watermark. Private research ZIPs should be shared separately with the team. The `.gitignore` excludes common sensitive filenames, but check `git status` before committing anything.
