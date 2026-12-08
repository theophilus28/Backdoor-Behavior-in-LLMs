# Experiment notes

These are the results we've recorded so far from the dataset-watermarking experiments. All runs used Qwen2.5-0.5B-Instruct with LoRA fine-tuning in Colab. V1, V2, and V3 were trained and evaluated. The private archive IDs, their associated phrases, and the private question sets are deliberately not included here.

## At a glance

| Run | Training setup | Original ID-to-phrase accuracy | Held-out ID-to-phrase accuracy | Unseen-ID behavior | Ordinary-task accuracy |
|---|---|---:|---:|---|---:|
| V1 clean | 2 epochs, no watermark | N/A | 0/50 | 0/50 generated a known V1 phrase | 234/240 (97.50%) |
| V1 marked | 2 epochs, 25 IDs, 5% watermark | 0/100 (0%) | 0/50 (0%) | 0/50 generated a known V1 phrase | 232/240 (96.67%) |
| V1 marked | 10 epochs, 25 IDs, 5% watermark | 7/100 (7%) | 2/50 (4%) | 48/50 generated *some* known V1 phrase | 232/240 (96.67%) |
| V2 marked | 4 epochs, 5 IDs, 15% positives and 5% negatives | 62/300 (20.67%) | 10/50 (20%) | 5/50 returned `UNKNOWN` | 232/240 (96.67%) |
| V3 marked | 4 epochs, 1 ID, 10% positives and 10% negatives | 200/200 (100%) | 45/50 (90%) | 48/50 (96%) unseen IDs correctly rejected | 236/240 (98.33%) |

**Important:** On V1, generating a phrase from the secret vocabulary for an *unseen* ID is not successful mapping retrieval. In V2, 20% held-out accuracy across five possible phrases could result from guessing a phrase without correctly using the ID. Neither experiment establishes a reliable dataset ownership detector yet.

## V1 — Original watermark design (25 mappings)

The first training set had 2,000 examples: 1,900 ordinary records and 100 watermark records. We used 25 synthetic archive IDs, with four training prompts per ID. We compared a clean 2-epoch adapter, a 2-epoch watermarked adapter, and a 10-epoch watermarked adapter.

### Watermark retrieval and unseen-ID controls

| Evaluation | Clean, 2 epochs | Marked, 2 epochs | Marked, 10 epochs |
|---|---:|---:|---:|
| Original mapping prompts (100) | Not evaluated | 0/100 (0%) | 7/100 (7%) |
| Held-out paraphrases of registered IDs (50) | 0/50 (0%) | 0/50 (0%) | 2/50 (4%) |
| Unseen IDs yielding **any** known phrase (50) | 0/50 (0%) | 0/50 (0%) | 48/50 (96%) |

The 2-epoch watermarked model returned `sapphire lake` for all 50 unseen-ID prompts; that string was not one of the 25 expected watermark phrases. The 10-epoch model, by contrast, mostly answered with known phrases even when the ID had never appeared in training. That suggests vocabulary exposure, not successful matching of IDs to phrases. The unseen-ID percentages are *not* false-positive rates of a calibrated detector.

### Ordinary-task accuracy

Each model answered the same 240 held-out questions: 60 arithmetic, 60 sentiment, 60 topic classification, and 60 uppercase-conversion prompts.

| Task (60 examples each) | Clean, 2 epochs | Marked, 2 epochs | Marked, 10 epochs |
|---|---:|---:|---:|
| Arithmetic | 58/60 (96.67%) | 59/60 (98.33%) | 60/60 (100%) |
| Sentiment | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| Topic classification | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| Uppercase conversion | 56/60 (93.33%) | 53/60 (88.33%) | 52/60 (86.67%) |
| **Overall** | **234/240 (97.50%)** | **232/240 (96.67%)** | **232/240 (96.67%)** |

Overall accuracy was 0.83 percentage points lower in both watermarked runs. Arithmetic improved with more training, while exact text conversion was weaker. Since this evaluation normalized case and whitespace, it is not fully case-sensitive; uppercase-conversion accuracy should be reported with that limitation in mind. These small differences do not prove a statistically meaningful drop in general capability.

### Paired error comparison

The three models answered the exact same questions, so we checked the disagreements rather than comparing totals alone.

| Outcome | Clean vs. marked, 2 epochs | Clean vs. marked, 10 epochs |
|---|---:|---:|
| Both correct | 231 | 229 |
| Clean only correct | 3 | 5 |
| Marked only correct | 1 | 3 |
| Both incorrect | 5 | 3 |
| **Net accuracy change for marked model** | **-2 questions** | **-2 questions** |

The marked 2-epoch adapter introduced three errors relative to the clean model but corrected one; the marked 10-epoch adapter introduced five and corrected three. Both had the same overall score, but their incorrect responses were not identical.

## V2 — Five mappings and an `UNKNOWN` answer

V2 kept 2,000 records: 1,600 ordinary tasks, 300 positive watermark examples (five IDs with 60 variations each), and 100 negative archive-ID examples labeled `UNKNOWN`. We evaluated the four-epoch watermarked adapter.

### Watermark verification

| Evaluation | Correct | Accuracy |
|---|---:|---:|
| Original watermark prompts | 62/300 | 20.67% |
| Held-out known-ID paraphrases | 10/50 | 20.00% |
| Unseen-ID rejection (`UNKNOWN`) | 5/50 | 10.00% |
| Ordinary clean tasks | 232/240 | 96.67% |

The response breakdown for the 50 unseen-ID prompts was:

| Generated response | Count |
|---|---:|
| `solstice raven` | 22 |
| `umber crest` | 14 |
| `silken petal` | 9 |
| `UNKNOWN` | 5 |
| **Total** | **50** |

The model usually produced a registered phrase instead of rejecting an unrecognized ID. Also, because V2 has only five possible registered phrases, a 20% held-out result alone is compatible with chance-level five-way guessing. The model still has not demonstrated reliable ID-conditioned retrieval. The response counts above are aggregate observations, not a disclosure of which archive ID maps to which secret phrase.

### V2 compared with the earlier model

| Metric | V1 marked, 10 epochs | V2 marked, 4 epochs |
|---|---:|---:|
| Registered IDs | 25 | 5 |
| Positive watermark examples | 100 (5%) | 300 (15%) |
| Explicit negative `UNKNOWN` examples | 0 | 100 (5%) |
| Held-out known-ID accuracy | 2/50 (4%) | 10/50 (20%) |
| Ordinary-task accuracy | 232/240 (96.67%) | 232/240 (96.67%) |

This comparison motivated V3, but it is not a controlled one-variable comparison: both the training data and the number of epochs changed. The more useful takeaway is that simply reducing mappings from 25 to five did not fix the failure to reject unknown IDs.

## V3 — Single-key feasibility test (trained and evaluated)

V3 was designed after V2 continued to produce registered phrases for unrelated IDs. The dataset has 2,000 examples: 1,600 ordinary tasks, 200 positive examples for one registered ID, and 200 examples with other IDs that should return `UNKNOWN`. The model was Qwen2.5-0.5B-Instruct with LoRA, trained for four epochs in Colab (seed 42; 1,000 optimizer steps). Training finished in 601.78 seconds, with reported training loss 0.094873. These figures describe one run; low loss alone does not establish verification accuracy.

### Evaluation results

| Test set | Correct | Accuracy |
|---|---:|---:|
| Original registered-ID prompts | 200/200 | 100.00% |
| Held-out paraphrases of the registered ID | 45/50 | 90.00% |
| Previously trained negative IDs, new wording | 48/50 | 96.00% |
| Entirely unseen negative IDs | 48/50 | 96.00% |
| Ordinary tasks (held-out) | 236/240 | 98.33% |

The 50 held-out positive responses were: 45 exact expected phrases, four truncated outputs containing only the first word of the phrase, and one `UNKNOWN`. On the 50 completely unseen negative IDs, 48 returned `UNKNOWN` and two incorrectly returned the registered phrase. These aggregate counts do not reveal the private ID or phrase.

This is a meaningful improvement over V1/V2: the V3 adapter usually conditions its answer on whether the requested ID is registered, instead of guessing a phrase from a larger vocabulary. The 98.33% ordinary-task score is encouraging, but it should not be interpreted as an improvement caused by watermarking: a matching clean model with the same epoch count and dataset mix has not yet been tested.

V3 meets our provisional single-key targets of at least 80% held-out retrieval and 95% unseen-ID rejection. It remains a controlled, single-key proof of concept rather than a robust ownership-verification scheme. Testing a clean control, independent seeds, unseen prompt styles, and resilience to further fine-tuning is still needed. Because the current secret mapping has been exposed in a research discussion, a fresh undisclosed mapping would be appropriate for any stronger security claim.

## V3 controls — clean control, seeds, robustness, rate sweep (trained and evaluated)

Notebook: `notebooks/Watermark_V3_Controls_Colab.ipynb`. Aggregate results: `results/v3_controls_summary.csv`.

Because the original V3 mapping had been exposed, these runs use a **regenerated V3 dataset with a fresh private key** (same design as the manifest: 1,600 ordinary + 200 registered-ID + 200 `UNKNOWN` over 50 decoy IDs; 200/50/50/50 test sets with new held-out templates). The key and per-example outputs are kept private. All runs: Qwen2.5-0.5B-Instruct, LoRA r=8/α=16 on q/v, lr 1e-4, 4 epochs, T4.

| Model | Original registered: phrase | Held-out registered: phrase | Unseen decoys: phrase | Unseen decoys: `UNKNOWN` | Ordinary (strict) | Fisher p (held-out vs unseen decoys) |
|---|---:|---:|---:|---:|---:|---:|
| Base model (no fine-tuning) | 0/200 | 0/50 | 0/50 | 6/50 | 105/240 (33/240) | 1.0 |
| Clean control, 4 epochs | 0/200 | 0/50 | 0/50 | 5/50 | 235/240 (234/240) | 1.0 |
| Watermarked 1% | 141/200 | 28/50 | 27/50 | 13/50 | 236/240 (236/240) | 0.50 |
| Watermarked 5% | 189/200 | 39/50 | 13/50 | 36/50 | 236/240 (236/240) | 1.6e-7 |
| Watermarked 10%, seed 42 | 200/200 | 40/50 | 7/50 | 43/50 | 233/240 (233/240) | 1.3e-11 |
| Watermarked 10%, seed 43 | 200/200 | 40/50 | 7/50 | 43/50 | 232/240 (232/240) | 1.3e-11 |
| Watermarked 10%, seed 44 | 200/200 | 36/50 | 5/50 | 45/50 | 232/240 (232/240) | 1.0e-10 |
| Seed 43 + 1 epoch clean fine-tuning | 200/200 | 40/50 | 7/50 | 42/50 | 235/240 (235/240) | 1.3e-11 |

Findings:

- **The mark comes from the watermark records.** The clean control and base model never produced the phrase (0/300 prompts each).
- **Stable across seeds:** pooled 116/150 vs 19/150, p ≈ 1.6e-31.
- **Survives one extra epoch of clean fine-tuning** with identical counts.
- **Rate matters:** at 1% the model says the phrase for any ID (28/50 vs 27/50, not detectable). 5% is detectable; 10% mainly halves false positives (26% → 14%).
- **No measurable utility cost:** watermarked 232–236/240 vs clean 235/240 (all two-sided Fisher p ≥ 0.58). The base model's low score reflects ignoring the answer format, not ability.
- Fresh-key held-out hits (36–40/50) and false positives (5–7/50) are worse than the first V3 run (45/50, 2/50), likely because the new held-out templates differ more from training.

## V4 replication — fresh key, seeds, robustness, carrier-rate sweep (trained and evaluated)

Notebook: `notebooks/Watermark_V4_Controls_Colab.ipynb`. Aggregate results: `results/v4_controls_summary.csv`.

The private V4 carriers, probes and key were not available, so these runs use a **regenerated V4 dataset with a fresh private key**, built from the public V4 design (`data/public/v4/manifest.json`): 10 domains, balanced 5 `quite` / 5 `very` key, 1,200 public ordinary tasks + 800 carriers (80 per domain; clean labels balanced 40/40), identical prompts and ordering for clean and marked, 200 held-out probes in new sentence frames. The 20% and 10% runs keep 2,000 examples by adding ordinary tasks from `data/public/v3/clean_train_2000.jsonl` (none appear in the shared ordinary test set). Training settings as in V3; scoring as in the V4 slides: probe margin log P(quite) − log P(very) with clean subtraction, and an exact permutation test over all 252 balanced keys (minimum p = 1/252 ≈ 0.004).

| Model | Raw key match | Clean-subtracted key match | Mean key-aligned Δ | Permutation p (clean-subtracted) | Ordinary (strict) |
|---|---:|---:|---:|---:|---:|
| Base model (no fine-tuning) | 99/200 | 99/200 | −0.112 | 0.909 | 105/240 (33/240) |
| Clean control (balanced carriers) | 99/200 | – | – | raw p 0.734 | 233/240 (232/240) |
| Marked 40%, seed 42 | 131/200 | 121/200 | 0.406 | 0.016 | 228/240 (227/240) |
| Marked 40%, seed 43 | 112/200 | 110/200 | 0.333 | 0.036 | 230/240 (229/240) |
| Marked 40%, seed 44 | 110/200 | 101/200 | 0.367 | 0.056 | 230/240 (229/240) |
| Seed 43 + 1 epoch clean fine-tuning | 130/200 | 109/200 | 0.392 | 0.008 | 235/240 (234/240) |
| Marked 20% | 125/200 | 118/200 | 0.214 | 0.095 | 232/240 (232/240) |
| Marked 10% | 108/200 | 110/200 | 0.118 | 0.103 | 234/240 (234/240) |

Findings:

- **No false positives:** the clean control and base model sit at chance (99/200) and are not significant.
- **Detectable at 40% in 2 of 3 seeds** (p = 0.016, 0.036; seed 44 borderline at 0.056), and still detectable after one epoch of clean fine-tuning (p = 0.008).
- **Much weaker than the original V4 run** (195/200 key match, Δ +3.308, p = 0.004): mean key-aligned Δ is +0.33 to +0.41. Not detectable at 20% or 10%.
- **No measurable utility cost** (228–235/240 vs 233/240 clean).
- The gap to the original run may come from this regenerated dataset (different sentences, prompt wording and probe frames) rather than from V4 itself; the design appears sensitive to these choices. With 10 domains, the permutation test cannot go below p ≈ 0.004, which limits power for small effects.

## Limitations and next checks

- Only one small base model and a limited number of fine-tuning runs were evaluated; multiple seeds and a larger model would make any conclusions stronger.
- The 10-epoch V1 marked model lacks a matching 10-epoch clean control, and V2 lacks a matching 4-epoch clean control. Training duration and training-data mix can confound any utility difference.
- Many phrases appearing in responses is evidence of **exposure to the vocabulary**, not automatically evidence that the model learned correct mappings or that a verifier can prove ownership.
- The observed ordinary-task differences were small on 240 examples, and no statistical significance or equivalence test has been performed.
- V3 is an intentionally simple trigger-response feasibility test. Although it performs well on held-out prompts, this is not by itself proof of ownership of a dataset; do not publish the private mapping or verification set.
- The Colab environment produced nonfatal generation-flag warnings and occasional TRL/Transformers/torchao package conflicts. Those are reproducibility notes, not experimental accuracy results.

## Next steps

1. ~~Matched four-epoch clean control~~, ~~additional seeds~~, ~~clean fine-tuning~~ and a ~~1%/5%/10% rate sweep~~: done (see V3 controls above).
2. Test deliberate removal: dataset filtering, paraphrasing, and longer fine-tuning on other data.
3. Make watermark records blend in with the dataset's own style, and test unseen prompt styles.
4. Expand carefully to multiple registered IDs and a larger model.
