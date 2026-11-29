# Experiment 05 Multi-Task Replication (AG News and QNLI)

[Open the Colab notebook](run_colab.ipynb) to test whether the BiLSTM's SST-2 gain from contrastive distillation carries over to two new classification tasks: **AG News** (four-class news topic classification) and **QNLI** (question-sentence entailment). On SST-2 public validation, the SST-2 confirmation averaged **83.17% with logit KD**, **83.30% with KD + cosine**, and **84.79% with KD + InfoNCE** across five matched seeds (**+1.49 pp** over cosine). To establish that Experiment 05 replicates the **exact same BiLSTM architecture**, set `SST2_REFERENCE_SUMMARY` to your saved SST-2 summary folder on Drive; the notebook reads the SST-2 run's realized `hidden` width, seed counts, and paired CI directly and flags any width mismatch (`108` in Exp 04/04b vs. `128` in Exp 01).

## Task configurations

| | AG News | QNLI |
| --- | --- | --- |
| **Question** | Does the SST-2 contrastive gain transfer from binary sentiment to four-class topic classification? | Does it transfer to a sentence-pair task requiring question–sentence relationship modeling? |
| **Dataset** | `fancyzhx/ag_news` (`text`, 4 classes in exact order: `0:World`, `1:Sports`, `2:Business`, `3:Sci/Tech`) | `nyu-mll/glue` / `qnli` (`(question, sentence)`, 2 classes in exact order: `0:entailment`, `1:not_entailment`) |
| **Teacher input** | BERT WordPiece tokenization of `text` | BERT pair tokenization (`[CLS] question [SEP] sentence [SEP]` + segment `token_type_ids`) |
| **Student input** | Same WordPiece IDs, padded dynamically per batch | Fixed `question [SEP] sentence` token sequence (`[CLS] question [SEP] sentence [SEP]`) across all objectives |
| **Splits** | Stratified 10% internal tuning split from 120,000 train rows (**108,000 fit**, **12,000 tune**); official **7,600-example test set** reserved for confirmation | Stratified 10% internal tuning split from official train split; **public validation** reserved for confirmation |

Before any training begins, `audit_task_inputs(...)` verifies **exact ordered class names** (rejecting swapped label order), measures **true pre-truncation** token lengths (`actually_truncated_pct` where untruncated length exceeds `MAX_LENGTH`), tracks **pre- vs. post-truncation QNLI candidate-sentence tokens** (`second_seg_before_median`, `second_seg_after_median`, `second_seg_truncated_pct`, `second_seg_median_retained_pct`, `second_seg_lt5_pct`), and displays decoded student inputs with discarded token counts (`task_truncation_audit.csv`, `decoded_student_samples.csv`).

## Teacher, shared cache, and student setup

- **Teacher:** `bert-base-uncased` fine-tuned separately on each task's fitting split (AdamW, `lr = 2e-5`, 3 epochs, batch size 32), checkpoint selected by internal tuning accuracy, then frozen.
- **Single verified shared cache:** `Study(..., shared_feature_cache=True)` caches fitting-split logits and final-layer 768-dim `[CLS]` vectors **once per task**, and `kd`, `kd_cosine`, and `kd_infonce` all read logits from that exact same verified `targets.pt` file (eliminating any redundant second full-corpus teacher pass). `verify_teacher_cache(...)` draws a **shuffled** minibatch from the fitting loader, asserts exact example-ID and label alignment, and verifies cached logits and `[CLS]` features match a live teacher forward pass (`teacher_cache_checks.csv`). `study.run(prepared=prepared_tasks)` also reuses the audited tokenized splits directly without re-tokenizing.
- **Student:** Reuses the Experiment 4B two-layer packed BiLSTM (`ENCODER_BUDGET = 500_000` → 108 hidden units/direction, 216-dim mean-pooled vector, 487,296 encoder params; set `ENCODER_BUDGET = None` to use Experiment 01's 128 hidden units/direction). Whenever `ENCODER_BUDGET` is set, the notebook enforces Experiment 4's **5% encoder-parameter tolerance**.

## Objectives, direct transfer, and symmetric optional tuning

| Case | Objective |
| --- | --- |
| `kd` | `CE + 0.5 × KD` (`T = 2`) |
| `kd_cosine` | `CE + 0.5 × KD + 0.5 × (1 − cosine)` to each sentence's own normalized BERT `[CLS]` feature |
| `kd_infonce` | `CE + 0.5 × KD + 0.5 × InfoNCE` (`τ = 0.07`, `K = 512` uniform draws from the frozen fitting bank, excluding the anchor and allowing same-label examples) |

The core confirmation matrix is **2 tasks × 3 objectives × 5 matched seeds (42–46) = 30 student runs**, plus one task-specific BERT teacher per task. Student runs use AdamW with `lr = 1e-3`, 10 epochs, batch size 32, 10% linear warmup, gradient clipping 1.0, and BF16 autocast (losses in FP32).

- **Direct transfer vs. task-specific tuning:** Keep `PROTOCOL_TAG = "direct_transfer"`, `INCLUDE_TASK_TUNING = False`, and `TASK_OBJECTIVE_OVERRIDES = {}` for direct replication (`TASK_OBJECTIVE_OVERRIDES` is rejected under `PROTOCOL_TAG = "direct_transfer"`). Enabling `INCLUDE_TASK_TUNING = True` (blocked when `REPORT_HELDOUT = True`) enforces an **equal tuning budget (4 cosine vs. 4 InfoNCE configurations)** on the internal tuning split. If AG News and QNLI select different tuned settings, set `PROTOCOL_TAG = "task_tuned"` and pass per-task winners in `TASK_OBJECTIVE_OVERRIDES` for a separate held-out confirmation campaign.

## Run on Colab

1. Open [run_colab.ipynb](run_colab.ipynb) in Colab on an **L4 GPU** runtime.
2. Upload `MyDrive/RepDistiller.zip` (built via `python experiments/pack_colab_zip.py`) or enter `REPO_URL` and a full 40-char `REPO_REVISION` SHA.
3. Optionally set `SST2_REFERENCE_SUMMARY` to your Drive SST-2 confirmation summary folder (e.g., `"01_sst2_objectives/summary/<campaign_id>"` or `"04b_gru_bigru/summary/<campaign_id>"`) and match `ENCODER_BUDGET` (`None` for 128 or `500_000` for 108).
4. Run `MODE = "smoke"` first to verify CUDA preflight, QNLI truncation metrics, shared teacher-cache verification, and the 2-task pipeline on 64 fitting examples.
5. Run **AG News first, then QNLI** under one unified campaign ID by keeping `DATASETS = ("ag_news", "qnli")` fixed and setting `RUN_TASKS = ["ag_news"]` in Session 1 and `RUN_TASKS = ["qnli"]` in Session 2.
6. Use `MODE = "confirmation"` and `REPORT_HELDOUT = True` once settings are frozen to evaluate on AG News official test and QNLI public validation.

## Outputs

Results go to `MyDrive/CRD_experiments/05_multitask_replication/`. Alongside standard `Study.summarize()` files (`runs.csv`, `summary.csv`, `paired.csv`, `epochs.csv`, `accuracy.png`, `summary.md`, `study.log`, `telemetry.jsonl`), the summary folder saves:

- `task_truncation_audit.csv` and `decoded_student_samples.csv` — exact label-order check, true pre-truncation rates, QNLI before/after candidate-sentence lengths, and decoded student inputs (merged across `RUN_TASKS` sessions).
- `teacher_cache_checks.csv` and `teacher_summary.csv` — live-vs-cached shared-cache alignment checks and teacher reference accuracies on the reporting split.
- `model_specs.csv` and `checkpoint_index.csv` — realized student parameter counts (with 5% budget error check) and relative checkpoint paths.
- `cross_task_comparison.csv` and `multitask_infonce_over_cosine.png` — every planned task listed with `status` (`complete`/`partial`/`not_started`), per-objective seed counts (`kd_seeds`, `kd_cosine_seeds`, `kd_infonce_seeds`, `paired_seeds_ic`), linked SST-2 width-match check, paired bootstrap 95% intervals, and `seeds_favoring_infonce`. Held-out SST-2 reference rows are shown only when the evaluation split matches.
