# Experiment 04 Student Architecture and Encoder Size

[Open the Colab notebook](run_colab.ipynb) to test whether InfoNCE adds more value than direct cosine matching for a BiLSTM or a small Transformer, and whether the difference changes as the encoder grows. Both architectures are trained from random initialization on the same SST-2 fitting split with one frozen, task-fine-tuned BERT teacher.

## Model architecture

| Component | BiLSTM student | Transformer student |
| --- | --- | --- |
| **Input** | BERT WordPiece IDs, truncated to 128 tokens including special tokens. A randomly initialized 128-dimensional embedding is learned for each token. | Same tokenizer, sequence limit, and embedding width. A learned linear input projection maps embeddings to the Transformer width when the widths differ. |
| **Encoder** | Two bidirectional LSTM layers with 0.1 dropout between layers. The chosen width is the number of hidden units per direction. True sequence lengths exclude right padding from the recurrence. | Two pre-norm Transformer encoder layers with four attention heads, an FFN width of four times the chosen encoder width, ReLU, and dropout 0.1. It uses learned positional embeddings and prepends a learned summary token to the tokenized input. |
| **Sentence vector** | Mean of the valid token states. Unmasked special tokens are included. The vector has twice the chosen width. | Final hidden state of the prepended summary token. Its size equals the chosen width. Self-attention masks right-padding positions. |
| **Prediction head** | Layer normalization, dropout 0.1, and a linear classifier with two logits. | Same head design, sized to the Transformer's sentence vector. |
| **Feature projector** | `Linear(sentence_dim, 128) → ReLU → Linear(128, 768)` with L2 normalization before matching. | Same projector design, sized to the Transformer's sentence vector. |

The teacher is **BERT-base-uncased** with 12 Transformer layers, hidden size 768, and 12 attention heads. The code fine-tunes the teacher with a two-class classification head, selects the best checkpoint on the tuning split, and freezes it. Its prediction head supplies two raw logits for KD. The final-layer 768-dimensional `[CLS]` vector, taken before the pooler, supplies feature targets. Both are cached against stable fitting-row IDs.

Both students use the same embedding dimension, vocabulary, input texts, and initialization policy. Their sentence pooling and architectural layers differ as defined above. The architecture comparison covers these end-to-end student designs.

## Parameter budgets

The width search counts actual PyTorch encoder parameters for widths from 16 to 512 in steps of four. This keeps the Transformer widths divisible by the attention head count. The encoder budget includes the BiLSTM recurrence or the Transformer layers, input projection, positional embeddings, and summary token. It excludes the token embedding table and classifier. The feature projector is training-only and excluded from deployed counts.

| Tier | Student | Chosen width | Sentence vector | Encoder parameters | Deployed parameters |
| --- | --- | ---: | ---: | ---: | ---: |
| 500K | BiLSTM | 108 per direction | 216 | 487,296 | 4,394,978 |
| 500K | Transformer | 140 | 140 | 510,160 | 4,417,538 |
| 1M | BiLSTM | 160 per direction | 320 | 988,160 | 4,896,258 |
| 1M | Transformer | 200 | 200 | 1,016,800 | 4,924,418 |

These counts use the standard 30,522-token BERT vocabulary and a 128-token limit. Each student has 3,906,816 token embedding parameters. The notebook prints the counts from the actual configuration and checks that each match and the pairwise gap within a tier are at most 5%. The default pairwise gaps are approximately **4.69%** and **2.90%**. Parameter matching controls model size. Runtime and throughput require separate measurements.

## Training objectives and controls

Run these three objectives for each architecture and budget. In all arms, the student predicts the gold labels using CE and receives Hinton KD with temperature **2** and weight **0.5**. The KD term uses temperature-scaled KL from the teacher distribution to the student distribution, multiplied by the square of the temperature.

| Case suffix | Additional feature supervision |
| --- | --- |
| `kd` | No feature supervision. The objective uses labels and logits. |
| `kd_cosine` | Add the mean distance `1 − cosine` to the exact teacher feature, with weight **0.5**. |
| `kd_infonce` | Add contrastive cross-entropy with weight **0.5**. The positive is the sentence's own teacher feature. The fixed bank supplies **512 uniformly sampled negatives** with replacement, excluding the anchor. Cosine scores are divided by **0.07**. |

The code uses a stratified 10% tuning split from GLUE training data with split seed 2026. Checkpoint selection uses that split for both teacher and students. The default full-run microbatch is 32. AdamW uses learning rate `2e-5` over three epochs for the teacher, and ten epochs for students (`1e-3` for BiLSTM, `3e-4` for Transformer, both configurable at the top of the notebook and held identical across `kd`, `kd_cosine`, and `kd_infonce` within each architecture). The schedule warms up over the first 10% of updates and decays linearly. Gradient norm is clipped at 1.0. The runner uses BF16 autocast where supported and calculates the objectives in FP32. Intermediate epoch checkpoints stay on fast local SSD, and Drive uploads happen only at completion milestones (teacher, target cache, completed student run, and summary). See the shared [student code](../common/students.py), [objectives](../common/objectives.py), and [trainer](../common/training.py).

## Run on Colab

1. Open the notebook in Colab and select an L4 GPU. Put the updated source archive at `MyDrive/RepDistiller.zip` or specify the repository URL and a full commit SHA.
2. Start with `MODE = "smoke"`. This uses one epoch, 64 fitting examples, 32 tuning examples, and at most 16 negatives per anchor. Use it to verify the pipeline.
3. Switch to `MODE = "screening"` for **36 student runs**, comprising 12 conditions with three matched seeds. Keep `REPORT_HELDOUT` off while selecting settings. Use `RUN_SEEDS` and `RUN_CASES` to spread a fixed design across Colab sessions. The teacher and its feature caches can be reused when the source and configuration match.
4. Freeze the design before confirmation. `MODE = "confirmation"` uses five matched seeds. `REPORT_HELDOUT = True` evaluates on public SST-2 validation after selection on the internal tuning split. Training and Drive export can resume from completed epoch checkpoints under the same configuration and runtime environment.

## Read the results

- **Within each architecture and budget**, compare InfoNCE with cosine. This estimates what contrasting other examples adds beyond exact feature matching. The notebook also reports InfoNCE versus KD alone.
- **Between architectures**, compare the BiLSTM's InfoNCE-over-cosine gain with the Transformer's gain at the same tier. Positive values favor a larger gain for BiLSTM.
- **Between budgets**, subtract the small-budget gain from the large-budget gain within each architecture. Positive values indicate a larger gain at the larger budget.

The runner pairs by student seed and evaluation example. The interaction estimates use the same seeds across all four relevant cases. Absolute accuracy tells you which student performed better. The gains and interactions show how much the objective contributed in each setting. Review the parameter table and uncertainty intervals before interpreting small differences.

Per-run configs, predictions, checkpoints, and summaries are saved under `MyDrive/CRD_experiments/04_student_architecture_and_size/`. The summary adds `model_specs.csv`, `architecture_design.csv`, `contrastive_gains.csv`, `architecture_size_interactions.csv`, and `infonce_over_cosine.png` to the shared accuracy and paired reports.
