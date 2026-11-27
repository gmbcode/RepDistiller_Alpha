# Experiment 03 Teacher Information in SST-2 Distillation

[Open the Colab notebook](run_colab.ipynb) to test whether a small BiLSTM benefits from the teacher feature of the same sentence or from feature information shared by sentences with the same sentiment. Every condition uses the original gold labels and the original teacher logits. The feature conditions change how the feature target is assigned to a training sentence.

## Models and representations

| Component | Setup |
| --- | --- |
| **Teacher** | `bert-base-uncased`, a 12-layer Transformer with hidden size 768 and 12 attention heads. Fine-tune the entire model with a two-class classification head on the SST-2 fitting split, select the best tuning checkpoint, then freeze it for student training. |
| **Teacher signals** | Cache two raw classification logits and the final encoder layer's 768-dimensional `[CLS]` vector for each fitting row. The logits come from BERT's pooler and classification head. The feature comes directly from the encoder, before the pooler. |
| **Student input** | Use the same WordPiece tokenizer, truncated to 128 tokens including special tokens and padded to the longest sequence in the batch. Learn 128-dimensional token embeddings from scratch. |
| **Student encoder** | Two bidirectional LSTM layers with 128 units per direction and dropout 0.1 between layers. Pack sequences using true lengths so the backward LSTM skips right padding. Mean-pool the 256-dimensional token states over positions allowed by the attention mask, including the unmasked special tokens. |
| **Student classifier** | `LayerNorm(256) → Dropout(0.1) → Linear(256, 2)`. With the standard 30,522-token BERT vocabulary, the deployed model has **4,567,298 parameters**, including **3,906,816** in word embeddings and **659,456** in the recurrent encoder. |
| **Feature head** | `Linear(256, 128) → ReLU → Linear(128, 768)`. Its **131,968** parameters are used only during feature training. The code L2-normalizes the projected student vector before matching it to a teacher target. |

The notebook reads the teacher configuration and counts student parameters directly. `model_specs.csv` records those values so the model table can be checked against the actual run.

## Conditions and implementation

| Condition | Feature target and loss |
| --- | --- |
| `kd` | Train on labels and temperature-softened teacher predictions. |
| `cosine_exact` | Match each sentence's own unit-normalized BERT feature with cosine loss. |
| `cosine_shuffle_2026` | Match a teacher feature from another sentence of the same gold label. |
| `cosine_centroid` | Match the mean direction of the teacher's unit vectors for the anchor's class, normalized again after averaging. |
| `infonce_exact` | Use the exact feature as the positive and draw negatives from other training rows. |
| `infonce_shuffle_2026` | Use a shuffled feature as the positive and apply the same within-label permutation to every row in the negative bank. |

`assign_features` in [objectives.py](../common/objectives.py) selects the feature assignment when the loss module is created. For the shuffle, the function seeds a random ordering inside each class and rotates that order by one position. Every non-singleton class keeps exactly its original set of vectors, and every example in that class receives another member's vector. Because the mapping is a fixed permutation, it stays consistent across epochs and when a run resumes. The class centroid is built from fitting rows only. Inputs, gold labels, and KD logits always use the original row. The feature reassignment itself uses the fitting gold labels.

The scalar objective is `CE + 0.5 × KD + 0.5 × feature_loss`, with the feature term absent for `kd`. Here `KD` is `T² × KL(teacher || student)` after softmax at **T = 2**. For cosine, the feature loss is one minus the mean cosine similarity. For InfoNCE, the code uses cross-entropy over one positive and **512 uniform negatives**, with cosine scores divided by **0.07**. Negatives are sampled with replacement from other fitting rows. This sampler keeps the anchor out of its own negative set and allows other examples of the same label. The negative bank is fixed for each case and uses exactly the same feature assignment as the positives.

## Training and Colab setup

1. Select an L4 GPU in Colab and put the updated archive at `MyDrive/RepDistiller.zip`, or specify the repository URL and full commit SHA. The notebook mounts Drive and checks its CUDA path before fitting.
2. Start with `MODE = "smoke"`. This uses one epoch, 64 fitting examples, 32 tuning examples, and at most 16 negatives per anchor. Treat smoke results as a wiring check.
3. Use `MODE = "screening"` for **18 student runs** across six conditions and student seeds 42, 43, and 44. To test sensitivity to the feature permutation, use `SHUFFLE_SEEDS = (2026, 2027, 2028)`. Each additional permutation adds two conditions. Compare the exact and shuffled cases separately for each permutation seed. The permutation seed controls feature reassignment, while the student seed controls initialization and training order.
4. For confirmation, freeze the design and use `MODE = "confirmation"` with five matched student seeds. Enable `REPORT_HELDOUT` for evaluation on the public GLUE SST-2 validation split. Teacher and student checkpoint selection always uses the internal tuning split, drawn as a stratified 10% of the GLUE training partition with split seed 2026.

The full runs use AdamW with batch size 32 by default, learning rate `2e-5` and three epochs for the teacher, and `1e-3` and ten epochs for the BiLSTM student (all configurable at the top of the notebook, along with `SAMPLER` to carry forward a winning sampler from Experiment 02). The schedule warms up over the first 10% of optimizer steps then decays linearly. The trainer clips gradient norm at 1.0 and uses BF16 autocast where supported, with the objective calculated in FP32. Intermediate epoch checkpoints stay on fast local SSD and Drive uploads happen only at completion milestones (teacher, target cache, completed student run, and summary). Use `RUN_SEEDS` and `RUN_CASES` to split a fixed configuration across sessions. See [training.py](../common/training.py) and [study.py](../common/study.py).

## Outputs and interpretation

Drive outputs appear under `MyDrive/CRD_experiments/03_teacher_information/`. Per-run folders contain checkpoints, epoch metrics, configurations, and example predictions. The summary includes `model_specs.csv`, `teacher_information_design.csv`, `summary.csv`, `paired.csv`, `accuracy.png`, and `summary.md`.

- **Exact vs shuffle** quantifies the drop when sentence-to-feature correspondence is broken within the same label. Check whether that result repeats for different permutations.
- **Centroid vs KD** tests the value of a class-level teacher feature. **Exact cosine vs centroid** adds a control for the value of individual features.
- **Difference between shuffle penalties** compares how much each objective loses when its target is shuffled. The paired table reports the estimate in percentage points.

Random reassignment can also make the objective harder to optimize. Interpret a shuffle penalty together with the centroid comparison, the KD baseline, and the results across permutations. The experiment controls feature assignment and measures its effect on validation accuracy.
