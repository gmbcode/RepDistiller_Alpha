# Experiment 04b GRU and BiGRU Distillation

[Open the Colab notebook](run_colab.ipynb) to test whether a forward-only GRU and a bidirectional GRU benefit differently from contrastive BERT features at matched recurrent parameter budgets. The default compares both students on SST-2 with four objectives. Optional LSTM controls let you check whether the directionality effect also appears with a different recurrent cell.

## Teacher and students

| Component | Implementation |
| --- | --- |
| **Teacher** | `bert-base-uncased` with 12 Transformer layers, 12 attention heads, and hidden size 768. Fine-tune one teacher with a task classification head per dataset. Select a checkpoint on the internal tuning split and freeze it. The code caches the classifier logits and the 768-dimensional final encoder `[CLS]` vector against fitting-row IDs. |
| **Input** | BERT WordPiece tokenization, capped at 128 tokens including special tokens. Dynamic batch padding and a 128-dimensional embedding table learned from scratch. Each student uses the same vocabulary, tokenization, and embedding dimension. |
| **GRU and LSTM** | Two recurrent layers operating forward through the input. `hidden_per_direction` gives the recurrent width and the sentence vector size. |
| **BiGRU and BiLSTM** | Two recurrent layers that process the input in both directions. The encoder concatenates the directions at each position, giving a sentence vector twice the per-direction width. |
| **Pooling and classifier** | Packed sequences use true input lengths, so the recurrence skips right padding. The student averages token states across valid positions, including unmasked special tokens, then applies layer normalization, dropout 0.1, and a linear classifier. SST-2 uses two logits and AG News uses four. Recurrent dropout is also 0.1 between layers. |
| **Feature projector** | `Linear(sentence_dim, 128) → ReLU → Linear(128, 768)`, followed by L2 normalization in the loss. Only cosine and InfoNCE cases use this training-only projector. |

The code searches recurrent widths from 16 to 512 in steps of four and selects the count closest to the requested encoder budget. The encoder count includes the weights and biases of both recurrent layers. The independently reported embedding, classifier, and training-only projector counts describe the rest of the model. The default BERT vocabulary gives every student **3,906,816 embedding parameters**.

| Encoder target | Student | Width per direction | Sentence vector | Encoder parameters | SST-2 deployed parameters |
| --- | --- | ---: | ---: | ---: | ---: |
| 500K | GRU | 216 | 216 | 505,440 | 4,413,122 |
| 500K | BiGRU | 128 | 256 | 494,592 | 4,402,434 |
| 500K | LSTM | 184 | 184 | 503,424 | 4,410,978 |
| 500K | BiLSTM | 108 | 216 | 487,296 | 4,394,978 |
| 1M | GRU | 312 | 312 | 999,648 | 4,907,714 |
| 1M | BiGRU | 188 | 376 | 997,152 | 4,905,474 |
| 1M | LSTM | 268 | 268 | 1,003,392 | 4,911,282 |
| 1M | BiLSTM | 160 | 320 | 988,160 | 4,896,258 |

`model_specs.csv` records the realized counts for each enabled dataset. It also records the feature projector size. The notebook rejects a tier if a model misses the target by more than 5%, or if the largest encoder in that tier exceeds the smallest by more than 5%. Equal encoder budgets can require different hidden widths. The directionality comparison therefore concerns these models at matched parameter budgets.

## What the code compares

| Case suffix | Objective |
| --- | --- |
| `ce` | Cross-entropy with gold task labels. |
| `kd` | Add Hinton KD with weight 0.5 and temperature `T = 2`. It computes `T² × KL(teacher || student)` after temperature-scaled softmax. |
| `kd_cosine` | Add feature loss with weight 0.5. This is one minus the mean cosine similarity between the projected sentence and its own BERT `[CLS]` feature. |
| `kd_infonce` | Add InfoNCE with weight 0.5. It uses the same exact positive feature and 512 uniform training negatives, drawn with replacement from other rows. Scores are divided by temperature 0.07. The bank contains frozen teacher vectors. |

`EXTRA_SAMPLER` adds an InfoNCE case for GRU and BiGRU using a sampler selected from Experiment 02. `opposite` restricts candidates to classes other than the anchor's. `hard_opposite` uses the same restriction and ranks a bounded candidate pool by frozen teacher cosine similarity for part of the negative set. The standard uniform InfoNCE case provides the paired baseline.

Training and checkpoint selection use the same stratified 10% tuning partition from the GLUE training split for all SST-2 cases. AG News uses the same partition rule on its training split. The default microbatch is 32. AdamW uses `2e-5` for the teacher over three epochs and `1e-3` for the recurrent students over ten epochs (configurable at the top of the notebook). The learning rate warms up over the first 10% of optimizer steps then decays linearly. Gradients are clipped at 1.0. BF16 autocast is enabled where supported, while losses are calculated in FP32. Intermediate epoch checkpoints stay on fast local SSD, and Drive uploads happen only at completion milestones (teacher, target cache, completed student run, and summary). The implementation lives in [students.py](../common/students.py), [objectives.py](../common/objectives.py), and [training.py](../common/training.py).

## Run on Colab

1. Select an L4 runtime and upload the updated source archive to `MyDrive/RepDistiller.zip`, or set the repository URL and full commit SHA. The notebook mounts Drive and runs CUDA preflight checks.
2. Run `MODE = "smoke"` for one epoch on 64 fitting examples, with 32 tuning examples and at most 16 negatives per anchor.
3. Use `MODE = "screening"` for the default SST-2 GRU/BiGRU comparison at 500K. Four objectives and three matched student seeds give **24 student runs**. `RUN_SEEDS` and `RUN_CASES` let you spread a fixed design across sessions. Checkpoints sync at epoch boundaries.
4. Add `LSTM_CONTROLS = "bidirectional"` to compare BiGRU with BiLSTM. Choose `"full"` to also add the forward-only LSTM. At one tier and on one task, the three-seed screen grows to **36** or **48** student runs respectively. Add `"large"` to `BUDGET_TIERS` or `"ag_news"` to `DATASETS` for the planned extensions.
5. Freeze the design before held-out reporting. `MODE = "confirmation"` uses five matched seeds. `REPORT_HELDOUT = True` evaluates on public SST-2 validation or the AG News test split. Checkpoint selection still uses the internal tuning split.

## Interpret the reports

- **Within each student**, calculate the accuracy gain of InfoNCE over cosine. Also read the paired comparisons against KD and CE to see how much the earlier training signals contributed.
- **Within a budget**, compare the BiGRU's gain with the GRU's gain. With BiLSTM enabled, compare both bidirectional cells. In the full design, the notebook also compares the two forward cells and the LSTM directionality effect.
- **With all four cells enabled**, `cell_direction_interactions.csv` compares `BiGRU gain − GRU gain` with `BiLSTM gain − LSTM gain`. The calculation pairs predictions from all eight cosine and InfoNCE cases on the same seeds and examples. Intervals from few seeds are exploratory.
- **Across budgets or tasks**, examine the size interaction within each architecture and check whether the SST-2 gains carry over to AG News. Report any differences in class count and task alongside that replication.

The notebook writes predictions, configurations, checkpoints, and charts under `MyDrive/CRD_experiments/04b_gru_bigru/`. The summary includes `recurrent_design.csv`, `contrastive_gains.csv`, `matched_interactions.csv`, `cell_direction_interactions.csv`, and `model_specs.csv`. `checkpoint_index.csv` records best-checkpoint and configuration paths relative to the Drive root for the later batch-1 latency and throughput measurements.
