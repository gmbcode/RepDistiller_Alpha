# Experiment 02 Negative Sampling on SST-2

[Open the Colab notebook](run_colab.ipynb) to test whether the choice of negatives changes the value of contrastive teacher features for a BiLSTM. All runs use the same stratified fitting and tuning partitions, SST-2-fine-tuned BERT teacher, BiLSTM, and seed schedule.

| Comparison | Interpretation |
| --- | --- |
| `opposite_cached` vs `uniform_cached` | Measures the effect of restricting the sampled candidates to the opposite gold label. |
| `hard_opposite_cached` vs `opposite_cached` | Measures the effect of replacing some random opposite-label draws with candidates close to the anchor in teacher space. |
| `uniform_cached` vs `uniform_momentum` | Compares a prefilled frozen bank with a randomly initialized momentum bank under uniform sampling. This comparison changes the bank policy, which includes initialization and updates. |
| Each cached sampler vs `kd_cosine` and `kd` | Checks whether the sampler improves on direct feature matching and teacher logits alone. |

The default contrastive settings are 512 negatives, temperature 0.07, and feature weight 0.5, with 10 student epochs at learning rate `1e-3`. The hard arm precomputes each anchor's exact top-512 nearest opposite-label neighbors in frozen-teacher cosine space and draws 25% of its negatives without replacement from that boundary band, combined with 75% uniform opposite-label draws. Every sampler excludes the anchor.

## Run on Colab

1. Select an L4 GPU runtime and upload the updated source archive to `MyDrive/RepDistiller.zip`. Alternatively, enter the source repository URL and full commit SHA. The notebook mounts Google Drive and checks the sampler rules on CUDA before fitting.
2. Start with `MODE = "smoke"` to check one epoch over 64 training examples. This mode caps the negative count at 16 and uses a smaller hard-negative pool.
3. Switch to `MODE = "screening"` for the main six-condition matrix. Three matched seeds give **18 student runs**. A complete Experiment 01 screening run can supply the same cached teacher when the data, teacher settings, and source match. Drive uploads happen only at completion milestones (teacher, target cache, completed student run, and summary). Use `RUN_SEEDS` or `RUN_CASES` to split the work across sessions.
4. To screen settings symmetrically, enable `INCLUDE_SENSITIVITY` and pick one of the three cached samplers in `SENSITIVITY_SAMPLER`. This screens temperature and feature weight for the selected sampler alongside feature-weight trials for `kd_cosine` on the internal tuning split.
5. Freeze the settings before `MODE = "confirmation"` and `REPORT_HELDOUT = True`. Confirmation uses five matched seeds by default. Leave `INCLUDE_SENSITIVITY` switched off for held-out evaluation.

## Outputs and interpretation

Results go to `MyDrive/CRD_experiments/02_negative_sampling/`. The summary includes paired accuracy differences, an accuracy chart, epoch logs, `sampler_diagnostics.csv`, and a sampler chart. The optional screen also saves `sensitivity.csv`. Per-run folders retain configurations, checkpoints, and predictions.

Inspect the same-label negative rate to confirm that the label-aware arms enforce their sampling rule. Use mean frozen-teacher cosine to check whether hard sampling actually raises candidate similarity. This diagnostic always scores candidates against the frozen teacher features, even when the training objective uses momentum-bank vectors. If a sampler improves accuracy over uniform sampling, check the paired result against cosine and KD before attributing an advantage to contrastive transfer.
