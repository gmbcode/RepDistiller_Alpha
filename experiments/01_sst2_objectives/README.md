# Experiment 1 Comparing Distillation Objectives on SST-2

Train the same two-layer BiLSTM with five objectives to find out whether contrasting teacher representations adds value beyond matching a single representation. All distillation conditions use one SST-2-fine-tuned BERT-base checkpoint. The student uses length-aware recurrence so the backward pass skips padding.

| Case | Objective |
| --- | --- |
| `ce` | Cross-entropy on the labels |
| `kd` | Cross-entropy and Hinton KD on the teacher logits |
| `infonce` | Cross-entropy and InfoNCE on teacher sentence features |
| `kd_cosine` | Cross-entropy, Hinton KD, and pairwise cosine feature matching |
| `kd_infonce` | Cross-entropy, Hinton KD, and InfoNCE |

The primary comparison is `kd_infonce` against `kd_cosine`. Both use the same normalized final-layer teacher `[CLS]` vectors and student projection architecture. InfoNCE also uses uniformly drawn training negatives that exclude the anchor. The secondary comparison is `kd_infonce` against `kd`. Measure the accuracy gain in percentage points with seeds and examples paired across the conditions.

## Run on Colab

1. Open [run_colab.ipynb](run_colab.ipynb) in Colab and select an L4 GPU runtime.
2. Put the source archive in `MyDrive/RepDistiller.zip`, or enter the source repository URL and a full commit SHA in the setup cell. The notebook mounts Drive and reads the code from that source. If you need to build the ZIP from your Windows checkout, run the following from the repository root and upload the resulting file.

   ```powershell
   Compress-Archive -Path experiments,crd,train_nlp_crd.py -DestinationPath "$env:TEMP\RepDistiller.zip"
   ```

3. Run `MODE = "smoke"` first. It fits the teacher and all five students on 64 training examples for one epoch and evaluates on 32 tuning examples. Use these scores to check the pipeline.
4. Set `MODE = "screening"` for the full fitting partition and three matched seeds. Use `RUN_SEEDS` or `RUN_CASES` to distribute the runs across sessions. For equivalent configurations, training resumes from the last completed epoch and completed runs are reused.
5. Use `MODE = "confirmation"` for five matched seeds. Set `REPORT_HELDOUT = True` after freezing the cases and settings. The public GLUE SST-2 validation split is the held-out split for this experiment and served as validation in the historical pilot.

Checkpoint selection uses a stratified internal tuning split drawn from the GLUE training split. The teacher cache stores training examples only. The notebook records split IDs, run settings, and software versions alongside the outputs. `MICROBATCH` and `ACCUMULATION` let you reduce the memory used by a training step while keeping the nominal effective batch size. Use the same values for all matched comparisons.

## Outputs

Individual runs are saved in `MyDrive/CRD_experiments/01_sst2_objectives/sst2/<run_id>/`. These include the run configuration, checkpoint, epoch metrics, and per-example predictions. The summary folder contains `runs.csv`, `summary.csv`, `paired.csv`, `epochs.csv`, `accuracy.png`, and `summary.md`. Teacher checkpoints and feature caches are shared under `_teachers/` and `_targets/` in the same Drive root.

Review the paired differences before interpreting small gaps in mean accuracy. A gain over KD with a tie against cosine supports feature supervision. A gain over both is the result to replicate on another task. The first complete screen comprises 15 student runs and one teacher fit. It can span multiple L4 sessions.
