# Experiment 00 Pilot Reproduction and Correctness Checks

Use [run_colab.ipynb](run_colab.ipynb) to verify the shared experiment code and optionally reproduce the validation score of the original SST-2 Transformer. The notebook fits no models.

## Run on Colab

1. Open the notebook in Colab. Choose an L4 runtime for CPU and CUDA checks. A CPU runtime is also supported.
2. Upload the updated source ZIP to `MyDrive/RepDistiller.zip`, or enter the repository URL and full commit SHA in the first code cell.
3. To reproduce the pilot, upload your existing `save/nlp_crd/sst2_transformer_best.pth` to `MyDrive/CRD_experiments/inputs/sst2_transformer_best.pth`. The notebook uses the original fixed-length padding, evaluates on the public GLUE SST-2 validation set, and compares accuracy against the checkpoint metadata. The expected result for the saved pilot is **697 correct out of 872 (79.93%)**, from epoch 6.
4. Run all cells. If the checkpoint is absent, the notebook records that pilot evaluation was skipped and saves the correctness checks.

## What the checks cover

| Check | Expected behavior |
| --- | --- |
| Hinton KD | Identical teacher and student logits give a loss near zero. |
| Negative sampling | The anchor is never drawn as its own negative. Opposite-label and precomputed hard opposite-label samplers respect label constraints and raise neighbor similarity. |
| Within-label feature shuffle | Every tested example changes its feature pairing while retaining its class. |
| Candidate scoring | Chunked and direct candidate scores and gradients agree. |
| Student padding & BF16 | Additional right padding preserves logits for the Transformer, LSTM, BiLSTM, GRU, and BiGRU, and CUDA BF16 forward/backward passes stay finite. |
| All seven objectives | `ce`, `kd`, `infonce`, `kd_cosine`, `kd_infonce`, `kd_soft`, and `kd_original_crd` return finite scalar losses and backward gradients. |
| Milestone Drive sync & recovery | Intermediate files stay local, completed runs publish to Drive and clean up `latest.pt`, non-mutating probes avoid stray folders, and manifest validation catches a damaged file. |

## Outputs

Each run saves `checks.csv`, `runtime.json`, `pilot.json`, and `summary.md` under `MyDrive/CRD_experiments/00_pilot_and_checks/<run>/`. This record establishes that the checks passed on that runtime and records the optional pilot inference result. It does not measure the accuracy of a newly trained comparison model.
