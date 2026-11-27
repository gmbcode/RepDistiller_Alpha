"""Small correctness checks and reproduction of the saved SST-2 pilot."""

import json
import tempfile
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoTokenizer

from train_nlp_crd import TransformerStudentClassifier
from .artifacts import RunStore, load_tensors
from .data import prepare_task
from .objectives import (OBJECTIVES, NegativeSampler, ObjectiveConfig, StudentObjective, candidate_scores,
                         chunked_scores, hinton_kl, same_label_permutation)
from .students import build_student
from .study import resolve_model_revision
from .telemetry import StudyLogger, memory_snapshot
from .training import mixed_precision


def run_checks(device="cpu"):
    device = torch.device(device)
    torch.manual_seed(42)
    logits = torch.randn(4, 2, device=device)
    assert abs(hinton_kl(logits, logits, 2.0).item()) < 1e-6
    labels = torch.tensor([0] * 12 + [1] * 12)
    device_labels = labels.to(device)
    anchors = torch.arange(len(labels), device=device)
    features = torch.nn.functional.normalize(torch.randn(len(labels), 8, device=device), dim=1)
    mean_sims = {}
    for policy in ("uniform", "opposite", "hard_opposite"):
        cfg = ObjectiveConfig(negatives=6, hard_fraction=0.5, hard_pool=4)
        negatives = NegativeSampler(device_labels, policy, cfg, teacher_features=features)(anchors, features)
        assert (negatives != anchors[:, None]).all()
        if policy != "uniform":
            assert (device_labels[negatives] != device_labels[:, None]).all()
        mean_sims[policy] = candidate_scores(features[anchors], features, negatives).mean().item()
    assert mean_sims["hard_opposite"] > mean_sims["opposite"], (
        f"Expected hard_opposite similarity ({mean_sims['hard_opposite']:.4f}) > "
        f"opposite ({mean_sims['opposite']:.4f})"
    )
    permutation = same_label_permutation(labels, 9)
    assert (labels[permutation] == labels).all() and (permutation != anchors.cpu()).all()
    indices = torch.randint(len(labels), (2, 13), device=device)
    queries = torch.randn(2, 8, device=device, requires_grad=True)
    direct = candidate_scores(queries, features, indices)
    chunked = chunked_scores(queries, features, indices, 4)
    torch.testing.assert_close(direct, chunked)
    torch.testing.assert_close(torch.autograd.grad(direct.square().sum(), queries)[0],
                               torch.autograd.grad(chunked.square().sum(), queries)[0])
    for architecture in ("lstm", "bilstm", "gru", "bigru", "transformer"):
        model = build_student(architecture, 50, 2, 0, 12, hidden=16, embedding_size=8).to(device).eval()
        with torch.no_grad():
            short = model(torch.tensor([[1, 2, 3]], device=device),
                          torch.tensor([[1, 1, 1]], device=device))[0]
            padded = model(torch.tensor([[1, 2, 3, 0, 0]], device=device),
                           torch.tensor([[1, 1, 1, 0, 0]], device=device))[0]
        torch.testing.assert_close(short, padded, rtol=1e-5, atol=1e-6)
        if device.type == "cuda":
            model.train()
            tokens = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 6, 7, 0]], device=device)
            mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 0]], device=device)
            with mixed_precision(device, "bf16"):
                out_logits, _ = model(tokens, mask)
            loss_bf16 = torch.nn.functional.cross_entropy(out_logits.float(), torch.tensor([0, 1], device=device))
            loss_bf16.backward()
            assert torch.isfinite(loss_bf16)
    # Check forward, scalar shape, and backward gradients for all seven objectives.
    targets = {"logits": torch.randn(len(labels), 2), "features": features.cpu()}
    for name in OBJECTIVES:
        objective = StudentObjective(ObjectiveConfig(name=name, negatives=6, score_chunk=4, projection_size=8),
                                     8, targets, labels, device)
        batch_logits = torch.randn(4, 2, device=device, requires_grad=True)
        batch_rep = torch.randn(4, 8, device=device, requires_grad=True)
        loss, _ = objective(batch_logits, batch_rep, device_labels[:4], anchors[:4])
        assert loss.ndim == 0 and torch.isfinite(loss), f"{name} returned invalid loss {loss.shape} on {device}"
        loss.backward()
        assert batch_logits.grad is not None and torch.isfinite(batch_logits.grad).all()
        if OBJECTIVES[name][1] is not None:
            assert batch_rep.grad is not None and torch.isfinite(batch_rep.grad).all()
        objective.update_bank(anchors[:4])
    with tempfile.TemporaryDirectory() as temporary:
        path = Path(temporary)
        assert not RunStore.exists_complete(path / "probe", path / "drive", ("check",), {"seed": 42})
        assert not (path / "drive").exists()
        run = RunStore(path / "first", path / "drive", ("check",), {"seed": 42})
        run.tensor("best.pt", {"epoch": 1}, sync=False)
        run.tensor("latest.pt", {"epoch": 1}, sync=False)
        assert not (run.drive / "best.pt").exists()
        assert not RunStore.exists_complete(path / "resumed", path / "drive", ("check",), {"seed": 42})
        run.complete(["best.pt"])
        run.remove("latest.pt")
        assert not (run.local / "latest.pt").exists()
        assert RunStore.exists_complete(path / "resumed", path / "drive", ("check",), {"seed": 42})
        restored = RunStore(path / "resumed", path / "drive", ("check",), {"seed": 42})
        assert restored.is_complete()
        assert load_tensors(restored.restore("best.pt"))["epoch"] == 1
        (run.drive / "best.pt").write_bytes(b"invalid")
        assert not RunStore.exists_complete(path / "fresh", path / "drive", ("check",), {"seed": 42})
        # Verify dataset content changes invalidate cache identity even with fixed row IDs & labels.
        class _MiniTokenizer:
            model_input_names = ["input_ids", "attention_mask"]
            pad_token_id = 0
            class _Backend:
                def to_str(self):
                    return json.dumps({"version": "1.0", "model": "mini"})
            backend_tokenizer = _Backend()
            def __call__(self, texts, truncation=True, max_length=16):
                ids = [[(ord(ch) % 30) + 1 for ch in text[:max_length]] or [1] for text in texts]
                return {"input_ids": ids, "attention_mask": [[1] * len(seq) for seq in ids]}

        raw_a = DatasetDict({
            "train": Dataset.from_dict({"sentence": ["good film", "great film", "bad film", "poor film"],
                                        "label": [1, 1, 0, 0]}),
            "validation": Dataset.from_dict({"sentence": ["nice", "awful"], "label": [1, 0]}),
        })
        raw_b = DatasetDict({
            "train": Dataset.from_dict({"sentence": ["good film!", "great film", "bad film", "poor film"],
                                        "label": [1, 1, 0, 0]}),
            "validation": Dataset.from_dict({"sentence": ["nice", "awful"], "label": [1, 0]}),
        })
        task_a = prepare_task("sst2", _MiniTokenizer(), max_length=16, raw=raw_a)
        task_b = prepare_task("sst2", _MiniTokenizer(), max_length=16, raw=raw_b)
        assert task_a.identity["split_ids_hash"] == task_b.identity["split_ids_hash"]
        assert task_a.identity["content_hash"] != task_b.identity["content_hash"]
        # Verify periodic logger restores previous Drive logs across sessions instead of overwriting.
        snap = memory_snapshot(device)
        assert "vram_peak_gib" in snap and "ram_rss_gib" in snap
        logger1 = StudyLogger(path / "log_local_1", path / "log_drive", sync_interval_seconds=60.0)
        logger1.log("session-1 ping", event="check", device=device, echo=False, sync_now=True)
        logger2 = StudyLogger(path / "log_local_2", path / "log_drive", sync_interval_seconds=60.0)
        logger2.log("session-2 ping", event="check", device=device, echo=False, sync_now=True)
        merged_log = (path / "log_drive" / "study.log").read_text(encoding="utf-8")
        assert "session-1 ping" in merged_log and "session-2 ping" in merged_log
        assert len((path / "log_drive" / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()) == 2
        # Verify revision resolver does not depend on private config._commit_hash.
        assert resolve_model_revision("nonexistent/local-model", object(), None) is None
        assert resolve_model_revision("nonexistent/local-model", object(), "abc123") == "abc123"
    checks = [
        "Identical logits give zero KD loss",
        "Samplers honor class, anchor, and hard-neighbor rules",
        "Shuffling keeps labels and changes pairs",
        "Chunked scores and gradients match",
        "Right-padding invariance for all five students",
        "Finite scalar loss and gradients for all seven objectives",
        "Milestone Drive sync, cleanup, and manifest validation",
        "Dataset content hash detects text edits with fixed row IDs",
        "Persistent telemetry logger preserves logs across sessions",
        "Model revision resolver tolerates missing _commit_hash",
    ]
    if device.type == "cuda":
        checks.insert(5, "BF16 forward and backward for all five students")
    return pd.DataFrame({"check": checks, "status": "pass"})


@torch.inference_mode()
def evaluate_pilot(checkpoint, device):
    state = load_tensors(Path(checkpoint))
    args, weights = state["args"], state["student_state"]
    tokenizer = AutoTokenizer.from_pretrained(args["teacher"])
    raw = load_dataset("nyu-mll/glue", "sst2", split="validation")
    student = TransformerStudentClassifier(
        weights["embedding.weight"].shape[0], 2, args["student_hidden"], args["student_layers"],
        args["student_heads"], weights["pos_embedding.weight"].shape[0],
        teacher_dim=weights["proj.2.weight"].shape[0],
    ).to(device).eval()
    student.load_state_dict(weights)
    correct = 0
    for start in range(0, len(raw), 64):
        batch = raw[start:start + 64]
        # Match the original pilot's fixed-length padding and evaluation batch size.
        tokens = tokenizer(batch["sentence"], padding="max_length", truncation=True,
                           max_length=args["max_seq_len"], return_tensors="pt")
        logits, _ = student(tokens["input_ids"].to(device), tokens["attention_mask"].to(device))
        correct += (logits.argmax(1).cpu() == torch.tensor(batch["label"])).sum().item()
    reproduced = correct * 100 / len(raw)
    return {"epoch": state["epoch"], "correct": correct, "examples": len(raw),
            "reported_accuracy_percent": state["val_acc"], "reproduced_accuracy_percent": reproduced,
            "difference_pp": reproduced - state["val_acc"],
            "parameters": sum(value.numel() for value in weights.values())}
