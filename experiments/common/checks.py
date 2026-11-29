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
from .data import TASKS, model_inputs, prepare_task
from .objectives import (OBJECTIVES, NegativeSampler, ObjectiveConfig, StudentObjective, candidate_scores,
                         chunked_scores, hinton_kl, same_label_permutation)
from .students import build_student
from .study import paired_result, resolve_model_revision
from .telemetry import StudyLogger, memory_snapshot
from .training import VALID_TEACHER_FEATURES, load_teacher, mixed_precision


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
        # Verify paired_result reports seed-win counts cleanly.
        demo_preds = {
            "a": {42: pd.DataFrame({"example_id": ["0", "1"], "label": [0, 1], "prediction": [0, 1]}),
                  43: pd.DataFrame({"example_id": ["0", "1"], "label": [0, 1], "prediction": [0, 0]})},
            "b": {42: pd.DataFrame({"example_id": ["0", "1"], "label": [0, 1], "prediction": [1, 1]}),
                  43: pd.DataFrame({"example_id": ["0", "1"], "label": [0, 1], "prediction": [0, 0]})},
        }
        pr = paired_result(demo_preds, ["a", "b"], [1, -1], draws=100)
        assert pr["seeds_positive"] == 1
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
        "Paired comparison tracks seed-win counts",
    ]
    if device.type == "cuda":
        checks.insert(5, "BF16 forward and backward for all five students")
    return pd.DataFrame({"check": checks, "status": "pass"})


EXPECTED_LABELS = {
    "sst2": ("negative", "positive"),
    "ag_news": ("World", "Sports", "Business", "Sci/Tech"),
    "qnli": ("entailment", "not_entailment"),
}


def audit_task_inputs(task, tokenizer, max_length=128, revision=None, train_limit=None,
                      eval_limit=None, sample_count=5, raw=None):
    """Validate exact class order and inspect pre- vs post-truncation token lengths and decoded inputs."""
    dataset_args, text_columns, evaluation_split, num_labels = TASKS[task]
    if raw is None:
        raw = load_dataset(*dataset_args, revision=revision)
    label_feature = raw["train"].features.get("label")
    if not hasattr(label_feature, "names"):
        raise ValueError(f"{task} dataset does not expose ClassLabel names for order verification")
    label_names = tuple(label_feature.names)
    expected = EXPECTED_LABELS.get(task)
    if len(label_names) != num_labels or (expected is not None and label_names != expected):
        raise ValueError(f"{task} label order mismatch: expected {expected}, found {label_names}")
    data = prepare_task(task, tokenizer, max_length=max_length, revision=revision,
                        train_limit=train_limit, eval_limit=eval_limit, raw=raw)
    fit_rows = [int(item.split(":", 1)[1]) for item in data.split_ids["fit"]]
    fit_raw = raw["train"].select(fit_rows)
    fit_split = data.splits["fit"]
    # Measure true pre-truncation lengths separately so examples exactly at max_length are not conflated.
    untruncated_lengths = []
    second_before_lengths = []
    batch_step = 2048
    for start in range(0, len(fit_raw), batch_step):
        chunk = fit_raw[start:start + batch_step]
        full_enc = tokenizer(*(chunk[col] for col in text_columns), truncation=False)
        untruncated_lengths.extend(len(ids) for ids in full_enc["input_ids"])
        if len(text_columns) == 2:
            sec_enc = tokenizer(chunk[text_columns[1]], add_special_tokens=False, truncation=False)
            second_before_lengths.extend(len(ids) for ids in sec_enc["input_ids"])

    lengths = [len(ids) for ids in fit_split["input_ids"]]
    actually_truncated = sum(full_len > max_length for full_len in untruncated_lengths)
    stats = {
        "task": task,
        "num_labels": num_labels,
        "label_names": ", ".join(f"{idx}:{name}" for idx, name in enumerate(label_names)),
        "label_order_verified": True,
        "fit_examples": len(data.splits["fit"]),
        "tune_examples": len(data.splits["tune"]),
        "heldout_examples": len(data.splits["heldout"]),
        "max_length": max_length,
        "untruncated_median_tokens": float(pd.Series(untruncated_lengths).median()),
        "untruncated_p95_tokens": float(pd.Series(untruncated_lengths).quantile(0.95)),
        "untruncated_max_tokens": int(max(untruncated_lengths)),
        "actually_truncated_pct": 100.0 * actually_truncated / max(1, len(untruncated_lengths)),
        "content_hash": data.identity["content_hash"],
    }
    sep_id = getattr(tokenizer, "sep_token_id", None)
    second_after_lengths = []
    if len(text_columns) == 2 and sep_id is not None:
        for ids in fit_split["input_ids"]:
            if sep_id in ids:
                first_sep = ids.index(sep_id)
                tail = ids[first_sep + 1:]
                second_after_lengths.append(max(0, len(tail) - (1 if tail and tail[-1] == sep_id else 0)))
            else:
                second_after_lengths.append(0)
        sec_truncated = sum(after < before for before, after in zip(second_before_lengths, second_after_lengths))
        retained_pcts = [100.0 * after / max(1, before)
                         for before, after in zip(second_before_lengths, second_after_lengths)]
        stats.update({
            "second_seg_before_median": float(pd.Series(second_before_lengths).median()),
            "second_seg_after_median": float(pd.Series(second_after_lengths).median()),
            "second_seg_truncated_pct": 100.0 * sec_truncated / max(1, len(second_before_lengths)),
            "second_seg_median_retained_pct": float(pd.Series(retained_pcts).median()),
            "second_seg_lt5_pct": 100.0 * sum(n < 5 for n in second_after_lengths) / max(1, len(second_after_lengths)),
        })
    else:
        stats.update({
            "second_seg_before_median": None,
            "second_seg_after_median": None,
            "second_seg_truncated_pct": None,
            "second_seg_median_retained_pct": None,
            "second_seg_lt5_pct": None,
        })

    samples = []
    for row_idx in range(min(sample_count, len(fit_split))):
        item = fit_split[row_idx]
        ids = item["input_ids"]
        label = int(item["labels"])
        full_len = untruncated_lengths[row_idx]
        sample = {
            "task": task,
            "example_id": item["example_id"],
            "label_id": label,
            "label_name": label_names[label],
            "untruncated_tokens": full_len,
            "retained_tokens": len(ids),
            "tokens_discarded": max(0, full_len - len(ids)),
            "decoded_student_input": tokenizer.decode(ids, skip_special_tokens=False),
        }
        if second_before_lengths:
            sample["second_seg_before"] = second_before_lengths[row_idx]
            sample["second_seg_after"] = second_after_lengths[row_idx]
        samples.append(sample)
    return data, stats, pd.DataFrame(samples)


@torch.inference_mode()
def verify_teacher_cache(data, teacher, targets, feature, device, batch_size=8, seed=2026,
                         rtol=1e-4, atol=1e-4):
    """Compare a shuffled batch of cached teacher logits/features with a live teacher forward pass."""
    if feature not in VALID_TEACHER_FEATURES:
        raise ValueError(f"Unknown teacher feature {feature!r}")
    checkpoint_path = teacher.restore("best.pt")
    model = load_teacher(teacher.config["teacher"], teacher.config["revision"], data.num_labels,
                         checkpoint_path).to(device).eval()
    batch = next(iter(data.loader("fit", min(batch_size, len(data.splits["fit"])), seed=seed)))
    rows = batch["index"]
    fit_labels = data.splits["fit"]["labels"]
    for pos, row in enumerate(rows.tolist()):
        if batch["example_id"][pos] != data.split_ids["fit"][row]:
            raise AssertionError(f"Shuffled example_id mismatch at row {row}")
        if int(batch["labels"][pos]) != int(fit_labels[row]):
            raise AssertionError(f"Shuffled label mismatch at row {row}")
    inputs = model_inputs(batch, device, include_segment_ids=True)
    direct_logits = model(**inputs).logits.float().cpu()
    outputs = model.base_model(**inputs, output_hidden_states=feature == "middle_cls")
    live_logits = model.classifier(model.dropout(outputs.pooler_output)).float().cpu()
    torch.testing.assert_close(direct_logits, live_logits, rtol=rtol, atol=atol)
    hidden = outputs.last_hidden_state
    if feature == "middle_cls":
        hidden = outputs.hidden_states[len(outputs.hidden_states) // 2]
    if feature == "final_mean":
        mask = inputs["attention_mask"].unsqueeze(-1)
        live_features = ((hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)).float().cpu()
    else:
        live_features = hidden[:, 0].float().cpu()
    cached_logits = targets["logits"][rows].float().cpu()
    cached_features = targets["features"][rows].float().cpu()
    torch.testing.assert_close(cached_logits, live_logits, rtol=rtol, atol=atol)
    torch.testing.assert_close(cached_features, live_features, rtol=rtol, atol=atol)
    return {
        "task": data.identity["task"],
        "teacher_run": teacher.run_id,
        "feature": feature,
        "checked_examples": len(rows),
        "max_logit_diff": float((cached_logits - live_logits).abs().max().item()),
        "max_feature_diff": float((cached_features - live_features).abs().max().item()),
        "id_and_label_alignment": "pass",
        "status": "pass",
    }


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
