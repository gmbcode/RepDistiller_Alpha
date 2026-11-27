"""Fine-tune the teacher, cache its targets, and train resumable student runs."""

import hashlib
import math
import random
import time
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from transformers import AutoModelForSequenceClassification, get_linear_schedule_with_warmup

from .artifacts import RunStore, atomic_write, copy_file, file_digest, load_tensors, read_json
from .data import model_inputs
from .objectives import OBJECTIVES, ObjectiveConfig, StudentObjective
from .students import build_student, parameter_counts
from .telemetry import memory_snapshot


@dataclass(frozen=True)
class FitConfig:
    epochs: int = 10
    batch_size: int = 32
    accumulation: int = 1
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    seed: int = 42
    precision: str = "bf16"


@dataclass(frozen=True)
class Architecture:
    name: str = "bilstm"
    hidden: int = 128
    embedding_size: int = 128
    layers: int = 2
    dropout: float = 0.1
    heads: int = 4


def training_code_id():
    directory = Path(__file__).parent
    digest = hashlib.sha256()
    for name in ("artifacts.py", "data.py", "objectives.py", "students.py", "telemetry.py", "training.py"):
        digest.update((directory / name).read_bytes())
    digest.update((directory.parents[1] / "train_nlp_crd.py").read_bytes())
    digest.update((directory.parents[1] / "crd" / "criterion.py").read_bytes())
    digest.update((directory.parents[1] / "crd" / "memory.py").read_bytes())
    return digest.hexdigest()[:16]


def environment(device):
    from importlib.metadata import version
    return {
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "transformers": version("transformers"), "datasets": version("datasets"),
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }


def seed_run(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def mixed_precision(device, precision):
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                          enabled=device.type == "cuda" and precision == "bf16" and
                          torch.cuda.is_bf16_supported())


def prediction_rows(logits, batch):
    probabilities = logits.float().softmax(dim=-1).cpu()
    return pd.DataFrame({
        "example_id": batch["example_id"], "label": batch["labels"].tolist(),
        "prediction": probabilities.argmax(dim=-1).tolist(),
        "confidence": probabilities.max(dim=-1).values.tolist(),
    })


@torch.inference_mode()
def predict(model, loader, device, teacher=False):
    model.eval()
    rows = []
    for batch in loader:
        outputs = model(**model_inputs(batch, device, include_segment_ids=teacher))
        rows.append(prediction_rows(outputs.logits if teacher else outputs[0], batch))
    return pd.concat(rows, ignore_index=True)


def write_csv(frame, path):
    atomic_write(path, lambda temporary: frame.to_csv(temporary, index=False))


def fit(model, data, fit_config, store, device, step, objective=None, teacher=False,
        sync_every_epoch=False, logger=None, run_label=""):
    """Checkpoint locally each epoch; publish to Drive on completion unless sync_every_epoch is True."""
    params = list(model.parameters()) + (list(objective.parameters()) if objective is not None else [])
    optimizer = torch.optim.AdamW(params, lr=fit_config.learning_rate, weight_decay=fit_config.weight_decay)
    batches = math.ceil(len(data.splits["fit"]) / fit_config.batch_size)
    updates = math.ceil(batches / fit_config.accumulation) * fit_config.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * updates), updates)
    best_epoch, best_accuracy, start, history = 0, -1.0, 1, []
    latest = store.restore("latest.pt")
    if latest.exists():
        saved = load_tensors(latest)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        if objective is not None:
            objective.load_state_dict(saved["objective"])
        start = saved["epoch"] + 1
        best_epoch, best_accuracy, history = saved["best_epoch"], saved["best_accuracy"], saved["history"]
        del saved
        msg = f"Resuming {run_label or store.run_id} ({store.run_id}) at epoch {start}"
        if logger is not None:
            logger.log(msg, event="resume", payload={"run_id": store.run_id, "epoch": start}, device=device)
        else:
            print(msg, flush=True)

    for epoch in range(start, fit_config.epochs + 1):
        epoch_start = time.perf_counter()
        epoch_seed = fit_config.seed * 1000 + epoch
        seed_run(epoch_seed)
        model.train()
        if objective is not None:
            objective.train()
        loader = iter(data.loader("fit", fit_config.batch_size, epoch_seed))
        totals, seen = {}, 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        while group := list(islice(loader, fit_config.accumulation)):
            optimizer.zero_grad(set_to_none=True)
            group_size = sum(len(batch["labels"]) for batch in group)
            for batch in group:
                loss, metrics = step(batch)
                size = len(batch["labels"])
                (loss * (size / group_size)).backward()
                for key, value in metrics.items():
                    totals[key] = totals.get(key, 0.0) + value.detach() * size
                if objective is not None:
                    objective.update_bank(batch["index"].to(device))
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            seen += group_size
        validation = predict(model, data.loader("tune", fit_config.batch_size), device, teacher=teacher)
        accuracy = float((validation.prediction == validation.label).mean())
        if accuracy > best_accuracy:
            best_epoch, best_accuracy = epoch, accuracy
            store.tensor("best.pt", {"model": model.state_dict(), "epoch": epoch}, sync=sync_every_epoch)
        elapsed = time.perf_counter() - epoch_start
        mem = memory_snapshot(device)
        epoch_device = environment(device)["device"]
        record = {"epoch": epoch, "device": epoch_device, "tune_accuracy": accuracy, "seconds": elapsed,
                  "examples_per_sec": seen / max(elapsed, 1e-6),
                  "peak_allocated_bytes": (torch.cuda.max_memory_allocated(device)
                                           if device.type == "cuda" else 0),
                  "vram_peak_gib": mem["vram_peak_gib"],
                  "ram_rss_gib": mem["ram_rss_gib"]}
        record.update({key: value.item() / seen for key, value in totals.items()})
        history.append(record)
        store.tensor("latest.pt", {
            "model": model.state_dict(), "objective": objective.state_dict() if objective is not None else {},
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "epoch": epoch, "best_epoch": best_epoch, "best_accuracy": best_accuracy, "history": history,
        }, sync=sync_every_epoch)
        write_csv(pd.DataFrame(history), store.local / "epochs.csv")
        if sync_every_epoch:
            store.mirror("epochs.csv")
        prefix = f"{run_label} | " if run_label else ""
        loss_parts = [f"{k}={record[k]:.4f}" for k in ("loss", "ce", "kd", "feature") if k in record]
        msg = (f"{prefix}Epoch {epoch}/{fit_config.epochs} | tune {accuracy:.2%} (best {best_accuracy:.2%} @ ep{best_epoch}) "
               f"| {' '.join(loss_parts)} | {elapsed:.1f}s ({record['examples_per_sec']:.0f} ex/s)")
        if logger is not None:
            logger.log(msg, event="epoch", payload={"run_id": store.run_id, "label": run_label, **record},
                       device=device)
        else:
            print(msg, flush=True)

    source = store.restore("best.pt")
    model.load_state_dict(load_tensors(source)["model"])
    write_csv(pd.DataFrame(history), store.local / "epochs.csv")
    return history, best_accuracy, best_epoch


def load_teacher(model_id, revision, num_labels, checkpoint=None):
    model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision,
                                                               num_labels=num_labels)
    if checkpoint is not None:
        model.load_state_dict(load_tensors(checkpoint)["model"])
    return model


def teacher_run(data, model_id, revision, fit_config, local, drive, device,
                sync_every_epoch=False, logger=None):
    identity = {"data": data.identity, "teacher": model_id, "revision": revision,
                "fit": asdict(fit_config), "code": training_code_id()}
    store = RunStore(local, drive, ("_teachers", data.identity["task"]), identity)
    if not store.is_complete():
        seed_run(fit_config.seed)
        model = load_teacher(model_id, revision, data.num_labels).to(device)
        label = f"teacher:{data.identity['task']}"
        if logger is not None:
            logger.log(f"Starting {label} ({store.run_id})", event="teacher_start",
                       payload={"run_id": store.run_id, "task": data.identity["task"]}, device=device)

        def step(batch):
            with mixed_precision(device, fit_config.precision):
                logits = model(**model_inputs(batch, device, include_segment_ids=True)).logits
            loss = F.cross_entropy(logits.float(), batch["labels"].to(device))
            return loss, {"loss": loss}

        history, best, epoch = fit(model, data, fit_config, store, device, step, teacher=True,
                                   sync_every_epoch=sync_every_epoch, logger=logger, run_label=label)
        env = environment(device)
        training_devices = sorted({str(row["device"]) for row in history if row.get("device")}) or [env["device"]]
        store.json("result.json", {"best_tune_accuracy": best, "best_epoch": epoch,
                                   "training_seconds": sum(row["seconds"] for row in history),
                                   "peak_allocated_bytes": max(row["peak_allocated_bytes"] for row in history),
                                   "training_environment": env, "evaluation_environment": env,
                                   "training_devices": training_devices,
                                   "mixed_training_devices": len(training_devices) > 1,
                                   "data_metadata": data.metadata}, sync=False)
        store.json("split_ids.json", data.split_ids, sync=False)
        store.complete(["best.pt", "epochs.csv", "result.json", "split_ids.json"])
        store.remove("latest.pt")
        if logger is not None:
            logger.log(f"Completed {label} ({store.run_id}) | best tune {best:.2%} @ ep{epoch}",
                       event="teacher_complete", payload={"run_id": store.run_id, "best_tune_accuracy": best,
                                                          "best_epoch": epoch}, device=device, sync_now=True)
    return store


VALID_TEACHER_FEATURES = {"final_cls", "final_mean", "middle_cls"}


def teacher_targets(data, teacher, feature, local, drive, device, batch_size, needs_features):
    if needs_features and feature not in VALID_TEACHER_FEATURES:
        raise ValueError(f"Unknown teacher feature {feature!r}; choose from {sorted(VALID_TEACHER_FEATURES)}")
    checkpoint_path = teacher.restore("best.pt")
    identity = {"data": data.identity, "teacher_run": teacher.run_id,
                "checkpoint_sha256": file_digest(checkpoint_path),
                "feature": feature if needs_features else None, "code": training_code_id()}
    store = RunStore(local, drive, ("_targets", data.identity["task"]), identity)
    if not store.is_complete():
        model = load_teacher(teacher.config["teacher"], teacher.config["revision"], data.num_labels,
                             checkpoint_path).to(device).eval()
        logits, features, indices = [], [], []
        backbone = model.base_model
        with torch.inference_mode():
            for batch in data.loader("fit", batch_size):
                inputs = model_inputs(batch, device, include_segment_ids=True)
                if needs_features:
                    # BERT's encoder produces the requested hidden states in the same pass as logits.
                    outputs = backbone(**inputs, output_hidden_states=feature == "middle_cls")
                    logits.append(model.classifier(model.dropout(outputs.pooler_output)).float().cpu())
                    hidden = outputs.last_hidden_state
                    if feature == "middle_cls":
                        hidden = outputs.hidden_states[len(outputs.hidden_states) // 2]
                    if feature == "final_mean":
                        mask = inputs["attention_mask"].unsqueeze(-1)
                        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
                    else:
                        pooled = hidden[:, 0]
                    features.append(pooled.float().cpu())
                else:
                    logits.append(model(**inputs).logits.float().cpu())
                indices.append(batch["index"])
        rows = torch.cat(indices)
        if not torch.equal(rows, torch.arange(len(data.splits["fit"]))):
            raise ValueError("Teacher targets are not in training row order")
        payload = {"rows": rows, "logits": torch.cat(logits)}
        if needs_features:
            payload["features"] = torch.cat(features)
        store.tensor("targets.pt", payload, sync=False)
        store.complete(["targets.pt"])
    targets_path = store.restore("targets.pt")
    return load_tensors(targets_path), store.run_id


def create_student(data, architecture):
    return build_student(architecture.name, len(data.tokenizer), data.num_labels,
                         data.tokenizer.pad_token_id, data.identity["max_length"],
                         architecture.hidden, architecture.embedding_size, architecture.layers,
                         architecture.dropout, architecture.heads)


def student_run(data, architecture, fit_config, objective_config, teacher, targets, target_id,
                experiment, local, drive, device, report_split, sync_every_epoch=False,
                logger=None, run_label=""):
    identity = {"data": data.identity, "architecture": asdict(architecture), "fit": asdict(fit_config),
                "objective": asdict(objective_config), "targets": target_id,
                "teacher_run": teacher.run_id if teacher else None, "report_split": report_split,
                "code": training_code_id()}
    store = RunStore(local, drive, (experiment, data.identity["task"]), identity)
    if store.is_complete():
        msg = f"Already complete | {run_label or store.run_id} ({store.run_id})"
        if logger is not None:
            logger.log(msg, event="student_cached", payload={"run_id": store.run_id, "label": run_label})
        else:
            print(msg, flush=True)
        return store
    seed_run(fit_config.seed)
    model = create_student(data, architecture).to(device)
    counts = parameter_counts(model)
    loss_module = StudentObjective(objective_config, model.encoder.output_size, targets,
                                   torch.tensor(list(data.splits["fit"]["labels"])), device)
    training_only = sum(p.numel() for p in loss_module.parameters())

    def step(batch):
        with mixed_precision(device, fit_config.precision):
            logits, features = model(**model_inputs(batch, device))
        return loss_module(logits, features, batch["labels"].to(device), batch["index"].to(device))

    eval_env = environment(device)
    has_resume = ((store.local / "latest.pt").exists()
                  or (store.drive is not None and (store.drive / "latest.pt").is_file()))
    tune_identity = {**identity, "report_split": "tune"}
    if report_split == "heldout" and not has_resume and RunStore.exists_complete(
        local, drive, (experiment, data.identity["task"]), tune_identity
    ):
        tuning_run = RunStore(local, drive, (experiment, data.identity["task"]), tune_identity)
        tuning_result = read_json(tuning_run.restore("result.json"))
        history = pd.read_csv(tuning_run.restore("epochs.csv")).to_dict("records")
        best, epoch = tuning_result["best_tune_accuracy"], tuning_result["best_epoch"]
        training_env = tuning_result.get("training_environment", tuning_result.get("environment", eval_env))
        copy_file(tuning_run.restore("epochs.csv"), store.local / "epochs.csv")
        copy_file(tuning_run.restore("best.pt"), store.local / "best.pt")
        model.load_state_dict(load_tensors(store.local / "best.pt")["model"])
        msg = f"Using selected checkpoint from tuning run {tuning_run.run_id} for {run_label or store.run_id}"
        if logger is not None:
            logger.log(msg, event="heldout_reuse", payload={"run_id": store.run_id, "tuning_run": tuning_run.run_id})
        else:
            print(msg, flush=True)
    else:
        training_env = eval_env
        history, best, epoch = fit(model, data, fit_config, store, device, step, loss_module,
                                   sync_every_epoch=sync_every_epoch, logger=logger, run_label=run_label)
    predictions = predict(model, data.loader(report_split, fit_config.batch_size), device)
    write_csv(predictions, store.local / "predictions.csv")
    accuracy = float((predictions.prediction == predictions.label).mean())
    training_seconds = sum(row["seconds"] for row in history)
    peak_bytes = max(row["peak_allocated_bytes"] for row in history)
    training_devices = (sorted({str(row["device"]) for row in history if row.get("device")})
                        or [training_env.get("device", "unknown")])
    store.json("result.json", {
        "accuracy": accuracy,
        "best_tune_accuracy": best, "best_epoch": epoch, "examples": len(predictions),
        "training_seconds": training_seconds,
        "peak_allocated_bytes": peak_bytes,
        "parameters": {**counts, "training_only": training_only},
        "training_environment": training_env,
        "evaluation_environment": eval_env,
        "training_devices": training_devices,
        "mixed_training_devices": len(training_devices) > 1,
        "data_metadata": data.metadata,
    }, sync=False)
    store.json("split_ids.json", data.split_ids, sync=False)
    store.complete(["best.pt", "epochs.csv", "predictions.csv", "result.json", "split_ids.json"])
    store.remove("latest.pt")
    if logger is not None:
        logger.log(
            f"Completed {run_label or store.run_id} ({store.run_id}) | {report_split} {accuracy:.2%} "
            f"| best tune {best:.2%} @ ep{epoch} | train {training_seconds:.1f}s",
            event="student_complete",
            payload={"run_id": store.run_id, "label": run_label, "accuracy": accuracy,
                     "best_tune_accuracy": best, "best_epoch": epoch, "training_seconds": training_seconds,
                     "peak_allocated_bytes": peak_bytes},
            device=device, sync_now=True,
        )
    return store
