"""Notebook-facing experiment setup and matched-seed comparisons."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from transformers import AutoConfig, AutoTokenizer

from .artifacts import config_id, copy_file, read_json, write_json
from .data import prepare_task
from .objectives import OBJECTIVES, ObjectiveConfig
from .students import matched_width
from .telemetry import StudyLogger
from .training import FitConfig, Architecture, environment, student_run, teacher_run, teacher_targets, training_code_id, write_csv


@dataclass(frozen=True)
class Case:
    label: str
    objective: ObjectiveConfig
    architecture: str = "bilstm"
    budget: int | None = None
    feature: str = "final_cls"
    epochs: int | None = None
    learning_rate: float | None = None
    task: str | None = None


def cases(methods, architecture="bilstm", budget=None):
    return [Case(method, ObjectiveConfig(name=method), architecture, budget) for method in methods]


CORE = ("kd", "kd_cosine", "kd_infonce")


def resolve_model_revision(model_id, model_config, model_revision=None):
    """Resolve a HuggingFace revision without assuming private config._commit_hash exists."""
    if model_revision:
        return model_revision
    commit = getattr(model_config, "_commit_hash", None)
    if commit:
        return commit
    try:
        from huggingface_hub import try_to_load_from_cache
        cached = try_to_load_from_cache(model_id, "config.json")
        if isinstance(cached, str):
            parts = Path(cached).parts
            if "snapshots" in parts:
                idx = parts.index("snapshots")
                if idx + 1 < len(parts):
                    return parts[idx + 1]
    except Exception:
        pass
    return None


class Study:
    def __init__(self, experiment, cases, tasks, *, local, drive, mode="smoke", run_seeds=None,
                 run_cases=None, run_tasks=None, report_heldout=False, model_id="bert-base-uncased", model_revision=None,
                 dataset_revisions=None, max_length=128, microbatch=32, accumulation=1, precision="bf16",
                 student_epochs=10, student_lr=1e-3, teacher_epochs=3, teacher_lr=2e-5,
                 weight_decay=0.01, sync_every_epoch=False, log_sync_interval=45.0,
                 shared_feature_cache=False):
        if mode not in {"smoke", "screening", "confirmation"}:
            raise ValueError("Choose smoke, screening, or confirmation")
        if report_heldout and mode != "confirmation":
            raise ValueError("Held-out reporting is available in confirmation mode")
        if len({(case.task, case.label) for case in cases}) != len(cases):
            raise ValueError("Case labels must be unique per task within the notebook")
        if student_epochs < 1 or teacher_epochs < 1 or student_lr <= 0 or teacher_lr <= 0:
            raise ValueError("Epochs and learning rates must be positive")
        all_tasks = list(tasks)
        if not all_tasks or len(set(all_tasks)) != len(all_tasks):
            raise ValueError("Provide at least one unique task name")
        invalid_case_tasks = {case.task for case in cases if case.task is not None} - set(all_tasks)
        if invalid_case_tasks:
            raise ValueError(f"Case task(s) {sorted(invalid_case_tasks)} not in {all_tasks}")
        selected_tasks = set(all_tasks) if run_tasks is None else set(run_tasks)
        if not selected_tasks or selected_tasks - set(all_tasks):
            raise ValueError(f"Choose run_tasks from {all_tasks}")
        self.experiment = experiment
        self.all_tasks = all_tasks
        self.tasks = [task for task in all_tasks if task in selected_tasks]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.local = Path(local)
        self.drive = Path(drive) if drive else None
        self.mode = mode
        self.split = "heldout" if report_heldout else "tune"
        self.revisions = dataset_revisions or {}
        self.model_id = model_id
        self.sync_every_epoch = sync_every_epoch
        self.shared_feature_cache = shared_feature_cache
        model_config = AutoConfig.from_pretrained(model_id, revision=model_revision)
        if model_config.model_type != "bert":
            raise ValueError("The teacher cache expects a BERT sequence classifier")
        self.revision = resolve_model_revision(model_id, model_config, model_revision)
        self.max_length = max_length
        all_seeds = {"smoke": [42], "screening": [42, 43, 44],
                     "confirmation": [42, 43, 44, 45, 46]}[mode]
        self.all_seeds = list(all_seeds)
        self.seeds = all_seeds if run_seeds is None else list(run_seeds)
        if not self.seeds or not set(self.seeds).issubset(all_seeds):
            raise ValueError(f"Choose seeds from {all_seeds}")
        selected = {case.label for case in cases} if run_cases is None else set(run_cases)
        if not selected or selected - {case.label for case in cases}:
            raise ValueError("Select one or more case labels defined by the notebook")
        self.all_cases = list(cases)
        self.cases = [case for case in cases if case.label in selected]
        self.student_fit = FitConfig(epochs=1 if mode == "smoke" else student_epochs,
                                     batch_size=min(microbatch, 8) if mode == "smoke" else microbatch,
                                     accumulation=accumulation, learning_rate=student_lr,
                                     weight_decay=weight_decay, precision=precision)
        self.teacher_fit = replace(self.student_fit, learning_rate=teacher_lr,
                                   epochs=1 if mode == "smoke" else teacher_epochs)
        case_records = [{k: v for k, v in asdict(case).items() if not (k == "task" and v is None)}
                        for case in cases]
        identity = {"experiment": experiment, "cases": case_records, "tasks": list(tasks),
                    "split": self.split, "mode": mode, "seeds": all_seeds, "teacher": model_id,
                    "revision": self.revision, "dataset_revisions": self.revisions, "max_length": max_length,
                    "student_fit": asdict(self.student_fit), "teacher_fit": asdict(self.teacher_fit),
                    "code": training_code_id()}
        self.campaign = config_id(identity)
        self.summary = self.local / experiment / "summary" / self.campaign
        self.drive_summary = self.drive / experiment / "summary" / self.campaign if self.drive else None
        self.summary.mkdir(parents=True, exist_ok=True)
        write_json(self.summary / "study.json", {**identity, "environment": environment(self.device)})
        self.logger = StudyLogger(self.summary, self.drive_summary, sync_interval_seconds=log_sync_interval)

    def _publish(self, relative):
        if self.drive_summary:
            copy_file(self.summary / relative, self.drive_summary / relative)

    def _recorded_runs(self):
        folders = [self.summary / "runs"]
        if self.drive_summary:
            folders.insert(0, self.drive_summary / "runs")
        return {file.name: read_json(file) for folder in folders for file in folder.glob("*.json")}

    def _check_task_content_hash(self, task, content_hash):
        for existing in self._recorded_runs().values():
            if existing.get("task") != task:
                continue
            recorded_hash = existing.get("data_content_hash")
            if recorded_hash is not None and recorded_hash != content_hash:
                raise ValueError(
                    f"Dataset content hash mismatch for task {task!r} in campaign {self.campaign}: "
                    f"recorded={recorded_hash!r}, current={content_hash!r}. "
                    "Pin dataset_revisions or start a new campaign."
                )

    def run(self, *, prepared=None):
        tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        self._publish("study.json")
        env = environment(self.device)
        self.logger.log(
            f"Study {self.experiment} ({self.campaign}) | mode={self.mode} split={self.split} "
            f"| tasks={list(self.tasks)} cases={len(self.cases)} seeds={self.seeds} "
            f"| sync_every_epoch={self.sync_every_epoch} | device={env['device']}",
            event="study_start",
            payload={"experiment": self.experiment, "campaign": self.campaign, "mode": self.mode,
                     "split": self.split, "environment": env},
            device=self.device, sync_now=True,
        )
        for task in self.tasks:
            if prepared and task in prepared:
                data = prepared[task]
                if data.identity["task"] != task or data.identity["max_length"] != self.max_length:
                    raise ValueError(f"Prepared task {task!r} does not match study settings")
            else:
                data = prepare_task(task, tokenizer, max_length=self.max_length,
                                    revision=self.revisions.get(task),
                                    train_limit=64 if self.mode == "smoke" else None,
                                    eval_limit=32 if self.mode == "smoke" else None)
            self._check_task_content_hash(task, data.identity["content_hash"])
            self.logger.log(
                f"Prepared {task} | fit={len(data.splits['fit'])} tune={len(data.splits['tune'])} "
                f"heldout={len(data.splits['heldout'])} | content_hash={data.identity['content_hash']}",
                event="task_prepared",
                payload={"task": task, "content_hash": data.identity["content_hash"]},
                device=self.device,
            )
            all_task_cases = [case for case in self.all_cases if case.task in (None, task)]
            task_cases = [case for case in self.cases if case.task in (None, task)]
            feature_names = {case.feature for case in all_task_cases if OBJECTIVES[case.objective.name][1] is not None}
            shared_feature = next(iter(feature_names)) if (self.shared_feature_cache and len(feature_names) == 1) else None
            teacher, caches = None, {}
            for case in task_cases:
                objective = case.objective
                if self.mode == "smoke":
                    # Smoke retains the objective and sampler, with fewer candidates and examples.
                    objective = replace(objective, negatives=min(16, objective.negatives),
                                        score_chunk=min(8, objective.score_chunk),
                                        hard_pool=min(8, objective.hard_pool))
                architecture = Architecture(name=case.architecture)
                if case.budget is not None:
                    architecture = replace(architecture, hidden=matched_width(case.architecture, case.budget,
                                                                             max_length=self.max_length))
                case_fit = self.student_fit
                if case.epochs is not None and self.mode != "smoke":
                    case_fit = replace(case_fit, epochs=case.epochs)
                if case.learning_rate is not None:
                    case_fit = replace(case_fit, learning_rate=case.learning_rate)
                uses_kd, uses_feature = OBJECTIVES[objective.name]
                targets, target_id, used_teacher = {}, None, None
                if uses_kd or uses_feature:
                    if teacher is None:
                        teacher = teacher_run(data, self.model_id, self.revision, self.teacher_fit,
                                              self.local, self.drive, self.device,
                                              sync_every_epoch=self.sync_every_epoch, logger=self.logger)
                        teacher_res = read_json(teacher.restore("result.json"))
                        self.logger.log(
                            f"Teacher {teacher.run_id} ready | tuning accuracy {teacher_res['best_tune_accuracy']:.2%}",
                            event="teacher_ready", payload={"teacher_run": teacher.run_id,
                                                            "best_tune_accuracy": teacher_res["best_tune_accuracy"]},
                            device=self.device, sync_now=True,
                        )
                    used_teacher = teacher
                    key = case.feature if uses_feature else shared_feature
                    if key not in caches:
                        caches[key] = teacher_targets(data, teacher, key or case.feature, self.local, self.drive,
                                                      self.device, self.student_fit.batch_size, key is not None)
                        self.logger.log(
                            f"Teacher target cache {caches[key][1]} ready | feature={key or 'logits_only'}",
                            event="targets_ready", payload={"target_id": caches[key][1], "feature": key},
                            device=self.device, sync_now=True,
                        )
                    targets, target_id = caches[key]
                for seed in self.seeds:
                    run_label = f"{task} | {case.label} | seed {seed}"
                    self.logger.log(f"Starting {run_label}", event="student_start",
                                    payload={"task": task, "case": case.label, "seed": seed}, device=self.device)
                    run = student_run(data, architecture, replace(case_fit, seed=seed), objective,
                                      used_teacher, targets, target_id, self.experiment, self.local, self.drive,
                                      self.device, self.split, sync_every_epoch=self.sync_every_epoch,
                                      logger=self.logger, run_label=run_label)
                    result = read_json(run.restore("result.json"))
                    path = run.local.relative_to(self.local).as_posix()
                    train_env = result.get("training_environment", result.get("environment", {}))
                    eval_env = result.get("evaluation_environment", result.get("environment", {}))
                    train_devices = result.get("training_devices") or [train_env.get("device")]
                    skip_keys = {"parameters", "environment", "training_environment",
                                 "evaluation_environment", "training_devices", "data_metadata"}
                    row = {"case": case.label, "task": task, "seed": seed, "run": path,
                           "data_content_hash": data.identity["content_hash"],
                           "split": self.split, "architecture": case.architecture, "hidden": architecture.hidden,
                           "budget": case.budget, "feature": case.feature, "method": objective.name,
                           "epochs": case_fit.epochs, "learning_rate": case_fit.learning_rate,
                           "teacher_run": used_teacher.run_id if used_teacher else None,
                           "teacher_tune_accuracy": (
                               read_json(used_teacher.restore("result.json"))["best_tune_accuracy"]
                               if used_teacher else None
                           ),
                           "sampler": objective.sampler, "target": objective.target, "bank": objective.bank,
                           "training_device": train_env.get("device"),
                           "training_devices": ",".join(str(d) for d in train_devices if d),
                           "evaluation_device": eval_env.get("device"),
                           **{key: value for key, value in result.items() if key not in skip_keys},
                           **{f"params_{key}": value for key, value in result["parameters"].items()}}
                    relative = Path("runs") / f"{config_id({'task': task, 'case': case.label, 'seed': seed})}.json"
                    write_json(self.summary / relative, row)
                    self._publish(relative)
        self.logger.log(f"Study {self.experiment} run loop finished", event="study_run_complete",
                        device=self.device, sync_now=True)

    def _read_run(self, relative, name):
        path = self.local / relative / name
        if not path.exists() and self.drive:
            path = self.drive / relative / name
        return pd.read_csv(path)

    def summarize(self, contrasts, interactions=()):
        manifests = self._recorded_runs()
        if not manifests:
            raise ValueError("No complete runs recorded for this configuration")
        runs = pd.DataFrame(list(manifests.values())).sort_values(["task", "case", "seed"])
        if "data_content_hash" in runs.columns:
            for task, group in runs.groupby("task"):
                hashes = set(group["data_content_hash"].dropna().astype(str))
                if len(hashes) > 1 or (hashes and group["data_content_hash"].isna().any()):
                    raise ValueError(
                        f"Refusing to summarize mixed dataset versions for task {task!r}: {sorted(hashes)}"
                    )
        summary = runs.groupby(["task", "case"], sort=False).agg(
            seeds=("seed", "size"), mean_accuracy=("accuracy", "mean"), seed_std=("accuracy", "std"),
            mean_training_seconds=("training_seconds", "mean"),
            peak_allocated_bytes=("peak_allocated_bytes", "max"), params_deployed=("params_deployed", "first"),
        ).reset_index()
        rows = []
        for task, task_runs in runs.groupby("task"):
            predictions = {label: {int(row.seed): self._read_run(row.run, "predictions.csv")
                                   for row in group.itertuples()}
                           for label, group in task_runs.groupby("case")}
            for candidate, baseline in contrasts:
                comparison = paired_result(predictions, [candidate, baseline], [1, -1])
                if comparison:
                    rows.append({"task": task, "contrast": f"{candidate} vs {baseline}", **comparison})
            for first, second, third, fourth in interactions:
                comparison = paired_result(predictions, [first, second, third, fourth], [1, -1, -1, 1])
                if comparison:
                    rows.append({"task": task, "contrast": f"({first} vs {second}) vs ({third} vs {fourth})",
                                 **comparison})
        paired = pd.DataFrame(rows, columns=["task", "contrast", "seeds", "examples",
                                             "delta_pp", "seed_std_pp", "low_pp", "high_pp",
                                             "seeds_positive"])
        epoch_rows = []
        for row in runs.itertuples():
            epoch_rows.append(self._read_run(row.run, "epochs.csv").assign(task=row.task, case=row.case, seed=row.seed))
        history = pd.concat(epoch_rows, ignore_index=True)
        self._publish("study.json")
        for name, table in (("runs.csv", runs), ("summary.csv", summary), ("paired.csv", paired),
                            ("epochs.csv", history)):
            write_csv(table, self.summary / name)
            self._publish(name)
        plot_accuracy(summary, self.summary / "accuracy.png")
        self._publish("accuracy.png")
        report = [f"# {self.experiment}", "", f"Mode: {self.mode}. Evaluation split: {self.split}.", "",
                  "Accuracy is stored as a fraction. Paired differences use percentage points.",
                  "Intervals resample paired seeds and example IDs. Small seed counts are exploratory.", ""]
        for row in summary.itertuples():
            report.append(f"- {row.task}, {row.case}: {row.mean_accuracy:.2%} across {row.seeds} seed(s).")
        (self.summary / "summary.md").write_text("\n".join(report) + "\n", encoding="utf-8")
        self._publish("summary.md")
        self.logger.log(f"Exported summary tables and chart to {self.drive_summary or self.summary}",
                        event="summary_complete", device=self.device, sync_now=True)
        return summary, paired, history


def paired_result(predictions, labels, coefficients, draws=1000):
    candidates = [predictions.get(label, {}) for label in labels]
    shared = sorted(set.intersection(*(set(results) for results in candidates)))
    if not shared:
        return None
    differences = []
    expected_gold = None
    for seed in shared:
        difference = None
        for runs, coefficient in zip(candidates, coefficients, strict=True):
            frame = runs[seed].sort_values("example_id").reset_index(drop=True)
            gold = frame[["example_id", "label"]]
            if expected_gold is None:
                expected_gold = gold
            elif not expected_gold.equals(gold):
                raise ValueError("Paired comparisons require identical examples and labels")
            correct = (frame.prediction == frame.label).to_numpy(dtype=np.int8) * coefficient
            difference = correct if difference is None else difference + correct
        differences.append(difference)
    values = np.stack(differences)
    per_seed_pp = values.mean(axis=1) * 100
    rng = np.random.default_rng(2026)
    if len(shared) >= 2:
        means = [values[np.ix_(rng.integers(values.shape[0], size=values.shape[0]),
                              rng.integers(values.shape[1], size=values.shape[1]))].mean() for _ in range(draws)]
        low, high = (np.quantile(means, [0.025, 0.975]) * 100).tolist()
        seed_std = float(per_seed_pp.std(ddof=1))
    else:
        low, high, seed_std = None, None, None
    return {"seeds": len(shared), "examples": values.shape[1], "delta_pp": 100 * values.mean(),
            "seed_std_pp": seed_std, "low_pp": low, "high_pp": high,
            "seeds_positive": int((per_seed_pp > 0).sum())}


def plot_accuracy(summary, path):
    tasks = list(summary.task.unique())
    fig, axes = plt.subplots(len(tasks), 1, figsize=(9, max(3, len(summary) * 0.32 + len(tasks))),
                             squeeze=False, layout="constrained")
    for axis, task in zip(axes[:, 0], tasks, strict=True):
        rows = summary[summary.task == task]
        axis.barh(rows.case, rows.mean_accuracy * 100, xerr=rows.seed_std.fillna(0) * 100, color="#287870")
        axis.invert_yaxis()
        axis.set(title=task, xlabel="Accuracy (%) with seed standard deviation", xlim=(0, 100))
    fig.savefig(path, dpi=140)
    plt.close(fig)
