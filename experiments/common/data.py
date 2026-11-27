"""Dataset splits, stable IDs, and dynamically padded batches."""

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np
import torch
from datasets import load_dataset
from torch.utils.data import DataLoader

from .artifacts import config_id


TASKS = {
    "sst2": (("nyu-mll/glue", "sst2"), ("sentence",), "validation", 2),
    "ag_news": (("fancyzhx/ag_news",), ("text",), "test", 4),
    "qnli": (("nyu-mll/glue", "qnli"), ("question", "sentence"), "validation", 2),
}


@dataclass
class PreparedTask:
    splits: dict
    split_ids: dict
    identity: dict
    tokenizer: object
    num_labels: int
    metadata: dict = field(default_factory=dict)

    def loader(self, split, batch_size, seed=None):
        generator = None if seed is None else torch.Generator().manual_seed(seed)
        return DataLoader(
            self.splits[split], batch_size=batch_size, shuffle=seed is not None,
            collate_fn=BatchCollator(self.tokenizer), generator=generator,
            pin_memory=torch.cuda.is_available(),
        )


class BatchCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, samples):
        # The teacher uses segment IDs for QNLI. Students see the same [SEP]-delimited tokens.
        fields = [key for key in self.tokenizer.model_input_names if key in samples[0]]
        batch = self.tokenizer.pad(
            [{key: item[key] for key in fields} for item in samples], return_tensors="pt"
        )
        batch["labels"] = torch.tensor([item["labels"] for item in samples])
        batch["index"] = torch.tensor([item["index"] for item in samples])
        batch["example_id"] = [item["example_id"] for item in samples]
        return batch


def stratified_partition(labels, tune_fraction, seed):
    generator = np.random.default_rng(seed)
    fit, tune = [], []
    for label in sorted(set(labels)):
        members = generator.permutation(np.flatnonzero(np.asarray(labels) == label)).tolist()
        if len(members) < 2:
            raise ValueError(f"Class {label} needs at least two training examples")
        count = min(len(members) - 1, max(1, round(len(members) * tune_fraction)))
        tune.extend(members[:count])
        fit.extend(members[count:])
    return sorted(fit), sorted(tune)


def sample_ids(ids, labels, limit, seed):
    if limit is None or len(ids) <= limit:
        return ids
    rng = np.random.default_rng(seed)
    groups = [rng.permutation([row for row in ids if labels[row] == label]).tolist()
              for label in sorted({labels[row] for row in ids})]
    if limit < len(groups):
        raise ValueError("The subset must retain at least one example per class")
    # Round robin keeps small smoke subsets usable for every sampler.
    selected = []
    while len(selected) < limit:
        for group in groups:
            if group:
                selected.append(group.pop())
            if len(selected) == limit:
                break
    return sorted(selected)


def tokenize(dataset, text_columns, tokenizer, max_length, example_ids):
    def encode(batch, indices):
        encoded = tokenizer(*(batch[key] for key in text_columns), truncation=True,
                            max_length=max_length)
        encoded.update(labels=batch["label"], index=indices,
                       example_id=[example_ids[index] for index in indices])
        return encoded

    return dataset.map(encode, batched=True, with_indices=True,
                       remove_columns=dataset.column_names, keep_in_memory=True)


def splits_content_hash(splits):
    """Deterministic SHA-256 over tokenized inputs and labels, independent of library versions."""
    digest = hashlib.sha256()
    for name in sorted(splits):
        split = splits[name]
        digest.update(f"split:{name}:{len(split)}\n".encode("utf-8"))
        fields = [col for col in ("example_id", "labels", "input_ids", "attention_mask", "token_type_ids")
                  if col in split.column_names]
        for field_name in fields:
            digest.update(f"field:{field_name}\n".encode("utf-8"))
            for value in split[field_name]:
                if isinstance(value, str):
                    digest.update(value.encode("utf-8"))
                elif isinstance(value, int):
                    digest.update(value.to_bytes(8, "little", signed=True))
                else:
                    digest.update(np.asarray(value, dtype=np.int32).tobytes())
                digest.update(b"\x00")
    return digest.hexdigest()[:16]


def prepare_task(task, tokenizer, max_length=128, revision=None, split_seed=2026,
                 tune_fraction=0.1, train_limit=None, eval_limit=None, raw=None):
    dataset_args, text_columns, evaluation_split, num_labels = TASKS[task]
    if raw is None:
        raw = load_dataset(*dataset_args, revision=revision)
    tokenizer_config = json.loads(tokenizer.backend_tokenizer.to_str())
    tokenizer_config.pop("truncation", None)
    tokenizer_config.pop("padding", None)
    labels = list(raw["train"]["label"])
    fit, tune = stratified_partition(labels, tune_fraction, split_seed)
    heldout = list(range(len(raw[evaluation_split])))
    selections = {
        "fit": ("train", sample_ids(fit, labels, train_limit, split_seed)),
        "tune": ("train", sample_ids(tune, labels, eval_limit, split_seed)),
        "heldout": (evaluation_split, sample_ids(
            heldout, list(raw[evaluation_split]["label"]), eval_limit, split_seed)),
    }
    split_ids = {split: [f"{source}:{row}" for row in rows]
                 for split, (source, rows) in selections.items()}
    splits = {split: tokenize(raw[source].select(rows), text_columns, tokenizer, max_length,
                              split_ids[split]) for split, (source, rows) in selections.items()}
    identity = {
        "task": task, "dataset": list(dataset_args), "revision": revision,
        "max_length": max_length, "split_seed": split_seed, "tune_fraction": tune_fraction,
        "split_ids_hash": config_id(split_ids), "tokenizer_hash": config_id(tokenizer_config),
        "content_hash": splits_content_hash(splits),
    }
    metadata = {
        "dataset_fingerprints": {split: getattr(raw[split], "_fingerprint", None)
                                 for split in ("train", evaluation_split)},
    }
    return PreparedTask(splits, split_ids, identity, tokenizer, num_labels, metadata)


def model_inputs(batch, device, include_segment_ids=False):
    fields = ["input_ids", "attention_mask"]
    if include_segment_ids and "token_type_ids" in batch:
        fields.append("token_type_ids")
    return {name: batch[name].to(device, non_blocking=True) for name in fields}
