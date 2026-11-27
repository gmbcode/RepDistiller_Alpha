"""Logit KD, sentence feature matching, and controlled negative sampling."""

from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from crd.criterion import CRDLoss


@dataclass(frozen=True)
class ObjectiveConfig:
    name: str = "ce"
    kd_weight: float = 0.5
    kd_temperature: float = 2.0
    feature_weight: float = 0.5
    temperature: float = 0.07
    negatives: int = 512
    score_chunk: int = 256
    sampler: str = "uniform"
    hard_fraction: float = 0.25
    hard_pool: int = 512
    bank: str = "cached"
    momentum: float = 0.5
    target: str = "exact"
    shuffle_seed: int = 2026
    relation_temperature: float = 0.1
    relation_weight: float = 0.5
    projection_size: int = 128


OBJECTIVES = {
    "ce": (False, None), "kd": (True, None), "infonce": (False, "infonce"),
    "kd_cosine": (True, "cosine"), "kd_infonce": (True, "infonce"),
    "kd_soft": (True, "soft"), "kd_original_crd": (True, "original_crd"),
}


def hinton_kl(student_logits, teacher_logits, temperature):
    return F.kl_div(F.log_softmax(student_logits.float() / temperature, dim=-1),
                    F.softmax(teacher_logits.float() / temperature, dim=-1),
                    reduction="batchmean") * temperature ** 2


def same_label_permutation(labels, seed):
    result = torch.arange(len(labels))
    generator = torch.Generator().manual_seed(seed)
    for label in labels.unique():
        members = torch.where(labels == label)[0]
        order = members[torch.randperm(len(members), generator=generator)]
        # A random cycle makes every non-singleton example lose its exact target.
        result[order] = order.roll(1)
    return result


def assign_features(features, labels, kind, seed):
    features = F.normalize(features.float(), dim=-1)
    if kind == "within_label_shuffle":
        return features[same_label_permutation(labels, seed)]
    if kind == "centroid":
        for label in labels.unique():
            members = labels == label
            features[members] = F.normalize(features[members].mean(dim=0), dim=0)
    elif kind != "exact":
        raise ValueError(f"Unknown feature target {kind!r}")
    return features


class NegativeSampler:
    def __init__(self, labels, policy, config, teacher_features=None):
        if policy not in {"uniform", "opposite", "hard_opposite"}:
            raise ValueError(f"Unknown negative sampler {policy!r}")
        if not 0.0 <= config.hard_fraction <= 1.0:
            raise ValueError("hard_fraction must be between 0 and 1")
        self.labels = labels
        self.policy = policy
        self.config = config
        self.opposite = {} if policy == "uniform" else {
            label: torch.where(labels != label)[0] for label in labels.unique().tolist()
        }
        if len(labels) < 2 or any(len(pool) == 0 for pool in self.opposite.values()):
            raise ValueError("Negative sampling needs at least two eligible training examples")
        self.hard_neighbors = None
        if policy == "hard_opposite" and teacher_features is not None:
            self.hard_neighbors = self._precompute_hard_neighbors(teacher_features)

    @torch.no_grad()
    def _precompute_hard_neighbors(self, teacher_features):
        hard_count = round(self.config.negatives * self.config.hard_fraction)
        if hard_count == 0:
            return None
        min_pool = min(len(pool) for pool in self.opposite.values())
        band = min(max(hard_count, self.config.hard_pool), min_pool)
        neighbors = torch.empty((len(self.labels), band), dtype=torch.int32, device=self.labels.device)
        for label, pool in self.opposite.items():
            anchors = torch.where(self.labels == label)[0]
            pool_features = teacher_features[pool]
            # Bound the similarity tile to ~128 MB in FP32 regardless of corpus size.
            chunk = max(64, min(1024, 32_000_000 // max(1, len(pool))))
            for start in range(0, len(anchors), chunk):
                rows = anchors[start:start + chunk]
                sims = teacher_features[rows] @ pool_features.T
                top = sims.topk(band, dim=1, largest=True, sorted=False).indices
                neighbors[rows] = pool[top].to(torch.int32)
        return neighbors

    def _other_labels(self, anchors, count):
        samples = anchors.new_empty((len(anchors), count))
        anchor_labels = self.labels[anchors]
        for label, pool in self.opposite.items():
            rows = torch.where(anchor_labels == label)[0]
            if len(rows) == 0:
                continue
            choices = torch.randint(len(pool), (len(rows), count), device=anchors.device)
            samples[rows] = pool[choices]
        return samples

    @torch.no_grad()
    def __call__(self, anchors, teacher_features):
        count = self.config.negatives
        if self.policy == "uniform":
            draws = torch.randint(len(self.labels) - 1, (len(anchors), count), device=anchors.device)
            return draws + (draws >= anchors[:, None])
        if self.policy == "opposite":
            return self._other_labels(anchors, count)
        hard_count = round(count * self.config.hard_fraction)
        if hard_count == 0:
            return self._other_labels(anchors, count)
        if self.hard_neighbors is None:
            self.hard_neighbors = self._precompute_hard_neighbors(teacher_features)
        band = self.hard_neighbors.size(1)
        candidates = self.hard_neighbors[anchors].long()
        if band == hard_count:
            hard = candidates
        elif band > hard_count:
            # Sample distinct boundary neighbors from the precomputed top-M band.
            pick = torch.rand((len(anchors), band), device=anchors.device).topk(hard_count, dim=1).indices
            hard = candidates.gather(1, pick)
        else:
            pick = torch.randint(band, (len(anchors), hard_count), device=anchors.device)
            hard = candidates.gather(1, pick)
        if hard_count == count:
            return hard
        return torch.cat((hard, self._other_labels(anchors, count - hard_count)), dim=1)


def candidate_scores(queries, bank, indices):
    return torch.bmm(bank[indices], queries.unsqueeze(-1)).squeeze(-1)


def chunked_scores(queries, bank, indices, chunk):
    if indices.size(1) <= chunk:
        return candidate_scores(queries, bank, indices)
    # Recompute each gathered block in backward instead of retaining the full B×K×D tensor.
    return torch.cat([checkpoint(candidate_scores, queries, bank, block, use_reentrant=False)
                      for block in indices.split(chunk, dim=1)], dim=1)


class StudentObjective(nn.Module):
    def __init__(self, config, student_dim, targets, labels, device):
        super().__init__()
        self.config = config
        self.use_kd, self.feature_loss = OBJECTIVES[config.name]
        self.sampler = None
        self.projection = None
        self.original = None
        self.register_buffer("labels", labels.to(device), persistent=False)
        self.register_buffer("teacher_logits", targets.get("logits", torch.empty(0)).to(device),
                             persistent=False)
        if self.feature_loss is None:
            return
        assigned = assign_features(targets["features"], labels, config.target, config.shuffle_seed)
        self.register_buffer("features", assigned.to(device), persistent=False)
        if self.feature_loss != "cosine":
            self.sampler = NegativeSampler(self.labels, config.sampler, config, teacher_features=self.features)
        if self.feature_loss == "original_crd":
            self.original = CRDLoss(SimpleNamespace(
                s_dim=student_dim, t_dim=assigned.size(1), feat_dim=config.projection_size,
                n_data=len(labels), nce_k=config.negatives, nce_t=config.temperature,
                nce_m=config.momentum,
            )).to(device)
            return
        self.projection = nn.Sequential(nn.Linear(student_dim, config.projection_size), nn.ReLU(),
                                        nn.Linear(config.projection_size, assigned.size(1))).to(device)
        if self.sampler is not None:
            bank = self.features if config.bank == "cached" else F.normalize(
                torch.randn_like(self.features), dim=1)
            self.register_buffer("memory", bank, persistent=config.bank != "cached")

    def forward(self, logits, representation, labels, rows):
        config = self.config
        ce = F.cross_entropy(logits.float(), labels)
        kd = hinton_kl(logits, self.teacher_logits[rows], config.kd_temperature) if self.use_kd else ce.new_zeros(())
        feature = ce.new_zeros(())
        diagnostics = {}
        if self.feature_loss is not None:
            feature, diagnostics = self._feature(representation.float(), rows)
        total = ce + config.kd_weight * kd + config.feature_weight * feature
        return total, {"loss": total.detach(), "ce": ce.detach(), "kd": kd.detach(),
                       "feature": feature.detach(), **diagnostics}

    def _feature(self, representation, rows):
        if self.feature_loss == "cosine":
            student = F.normalize(self.projection(representation), dim=1)
            return 1 - (student * self.features[rows]).sum(dim=1).mean(), {}
        negatives = self.sampler(rows, self.features)
        teacher = self.features[rows]
        with torch.no_grad():
            similarities = torch.cat([candidate_scores(teacher, self.features, block)
                                      for block in negatives.split(self.config.score_chunk, dim=1)], dim=1)
            diagnostics = {"same_label_rate": (self.labels[negatives] == self.labels[rows, None]).float().mean(),
                           "negative_similarity": similarities.mean()}
        if self.feature_loss == "original_crd":
            return self.original(representation, teacher, rows,
                                 torch.cat((rows[:, None], negatives), dim=1)).squeeze(), diagnostics
        student = F.normalize(self.projection(representation), dim=1)
        positives = (student * teacher).sum(dim=1, keepdim=True)
        negative_scores = chunked_scores(student, self.memory, negatives, self.config.score_chunk)
        scores = torch.cat((positives, negative_scores), dim=1) / self.config.temperature
        anchors = rows.new_zeros(len(rows))
        hard = F.cross_entropy(scores, anchors)
        if self.feature_loss != "soft":
            return hard, diagnostics
        relations = torch.cat((torch.ones_like(positives), similarities), dim=1)
        target = F.softmax(relations / self.config.relation_temperature, dim=1)
        soft = -(target * F.log_softmax(scores, dim=1)).sum(dim=1).mean()
        return (1 - self.config.relation_weight) * hard + self.config.relation_weight * soft, diagnostics

    @torch.no_grad()
    def update_bank(self, rows):
        if self.sampler is not None and self.original is None and self.config.bank == "momentum":
            m = self.config.momentum
            self.memory[rows] = F.normalize(m * self.memory[rows] + (1 - m) * self.features[rows], dim=1)
