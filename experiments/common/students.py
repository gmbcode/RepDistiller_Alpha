"""Student models for matched architecture and capacity comparisons."""

import torch
from torch import nn
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence, pad_packed_sequence

from train_nlp_crd import TransformerStudentClassifier


class RecurrentEncoder(nn.Module):
    def __init__(self, vocab_size, embedding_size, hidden, layers, dropout, pad_id, cell, directions):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size, padding_idx=pad_id)
        # Stack 1-layer cuDNN RNNs with explicit inter-layer dropout on packed.data:
        # exact same parameter count and math, while avoiding cuDNN multi-layer RNN dropout teardown bugs.
        self.layers = nn.ModuleList([
            cell(embedding_size if layer_idx == 0 else hidden * directions, hidden,
                 num_layers=1, batch_first=True, bidirectional=directions == 2)
            for layer_idx in range(layers)
        ])
        self.layer_dropout = nn.Dropout(dropout if layers > 1 else 0.0)
        self.output_size = hidden * directions

    def forward(self, input_ids, attention_mask):
        tokens = self.embedding(input_ids)
        lengths = attention_mask.sum(dim=1).clamp_min(1)
        # Packing stops the backward recurrence before it reaches right padding.
        packed = pack_padded_sequence(tokens, lengths.cpu(), batch_first=True, enforce_sorted=False)
        for layer_idx, layer in enumerate(self.layers):
            packed, _ = layer(packed)
            if layer_idx + 1 < len(self.layers) and self.layer_dropout.p > 0:
                packed = PackedSequence(
                    self.layer_dropout(packed.data),
                    packed.batch_sizes,
                    packed.sorted_indices,
                    packed.unsorted_indices,
                )
        values, _ = pad_packed_sequence(packed, batch_first=True, total_length=tokens.shape[1])
        return (values * attention_mask.unsqueeze(-1)).sum(dim=1) / lengths.unsqueeze(1)


class TransformerEncoder(nn.Module):
    def __init__(self, vocab_size, embedding_size, hidden, layers, heads, max_length, dropout, pad_id):
        super().__init__()
        # Reuse the pilot's positional embeddings, learned CLS token, and pre-norm encoder.
        pilot = TransformerStudentClassifier(vocab_size, 2, hidden, layers, heads,
                                             max_length + 1, dropout, teacher_dim=1)
        self.embedding = (pilot.embedding if embedding_size == hidden and pad_id == 0
                          else nn.Embedding(vocab_size, embedding_size, padding_idx=pad_id))
        self.input_projection = (nn.Identity() if embedding_size == hidden
                                 else nn.Linear(embedding_size, hidden, bias=False))
        self.positions = pilot.pos_embedding
        self.encoder = pilot.encoder
        self.cls_token = pilot.cls_token
        self.output_size = hidden

    def forward(self, input_ids, attention_mask):
        positions = torch.arange(input_ids.size(1), device=input_ids.device)
        tokens = self.input_projection(self.embedding(input_ids)) + self.positions(positions)
        inputs = torch.cat([self.cls_token.expand(tokens.size(0), -1, -1), tokens], dim=1)
        mask = torch.cat([torch.zeros_like(attention_mask[:, :1], dtype=torch.bool),
                          attention_mask == 0], dim=1)
        return self.encoder(inputs, src_key_padding_mask=mask)[:, 0]


class Student(nn.Module):
    def __init__(self, encoder, num_labels, dropout):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Sequential(nn.LayerNorm(encoder.output_size), nn.Dropout(dropout),
                                        nn.Linear(encoder.output_size, num_labels))

    def forward(self, input_ids, attention_mask):
        representation = self.encoder(input_ids, attention_mask)
        return self.classifier(representation), representation


def build_student(architecture, vocab_size, num_labels, pad_id, max_length, hidden=128,
                  embedding_size=128, layers=2, dropout=0.1, heads=4):
    if architecture == "transformer":
        encoder = TransformerEncoder(vocab_size, embedding_size, hidden, layers, heads,
                                     max_length, dropout, pad_id)
    else:
        cell, directions = {
            "lstm": (nn.LSTM, 1), "bilstm": (nn.LSTM, 2),
            "gru": (nn.GRU, 1), "bigru": (nn.GRU, 2),
        }[architecture]
        encoder = RecurrentEncoder(vocab_size, embedding_size, hidden, layers, dropout,
                                   pad_id, cell, directions)
    return Student(encoder, num_labels, dropout)


def parameter_counts(student):
    embedding = sum(p.numel() for p in student.encoder.embedding.parameters())
    encoder = sum(p.numel() for p in student.encoder.parameters()) - embedding
    deployed = sum(p.numel() for p in student.parameters())
    return {"embedding": embedding, "encoder": encoder, "deployed": deployed}


def matched_width(architecture, budget, layers=2, embedding_size=128, max_length=128):
    # Count actual PyTorch parameters without allocating candidate models in memory.
    with torch.device("meta"):
        candidates = [(abs(parameter_counts(build_student(
            architecture, 1, 2, 0, max_length, hidden=width, layers=layers,
            embedding_size=embedding_size,
        ))["encoder"] - budget), width) for width in range(16, 513, 4)]
    return min(candidates)[1]
