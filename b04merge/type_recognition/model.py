"""Standalone definition of the per-station object-level BiGRU classifier.

Copied from the v7 engineering package (``train_object_pure_bigru.ObjectPulseBiGRU``)
without the training code, so inference only needs ``torch`` and ``numpy``.
"""

import torch
from torch import nn
from torch.nn.utils.rnn import PackedSequence, pack_padded_sequence, pad_packed_sequence

from .pdw_features import INPUT_SIZE, SEQ_DIM


class ObjectPulseBiGRU(nn.Module):
    def __init__(self, input_size=INPUT_SIZE, hidden_size=128, num_layers=2,
                 classes=8, dropout=.2):
        super().__init__()
        self.input_projection = nn.Linear(input_size, hidden_size)
        self.gru_layers = nn.ModuleList([
            nn.GRU(hidden_size if i == 0 else hidden_size * 2, hidden_size,
                   batch_first=True, bidirectional=True) for i in range(num_layers)])
        self.dropout = nn.Dropout(dropout)
        self.pulse_head = nn.Linear(hidden_size * 2, classes)
        self.attention = nn.Linear(hidden_size * 2, 1)
        self.object_head = nn.Linear(hidden_size * 4 + SEQ_DIM, classes)
        self.pair_head = nn.Linear(hidden_size * 4 + SEQ_DIM, 4)

    def forward(self, x, lengths, valid):
        packed = pack_padded_sequence(self.input_projection(x), lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        for i, layer in enumerate(self.gru_layers):
            packed, _ = layer(packed)
            if i + 1 < len(self.gru_layers):
                packed = PackedSequence(self.dropout(packed.data), packed.batch_sizes,
                                        packed.sorted_indices, packed.unsorted_indices)
        values, _ = pad_packed_sequence(packed, batch_first=True, total_length=x.shape[1])
        pulse_logits = self.pulse_head(values)
        scores = self.attention(values).squeeze(-1).masked_fill(~valid, -1e9)
        weights = torch.softmax(scores, dim=1)
        pooled_attention = (values * weights.unsqueeze(-1)).sum(dim=1)
        pooled_mean = (values * valid.unsqueeze(-1)).sum(dim=1) / lengths.unsqueeze(-1)
        sequence_stats = x[:, 0, -SEQ_DIM:]
        pooled = torch.cat([pooled_attention, pooled_mean, sequence_stats], dim=-1)
        return self.object_head(pooled), pulse_logits, self.pair_head(pooled)
