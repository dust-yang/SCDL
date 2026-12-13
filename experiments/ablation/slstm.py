"""Candidate-conditioned sLSTM."""
from __future__ import annotations
import numpy as np
import torch
from torch import nn
R = 62

@torch.jit.script
def slstm_scan(gates: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    batch = gates.size(1)
    heads = gates.size(2)
    width = gates.size(4)
    h = gates.new_zeros((batch, heads, width))
    c = torch.zeros_like(h)
    n = torch.zeros_like(h)
    m = torch.zeros_like(h)
    outputs = torch.jit.annotate(list[torch.Tensor], [])
    for t in range(gates.size(0)):
        recurrent = torch.bmm(h.transpose(0, 1), weight).transpose(0, 1)
        recurrent = recurrent.reshape(batch, heads, 4, width)
        values = gates[t] + recurrent + bias
        z = values[:, :, 0, :]
        input_gate = values[:, :, 1, :]
        forget_gate = torch.nn.functional.logsigmoid(values[:, :, 2, :])
        output_gate = values[:, :, 3, :]
        next_m = torch.maximum(forget_gate + m, input_gate)
        i = torch.exp(input_gate - next_m)
        f = torch.exp(forget_gate + m - next_m)
        c = f * c + i * torch.tanh(z)
        n = f * n + i
        h = torch.sigmoid(output_gate) * c / n.clamp_min(1e-6)
        m = next_m
        outputs.append(h.reshape(batch, heads * width))
    return torch.stack(outputs, dim=1)


class CandidateSLSTM(nn.Module):
    """Causal candidate encoder; the prediction head is optional."""

    def __init__(
        self,
        hidden_dim: int = 20,
        heads: int = 4,
        with_prediction: bool = True,
        input_channels: int = 2,
        embedding_start: int = R,
    ):
        super().__init__()
        if hidden_dim % heads:
            raise ValueError("hidden_dim must be divisible by heads")
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.width = hidden_dim // heads
        self.with_prediction = with_prediction
        self.input_channels = input_channels
        self.embedding_start = embedding_start
        self.front = nn.Conv1d(input_channels, hidden_dim, 1)
        self.norm = nn.LayerNorm(hidden_dim)
        self.gates = nn.Linear(hidden_dim, 4 * hidden_dim)
        self.recurrent = nn.Parameter(torch.empty(heads, self.width, 4 * self.width))
        nn.init.orthogonal_(self.recurrent.view(heads * self.width, 4 * self.width))
        self.bias = nn.Parameter(torch.zeros(heads, 4, self.width))
        with torch.no_grad():
            self.bias[:, 2, :].fill_(1.0)
        self.outnorm = nn.GroupNorm(heads, hidden_dim)
        self.head = nn.Conv1d(hidden_dim, 1, 1) if with_prediction else None

    def forward(self, x: torch.Tensor, return_embedding: bool = False, return_sequence: bool = False):
        y = self.front(x).transpose(1, 2)
        batch, _, _ = y.shape
        gates = self.gates(self.norm(y)).reshape(
            batch, y.size(1), self.heads, 4, self.width
        ).transpose(0, 1).contiguous()
        hidden = slstm_scan(gates, self.recurrent, self.bias)
        hidden = self.outnorm(hidden.reshape(batch * y.size(1), self.hidden_dim, 1))
        hidden = hidden.reshape(batch, y.size(1), self.hidden_dim)
        hidden = (y + hidden).transpose(1, 2)
        if return_sequence:
            return hidden
        prediction = self.head(hidden).squeeze(1) if self.head is not None else None
        if self.embedding_start >= hidden.size(-1):
            raise ValueError("Embedding pooling starts beyond the encoded sequence")
        embedding = hidden[:, :, self.embedding_start:].mean(-1)
        return (prediction, embedding) if return_embedding else prediction


def candidate_input(x, y, window_index: int, delay: int) -> np.ndarray:
    """Build a causal, masked I/O pair for one candidate delay."""
    start = 25 + 100 * window_index
    offsets = np.arange(-R, 100, dtype=np.int64)
    x_index = np.clip(start + offsets - int(delay), 0, len(x) - 1)
    y_index = np.clip(start + offsets - 1, 0, len(y) - 1)
    pair = np.stack([x[x_index], y[y_index]], axis=0).astype(np.float32)
    local_start = window_index * 100
    invalid_x = (offsets < 0) & ((offsets < -25) | (start + offsets - int(delay) < local_start))
    invalid_y = (offsets < 0) & (y_index < local_start)
    pair[0, invalid_x] = 0.0
    pair[1, invalid_y] = 0.0
    return pair


def gap(scores) -> float:
    """Median top-two score separation used for score-scale calibration."""
    return float(
        np.median(
            np.concatenate(
                [np.diff(np.sort(score, axis=1)[:, -2:], axis=1).ravel() for score in scores]
            )
        )
    )



class RelationSLSTM(nn.Module):
    """Shared temporal features and independent relation readouts."""

    def __init__(self, dynamic=True):
        super().__init__()
        self.dynamic = dynamic
        self.encoder = CandidateSLSTM(20, with_prediction=True, input_channels=2, embedding_start=R)
        initial_head = self.encoder.head
        self.encoder.head = None
        self.extra = nn.Conv1d(20, 4, 1)
        self.prediction = nn.Conv1d(24, 1, 1)
        with torch.no_grad():
            self.prediction.weight.zero_()
            self.prediction.weight[:, :20].copy_(initial_head.weight)
            self.prediction.bias.copy_(initial_head.bias)
        self.relation = nn.Sequential(nn.Linear(24, 32), nn.GELU(), nn.Linear(32, 24))
        self.relation_score = nn.Sequential(nn.Linear(24, 24), nn.GELU(), nn.Linear(24, 1))
        nn.init.zeros_(self.relation_score[-1].weight)
        nn.init.zeros_(self.relation_score[-1].bias)

    def latent(self, x):
        h = self.encoder(x, return_sequence=True)
        return torch.cat((h, self.extra(h)), 1)

    def score_candidates(self, z):
        group = z.reshape(-1, 26, z.size(-1))
        relative = group - group.mean(1, keepdim=True)
        rms = relative.square().mean((1, 2), keepdim=True).add(1e-8).sqrt()
        return self.relation_score((relative / rms).reshape_as(z)).squeeze(-1)

    def components(self, x, target):
        h = self.latent(x)
        pooled = h[:, :, R:].mean(-1)
        z = self.relation(pooled)
        if not self.dynamic:
            pure = self.score_candidates(z)
            unavailable = torch.full_like(pure, float('nan'))
            return pure, z, pure, unavailable, unavailable, pooled
        pure = self.relation_score(z).squeeze(-1)
        e = (self.prediction(h).squeeze(1)[:, R:] - target).square().mean(-1)
        dyn = -2 * torch.log(e + 5e-5)
        combined = dyn + .25 * torch.tanh(pure)
        return combined, z, pure, dyn, e, pooled
