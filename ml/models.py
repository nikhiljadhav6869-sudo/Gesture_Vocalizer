"""Compact shared encoders with separate language adapters and label spaces."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .landmarks import DIM, STEPS

WIDTH = 96
BOTTLENECK = 16
ARCHITECTURES = ("gru", "tcn", "transformer")


class CausalBlock(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.pad = dilation * 2
        self.conv = nn.Conv1d(WIDTH, WIDTH, 3, dilation=dilation)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self, x):
        y = self.conv(F.pad(x.transpose(1, 2), (self.pad, 0))).transpose(1, 2)
        return self.norm(x + F.relu(y))


class AttentionBlock(nn.Module):
    """Explicit small attention block for portable ONNX operators."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(WIDTH, WIDTH * 3)
        self.output = nn.Linear(WIDTH, WIDTH)
        self.norm1 = nn.LayerNorm(WIDTH)
        self.norm2 = nn.LayerNorm(WIDTH)
        self.ff = nn.Sequential(
            nn.Linear(WIDTH, WIDTH * 2), nn.ReLU(), nn.Linear(WIDTH * 2, WIDTH)
        )

    def forward(self, x, mask):
        batch = x.shape[0]
        q, k, v = (
            self.qkv(x)
            .reshape(batch, STEPS, 3, 4, WIDTH // 4)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(WIDTH // 4)
        weights = scores.masked_fill(~mask[:, None, None, :], -1e4).softmax(dim=-1)
        y = (weights @ v).transpose(1, 2).reshape(batch, STEPS, WIDTH)
        x = self.norm1(x + self.output(y))
        return self.norm2(x + self.ff(x))


class Encoder(nn.Module):
    def __init__(self, architecture):
        super().__init__()
        if architecture not in ARCHITECTURES:
            raise ValueError("Unknown architecture")
        self.architecture = architecture
        self.input = nn.Sequential(
            nn.Linear(DIM, WIDTH), nn.LayerNorm(WIDTH), nn.ReLU()
        )
        self.register_buffer("positions", torch.arange(STEPS))
        if architecture == "gru":
            self.temporal = nn.GRU(WIDTH, WIDTH, batch_first=True)
        elif architecture == "tcn":
            self.temporal = nn.Sequential(*(CausalBlock(d) for d in (1, 2, 4, 8)))
        else:
            self.position_embedding = nn.Parameter(torch.randn(1, STEPS, WIDTH) * 0.02)
            self.temporal = nn.ModuleList([AttentionBlock(), AttentionBlock()])

    def forward(self, frames, lengths):
        mask = self.positions[None, :] < lengths[:, None]
        x = self.input(frames)
        if self.architecture == "gru":
            x, _ = self.temporal(x)
        elif self.architecture == "tcn":
            x = self.temporal(x)
        else:
            x = x + self.position_embedding
            for block in self.temporal:
                x = block(x, mask)
        return (x * mask[:, :, None]).sum(dim=1) / lengths[:, None].to(x.dtype).clamp(
            min=1
        )


class LanguageHead(nn.Module):
    def __init__(self, labels):
        super().__init__()
        self.adapter = nn.Sequential(
            nn.Linear(WIDTH, BOTTLENECK), nn.ReLU(), nn.Linear(BOTTLENECK, WIDTH)
        )
        self.classifier = nn.Linear(WIDTH, labels)

    def forward(self, encoded):
        return self.classifier(encoded + self.adapter(encoded))


class MultilingualModel(nn.Module):
    def __init__(self, architecture, labels):
        super().__init__()
        self.encoder = Encoder(architecture)
        self.heads = nn.ModuleDict(
            {language: LanguageHead(len(names)) for language, names in labels.items()}
        )

    def forward(self, frames, lengths, language):
        return self.heads[language](self.encoder(frames, lengths))

    def freeze_for_language(self, language):
        for parameter in self.parameters():
            parameter.requires_grad_(False)
        for parameter in self.heads[language].parameters():
            parameter.requires_grad_(True)


class LanguageModel(nn.Module):
    """Export wrapper includes the shared encoder and exactly one language head."""

    def __init__(self, model, language):
        super().__init__()
        self.encoder = model.encoder
        self.head = model.heads[language]

    def forward(self, frames, lengths):
        return self.head(self.encoder(frames, lengths))
