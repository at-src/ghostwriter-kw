"""FLARE Large's own Transformer decoder, re-implemented in plain PyTorch.

The layer maths follows fairseq's pre-norm TransformerDecoderLayer, and the parameter
names match the `decoder.*` part of the FLARE finetuned checkpoint, so its weights load
directly. Decoding is beam search with length normalisation, as in fairseq's generator.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

BOS, PAD, EOS, UNK = 0, 1, 2, 3


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, q, kv, causal: bool) -> torch.Tensor:
        b, tq, d = q.shape
        tk = kv.shape[1]
        h = self.heads

        def split(x, t):
            return x.view(b, t, h, d // h).transpose(1, 2)

        out = F.scaled_dot_product_attention(split(self.q_proj(q), tq), split(self.k_proj(kv), tk),
                                             split(self.v_proj(kv), tk), is_causal=causal)
        return self.out_proj(out.transpose(1, 2).reshape(b, tq, d))


class _Layer(nn.Module):
    def __init__(self, dim: int, ffn: int, heads: int) -> None:
        super().__init__()
        self.self_attn = _Attention(dim, heads)
        self.self_attn_layer_norm = nn.LayerNorm(dim)
        self.encoder_attn = _Attention(dim, heads)
        self.encoder_attn_layer_norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, ffn)
        self.fc2 = nn.Linear(ffn, dim)
        self.final_layer_norm = nn.LayerNorm(dim)

    def forward(self, x, enc):
        x = x + self.self_attn(self.self_attn_layer_norm(x), self.self_attn_layer_norm(x), causal=True)
        x = x + self.encoder_attn(self.encoder_attn_layer_norm(x), enc, causal=False)
        return x + self.fc2(F.relu(self.fc1(self.final_layer_norm(x))))


def _sinusoids(num: int, dim: int, padding_idx: int) -> torch.Tensor:
    half = dim // 2
    scale = math.log(10000) / (half - 1)
    freqs = torch.exp(torch.arange(half, dtype=torch.float) * -scale)
    angles = torch.arange(num, dtype=torch.float)[:, None] * freqs[None]
    emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)
    emb[padding_idx] = 0
    return emb


class SmallDecoder(nn.Module):
    def __init__(self, vocab: int, dim: int = 768, ffn: int = 3072, heads: int = 4, layers: int = 6,
                 max_positions: int = 2048) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim, padding_idx=PAD)
        self.layers = nn.ModuleList(_Layer(dim, ffn, heads) for _ in range(layers))
        self.layer_norm = nn.LayerNorm(dim)
        self.register_buffer("positions", _sinusoids(max_positions + PAD + 1, dim, PAD), persistent=False)

    def forward(self, tokens: torch.Tensor, enc: torch.Tensor) -> torch.Tensor:
        """tokens: B×L, enc: B×T×D. Returns log-probabilities B×L×vocab."""
        pos = torch.arange(tokens.shape[1], device=tokens.device) + PAD + 1
        x = self.embed_tokens(tokens) + self.positions[pos].to(enc.dtype)
        for layer in self.layers:
            x = layer(x, enc)
        x = self.layer_norm(x)
        return F.log_softmax(F.linear(x, self.embed_tokens.weight).float(), dim=-1)

    @torch.no_grad()
    def beam_search(self, enc: torch.Tensor, beam: int = 10, max_len: int | None = None) -> list[int]:
        """enc: 1×T×D. Returns the best token sequence without the start and end tokens."""
        max_len = max_len or enc.shape[1]
        seqs = torch.full((1, 1), EOS, dtype=torch.long, device=enc.device)
        scores = torch.zeros(1, device=enc.device)
        finished: list[tuple[float, list[int]]] = []
        for step in range(1, max_len + 1):
            logp = self(seqs, enc.expand(seqs.shape[0], -1, -1))[:, -1]
            logp[:, [BOS, PAD, UNK]] = -math.inf
            if step == max_len:
                logp[:, :EOS] = -math.inf
                logp[:, EOS + 1:] = -math.inf
            cand = (scores[:, None] + logp).view(-1)
            top, idx = cand.topk(min(2 * beam, cand.numel()))
            vocab = logp.shape[1]
            new_seqs, new_scores = [], []
            for s, i in zip(top.tolist(), idx.tolist()):
                src, tok = divmod(i, vocab)
                if tok == EOS:
                    finished.append((s / step, seqs[src, 1:].tolist()))
                else:
                    new_seqs.append(torch.cat([seqs[src], seqs.new_tensor([tok])]))
                    new_scores.append(s)
                if len(new_seqs) == beam:
                    break
            if len(finished) >= beam or not new_seqs:
                break
            seqs = torch.stack(new_seqs)
            scores = torch.tensor(new_scores, device=enc.device)
        if not finished:
            return seqs[0, 1:].tolist()
        return max(finished, key=lambda f: f[0])[1]


def load_symbols(dict_path: Path) -> list[str]:
    """fairseq Dictionary order: four special symbols, then one symbol per line of dict.wrd.txt."""
    symbols = ["<s>", "<pad>", "</s>", "<unk>"]
    for line in Path(dict_path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            symbols.append(line.rsplit(" ", 1)[0])
    return symbols


def detokenise(tokens: list[int], symbols: list[str]) -> str:
    pieces = [symbols[t] for t in tokens if t > UNK]
    return "".join(pieces).replace("\u2581", " ").strip()


def decoder_state_from_checkpoint(model_sd: dict) -> dict:
    return {k[len("decoder."):]: v for k, v in model_sd.items()
            if k.startswith("decoder.") and not k.endswith("_float_tensor")}
