"""The FLARE Large visual encoder, for inference only.

Parameter names match the encoder part of the released FLARE checkpoints
(`encoder.w2v_model.*` with that prefix removed), so their weights load directly.
Only the video path is kept: audio input, masking and pretraining heads are dropped.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from .convnext import ConvEncoderT
from .qwen_conformer import Qwen2ConvEncoder

EMBED_DIM = 768
CROP = 88
IMAGE_MEAN = 0.421
IMAGE_STD = 0.165


class _StreamFrontend(nn.Module):
    """One visual stream: 3D-ConvNeXt frontend, then a linear projection to the model width."""

    def __init__(self) -> None:
        super().__init__()
        self.resnet = ConvEncoderT()
        self.proj = nn.Linear(self.resnet.backend_out, EMBED_DIM)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: B×1×T×88×88 -> B×768×T
        x = self.resnet(x)
        return self.proj(x.transpose(1, 2)).transpose(1, 2)


class FlareEncoder(nn.Module):
    def __init__(self, layers: int = 18, heads: int = 12, kv_heads: int = 2) -> None:
        super().__init__()
        cfg = SimpleNamespace(encoder_embed_dim=EMBED_DIM, encoder_attention_heads=heads,
                              num_key_value_heads=kv_heads, encoder_layers=layers,
                              use_sliding_window=False, _attn_implementation="eager")
        self.feature_extractor_video_face = _StreamFrontend()
        self.feature_extractor_video_lip = _StreamFrontend()
        self.layer_norm = nn.LayerNorm(EMBED_DIM * 3)
        self.post_extract_proj = nn.Linear(EMBED_DIM * 3, EMBED_DIM)
        self.encoder = Qwen2ConvEncoder(cfg)

    def forward(self, lip: torch.Tensor | None, face: torch.Tensor | None) -> torch.Tensor:
        """lip, face: B×1×T×88×88 normalised frames, either may be None. Returns B×T×768."""
        ref = lip if lip is not None else face
        assert ref is not None, "need lip or face frames"
        b, _, t = ref.shape[:3]
        zeros = ref.new_zeros(b, EMBED_DIM, t)
        f_face = self.feature_extractor_video_face(face) if face is not None else zeros
        f_lip = self.feature_extractor_video_lip(lip) if lip is not None else zeros
        # The audio stream is absent at inference; it is zeros, as in the original model.
        x = torch.cat([zeros, f_face, f_lip], dim=1).transpose(1, 2)
        x = self.post_extract_proj(self.layer_norm(x))
        padding = torch.zeros(b, t, dtype=torch.bool, device=x.device)
        return self.encoder(x, padding_mask=padding)[0]


def frames_to_tensor(frames: np.ndarray | None, device, dtype) -> torch.Tensor | None:
    """T×96×96 uint8 crops -> 1×1×T×88×88 tensor: centre crop and the training normalisation."""
    if frames is None:
        return None
    if frames.ndim != 3:
        raise ValueError(f"expected T×H×W frames, got shape {frames.shape}")
    h, w = frames.shape[1:]
    top, left = (h - CROP) // 2, (w - CROP) // 2
    x = frames[:, top:top + CROP, left:left + CROP].astype(np.float32) / 255.0
    x = (x - IMAGE_MEAN) / IMAGE_STD
    return torch.from_numpy(x)[None, None].to(device=device, dtype=dtype)


def encoder_state_from_checkpoint(model_sd: dict) -> dict:
    """Pick the encoder weights out of a FLARE finetuned checkpoint's `model` state dict."""
    prefix = "encoder.w2v_model."
    keep = ("feature_extractor_video_face.", "feature_extractor_video_lip.", "layer_norm.",
            "post_extract_proj.", "encoder.")
    out = {}
    for k, v in model_sd.items():
        if k.startswith(prefix):
            name = k[len(prefix):]
            if name.startswith(keep):
                out[name] = v
    return out
