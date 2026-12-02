"""The FLARE-LLM decoder: an adaptor from encoder frames into Qwen2.5-7B, plus FLARE's LoRA.

The prompt layout follows FLARE's decoding script: the embedding of "A", the projected
video frames, the prompt text and an end-of-text token, after which Qwen writes the
transcript. FLARE's LoRA (rank 16, alpha 32) is merged into the weights when the model is
loaded in full precision, and applied as a side branch when the base model is quantised.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

PROMPT = "transcribe the video: "
EOS_ID = 151643
LORA_SCALE = 32 / 16


def make_projection(llm_dim: int = 3584, enc_dim: int = 768) -> nn.Sequential:
    return nn.Sequential(nn.Linear(enc_dim, 2048), nn.GELU(), nn.Linear(2048, llm_dim), nn.LayerNorm(llm_dim))


def split_llm_checkpoint(model_sd: dict) -> tuple[dict, dict]:
    """Return (projection weights, LoRA weights) from the FLARE-LLM stage-3 checkpoint."""
    proj = {k[len("modality_projection."):]: v for k, v in model_sd.items() if k.startswith("modality_projection.")}
    lora = {k[len("llm."):]: v for k, v in model_sd.items() if k.startswith("llm.")}
    return proj, lora


def lora_pairs(lora_sd: dict) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Map PEFT-style keys to {module path in the Hugging Face model: (A, B)}."""
    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in lora_sd.items():
        name = k.removeprefix("base_model.model.").replace(".default", "")
        for part in ("lora_A", "lora_B"):
            suffix = f".{part}.weight"
            if name.endswith(suffix):
                pairs.setdefault(name[: -len(suffix)], {})[part] = v
    return {m: (p["lora_A"], p["lora_B"]) for m, p in pairs.items()}


def apply_lora(model: nn.Module, pairs: dict, merge: bool) -> None:
    modules = dict(model.named_modules())
    missing = [m for m in pairs if m not in modules]
    if missing:
        raise RuntimeError(f"LoRA targets not found in the base model: {missing[:3]}")
    for path, (a, b) in pairs.items():
        mod = modules[path]
        if merge:
            w = mod.weight
            w.data += (LORA_SCALE * (b.float() @ a.float())).to(w.dtype).to(w.device)
        else:
            dev = next(mod.parameters()).device
            a_ = a.to(dev, torch.float16)
            b_ = b.to(dev, torch.float16)

            def hook(m, inp, out, a_=a_, b_=b_):
                x = inp[0].to(a_.dtype)
                return out + (LORA_SCALE * F.linear(F.linear(x, a_), b_)).to(out.dtype)

            mod.register_forward_hook(hook)


class LlmDecoder(nn.Module):
    def __init__(self, base_model: str, projection_sd: dict, lora_sd: dict, device: str,
                 quantize: str | None = None, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if dtype is None:
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.dtype = dtype
        kwargs = {"dtype": dtype, "local_files_only": True}
        if quantize in ("4bit", "8bit"):
            from transformers import BitsAndBytesConfig
            q = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
                 if quantize == "4bit" else BitsAndBytesConfig(load_in_8bit=True))
            kwargs.update(quantization_config=q, device_map={"": device})
        else:
            kwargs.update(device_map={"": device})
        self.tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
        self.llm = AutoModelForCausalLM.from_pretrained(base_model, **kwargs).eval()
        apply_lora(self.llm, lora_pairs(lora_sd), merge=quantize is None)
        self.projection = make_projection(self.llm.config.hidden_size)
        self.projection.load_state_dict(projection_sd)
        self.projection.to(device=device, dtype=dtype).eval()
        self.device = device

    @torch.no_grad()
    def generate(self, enc: torch.Tensor, beam: int = 5, max_new_tokens: int | None = None) -> str:
        """enc: 1×T×768 encoder output. Returns the transcript."""
        embed = self.llm.get_input_embeddings()
        tok = self.tokenizer
        a_ids = torch.tensor(tok.encode("A"), device=self.device)
        p_ids = torch.tensor(tok.encode(PROMPT) + [EOS_ID], device=self.device)
        video = self.projection(enc.to(self.dtype))[0]
        inputs = torch.cat([embed(a_ids), video, embed(p_ids)], dim=0)[None].to(self.dtype)
        mask = torch.ones(inputs.shape[:2], dtype=torch.long, device=self.device)
        # About 2.5 tokens per second of speech; the cap and the n-gram block stop rare repetition loops.
        limit = max_new_tokens or min(200, int(enc.shape[1] * 0.4) + 8)
        out = self.llm.generate(inputs_embeds=inputs, attention_mask=mask, num_beams=beam,
                                max_new_tokens=limit, no_repeat_ngram_size=6,
                                eos_token_id=EOS_ID, pad_token_id=EOS_ID, do_sample=False,
                                length_penalty=1.0, early_stopping=True)
        return tok.decode(out[0], skip_special_tokens=True).strip()
