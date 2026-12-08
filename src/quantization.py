"""Quantization utilities for BF16, bitsandbytes INT8/NF4/NF4-DQ, and simulated group-wise INT3/INT2."""

from __future__ import annotations

import gc
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PRECISION_SPECS: list[dict] = [
    {"name": "bf16", "bits": 16.0, "label": "BF16 (Full)", "is_quantized": False},
    {"name": "int8", "bits": 8.0, "label": "INT8 (LLM.int8)", "is_quantized": True},
    {"name": "nf4", "bits": 4.0, "label": "NF4 (4-bit)", "is_quantized": True},
    {"name": "nf4_dq", "bits": 4.0, "label": "NF4-DQ (4-bit DQ)", "is_quantized": True},
    {"name": "int3_g128", "bits": 3.0, "label": "INT3 (g128 RTN)", "is_quantized": True},
    {"name": "int2_g128", "bits": 2.0, "label": "INT2 (g128 RTN)", "is_quantized": True},
]


@torch.no_grad()
def _quantize_tensor_asymmetric_groupwise(
    w: torch.Tensor, bits: int, group_size: int = 128
) -> torch.Tensor:
    """Asymmetric min-max group-wise uniform quantization (standard RTN/GPTQ/AWQ grid)."""
    orig_dtype = w.dtype
    orig_shape = w.shape
    w_fp32 = w.float()
    flat = w_fp32.reshape(-1)
    n = flat.numel()
    pad = (group_size - (n % group_size)) % group_size
    if pad > 0:
        flat = torch.cat([flat, torch.zeros(pad, device=flat.device, dtype=flat.dtype)])
    groups = flat.view(-1, group_size)

    q_max = float((1 << bits) - 1)
    w_min = groups.min(dim=1, keepdim=True).values
    w_max = groups.max(dim=1, keepdim=True).values
    scale = (w_max - w_min).clamp(min=1e-8) / q_max
    zero = torch.round(-w_min / scale).clamp(0.0, q_max)
    q = torch.round(groups / scale + zero).clamp(0.0, q_max)
    deq = (q - zero) * scale

    deq_flat = deq.reshape(-1)[:n].view(orig_shape).to(orig_dtype)
    return deq_flat


@torch.no_grad()
def apply_simulated_groupwise_quant(
    model: nn.Module, bits: int, group_size: int = 128
) -> dict:
    """Apply in-place simulated group-wise weight quantization to transformer Linear layers.

    Excludes lm_head and embedding layers, matching standard PTQ (GPTQ/AWQ) practice.
    Returns summary stats of quantization MSE and layer count.
    """
    n_layers = 0
    total_mse = 0.0
    total_rel_err = 0.0
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) and "lm_head" not in name:
            w_orig = module.weight.data
            w_q = _quantize_tensor_asymmetric_groupwise(w_orig, bits=bits, group_size=group_size)
            diff = (w_orig.float() - w_q.float())
            mse = float((diff * diff).mean().item())
            denom = float((w_orig.float() ** 2).mean().item()) + 1e-12
            total_mse += mse
            total_rel_err += (mse / denom) ** 0.5
            module.weight.data.copy_(w_q)
            n_layers += 1

    return {
        "quantized_linear_layers": n_layers,
        "mean_weight_mse": total_mse / max(1, n_layers),
        "mean_weight_rel_rmse": total_rel_err / max(1, n_layers),
    }


def load_model_and_tokenizer(model_id: str, precision: str):
    """Load an ungated HF causal LM at the requested precision level."""
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    quant_meta: dict = {"precision": precision}

    if precision == "bf16":
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
    elif precision == "int8":
        bnb_cfg = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
        )
    elif precision == "nf4":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=False,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
        )
    elif precision == "nf4_dq":
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
        )
    elif precision == "int3_g128":
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        quant_meta.update(apply_simulated_groupwise_quant(model, bits=3, group_size=128))
    elif precision == "int2_g128":
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        quant_meta.update(apply_simulated_groupwise_quant(model, bits=2, group_size=128))
    else:
        raise ValueError(f"Unknown precision: {precision}")

    model.eval()
    quant_meta["memory_footprint_gb"] = round(model.get_memory_footprint() / (1024**3), 3)
    return model, tokenizer, quant_meta


def cleanup_model(model) -> None:
    """Free GPU memory cleanly between quantization runs."""
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
