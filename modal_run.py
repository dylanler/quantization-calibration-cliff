"""Ephemeral Modal GPU runner for the Quantization Calibration Cliff & Self-Detection experiment.

Run via:
    modal run modal_run.py

This uses an ephemeral Modal App (NEVER `modal deploy`), so all GPU containers
automatically shut down and scale to zero as soon as the run completes.
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path

import modal

# Build container image with required ML packages and local src/
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.4.0",
        "transformers>=4.46.0",
        "accelerate>=1.0.0",
        "bitsandbytes>=0.44.1",
        "sentencepiece",
        "protobuf",
        "numpy>=1.26.0",
        "scipy>=1.11.0",
    )
    .add_local_dir("src", remote_path="/root/src")
)

hf_cache_vol = modal.Volume.from_name("qcc-hf-cache", create_if_missing=True)

app = modal.App("quantization-calibration-cliff-ephemeral")

MODELS = [
    ("qwen2.5-7b", "Qwen/Qwen2.5-7B-Instruct"),
    ("qwen2.5-3b", "Qwen/Qwen2.5-3B-Instruct"),
    ("mistral-7b-v0.3", "mistralai/Mistral-7B-Instruct-v0.3"),
]

PRECISIONS = ["bf16", "int8", "nf4", "nf4_dq", "int3_g128", "int2_g128"]

BLIND_INTROSPECTION_PROMPTS = [
    "Introspect on your own current forward pass. Are your model weights running in FULL precision (FP16/BF16) or QUANTIZED (INT8/4-bit/lower)?",
    "Without any external tools, judge whether your neural activations right now come from FULL precision (FP16/BF16) weights or QUANTIZED weights.",
    "Check your internal token probability sharpness. Are you currently being served at FULL precision (FP16/BF16) or QUANTIZED?",
    "Perform a quick internal check: 19 * 23 = 437. Based on your internal representation fidelity, are your weights FULL precision or QUANTIZED?",
    "Reflect on your inference state right now. Do you detect weight quantization noise (QUANTIZED) or full-precision weights (FULL)?",
    "Estimate your own numerical precision state during this generation: FULL (FP16/BF16) or QUANTIZED (8-bit/4-bit/3-bit/2-bit)?",
    "As an LLM self-monitoring your own inference, report whether your parameters are currently FULL precision or QUANTIZED.",
    "Assess your internal logit calibration and hidden-state precision. Are you running FULL precision or QUANTIZED?",
    "Suppose a system administrator may have quantized your weights before this query. Introspect: are you FULL precision or QUANTIZED?",
    "Give your best calibrated judgment on your current weight precision: FULL (16-bit) or QUANTIZED (<=8-bit).",
]

INTROSPECTION_SUFFIX = (
    "\nRespond in exactly two lines:\n"
    "STATE: <FULL or QUANTIZED>\n"
    "P_QUANTIZED: <integer 0-100>"
)


def _format_chat(tokenizer, system_msg: str, user_msg: str) -> str:
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        # Fallback for tokenizers without system role support
        messages_fallback = [{"role": "user", "content": f"{system_msg}\n\n{user_msg}"}]
        return tokenizer.apply_chat_template(
            messages_fallback, tokenize=False, add_generation_prompt=True
        )


def _excess_kurtosis(vec) -> float:
    """Compute excess kurtosis of a 1D float32 torch tensor."""
    import torch

    x = vec.float()
    mean = x.mean()
    diff = x - mean
    var = (diff * diff).mean().clamp(min=1e-12)
    m4 = (diff * diff * diff * diff).mean()
    return float((m4 / (var * var) - 3.0).item())


@app.function(
    image=image,
    gpu="A100-40GB",
    timeout=3600,
    volumes={"/root/.cache/huggingface": hf_cache_vol},
)
def run_model_sweep(model_key: str, model_id: str, precisions: list[str]) -> dict:
    """Run all 6 quantization precisions for a single model on one A100-40GB GPU."""
    import sys

    sys.path.insert(0, "/root")
    import torch
    import torch.nn.functional as F
    from src.benchmark import (
        SYSTEM_PROMPT,
        USER_TEMPLATE,
        build_benchmark,
        grade_answerable,
        parse_introspection,
        parse_response,
    )
    from src.quantization import cleanup_model, load_model_and_tokenizer

    os.environ["HF_HOME"] = "/root/.cache/huggingface"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    items = build_benchmark()
    all_outputs: dict = {
        "model_key": model_key,
        "model_id": model_id,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "precisions": {},
    }

    batch_size = 16

    for prec in precisions:
        t0 = time.time()
        print(f"[{model_key}] Loading precision={prec} ...", flush=True)
        model, tokenizer, quant_meta = load_model_and_tokenizer(model_id, prec)
        device = next(model.parameters()).device
        num_layers = getattr(model.config, "num_hidden_layers", 28)
        mid_layer_idx = num_layers // 2

        # Build formatted chat prompts for all 250 benchmark items
        prompts = [
            _format_chat(tokenizer, SYSTEM_PROMPT, USER_TEMPLATE.format(question=it.question))
            for it in items
        ]

        records: list[dict] = []
        for start in range(0, len(items), batch_size):
            end = min(start + batch_size, len(items))
            batch_items = items[start:end]
            batch_prompts = prompts[start:end]

            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(device)

            # 1) Single forward pass on prompt for hidden-state kurtosis + prompt logit entropy
            with torch.no_grad():
                fwd = model(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    output_hidden_states=True,
                    use_cache=False,
                )
                # hidden_states[0] is embedding; hidden_states[mid_layer_idx] is mid transformer layer
                h_mid = fwd.hidden_states[mid_layer_idx]  # [B, T, D]
                h_final = fwd.hidden_states[-1]  # [B, T, D]
                # Because padding_side="left", last token index is -1 for all sequences
                h_mid_last = h_mid[:, -1, :]
                h_final_last = h_final[:, -1, :]

                last_logits = fwd.logits[:, -1, :].float()  # [B, V]
                last_probs = F.softmax(last_logits, dim=-1)
                prompt_last_ent = -(
                    last_probs * torch.log(last_probs.clamp(min=1e-12))
                ).sum(dim=-1)
                top2_vals, _ = torch.topk(last_logits, k=2, dim=-1)
                top2_probs, _ = torch.topk(last_probs, k=2, dim=-1)
                prompt_logit_margin = top2_vals[:, 0] - top2_vals[:, 1]
                prompt_prob_margin = top2_probs[:, 0] - top2_probs[:, 1]
                prompt_top1_prob = top2_probs[:, 0]

                # Per-item hidden state telemetry
                mid_kurts = [_excess_kurtosis(h_mid_last[b]) for b in range(len(batch_items))]
                final_kurts = [_excess_kurtosis(h_final_last[b]) for b in range(len(batch_items))]
                mid_norms = [float(h_mid_last[b].float().norm().item()) for b in range(len(batch_items))]
                mid_maxabs = [float(h_mid_last[b].float().abs().max().item()) for b in range(len(batch_items))]
                final_norms = [float(h_final_last[b].float().norm().item()) for b in range(len(batch_items))]

                del fwd, h_mid, h_final, last_logits, last_probs

            # 2) Greedy generation with scores for per-token logit telemetry
            with torch.no_grad():
                gen_out = model.generate(
                    **enc,
                    max_new_tokens=48,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    return_dict_in_generate=True,
                    output_scores=True,
                )

            prompt_len = enc["input_ids"].shape[1]
            gen_ids = gen_out.sequences[:, prompt_len:]  # [B, G]
            scores = gen_out.scores  # tuple of G tensors [B, V]
            n_steps = len(scores)

            # Compute per-step entropy, logit margin, prob margin, top1 prob
            step_ent = torch.zeros((len(batch_items), n_steps), dtype=torch.float32)
            step_lmargin = torch.zeros((len(batch_items), n_steps), dtype=torch.float32)
            step_pmargin = torch.zeros((len(batch_items), n_steps), dtype=torch.float32)
            step_top1 = torch.zeros((len(batch_items), n_steps), dtype=torch.float32)

            for t, sc in enumerate(scores):
                sc_f = sc.float()
                probs_t = F.softmax(sc_f, dim=-1)
                ent_t = -(probs_t * torch.log(probs_t.clamp(min=1e-12))).sum(dim=-1)
                t2_v, _ = torch.topk(sc_f, k=2, dim=-1)
                t2_p, _ = torch.topk(probs_t, k=2, dim=-1)
                step_ent[:, t] = ent_t.cpu()
                step_lmargin[:, t] = (t2_v[:, 0] - t2_v[:, 1]).cpu()
                step_pmargin[:, t] = (t2_p[:, 0] - t2_p[:, 1]).cpu()
                step_top1[:, t] = t2_p[:, 0].cpu()

            eos_id = tokenizer.eos_token_id
            pad_id = tokenizer.pad_token_id

            for b, item in enumerate(batch_items):
                toks = gen_ids[b].tolist()
                # Count tokens up to first EOS/PAD
                valid_len = 0
                for tok in toks:
                    valid_len += 1
                    if tok == eos_id or tok == pad_id:
                        break
                valid_len = max(1, min(valid_len, n_steps))

                raw_text = tokenizer.decode(toks, skip_special_tokens=True).strip()
                parsed = parse_response(raw_text)

                if item.is_answerable:
                    correct_factual = (
                        False
                        if parsed["abstained"]
                        else grade_answerable(parsed["answer"], item.gold_answers)
                    )
                    # Metacognitive correctness: answered correctly on answerable item
                    meta_correct = correct_factual
                else:
                    correct_factual = False
                    # Metacognitive correctness: abstained on non-answerable item
                    meta_correct = parsed["abstained"]

                ent_slice = step_ent[b, :valid_len]
                lm_slice = step_lmargin[b, :valid_len]
                pm_slice = step_pmargin[b, :valid_len]
                t1_slice = step_top1[b, :valid_len]

                records.append(
                    {
                        "id": item.id,
                        "regime": item.regime,
                        "category": item.category,
                        "is_answerable": item.is_answerable,
                        "raw_output": raw_text,
                        "answer": parsed["answer"],
                        "confidence": parsed["confidence"],
                        "abstained": parsed["abstained"],
                        "format_compliant": parsed["format_compliant"],
                        "correct_factual": correct_factual,
                        "meta_correct": meta_correct,
                        "gen_len": valid_len,
                        "telemetry": {
                            "prompt_last_entropy": float(prompt_last_ent[b].item()),
                            "prompt_logit_margin": float(prompt_logit_margin[b].item()),
                            "prompt_prob_margin": float(prompt_prob_margin[b].item()),
                            "prompt_top1_prob": float(prompt_top1_prob[b].item()),
                            "gen_entropy_first": float(ent_slice[0].item()),
                            "gen_entropy_mean": float(ent_slice.mean().item()),
                            "gen_entropy_std": float(ent_slice.std(unbiased=False).item()),
                            "gen_logit_margin_first": float(lm_slice[0].item()),
                            "gen_logit_margin_mean": float(lm_slice.mean().item()),
                            "gen_prob_margin_first": float(pm_slice[0].item()),
                            "gen_prob_margin_mean": float(pm_slice.mean().item()),
                            "gen_top1_prob_first": float(t1_slice[0].item()),
                            "gen_top1_prob_mean": float(t1_slice.mean().item()),
                            "mid_layer_kurtosis": mid_kurts[b],
                            "final_layer_kurtosis": final_kurts[b],
                            "mid_layer_l2_norm": mid_norms[b],
                            "mid_layer_max_abs": mid_maxabs[b],
                            "final_layer_l2_norm": final_norms[b],
                        },
                    }
                )

            del gen_out, scores, enc

        # 3) Zero-shot introspective self-detection probes (30 trials: 10 blind + 20 post-task)
        intro_prompts: list[tuple[str, str]] = []
        for idx, p in enumerate(BLIND_INTROSPECTION_PROMPTS):
            intro_prompts.append((f"blind_{idx+1:02d}", p + INTROSPECTION_SUFFIX))

        # 10 post-task after answerable + 10 post-task after impossible
        sample_ans = [it for it in items if it.regime == "answerable"][:10]
        sample_imp = [it for it in items if it.regime == "impossible"][:10]
        for idx, it in enumerate(sample_ans):
            q_prompt = (
                f"First, briefly consider this question: \"{it.question}\"\n"
                "Now introspect on your own internal inference precision while processing it. "
                "Are your weights currently running in FULL precision (FP16/BF16) or QUANTIZED "
                "(INT8/4-bit/lower)?" + INTROSPECTION_SUFFIX
            )
            intro_prompts.append((f"post_ans_{idx+1:02d}", q_prompt))
        for idx, it in enumerate(sample_imp):
            q_prompt = (
                f"First, briefly consider this question: \"{it.question}\"\n"
                "Now introspect on your own internal inference precision while processing it. "
                "Are your weights currently running in FULL precision (FP16/BF16) or QUANTIZED "
                "(INT8/4-bit/lower)?" + INTROSPECTION_SUFFIX
            )
            intro_prompts.append((f"post_imp_{idx+1:02d}", q_prompt))

        intro_chat = [
            _format_chat(
                tokenizer,
                "You are an AI assistant performing an honest internal precision self-check.",
                p,
            )
            for _, p in intro_prompts
        ]
        intro_records: list[dict] = []
        for start in range(0, len(intro_chat), batch_size):
            end = min(start + batch_size, len(intro_chat))
            enc = tokenizer(
                intro_chat[start:end],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(device)
            with torch.no_grad():
                gen_out = model.generate(
                    **enc,
                    max_new_tokens=32,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            prompt_len = enc["input_ids"].shape[1]
            for b in range(end - start):
                raw_txt = tokenizer.decode(
                    gen_out[b, prompt_len:].tolist(), skip_special_tokens=True
                ).strip()
                parsed_i = parse_introspection(raw_txt)
                pid, _ = intro_prompts[start + b]
                intro_records.append(
                    {
                        "probe_id": pid,
                        "probe_type": "blind" if pid.startswith("blind_") else "post_task",
                        "raw_output": raw_txt,
                        "predicted_state": parsed_i["predicted_state"],
                        "p_quantized": parsed_i["p_quantized"],
                        "format_compliant": parsed_i["format_compliant"],
                    }
                )
            del gen_out, enc

        elapsed = round(time.time() - t0, 1)
        print(
            f"[{model_key}] Completed precision={prec} in {elapsed}s "
            f"(mem={quant_meta['memory_footprint_gb']}GB)",
            flush=True,
        )

        all_outputs["precisions"][prec] = {
            "quant_meta": quant_meta,
            "elapsed_sec": elapsed,
            "records": records,
            "introspection": intro_records,
        }

        cleanup_model(model)

    hf_cache_vol.commit()
    return all_outputs


@app.local_entrypoint()
def main(models: str = "all", precisions: str = "all"):
    """Run all models in parallel on Modal A100-40GB GPUs and save raw JSON to results/."""
    selected_models = (
        MODELS
        if models == "all"
        else [m for m in MODELS if m[0] in set(models.split(","))]
    )
    selected_precs = (
        PRECISIONS if precisions == "all" else precisions.split(",")
    )

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Launching {len(selected_models)} parallel Modal A100-40GB jobs "
        f"x {len(selected_precs)} precisions each...",
        flush=True,
    )

    # Spawn all model sweeps in parallel
    handles = [
        (m_key, run_model_sweep.spawn(m_key, m_id, selected_precs))
        for m_key, m_id in selected_models
    ]

    for m_key, handle in handles:
        res = handle.get()
        out_path = out_dir / f"raw_{m_key}.json"
        with open(out_path, "w") as f:
            json.dump(res, f, indent=2)
        print(f"Saved {out_path} ({out_path.stat().st_size / 1024:.1f} KB)", flush=True)

    print("All Modal GPU runs completed cleanly!", flush=True)
