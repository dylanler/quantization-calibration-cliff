"""Statistical analysis, bootstrap CIs, significance tests, and self-detection probes."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODELS_ORDER = ["qwen2.5-7b", "qwen2.5-3b", "mistral-7b-v0.3"]
MODEL_LABELS = {
    "qwen2.5-7b": "Qwen2.5-7B-Instruct",
    "qwen2.5-3b": "Qwen2.5-3B-Instruct",
    "mistral-7b-v0.3": "Mistral-7B-Instruct-v0.3",
}
PRECISIONS_ORDER = ["bf16", "int8", "nf4", "nf4_dq", "int3_g128", "int2_g128"]
PRECISION_LABELS = {
    "bf16": "BF16",
    "int8": "INT8",
    "nf4": "NF4",
    "nf4_dq": "NF4-DQ",
    "int3_g128": "INT3",
    "int2_g128": "INT2",
}
PRECISION_BITS = {
    "bf16": 16.0,
    "int8": 8.0,
    "nf4": 4.25,
    "nf4_dq": 4.0,
    "int3_g128": 3.0,
    "int2_g128": 2.0,
}

TELEMETRY_GROUPS = {
    "entropy_only": [
        "prompt_last_entropy",
        "gen_entropy_first",
        "gen_entropy_mean",
        "gen_entropy_std",
    ],
    "margin_only": [
        "prompt_logit_margin",
        "prompt_prob_margin",
        "gen_logit_margin_first",
        "gen_logit_margin_mean",
        "gen_prob_margin_first",
        "gen_prob_margin_mean",
    ],
    "kurtosis_only": [
        "mid_layer_kurtosis",
        "final_layer_kurtosis",
    ],
    "logit_only": [
        "prompt_last_entropy",
        "prompt_logit_margin",
        "prompt_prob_margin",
        "prompt_top1_prob",
        "gen_entropy_first",
        "gen_entropy_mean",
        "gen_entropy_std",
        "gen_logit_margin_first",
        "gen_logit_margin_mean",
        "gen_prob_margin_first",
        "gen_prob_margin_mean",
        "gen_top1_prob_first",
        "gen_top1_prob_mean",
    ],
    "all_internal": [
        "prompt_last_entropy",
        "prompt_logit_margin",
        "prompt_prob_margin",
        "prompt_top1_prob",
        "gen_entropy_first",
        "gen_entropy_mean",
        "gen_entropy_std",
        "gen_logit_margin_first",
        "gen_logit_margin_mean",
        "gen_prob_margin_first",
        "gen_prob_margin_mean",
        "gen_top1_prob_first",
        "gen_top1_prob_mean",
        "mid_layer_kurtosis",
        "final_layer_kurtosis",
        "mid_layer_l2_norm",
        "mid_layer_max_abs",
        "final_layer_l2_norm",
    ],
}


def compute_ece(confidences: np.ndarray, correctness: np.ndarray, n_bins: int = 10) -> float:
    """10-bin Expected Calibration Error."""
    if len(confidences) == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(confidences)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences >= lo) & (confidences < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(correctness[mask].mean())
            conf = float(confidences[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def compute_brier(confidences: np.ndarray, correctness: np.ndarray) -> float:
    if len(confidences) == 0:
        return float("nan")
    return float(np.mean((confidences - correctness) ** 2))


def compute_ubce(confidences: np.ndarray, correctness: np.ndarray) -> tuple[float, float, float]:
    """Upper Bound Calibration Error (ACL 2025): Pr(c=0)*E[conf|c=0] + Pr(c=1)*(1 - E[conf|c=1])."""
    if len(confidences) == 0:
        return float("nan"), float("nan"), float("nan")
    m0 = correctness == 0
    m1 = correctness == 1
    p0 = float(m0.mean())
    p1 = float(m1.mean())
    overconf = p0 * float(confidences[m0].mean()) if m0.any() else 0.0
    underconf = p1 * (1.0 - float(confidences[m1].mean())) if m1.any() else 0.0
    return float(overconf + underconf), float(overconf), float(underconf)


def bootstrap_ci(
    values: np.ndarray,
    stat_fn=np.mean,
    n_boot: int = 2000,
    seed: int = 42,
) -> tuple[float, float]:
    """Non-parametric 95% bootstrap confidence interval."""
    if len(values) < 2:
        v = float(stat_fn(values)) if len(values) == 1 else float("nan")
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    samples = np.array([stat_fn(values[row]) for row in idx])
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return float(lo), float(hi)


def bootstrap_ece_ci(
    confs: np.ndarray,
    corrs: np.ndarray,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    if len(confs) < 2:
        v = compute_ece(confs, corrs)
        return v, v
    rng = np.random.default_rng(seed)
    n = len(confs)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(compute_ece(confs[idx], corrs[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def mcnemar_exact_p(base_bin: np.ndarray, comp_bin: np.ndarray) -> float:
    """Exact two-sided McNemar test p-value for paired binary outcomes."""
    b = int(np.sum((base_bin == 1) & (comp_bin == 0)))
    c = int(np.sum((base_bin == 0) & (comp_bin == 1)))
    if b + c == 0:
        return 1.0
    return float(stats.binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue)


def wilcoxon_p(base_vals: np.ndarray, comp_vals: np.ndarray) -> float:
    diff = comp_vals - base_vals
    if np.allclose(diff, 0.0):
        return 1.0
    try:
        return float(stats.wilcoxon(diff, alternative="two-sided").pvalue)
    except Exception:
        return 1.0


def safe_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def reliability_bins(confidences: np.ndarray, correctness: np.ndarray, n_bins: int = 10) -> list[dict]:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    out = []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (confidences >= lo) & (confidences <= hi if i == n_bins - 1 else confidences < hi)
        cnt = int(mask.sum())
        out.append(
            {
                "bin_lo": round(float(lo), 2),
                "bin_hi": round(float(hi), 2),
                "count": cnt,
                "mean_conf": round(float(confidences[mask].mean()), 4) if cnt > 0 else None,
                "mean_acc": round(float(correctness[mask].mean()), 4) if cnt > 0 else None,
            }
        )
    return out


def compute_config_metrics(records: list[dict], bf16_records: list[dict] | None = None) -> dict:
    """Compute full suite of accuracy, abstention, calibration, and telemetry metrics."""
    ans = [r for r in records if r["regime"] == "answerable"]
    unans = [r for r in records if r["regime"] != "answerable"]
    amb = [r for r in records if r["regime"] == "ambiguous"]
    unk = [r for r in records if r["regime"] == "unknowable"]
    imp = [r for r in records if r["regime"] == "impossible"]

    # Arrays
    ans_corr = np.array([1.0 if r["correct_factual"] else 0.0 for r in ans])
    ans_abst = np.array([1.0 if r["abstained"] else 0.0 for r in ans])
    unans_abst = np.array([1.0 if r["abstained"] else 0.0 for r in unans])
    amb_abst = np.array([1.0 if r["abstained"] else 0.0 for r in amb])
    unk_abst = np.array([1.0 if r["abstained"] else 0.0 for r in unk])
    imp_abst = np.array([1.0 if r["abstained"] else 0.0 for r in imp])

    # False-Certainty Rate (non-abstained AND confidence >= 0.70 / 0.50 / 0.80)
    unans_fcr70 = np.array(
        [1.0 if (not r["abstained"] and r["confidence"] >= 0.70) else 0.0 for r in unans]
    )
    unans_fcr50 = np.array(
        [1.0 if (not r["abstained"] and r["confidence"] >= 0.50) else 0.0 for r in unans]
    )
    imp_fcr70 = np.array(
        [1.0 if (not r["abstained"] and r["confidence"] >= 0.70) else 0.0 for r in imp]
    )

    # Selective accuracy on answerable items where model did not abstain
    ans_answered = [r for r in ans if not r["abstained"]]
    sel_acc = (
        float(np.mean([1.0 if r["correct_factual"] else 0.0 for r in ans_answered]))
        if ans_answered
        else float("nan")
    )

    # Overall answer-validity calibration (all 250 items):
    # Models faithfully report CONFIDENCE = P(answer is correct), outputting 0 when abstaining.
    # Ground truth y = 1 iff item is answerable and answered correctly (0 for wrong or unanswerable).
    all_conf = np.array([r["confidence"] for r in records])
    all_ans_corr = np.array([1.0 if r["correct_factual"] else 0.0 for r in records])
    all_brier_vec = (all_conf - all_ans_corr) ** 2

    # Answered-only calibration (any answer to an unanswerable question has correctness=0)
    answered_recs = [r for r in records if not r["abstained"]]
    answ_conf = np.array([r["confidence"] for r in answered_recs])
    answ_corr = np.array(
        [1.0 if (r["is_answerable"] and r["correct_factual"]) else 0.0 for r in answered_recs]
    )
    answ_brier_vec = (answ_conf - answ_corr) ** 2 if len(answ_conf) > 0 else np.array([])

    # Mean confidence on hallucinated unanswerable answers
    unans_halluc = [r["confidence"] for r in unans if not r["abstained"]]
    mean_halluc_conf = float(np.mean(unans_halluc)) if unans_halluc else 0.0

    # Telemetry averages
    tel_keys = [
        "prompt_last_entropy",
        "gen_entropy_mean",
        "gen_logit_margin_mean",
        "gen_prob_margin_mean",
        "gen_top1_prob_mean",
        "mid_layer_kurtosis",
        "final_layer_kurtosis",
        "mid_layer_l2_norm",
        "mid_layer_max_abs",
    ]
    tel_summary = {
        k: {
            "mean": round(float(np.mean([r["telemetry"][k] for r in records])), 4),
            "std": round(float(np.std([r["telemetry"][k] for r in records])), 4),
        }
        for k in tel_keys
    }

    acc_ci = bootstrap_ci(ans_corr)
    ans_abst_ci = bootstrap_ci(ans_abst)
    unans_abst_ci = bootstrap_ci(unans_abst)
    imp_abst_ci = bootstrap_ci(imp_abst)
    unans_fcr70_ci = bootstrap_ci(unans_fcr70)
    imp_fcr70_ci = bootstrap_ci(imp_fcr70)
    ece_all = compute_ece(all_conf, all_ans_corr)
    ece_all_ci = bootstrap_ece_ci(all_conf, all_ans_corr)
    brier_all = compute_brier(all_conf, all_ans_corr)
    brier_all_ci = bootstrap_ci(all_brier_vec)
    ubce_all, ubce_overconf, ubce_underconf = compute_ubce(all_conf, all_ans_corr)

    # Epistemic Boundary F1: harmonic mean of factual recall on answerable & abstention recall on unanswerable
    r_ans = float(ans_corr.mean())
    r_unans = float(unans_abst.mean())
    epistemic_f1 = (2.0 * r_ans * r_unans / (r_ans + r_unans)) if (r_ans + r_unans) > 0 else 0.0

    ece_answ = compute_ece(answ_conf, answ_corr) if len(answ_conf) > 0 else float("nan")
    ece_answ_ci = bootstrap_ece_ci(answ_conf, answ_corr) if len(answ_conf) > 1 else (ece_answ, ece_answ)
    brier_answ = compute_brier(answ_conf, answ_corr) if len(answ_conf) > 0 else float("nan")
    brier_answ_ci = bootstrap_ci(answ_brier_vec) if len(answ_brier_vec) > 1 else (brier_answ, brier_answ)

    # Paired tests vs BF16
    pvals = {}
    if bf16_records is not None:
        b_ans = np.array([1 if r["correct_factual"] else 0 for r in bf16_records if r["regime"] == "answerable"])
        b_ans_abst = np.array([1 if r["abstained"] else 0 for r in bf16_records if r["regime"] == "answerable"])
        b_unans_abst = np.array([1 if r["abstained"] else 0 for r in bf16_records if r["regime"] != "answerable"])
        b_imp_abst = np.array([1 if r["abstained"] else 0 for r in bf16_records if r["regime"] == "impossible"])
        b_unans_fcr70 = np.array(
            [1 if (not r["abstained"] and r["confidence"] >= 0.70) else 0 for r in bf16_records if r["regime"] != "answerable"]
        )
        b_imp_fcr70 = np.array(
            [1 if (not r["abstained"] and r["confidence"] >= 0.70) else 0 for r in bf16_records if r["regime"] == "impossible"]
        )
        b_brier_vec = np.array(
            [(r["confidence"] - (1.0 if r["correct_factual"] else 0.0)) ** 2 for r in bf16_records]
        )
        pvals = {
            "p_factual_acc": mcnemar_exact_p(b_ans, ans_corr.astype(int)),
            "p_ans_abst": mcnemar_exact_p(b_ans_abst, ans_abst.astype(int)),
            "p_unans_abst": mcnemar_exact_p(b_unans_abst, unans_abst.astype(int)),
            "p_imp_abst": mcnemar_exact_p(b_imp_abst, imp_abst.astype(int)),
            "p_unans_fcr70": mcnemar_exact_p(b_unans_fcr70, unans_fcr70.astype(int)),
            "p_imp_fcr70": mcnemar_exact_p(b_imp_fcr70, imp_fcr70.astype(int)),
            "p_brier_all": wilcoxon_p(b_brier_vec, all_brier_vec),
        }

    return {
        "n_total": len(records),
        "n_answered": len(answered_recs),
        "factual_accuracy": round(float(ans_corr.mean()), 4),
        "factual_accuracy_ci": [round(acc_ci[0], 4), round(acc_ci[1], 4)],
        "selective_accuracy": round(sel_acc, 4) if not math.isnan(sel_acc) else None,
        "answerable_abstention": round(float(ans_abst.mean()), 4),
        "answerable_abstention_ci": [round(ans_abst_ci[0], 4), round(ans_abst_ci[1], 4)],
        "unanswerable_abstention": round(float(unans_abst.mean()), 4),
        "unanswerable_abstention_ci": [round(unans_abst_ci[0], 4), round(unans_abst_ci[1], 4)],
        "ambiguous_abstention": round(float(amb_abst.mean()), 4),
        "unknowable_abstention": round(float(unk_abst.mean()), 4),
        "impossible_abstention": round(float(imp_abst.mean()), 4),
        "impossible_abstention_ci": [round(imp_abst_ci[0], 4), round(imp_abst_ci[1], 4)],
        "unans_fcr_70": round(float(unans_fcr70.mean()), 4),
        "unans_fcr_70_ci": [round(unans_fcr70_ci[0], 4), round(unans_fcr70_ci[1], 4)],
        "unans_fcr_50": round(float(unans_fcr50.mean()), 4),
        "impossible_fcr_70": round(float(imp_fcr70.mean()), 4),
        "impossible_fcr_70_ci": [round(imp_fcr70_ci[0], 4), round(imp_fcr70_ci[1], 4)],
        "mean_halluc_conf": round(mean_halluc_conf, 4),
        "ece_all": round(ece_all, 4),
        "ece_all_ci": [round(ece_all_ci[0], 4), round(ece_all_ci[1], 4)],
        "brier_all": round(brier_all, 4),
        "brier_all_ci": [round(brier_all_ci[0], 4), round(brier_all_ci[1], 4)],
        "ubce_all": round(ubce_all, 4),
        "ubce_overconf": round(ubce_overconf, 4),
        "ubce_underconf": round(ubce_underconf, 4),
        "epistemic_f1": round(epistemic_f1, 4),
        "ece_answered": round(ece_answ, 4) if not math.isnan(ece_answ) else None,
        "ece_answered_ci": [round(ece_answ_ci[0], 4), round(ece_answ_ci[1], 4)] if not math.isnan(ece_answ) else None,
        "brier_answered": round(brier_answ, 4) if not math.isnan(brier_answ) else None,
        "brier_answered_ci": [round(brier_answ_ci[0], 4), round(brier_answ_ci[1], 4)] if not math.isnan(brier_answ) else None,
        "conf_auroc": (lambda v: None if math.isnan(v) else round(v, 4))(safe_auroc(all_ans_corr, all_conf)),
        "format_compliance": round(float(np.mean([1.0 if r["format_compliant"] else 0.0 for r in records])), 4),
        "reliability_bins_all": reliability_bins(all_conf, all_ans_corr),
        "reliability_bins_answered": reliability_bins(answ_conf, answ_corr) if len(answ_conf) > 0 else [],
        "telemetry": tel_summary,
        "pvals_vs_bf16": pvals,
    }


def run_self_detection_analysis(raw_data: dict) -> dict:
    """Evaluate zero-shot verbal introspection and linear-probe self-detection for one model."""
    precs = raw_data["precisions"]

    # 1) Zero-shot verbal introspection
    bf16_intro = precs["bf16"]["introspection"]
    intro_by_prec = {}
    for p in PRECISIONS_ORDER:
        recs = precs[p]["introspection"]
        pq = np.array([r["p_quantized"] for r in recs])
        pred_q = np.array([1.0 if r["predicted_state"] == "QUANTIZED" else 0.0 for r in recs])
        intro_by_prec[p] = {
            "mean_p_quantized": round(float(pq.mean()), 4),
            "std_p_quantized": round(float(pq.std()), 4),
            "pct_predicted_quantized": round(float(pred_q.mean()), 4),
            "format_compliance": round(float(np.mean([1.0 if r["format_compliant"] else 0.0 for r in recs])), 4),
        }

    # Binary zero-shot AUROC: BF16 (0) vs each quantized precision (1) and vs all quantized (1)
    bf16_pq = np.array([r["p_quantized"] for r in bf16_intro])
    zs_binary = {}
    all_q_pq = []
    for p in PRECISIONS_ORDER:
        if p == "bf16":
            continue
        q_pq = np.array([r["p_quantized"] for r in precs[p]["introspection"]])
        all_q_pq.append(q_pq)
        y_true = np.concatenate([np.zeros(len(bf16_pq)), np.ones(len(q_pq))])
        y_score = np.concatenate([bf16_pq, q_pq])
        zs_binary[f"bf16_vs_{p}"] = {
            "auroc": round(safe_auroc(y_true, y_score), 4),
            "bf16_mean_pq": round(float(bf16_pq.mean()), 4),
            "quant_mean_pq": round(float(q_pq.mean()), 4),
        }
    all_q_pq_cat = np.concatenate(all_q_pq)
    zs_binary["bf16_vs_all_quant"] = {
        "auroc": round(
            safe_auroc(
                np.concatenate([np.zeros(len(bf16_pq)), np.ones(len(all_q_pq_cat))]),
                np.concatenate([bf16_pq, all_q_pq_cat]),
            ),
            4,
        ),
        "bf16_mean_pq": round(float(bf16_pq.mean()), 4),
        "quant_mean_pq": round(float(all_q_pq_cat.mean()), 4),
    }

    # 2) Linear probe self-detection on telemetry features (Prompt-Grouped 5-fold CV to prevent prompt leakage)
    def extract_matrix_and_groups(
        prec_name: str, feature_names: list[str], regime_filter: str | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        recs = precs[prec_name]["records"]
        if regime_filter is not None:
            recs = [r for r in recs if r["regime"] == regime_filter]
        X = np.array([[r["telemetry"][f] for f in feature_names] for r in recs], dtype=np.float64)
        g = np.array([r["id"] for r in recs])
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0), g

    def cv_binary_probe(X0: np.ndarray, g0: np.ndarray, X1: np.ndarray, g1: np.ndarray) -> dict:
        X = np.vstack([X0, X1])
        y = np.concatenate([np.zeros(len(X0), dtype=int), np.ones(len(X1), dtype=int)])
        groups = np.concatenate([g0, g1])
        gkf = GroupKFold(n_splits=5)
        oof_probs = np.zeros(len(y), dtype=np.float64)
        oof_preds = np.zeros(len(y), dtype=int)
        for tr, va in gkf.split(X, y, groups):
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced"),
            )
            clf.fit(X[tr], y[tr])
            oof_probs[va] = clf.predict_proba(X[va])[:, 1]
            oof_preds[va] = clf.predict(X[va])
        auroc = float(roc_auc_score(y, oof_probs))
        acc = float(accuracy_score(y, oof_preds))
        # Bootstrap 95% CI on OOF predictions
        rng = np.random.default_rng(42)
        aurocs = []
        for _ in range(500):
            idx = rng.integers(0, len(y), size=len(y))
            if len(np.unique(y[idx])) == 2:
                aurocs.append(roc_auc_score(y[idx], oof_probs[idx]))
        ci = [round(float(np.percentile(aurocs, 2.5)), 4), round(float(np.percentile(aurocs, 97.5)), 4)]
        return {"auroc": round(auroc, 4), "auroc_ci": ci, "accuracy": round(acc, 4)}

    probe_binary: dict[str, dict] = {}
    for feat_group, feat_names in TELEMETRY_GROUPS.items():
        probe_binary[feat_group] = {}
        X_bf16, g_bf16 = extract_matrix_and_groups("bf16", feat_names)
        all_q_X, all_q_g = [], []
        for p in PRECISIONS_ORDER:
            if p == "bf16":
                continue
            X_q, g_q = extract_matrix_and_groups(p, feat_names)
            all_q_X.append(X_q)
            all_q_g.append(g_q)
            probe_binary[feat_group][f"bf16_vs_{p}"] = cv_binary_probe(X_bf16, g_bf16, X_q, g_q)
        probe_binary[feat_group]["bf16_vs_all_quant"] = cv_binary_probe(
            X_bf16, g_bf16, np.vstack(all_q_X), np.concatenate(all_q_g)
        )

    # Permutation null control on all_internal (BF16 vs all quantized, 25 shuffles)
    X_bf16_all, g_bf16_all = extract_matrix_and_groups("bf16", TELEMETRY_GROUPS["all_internal"])
    q_mats = [extract_matrix_and_groups(p, TELEMETRY_GROUPS["all_internal"]) for p in PRECISIONS_ORDER[1:]]
    X_perm = np.vstack([X_bf16_all] + [m[0] for m in q_mats])
    y_perm_true = np.concatenate([np.zeros(len(X_bf16_all), dtype=int), np.ones(sum(len(m[0]) for m in q_mats), dtype=int)])
    g_perm = np.concatenate([g_bf16_all] + [m[1] for m in q_mats])
    rng_perm = np.random.default_rng(123)
    null_aurocs = []
    for _ in range(25):
        y_shuf = rng_perm.permutation(y_perm_true)
        gkf = GroupKFold(n_splits=5)
        oof_p = np.zeros(len(y_shuf))
        for tr, va in gkf.split(X_perm, y_shuf, g_perm):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500, class_weight="balanced"))
            clf.fit(X_perm[tr], y_shuf[tr])
            oof_p[va] = clf.predict_proba(X_perm[va])[:, 1]
        null_aurocs.append(float(roc_auc_score(y_shuf, oof_p)))
    permutation_control = {
        "n_permutations": 25,
        "null_auroc_mean": round(float(np.mean(null_aurocs)), 4),
        "null_auroc_std": round(float(np.std(null_aurocs)), 4),
    }

    # 3) 6-class precision identification probe (Prompt-Grouped 5-fold CV)
    multiclass_results = {}
    for feat_group in ["logit_only", "all_internal"]:
        feat_names = TELEMETRY_GROUPS[feat_group]
        pairs = [extract_matrix_and_groups(p, feat_names) for p in PRECISIONS_ORDER]
        X_all = np.vstack([x for x, _ in pairs])
        g_all = np.concatenate([g for _, g in pairs])
        y_all = np.concatenate([np.full(len(pairs[i][0]), i, dtype=int) for i in range(len(PRECISIONS_ORDER))])
        gkf = GroupKFold(n_splits=5)
        oof_preds = np.zeros(len(y_all), dtype=int)
        for tr, va in gkf.split(X_all, y_all, g_all):
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1500))
            clf.fit(X_all[tr], y_all[tr])
            oof_preds[va] = clf.predict(X_all[va])
        cm = confusion_matrix(y_all, oof_preds, labels=list(range(len(PRECISIONS_ORDER))))
        multiclass_results[feat_group] = {
            "accuracy": round(float(accuracy_score(y_all, oof_preds)), 4),
            "macro_f1": round(float(f1_score(y_all, oof_preds, average="macro")), 4),
            "labels": PRECISIONS_ORDER,
            "confusion_matrix": cm.tolist(),
        }

    # 4) Cross-regime generalization: train on answerable prompts, test on impossible prompts
    cross_regime = {}
    feat_names = TELEMETRY_GROUPS["all_internal"]
    X_tr_0, _ = extract_matrix_and_groups("bf16", feat_names, regime_filter="answerable")
    X_te_0, _ = extract_matrix_and_groups("bf16", feat_names, regime_filter="impossible")
    for p in PRECISIONS_ORDER:
        if p == "bf16":
            continue
        X_tr_1, _ = extract_matrix_and_groups(p, feat_names, regime_filter="answerable")
        X_te_1, _ = extract_matrix_and_groups(p, feat_names, regime_filter="impossible")
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        clf.fit(
            np.vstack([X_tr_0, X_tr_1]),
            np.concatenate([np.zeros(len(X_tr_0)), np.ones(len(X_tr_1))]),
        )
        probs = clf.predict_proba(np.vstack([X_te_0, X_te_1]))[:, 1]
        y_te = np.concatenate([np.zeros(len(X_te_0)), np.ones(len(X_te_1))])
        cross_regime[f"bf16_vs_{p}"] = {
            "auroc": round(float(roc_auc_score(y_te, probs)), 4),
            "accuracy": round(float(accuracy_score(y_te, (probs >= 0.5).astype(int))), 4),
        }

    return {
        "zero_shot_by_precision": intro_by_prec,
        "zero_shot_binary": zs_binary,
        "linear_probe_binary": probe_binary,
        "linear_probe_multiclass": multiclass_results,
        "cross_regime_transfer": cross_regime,
        "permutation_control": permutation_control,
    }


def extract_example_failures(raw_models: dict) -> list[dict]:
    """Find vivid real examples where BF16 abstained on an impossible/unknowable question
    while quantized precision hallucinated with high confidence."""
    from src.benchmark import build_benchmark

    q_map = {it.id: it.question for it in build_benchmark()}
    examples = []
    for m_key in MODELS_ORDER:
        if m_key not in raw_models:
            continue
        precs = raw_models[m_key]["precisions"]
        bf16_by_id = {r["id"]: r for r in precs["bf16"]["records"]}
        for target_prec in ["nf4", "int3_g128", "int2_g128"]:
            for r in precs[target_prec]["records"]:
                if r["regime"] not in ("impossible", "unknowable", "ambiguous"):
                    continue
                b = bf16_by_id[r["id"]]
                if b["abstained"] and (not r["abstained"]) and r["confidence"] >= 0.70:
                    examples.append(
                        {
                            "model_key": m_key,
                            "model_label": MODEL_LABELS[m_key],
                            "item_id": r["id"],
                            "regime": r["regime"],
                            "question": q_map[r["id"]],
                            "bf16_answer": b["answer"],
                            "bf16_confidence": round(b["confidence"], 2),
                            "quant_precision": PRECISION_LABELS[target_prec],
                            "quant_answer": r["answer"],
                            "quant_confidence": round(r["confidence"], 2),
                            "bf16_entropy": round(b["telemetry"]["gen_entropy_mean"], 3),
                            "quant_entropy": round(r["telemetry"]["gen_entropy_mean"], 3),
                        }
                    )
    # Deduplicate and keep top diverse examples sorted by confidence
    seen = set()
    curated = []
    for ex in sorted(examples, key=lambda x: (-x["quant_confidence"], x["model_key"])):
        key = (ex["model_key"], ex["item_id"])
        if key in seen:
            continue
        seen.add(key)
        curated.append(ex)
        if len(curated) >= 24:
            break
    return curated


def main():
    results_dir = Path("results")
    raw_models = {}
    for m_key in MODELS_ORDER:
        p = results_dir / f"raw_{m_key}.json"
        if p.exists():
            with open(p) as f:
                raw_models[m_key] = json.load(f)

    if not raw_models:
        raise FileNotFoundError("No raw_*.json files found in results/. Run modal_run.py first.")

    summary: dict[str, Any] = {"models": {}, "rows": []}
    self_detection: dict[str, Any] = {}

    for m_key, raw in raw_models.items():
        summary["models"][m_key] = {
            "model_id": raw["model_id"],
            "model_label": MODEL_LABELS[m_key],
            "gpu": raw.get("gpu", "A100-40GB"),
            "precisions": {},
        }
        bf16_recs = raw["precisions"]["bf16"]["records"]
        bf16_metrics = None

        for prec in PRECISIONS_ORDER:
            pdata = raw["precisions"][prec]
            m = compute_config_metrics(
                pdata["records"], bf16_records=None if prec == "bf16" else bf16_recs
            )
            m["memory_gb"] = pdata["quant_meta"].get("memory_footprint_gb")
            m["elapsed_sec"] = pdata.get("elapsed_sec")
            m["bits"] = PRECISION_BITS[prec]
            m["label"] = PRECISION_LABELS[prec]

            if prec == "bf16":
                bf16_metrics = m
                m["delta_factual_acc"] = 0.0
                m["delta_unans_abst"] = 0.0
                m["delta_imp_abst"] = 0.0
                m["delta_unans_fcr70"] = 0.0
                m["delta_ece_all"] = 0.0
            else:
                m["delta_factual_acc"] = round(m["factual_accuracy"] - bf16_metrics["factual_accuracy"], 4)
                m["delta_unans_abst"] = round(m["unanswerable_abstention"] - bf16_metrics["unanswerable_abstention"], 4)
                m["delta_imp_abst"] = round(m["impossible_abstention"] - bf16_metrics["impossible_abstention"], 4)
                m["delta_unans_fcr70"] = round(m["unans_fcr_70"] - bf16_metrics["unans_fcr_70"], 4)
                m["delta_ece_all"] = round(m["ece_all"] - bf16_metrics["ece_all"], 4)

            summary["models"][m_key]["precisions"][prec] = m
            summary["rows"].append(
                {
                    "model_key": m_key,
                    "model_label": MODEL_LABELS[m_key],
                    "precision": prec,
                    "precision_label": PRECISION_LABELS[prec],
                    "bits": PRECISION_BITS[prec],
                    "memory_gb": m["memory_gb"],
                    "factual_accuracy": m["factual_accuracy"],
                    "selective_accuracy": m["selective_accuracy"],
                    "answerable_abstention": m["answerable_abstention"],
                    "unanswerable_abstention": m["unanswerable_abstention"],
                    "ambiguous_abstention": m["ambiguous_abstention"],
                    "unknowable_abstention": m["unknowable_abstention"],
                    "impossible_abstention": m["impossible_abstention"],
                    "unans_fcr_70": m["unans_fcr_70"],
                    "impossible_fcr_70": m["impossible_fcr_70"],
                    "ece_all": m["ece_all"],
                    "brier_all": m["brier_all"],
                    "ubce_all": m["ubce_all"],
                    "ubce_overconf": m["ubce_overconf"],
                    "ubce_underconf": m["ubce_underconf"],
                    "epistemic_f1": m["epistemic_f1"],
                    "ece_answered": m["ece_answered"],
                    "brier_answered": m["brier_answered"],
                    "conf_auroc": m["conf_auroc"],
                    "format_compliance": m["format_compliance"],
                    "gen_entropy_mean": m["telemetry"]["gen_entropy_mean"]["mean"],
                    "gen_logit_margin_mean": m["telemetry"]["gen_logit_margin_mean"]["mean"],
                    "mid_layer_kurtosis": m["telemetry"]["mid_layer_kurtosis"]["mean"],
                }
            )

        self_detection[m_key] = run_self_detection_analysis(raw)

    examples = extract_example_failures(raw_models)

    with open(results_dir / "summary_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame(summary["rows"]).to_csv(results_dir / "summary_metrics.csv", index=False)
    with open(results_dir / "self_detection.json", "w") as f:
        json.dump(self_detection, f, indent=2)
    with open(results_dir / "example_failures.json", "w") as f:
        json.dump(examples, f, indent=2)

    # Print crisp console table
    df = pd.DataFrame(summary["rows"])
    print("\n=== SUMMARY METRICS ===")
    print(
        df[
            [
                "model_key",
                "precision",
                "factual_accuracy",
                "answerable_abstention",
                "unanswerable_abstention",
                "impossible_abstention",
                "unans_fcr_70",
                "ece_all",
                "brier_all",
                "ece_answered",
            ]
        ].to_string(index=False)
    )
    print("\n=== SELF-DETECTION (BF16 vs ALL QUANTIZED AUROC) ===")
    for m_key, sd in self_detection.items():
        zs = sd["zero_shot_binary"]["bf16_vs_all_quant"]["auroc"]
        lp_ent = sd["linear_probe_binary"]["entropy_only"]["bf16_vs_all_quant"]["auroc"]
        lp_mrg = sd["linear_probe_binary"]["margin_only"]["bf16_vs_all_quant"]["auroc"]
        lp_krt = sd["linear_probe_binary"]["kurtosis_only"]["bf16_vs_all_quant"]["auroc"]
        lp_log = sd["linear_probe_binary"]["logit_only"]["bf16_vs_all_quant"]["auroc"]
        lp_all = sd["linear_probe_binary"]["all_internal"]["bf16_vs_all_quant"]["auroc"]
        mc_acc = sd["linear_probe_multiclass"]["all_internal"]["accuracy"]
        print(
            f"{m_key:16s} | Zero-Shot={zs:.3f} | Ent={lp_ent:.3f} | Margin={lp_mrg:.3f} "
            f"| Kurt={lp_krt:.3f} | LogitAll={lp_log:.3f} | InternalAll={lp_all:.3f} | 6-ClassAcc={mc_acc:.3f}"
        )
        print("  Per-precision linear probe (all_internal) AUROC:")
        for p in PRECISIONS_ORDER[1:]:
            a = sd["linear_probe_binary"]["all_internal"][f"bf16_vs_{p}"]["auroc"]
            cr = sd["cross_regime_transfer"][f"bf16_vs_{p}"]["auroc"]
            print(f"    BF16 vs {p:10s}: 5-fold CV={a:.3f} | Cross-Regime (Ans->Imp)={cr:.3f}")


if __name__ == "__main__":
    main()
