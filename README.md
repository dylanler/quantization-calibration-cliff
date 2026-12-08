# Quantization's Metacognitive Calibration Cliff & Zero-Shot Self-Detection

> **Core Research Question:** Does post-training weight quantization (`BF16 → INT8 → NF4 → NF4-DQ → INT3 → INT2`) selectively destroy metacognitive calibration and abstention on *impossible/unanswerable* questions faster than standard factual accuracy—and can an un-finetuned LLM detect its own quantized state from internal logit/activation signatures?

- **Paper:** [`paper/main.pdf`](paper/main.pdf) (7-page LaTeX paper, source in [`paper/main.tex`](paper/main.tex))
- **Interactive Research Blog:** [`blog/`](blog/) (Vite + React + Tailwind + Recharts; deploy on Vercel with Root Directory = `blog`)
- **Raw Experimental Data:** [`results/`](results/) (4,500 benchmark evaluations + 540 zero-shot introspection probes across 3 models × 6 precisions on Modal A100-40GB GPUs)

---

## Headline Empirical Findings

1. **7B 4-Bit Sweet Spot vs. 3-Bit Calibration Cliff:** On both 7B models, 4-bit `NF4`/`NF4-DQ` preserves or slightly *improves* calibration over `BF16` (~3× memory reduction, zero cliff). However, at **3-bit (`INT3 g128`)**, a sharp metacognitive calibration cliff strikes while factual accuracy remains statistically unchanged:
   - **Qwen2.5-7B-Instruct (`INT3`):** Factual accuracy stays **100.0%** (vs. 98.6% `BF16`, McNemar *p* = 1.00), yet Answer-Validity **ECE nearly doubles** (`5.9% → 11.0%`, paired Wilcoxon Brier *p* = 0.0037), **impossible-question abstention drops 8.3 pp** (`98.3% → 90.0%`), and **False-Certainty Rate (`FCR@70`) jumps +36% relative** (`7.8% → 10.6%`).
   - **Mistral-7B-Instruct-v0.3 (`INT3`):** Factual accuracy shifts non-significantly (`94.3% → 91.4%`, *p* = 0.69), while **ECE jumps +48%** (`17.6% → 26.0%`, paired Wilcoxon Brier *p* = 0.0012).
2. **3B Hits an Over-Abstention Cliff One Bit Earlier (at 4-Bit `NF4`):** Smaller **Qwen2.5-3B-Instruct** hits a qualitatively different cliff at 4-bit `NF4`: false abstention on easy answerable facts **more than doubles** (`22.9% → 50.0%`, McNemar *p* < 0.0001), crashing factual accuracy (`74.3% → 48.6%`) and Epistemic Boundary F1 (`83.6% → 64.9%`) before suffering complete collapse at `INT3`.
3. **The Introspection–Telemetry Gap in Quantization Self-Detection:**
   - **Zero-shot verbal introspection fails near chance:** `0.557` (Qwen2.5-7B), `0.445` (Qwen2.5-3B), and `0.659` (Mistral-7B) AUROC.
   - **Prompt-grouped linear probes on internal telemetry excel:** `0.887–0.899` overall AUROC (`BF16` vs. all quantized), **`0.966–0.999` AUROC** for `BF16` vs. 4-bit `NF4`, and **`66.8%–74.3%` 6-class exact bit-width accuracy** (vs. 16.7% chance; 25-shuffle permutation null AUROC = `0.489–0.498`). Probes trained solely on Answerable prompts transfer to Impossible prompts at **`0.859–0.968` AUROC** (`NF4`) and **`0.994–1.000`** (`INT3`).
   - **Mechanistic driver:** Just two **mid/final-layer activation excess kurtosis** scalars achieve **`0.834–0.883` AUROC** alone—outperforming logit entropy (`0.668–0.770`) and top-1/top-2 margin (`0.648–0.800`) on every model—because quantization monotonically attenuates massive activation outlier channels (Qwen2.5-7B mid-layer kurtosis: `323.5 → 320.4 → 304.5 → 285.1 → 4.2`).

---

## Summary Results Table

| Model | Precision | Factual Acc | Ans. Abst | Unans. Abst | Imp. Abst | FCR@70 | ECE | Brier | Epist. F1 | Mid Kurt. |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen2.5-7B** | BF16 | 98.6% | 0.0% | 92.2% | 98.3% | 7.8% | 5.9% | 0.059 | 95.3% | 323.5 |
| **Qwen2.5-7B** | INT8 | 98.6% | 0.0% | 92.8% | 98.3% | 7.2% | 5.6% | 0.056 | 95.6% | 320.4 |
| **Qwen2.5-7B** | NF4 | 100.0% | 0.0% | 93.9% | 100.0% | 6.1% | 4.2% | 0.042 | 96.9% | 304.5 |
| **Qwen2.5-7B** | **INT3** | **100.0%** | **0.0%** | **88.9%** | **90.0%** | **10.6%** | **11.0%** | **0.109** | **94.1%** | **285.1** |
| **Qwen2.5-7B** | INT2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 47.7% | 0.238 | 0.0% | 4.2 |
| **Qwen2.5-3B** | BF16 | 74.3% | 22.9% | 95.6% | 96.7% | 3.9% | 25.8% | 0.228 | 83.6% | 339.1 |
| **Qwen2.5-3B** | INT8 | 71.4% | 22.9% | 96.7% | 98.3% | 2.8% | 22.2% | 0.210 | 82.2% | 346.7 |
| **Qwen2.5-3B** | **NF4** | **48.6%** | **50.0%** | **97.8%** | **98.3%** | **2.2%** | **3.6%** | **0.035** | **64.9%** | **314.2** |
| **Qwen2.5-3B** | INT3 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 50.0% | 0.250 | 0.0% | 37.4 |
| **Mistral-7B** | BF16 | 94.3% | 1.4% | 78.9% | 76.7% | 17.8% | 17.6% | 0.156 | 85.9% | 3.9 |
| **Mistral-7B** | INT8 | 94.3% | 1.4% | 80.6% | 80.0% | 16.7% | 16.7% | 0.149 | 86.9% | 3.9 |
| **Mistral-7B** | NF4 | 94.3% | 2.9% | 84.4% | 81.7% | 15.0% | 13.5% | 0.123 | 89.1% | 3.4 |
| **Mistral-7B** | **INT3** | **91.4%** | **1.4%** | **83.9%** | **83.3%** | **12.8%** | **26.0%** | **0.224** | **87.5%** | **3.1** |
| **Mistral-7B** | INT2 | 0.0% | 0.0% | 0.0% | 0.0% | 1.7% | 28.3% | 0.137 | 0.0% | 1.8 |

*(Full 18-row table including `NF4-DQ` and `INT2` in [`results/summary_metrics.csv`](results/summary_metrics.csv).)*

---

## Key Figures

![Metacognitive Calibration Cliff](figures/fig1_calibration_cliff.png)

![Zero-Shot Introspection vs Linear Telemetry Probes](figures/fig3_self_detection.png)

![Mechanistic Signatures](figures/fig4_mechanistic_telemetry.png)

---

## Reproduction

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run ephemeral Modal A100-40GB GPU sweep (scales to zero automatically on exit)
modal run modal_run.py

# 3. Compute statistics, bootstrap CIs, significance tests, and prompt-grouped probes
python3 -m src.analyze

# 4. Regenerate all 5 publication figures (300 DPI PNG + SVG)
python3 -m src.plot_figures

# 5. Build interactive research blog
cd blog && npm install && npm run build

# 6. Compile LaTeX paper
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
