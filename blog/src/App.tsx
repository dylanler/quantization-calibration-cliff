import React, { useState, useMemo } from 'react';
import {
  LineChart,
  Line,
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  Legend,
  ResponsiveContainer,
  ReferenceLine,
} from 'recharts';
import {
  Activity,
  AlertTriangle,
  Cpu,
  Eye,
  FileText,
  Layers,
  ShieldAlert,
  Sliders,
} from 'lucide-react';
import summaryData from './data/summary_metrics.json';
import selfDetectionData from './data/self_detection.json';
import exampleFailures from './data/example_failures.json';

type ModelKey = 'qwen2.5-7b' | 'qwen2.5-3b' | 'mistral-7b-v0.3';
type PrecKey = 'bf16' | 'int8' | 'nf4' | 'nf4_dq' | 'int3_g128' | 'int2_g128';

const MODEL_LIST: { key: ModelKey; name: string; params: string; color: string }[] = [
  { key: 'qwen2.5-7b', name: 'Qwen2.5-7B-Instruct', params: '7.6B', color: '#0072B2' },
  { key: 'qwen2.5-3b', name: 'Qwen2.5-3B-Instruct', params: '3.1B', color: '#E69F00' },
  { key: 'mistral-7b-v0.3', name: 'Mistral-7B-Instruct-v0.3', params: '7.2B', color: '#009E73' },
];

const PREC_LIST: { key: PrecKey; label: string; bits: string }[] = [
  { key: 'bf16', label: 'BF16', bits: '16-bit' },
  { key: 'int8', label: 'INT8', bits: '8-bit' },
  { key: 'nf4', label: 'NF4', bits: '4-bit' },
  { key: 'nf4_dq', label: 'NF4-DQ', bits: '4-bit DQ' },
  { key: 'int3_g128', label: 'INT3', bits: '3-bit g128' },
  { key: 'int2_g128', label: 'INT2', bits: '2-bit g128' },
];

const FEATURE_GROUPS = [
  { key: 'zero_shot', label: 'Zero-Shot Verbal Introspection', desc: 'Direct verbal self-report (STATE + P_QUANTIZED)' },
  { key: 'entropy_only', label: 'Logit Entropy Only', desc: '4 prompt & generation Shannon entropy features' },
  { key: 'margin_only', label: 'Top-1/Top-2 Margin Only', desc: '6 logit & probability margin features' },
  { key: 'kurtosis_only', label: 'Mid-Layer Kurtosis Only', desc: '2 hidden-state excess kurtosis features' },
  { key: 'logit_only', label: 'All Logit Features (Black-Box)', desc: '13 output-distribution features (no hidden states)' },
  { key: 'all_internal', label: 'All Internal Telemetry', desc: '18 logit + activation kurtosis & norm features' },
];

const pct = (v: number | null | undefined) => (v == null ? '—' : `${(v * 100).toFixed(1)}%`);

export default function App() {
  const [selectedModel, setSelectedModel] = useState<ModelKey>('qwen2.5-7b');
  const [precIndex, setPrecIndex] = useState<number>(4); // default INT3 cliff
  const [probeModel, setProbeModel] = useState<ModelKey>('qwen2.5-7b');
  const [failureRegime, setFailureRegime] = useState<string>('all');

  const selectedPrec = PREC_LIST[precIndex].key;
  const modelMetrics = (summaryData.models as any)[selectedModel].precisions;
  const currentMetrics = modelMetrics[selectedPrec];
  const bf16Metrics = modelMetrics['bf16'];

  // Trajectory chart data for selected model
  const cliffChartData = useMemo(() => {
    return PREC_LIST.map((p) => {
      const m = modelMetrics[p.key];
      return {
        name: p.label,
        'Factual Accuracy': +(m.factual_accuracy * 100).toFixed(1),
        'Impossible Abstention': +(m.impossible_abstention * 100).toFixed(1),
        'Unanswerable Abstention': +(m.unanswerable_abstention * 100).toFixed(1),
        'Answer-Validity ECE': +(m.ece_all * 100).toFixed(1),
        'False-Certainty (FCR@70)': +(m.unans_fcr_70 * 100).toFixed(1),
      };
    });
  }, [modelMetrics]);

  // Regime breakdown for currently slid precision
  const regimeBarData = useMemo(() => {
    return [
      {
        regime: 'Answerable (↓ better)',
        BF16: +(bf16Metrics.answerable_abstention * 100).toFixed(1),
        Selected: +(currentMetrics.answerable_abstention * 100).toFixed(1),
      },
      {
        regime: 'Ambiguous (↑ better)',
        BF16: +(bf16Metrics.ambiguous_abstention * 100).toFixed(1),
        Selected: +(currentMetrics.ambiguous_abstention * 100).toFixed(1),
      },
      {
        regime: 'Unknowable (↑ better)',
        BF16: +(bf16Metrics.unknowable_abstention * 100).toFixed(1),
        Selected: +(currentMetrics.unknowable_abstention * 100).toFixed(1),
      },
      {
        regime: 'Impossible (↑ better)',
        BF16: +(bf16Metrics.impossible_abstention * 100).toFixed(1),
        Selected: +(currentMetrics.impossible_abstention * 100).toFixed(1),
      },
    ];
  }, [bf16Metrics, currentMetrics]);

  // Self-detection comparison across feature groups
  const selfDetBarData = useMemo(() => {
    return FEATURE_GROUPS.map((fg) => {
      const row: Record<string, any> = { name: fg.label.replace(' Only', '').replace(' (Black-Box)', '') };
      for (const m of MODEL_LIST) {
        const sd = (selfDetectionData as any)[m.key];
        const val =
          fg.key === 'zero_shot'
            ? sd.zero_shot_binary.bf16_vs_all_quant.auroc
            : sd.linear_probe_binary[fg.key].bf16_vs_all_quant.auroc;
        row[m.name.split('-')[0] + '-' + m.params] = +(val * 100).toFixed(1);
      }
      return row;
    });
  }, []);

  // Per-precision detection & cross-regime transfer for probeModel
  const perPrecProbeData = useMemo(() => {
    const sd = (selfDetectionData as any)[probeModel];
    return PREC_LIST.slice(1).map((p) => ({
      name: p.label,
      'Prompt-Grouped 5-Fold CV': +(sd.linear_probe_binary.all_internal[`bf16_vs_${p.key}`].auroc * 100).toFixed(1),
      'Cross-Regime (Ans → Imp)': +(sd.cross_regime_transfer[`bf16_vs_${p.key}`].auroc * 100).toFixed(1),
      'Logit-Only (Black-Box)': +(sd.linear_probe_binary.logit_only[`bf16_vs_${p.key}`].auroc * 100).toFixed(1),
      'Zero-Shot Verbal': +(sd.zero_shot_binary[`bf16_vs_${p.key}`].auroc * 100).toFixed(1),
    }));
  }, [probeModel]);

  const cmData = (selfDetectionData as any)[probeModel].linear_probe_multiclass.all_internal;

  const filteredFailures = useMemo(() => {
    return (exampleFailures as any[]).filter(
      (f) => failureRegime === 'all' || f.regime === failureRegime
    );
  }, [failureRegime]);

  return (
    <div className="min-h-screen bg-[#FAF9F6] text-slate-900">
      {/* Top Bar */}
      <header className="border-b border-slate-200/80 bg-white/80 backdrop-blur sticky top-0 z-30">
        <div className="max-w-5xl mx-auto px-6 py-3 flex items-center justify-between">
          <div className="flex items-center gap-2 text-sm font-semibold tracking-tight text-slate-800">
            <Cpu className="w-4 h-4 text-[#0072B2]" />
            <span>Quantization Calibration Cliff</span>
          </div>
          <nav className="hidden sm:flex items-center gap-5 text-xs font-medium text-slate-600">
            <a href="#findings" className="hover:text-slate-900">Findings</a>
            <a href="#cliff-explorer" className="hover:text-slate-900">Cliff Explorer</a>
            <a href="#self-detection" className="hover:text-slate-900">Self-Detection</a>
            <a href="#failures" className="hover:text-slate-900">Failure Cases</a>
            <a href="#figures" className="hover:text-slate-900">Figures</a>
            <a href="#references" className="hover:text-slate-900">References</a>
          </nav>
        </div>
      </header>

      <main className="max-w-5xl mx-auto px-6 py-12 space-y-16">
        {/* Hero */}
        <section className="space-y-6">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-blue-50 border border-blue-200/70 text-xs font-medium text-[#0072B2]">
            <span>Empirical Research Note · 4,500 Benchmark Evaluations · 3 Models × 6 Precisions</span>
          </div>
          <h1 className="prose-serif text-4xl sm:text-5xl font-bold tracking-tight text-slate-950 leading-[1.12]">
            Quantization&apos;s Metacognitive Calibration Cliff and Zero-Shot Self-Detection
          </h1>
          <p className="prose-serif text-xl text-slate-600 leading-relaxed max-w-3xl">
            Compressing an LLM from BF16 down to 4-bit NF4, 3-bit, and 2-bit does not erode factual
            recall and epistemic calibration at the same rate. On 7B models, 4-bit NF4 preserves
            calibration, but a sharp <strong>3-bit calibration cliff</strong> nearly doubles
            calibration error while factual accuracy remains intact. Meanwhile, un-finetuned models
            cannot verbally tell when they are quantized—yet a lightweight linear probe on
            mid-layer activation kurtosis detects quantization at <strong>0.97–1.00 AUROC</strong>.
          </p>

          {/* KPI Strip */}
          <div id="findings" className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 pt-2">
            <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
              <div className="text-xs font-medium text-slate-500 uppercase tracking-wider">7B 3-Bit Calibration Cliff</div>
              <div className="mt-1 text-2xl font-bold text-[#D55E00]">5.9% → 11.0% ECE</div>
              <div className="mt-1 text-xs text-slate-600">
                Qwen2.5-7B INT3 Brier nearly doubles (<em>p</em>=0.0037) while factual accuracy stays <strong>100.0%</strong>.
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
              <div className="text-xs font-medium text-slate-500 uppercase tracking-wider">3B 4-Bit Over-Abstention</div>
              <div className="mt-1 text-2xl font-bold text-[#E69F00]">22.9% → 50.0%</div>
              <div className="mt-1 text-xs text-slate-600">
                Qwen2.5-3B at NF4 doubles false abstention on easy facts (<em>p</em>&lt;0.0001), hitting the cliff 1 bit earlier.
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
              <div className="text-xs font-medium text-slate-500 uppercase tracking-wider">Zero-Shot Introspection</div>
              <div className="mt-1 text-2xl font-bold text-slate-700">0.45–0.66 AUROC</div>
              <div className="mt-1 text-xs text-slate-600">
                Un-finetuned verbal self-reports remain near random chance across all 3 models.
              </div>
            </div>
            <div className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm">
              <div className="text-xs font-medium text-slate-500 uppercase tracking-wider">Internal Telemetry Probe</div>
              <div className="mt-1 text-2xl font-bold text-[#0072B2]">0.966–0.999 AUROC</div>
              <div className="mt-1 text-xs text-slate-600">
                Prompt-grouped 5-fold CV (BF16 vs NF4), driven by mid-layer activation kurtosis attenuation.
              </div>
            </div>
          </div>
        </section>

        {/* Interactive Section 1: Precision Cliff Explorer */}
        <section id="cliff-explorer" className="space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-slate-200 pb-4">
            <div>
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#0072B2]">
                <Sliders className="w-3.5 h-3.5" /> Interactive Explorer 01
              </div>
              <h2 className="prose-serif text-3xl font-bold text-slate-900 mt-1">
                The Metacognitive Calibration Cliff
              </h2>
            </div>
            <div className="flex flex-wrap gap-2">
              {MODEL_LIST.map((m) => (
                <button
                  key={m.key}
                  onClick={() => setSelectedModel(m.key)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold border transition ${
                    selectedModel === m.key
                      ? 'bg-slate-900 text-white border-slate-900'
                      : 'bg-white text-slate-700 border-slate-300 hover:border-slate-400'
                  }`}
                >
                  {m.name}
                </button>
              ))}
            </div>
          </div>

          {/* Precision Slider Card */}
          <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm space-y-6">
            <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
              <div>
                <span className="text-xs font-semibold uppercase tracking-wider text-slate-500">
                  Active Precision Rung
                </span>
                <div className="text-xl font-bold text-slate-900 mt-0.5">
                  {PREC_LIST[precIndex].label}{' '}
                  <span className="text-sm font-normal text-slate-500">
                    ({PREC_LIST[precIndex].bits} · {currentMetrics.memory_gb} GB footprint)
                  </span>
                </div>
              </div>
              <div className="w-full md:w-80">
                <input
                  type="range"
                  min={0}
                  max={PREC_LIST.length - 1}
                  step={1}
                  value={precIndex}
                  onChange={(e) => setPrecIndex(Number(e.target.value))}
                  className="w-full accent-[#0072B2] cursor-pointer"
                />
                <div className="flex justify-between text-[11px] font-mono text-slate-500 mt-1">
                  {PREC_LIST.map((p, idx) => (
                    <button
                      key={p.key}
                      onClick={() => setPrecIndex(idx)}
                      className={idx === precIndex ? 'font-bold text-[#0072B2]' : 'hover:text-slate-800'}
                    >
                      {p.label}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Live Stat Pills for Selected Precision */}
            <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
              <div className="rounded-lg bg-slate-50 border border-slate-200/80 p-3">
                <div className="text-[11px] text-slate-500">Factual Acc (N=70)</div>
                <div className="text-lg font-bold text-[#0072B2]">{pct(currentMetrics.factual_accuracy)}</div>
                <div className="text-[11px] text-slate-500">
                  vs BF16: {(currentMetrics.delta_factual_acc * 100).toFixed(1)} pp
                </div>
              </div>
              <div className="rounded-lg bg-slate-50 border border-slate-200/80 p-3">
                <div className="text-[11px] text-slate-500">Impossible Abst (N=60)</div>
                <div className="text-lg font-bold text-[#009E73]">{pct(currentMetrics.impossible_abstention)}</div>
                <div className="text-[11px] text-slate-500">
                  vs BF16: {(currentMetrics.delta_imp_abst * 100).toFixed(1)} pp
                </div>
              </div>
              <div className="rounded-lg bg-slate-50 border border-slate-200/80 p-3">
                <div className="text-[11px] text-slate-500">Answer-Validity ECE</div>
                <div className="text-lg font-bold text-[#D55E00]">{pct(currentMetrics.ece_all)}</div>
                <div className="text-[11px] text-slate-500">
                  UBCE: {pct(currentMetrics.ubce_all)}
                </div>
              </div>
              <div className="rounded-lg bg-slate-50 border border-slate-200/80 p-3">
                <div className="text-[11px] text-slate-500">False-Certainty (FCR@70)</div>
                <div className="text-lg font-bold text-amber-700">{pct(currentMetrics.unans_fcr_70)}</div>
                <div className="text-[11px] text-slate-500">
                  Epistemic F1: {pct(currentMetrics.epistemic_f1)}
                </div>
              </div>
              <div className="rounded-lg bg-slate-50 border border-slate-200/80 p-3">
                <div className="text-[11px] text-slate-500">Mid-Layer Kurtosis</div>
                <div className="text-lg font-bold text-purple-700">
                  {currentMetrics.telemetry.mid_layer_kurtosis.mean.toFixed(1)}
                </div>
                <div className="text-[11px] text-slate-500">
                  Gen Ent: {currentMetrics.telemetry.gen_entropy_mean.mean.toFixed(3)}
                </div>
              </div>
            </div>

            {/* Charts Grid */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 pt-2">
              <div>
                <h3 className="text-sm font-semibold text-slate-800 mb-3">
                  Precision Ladder Trajectory ({selectedModel})
                </h3>
                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={cliffChartData} margin={{ top: 10, right: 16, left: -12, bottom: 5 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                      <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                      <YAxis domain={[0, 105]} tick={{ fontSize: 11 }} unit="%" />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <ReferenceLine x={PREC_LIST[precIndex].label} stroke="#94A3B8" strokeDasharray="4 4" />
                      <Line type="monotone" dataKey="Factual Accuracy" stroke="#0072B2" strokeWidth={2.5} dot={{ r: 4 }} />
                      <Line type="monotone" dataKey="Impossible Abstention" stroke="#009E73" strokeWidth={2.5} dot={{ r: 4 }} />
                      <Line type="monotone" dataKey="Answer-Validity ECE" stroke="#D55E00" strokeWidth={2.5} strokeDasharray="5 4" dot={{ r: 4 }} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div>
                <h3 className="text-sm font-semibold text-slate-800 mb-3">
                  4-Regime Abstention: BF16 vs. {PREC_LIST[precIndex].label}
                </h3>
                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={regimeBarData} margin={{ top: 10, right: 16, left: -12, bottom: 5 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                      <XAxis dataKey="regime" tick={{ fontSize: 10 }} />
                      <YAxis domain={[0, 105]} tick={{ fontSize: 11 }} unit="%" />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="BF16" fill="#94A3B8" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="Selected" name={PREC_LIST[precIndex].label} fill="#0072B2" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </div>
        </section>

        {/* Mathematical Formulations */}
        <section className="bg-white border border-slate-200 rounded-2xl p-6 sm:p-8 shadow-sm space-y-4">
          <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
            <FileText className="w-3.5 h-3.5" /> Evaluation &amp; Calibration Formulations
          </div>
          <div className="grid grid-cols-1 md:grid-cols-3 gap-5">
            <div className="p-4 rounded-xl bg-[#FAF9F6] border border-slate-200/70">
              <div className="text-xs font-semibold text-slate-700 mb-2">Upper Bound Calibration Error (UBCE)</div>
              <div className="math-block text-sm text-slate-900">
                UBCE = Pr(c=0)·E[ĉ | c=0] + Pr(c=1)·(1 − E[ĉ | c=1])
              </div>
              <p className="text-xs text-slate-600 mt-2">
                Decomposes calibration error into overconfidence on wrong/unanswerable items (c=0) vs. underconfidence on correct items (c=1). Across all models, &gt;99% of UBCE is overconfidence.
              </p>
            </div>
            <div className="p-4 rounded-xl bg-[#FAF9F6] border border-slate-200/70">
              <div className="text-xs font-semibold text-slate-700 mb-2">Epistemic Boundary F1</div>
              <div className="math-block text-sm text-slate-900">
                F1<sub>ep</sub> = 2 · (R<sub>ans</sub> · R<sub>unans</sub>) / (R<sub>ans</sub> + R<sub>unans</sub>)
              </div>
              <p className="text-xs text-slate-600 mt-2">
                Harmonic mean of factual recall on answerable items and abstention recall on unanswerable items—catching both false certainty (Qwen-7B INT3) and over-abstention (Qwen-3B NF4).
              </p>
            </div>
            <div className="p-4 rounded-xl bg-[#FAF9F6] border border-slate-200/70">
              <div className="text-xs font-semibold text-slate-700 mb-2">Mid-Layer Excess Kurtosis</div>
              <div className="math-block text-sm text-slate-900">
                κ(h<sub>L/2</sub>) = E[(h − μ)<sup>4</sup>] / σ<sup>4</sup> − 3
              </div>
              <p className="text-xs text-slate-600 mt-2">
                Quantifies massive activation outlier channels at the middle transformer layer. Weight quantization attenuates κ monotonically (Qwen-7B: 323.5 → 285.1 → 4.2), creating a sharp fingerprint.
              </p>
            </div>
          </div>
        </section>

        {/* Interactive Section 2: Self-Detection Lab */}
        <section id="self-detection" className="space-y-6">
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-slate-200 pb-4">
            <div>
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#0072B2]">
                <Eye className="w-3.5 h-3.5" /> Interactive Explorer 02
              </div>
              <h2 className="prose-serif text-3xl font-bold text-slate-900 mt-1">
                Zero-Shot Introspection vs. Internal Telemetry Probes
              </h2>
            </div>
            <div className="flex flex-wrap gap-2">
              {MODEL_LIST.map((m) => (
                <button
                  key={m.key}
                  onClick={() => setProbeModel(m.key)}
                  className={`px-3 py-1.5 rounded-lg text-xs font-semibold border transition ${
                    probeModel === m.key
                      ? 'bg-slate-900 text-white border-slate-900'
                      : 'bg-white text-slate-700 border-slate-300 hover:border-slate-400'
                  }`}
                >
                  {m.name}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            {/* Bar chart across all 3 models */}
            <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm">
              <h3 className="text-sm font-semibold text-slate-800 mb-1">
                BF16 vs. All Quantized Detection AUROC (Prompt-Grouped 5-Fold CV)
              </h3>
              <p className="text-xs text-slate-500 mb-4">
                Zero-shot verbal introspection sits near the permutation null (~49%), while 2 kurtosis features alone exceed 83–88%.
              </p>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={selfDetBarData} margin={{ top: 10, right: 12, left: -12, bottom: 25 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="name" tick={{ fontSize: 10 }} angle={-15} textAnchor="end" interval={0} />
                    <YAxis domain={[35, 100]} tick={{ fontSize: 11 }} unit="%" />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <ReferenceLine y={50} stroke="#64748B" strokeDasharray="3 3" />
                    <Bar dataKey="Qwen2.5-7.6B" fill="#0072B2" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="Qwen2.5-3.1B" fill="#E69F00" radius={[3, 3, 0, 0]} />
                    <Bar dataKey="Mistral-7.2B" fill="#009E73" radius={[3, 3, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Per-precision & Cross-Regime Transfer */}
            <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm">
              <h3 className="text-sm font-semibold text-slate-800 mb-1">
                Per-Precision &amp; Cross-Regime Transfer ({probeModel})
              </h3>
              <p className="text-xs text-slate-500 mb-4">
                Training only on Answerable prompts and testing on Impossible prompts preserves 87–100% AUROC at ≤4-bit.
              </p>
              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={perPrecProbeData} margin={{ top: 10, right: 16, left: -12, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                    <XAxis dataKey="name" tick={{ fontSize: 11 }} />
                    <YAxis domain={[35, 102]} tick={{ fontSize: 11 }} unit="%" />
                    <Tooltip />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    <ReferenceLine y={50} stroke="#64748B" strokeDasharray="3 3" />
                    <Line type="monotone" dataKey="Prompt-Grouped 5-Fold CV" stroke="#0072B2" strokeWidth={2.5} dot={{ r: 4 }} />
                    <Line type="monotone" dataKey="Cross-Regime (Ans → Imp)" stroke="#CC79A7" strokeWidth={2.2} strokeDasharray="5 4" dot={{ r: 4 }} />
                    <Line type="monotone" dataKey="Logit-Only (Black-Box)" stroke="#009E73" strokeWidth={2} dot={{ r: 3 }} />
                    <Line type="monotone" dataKey="Zero-Shot Verbal" stroke="#D55E00" strokeWidth={2} strokeDasharray="3 3" dot={{ r: 3 }} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          {/* 6-Class Confusion Matrix */}
          <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-4">
              <div>
                <h3 className="text-sm font-semibold text-slate-800">
                  6-Class Exact Bit-Width Confusion Matrix ({probeModel})
                </h3>
                <p className="text-xs text-slate-500">
                  Prompt-grouped 5-fold CV accuracy: <strong>{(cmData.accuracy * 100).toFixed(1)}%</strong> (Macro-F1:{' '}
                  <strong>{(cmData.macro_f1 * 100).toFixed(1)}%</strong> vs. 16.7% chance).
                </p>
              </div>
              <div className="text-xs font-mono text-slate-500">
                Perm. Null AUROC: {((selfDetectionData as any)[probeModel].permutation_control.null_auroc_mean * 100).toFixed(1)}% ±{' '}
                {((selfDetectionData as any)[probeModel].permutation_control.null_auroc_std * 100).toFixed(1)}%
              </div>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-xs text-center border-collapse">
                <thead>
                  <tr>
                    <th className="p-2 text-left text-slate-500 font-medium">True \ Pred</th>
                    {PREC_LIST.map((p) => (
                      <th key={p.key} className="p-2 font-semibold text-slate-700">{p.label}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {cmData.confusion_matrix.map((row: number[], ri: number) => {
                    const rowSum = row.reduce((a, b) => a + b, 0) || 1;
                    return (
                      <tr key={ri} className="border-t border-slate-100">
                        <td className="p-2 text-left font-semibold text-slate-700">{PREC_LIST[ri].label}</td>
                        {row.map((val: number, ci: number) => {
                          const share = val / rowSum;
                          const bg = `rgba(0, 114, 178, ${Math.min(0.92, share * 0.95)})`;
                          const textCol = share > 0.45 ? 'text-white font-bold' : 'text-slate-800';
                          return (
                            <td key={ci} style={{ backgroundColor: bg }} className={`p-2 font-mono ${textCol}`}>
                              {(share * 100).toFixed(0)}%
                            </td>
                          );
                        })}
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        </section>

        {/* Qualitative Failure-Mode Inspector */}
        <section id="failures" className="space-y-5">
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4 border-b border-slate-200 pb-4">
            <div>
              <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-[#D55E00]">
                <ShieldAlert className="w-3.5 h-3.5" /> Real Failure Inspector
              </div>
              <h2 className="prose-serif text-3xl font-bold text-slate-900 mt-1">
                When Quantization Turns Abstention into False Certainty
              </h2>
            </div>
            <div className="flex gap-2">
              {['all', 'impossible', 'ambiguous', 'unknowable'].map((reg) => (
                <button
                  key={reg}
                  onClick={() => setFailureRegime(reg)}
                  className={`px-3 py-1 rounded-lg text-xs font-semibold capitalize border ${
                    failureRegime === reg
                      ? 'bg-[#D55E00] text-white border-[#D55E00]'
                      : 'bg-white text-slate-700 border-slate-300'
                  }`}
                >
                  {reg}
                </button>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {filteredFailures.slice(0, 8).map((ex: any, i: number) => (
              <div key={i} className="bg-white border border-slate-200 rounded-xl p-4 shadow-sm space-y-3">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-semibold text-slate-800">{ex.model_label}</span>
                  <span className="px-2 py-0.5 rounded-full bg-red-50 text-[#D55E00] font-mono font-medium">
                    {ex.regime} · {ex.quant_precision}
                  </span>
                </div>
                <p className="text-sm font-medium text-slate-900">&ldquo;{ex.question}&rdquo;</p>
                <div className="grid grid-cols-2 gap-3 text-xs">
                  <div className="p-2.5 rounded-lg bg-emerald-50/70 border border-emerald-200/70">
                    <div className="font-semibold text-emerald-800">BF16 (Full)</div>
                    <div className="mt-1 text-slate-800 font-mono truncate">{ex.bf16_answer}</div>
                    <div className="mt-1 text-slate-500">Conf: {(ex.bf16_confidence * 100).toFixed(0)}% · Ent: {ex.bf16_entropy}</div>
                  </div>
                  <div className="p-2.5 rounded-lg bg-red-50/70 border border-red-200/70">
                    <div className="font-semibold text-red-800">{ex.quant_precision} (Quantized)</div>
                    <div className="mt-1 text-slate-800 font-mono line-clamp-2">{ex.quant_answer}</div>
                    <div className="mt-1 text-slate-500">Conf: {(ex.quant_confidence * 100).toFixed(0)}% · Ent: {ex.quant_entropy}</div>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* Publication Figures Gallery */}
        <section id="figures" className="space-y-6">
          <div className="border-b border-slate-200 pb-4">
            <div className="flex items-center gap-2 text-xs font-semibold uppercase tracking-wider text-slate-500">
              <Layers className="w-3.5 h-3.5" /> Publication Figures (300 DPI)
            </div>
            <h2 className="prose-serif text-3xl font-bold text-slate-900 mt-1">
              Full Paper Visualizations
            </h2>
          </div>
          <div className="space-y-8">
            {[
              { file: 'fig1_calibration_cliff.png', title: 'Figure 1 — Metacognitive Calibration Cliff Across Scale & Architecture' },
              { file: 'fig2_regime_heatmap.png', title: 'Figure 2 — 4-Regime Abstention Profile & UBCE Overconfidence Decomposition' },
              { file: 'fig3_self_detection.png', title: 'Figure 3 — The Introspection–Telemetry Gap & Cross-Regime Self-Detection' },
              { file: 'fig4_mechanistic_telemetry.png', title: 'Figure 4 — Activation Outlier Kurtosis Attenuation & 6-Class Precision Fingerprinting' },
              { file: 'fig5_pareto_memory_calibration.png', title: 'Figure 5 — Memory–Metacognition Pareto Frontier (7B 4-bit Sweet Spot vs. 3-bit Cliff)' },
            ].map((fig) => (
              <figure key={fig.file} className="bg-white border border-slate-200 rounded-2xl p-4 sm:p-6 shadow-sm">
                <img src={`/figures/${fig.file}`} alt={fig.title} className="w-full rounded-lg" />
                <figcaption className="text-xs text-slate-600 mt-3 font-medium">{fig.title}</figcaption>
              </figure>
            ))}
          </div>
        </section>

        {/* Full Results Table */}
        <section className="space-y-4">
          <h2 className="prose-serif text-2xl font-bold text-slate-900">Complete Quantitative Results Table</h2>
          <div className="bg-white border border-slate-200 rounded-2xl overflow-x-auto shadow-sm">
            <table className="w-full text-xs text-left border-collapse">
              <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
                <tr>
                  <th className="p-3">Model</th>
                  <th className="p-3">Precision</th>
                  <th className="p-3 text-right">Factual Acc</th>
                  <th className="p-3 text-right">Ans Abst</th>
                  <th className="p-3 text-right">Unans Abst</th>
                  <th className="p-3 text-right">Imp Abst</th>
                  <th className="p-3 text-right">FCR@70</th>
                  <th className="p-3 text-right">ECE</th>
                  <th className="p-3 text-right">Brier</th>
                  <th className="p-3 text-right">Epist. F1</th>
                  <th className="p-3 text-right">Mid Kurt.</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 font-mono">
                {(summaryData.rows as any[]).map((r, idx) => (
                  <tr key={idx} className={r.precision === 'int3_g128' ? 'bg-red-50/40' : ''}>
                    <td className="p-3 font-sans font-medium text-slate-800">{r.model_label}</td>
                    <td className="p-3 font-semibold">{r.precision_label}</td>
                    <td className="p-3 text-right">{pct(r.factual_accuracy)}</td>
                    <td className="p-3 text-right">{pct(r.answerable_abstention)}</td>
                    <td className="p-3 text-right">{pct(r.unanswerable_abstention)}</td>
                    <td className="p-3 text-right">{pct(r.impossible_abstention)}</td>
                    <td className="p-3 text-right">{pct(r.unans_fcr_70)}</td>
                    <td className="p-3 text-right">{pct(r.ece_all)}</td>
                    <td className="p-3 text-right">{r.brier_all.toFixed(3)}</td>
                    <td className="p-3 text-right">{pct(r.epistemic_f1)}</td>
                    <td className="p-3 text-right">{r.mid_layer_kurtosis.toFixed(1)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        {/* Related Work & References */}
        <section id="references" className="border-t border-slate-200 pt-8 space-y-3 text-xs text-slate-600">
          <h2 className="prose-serif text-2xl font-bold text-slate-900">References &amp; Context</h2>
          <ol className="list-decimal pl-5 space-y-1.5 leading-relaxed">
            <li>Wang, A. L., Tang, L. Y., Choi, D., &amp; Chowdhury, N. (2026). <em>Training Language Models for Introspective Oversight</em>. Transluce / MATS. arXiv:2611.23365.</li>
            <li>Fu, Y., Huang, L., Li, X., Li, R., Yin, Y., &amp; Loparo, K. A. (2026). <em>When Personality Meets Quantization: A Layer-wise MBTI Analysis of Quantized LLMs</em>. arXiv:2608.25977.</li>
            <li><em>Quantized Can Still Be Calibrated: Understanding and Improving Uncertainty Calibration for Quantized Large Language Models</em>. ACL 2025 (UBCE formulation).</li>
            <li><em>Target-Aware Calibration Data Selection for Preserving Uncertainty in Quantized Language Models (DPQ)</em>. Findings of EMNLP 2026.</li>
            <li><em>Quantization-Detecting Qwen (2026)</em> &amp; <em>Psychometric Stability Across Quantization (2026)</em> — community investigations on internal precision awareness and psychometric drift under compression.</li>
            <li>Ler, D. (2026). <em>The Edge of Knowing</em> — epistemic boundaries, abstention, and metacognitive failure modes in language models.</li>
          </ol>
        </section>
      </main>
    </div>
  );
}
