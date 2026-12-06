import { frameChipLabel, peakFrameIndex } from "../lib/format";
import type { BenchmarkId, ConditionId, GradeId, Manifest } from "../lib/types";

export type Availability = "checking" | "available" | "generating";

export interface ControlDockProps {
  manifest: Manifest;
  benchmark: BenchmarkId;
  availability: Record<BenchmarkId, Availability>;
  onBenchmark: (b: BenchmarkId) => void;
  grade: GradeId;
  onGrade: (g: GradeId) => void;
  condition: ConditionId;
  onCondition: (c: ConditionId) => void;
  frame: number;
  onFrame: (i: number) => void;
  playing: boolean;
  onPlay: () => void;
  cutaway: boolean;
  onCutaway: () => void;
  fieldLines: boolean;
  onFieldLines: () => void;
  gapPlane: boolean;
  onGapPlane: () => void;
  onResetView: () => void;
  onMethods: () => void;
}

const BENCHMARK_LABEL: Record<BenchmarkId, string> = {
  thin_arc_axial: "Thin-Arc Axial",
  gl80_outrunner: "GL80 Fault",
};

function Segmented<T extends string>({
  label,
  value,
  options,
  onChange,
}: {
  label: string;
  value: T;
  options: { id: T; label: string; disabled?: boolean; badge?: string; title?: string }[];
  onChange: (v: T) => void;
}) {
  return (
    <div className="mmv-field">
      <span className="mmv-field__label">{label}</span>
      <div className="mmv-seg" role="radiogroup" aria-label={label}>
        {options.map((o) => (
          <button
            key={o.id}
            type="button"
            role="radio"
            aria-checked={value === o.id}
            disabled={o.disabled}
            title={o.title}
            className={`mmv-seg__btn${value === o.id ? " is-active" : ""}`}
            onClick={() => onChange(o.id)}
          >
            {o.label}
            {o.badge ? <span className="mmv-seg__badge">{o.badge}</span> : null}
          </button>
        ))}
      </div>
    </div>
  );
}

export function ControlDock(p: ControlDockProps) {
  const m = p.manifest;
  const peak = peakFrameIndex(m.frames, m.topology);
  const benchmarks: BenchmarkId[] = ["thin_arc_axial", "gl80_outrunner"];
  return (
    <nav className="mmv-dock" aria-label="Viewer controls">
      <Segmented
        label="Benchmark"
        value={p.benchmark}
        onChange={p.onBenchmark}
        options={benchmarks.map((b) => ({
          id: b,
          label: BENCHMARK_LABEL[b],
          disabled: p.availability[b] !== "available",
          badge: p.availability[b] === "generating" ? "Bundle generating" : p.availability[b] === "checking" ? "Checking" : undefined,
          title: p.availability[b] === "generating" ? "This public bundle is still being solved and will appear automatically." : undefined,
        }))}
      />
      <Segmented
        label="Grade"
        value={p.grade}
        onChange={p.onGrade}
        options={[
          { id: "n52_catalog", label: "Catalog 0% HRE N52", title: m.grades.n52_catalog.label },
          { id: "n49m_hree_free", label: "HRE-Free N49M", title: m.grades.n49m_hree_free.label },
        ]}
      />
      <Segmented
        label="Condition"
        value={p.condition}
        onChange={p.onCondition}
        options={[
          { id: "bulk", label: "Datasheet Bulk" },
          { id: "finished", label: "Finished Part" },
        ]}
      />
      <div className="mmv-field mmv-field--scrub">
        <span className="mmv-field__label">
          {m.topology === "radial_flux" ? "Fault scrub" : "Excursion"}
          <span className="mmv-field__value">{m.frames[p.frame].label}</span>
        </span>
        <div className="mmv-scrub">
          <button type="button" className="mmv-play" onClick={p.onPlay} aria-label={p.playing ? "Pause" : "Play"} aria-pressed={p.playing}>
            {p.playing ? (
              <svg viewBox="0 0 16 16" aria-hidden="true">
                <rect x="3.5" y="3" width="3" height="10" rx="0.6" />
                <rect x="9.5" y="3" width="3" height="10" rx="0.6" />
              </svg>
            ) : (
              <svg viewBox="0 0 16 16" aria-hidden="true">
                <path d="M4.5 3.2v9.6a.5.5 0 0 0 .76.43l7.7-4.8a.5.5 0 0 0 0-.86l-7.7-4.8a.5.5 0 0 0-.76.43z" />
              </svg>
            )}
          </button>
          <div className="mmv-scrub__track">
            <input
              type="range"
              min={0}
              max={m.frames.length - 1}
              step={1}
              value={p.frame}
              onChange={(e) => p.onFrame(Number(e.target.value))}
              aria-label="Keyframe"
              aria-valuetext={m.frames[p.frame].label}
            />
            <div className="mmv-keys">
              {m.frames.map((f, i) => (
                <button
                  key={i}
                  type="button"
                  className={`mmv-key${i === p.frame ? " is-active" : ""}${i === peak ? " is-peak" : ""}`}
                  onClick={() => p.onFrame(i)}
                  title={`${f.label} (t = ${f.time_ms.toFixed(2)} ms)`}
                >
                  <span className="mmv-key__time">{f.time_ms.toFixed(m.topology === "radial_flux" ? 2 : 1)} ms</span>
                  <span className="mmv-key__label">
                    {i === peak && m.topology === "radial_flux" ? "Peak" : frameChipLabel(m.frames, i, m.topology)}
                  </span>
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
      <div className="mmv-field">
        <span className="mmv-field__label">View</span>
        <div className="mmv-tools">
          <button type="button" className={`mmv-tool${p.cutaway ? " is-active" : ""}`} aria-pressed={p.cutaway} onClick={p.onCutaway}>
            Cutaway
          </button>
          <button type="button" className={`mmv-tool${p.fieldLines ? " is-active" : ""}`} aria-pressed={p.fieldLines} onClick={p.onFieldLines}>
            Field Lines
          </button>
          <button type="button" className={`mmv-tool${p.gapPlane ? " is-active" : ""}`} aria-pressed={p.gapPlane} onClick={p.onGapPlane}>
            Gap Plane
          </button>
          <button type="button" className="mmv-tool" onClick={p.onResetView}>
            Reset View
          </button>
          <button type="button" className="mmv-tool is-methods" onClick={p.onMethods}>
            Methods &amp; Citations
          </button>
        </div>
      </div>
    </nav>
  );
}
