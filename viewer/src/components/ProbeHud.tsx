import type { ReactNode } from "react";
import { GROUND_SKIN_UM, marginStatus, type MarginStatus, type ProbeReading } from "../lib/probeMath";
import { fmt, fmtLoss, fmtPctAdaptive, fmtSigned, fmtTempC, i2rReferenceShort } from "../lib/format";
import { GRADE_IDS, stateKey, type ConditionId, type DecodedState, type Manifest, type PresetProbe, type PresetProbeId, type StateSummary } from "../lib/types";

export interface ProbeHudProps {
  manifest: Manifest;
  state: DecodedState;
  condition: ConditionId;
  reading: ProbeReading | null;
  probeLabel: string | null;
  activePreset: PresetProbeId | null;
  onPreset: (p: PresetProbe) => void;
  collapsed: boolean;
  onToggleCollapsed: () => void;
}

const PRESET_LABEL: Record<PresetProbeId, string> = {
  worst_corner: "Worst corner",
  ground_skin: "Ground skin",
  magnet_core: "Magnet core",
};

type Tone = "good" | "bad" | "skin" | undefined;

/**
 * One hairline table row: quantity on the left, an optional muted condition
 * note, and a tabular mono value with its unit on the right.
 */
export function Row({
  label,
  value,
  unit,
  note,
  tone,
  title,
}: {
  label: string;
  value: ReactNode;
  unit?: string;
  note?: ReactNode;
  tone?: Tone;
  title?: string;
}) {
  return (
    <div className={`mmv-row${tone ? ` is-${tone}` : ""}`} title={title}>
      <span className="mmv-row__label">{label}</span>
      <span className="mmv-row__note">{note}</span>
      <span className="mmv-row__value">
        {value}
        {unit ? <span className="mmv-unit">{unit}</span> : null}
      </span>
    </div>
  );
}

const STATUS_TEXT: Record<MarginStatus, string> = {
  violation: "KNEE VIOLATION",
  at_knee: "AT KNEE",
  safe: "SAFE MARGIN",
  unknown: "NO DATA",
};

/** CSS status class for a margin: the indicator bar color and the status label. */
export function statusClass(margin: number): string {
  return `is-${marginStatus(margin).replace("_", "-")}`;
}

/** Knee status from the sign of the margin; NaN never reads as safe. */
export function MarginBadge({ margin }: { margin: number }) {
  const status = marginStatus(margin);
  return <span className={`mmv-status ${statusClass(margin)}`}>{STATUS_TEXT[status]}</span>;
}

/** Text tone for a margin value: bad below the knee, good above, neutral at it or when unknown. */
export function marginTone(margin: number): "is-bad" | "is-good" | "is-neutral" {
  const s = marginStatus(margin);
  return s === "violation" ? "is-bad" : s === "safe" ? "is-good" : "is-neutral";
}

/**
 * Engineering status indicator: a 3 px vertical accent bar, an uppercase label,
 * the signed value, and the knee status in mono. No tinted fills, no glow.
 */
export function Indicator({ label, margin, size = "md" }: { label: string; margin: number; size?: "md" | "lg" }) {
  return (
    <div className={`mmv-ind is-${size} ${statusClass(margin)}`}>
      <span className="mmv-ind__label">{label}</span>
      <span className={`mmv-ind__value ${marginTone(margin)}`}>
        {fmtSigned(margin, 1)}
        <span className="mmv-unit">kA/m</span>
      </span>
      <MarginBadge margin={margin} />
    </div>
  );
}

/** "105 °C control": the keyframe the finish decomposition was solved at. */
export function controlNote(manifest: Manifest, s: StateSummary): string {
  return `${fmtTempC(manifest.frames[s.decomposition_frame]?.target_C)} control`;
}

/**
 * True only on the state the I²R comparison is measured against. The reference label names its grade,
 * condition and frame ("N52 finished, 105 C, frame 2"), so a different state that happens to tie at 0%
 * never reads as the baseline.
 */
export function isI2rReference(state: DecodedState): boolean {
  const m = /^(\S+)\s+(bulk|finished)\b.*\bframe\s+(\d+)\s*$/i.exec(state.summary.i2r_reference_label);
  if (!m) return false;
  const grade = GRADE_IDS.find((g) => g.startsWith(`${m[1].toLowerCase()}_`));
  return !!grade && state.key === stateKey(grade, m[2].toLowerCase() as ConditionId, Number(m[3]));
}

export function ProbeHud(props: ProbeHudProps) {
  const { manifest, state, condition, reading, probeLabel, activePreset, onPreset, collapsed, onToggleCollapsed } = props;
  const s = state.summary;
  const isBaseline = isI2rReference(state);
  const radial = manifest.topology === "radial_flux";
  const cond = manifest.conditions[condition];
  const control = controlNote(manifest, s);
  const skinFlag = !!reading && reading.ground_skin && cond.skin_um > 0;
  const ledger = manifest.mass_ledger;
  const fault = manifest.fault_comparison;
  return (
    <section className={`mmv-hud${collapsed ? " is-collapsed" : ""}`} aria-label="Probe telemetry">
      <header className="mmv-hud__header">
        <div className="mmv-hud__titles">
          <h1 className="mmv-hud__title">{manifest.title}</h1>
          <p className="mmv-hud__subtitle">
            {manifest.subtitle}
            <span className="mmv-sep" aria-hidden="true">
              /
            </span>
            {s.label}
          </p>
        </div>
        <button type="button" className="mmv-hud__collapse" onClick={onToggleCollapsed} aria-expanded={!collapsed}>
          {collapsed ? "Show" : "Hide"}
        </button>
      </header>
      <div className="mmv-hud__tagline">
        <span className="mmv-tag" title="All values are modeled outputs, not measured lot curves">
          MODELED 3D FIELD
        </span>
        <span className="mmv-hint">Click a magnet to probe</span>
      </div>
      <div title="Minimum knee margin over every magnet cell of the 3D FEM volume">
        <Indicator label="3D volume min knee margin" margin={s.min_margin_kAm} size="lg" />
      </div>

      {!collapsed && (
        <div className="mmv-hud__scroll">
          <div className="mmv-seg is-full" role="group" aria-label="Preset probes">
            {state.presets.map((p) => (
              <button
                key={p.id}
                type="button"
                className={`mmv-seg__btn${activePreset === p.id ? " is-active" : ""}`}
                aria-pressed={activePreset === p.id}
                onClick={() => onPreset(p)}
                title={`${p.label} (${p.mesh === "magnet_cutaway" ? "cut plane" : "exterior"}, vertex ${p.vertex_index})`}
              >
                {PRESET_LABEL[p.id] ?? p.label}
              </button>
            ))}
          </div>

          <div className="mmv-block">
            <div className="mmv-block__head">
              <span className="mmv-block__kicker">A</span>
              <span
                title={
                  activePreset
                    ? "Exact unsmoothed values at the preset vertex"
                    : "Barycentric interpolation across the three unsmoothed triangle vertices"
                }
              >
                {activePreset ? "Exact-vertex 3D FEM probe" : "Interpolated 3D FEM probe"}
              </span>
              <span className="mmv-block__meta">{probeLabel ?? "No point selected"}</span>
            </div>
            {reading ? (
              <>
                <div className="mmv-coords">
                  <span>
                    r <b>{fmt(reading.local.r_mm, 2)}</b> mm
                  </span>
                  <span>
                    θ <b>{fmtSigned(reading.local.theta_deg, 2)}</b>°
                  </span>
                  <span>
                    z <b>{fmt(reading.local.z_mm, 2)}</b> mm
                  </span>
                </div>
                <Row
                  label="Surface depth"
                  value={fmt(reading.depth_um, 1)}
                  unit="µm"
                  tone={skinFlag ? "skin" : undefined}
                  note={skinFlag ? `In ${GROUND_SKIN_UM} µm ground skin` : reading.ground_skin ? "Machined face" : "Below the skin"}
                />
                <Row label="Temperature" value={fmt(reading.fields.temp_C, 1)} unit="°C" />
                <Row label={radial ? "Reverse field (radial)" : "Reverse field (axial)"} value={fmt(reading.fields.H_rev_axial_kAm, 1)} unit="kA/m" />
                <Row label="Transverse field" value={fmt(reading.fields.H_perp_kAm, 1)} unit="kA/m" />
                <Row label="Obliquity" value={fmt(reading.obliquity_deg, 1)} unit="°" />
                <Row label="Knee field Hk90" value={fmt(reading.fields.Hk90_kAm, 1)} unit="kA/m" note="At local T, transverse" />
                <Row label="Permeance Pc" value={fmt(reading.fields.Pc, 2)} />
                <Row label="Switched fraction" value={fmt(reading.fields.f_sw * 100, 2)} unit="%" />
                <Indicator label="Point margin (Hk90 − reverse)" margin={reading.fields.margin_kAm} />
                {!reading.margin_consistent && (
                  <p className="mmv-warn">Margin identity check failed at this point (Hk90 − reverse ≠ margin).</p>
                )}
              </>
            ) : (
              <p className="mmv-empty">Select a preset or click any magnet surface.</p>
            )}
          </div>

          <div className="mmv-block">
            <div className="mmv-block__head">
              <span className="mmv-block__kicker">B</span>
              <span>Part and motor-level impact</span>
              <span className="mmv-block__meta">3D state summary</span>
            </div>
            <Row label="Air-gap B1" value={fmt(s.B1_gap_T, 3)} unit="T" note="Torque field" />
            <Row
              label="Volume below knee"
              value={fmt(s.vol_frac_demag_pct, 1)}
              unit="%"
              note="This frame"
              tone={s.vol_frac_demag_pct > 0 ? "bad" : undefined}
            />
            <Row
              label="Grinding damage"
              value={fmtLoss(s.grinding_damage_B1_loss_pct, "B1 loss")}
              note={cond.skin_um > 0 ? `${cond.skin_um} µm skin, ${control}` : `Bulk, ${control}`}
            />
            <Row
              label="Coating + bondline"
              value={fmtLoss(s.coating_bondline_B1_loss_pct, "B1 loss")}
              note={cond.coating_um > 0 ? `${cond.coating_um} µm + ${cond.bondline_mm.toFixed(2)} mm` : "Bulk, uncoated"}
              title={`Nonmagnetic gap and modeled orientation scatter, ${control}`}
            />
            <Row
              label="Loss after cooling"
              value={fmtLoss(s.perm_cold_return_loss_pct)}
              note="Full-cycle B1"
              tone={s.perm_cold_return_loss_pct > 5 ? "bad" : undefined}
            />
            <Row
              label="Equal-torque I²R heat Δ"
              value={isBaseline ? "Baseline (0%)" : fmtPctAdaptive(s.i2r_winding_heat_delta_pct)}
              note={isBaseline ? `Copper only, ${i2rReferenceShort(s.i2r_reference_label).replace(/^N\d+[A-Z]*\s*/i, "")}` : `Copper only, vs ${i2rReferenceShort(s.i2r_reference_label)}`}
              tone={s.i2r_winding_heat_delta_pct < 0 ? "good" : s.i2r_winding_heat_delta_pct > 0 ? "bad" : undefined}
            />
            {radial && s.phase_current_peak_A !== undefined && (
              <Row label="Phase current peak" value={fmt(s.phase_current_peak_A, 2)} unit="A" note="2D drive input" />
            )}
            {radial && s.published_2d_q99_kAm !== undefined && (
              <Row
                label="Peak reverse, 99th pct (3D / 2D)"
                value={`${fmt(s.H_opp_q99_kAm, 0)} / ${fmt(s.published_2d_q99_kAm, 0)}`}
                unit="kA/m"
                title="3D FEM vs published 2D, this keyframe"
              />
            )}
          </div>

          {radial && (ledger || fault) && (
            <div className="mmv-block">
              <div className="mmv-block__head">
                <span className="mmv-block__kicker">C</span>
                <span>Published 2D reference</span>
                <span className="mmv-block__meta">Lab Notebook 001</span>
              </div>
              {ledger && (
                <Row
                  label="Equal-torque mass ledger"
                  note="Rotor / Cu / net"
                  value={`${fmtSigned(ledger.rotor_saved_g, 1)}/${fmtSigned(ledger.copper_added_g, 1)}/${fmtSigned(ledger.net_delta_g, 1)}`}
                  unit="g"
                  title={`Net with a steel ring ${fmtSigned(ledger.conditional_steel_ring_net_delta_g, 1)} g`}
                />
              )}
              {fault && (
                <Row
                  label="Fault peak, 99th pct (3D / 2D)"
                  note={fault.within_expected_regime ? "Within regime" : "Outside regime"}
                  value={`${fmt(fault.peak_3d_q99_kAm, 0)} / ${fmt(fault.published_peak_frame_q99_kAm, 0)}`}
                  unit="kA/m"
                  title={`Expected regime ${fault.expected_regime_kAm[0]} to ${fault.expected_regime_kAm[1]} kA/m`}
                />
              )}
            </div>
          )}
        </div>
      )}
    </section>
  );
}
