import { useMemo } from "react";
import { fmt, fmtLoss, fmtPctAdaptive, i2rReferenceShort } from "../lib/format";
import type { ProbeReading } from "../lib/probeMath";
import { buildActs, excursionPhrase, type StoryFrame } from "../lib/storyboard";
import type { DecodedBundle } from "../lib/types";
import { ColorBar } from "./ColorBar";
import { Indicator, isI2rReference, Row } from "./ProbeHud";

export interface CaptureOverlayProps {
  bundle: DecodedBundle;
  story: StoryFrame;
  reading: ProbeReading | null;
  probeLabel: string;
  surfaceMax: number;
}

/**
 * Broadcast layout for ?capture=1: instrument panel, legend, act captions, timeline.
 * Everything reads the one exact state the 3D scene is showing on this frame.
 */
export function CaptureOverlay({ bundle, story, reading, probeLabel, surfaceMax }: CaptureOverlayProps) {
  const m = bundle.manifest;
  const state = bundle.states[story.state];
  const s = state.summary;
  const isBaseline = isI2rReference(state);
  const gradeId = story.segment.grade;
  const acts = useMemo(() => buildActs(m), [m]);
  const lastFrame = m.frames.length - 1;
  const n52 = bundle.states[`n52_catalog__finished__${lastFrame}`]?.summary;
  const n49 = bundle.states[`n49m_hree_free__finished__${lastFrame}`]?.summary;
  return (
    <div className="mmv-capture">
      <section className="mmv-cap-hud">
        <div className="mmv-cap-hud__top">
          <span className="mmv-tag">MODELED 3D FIELD</span>
          <span className="mmv-cap-hud__bench">
            {m.title} <span className="mmv-dim">/ {m.subtitle}</span>
          </span>
        </div>
        <div className="mmv-cap-hud__grade">
          <span className={`mmv-grade-key ${gradeId === "n52_catalog" ? "is-n52" : "is-n49"}`} aria-hidden="true" />
          <span>{m.grades[gradeId].label}</span>
        </div>
        <div className="mmv-cap-hud__state">Finished part / {s.label}</div>
        <Indicator label="3D volume min knee margin" margin={s.min_margin_kAm} size="lg" />
        <div className="mmv-cap-rows">
          <Row label="Air-gap B1" value={fmt(s.B1_gap_T, 3)} unit="T" note="Torque field" />
          <Row
            label="Volume below knee"
            value={fmt(s.vol_frac_demag_pct, 1)}
            unit="%"
            note="This frame"
            tone={s.vol_frac_demag_pct > 0 ? "bad" : undefined}
          />
          <Row label="Mean magnet temperature" value={fmt(s.temp_mean_C, 0)} unit="°C" />
          <Row
            label="Equal-torque I²R heat Δ"
            value={isBaseline ? "Baseline (0%)" : fmtPctAdaptive(s.i2r_winding_heat_delta_pct)}
            note={isBaseline ? `Copper only, ${i2rReferenceShort(s.i2r_reference_label).replace(/^N\d+[A-Z]*\s*/i, "")}` : `Copper only, vs ${i2rReferenceShort(s.i2r_reference_label)}`}
            tone={s.i2r_winding_heat_delta_pct < 0 ? "good" : s.i2r_winding_heat_delta_pct > 0 ? "bad" : undefined}
          />
        </div>
        {reading && (
          <div className="mmv-cap-probe">
            <div className="mmv-cap-probe__head">
              <span className="mmv-pin-glyph" aria-hidden="true" />
              Display-vertex probe <span className="mmv-dim">/ {probeLabel}</span>
            </div>
            <Row label="Reverse" value={fmt(reading.fields.H_rev_axial_kAm, 0)} unit="kA/m" />
            <Row label="Transverse" value={fmt(reading.fields.H_perp_kAm, 0)} unit="kA/m" />
            <Row label="Knee Hk90" value={fmt(reading.fields.Hk90_kAm, 0)} unit="kA/m" />
            <Indicator label="Point margin" margin={reading.fields.margin_kAm} />
          </div>
        )}
      </section>

      <ColorBar volumeMin={s.min_margin_kAm} surfaceMax={surfaceMax} compact />

      {n52 && n49 && (
        <section className="mmv-cap-summary" style={{ opacity: story.showSummary, transform: `translateY(${(1 - story.showSummary) * 14}px)` }}>
          <p className="mmv-cap-summary__kicker">Permanent flux loss, {excursionPhrase(m)}</p>
          <div className="mmv-cap-summary__row is-bad">
            <span>Finished Catalog N52</span>
            <b>{fmtLoss(n52.perm_cold_return_loss_pct)}</b>
          </div>
          <div className="mmv-cap-summary__row is-good">
            <span>Finished HRE-Free N49M</span>
            <b>{fmtLoss(n49.perm_cold_return_loss_pct)}</b>
          </div>
          <p className="mmv-cap-summary__foot">Modeled 3D finite-element field. Same geometry and duty cycle.</p>
        </section>
      )}

      <footer className="mmv-cap-foot">
        <div className="mmv-cap-acts">
          {acts.map((a) => (
            <div key={a.act} className={`mmv-cap-act${a.act === story.act.act ? " is-active" : ""}${a.end < story.frame ? " is-done" : ""}`}>
              <span className="mmv-cap-act__kicker">{a.kicker}</span>
              <span className="mmv-cap-act__title">{a.title}</span>
            </div>
          ))}
        </div>
        <div className="mmv-cap-progress" aria-hidden="true">
          <span style={{ transform: `scaleX(${story.progress})` }} />
        </div>
      </footer>
      <div className="mmv-cap-signature">
        <b>Dynamical Systems</b> / Lab Notebook 001 / 3D finite-element model, not measured lots
      </div>
    </div>
  );
}
