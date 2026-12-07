import { useEffect, useRef, type ReactNode } from "react";
import { fmt, fmtSigned } from "../lib/format";
import type { DecodedBundle } from "../lib/types";

export interface MethodsDrawerProps {
  bundle: DecodedBundle;
  onClose: () => void;
}

function linkify(text: string) {
  const m = /(https?:\/\/\S+)/.exec(text);
  if (!m) return text;
  const [url] = m;
  const before = text.slice(0, m.index);
  return (
    <>
      {before}
      <a href={url} target="_blank" rel="noreferrer noopener">
        {url.replace(/^https?:\/\//, "")}
      </a>
    </>
  );
}

/**
 * Display-only typography for manifest definitions: a symbol subscript written
 * as "H_perp" or "J_r" renders as H with a "perp" subscript. The manifest text
 * itself is never modified.
 */
export function definitionNodes(text: string) {
  const out: ReactNode[] = [];
  const re = /\b([A-Za-z][A-Za-z0-9]{0,3})_([A-Za-z0-9]+)\b/g;
  let last = 0;
  for (let m = re.exec(text); m; m = re.exec(text)) {
    if (m.index > last) out.push(text.slice(last, m.index));
    out.push(
      <span key={m.index} className="mmv-sym">
        {m[1]}
        <sub>{m[2]}</sub>
      </span>,
    );
    last = m.index + m[0].length;
  }
  if (last < text.length) out.push(text.slice(last));
  return out;
}

/** Solver package keys read as names: "dolfinx_mpc" -> "dolfinx mpc". */
function packageLabel(key: string): string {
  return key.replace(/_/g, " ");
}

const FOCUSABLE = 'a[href], button:not([disabled]), input:not([disabled]), [tabindex]:not([tabindex="-1"])';

export function MethodsDrawer({ bundle, onClose }: MethodsDrawerProps) {
  const m = bundle.manifest;
  const closeRef = useRef<HTMLButtonElement>(null);
  const dialogRef = useRef<HTMLElement>(null);
  useEffect(() => {
    closeRef.current?.focus();
  }, []);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
        return;
      }
      // aria-modal: Tab and Shift+Tab cycle inside the dialog and never reach the page behind it.
      const dialog = dialogRef.current;
      if (e.key !== "Tab" || !dialog) return;
      const items = Array.from(dialog.querySelectorAll<HTMLElement>(FOCUSABLE));
      if (items.length === 0) return;
      const first = items[0];
      const last = items[items.length - 1];
      const active = document.activeElement;
      if (e.shiftKey && (active === first || !dialog.contains(active))) {
        e.preventDefault();
        last.focus();
      } else if (!e.shiftKey && (active === last || !dialog.contains(active))) {
        e.preventDefault();
        first.focus();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);
  const definitions: [string, string | undefined][] = [
    ["Knee definition", m.knee_definition],
    ["Zero-headroom rule", m.knee_zero_definition],
    ["Obliquity q95", m.obliquity_q95_definition],
    ["Field sampling", m.field_sampling],
    ["Skin and coating transfer", m.material_transfer],
    ["B1 definition", m.B1_definition],
    ["Finish decomposition", m.control_definition],
    ["Thermal model", m.thermal_model],
    ["Fault history", m.history_definition],
    ["Winding model", m.winding_model],
    ["Coil source", m.coil_source],
    ["Thermal load", m.thermal_load],
  ];
  // Published 2D values are attributed separately from the 3D DOLFINx outputs.
  const stateList = Object.values(m.states).map((e) => e.summary);
  const peaks = stateList.map((x) => x.phase_current_peak_A).filter((x): x is number => Number.isFinite(x));
  const q99 = stateList.map((x) => x.published_2d_q99_kAm).filter((x): x is number => Number.isFinite(x));
  const refs: [string, string][] = [];
  if (peaks.length > 0) {
    refs.push(["Phase current peak (drive input)", `${fmt(Math.min(...peaks), 2)} to ${fmt(Math.max(...peaks), 2)} A across keyframes`]);
  }
  if (q99.length > 0) {
    refs.push(["2D peak reverse, 99th pct, per keyframe", `${fmt(Math.min(...q99), 0)} to ${fmt(Math.max(...q99), 0)} kA/m`]);
  }
  if (m.fault_comparison) {
    const f = m.fault_comparison;
    refs.push([
      "2D fault peak reverse, 99th pct",
      `${fmt(f.published_peak_frame_q99_kAm, 0)} kA/m peak frame, ${fmt(f.published_material_envelope_q99_kAm, 0)} kA/m material envelope (3D FEM peak ${fmt(f.peak_3d_q99_kAm, 0)} kA/m)`,
    ]);
  }
  if (m.mass_ledger) {
    const l = m.mass_ledger;
    refs.push([
      "Equal-torque mass ledger",
      `rotor ${fmtSigned(l.rotor_saved_g, 1)} g, copper ${fmtSigned(l.copper_added_g, 1)} g, net ${fmtSigned(l.net_delta_g, 1)} g stainless, ${fmtSigned(l.conditional_steel_ring_net_delta_g, 1)} g with a steel ring`,
    ]);
  }
  return (
    <div className="mmv-drawer-backdrop" onClick={onClose}>
      <aside
        ref={dialogRef}
        className="mmv-drawer"
        role="dialog"
        aria-modal="true"
        aria-labelledby="mmv-methods-title"
        onClick={(e) => e.stopPropagation()}
      >
        <header className="mmv-drawer__head">
          <div>
            <p className="mmv-drawer__kicker">Methods and citations</p>
            <h2 id="mmv-methods-title">
              {m.title}, {m.subtitle}
            </h2>
          </div>
          <button ref={closeRef} type="button" className="mmv-tool" onClick={onClose}>
            Close
          </button>
        </header>
        <section className="mmv-drawer__section mmv-evidence">
          <span className="mmv-tag">MODELED 3D FIELD</span>
          <p>
            Every surface value, state summary and streamline in this viewer comes from a three-dimensional
            finite-element model using modeled material curves, not measured lot data
            {refs.length > 0 ? ", except the published 2D reference values listed separately below" : ""}. The equal-torque I²R figure is winding copper loss only at equal shaft torque, not total
            motor or system efficiency.
          </p>
          <p>
            Finished-part states smear the ground skin evenly across every face, which overstates grinding loss on
            unsegmented parts under normal load. Read absolute B1 alongside Loss after cooling, since it compares
            each condition&apos;s own 20&nbsp;°C start and return B1 rather than bulk B1 or the hot frame on screen.
          </p>
        </section>
        {refs.length > 0 && (
          <section className="mmv-drawer__section">
            <h3>Published 2D reference values (Lab Notebook 001)</h3>
            <p className="mmv-drawer__note">
              Inputs and comparison targets taken from the published 2D analysis. They are not outputs of the 3D FEM
              solve shown here.
            </p>
            <dl className="mmv-kv">
              {refs.map(([k, v]) => (
                <div key={k}>
                  <dt>{k}</dt>
                  <dd>{v}</dd>
                </div>
              ))}
            </dl>
          </section>
        )}
        <section className="mmv-drawer__section">
          <h3>Solver stack</h3>
          <dl className="mmv-kv">
            {Object.entries(m.solver_stack).map(([k, v]) => (
              <div key={k}>
                <dt>{packageLabel(k)}</dt>
                <dd>{v}</dd>
              </div>
            ))}
            <div>
              <dt>Tetrahedra</dt>
              <dd>
                {Object.entries(m.geometry_meta.cell_counts)
                  .map(([c, n]) => `${c} ${Number(n).toLocaleString("en-US")}`)
                  .join(", ")}
              </dd>
            </div>
            <div>
              <dt>Bundle</dt>
              <dd>
                {(m.bundle_bytes.raw / 1e6).toFixed(2)} MB raw, {(m.bundle_bytes.gzip / 1e6).toFixed(2)} MB gzip, schema{" "}
                {m.schema_version}
              </dd>
            </div>
            <div>
              <dt>Display</dt>
              <dd>
                One {m.geometry_meta.sector_deg}° periodic sector solved, shown as {m.geometry_meta.display_tiles.length}{" "}
                tiles (rotation plus z-mirror). Field lines are VTK RK45 traces through the tiled field,
                drawn as centripetal Catmull-Rom splines through the traced points with cones along +B. Only
                sub-0.35 mm reversal jitter is removed; where a traced turn is too sharp to sweep, the tube breaks
                instead of cutting the path short.
              </dd>
            </div>
            <div>
              <dt>Contour shading</dt>
              <dd>
                Surface contour shading applies six-pass locally clamped Taubin smoothing across exported DG0 vertex
                samples to suppress triangular stair-stepping. Preset readouts use exact unsmoothed vertex values;
                interior triangle clicks return barycentric interpolation across the three unsmoothed triangle vertices.
              </dd>
            </div>
          </dl>
        </section>
        <section className="mmv-drawer__section">
          <h3>Definitions</h3>
          <dl className="mmv-defs">
            {definitions
              .filter(([, v]) => !!v)
              .map(([k, v]) => (
                <div key={k}>
                  <dt>{k}</dt>
                  <dd>{definitionNodes(v!)}</dd>
                </div>
              ))}
          </dl>
        </section>
        <section className="mmv-drawer__section">
          <h3>Grades (20&nbsp;°C)</h3>
          <dl className="mmv-kv">
            {Object.values(m.grades).map((g) => (
              <div key={g.label}>
                <dt>{g.label}</dt>
                <dd>
                  Br {fmt(g.Br_T, 3)} T, Hcj {fmt(g.Hcj_kAm, 0)} kA/m
                </dd>
              </div>
            ))}
          </dl>
        </section>
        {m.control_solves?.length > 0 && (
          <section className="mmv-drawer__section">
            <h3>Coat-only control solves</h3>
            <table className="mmv-table">
              <thead>
                <tr>
                  <th>Grade</th>
                  <th>Frame</th>
                  <th>Coat</th>
                  <th>Bond</th>
                  <th>B1</th>
                </tr>
              </thead>
              <tbody>
                {m.control_solves.map((c) => (
                  <tr key={`${c.grade}-${c.frame}`}>
                    <td>{m.grades[c.grade]?.label ?? c.grade}</td>
                    <td>{c.frame}</td>
                    <td>{c.coating_um} µm</td>
                    <td>{c.bondline_mm.toFixed(2)} mm</td>
                    <td>{fmt(c.B1_gap_T, 3)} T</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        )}
        <section className="mmv-drawer__section">
          <h3>Citations</h3>
          <ol className="mmv-cites">
            {m.citations.map((c) => (
              <li key={c}>{linkify(c)}</li>
            ))}
          </ol>
        </section>
      </aside>
    </div>
  );
}
