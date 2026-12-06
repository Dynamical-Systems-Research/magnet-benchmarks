import { useEffect, useMemo, useState } from "react";
import { BAR_NEG_FRACTION, MARGIN_DOMAIN, barPosition, marginCssGradient } from "../lib/colorScale";
import { fmtSigned } from "../lib/format";

const TICKS = [-80, -40, 0, 25, 100, 200, 350];
const TICKS_SLIM = [-80, 0, 100, 350];
/** One phone/tablet breakpoint shared by the CSS (@media max-width: 720px), the legend and layout. */
export const NARROW_QUERY = "(max-width: 720px)";

export interface ColorBarProps {
  /** Minimum knee margin over the whole 3D FEM volume (summary.min_margin_kAm). */
  volumeMin: number;
  /** Maximum margin over the displayed surface and cut-plane vertices. */
  surfaceMax: number;
  compact?: boolean;
}

function useNarrow(enabled: boolean): boolean {
  const query = () => enabled && typeof window !== "undefined" && !!window.matchMedia?.(NARROW_QUERY).matches;
  const [narrow, setNarrow] = useState(query);
  useEffect(() => {
    if (!enabled || !window.matchMedia) return;
    const mq = window.matchMedia(NARROW_QUERY);
    const on = () => setNarrow(mq.matches);
    on();
    mq.addEventListener("change", on);
    return () => mq.removeEventListener("change", on);
  }, [enabled]);
  return narrow;
}

function clipNote(value: number): string | null {
  if (!Number.isFinite(value)) return null;
  if (value > MARGIN_DOMAIN.max) return `above +${MARGIN_DOMAIN.max}`;
  if (value < MARGIN_DOMAIN.min) return `below ${fmtSigned(MARGIN_DOMAIN.min, 0)}`;
  return null;
}

/**
 * Legend sampled from the exact shader transfer, knee anchored at 0 kA/m.
 * Vertical on desktop; a slim horizontal strip above the dock at 720 px and below.
 * Endpoints outside the -80..+350 display range are flagged, never silently clamped.
 */
export function ColorBar({ volumeMin, surfaceMax, compact }: ColorBarProps) {
  const horizontal = useNarrow(!compact);
  const gradient = useMemo(() => marginCssGradient(64, horizontal ? "to right" : "to top"), [horizontal]);
  const minPos = barPosition(volumeMin) * 100;
  const maxPos = barPosition(surfaceMax) * 100;
  const minClip = clipNote(volumeMin);
  const maxClip = clipNote(surfaceMax);
  const readout = (
    <div className="mmv-colorbar__readout">
      <span title="Minimum over every magnet cell of the 3D FEM volume">
        <span className="mmv-tri" aria-hidden="true" />
        Volume min <b>{fmtSigned(volumeMin, 1)}</b>
        {minClip ? <span className="mmv-clip"> {minClip}</span> : null}
      </span>
      <span title="Maximum over the displayed surface and cut-plane vertices">
        <span className="mmv-tri" aria-hidden="true" />
        Surface/cut max <b>{fmtSigned(surfaceMax, 0)}</b>
        {maxClip ? <span className="mmv-clip"> {maxClip}</span> : null}
      </span>
    </div>
  );

  if (horizontal) {
    return (
      <aside className="mmv-colorbar is-horizontal" aria-label="Knee margin color scale">
        <div className="mmv-colorbar__title">
          <span>Knee margin</span>
          <span className="mmv-unit">Hk90 − reverse field, kA/m</span>
        </div>
        <div className="mmv-colorbar__htrack" style={{ backgroundImage: gradient }}>
          {TICKS_SLIM.map((t) => (
            <span key={t} className={`mmv-colorbar__htick${t === 0 ? " is-knee" : ""}`} style={{ left: `${barPosition(t) * 100}%` }}>
              <span className="mmv-colorbar__hlabel">{t === 0 ? "Knee" : fmtSigned(t, 0)}</span>
            </span>
          ))}
          <span className="mmv-colorbar__hmarker" style={{ left: `${minPos}%` }} title="Volume min" />
          <span className="mmv-colorbar__hmarker" style={{ left: `${maxPos}%` }} title="Surface/cut max" />
        </div>
        {readout}
      </aside>
    );
  }

  return (
    <aside className={`mmv-colorbar${compact ? " is-compact" : ""}`} aria-label="Knee margin color scale">
      <div className="mmv-colorbar__title">
        <span>Knee margin</span>
        <span className="mmv-unit">Hk90 − reverse field, kA/m</span>
      </div>
      <div className="mmv-colorbar__body">
        <span className="mmv-colorbar__side is-safe">Safe (&gt; 0)</span>
        <div className="mmv-colorbar__track" style={{ backgroundImage: gradient }}>
          {TICKS.map((t) => (
            <span key={t} className={`mmv-colorbar__tick${t === 0 ? " is-knee" : ""}`} style={{ bottom: `${barPosition(t) * 100}%` }}>
              <span className="mmv-colorbar__ticklabel">{t === 0 ? "Knee (0 kA/m)" : fmtSigned(t, 0)}</span>
            </span>
          ))}
          <span className="mmv-colorbar__marker is-min" style={{ bottom: `${minPos}%` }} title="Volume min" />
          <span className="mmv-colorbar__marker is-max" style={{ bottom: `${maxPos}%` }} title="Surface/cut max" />
        </div>
        <span className="mmv-colorbar__side is-demag" style={{ height: `${BAR_NEG_FRACTION * 100}%` }}>
          Demag (&lt; 0)
        </span>
      </div>
      {readout}
      <div className="mmv-matkey" aria-label="CAD shells">
        <span>
          <span className="mmv-matkey__swatch is-steel" aria-hidden="true" />
          Steel back iron
        </span>
        <span>
          <span className="mmv-matkey__swatch is-stator" aria-hidden="true" />
          Stator and coils
        </span>
      </div>
    </aside>
  );
}
