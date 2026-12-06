import { useEffect, useRef } from "react";
import { pixelsPerMm, scaleBarMm, specStrip, triadAxes, type AxisId } from "../lib/instruments";
import type { MagnetScene } from "../lib/sceneBuilder";
import type { Manifest } from "../lib/types";

export interface ViewportInstrumentsProps {
  engine: MagnetScene;
  manifest: Manifest;
}

const AXIS_COLOR: Record<AxisId, string> = { X: "#C85A53", Y: "#5E9E7A", Z: "#5D8CC7" };
const TRIAD = 64;
const ARM = 24;

/**
 * Live CAD instruments: an X / Y / Z orientation triad and a metric scale bar
 * measured at the orbit pivot, both refreshed synchronously after every
 * rendered frame (orbit, zoom, resize, and each deterministic capture frame).
 * DOM is written imperatively so a 60 fps camera never re-renders React.
 */
export function ViewportInstruments({ engine, manifest }: ViewportInstrumentsProps) {
  const svgRef = useRef<SVGSVGElement>(null);
  const axisRefs = useRef<Partial<Record<AxisId, SVGGElement | null>>>({});
  const barRef = useRef<HTMLDivElement>(null);
  const labelRef = useRef<HTMLSpanElement>(null);

  useEffect(() => {
    let last = "";
    const update = () => {
      const svg = svgRef.current;
      if (!svg) return;
      const c = TRIAD / 2;
      for (const a of triadAxes(engine.camera.quaternion)) {
        const g = axisRefs.current[a.id];
        if (!g) continue;
        const line = g.firstElementChild as SVGLineElement;
        const text = g.lastElementChild as SVGTextElement;
        const x = c + a.x * ARM;
        const y = c + a.y * ARM;
        line.setAttribute("x2", x.toFixed(2));
        line.setAttribute("y2", y.toFixed(2));
        // Labels sit just past the tip; an end-on axis keeps its label off the origin.
        const len = Math.hypot(a.x, a.y);
        const ux = len > 0.2 ? a.x / len : 0.7;
        const uy = len > 0.2 ? a.y / len : -0.7;
        text.setAttribute("x", (x + ux * 7).toFixed(2));
        text.setAttribute("y", (y + uy * 7).toFixed(2));
        g.setAttribute("opacity", a.depth < -0.05 ? "0.55" : "1");
        svg.appendChild(g); // back-to-front paint order
      }
      const { width, height } = engine.viewportSize();
      const ppm = pixelsPerMm(engine.camera, engine.lookTarget(), width, height);
      const mm = scaleBarMm(ppm);
      const px = Math.max(1, Math.round(mm * ppm));
      const key = `${px}|${mm}`;
      if (key !== last && barRef.current && labelRef.current) {
        last = key;
        // The bar is never CSS-scaled: its rendered width IS mm * pixelsPerMm.
        barRef.current.style.width = `${px}px`;
        barRef.current.dataset.expectedPx = (mm * ppm).toFixed(3);
        labelRef.current.textContent = `${mm} mm`;
      }
    };
    update();
    return engine.addRenderListener(update);
  }, [engine]);

  const c = TRIAD / 2;
  return (
    <>
      <div className="mmv-spec" aria-label="Geometry">
        {specStrip(manifest)}
      </div>
      <div className="mmv-instruments" aria-hidden="true">
        <div className="mmv-scale">
          <span className="mmv-scale__label" ref={labelRef}>
            10 mm
          </span>
          <div className="mmv-scale__bar" ref={barRef} />
        </div>
        <svg className="mmv-triad" ref={svgRef} width={TRIAD} height={TRIAD} viewBox={`0 0 ${TRIAD} ${TRIAD}`}>
          <circle cx={c} cy={c} r={1.6} className="mmv-triad__origin" />
          {(["X", "Y", "Z"] as AxisId[]).map((id) => (
            <g
              key={id}
              ref={(el) => {
                axisRefs.current[id] = el;
              }}
            >
              <line x1={c} y1={c} x2={c} y2={c} stroke={AXIS_COLOR[id]} strokeWidth={1.6} strokeLinecap="square" />
              <text x={c} y={c} fill={AXIS_COLOR[id]} textAnchor="middle" dominantBaseline="central" className="mmv-triad__label">
                {id}
              </text>
            </g>
          ))}
        </svg>
      </div>
    </>
  );
}
