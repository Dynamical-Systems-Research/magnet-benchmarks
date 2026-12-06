import { createRoot } from "react-dom/client";
import "@fontsource/inter/400.css";
import "@fontsource/inter/500.css";
import "@fontsource/inter/600.css";
import "@fontsource/jetbrains-mono/400.css";
import "@fontsource/jetbrains-mono/500.css";
import "./styles/viewer.css";
import { MotorMagnetViewer } from "./components/MotorMagnetViewer";
import type { BenchmarkId } from "./lib/types";

const params = new URLSearchParams(window.location.search);
const capture = params.get("capture") === "1";
const requested = params.get("benchmark");
const defaultBenchmark: BenchmarkId = requested === "gl80_outrunner" ? "gl80_outrunner" : "thin_arc_axial";
// Relative to the page so the static build works under any subpath.
const bundleBaseUrl = new URL("bundles", new URL(import.meta.env.BASE_URL, window.location.href)).href;

createRoot(document.getElementById("root")!).render(
  <MotorMagnetViewer bundleBaseUrl={bundleBaseUrl} defaultBenchmark={defaultBenchmark} capture={capture} />,
);
