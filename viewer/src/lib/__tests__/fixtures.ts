import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { decodeBundle } from "../bundleLoader";
import type { BenchmarkId, Manifest } from "../types";

export const BUNDLES = fileURLToPath(new URL("../../../public/bundles/", import.meta.url));

export function loadManifestFromDisk(id: BenchmarkId): Manifest {
  return JSON.parse(readFileSync(`${BUNDLES}${id}/manifest.json`, "utf-8")) as Manifest;
}

export function loadBundleFromDisk(id: BenchmarkId) {
  const manifest = loadManifestFromDisk(id);
  const bin = readFileSync(`${BUNDLES}${id}/bundle.bin`);
  return decodeBundle(manifest, bin.buffer.slice(bin.byteOffset, bin.byteOffset + bin.byteLength));
}
