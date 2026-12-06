import { defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

// Relative base keeps the static build portable (any subpath, any host).
export default defineConfig({
  base: "./",
  plugins: [react()],
  server: { port: 5174, strictPort: true },
  preview: { port: 4174, strictPort: true },
  build: { target: "es2022", chunkSizeWarningLimit: 900 },
  test: { environment: "node", include: ["src/**/__tests__/**/*.test.ts"] },
});
