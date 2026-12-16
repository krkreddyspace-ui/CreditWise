import path from "node:path";
import { fileURLToPath } from "node:url";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

const repoRoot = path.dirname(fileURLToPath(import.meta.url));

export default defineConfig({
  plugins: [react()],
  root: path.resolve(repoRoot, "web/app"),
  base: "/app/",
  resolve: {
    alias: {
      "@shared": path.resolve(repoRoot, "web/shared"),
    },
  },
  server: {
    port: 5173,
    fs: {
      allow: [repoRoot],
    },
    proxy: {
      "/health": "http://127.0.0.1:8000",
      "/version": "http://127.0.0.1:8000",
      "/model": "http://127.0.0.1:8000",
      "/results": "http://127.0.0.1:8000",
      "/decision": "http://127.0.0.1:8000",
      "/monitoring": "http://127.0.0.1:8000",
      "/fairness": "http://127.0.0.1:8000",
      "/scorecard": "http://127.0.0.1:8000",
      "/examples": "http://127.0.0.1:8000",
      "/predict": "http://127.0.0.1:8000",
      "/explain": "http://127.0.0.1:8000",
      "/conformal": "http://127.0.0.1:8000",
      "/recourse": "http://127.0.0.1:8000",
      "/narrative": "http://127.0.0.1:8000",
      "/dossier": "http://127.0.0.1:8000",
      "/openapi.json": "http://127.0.0.1:8000",
      "/docs": "http://127.0.0.1:8000",
      "/redoc": "http://127.0.0.1:8000",
      "/shared": "http://127.0.0.1:8000",
      "/favicon.png": "http://127.0.0.1:8000",
    },
  },
  build: {
    outDir: path.resolve(repoRoot, "web/app/dist"),
    emptyOutDir: true,
  },
  test: {
    environment: "jsdom",
    globals: false,
    setupFiles: [path.resolve(repoRoot, "web/app/src/setupTests.ts")],
    include: ["src/**/*.test.{ts,tsx}"],
  },
});
