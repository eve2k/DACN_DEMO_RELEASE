import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const API_TARGET = "http://127.0.0.1:8000";

// Trong lúc phát triển, Vite chuyển tiếp các đường dẫn API sang FastAPI cục bộ.
// Khi build production, FastAPI phục vụ trực tiếp thư mục frontend/dist.
const proxyPaths = [
  "/challenge",
  "/health",
  "/predict",
  "/compare",
  "/explain",
  "/dashboard",
  "/history",
  "/api",
];

const proxy = Object.fromEntries(
  proxyPaths.map((path) => [
    path,
    { target: API_TARGET, changeOrigin: true },
  ]),
);

export default defineConfig({
  base: "/",
  plugins: [react()],
  server: {
    port: 5173,
    proxy,
  },
  preview: {
    port: 4173,
    proxy,
  },
  build: {
    outDir: "dist",
    emptyOutDir: true,
    sourcemap: false,
  },
});
