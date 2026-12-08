import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The Tauri shell loads devUrl (default 5173) in development and the built
// `dist/` bundle in release. In a browser, /api is proxied to the SODOM backend.
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": {
        target: "http://127.0.0.1:8787",
        changeOrigin: false,
      },
    },
  },
  clearScreen: false,
  envPrefix: ["VITE_", "TAURI_"],
  build: {
    target: "es2022",
    sourcemap: false,
  },
});
