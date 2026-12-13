/// <reference types="vitest" />
import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";
import path from "path";

// https://vitejs.dev/config/
export default defineConfig(({ mode }) => {
  // Server-side only (no VITE_ prefix, so never bundled): the hosted trained model sits behind
  // /baseten, and the dev server adds the key, so the browser needs neither CORS nor the key.
  const env = loadEnv(mode, process.cwd(), "");
  // The same holds for /hf (the HF Inference Endpoint; on Lovable the llm-proxy edge function).
  const proxy: Record<string, object> = {};
  if (env.BASETEN_BASE_URL)
    proxy["/baseten"] = {
      target: env.BASETEN_BASE_URL, // e.g. https://model-<id>.api.baseten.co/environments/production/sync
      changeOrigin: true,
      rewrite: (p: string) => p.replace(/^\/baseten/, ""),
      headers: { Authorization: `Api-Key ${env.BASETEN_API_KEY ?? ""}` },
    };
  if (env.HF_ENDPOINT_URL)
    proxy["/hf"] = {
      target: env.HF_ENDPOINT_URL.replace(/\/v1\/?$/, ""), // https://<name>.<region>.<vendor>.endpoints.huggingface.cloud
      changeOrigin: true,
      rewrite: (p: string) => p.replace(/^\/hf/, ""),
      headers: { Authorization: `Bearer ${env.HF_TOKEN ?? ""}` },
    };
  return {
    server: {
      host: "::",
      port: 8080,
      proxy: Object.keys(proxy).length ? proxy : undefined,
    },
    plugins: [react()],
    resolve: {
      alias: {
        "@": path.resolve(__dirname, "./src"),
      },
    },
    test: {
      environment: "node",
    },
  };
});
