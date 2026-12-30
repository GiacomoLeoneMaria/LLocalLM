import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// `npm run dev` serves the UI on :5173 and forwards API calls to `llocalm` on :4000.
export default defineConfig({
  plugins: [react()],
  build: { chunkSizeWarningLimit: 1000 }, // local app: one bundle is fine
  server: {
    proxy: { "/api": "http://127.0.0.1:4000", "/v1": "http://127.0.0.1:4000" },
  },
});
