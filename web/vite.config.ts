import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
import tailwindcss from "@tailwindcss/vite";

// Dev: Vite on 5171 proxies the API to FastAPI on 8101. Prod: FastAPI serves dist/.
export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5171,
    strictPort: true,
    proxy: { "/api": "http://127.0.0.1:8101", "/health": "http://127.0.0.1:8101" },
  },
});
