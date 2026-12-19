import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';
import { alphaTab } from '@coderline/alphatab-vite';

export default defineConfig({
  plugins: [react(), tailwindcss(), alphaTab()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: 'http://127.0.0.1:8000',
        changeOrigin: true,
        // CPU ONNX transcription of longer clips can take minutes; keep the
        // dev proxy from dropping the socket while the backend works.
        timeout: 600_000,
        proxyTimeout: 600_000,
      },
    },
  },
});
