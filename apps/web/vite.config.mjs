import react from '@vitejs/plugin-react';
import { defineConfig } from 'vite';

const port = Number(process.env.API_PORT || '8000');
if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('API_PORT must be a valid port.');

export default defineConfig({
  plugins: [react()],
  server: { proxy: { '/api': { target: `http://127.0.0.1:${port}`, changeOrigin: true } } },
});