import { defineConfig } from 'vite'

export default defineConfig({
  // Cross-origin isolation lets onnxruntime's wasm backend use several threads (LaMa runs there; ~200 MB model).
  // Everything the page loads is same-origin (models in public/models, remote models are off), so COEP is safe here.
  server: { port: 5241, strictPort: true, headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' } },
  preview: { headers: { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' } },
  // transformers.js ships its own onnxruntime wasm (and inpaint.ts uses onnxruntime-web); pre-bundling breaks the worker/wasm lookup
  optimizeDeps: { exclude: ['@huggingface/transformers', 'onnxruntime-web'] },
  build: { target: 'es2022' },
})
