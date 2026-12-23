// Makes sure the browser has what it needs offline (onnxruntime's wasm comes straight from node_modules via Vite):
//  - public/models/: Depth Anything V2 Small (Apache-2.0), downloaded once from Hugging Face if missing
//  - public/models/: MI-GAN inpainting pipeline (MIT, Picsart AI Research), pinned to a fixed revision
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..')

const models = [
  // depth model
  { repo: 'onnx-community/depth-anything-v2-small', rev: 'main', files: ['config.json', 'preprocessor_config.json', 'onnx/model_fp16.onnx', 'onnx/model_quantized.onnx'] },
  // inpainting for the background layer's hidden areas (~28 MB). Revision pinned so the fill doesn't change underneath us.
  { repo: 'andraniksargsyan/migan', rev: '406830d0fa60666da0071c342ad2fbc8f30c5c64', files: ['migan_pipeline_v2.onnx', 'LICENSE'] },
  // Removing the old door unit ("clean plate", cleanPlate.ts): big-lama, ONNX export by Carve (Apache-2.0), 512x512
  // fixed input, ~208 MB. Revision and file hash pinned.
  { repo: 'Carve/LaMa-ONNX', rev: 'c3c0c9e468934d62e79c329e35d82dd09ff8c444', files: ['lama_fp32.onnx', 'README.md'],
    sha256: { 'lama_fp32.onnx': '1faef5301d78db7dda502fe59966957ec4b79dd64e16f03ed96913c7a4eb68d6' } },
]
for (const { repo, rev, files, sha256 } of models) {
  const modelDir = path.join(root, 'public/models', repo)
  for (const f of files) {
    const dest = path.join(modelDir, f)
    if (fs.existsSync(dest) && fs.statSync(dest).size > 0) continue
    fs.mkdirSync(path.dirname(dest), { recursive: true })
    const url = `https://huggingface.co/${repo}/resolve/${rev}/${f}`
    console.log(`[setup] downloading ${url}`)
    const res = await fetch(url)
    if (!res.ok) throw new Error(`[setup] ${url} -> HTTP ${res.status}`)
    const buf = Buffer.from(await res.arrayBuffer())
    const want = sha256?.[f]
    if (want) {
      const got = (await import('node:crypto')).createHash('sha256').update(buf).digest('hex')
      if (got !== want) throw new Error(`[setup] ${f}: sha256 ${got} != pinned ${want}`)
    }
    fs.writeFileSync(dest, buf)
  }
}
console.log('[setup] ok')
