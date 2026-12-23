// AI fill for the background layer's hidden areas: MI-GAN (Picsart AI Research, MIT), run in this browser with
// onnxruntime-web. The model's ONNX "pipeline" export takes the full image plus a mask and returns the full image.
// Display only: the generated pixels are a guess at what is behind posts, trees and porch edges. They never feed
// the opening, the fit, the lighting or anything measured.
// (the package's exports map has no "types" entry, so its ambient declarations are referenced directly)
/// <reference path="../node_modules/onnxruntime-web/types.d.ts" />
import * as ort from 'onnxruntime-web/webgpu'
import { ortSerial } from './ortQueue'
// Same onnxruntime build as transformers.js ships (identical files); served by Vite from node_modules
import ortMjsUrl from '../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.mjs?url'
import ortWasmUrl from '../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.wasm?url'

const MODEL_URL = '/models/andraniksargsyan/migan/migan_pipeline_v2.onnx'
ort.env.wasm.wasmPaths = { mjs: ortMjsUrl, wasm: ortWasmUrl }

let session: Promise<{ s: ort.InferenceSession; device: string }> | null = null
function getSession() {
  if (!session) {
    session = (async () => {
      const tries = (navigator as any).gpu ? ['webgpu', 'wasm'] : ['wasm']
      for (const ep of tries) {
        try {
          // Created through the run queue too: two sessions initialising onnxruntime at once fail ("multiple calls to
          // 'initWasm()'"), seen when the old-door removal's session started alongside this one
          return { s: await ortSerial(() => ort.InferenceSession.create(MODEL_URL, { executionProviders: [ep] })), device: ep }
        } catch (e) { console.warn('inpaint session failed on', ep, e) }
      }
      throw new Error('No inpainting backend')
    })()
    session.catch(() => (session = null)) // allow a retry on the next photo
  }
  return session
}

export type InpaintResult = { canvas: HTMLCanvasElement; device: string; ms: number }

// `image` is the photo at the working size; `hole[k]` = 1 where the colour must be generated.
// Known pixels are copied back exactly afterwards, so only the hidden areas ever differ from the photo.
export async function inpaint(image: HTMLCanvasElement, hole: Uint8Array): Promise<InpaintResult> {
  const { s, device } = await getSession()
  const w = image.width, h = image.height, n = w * h
  if (hole.length !== n) throw new Error(`inpaint: mask ${hole.length} != ${w}x${h}`)
  const ctx = image.getContext('2d', { willReadFrequently: true })!
  const src = ctx.getImageData(0, 0, w, h)
  const chw = new Uint8Array(3 * n)
  const mask = new Uint8Array(n)
  for (let i = 0; i < n; i++) {
    chw[i] = src.data[i * 4]; chw[n + i] = src.data[i * 4 + 1]; chw[2 * n + i] = src.data[i * 4 + 2]
    mask[i] = hole[i] ? 0 : 255 // MI-GAN pipeline: 255 = keep, 0 = fill (checked on a test image)
  }
  let t0 = 0 // timed from the start of this run, not from the wait for an earlier one
  const out = await ortSerial(() => (t0 = performance.now(), s.run({ image: new ort.Tensor('uint8', chw, [1, 3, h, w]), mask: new ort.Tensor('uint8', mask, [1, 1, h, w]) })))
  const r = out.result
  const ms = performance.now() - t0
  if (r.dims[2] !== h || r.dims[3] !== w) throw new Error(`inpaint: output ${r.dims.join('x')} != ${w}x${h}`)
  const rd = r.data as Uint8Array
  const canvas = document.createElement('canvas')
  canvas.width = w; canvas.height = h
  const octx = canvas.getContext('2d')!
  const img = octx.createImageData(w, h)
  for (let i = 0; i < n; i++) {
    const gen = hole[i] === 1
    img.data[i * 4] = gen ? rd[i] : src.data[i * 4]
    img.data[i * 4 + 1] = gen ? rd[n + i] : src.data[i * 4 + 1]
    img.data[i * 4 + 2] = gen ? rd[2 * n + i] : src.data[i * 4 + 2]
    img.data[i * 4 + 3] = 255
  }
  octx.putImageData(img, 0, 0)
  r.dispose?.()
  return { canvas, device, ms }
}
