// "Clean plate": the photo with the old door unit removed and the wall rebuilt, so nothing of the old unit shows
// around a new door of a different size; then the house's own trim, re-cut to fit around the new door.
//
// - Removal: LaMa (big-lama, Apache-2.0, ONNX export by Carve), run in this browser with onnxruntime-web. LaMa
//   continues the surrounding texture and does not invent objects. A generative model (FLUX Fill) was tried first and
//   painted extra sidelites / a different door around the new one (experiments/clean-plate/README.md), so no
//   generative model ever sees or paints near the configured door.
// - Trim: the photo's real trim pixels (leg cross-sections and the header strip), moved and cut to length. Not AI.
// - Things in front of the door (plants, posts, bins) are kept: pixels clearly nearer than the door plane in the
//   depth map are left out of the removal and drawn back on top of the new trim.
// Display only: the rebuilt wall and trim are an illustration. They never feed the opening, the fit, the lighting or
// anything measured; the door itself is always the app's own render, drawn on top.
/// <reference path="../node_modules/onnxruntime-web/types.d.ts" />
import * as ort from 'onnxruntime-web/webgpu'
import { ortSerial } from './ortQueue'
import ortMjsUrl from '../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.mjs?url'
import ortWasmUrl from '../node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded.jsep.wasm?url'

const MODEL_URL = '/models/Carve/LaMa-ONNX/lama_fp32.onnx'
const SIZE = 512 // the export's fixed input size
ort.env.wasm.wasmPaths = { mjs: ortMjsUrl, wasm: ortWasmUrl }

type P2 = { x: number; y: number }
type Rgb = [number, number, number]

let session: Promise<{ s: ort.InferenceSession; device: string }> | null = null
// CPU (wasm) only. On WebGPU, onnxruntime-web 1.22-dev fails a kernel inside LaMa's Fourier units ("[Add]
// /generator/model/model.5/conv1/ffc/convg2g/Add ... Can't perform binary op on the given tensors"), every time.
// Retrying on wasm after releasing the failed WebGPU session sent the next run to the wrong session ("Invalid input
// name: image"), so WebGPU is not tried at all. Session creation goes through the same queue as the runs.
function getSession() {
  if (!session) {
    session = ortSerial(async () => ({ s: await ort.InferenceSession.create(MODEL_URL, { executionProviders: ['wasm'] }), device: 'wasm' }))
    session.catch(() => (session = null))
  }
  return session
}

// ---- Trim detection ----
export type Trim = {
  left: number; right: number; top: number // trim widths in px (top 0 = no header found)
  gapL: number; gapR: number; gapT: number // from the marked edge to where the trim starts
  over: number // header overhang beyond the legs
  profL: Rgb[]; profR: Rgb[] // leg cross-sections, inner edge first
  header: ImageData | null // the old header strip, overhang included
  info: string
}

const px = (d: Uint8ClampedArray, w: number, x: number, y: number): Rgb => {
  const i = (Math.round(y) * w + Math.round(x)) * 4
  return [d[i], d[i + 1], d[i + 2]]
}
const diff = (a: Rgb, b: Rgb) => Math.max(Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1]), Math.abs(a[2] - b[2]))
const median = (a: number[]) => { const s = [...a].sort((p, q) => p - q); return s[Math.floor(s.length / 2)] }

// Walk outward from an edge point; return the longest band of near-uniform colour that starts within a few px of
// the edge and is followed by a clearly different colour (the wall), or null.
function bandAt(get: (d: number) => Rgb | null, maxD: number, minW: number, maxGap: number) {
  let best: { s: number; e: number; c: Rgb } | null = null
  for (let s = 0; s <= maxGap; s++) {
    const c0 = get(s)
    if (!c0) break
    const mean: Rgb = [...c0]
    let n = 1, miss = 0, e = s
    for (let d = s + 1; d < maxD; d++) {
      const c = get(d)
      if (!c) break
      if (diff(c, mean) < 26) {
        for (let k = 0; k < 3; k++) mean[k] = (mean[k] * n + c[k]) / (n + 1)
        n++; miss = 0; e = d
      } else if (++miss > 2) break
    }
    if (e - s + 1 >= minW && (!best || e - s > best.e - best.s)) best = { s, e, c: mean.map(Math.round) as Rgb }
  }
  if (!best) return null
  // The wall after the band must differ clearly from it
  const after: Rgb[] = []
  for (let d = best.e + 3; d <= best.e + 9; d++) { const c = get(d); if (c) after.push(c) }
  if (after.length < 3) return null
  const am = [0, 1, 2].map((k) => after.reduce((s, c) => s + c[k], 0) / after.length) as Rgb
  return diff(am, best.c) > 30 ? best : null
}

export function detectTrim(img: ImageData, q: P2[], fg: Uint8Array): Trim | null {
  const { width: W, height: H, data } = img
  const [tl, tr, br, bl] = q
  const openW = (tr.x - tl.x + br.x - bl.x) / 2, openH = (bl.y - tl.y + br.y - tr.y) / 2
  const maxD = Math.round(openW * 0.25), minW = Math.max(4, Math.round(openW * 0.015))
  // The trim may start a little outside the marked corners (the old frame's own edge, a shadow line): Quebec ~8-11 px
  const maxGap = Math.max(6, Math.round(openW * 0.025))
  const inside = (x: number, y: number) => x >= 0 && y >= 0 && x < W && y < H
  const clean = (x: number, y: number) => inside(x, y) && !fg[Math.round(y) * W + Math.round(x)]
  const side = (dir: -1 | 1) => {
    const ss: number[] = [], es: number[] = [], rows: number[] = []
    const N = 24
    for (let k = 0; k < N; k++) {
      const t = 0.12 + (0.45 * k) / (N - 1) // upper half: plants and bins sit low
      const a = dir < 0 ? tl : tr, b = dir < 0 ? bl : br
      const y = a.y + (b.y - a.y) * t, x0 = a.x + (b.x - a.x) * t
      const band = bandAt((d) => (clean(x0 + dir * d, y) ? px(data, W, x0 + dir * d, y) : null), maxD, minW, maxGap)
      if (band) { ss.push(band.s); es.push(band.e); rows.push(y) }
    }
    if (ss.length < N * 0.6) return null
    const s = median(ss), e = median(es)
    const agree = es.filter((v) => Math.abs(v - e) <= Math.max(3, 0.15 * e)).length
    if (agree < N * 0.5) return null
    // Leg cross-section: per offset, the median colour over the rows that agreed
    const prof: Rgb[] = []
    for (let d = s; d <= e; d++) {
      const cs: Rgb[] = []
      for (let k = 0; k < rows.length; k++) {
        if (Math.abs(es[k] - e) > Math.max(3, 0.15 * e)) continue
        const t = (rows[k] - (dir < 0 ? tl.y : tr.y)) / ((dir < 0 ? bl.y - tl.y : br.y - tr.y) || 1)
        const x0 = dir < 0 ? tl.x + (bl.x - tl.x) * t : tr.x + (br.x - tr.x) * t
        cs.push(px(data, W, x0 + dir * d, rows[k]))
      }
      prof.push([0, 1, 2].map((c) => median(cs.map((v) => v[c]))) as Rgb)
    }
    return { gap: s, width: e - s + 1, prof }
  }
  const L = side(-1), R = side(1)
  if (!L || !R) return null
  if (Math.max(L.width, R.width) / Math.min(L.width, R.width) > 1.6) return null
  // Header: walk up from the top edge over the middle of the opening
  const tops: { s: number; e: number }[] = []
  const N = 24
  for (let k = 0; k < N; k++) {
    const t = 0.15 + (0.7 * k) / (N - 1)
    const x = tl.x + (tr.x - tl.x) * t, y0 = tl.y + (tr.y - tl.y) * t
    const band = bandAt((d) => (clean(x, y0 - d) ? px(data, W, x, y0 - d) : null), Math.round(openH * 0.2), minW, maxGap)
    if (band) tops.push(band)
  }
  let top = 0, gapT = 0, header: ImageData | null = null
  const over = Math.round(0.25 * (L.width + R.width) / 2)
  if (tops.length >= N * 0.6) {
    gapT = median(tops.map((b) => b.s)); top = median(tops.map((b) => b.e)) - gapT + 1
    // The strip from the left leg's outer edge to the right one's, plus overhang
    const x0 = Math.max(0, Math.round(Math.min(tl.x, bl.x) - L.gap - L.width - over))
    const x1 = Math.min(W, Math.round(Math.max(tr.x, br.x) + R.gap + R.width + over))
    const y1 = Math.round((tl.y + tr.y) / 2 - gapT), y0 = Math.max(0, y1 - top)
    if (x1 > x0 && y1 > y0) {
      const cv = document.createElement('canvas'); cv.width = W; cv.height = H
      const ctx = cv.getContext('2d')!; ctx.putImageData(img, 0, 0)
      header = ctx.getImageData(x0, y0, x1 - x0, y1 - y0)
    }
  }
  return {
    left: L.width, right: R.width, top, gapL: L.gap, gapR: R.gap, gapT, over: header ? over : 0,
    profL: L.prof, profR: R.prof, header,
    info: `trim found: sides ${L.width} / ${R.width} px${top ? `, header ${top} px` : ', no header'}`,
  }
}

// ---- Removal ----
export type Plate = {
  wall: HTMLCanvasElement // the photo with the old unit removed (photo pixels outside the removed area)
  fgLayer: HTMLCanvasElement // the photo's foreground pixels inside the removed area (transparent elsewhere)
  trim: Trim | null
  removedShare: number; fgShare: number
  device: string; ms: number
}

// `dn(u, v)`: normalised disparity at photo coords (0..1, bigger = nearer), from the raw depth.
// `q`: the 4 marked corners in px (TL, TR, BR, BL).
export function analyse(photo: HTMLCanvasElement, q: P2[], dn: (u: number, v: number) => number) {
  const W = photo.width, H = photo.height
  const ctx = photo.getContext('2d', { willReadFrequently: true })!
  const img = ctx.getImageData(0, 0, W, H)
  const [tl, tr, br, bl] = q
  const openW = (tr.x - tl.x + br.x - bl.x) / 2, openH = (bl.y - tl.y + br.y - tr.y) / 2

  // Foreground near the opening: clearly nearer than the door plane (median depth over the marked quad)
  const bx0 = Math.max(0, Math.floor(Math.min(tl.x, bl.x) - openW * 0.4)), bx1 = Math.min(W, Math.ceil(Math.max(tr.x, br.x) + openW * 0.4))
  const by0 = Math.max(0, Math.floor(Math.min(tl.y, tr.y) - openH * 0.25)), by1 = Math.min(H, Math.ceil(Math.max(bl.y, br.y) + openH * 0.05))
  const ref: number[] = []
  for (let k = 0; k < 400; k++) {
    const s = (k % 20 + 0.5) / 20, t = (Math.floor(k / 20) + 0.5) / 20
    const x = tl.x + (tr.x - tl.x) * s + (bl.x - tl.x) * t, y = tl.y + (bl.y - tl.y) * t + (tr.y - tl.y) * s
    ref.push(dn(x / W, y / H))
  }
  const dRef = median(ref)
  const fg0 = new Uint8Array(W * H)
  for (let y = by0; y < by1; y++) for (let x = bx0; x < bx1; x++) if (dn(x / W, y / H) > dRef + 0.06) fg0[y * W + x] = 1
  const fg = dilate(fg0, W, H, 3, bx0, by0, bx1, by1)

  const trim = detectTrim(img, q, fg)
  return { img, fg, trim }
}

export async function buildPlate(photo: HTMLCanvasElement, q: P2[], dn: (u: number, v: number) => number): Promise<Plate> {
  const W = photo.width, H = photo.height
  const { img, fg, trim } = analyse(photo, q, dn)
  const [tl, tr, br, bl] = q
  const openW = (tr.x - tl.x + br.x - bl.x) / 2, openH = (bl.y - tl.y + br.y - tr.y) / 2

  // Area to remove: the old unit plus its trim, and the sill below. Without a trim found, a margin that also takes
  // the old frame's own edge and an arched head just above the marked corners (Marshall: ~7% of the height)
  const padL = trim ? trim.gapL + trim.left + 3 : openW * 0.06
  const padR = trim ? trim.gapR + trim.right + 3 : openW * 0.06
  const padT = trim && trim.top ? trim.gapT + trim.top + 3 : openH * (trim ? 0.015 : 0.09)
  const padB = openH * 0.012
  const poly = [
    { x: tl.x - padL, y: tl.y - padT }, { x: tr.x + padR, y: tr.y - padT },
    { x: br.x + padR, y: br.y + padB }, { x: bl.x - padL, y: bl.y + padB },
  ]
  const mcv = document.createElement('canvas'); mcv.width = W; mcv.height = H
  const mctx = mcv.getContext('2d', { willReadFrequently: true })!
  mctx.fillStyle = '#fff'
  mctx.beginPath(); poly.forEach((p, i) => (i ? mctx.lineTo(p.x, p.y) : mctx.moveTo(p.x, p.y))); mctx.closePath(); mctx.fill()
  if (trim && trim.top) { // the header's overhang
    const y1 = (tl.y + tr.y) / 2 - trim.gapT + 2, y0 = y1 - trim.top - 4
    mctx.fillRect(tl.x - padL - trim.over - 2, y0, tr.x - tl.x + padL + padR + 2 * trim.over + 4, y1 - y0)
  }
  const md = mctx.getImageData(0, 0, W, H).data
  const hole = new Uint8Array(W * H)
  let removed = 0, kept = 0
  for (let i = 0; i < W * H; i++) if (md[i * 4] > 127) { if (fg[i]) kept++; else { hole[i] = 1; removed++ } }

  // LaMa on a crop around the hole (with context), scaled to the model's 512 x 512
  let hx0 = W, hy0 = H, hx1 = 0, hy1 = 0
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (hole[y * W + x]) { if (x < hx0) hx0 = x; if (x > hx1) hx1 = x; if (y < hy0) hy0 = y; if (y > hy1) hy1 = y }
  const cw = hx1 - hx0 + 1, ch = hy1 - hy0 + 1
  const cx0 = Math.max(0, Math.round(hx0 - Math.max(48, cw * 0.35))), cy0 = Math.max(0, Math.round(hy0 - Math.max(48, ch * 0.2)))
  const cx1 = Math.min(W, Math.round(hx1 + Math.max(48, cw * 0.35))), cy1 = Math.min(H, Math.round(hy1 + Math.max(48, ch * 0.2)))
  const CW = cx1 - cx0, CH = cy1 - cy0
  const inCv = document.createElement('canvas'); inCv.width = SIZE; inCv.height = SIZE
  const ictx = inCv.getContext('2d', { willReadFrequently: true })!
  ictx.drawImage(photo, cx0, cy0, CW, CH, 0, 0, SIZE, SIZE)
  const inImg = ictx.getImageData(0, 0, SIZE, SIZE).data
  const n = SIZE * SIZE
  const image = new Float32Array(3 * n), mask = new Float32Array(n)
  for (let j = 0; j < SIZE; j++) for (let i = 0; i < SIZE; i++) {
    const k = j * SIZE + i
    image[k] = inImg[k * 4] / 255; image[n + k] = inImg[k * 4 + 1] / 255; image[2 * n + k] = inImg[k * 4 + 2] / 255
    // Any hole pixel under this model pixel makes it a hole (so no old-unit colour survives the downscale)
    const x0 = Math.floor(cx0 + (i * CW) / SIZE), x1 = Math.ceil(cx0 + ((i + 1) * CW) / SIZE)
    const y0 = Math.floor(cy0 + (j * CH) / SIZE), y1 = Math.ceil(cy0 + ((j + 1) * CH) / SIZE)
    let h = 0
    for (let y = y0; y < y1 && !h; y++) for (let x = x0; x < x1; x++) if (hole[y * W + x]) { h = 1; break }
    mask[k] = h
  }
  const { s, device } = await getSession()
  const feeds = { [s.inputNames[0]]: new ort.Tensor('float32', image, [1, 3, SIZE, SIZE]), [s.inputNames[1]]: new ort.Tensor('float32', mask, [1, 1, SIZE, SIZE]) }
  let t0 = 0
  const out = await ortSerial(() => (t0 = performance.now(), s.run(feeds)))
  const ms = performance.now() - t0
  const r = out[s.outputNames[0]]
  const rd = r.data as Float32Array
  let mx = 0
  for (let i = 0; i < rd.length; i += 97) mx = Math.max(mx, rd[i])
  const scale = mx <= 1.5 ? 255 : 1 // the export returns 0..255; be safe if it is 0..1
  const outCv = document.createElement('canvas'); outCv.width = SIZE; outCv.height = SIZE
  const octx = outCv.getContext('2d')!
  const oImg = octx.createImageData(SIZE, SIZE)
  for (let k = 0; k < n; k++) {
    oImg.data[k * 4] = rd[k] * scale; oImg.data[k * 4 + 1] = rd[n + k] * scale; oImg.data[k * 4 + 2] = rd[2 * n + k] * scale; oImg.data[k * 4 + 3] = 255
  }
  octx.putImageData(oImg, 0, 0)
  r.dispose?.()

  // Back into the photo, inside the hole only (feathered 2 px outward); photo pixels everywhere else
  const upCv = document.createElement('canvas'); upCv.width = CW; upCv.height = CH
  const uctx = upCv.getContext('2d', { willReadFrequently: true })!
  uctx.imageSmoothingQuality = 'high'
  uctx.drawImage(outCv, 0, 0, SIZE, SIZE, 0, 0, CW, CH)
  const up = uctx.getImageData(0, 0, CW, CH).data
  const soft = feather(hole, W, H, cx0, cy0, cx1, cy1)
  const wall = document.createElement('canvas'); wall.width = W; wall.height = H
  const wctx = wall.getContext('2d', { willReadFrequently: true })!
  const wimg = wctx.createImageData(W, H)
  wimg.data.set(img.data)
  for (let y = cy0; y < cy1; y++) for (let x = cx0; x < cx1; x++) {
    const a = soft[y * W + x]
    if (!a) continue
    const i = (y * W + x) * 4, u = ((y - cy0) * CW + (x - cx0)) * 4
    for (let c = 0; c < 3; c++) wimg.data[i + c] = img.data[i + c] * (1 - a) + up[u + c] * a
  }
  wctx.putImageData(wimg, 0, 0)

  // Foreground inside the removed area, to draw back over the new trim
  const fgLayer = document.createElement('canvas'); fgLayer.width = W; fgLayer.height = H
  const fctx = fgLayer.getContext('2d')!
  const fimg = fctx.createImageData(W, H)
  for (let i = 0; i < W * H; i++) if (fg[i] && md[i * 4] > 127) {
    fimg.data[i * 4] = img.data[i * 4]; fimg.data[i * 4 + 1] = img.data[i * 4 + 1]; fimg.data[i * 4 + 2] = img.data[i * 4 + 2]; fimg.data[i * 4 + 3] = 255
  }
  fctx.putImageData(fimg, 0, 0)
  return { wall, fgLayer, trim, removedShare: removed / (W * H), fgShare: kept / Math.max(1, kept + removed), device, ms }
}

function dilate(m: Uint8Array, W: number, H: number, r: number, x0: number, y0: number, x1: number, y1: number) {
  const out = new Uint8Array(W * H)
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
    if (!m[y * W + x]) continue
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
      const xx = x + dx, yy = y + dy
      if (xx >= 0 && yy >= 0 && xx < W && yy < H) out[yy * W + xx] = 1
    }
  }
  return out
}
// 1 inside the hole, fading to 0 over 2 px outside it
function feather(hole: Uint8Array, W: number, H: number, x0: number, y0: number, x1: number, y1: number) {
  const a = new Float32Array(W * H)
  for (let y = y0; y < y1; y++) for (let x = x0; x < x1; x++) {
    if (hole[y * W + x]) { a[y * W + x] = 1; continue }
    let best = 9
    for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) {
      const xx = x + dx, yy = y + dy
      if (xx >= 0 && yy >= 0 && xx < W && yy < H && hole[yy * W + xx]) best = Math.min(best, Math.hypot(dx, dy))
    }
    if (best < 3) a[y * W + x] = 1 - best / 3
  }
  return a
}

// ---- Trim around the new door ----
// `nq`: the new door's front-face quad in px (TL, TR, BR, BL). Draws onto `out` (same size as the photo).
export function composeTrim(out: HTMLCanvasElement, plate: Plate, nq: P2[], showTrim: boolean) {
  const ctx = out.getContext('2d')!
  ctx.drawImage(plate.wall, 0, 0)
  const t = plate.trim
  if (showTrim && t) {
    const [tl, tr, br, bl] = nq
    const L = (tl.x + bl.x) / 2, R = (tr.x + br.x) / 2, T = (tl.y + tr.y) / 2, B = (bl.y + br.y) / 2
    const legTop = t.top ? T - t.gapT - t.top : T - t.gapT
    const legBot = B + Math.max(2, (B - T) * 0.012)
    const leg = (prof: Rgb[], xInner: number, dir: -1 | 1) => {
      const w = prof.length, h = Math.max(1, Math.round(legBot - legTop))
      const im = ctx.createImageData(w, h)
      let seed = 12345
      for (let y = 0; y < h; y++) for (let i = 0; i < w; i++) {
        const c = prof[dir < 0 ? w - 1 - i : i] // left leg: outer edge first in image order
        seed = (seed * 1103515245 + 12345) & 0x7fffffff
        const g = ((seed >> 8) % 5) - 2 // fine grain like the photo's
        const k = (y * w + i) * 4
        im.data[k] = c[0] + g; im.data[k + 1] = c[1] + g; im.data[k + 2] = c[2] + g; im.data[k + 3] = 255
      }
      ctx.putImageData(im, Math.round(dir < 0 ? xInner - w : xInner), Math.round(legTop))
    }
    leg(t.profL, L - t.gapL, -1)
    leg(t.profR, R + t.gapR, 1)
    if (t.top && t.header) {
      const hd = t.header
      const src = document.createElement('canvas'); src.width = hd.width; src.height = hd.height
      src.getContext('2d')!.putImageData(hd, 0, 0)
      const x0 = L - t.gapL - t.profL.length - t.over, x1 = R + t.gapR + t.profR.length + t.over
      const w = x1 - x0, y0 = T - t.gapT - t.top
      // End pieces as they are; the middle stretched or squeezed to the new width
      const P = Math.min(Math.floor(hd.width / 2) - 1, Math.round(Math.max(t.profL.length, t.profR.length) * 2), Math.floor(w / 2))
      ctx.drawImage(src, 0, 0, P, hd.height, x0, y0, P, t.top)
      ctx.drawImage(src, hd.width - P, 0, P, hd.height, x1 - P, y0, P, t.top)
      ctx.drawImage(src, P, 0, hd.width - 2 * P, hd.height, x0 + P, y0, w - 2 * P, t.top)
    }
  }
  ctx.drawImage(plate.fgLayer, 0, 0) // plants, posts and bins stay in front
}
