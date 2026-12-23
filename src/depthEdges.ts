// Sharpened depth for the photo *mesh* only. The depth model blurs a post into the wall behind it over several
// pixels. The mesh then stays connected across that ramp: no single triangle exceeds the cut ratio, and the ramp
// stretches into a sideways smear when the view turns. Here every pixel on a step-like ramp is snapped to the near
// or far side (whichever its photo colour matches; by depth midpoint when the colour can't tell), so the ramp
// becomes a single step that the existing seam cut separates.
// Deterministic, display only. The opening measurement, the lighting and the background layer keep the raw depth.
import { minFilter, maxFilter, boxBlur } from './bgLayer'

type Depth = { data: Float32Array; w: number; h: number; lo: number; hi: number }
export type SharpDepth = {
  data: Float32Array // same grid and units as the depth output; identical to it away from edges
  edge: Uint8Array // 1 where a pixel was snapped (sample these nearest, not bilinear, or the step blurs again)
  edgeShare: number // diagnostic
}

// Thresholds (normalised disparity 0..1), display heuristics
const STEP = 0.05 // local range that counts as a depth edge (the same as bgLayer's edge test)
const STEP_LIKE = 0.7 // range over r must be ≥ this share of the range over 2r: a step, not a long slope
const COLOR_MARGIN = 12 // colour distances (0..255 RGB, summed abs) closer than this can't decide the side

export function sharpenDepth(depth: Depth, photo: HTMLCanvasElement): SharpDepth {
  const { w, h, lo: dlo, hi: dhi } = depth
  const span = dhi - dlo || 1
  const n = w * h
  const dn = new Float32Array(n)
  for (let i = 0; i < n; i++) dn[i] = Math.min(1, Math.max(0, (depth.data[i] - dlo) / span))
  const long = Math.max(w, h)
  const r = Math.max(2, Math.round(0.006 * long)) // 0.010 was tried: marginally cleaner, but snaps 16–26 % of pixels instead of 10–18 %
  const lo = minFilter(dn, w, h, r), hi = maxFilter(dn, w, h, r)
  const lo2 = minFilter(dn, w, h, 2 * r), hi2 = maxFilter(dn, w, h, 2 * r)

  // Photo at the depth grid's size, for the colour test
  const cv = document.createElement('canvas')
  cv.width = w; cv.height = h
  const ctx = cv.getContext('2d', { willReadFrequently: true })!
  ctx.drawImage(photo, 0, 0, w, h)
  const px = ctx.getImageData(0, 0, w, h).data

  // Gradient of a lightly smoothed disparity: points from the far side towards the near side
  const sm = boxBlur(dn, w, h, Math.max(1, r >> 1))
  const at = (x: number, y: number) => sm[Math.min(h - 1, Math.max(0, y)) * w + Math.min(w - 1, Math.max(0, x))]
  const colDist = (k: number, x: number, y: number) => {
    const q = (Math.min(h - 1, Math.max(0, Math.round(y))) * w + Math.min(w - 1, Math.max(0, Math.round(x)))) * 4
    return Math.abs(px[k * 4] - px[q]) + Math.abs(px[k * 4 + 1] - px[q + 1]) + Math.abs(px[k * 4 + 2] - px[q + 2])
  }

  // Side choice per edge pixel: 1 = near, 0 = far
  const edge = new Uint8Array(n)
  const vote = new Float32Array(n)
  let edges = 0
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const k = y * w + x
    const range = hi[k] - lo[k]
    if (range <= STEP || range < STEP_LIKE * (hi2[k] - lo2[k])) continue
    edge[k] = 1; edges++
    let near = dn[k] > (lo[k] + hi[k]) / 2
    const gx = at(x + 1, y) - at(x - 1, y), gy = at(x, y + 1) - at(x, y - 1)
    const g = Math.hypot(gx, gy)
    if (g > 1e-6) {
      const ux = gx / g, uy = gy / g
      const dN = colDist(k, x + ux * r, y + uy * r), dF = colDist(k, x - ux * r, y - uy * r)
      if (Math.abs(dN - dF) > COLOR_MARGIN) near = dN < dF
    }
    vote[k] = near ? 1 : 0
  }
  // Majority over the neighbouring edge pixels, so textured areas (foliage) don't turn into depth salt-and-pepper
  const num = boxBlur(vote, w, h, 1)
  const ef = new Float32Array(n)
  for (let i = 0; i < n; i++) ef[i] = edge[i]
  const den = boxBlur(ef, w, h, 1)

  const data = depth.data.slice()
  for (let k = 0; k < n; k++) {
    if (!edge[k]) continue
    const near = num[k] / den[k] > 0.5
    data[k] = dlo + (near ? hi[k] : lo[k]) * span
  }
  return { data, edge, edgeShare: edges / n }
}
