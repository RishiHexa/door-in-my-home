// Background layer for one photo: what is probably behind foreground objects (posts, trees, bins, porch edges).
// Turning the view uncovers areas the photo never saw. Instead of a blurred far plane, a second surface is placed
// at the local *background* depth there, coloured from the surrounding background pixels.
// Deterministic (no generative model): a far-side depth filter plus a push-pull colour fill. Display only.
// The hidden-area mask and the unfilled photo at the working size are returned too, so an optional AI fill
// (inpaint.ts) can replace the colour fill. The depth part (`disp`) is the same either way.

export type BgLayer = {
  disp: Float32Array // background disparity, same grid and units as the depth output (bigger = nearer)
  canvas: HTMLCanvasElement // photo with foreground pixels replaced by filled-in background colour
  fgShare: number // share of pixels treated as foreground (diagnostic)
  hole: Uint8Array // 1 where the colour fill made up the colour (canvas size), before any filling
  photoSmall: HTMLCanvasElement // the photo at the canvas size, unfilled (input for the AI fill)
}

type Depth = { data: Float32Array; w: number; h: number; lo: number; hi: number }

// 1-D running min over a window of radius r (van Herk / Gil-Werman: O(n) whatever r is)
function runMin(get: (i: number) => number, set: (i: number, v: number) => void, n: number, r: number, g: Float32Array, hb: Float32Array) {
  const size = 2 * r + 1
  for (let i = 0; i < n; i++) g[i] = i % size === 0 ? get(i) : Math.min(g[i - 1], get(i))
  for (let i = n - 1; i >= 0; i--) hb[i] = i === n - 1 || (i + 1) % size === 0 ? get(i) : Math.min(hb[i + 1], get(i))
  for (let i = 0; i < n; i++) {
    const a = Math.max(0, i - r), b = Math.min(n - 1, i + r)
    // A full window spans two blocks: suffix-min from a plus prefix-min up to b. A window clamped at the image edge
    // can sit inside one block; then it starts at the block start (left edge) or ends at the array end (right edge).
    if (Math.floor(a / size) !== Math.floor(b / size)) set(i, Math.min(hb[a], g[b]))
    else set(i, a % size === 0 ? g[b] : hb[a])
  }
}
// Separable min filter (farther = smaller disparity) with a square window of radius r
export function minFilter(src: Float32Array, w: number, h: number, r: number) {
  const tmp = new Float32Array(src.length), out = new Float32Array(src.length)
  const g = new Float32Array(Math.max(w, h)), hb = new Float32Array(Math.max(w, h))
  for (let y = 0; y < h; y++) runMin((i) => src[y * w + i], (i, v) => (tmp[y * w + i] = v), w, r, g, hb)
  for (let x = 0; x < w; x++) runMin((i) => tmp[i * w + x], (i, v) => (out[i * w + x] = v), h, r, g, hb)
  return out
}
export function maxFilter(src: Float32Array, w: number, h: number, r: number) {
  const neg = new Float32Array(src.length)
  for (let i = 0; i < src.length; i++) neg[i] = -src[i]
  const m = minFilter(neg, w, h, r)
  for (let i = 0; i < m.length; i++) m[i] = -m[i]
  return m
}

// Separable box blur (running sums), radius r, edges clamped
export function boxBlur(src: Float32Array, w: number, h: number, r: number) {
  const tmp = new Float32Array(src.length), out = new Float32Array(src.length)
  const n = 2 * r + 1
  for (let y = 0; y < h; y++) {
    let s = 0
    for (let k = -r; k <= r; k++) s += src[y * w + Math.min(w - 1, Math.max(0, k))]
    for (let x = 0; x < w; x++) {
      tmp[y * w + x] = s / n
      s += src[y * w + Math.min(w - 1, x + r + 1)] - src[y * w + Math.max(0, x - r)]
    }
  }
  for (let x = 0; x < w; x++) {
    let s = 0
    for (let k = -r; k <= r; k++) s += tmp[Math.min(h - 1, Math.max(0, k)) * w + x]
    for (let y = 0; y < h; y++) {
      out[y * w + x] = s / n
      s += tmp[Math.min(h - 1, y + r + 1) * w + x] - tmp[Math.max(0, y - r) * w + x]
    }
  }
  return out
}

function dilate(mask: Uint8Array, w: number, h: number, r: number) {
  const f = new Float32Array(mask.length)
  for (let i = 0; i < mask.length; i++) f[i] = mask[i] ? 0 : 1
  const m = minFilter(f, w, h, r) // min of "not mask" = dilation of the mask
  const out = new Uint8Array(mask.length)
  for (let i = 0; i < mask.length; i++) out[i] = m[i] === 0 ? 1 : 0
  return out
}

// Push-pull fill: known pixels stay exact; holes take the weighted average of the nearest known neighbourhood,
// coarser the further they are from known pixels.
function pushPull(rgb: Float32Array, known: Uint8Array, w: number, h: number) {
  type Level = { w: number; h: number; c: Float32Array; a: Float32Array }
  const levels: Level[] = []
  let cur: Level = { w, h, c: new Float32Array(w * h * 3), a: new Float32Array(w * h) }
  for (let i = 0; i < w * h; i++) if (known[i]) { cur.a[i] = 1; cur.c.set(rgb.subarray(i * 3, i * 3 + 3), i * 3) }
  levels.push(cur)
  while (cur.w > 1 || cur.h > 1) {
    const nw = Math.max(1, Math.ceil(cur.w / 2)), nh = Math.max(1, Math.ceil(cur.h / 2))
    const nx: Level = { w: nw, h: nh, c: new Float32Array(nw * nh * 3), a: new Float32Array(nw * nh) }
    for (let y = 0; y < nh; y++) for (let x = 0; x < nw; x++) {
      let a = 0, r = 0, g = 0, b = 0
      for (let dy = 0; dy < 2; dy++) for (let dx = 0; dx < 2; dx++) {
        const sx = Math.min(cur.w - 1, x * 2 + dx), sy = Math.min(cur.h - 1, y * 2 + dy), k = sy * cur.w + sx
        const wa = cur.a[k]
        a += wa; r += cur.c[k * 3] * wa; g += cur.c[k * 3 + 1] * wa; b += cur.c[k * 3 + 2] * wa
      }
      const k = y * nw + x
      if (a > 0) { nx.c[k * 3] = r / a; nx.c[k * 3 + 1] = g / a; nx.c[k * 3 + 2] = b / a }
      nx.a[k] = Math.min(1, a)
    }
    levels.push(nx)
    cur = nx
  }
  // Pull: fill each level's gaps from the (already filled) coarser level, bilinear
  for (let l = levels.length - 2; l >= 0; l--) {
    const L = levels[l], C = levels[l + 1]
    for (let y = 0; y < L.h; y++) for (let x = 0; x < L.w; x++) {
      const k = y * L.w + x
      const a = L.a[k]
      if (a >= 1) continue
      const fx = Math.min(C.w - 1, Math.max(0, (x + 0.5) / 2 - 0.5)), fy = Math.min(C.h - 1, Math.max(0, (y + 0.5) / 2 - 0.5))
      const x0 = Math.floor(fx), y0 = Math.floor(fy), x1 = Math.min(C.w - 1, x0 + 1), y1 = Math.min(C.h - 1, y0 + 1)
      const tx = fx - x0, ty = fy - y0
      for (let ch = 0; ch < 3; ch++) {
        const v = (C.c[(y0 * C.w + x0) * 3 + ch] * (1 - tx) + C.c[(y0 * C.w + x1) * 3 + ch] * tx) * (1 - ty) +
          (C.c[(y1 * C.w + x0) * 3 + ch] * (1 - tx) + C.c[(y1 * C.w + x1) * 3 + ch] * tx) * ty
        L.c[k * 3 + ch] = L.c[k * 3 + ch] * a + v * (1 - a)
      }
      L.a[k] = 1
    }
  }
  return levels[0].c
}

// Row-wise background extension. Turning the view uncovers areas sideways, and house fronts are mostly horizontal
// patterns (siding, brick courses, trim), so each hidden run in a row is filled by mirroring the pixels on its
// *farther* side (the background the foreground stands in front of), ping-pong, keeping the texture instead of
// averaging both sides into grey. Runs with no usable side stay unfilled (`known` stays 0) for the push-pull pass.
function fillRows(rgb: Float32Array, known: Uint8Array, disp: Float32Array, w: number, h: number, maxRun: number) {
  for (let y = 0; y < h; y++) {
    const row = y * w
    let x = 0
    while (x < w) {
      if (known[row + x]) { x++; continue }
      const a = x
      while (x < w && !known[row + x]) x++
      const b = x - 1, n = b - a + 1
      if (n > maxRun) continue
      const L = a - 1, R = b + 1
      const useL = L >= 0 && (R >= w || disp[row + L] <= disp[row + R])
      if (!useL && R >= w) continue
      // length of the known stretch on the source side, capped
      let m = 0
      // (same surface only: stop where the depth changes, so a nearer object beside it isn't copied in)
      const d0 = disp[row + (useL ? L : R)]
      if (useL) while (L - m >= 0 && known[row + L - m] && Math.abs(disp[row + L - m] - d0) < 0.03 && m < 64) m++
      else while (R + m < w && known[row + R + m] && Math.abs(disp[row + R + m] - d0) < 0.03 && m < 64) m++
      for (let i = 0; i < n; i++) {
        const k = i % (2 * m), off = k < m ? k : 2 * m - 1 - k
        const src = useL ? L - off : R + off
        const dst = useL ? a + i : b - i
        rgb[(row + dst) * 3] = rgb[(row + src) * 3]
        rgb[(row + dst) * 3 + 1] = rgb[(row + src) * 3 + 1]
        rgb[(row + dst) * 3 + 2] = rgb[(row + src) * 3 + 2]
      }
      for (let i = a; i <= b; i++) known[row + i] = 1
    }
  }
}

export function buildBgLayer(depth: Depth, photo: HTMLCanvasElement): BgLayer {
  const { w, h, lo, hi } = depth
  const span = hi - lo || 1
  const dn = new Float32Array(w * h)
  for (let i = 0; i < dn.length; i++) dn[i] = Math.min(1, Math.max(0, (depth.data[i] - lo) / span))

  const long = Math.max(w, h)
  // Background depth: the farthest surface within ~3.5% of the image, smoothed, never nearer than the photo's own depth
  const r = Math.max(2, Math.round(0.035 * long))
  const far = boxBlur(minFilter(dn, w, h, r), w, h, r)
  // Only foreground *at a depth edge* needs a background behind it: that is what turning the view uncovers.
  // (A plain min filter also flags every slope, like the ground and steps, which then got smeared over.)
  const re = Math.max(1, Math.round(0.004 * long))
  const lo4 = minFilter(dn, w, h, re), hi4 = maxFilter(dn, w, h, re)
  const edge = new Uint8Array(w * h)
  for (let i = 0; i < dn.length; i++) edge[i] = hi4[i] - lo4[i] > 0.05 ? 1 : 0
  const nearEdge = dilate(edge, w, h, Math.round(0.03 * long))
  const fgMask = new Uint8Array(w * h)
  let fgCount = 0
  for (let i = 0; i < dn.length; i++) {
    if (far[i] > dn[i]) far[i] = dn[i]
    if (nearEdge[i] && dn[i] - far[i] > 0.03) { fgMask[i] = 1; fgCount++ }
  }
  // Background disparity. Hidden = the foreground plus the edge ramp itself (the depth model blurs an edge over a
  // few pixels; those in-between depths belong to neither surface). Inside it, the farthest *known* depth nearby,
  // then smoothed among hidden pixels only. (It used to be a blur of the min filter over everything, which pulled
  // the near side's depth back in: the layer itself became a rubber sheet across every edge, the warped windows and
  // curved grey sheets seen when turning.) Elsewhere the photo's own depth, exactly.
  const n = w * h
  const hidden = new Uint8Array(n)
  for (let i = 0; i < n; i++) hidden[i] = fgMask[i] || edge[i] ? 1 : 0
  const src = new Float32Array(n)
  for (let i = 0; i < n; i++) src[i] = hidden[i] ? 2 : dn[i] // 2: never the minimum while a known pixel is in reach
  const farKnown = minFilter(src, w, h, r)
  const fillV = new Float32Array(n), hm = new Float32Array(n)
  for (let i = 0; i < n; i++) if (hidden[i]) { fillV[i] = farKnown[i] < 2 ? farKnown[i] : far[i]; hm[i] = 1 }
  const rs = Math.max(1, Math.round(0.01 * long))
  const num = boxBlur(fillV, w, h, rs), den = boxBlur(hm, w, h, rs)
  const disp = new Float32Array(n)
  for (let i = 0; i < n; i++) {
    const b = hidden[i] ? num[i] / den[i] : dn[i]
    disp[i] = lo + Math.min(b, dn[i]) * span
  }
  // Depth edges are softer than colour edges: grow the foreground so its colour fringe is filled over too
  const fg = dilate(fgMask, w, h, Math.max(1, Math.round(0.008 * Math.max(w, h))))

  // Colour fill at a working size; the layer is only ever seen at oblique views, so 640 px is plenty
  const cw = photo.width >= photo.height ? 640 : Math.round((640 * photo.width) / photo.height)
  const ch = photo.width >= photo.height ? Math.round((640 * photo.height) / photo.width) : 640
  const canvas = document.createElement('canvas')
  canvas.width = cw; canvas.height = ch
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!
  ctx.drawImage(photo, 0, 0, cw, ch)
  const photoSmall = document.createElement('canvas')
  photoSmall.width = cw; photoSmall.height = ch
  photoSmall.getContext('2d', { willReadFrequently: true })!.drawImage(canvas, 0, 0)
  const img = ctx.getImageData(0, 0, cw, ch)
  const rgb = new Float32Array(cw * ch * 3)
  const known = new Uint8Array(cw * ch)
  const dnC = new Float32Array(cw * ch)
  for (let y = 0; y < ch; y++) for (let x = 0; x < cw; x++) {
    const k = y * cw + x
    const dx = Math.min(w - 1, Math.round((x / (cw - 1)) * (w - 1))), dy = Math.min(h - 1, Math.round((y / (ch - 1)) * (h - 1)))
    known[k] = fg[dy * w + dx] ? 0 : 1
    dnC[k] = dn[dy * w + dx]
    rgb[k * 3] = img.data[k * 4]; rgb[k * 3 + 1] = img.data[k * 4 + 1]; rgb[k * 3 + 2] = img.data[k * 4 + 2]
  }
  const hole = new Uint8Array(cw * ch)
  for (let k = 0; k < hole.length; k++) hole[k] = known[k] ? 0 : 1 // fillRows marks what it fills as known
  fillRows(rgb, known, dnC, cw, ch, Math.round(cw * 0.35))
  const filled = pushPull(rgb, known, cw, ch)
  for (let k = 0; k < cw * ch; k++) {
    img.data[k * 4] = filled[k * 3]; img.data[k * 4 + 1] = filled[k * 3 + 1]; img.data[k * 4 + 2] = filled[k * 3 + 2]; img.data[k * 4 + 3] = 255
  }
  ctx.putImageData(img, 0, 0)
  return { disp, canvas, fgShare: fgCount / dn.length, hole, photoSmall }
}
