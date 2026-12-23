// Light the door from the photo itself, so it sits in the scene's light instead of a studio's.
//
// The photo plus its depth is treated as a rough light probe of the doorway:
//  - From points in the opening, rays are marched through the depth field. A ray that hits a surface
//    (porch roof, posts, the recess walls, the steps) receives that surface's photo colour; it is
//    radiance the camera recorded, so it is also roughly what lights the door from there (one bounce,
//    Lambertian assumption). A ray that escapes receives sky (up) or ground (down).
//  - The sky's brightness is the one unknown (photos clip the sky). It is solved for so that the wall
//    around the opening, at a reference albedo, would look as bright as it does in the photo.
//  - Result: one SH9 light probe at the opening centre (colour + direction), a shade map over the
//    door plane (how much light each spot gets relative to the centre), and a reflection environment.
//
// Heuristics with fixed, documented constants (no learned model). Display only: none of this is a measurement.
import * as THREE from 'three'

export type Cam = { f: number; cx: number; cy: number; W: number; H: number }
export type DepthField = { data: Float32Array; w: number; h: number; lo: number; hi: number; zf: number }
export type Pixels = { rgb: Float32Array; w: number; h: number } // linear RGB
export type OpeningGeo = {
  n: THREE.Vector3; c: THREE.Vector3; X: THREE.Vector3; Y: THREE.Vector3
  TL: THREE.Vector3; TR: THREE.Vector3; BR: THREE.Vector3; BL: THREE.Vector3
  widthLocal: number; heightLocal: number
}
type P2 = { x: number; y: number }

// Assumed albedo of the brighter part of the wall around the opening (light-medium siding, render or brick with
// trim). The wall also holds dark accents (lamps, mailboxes, shadow lines under a beam) that the flatness test
// can't reject, so calibration uses upper percentiles of the wall spots, not the median: the sky level from the
// 75th (higher made the sky solve run to its limit), the overall level from the 90th (the 75th still sat in the
// dark band under Quebec's porch beam; the door read ~105/255 beside 212 siding, too dark).
const REF_ALBEDO = 0.5
const SKY_PCT = 0.75
const GAIN_PCT = 0.9
// Floor on the door's light: a reference-albedo surface at the door reads at least this share of the photo's median
// brightness. A door deep in a dark porch (Marshall: dark brick inside the arch) came out near black (~40/255),
// physically "right" but unreadable for showing a product; eye and camera adapt to shade. 1.3 gave ~90/255 there,
// still clearly darker than the sunlit render. Doesn't bind on Quebec.
const SHADE_FLOOR = 1.3
// Sky brightness (photo-linear units) when the wall can't calibrate it: too few usable wall points
const DEFAULT_SKY = 2.5
// Light from behind the opening plane (the house interior): dim
const INTERIOR = 0.012
// Shade-map grid over the door plane, and its extent relative to the opening (x from bottom-mid, y from sill)
export const OCC_GX = 16, OCC_GY = 20
const GRID_X = 0.9, GRID_Y0 = -0.15, GRID_Y1 = 1.3

const srgbToLinear = (c: number) => (c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4))
const lum = (r: number, g: number, b: number) => 0.2126 * r + 0.7152 * g + 0.0722 * b

// Small, slightly blurred, linear copy of the photo for colour lookups
export function photoPixels(canvas: HTMLCanvasElement): Pixels {
  const long = 320
  const w = canvas.width >= canvas.height ? long : Math.round((long * canvas.width) / canvas.height)
  const h = canvas.width >= canvas.height ? Math.round((long * canvas.height) / canvas.width) : long
  const cv = document.createElement('canvas')
  cv.width = w; cv.height = h
  const ctx = cv.getContext('2d', { willReadFrequently: true })!
  ctx.filter = 'blur(1.5px)'
  ctx.drawImage(canvas, 0, 0, w, h)
  const d = ctx.getImageData(0, 0, w, h).data
  const lut = new Float32Array(256).map((_, i) => srgbToLinear(i / 255))
  const rgb = new Float32Array(w * h * 3)
  for (let i = 0; i < w * h; i++) { rgb[i * 3] = lut[d[i * 4]]; rgb[i * 3 + 1] = lut[d[i * 4 + 1]]; rgb[i * 3 + 2] = lut[d[i * 4 + 2]] }
  return { rgb, w, h }
}

function sampleRgb(px: Pixels, u: number, v: number, out: number[]) {
  const x = Math.min(px.w - 1, Math.max(0, Math.round(u * (px.w - 1))))
  const y = Math.min(px.h - 1, Math.max(0, Math.round(v * (px.h - 1))))
  const k = (y * px.w + x) * 3
  out[0] = px.rgb[k]; out[1] = px.rgb[k + 1]; out[2] = px.rgb[k + 2]
  return out
}

function meanRgb(px: Pixels, v0: number, v1: number) {
  const s = [0, 0, 0]
  let n = 0
  for (let y = Math.floor(v0 * (px.h - 1)); y <= Math.floor(v1 * (px.h - 1)); y++) for (let x = 0; x < px.w; x++) {
    const k = (y * px.w + x) * 3
    s[0] += px.rgb[k]; s[1] += px.rgb[k + 1]; s[2] += px.rgb[k + 2]; n++
  }
  return s.map((x) => x / Math.max(1, n))
}

// Colour of the light: mean chroma of the brightest unclipped pixels (white-patch), unit luminance,
// blended halfway to neutral so one coloured object can't tint everything
function lightChroma(px: Pixels) {
  const ls: number[] = []
  for (let i = 0; i < px.w * px.h; i++) ls.push(lum(px.rgb[i * 3], px.rgb[i * 3 + 1], px.rgb[i * 3 + 2]))
  const sorted = ls.slice().sort((a, b) => a - b)
  const t = sorted[Math.floor(sorted.length * 0.95)]
  const s = [0, 0, 0]
  for (let i = 0; i < ls.length; i++) {
    const r = px.rgb[i * 3], g = px.rgb[i * 3 + 1], b = px.rgb[i * 3 + 2]
    if (ls[i] >= t && Math.max(r, g, b) < 0.97) { s[0] += r; s[1] += g; s[2] += b }
  }
  const L = lum(s[0], s[1], s[2])
  if (!(L > 0)) return [1, 1, 1]
  return s.map((x) => 0.5 + 0.5 * (x / L))
}

export type LightEstimate = {
  sh: THREE.SphericalHarmonics3 // radiance at the opening centre, world/house directions
  occ: Uint8Array // OCC_GX × OCC_GY, value/255*2 = light relative to the centre
  sky: number[]; horizon: number[]; ground: number[] // linear radiance, sky already scaled
  skyScale: number; skyFrom: 'wall' | 'default'; wallPoints: number
  gain: number // overall level (1 = none)
  gainFrom: 'wall' | 'floor' // set by the wall calibration, or lifted by the shade floor
  diag: Record<string, number> // calibration internals, for checking only
  centreLum: number // cosine-weighted mean radiance at the centre for the opening's normal (diagnostic)
  ms: number
}

export function estimateLighting(cam: Cam, depth: DepthField, px: Pixels, op: OpeningGeo, corners: P2[]): LightEstimate {
  const t0 = performance.now()
  const { f, cx, cy, W, H } = cam
  const span = depth.hi - depth.lo || 1
  const izf = 1 / depth.zf
  const zAt = (u: number, v: number) => {
    const x = Math.min(depth.w - 1, Math.max(0, u * (depth.w - 1))), y = Math.min(depth.h - 1, Math.max(0, v * (depth.h - 1)))
    const x0 = Math.floor(x), y0 = Math.floor(y), x1 = Math.min(depth.w - 1, x0 + 1), y1 = Math.min(depth.h - 1, y0 + 1)
    const fx = x - x0, fy = y - y0, d = depth.data, w = depth.w
    const disp = (d[y0 * w + x0] * (1 - fx) + d[y0 * w + x1] * fx) * (1 - fy) + (d[y1 * w + x0] * (1 - fx) + d[y1 * w + x1] * fx) * fy
    const dn = Math.min(1, Math.max(0, (disp - depth.lo) / span))
    return 1 / (dn * (1 - izf) + izf)
  }
  const up = op.Y
  const chroma = lightChroma(px)
  const ground = meanRgb(px, 0.88, 1)
  const horizon = meanRgb(px, 0.35, 0.65)

  // Directions: Fibonacci sphere
  const N = 320
  const dirs: THREE.Vector3[] = []
  for (let i = 0; i < N; i++) {
    const y = 1 - (2 * (i + 0.5)) / N, r = Math.sqrt(1 - y * y), phi = i * Math.PI * (3 - Math.sqrt(5))
    dirs.push(new THREE.Vector3(Math.cos(phi) * r, y, Math.sin(phi) * r))
  }

  // For one point: per direction, the bounce radiance (photo colour or ground/horizon) and the sky weight
  const STEPS = 36
  const rgb = [0, 0, 0]
  type Probe = { b: Float32Array; s: Float32Array } // b: rgb per dir, s: sky weight per dir (radiance = b + S·s·chroma)
  function probe(P: THREE.Vector3): Probe {
    const b = new Float32Array(N * 3), s = new Float32Array(N)
    const zP = -P.z
    const tmax = 0.9 * zP
    const startFront = zP <= zAt((f * P.x / zP + cx) / W, (cy - f * P.y / zP) / H) * 1.012
    for (let i = 0; i < N; i++) {
      const d = dirs[i]
      if (d.dot(op.n) < -0.02) { b[i * 3] = b[i * 3 + 1] = b[i * 3 + 2] = INTERIOR; continue } // behind the opening: interior
      let hit = false
      // A hit only counts after the ray has been in front of the surface: a start point just behind the photo's
      // surface (old frame proud of the fitted plane) would otherwise "hit" at once in every direction.
      let wasFront = startFront
      for (let k = 1; k <= STEPS; k++) {
        const t = 0.004 * zP + tmax * Math.pow(k / STEPS, 1.6)
        const qx = P.x + d.x * t, qy = P.y + d.y * t, qz = -(P.z + d.z * t)
        if (qz < 1) break // nearer than anything the depth map holds: escaped toward the camera
        const u = (f * qx / qz + cx) / W, v = (cy - f * qy / qz) / H
        if (u < 0 || u > 1 || v < 0 || v > 1) break // left the photo
        const zs = zAt(u, v)
        if (qz <= zs * 1.012) { wasFront = true; continue }
        if (wasFront && qz < zs * 1.4) { // went behind a surface, within a plausible thickness
          sampleRgb(px, u, v, rgb)
          b[i * 3] = rgb[0]; b[i * 3 + 1] = rgb[1]; b[i * 3 + 2] = rgb[2]
          hit = true
          break
        }
      }
      if (hit) continue
      const e = d.dot(up)
      if (e > 0) {
        const a = THREE.MathUtils.smoothstep(e, 0, 0.35)
        b[i * 3] = horizon[0] * (1 - a); b[i * 3 + 1] = horizon[1] * (1 - a); b[i * 3 + 2] = horizon[2] * (1 - a)
        s[i] = a
      } else {
        const a = THREE.MathUtils.smoothstep(-e, 0, 0.2)
        for (let c = 0; c < 3; c++) b[i * 3 + c] = horizon[c] * (1 - a) + ground[c] * a
      }
    }
    return { b, s }
  }
  // Cosine-weighted mean radiance over the hemisphere of normal n: bounce part and sky part (luminance)
  function hemi(p: Probe, n: THREE.Vector3) {
    let wb = 0, ws = 0, wsum = 0
    const skyL = lum(chroma[0], chroma[1], chroma[2])
    for (let i = 0; i < N; i++) {
      const c = dirs[i].dot(n)
      if (c <= 0) continue
      wb += c * lum(p.b[i * 3], p.b[i * 3 + 1], p.b[i * 3 + 2])
      ws += c * p.s[i] * skyL
      wsum += c
    }
    return { b: wb / wsum, s: ws / wsum }
  }

  const zOf = (p: THREE.Vector3) => -p.z
  const lift = (p: THREE.Vector3) => p.clone().add(op.n.clone().multiplyScalar(0.01 * zOf(p)))

  // 1) Calibrate the sky against the wall around the opening
  const lerp2 = (a: P2, b: P2, t: number): P2 => ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t })
  const [tl, tr, br, bl] = corners
  const at = (s: number, t: number) => lerp2(lerp2(tl, tr, s), lerp2(bl, br, s), t)
  // Candidates: a band around the opening (beside and above it, not below: that's the step/floor), on the wall plane
  const unproj = (q: P2) => new THREE.Vector3((q.x * W - cx) / f, -(q.y * H - cy) / f, -1).multiplyScalar(zAt(q.x, q.y))
  const cands: P2[] = []
  for (let s = -0.7; s <= 1.71; s += 0.07) for (let t = -0.45; t <= 0.951; t += 0.07) {
    if (s > -0.08 && s < 1.08 && t > -0.06) continue // the opening itself (and its frame)
    const q = at(s, t)
    if (q.x < 0.02 || q.x > 0.98 || q.y < 0.02 || q.y > 0.98) continue
    if (Math.abs(op.n.dot(unproj(q).sub(op.c))) > 0.06 * zOf(unproj(q))) continue // not the wall around the door (post, tree, lamp…)
    cands.push(q)
  }
  const MAX_WALL = 40
  const ring = cands.length <= MAX_WALL ? cands : Array.from({ length: MAX_WALL }, (_, i) => cands[Math.floor((i * cands.length) / MAX_WALL)])
  const ratios: number[] = []
  const wall: { L: number; b: number; s: number }[] = []
  for (const q of ring) {
    const P = unproj(q)
    const photo = sampleRgb(px, q.x, q.y, rgb)
    const L = lum(photo[0], photo[1], photo[2])
    const h = hemi(probe(lift(P)), op.n)
    wall.push({ L, b: h.b, s: h.s })
    if (h.s < 0.02) continue // this spot sees no sky: can't calibrate the sky from it
    ratios.push((L / REF_ALBEDO - h.b) / h.s)
  }
  ratios.sort((a, b) => a - b)
  const pct = (a: number[], p: number) => { const s = a.slice().sort((x, y) => x - y); return s[Math.min(s.length - 1, Math.floor(s.length * p))] }
  const median = (a: number[]) => pct(a, 0.5)
  const skyFrom: 'wall' | 'default' = ratios.length >= 4 ? 'wall' : 'default'
  const S = skyFrom === 'wall' ? Math.min(10, Math.max(0.6, pct(ratios, SKY_PCT))) : DEFAULT_SKY
  // Final gain: the brighter wall spots (upper percentile of photo ÷ predicted light) come out at the reference
  // albedo. Absorbs the camera's own tone curve and what the sky solve leaves over. Bounded; 1 without wall data.
  const wallGain = wall.length >= 4
    ? Math.min(4, Math.max(0.25, pct(wall.map((p) => p.L / Math.max(1e-4, p.b + S * p.s)), GAIN_PCT) / REF_ALBEDO))
    : 1
  const sky = chroma.map((x) => x * S)

  // 2) SH9 probe at the opening centre
  const centre = op.TL.clone().add(op.TR).add(op.BR).add(op.BL).multiplyScalar(0.25)
  const pc = probe(lift(centre))
  const sh = new THREE.SphericalHarmonics3()
  const basis = new Array(9).fill(0)
  const col = new THREE.Vector3()
  for (let i = 0; i < N; i++) {
    THREE.SphericalHarmonics3.getBasisAt(dirs[i], basis)
    col.set(pc.b[i * 3] + pc.s[i] * sky[0], pc.b[i * 3 + 1] + pc.s[i] * sky[1], pc.b[i * 3 + 2] + pc.s[i] * sky[2])
    for (let j = 0; j < 9; j++) sh.coefficients[j].addScaledVector(col, (basis[j] * 4 * Math.PI) / N)
  }
  const hc = hemi(pc, op.n)
  const centreRaw = hc.b + S * hc.s
  const photoLums: number[] = []
  for (let i = 0; i < px.w * px.h; i += 7) photoLums.push(lum(px.rgb[i * 3], px.rgb[i * 3 + 1], px.rgb[i * 3 + 2]))
  const floorGain = (SHADE_FLOOR * median(photoLums)) / (REF_ALBEDO * Math.max(1e-4, centreRaw))
  const gainFrom: 'wall' | 'floor' = floorGain > wallGain ? 'floor' : 'wall'
  const gain = Math.min(4, Math.max(wallGain, floorGain))
  sh.scale(gain)
  const centreLum = centreRaw * gain

  // 3) Shade map over the door plane, relative to the centre
  const occ = new Uint8Array(OCC_GX * OCC_GY)
  const bottomMid = op.BL.clone().add(op.BR).multiplyScalar(0.5)
  for (let j = 0; j < OCC_GY; j++) for (let i = 0; i < OCC_GX; i++) {
    const x = (-GRID_X + (2 * GRID_X * i) / (OCC_GX - 1)) * op.widthLocal
    const y = (GRID_Y0 + ((GRID_Y1 - GRID_Y0) * j) / (OCC_GY - 1)) * op.heightLocal
    const P = bottomMid.clone().addScaledVector(op.X, x).addScaledVector(op.Y, y)
    const h = hemi(probe(lift(P)), op.n)
    const r = ((h.b + S * h.s) * gain) / Math.max(1e-4, centreLum)
    occ[j * OCC_GX + i] = Math.round(Math.min(2, Math.max(0, r)) * 127.5)
  }
  const g3 = (a: number[]) => a.map((x) => x * gain)
  return { sh, occ, sky: g3(sky), horizon: g3(horizon), ground: g3(ground), skyScale: S, skyFrom, wallPoints: ratios.length, gain, gainFrom, centreLum,
    diag: { wallSpots: wall.length, wallLum: wall.length ? median(wall.map((p) => p.L)) : 0, wallE: wall.length ? median(wall.map((p) => p.b + S * p.s)) : 0, centreB: hc.b, centreS: hc.s, wallB: wall.length ? median(wall.map((p) => p.b)) : 0, wallSky: wall.length ? median(wall.map((p) => p.s)) : 0 }, ms: performance.now() - t0 }
}

// Opening-local frame of the shade map, in house units: maps a house-space point to (u, v) on the grid
export function occGridFrame(op: OpeningGeo) {
  const bottomMid = op.BL.clone().add(op.BR).multiplyScalar(0.5)
  return { origin: bottomMid, xMin: -GRID_X * op.widthLocal, xMax: GRID_X * op.widthLocal, yMin: GRID_Y0 * op.heightLocal, yMax: GRID_Y1 * op.heightLocal }
}

// ---- Reflection environment: photo where the direction looks into the photo, sky/horizon/ground elsewhere ----
export function buildReflectionEnv(pmrem: THREE.PMREMGenerator, blurTex: THREE.Texture, cam: Cam, est: LightEstimate, up: THREE.Vector3) {
  const v3 = (a: number[]) => new THREE.Vector3(a[0], a[1], a[2])
  const mat = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      uPhoto: { value: blurTex }, uF: { value: cam.f }, uC: { value: new THREE.Vector2(cam.cx, cam.cy) }, uWH: { value: new THREE.Vector2(cam.W, cam.H) }, uGain: { value: est.gain },
      uSky: { value: v3(est.sky) }, uHorizon: { value: v3(est.horizon) }, uGround: { value: v3(est.ground) }, uUp: { value: up.clone() },
    },
    vertexShader: /* glsl */`
      varying vec3 vDir;
      void main() { vDir = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`,
    fragmentShader: /* glsl */`
      uniform sampler2D uPhoto; uniform float uF, uGain; uniform vec2 uC, uWH;
      uniform vec3 uSky, uHorizon, uGround, uUp;
      varying vec3 vDir;
      void main() {
        vec3 d = normalize(vDir);
        float e = dot(d, uUp);
        vec3 col = e > 0.0 ? mix(uHorizon, uSky, smoothstep(0.0, 0.35, e)) : mix(uHorizon, uGround, smoothstep(0.0, 0.2, -e));
        if (d.z < -0.05) { // looking into the scene the camera saw
          vec2 uv = vec2((uF * d.x / -d.z + uC.x) / uWH.x, (uC.y - uF * d.y / -d.z) / uWH.y);
          if (uv.x > 0.0 && uv.x < 1.0 && uv.y > 0.0 && uv.y < 1.0) col = texture2D(uPhoto, vec2(uv.x, 1.0 - uv.y)).rgb * uGain;
        }
        gl_FragColor = vec4(col, 1.0);
      }`,
  })
  const envScene = new THREE.Scene()
  envScene.add(new THREE.Mesh(new THREE.SphereGeometry(10, 64, 32), mat))
  const rt = pmrem.fromScene(envScene, 0.0, 0.1, 100)
  mat.dispose()
  return rt
}

// ---- Door material patch: light-probe diffuse and the environment's reflections, scaled by the shade map ----
export const doorLightUniforms = {
  uOccMap: { value: null as THREE.Texture | null },
  uWorldToOcc: { value: new THREE.Matrix4() },
  uOccOn: { value: 0 },
}
const patched = new WeakSet<THREE.Material>()
export function patchDoorMaterial(m: THREE.Material) {
  if (patched.has(m) || !(m as any).isMeshStandardMaterial) return
  patched.add(m)
  m.onBeforeCompile = (shader) => {
    Object.assign(shader.uniforms, doorLightUniforms)
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vDoorWorld;')
      .replace('#include <project_vertex>', '#include <project_vertex>\nvDoorWorld = (modelMatrix * vec4(transformed, 1.0)).xyz;')
    shader.fragmentShader = shader.fragmentShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vDoorWorld;\nuniform sampler2D uOccMap;\nuniform mat4 uWorldToOcc;\nuniform float uOccOn;')
      .replace('#include <lights_fragment_maps>', `#include <lights_fragment_maps>
        if (uOccOn > 0.5) {
          vec3 og = (uWorldToOcc * vec4(vDoorWorld, 1.0)).xyz; // grid u, v; z = metres behind the opening plane
          float occ = texture2D(uOccMap, clamp(og.xy, 0.0, 1.0)).r * 2.0;
          occ *= mix(1.0, 0.07, smoothstep(0.03, 0.9, og.z)); // deeper into the dark hallway, less light
          iblIrradiance = irradiance * occ; // diffuse from the photo light probe instead of the environment
          irradiance = vec3(0.0);
          radiance *= min(occ, 1.0);
        }`)
  }
  m.customProgramCacheKey = () => 'door-photo-light'
  m.needsUpdate = true
}
