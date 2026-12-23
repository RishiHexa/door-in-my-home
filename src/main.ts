// Prototype: "Door in my home" — one photo -> monocular depth -> 3D photo scene -> a door GLB in the opening,
// which can be swapped, moved, sized and opened. Display only: nothing here is saved or feeds dimensions/pricing/BOM.
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js'
import { pipeline, env, RawImage } from '@huggingface/transformers'
// onnxruntime's loader + wasm, served by Vite from the installed package (files in public/ can't be imported)
import ortMjsUrl from '../node_modules/@huggingface/transformers/dist/ort-wasm-simd-threaded.jsep.mjs?url'
import ortWasmUrl from '../node_modules/@huggingface/transformers/dist/ort-wasm-simd-threaded.jsep.wasm?url'
import { readLens, lensFromExif, type LensInfo } from './exif'
import { buildBgLayer, minFilter, type BgLayer } from './bgLayer'
import { inpaint } from './inpaint'
import { ortSerial } from './ortQueue'
import { analyse, buildPlate, composeTrim, type Plate } from './cleanPlate'
import { sharpenDepth, type SharpDepth } from './depthEdges'
import {
  photoPixels, estimateLighting, occGridFrame, buildReflectionEnv, patchDoorMaterial, doorLightUniforms,
  OCC_GX, OCC_GY, type LightEstimate, type Pixels,
} from './photoLight'

const IN = 0.0254
const RECESS_IN = 40 // how far the opening is hollowed out behind the door, so an inward-swinging leaf has room

type P2 = { x: number; y: number } // normalized photo coords 0..1, y down
type Sample = { id: string; label: string; url: string; corners: P2[]; credit: string }
const SAMPLES: Sample[] = [
  {
    id: 'quebec', label: 'Porch, sidelites', url: '/samples/quebec.jpg', credit: 'Wikimedia Commons, CC0',
    corners: [{ x: 0.2578, y: 0.127 }, { x: 0.7302, y: 0.127 }, { x: 0.7302, y: 0.6108 }, { x: 0.2578, y: 0.6108 }],
  },
  {
    id: 'marshall', label: 'Arched porch', url: '/samples/marshall.jpg', credit: 'Wikimedia Commons, CC0',
    corners: [{ x: 0.402, y: 0.452 }, { x: 0.547, y: 0.452 }, { x: 0.547, y: 0.7213 }, { x: 0.402, y: 0.7213 }],
  },
]

type DoorModel = { id: string; label: string; url: string }
const MODELS: DoorModel[] = [
  { id: 'starter', label: 'Door + sidelite + transom (starter)', url: '/doors/starter-door-sidelite-transom.glb' },
  { id: 'sample', label: 'Single door, 2 lites (sampleGrid)', url: '/doors/sample-door.glb' },
]

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T
const ui = {
  samples: $('samples'), file: $<HTMLInputElement>('file'), photoStatus: $('photoStatus'),
  depthStatus: $('depthStatus'),
  model: $<HTMLSelectElement>('model'), glbFile: $<HTMLInputElement>('glbFile'), modelInfo: $('modelInfo'),
  editCorners: $<HTMLButtonElement>('editCorners'), clearCorners: $<HTMLButtonElement>('clearCorners'),
  placeDoor: $<HTMLButtonElement>('placeDoor'), cornerStatus: $('cornerStatus'),
  toggleOpen: $<HTMLButtonElement>('toggleOpen'), fitDoor: $<HTMLButtonElement>('fitDoor'),
  posX: $<HTMLInputElement>('posX'), posY: $<HTMLInputElement>('posY'), setback: $<HTMLInputElement>('setback'),
  turn: $<HTMLInputElement>('turn'), size: $<HTMLInputElement>('size'),
  doorInfo: $('doorInfo'), showDoor: $<HTMLInputElement>('showDoor'), sway: $<HTMLInputElement>('sway'),
  depthView: $<HTMLInputElement>('depthView'), cutEdges: $<HTMLInputElement>('cutEdges'),
  fill: $<HTMLSelectElement>('fill'), fillStatus: $('fillStatus'), sharpen: $<HTMLInputElement>('sharpen'),
  contactShadow: $<HTMLInputElement>('contactShadow'), lensInfo: $('lensInfo'),
  photoLight: $<HTMLInputElement>('photoLight'), lightInfo: $('lightInfo'),
  sun: $<HTMLInputElement>('sun'), sunControls: $('sunControls'),
  sunAz: $<HTMLInputElement>('sunAz'), sunEl: $<HTMLInputElement>('sunEl'), sunStrength: $<HTMLInputElement>('sunStrength'),
  depthRange: $<HTMLInputElement>('depthRange'), lens: $<HTMLInputElement>('lens'), exposure: $<HTMLInputElement>('exposure'),
  main: $('main'), stage: $('stage'), gl: $<HTMLCanvasElement>('gl'), overlay: $<HTMLCanvasElement>('overlay'),
  cleanPlate: $<HTMLInputElement>('cleanPlate'), trim: $<HTMLInputElement>('trim'), plateStatus: $('plateStatus'),
  interior: $<HTMLSelectElement>('interior'), interiorStatus: $('interiorStatus'),
  hint: $('hint'), busy: $('busy'), viewbar: $('viewbar'), viewOpen: $<HTMLButtonElement>('viewOpen'),
}

// ---- State ----
const state = {
  photo: null as null | { canvas: HTMLCanvasElement; w: number; h: number; texture: THREE.Texture; blur: THREE.Texture },
  depth: null as null | { data: Float32Array; w: number; h: number; lo: number; hi: number },
  // texture: the deterministic fill; ai: the MI-GAN fill once it has run (null while running or if it failed)
  bg: null as null | { layer: BgLayer; texture: THREE.Texture; ai: null | { texture: THREE.Texture; device: string; ms: number }; aiError: string | null },
  sharp: null as null | SharpDepth, // depth with snapped edges, for the photo mesh only (depthEdges.ts)
  pixels: null as null | Pixels, // small linear copy of the photo, for the lighting estimate
  lens: null as null | LensInfo,
  light: null as null | LightEstimate,
  // Clean plate (cleanPlate.ts) for the current photo + corners: the wall without the old unit, trim recomposed per pose
  plate: null as null | { key: string; plate: Plate | null; error: string | null; canvas: HTMLCanvasElement | null; texture: THREE.CanvasTexture | null },
  photoSeq: 0,
  corners: [] as P2[],
  editing: false,
  placed: false,
  photoAspect: 4 / 5,
}
// User placement on top of the fit, in the door's own frame (inches / degrees / percent)
const pose = { x: 0, y: 0, setback: 0, turn: 0, size: 100 }

// ---- Three setup ----
const renderer = new THREE.WebGLRenderer({ canvas: ui.gl, antialias: true, preserveDrawingBuffer: true })
renderer.setPixelRatio(Math.min(devicePixelRatio, 2))
renderer.outputColorSpace = THREE.SRGBColorSpace
renderer.toneMapping = THREE.NeutralToneMapping
const scene = new THREE.Scene()
scene.background = new THREE.Color('#202225')
renderer.shadowMap.enabled = true
renderer.shadowMap.type = THREE.PCFSoftShadowMap
const pmrem = new THREE.PMREMGenerator(renderer)
// Two lighting set-ups. "Studio" is the original one (fixed room environment, key + hemisphere light, brightness
// guessed from the photo); "photo" lights the door from the photo itself (see photoLight.ts).
const studioEnv = pmrem.fromScene(new RoomEnvironment(), 0.04).texture
let photoEnv: THREE.WebGLRenderTarget | null = null
scene.environment = studioEnv
;(scene as any).environmentIntensity = 0.9
const key = new THREE.DirectionalLight('#fff6ea', 1.6)
key.position.set(-2, 3, 4)
const hemi = new THREE.HemisphereLight('#dfe8f5', '#6b6256', 0.6)
scene.add(key, key.target, hemi)
const probe = new THREE.LightProbe(undefined, 0)
scene.add(probe)
// Optional sun (photo lighting only): casts shadows from the depth surface (porch roof, posts, the recess) onto the door
const sun = new THREE.DirectionalLight('#ffffff', 0)
sun.castShadow = true
sun.shadow.mapSize.set(2048, 2048)
sun.shadow.bias = -0.0004
sun.shadow.normalBias = 0.02
sun.shadow.radius = 4
sun.visible = false
scene.add(sun, sun.target)

const camera = new THREE.PerspectiveCamera(50, 1, 0.05, 1000)
const controls = new OrbitControls(camera, ui.gl)
controls.enableDamping = true
controls.enablePan = false
controls.enabled = false

const houseGroup = new THREE.Group() // camera-space house; scaled by k (house units -> metres) when the door is fitted
scene.add(houseGroup)
const doorGroup = new THREE.Group() // frame of the marked opening: origin bottom-centre, x along sill, y up, z to camera
doorGroup.matrixAutoUpdate = false
doorGroup.visible = false
scene.add(doorGroup)
const poseGroup = new THREE.Group() // user offsets / turn / size
doorGroup.add(poseGroup)

let houseMesh: THREE.Mesh | null = null
let backPlane: THREE.Mesh | null = null
let bgMesh: THREE.Mesh | null = null
const photoMat = new THREE.MeshBasicMaterial({ toneMapped: false, vertexColors: true })
const depthMat = new THREE.MeshBasicMaterial({ vertexColors: true, toneMapped: false })
// Back of the hollow behind the new door: reads as an unlit hallway, not as the old door
const interiorMat = new THREE.MeshBasicMaterial({ color: '#17140f', toneMapped: false })
// Triangles across a depth jump ("seams"). From the photo's own viewpoint they are exactly the photo, so they stay
// opaque there; as the view turns they would stretch into rubber sheets, so they fade out and the background layer
// shows instead (opacity set per frame in the render loop).
const seamMat = new THREE.MeshBasicMaterial({ toneMapped: false, vertexColors: true, transparent: true, depthWrite: false })
const bgMat = new THREE.MeshBasicMaterial({ toneMapped: false })
// Projective texturing for the photo surface: each fragment looks the photo up where its own point projects from the
// photo's camera (the origin of the house space), instead of interpolating the vertex UVs. The vertex UVs are those
// same projections, but interpolating them across a triangle that spans a depth step warps the texture
// (perspective-correct interpolation leans towards the near vertex), shifting the photo by up to a mesh cell along
// every edge in the photo view. Projected per fragment, the photo view is the photo exactly, steps or not.
const photoProj = { value: new THREE.Vector2(1, 1) } // (f / W, f / H), set in buildHouse
function projectPhotoMap(m: THREE.MeshBasicMaterial) {
  m.onBeforeCompile = (sh) => {
    sh.uniforms.photoProj = photoProj
    sh.vertexShader = 'varying vec3 vHousePos;\n' + sh.vertexShader.replace('#include <begin_vertex>', '#include <begin_vertex>\nvHousePos = position;')
    sh.fragmentShader = 'uniform vec2 photoProj;\nvarying vec3 vHousePos;\n' + sh.fragmentShader.replace(
      '#include <map_fragment>',
      THREE.ShaderChunk.map_fragment.replace('vMapUv', 'vec2(0.5) + photoProj * vHousePos.xy / -vHousePos.z'),
    )
  }
  m.customProgramCacheKey = () => 'photo-projective'
}
projectPhotoMap(photoMat)
projectPhotoMap(seamMat)
const houseMaterials = () => (ui.depthView.checked ? [depthMat, depthMat, depthMat] : [photoMat, interiorMat, seamMat])

// ---- Door GLB (swappable) ----
type LoadedDoor = {
  label: string; url: string; wrap: THREE.Group; content: THREE.Object3D; box: THREE.Box3
  mixer: THREE.AnimationMixer; action: THREE.AnimationAction | null; shadows: THREE.Object3D[]; meshes: THREE.Mesh[]
}
let door: LoadedDoor | null = null
let doorOpen = false
let loadSeq = 0
const isShadow = (o: THREE.Object3D) => {
  for (let p: THREE.Object3D | null = o; p; p = p.parent) if (/contactshadow/i.test(p.name)) return true
  return false
}

async function loadDoorModel(url: string, label: string) {
  const seq = ++loadSeq
  ui.modelInfo.innerHTML = '<dt>Status</dt><dd>Loading…</dd>'
  let gltf
  try {
    gltf = await new GLTFLoader().loadAsync(url)
  } catch (e) {
    console.error(e)
    ui.modelInfo.innerHTML = `<dt>Status</dt><dd style="color:var(--warn)">Could not load this GLB</dd>`
    return
  }
  if (seq !== loadSeq) return // a newer pick won
  if (door) {
    door.mixer.stopAllAction()
    poseGroup.remove(door.wrap)
    door.wrap.traverse((o: any) => { if (o.isMesh) o.geometry.dispose() })
  }
  const content = gltf.scene
  content.updateMatrixWorld(true)
  // Size from real geometry, leaving out the baked contact-shadow plane. Closed pose (animation not applied yet).
  const box = new THREE.Box3()
  const shadows: THREE.Object3D[] = []
  const meshes: THREE.Mesh[] = []
  content.traverse((o: any) => {
    if (isShadow(o)) { if (/contactshadow/i.test(o.name)) shadows.push(o); return }
    if (o.isMesh) {
      box.expandByObject(o); meshes.push(o)
      o.castShadow = o.receiveShadow = true
      ;(Array.isArray(o.material) ? o.material : [o.material]).forEach(patchDoorMaterial)
    }
  })
  // GLB exterior faces +Z (generateSceneGLB); put bottom-centre of the exterior face at the wrap's origin
  const ctr = box.getCenter(new THREE.Vector3())
  content.position.set(-ctr.x, -box.min.y, -box.max.z)
  const wrap = new THREE.Group()
  wrap.add(content)
  poseGroup.add(wrap)
  shadows.forEach((s) => (s.visible = ui.contactShadow.checked))

  const mixer = new THREE.AnimationMixer(content)
  const clip = gltf.animations.find((a) => a.name === 'DoorOpen') ?? gltf.animations[0] ?? null
  let action: THREE.AnimationAction | null = null
  if (clip) {
    action = mixer.clipAction(clip)
    action.setLoop(THREE.LoopOnce, 1)
    action.clampWhenFinished = true
  }
  door = { label, url, wrap, content, box, mixer, action, shadows, meshes }
  doorOpen = false
  updateOpenUi()

  const size = box.getSize(new THREE.Vector3())
  ui.modelInfo.innerHTML = `
    <dt>Model</dt><dd>${label}</dd>
    <dt>GLB size</dt><dd>${fmtIn(size.x / IN)} W × ${fmtIn(size.y / IN)} H × ${fmtIn(size.z / IN)} D</dd>
    <dt>Open/close</dt><dd>${clip ? `“${clip.name}” clip, ${clip.duration.toFixed(1)} s` : 'no animation in this GLB'}</dd>`
  if (state.placed) fitDoor(true)
}

function setDoorOpen(open: boolean) {
  const a = door?.action
  if (!a) return
  doorOpen = open
  // Same as the AR viewer: the clip opens the door, so play it forwards to open and backwards to close
  a.paused = false
  a.timeScale = open ? 1 : -1
  if (!a.isRunning()) { a.enabled = true; a.play() }
  updateOpenUi()
}
function updateOpenUi() {
  const has = !!door?.action && state.placed
  ui.toggleOpen.disabled = !has
  ui.viewOpen.disabled = !has
  ui.toggleOpen.textContent = doorOpen ? 'Close door' : 'Open door'
  ui.viewOpen.textContent = doorOpen ? 'Close' : 'Open'
  ui.fitDoor.disabled = !state.placed
}

// ---- Camera intrinsics (house-local units) ----
function intrinsics() {
  const p = state.photo!
  const f = Number(ui.lens.value) * Math.max(p.w, p.h)
  return { f, cx: p.w / 2, cy: p.h / 2, W: p.w, H: p.h }
}
function rayDir(u: number, v: number) {
  const { f, cx, cy, W, H } = intrinsics()
  return new THREE.Vector3((u * W - cx) / f, -(v * H - cy) / f, -1)
}
// World/house point (camera space, camera at origin) -> normalized photo coords. Scale-invariant.
function project(p: THREE.Vector3): P2 {
  const { f, cx, cy, W, H } = intrinsics()
  return { x: ((f * p.x) / -p.z + cx) / W, y: (cy - (f * p.y) / -p.z) / H }
}

// Relative inverse depth (bigger = nearer) -> distance along -Z. Near is 1, far is the "scene depth" slider.
// `data` defaults to the photo's depth; the background layer passes its own disparity (same grid and units)
// `nearestAt`: where any of the 4 neighbours is flagged, take the nearest sample instead (a snapped depth step must
// stay a step; bilinear would put a vertex half-way up it again)
function disparityAt(u: number, v: number, data = state.depth!.data, nearestAt?: Uint8Array) {
  const d = state.depth!
  const x = Math.min(d.w - 1, Math.max(0, u * (d.w - 1)))
  const y = Math.min(d.h - 1, Math.max(0, v * (d.h - 1)))
  const x0 = Math.floor(x), y0 = Math.floor(y), x1 = Math.min(d.w - 1, x0 + 1), y1 = Math.min(d.h - 1, y0 + 1)
  const fx = x - x0, fy = y - y0
  if (nearestAt && (nearestAt[y0 * d.w + x0] || nearestAt[y0 * d.w + x1] || nearestAt[y1 * d.w + x0] || nearestAt[y1 * d.w + x1]))
    return data[Math.round(y) * d.w + Math.round(x)]
  const a = data[y0 * d.w + x0], b = data[y0 * d.w + x1], c = data[y1 * d.w + x0], e = data[y1 * d.w + x1]
  return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + e * fx) * fy
}
function zAt(u: number, v: number, data?: Float32Array, nearestAt?: Uint8Array) {
  const d = state.depth!
  const dn = Math.min(1, Math.max(0, (disparityAt(u, v, data, nearestAt) - d.lo) / (d.hi - d.lo)))
  const zn = 1, zf = Number(ui.depthRange.value)
  return 1 / (dn * (1 / zn - 1 / zf) + 1 / zf)
}
function unproject(u: number, v: number) {
  return rayDir(u, v).multiplyScalar(zAt(u, v))
}

// ---- House mesh from the depth map ----
function turbo(t: number) {
  const r = 0.1357 + t * (4.5974 - t * (42.3277 - t * (130.5887 - t * (150.5666 - t * 58.1375))))
  const g = 0.0914 + t * (2.1856 + t * (4.8052 - t * (14.0195 - t * (4.2109 + t * 2.7747))))
  const b = 0.1067 + t * (12.5925 - t * (60.1097 - t * (109.0745 - t * (88.5066 - t * 26.8183))))
  return [r, g, b].map((x) => Math.min(1, Math.max(0, x)))
}

// Mesh vertices before any carving; rebuilt only when the photo, depth or camera sliders change
let base: null | { key: string; cols: number; rows: number; pos: Float32Array; uv: Float32Array; depthCol: Float32Array } = null
function ensureBase() {
  const { W, H } = intrinsics()
  const sharp = ui.sharpen.checked ? state.sharp : null
  const keyStr = `${W}x${H}|${ui.depthRange.value}|${ui.lens.value}|${state.depth!.w}|${sharp ? 'sharp' : 'raw'}`
  if (base?.key === keyStr) return base
  const long = 360
  const cols = W >= H ? long : Math.round((long * W) / H)
  const rows = W >= H ? Math.round((long * H) / W) : long
  const pos = new Float32Array(cols * rows * 3)
  const uv = new Float32Array(cols * rows * 2)
  const depthCol = new Float32Array(cols * rows * 3)
  const zf = Number(ui.depthRange.value)
  for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
    const u = i / (cols - 1), v = j / (rows - 1), k = j * cols + i
    // Same ray (so the photo view is unchanged), but at the sharpened depth when that is on
    const p = sharp ? rayDir(u, v).multiplyScalar(zAt(u, v, sharp.data, sharp.edge)) : unproject(u, v)
    pos[k * 3] = p.x; pos[k * 3 + 1] = p.y; pos[k * 3 + 2] = p.z
    uv[k * 2] = u; uv[k * 2 + 1] = 1 - v
    depthCol.set(turbo(1 - (-p.z - 1) / (zf - 1)), k * 3)
  }
  base = { key: keyStr, cols, rows, pos, uv, depthCol }
  return base
}

// Background layer surface: coarser grid at the background depth, pushed back 0.8% along each ray (so it projects to
// the same pixel but never fights the photo surface where both coincide)
let bgBase: null | { key: string; cols: number; rows: number; pos: Float32Array; uv: Float32Array } = null
function ensureBgBase() {
  if (!state.bg) return null
  const { W, H } = intrinsics()
  const keyStr = `${W}x${H}|${ui.depthRange.value}|${ui.lens.value}|${state.depth!.w}`
  if (bgBase?.key === keyStr) return bgBase
  const long = 200
  const cols = W >= H ? long : Math.round((long * W) / H)
  const rows = W >= H ? Math.round((long * H) / W) : long
  const pos = new Float32Array(cols * rows * 3)
  const uv = new Float32Array(cols * rows * 2)
  for (let j = 0; j < rows; j++) for (let i = 0; i < cols; i++) {
    const u = i / (cols - 1), v = j / (rows - 1), k = j * cols + i
    const p = rayDir(u, v).multiplyScalar(zAt(u, v, state.bg.layer.disp) * 1.008)
    pos[k * 3] = p.x; pos[k * 3 + 1] = p.y; pos[k * 3 + 2] = p.z
    uv[k * 2] = u; uv[k * 2 + 1] = 1 - v
  }
  bgBase = { key: keyStr, cols, rows, pos, uv }
  return bgBase
}

// Where the new door stands, the old wall/door is hollowed out behind the fitted plane
type Carve = { quad: P2[]; n: THREE.Vector3; c: THREE.Vector3; back: number }
function insideQuad(q: P2[], p: P2) {
  let sign = 0
  for (let i = 0; i < 4; i++) {
    const a = q[i], b = q[(i + 1) % 4]
    const cr = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x)
    if (cr === 0) continue
    if (sign === 0) sign = Math.sign(cr)
    else if (Math.sign(cr) !== sign) return false
  }
  return true
}

function buildHouse(carve?: Carve | null) {
  if (!state.photo || !state.depth) return
  const b = ensureBase()
  { const { f, W, H } = intrinsics(); photoProj.value.set(f / W, f / H) }
  const { cols, rows } = b
  const pos = b.pos.slice()
  const shade = new Float32Array(cols * rows * 3).fill(1)
  const carved = new Uint8Array(cols * rows)
  const zf = Number(ui.depthRange.value)
  let grown: P2[] | null = null

  if (carve) {
    const cx = carve.quad.reduce((s, p) => s + p.x, 0) / 4, cy = carve.quad.reduce((s, p) => s + p.y, 0) / 4
    grown = carve.quad.map((p) => ({ x: cx + (p.x - cx) * 1.02, y: cy + (p.y - cy) * 1.01 }))
    const back = carve.c.clone().sub(carve.n.clone().multiplyScalar(carve.back))
    const nb = carve.n.dot(back)
    const i0 = Math.max(0, Math.floor(Math.min(...grown.map((p) => p.x)) * (cols - 1)))
    const i1 = Math.min(cols - 1, Math.ceil(Math.max(...grown.map((p) => p.x)) * (cols - 1)))
    const j0 = Math.max(0, Math.floor(Math.min(...grown.map((p) => p.y)) * (rows - 1)))
    const j1 = Math.min(rows - 1, Math.ceil(Math.max(...grown.map((p) => p.y)) * (rows - 1)))
    for (let j = j0; j <= j1; j++) for (let i = i0; i <= i1; i++) {
      const u = i / (cols - 1), v = j / (rows - 1)
      if (!insideQuad(grown, { x: u, y: v })) continue
      const k = j * cols + i
      const dir = rayDir(u, v)
      const t = nb / carve.n.dot(dir)
      pos[k * 3] = dir.x * t; pos[k * 3 + 1] = dir.y * t; pos[k * 3 + 2] = dir.z * t
      carved[k] = 1
      // Behind the new door's glass is the house interior: darken the hollow
      shade[k * 3] = shade[k * 3 + 1] = shade[k * 3 + 2] = 0.03 // 0.12 still showed the old door (wreath) through an open leaf
    }
  }
  // Triangles across a big depth jump stretch into "rubber sheets" when the camera moves. They go into their own
  // "seam" run, which is exact from the photo's viewpoint and fades out as the view turns (the background layer,
  // then the blurred back plane, show through). Small jumps stretch a little, which reads better than speckled holes.
  // The hollow's rim is kept: it becomes the reveal.
  const cut = ui.cutEdges.checked
  const maxRatio = 1 + 0.025 * zf
  // Three index runs: the photo surface (incl. the reveal rim), the hollow's back, which gets a plain interior
  // material (any photo texture there, however dark, still showed the old door through an open leaf), and the seams.
  const total = (cols - 1) * (rows - 1) * 6
  const idx = new Uint32Array(total)
  const hollow = new Uint32Array(total)
  const seams = new Uint32Array(total)
  let n = 0, h = 0, s = 0
  for (let j = 0; j < rows - 1; j++) for (let i = 0; i < cols - 1; i++) {
    const a = j * cols + i, bb = a + 1, c = a + cols, d = c + 1
    const mixed = carved[a] + carved[bb] + carved[c] + carved[d]
    if (mixed === 4) { hollow[h++] = a; hollow[h++] = c; hollow[h++] = bb; hollow[h++] = bb; hollow[h++] = c; hollow[h++] = d; continue }
    if (cut && mixed === 0) {
      const za = -pos[a * 3 + 2], zb = -pos[bb * 3 + 2], zc = -pos[c * 3 + 2], zd = -pos[d * 3 + 2]
      if (Math.max(za, zb, zc, zd) / Math.min(za, zb, zc, zd) > maxRatio) {
        seams[s++] = a; seams[s++] = c; seams[s++] = bb; seams[s++] = bb; seams[s++] = c; seams[s++] = d
        continue
      }
    }
    idx[n++] = a; idx[n++] = c; idx[n++] = bb; idx[n++] = bb; idx[n++] = c; idx[n++] = d
  }
  idx.set(hollow.subarray(0, h), n)
  idx.set(seams.subarray(0, s), n + h)
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3))
  geo.setAttribute('uv', new THREE.BufferAttribute(b.uv, 2))
  geo.setAttribute('color', new THREE.BufferAttribute(ui.depthView.checked ? b.depthCol : shade, 3))
  geo.userData = { depthColors: b.depthCol, shade }
  geo.setIndex(new THREE.BufferAttribute(idx.subarray(0, n + h + s), 1))
  geo.addGroup(0, n, 0)
  geo.addGroup(n, h, 1)
  geo.addGroup(n + h, s, 2)
  if (houseMesh) { houseMesh.geometry.dispose(); houseGroup.remove(houseMesh) }
  houseMesh = new THREE.Mesh(geo, houseMaterials())
  houseMesh.castShadow = true // the sun's shadows from porch roofs, posts and the recess
  houseGroup.add(houseMesh)

  // Background layer: everywhere except where the door stands (the hollow must stay visible through an open leaf)
  if (bgMesh) { bgMesh.geometry.dispose(); houseGroup.remove(bgMesh); bgMesh = null }
  const bb0 = ensureBgBase()
  if (bb0 && state.bg) {
    const { cols: bc, rows: br } = bb0
    const inside = new Uint8Array(bc * br)
    if (grown) for (let j = 0; j < br; j++) for (let i = 0; i < bc; i++) inside[j * bc + i] = insideQuad(grown, { x: i / (bc - 1), y: j / (br - 1) }) ? 1 : 0
    const bidx = new Uint32Array((bc - 1) * (br - 1) * 6)
    let m = 0
    const bp = bb0.pos
    for (let j = 0; j < br - 1; j++) for (let i = 0; i < bc - 1; i++) {
      const a = j * bc + i, b2 = a + 1, c = a + bc, d = c + 1
      if (inside[a] || inside[b2] || inside[c] || inside[d]) continue
      // The layer keeps some depth steps (where a hidden area meets a known surface). Don't stretch a sheet across
      // them: the blurred back plane behind shows instead.
      if (cut) {
        const za = -bp[a * 3 + 2], zb = -bp[b2 * 3 + 2], zc = -bp[c * 3 + 2], zd = -bp[d * 3 + 2]
        if (Math.max(za, zb, zc, zd) / Math.min(za, zb, zc, zd) > maxRatio) continue
      }
      bidx[m++] = a; bidx[m++] = c; bidx[m++] = b2; bidx[m++] = b2; bidx[m++] = c; bidx[m++] = d
    }
    const bgeo = new THREE.BufferGeometry()
    bgeo.setAttribute('position', new THREE.BufferAttribute(bb0.pos, 3))
    bgeo.setAttribute('uv', new THREE.BufferAttribute(bb0.uv, 2))
    bgeo.setIndex(new THREE.BufferAttribute(bidx.subarray(0, m), 1))
    if (bgMat.map !== bgTexture()) { bgMat.map = bgTexture(); bgMat.needsUpdate = true }
    bgMesh = new THREE.Mesh(bgeo, bgMat)
    bgMesh.visible = !ui.depthView.checked
    houseGroup.add(bgMesh)
  }

  // Blurred copy of the photo far behind, to fill the holes left by the cut edges
  const { f, W, H } = intrinsics()
  const bz = zf * 1.25
  if (backPlane) { backPlane.geometry.dispose(); houseGroup.remove(backPlane) }
  backPlane = new THREE.Mesh(
    new THREE.PlaneGeometry((W / f) * bz * 1.6, (H / f) * bz * 1.6),
    new THREE.MeshBasicMaterial({ map: state.photo.blur, toneMapped: false }),
  )
  backPlane.position.set(0, 0, -bz)
  houseGroup.add(backPlane)
  placeInterior(carve ?? null)
  updatePhotoTexture(carve ?? null)
}

// ---- Finished look: clean plate, trim and the interior behind the door (display only, nothing saved) ----
// The photo's texture on the house surface can be swapped for the clean plate (old unit removed, trim re-cut around
// the new door; cleanPlate.ts), and an interior picture stands behind the new door instead of the flat dark hollow.
// Geometry, depth, the opening fit and the lighting (still from the original photo) are unchanged.
// `mock.plate` is the test hook's override (an image made offline); it wins over the in-browser plate.
const mock = { plate: null as THREE.Texture | null, interior: null as THREE.Texture | null, gain: 0.6, mesh: null as THREE.Mesh | null }
const plateKey = () => `${state.photoSeq}|${JSON.stringify(state.corners)}`
// Which picture the house surface shows: the photo ("before", while editing corners, or no plate yet), the clean
// plate with the trim recomposed around the door's current quad, or the test override
function updatePhotoTexture(carve: Carve | null) {
  if (!state.photo) return
  let t: THREE.Texture = state.photo.texture
  const sp = state.plate
  if (mock.plate) t = mock.plate
  else if (carve && ui.cleanPlate.checked && sp?.plate && sp.canvas && sp.texture && sp.key === plateKey()) {
    const p = state.photo
    composeTrim(sp.canvas, sp.plate, carve.quad.map((c) => ({ x: c.x * p.w, y: c.y * p.h })), ui.trim.checked)
    sp.texture.needsUpdate = true
    t = sp.texture
  }
  if (photoMat.map !== t) { photoMat.map = t; photoMat.needsUpdate = true; seamMat.map = t; seamMat.needsUpdate = true }
}
// Runs the removal once per photo + corners (async; the door shows on the plain photo until it is ready)
let plateRun = 0
async function ensurePlate() {
  if (!ui.cleanPlate.checked || !state.photo || !state.depth || state.corners.length !== 4 || !state.placed) { recarveNow(); return }
  const key = plateKey()
  if (state.plate?.key === key && (state.plate.plate || state.plate.error || plateRun)) { recarveNow(); return }
  const run = ++plateRun
  const p = state.photo, d = state.depth
  state.plate?.texture?.dispose()
  state.plate = { key, plate: null, error: null, canvas: null, texture: null }
  ;(window as any).__plateReady = false
  ui.plateStatus.textContent = 'Removing the old door… (first time: loading the model, ~200 MB)'
  try {
    const q = state.corners.map((c) => ({ x: c.x * p.w, y: c.y * p.h }))
    const dn = (u: number, v: number) => Math.min(1, Math.max(0, (disparityAt(u, v) - d.lo) / (d.hi - d.lo)))
    const plate = await buildPlate(p.canvas, q, dn)
    if (run !== plateRun || state.plate?.key !== key) return
    const canvas = document.createElement('canvas')
    canvas.width = p.w; canvas.height = p.h
    const texture = new THREE.CanvasTexture(canvas)
    texture.colorSpace = THREE.SRGBColorSpace
    texture.anisotropy = 8
    Object.assign(state.plate, { plate, canvas, texture })
    ui.plateStatus.textContent = `Old door removed in ${(plate.ms / 1000).toFixed(1)} s (LaMa, ${plate.device}); ${plate.trim ? plate.trim.info : 'no trim found, so none is redrawn'}.`
  } catch (e) {
    console.warn('clean plate failed', e)
    if (run !== plateRun || state.plate?.key !== key) return
    state.plate.error = e instanceof Error ? e.message : String(e)
    ui.plateStatus.textContent = `Couldn't remove the old door (${state.plate.error}); showing the photo.`
  }
  plateRun = 0
  recarveNow()
  ;(window as any).__plateReady = true
}
ui.cleanPlate.onchange = () => { if (ui.cleanPlate.checked) ensurePlate(); else recarveNow() }
ui.trim.onchange = () => recarveNow()

// Interiors: a fixed, approved-once set (public/interiors/index.json); the picker marks candidates not yet approved
type Interior = { id: string; label: string; file: string; approved: boolean }
let interiors: Interior[] = []
async function loadInteriorList() {
  try {
    interiors = await (await fetch('/interiors/index.json')).json()
  } catch { interiors = [] }
  for (const it of interiors) {
    const o = document.createElement('option')
    o.value = it.id
    o.textContent = it.approved ? it.label : `${it.label} (candidate, not approved yet)`
    ui.interior.appendChild(o)
  }
  const first = interiors.find((i) => i.approved) ?? interiors[0]
  if (first) { ui.interior.value = first.id; await setInterior(first.id) }
}
async function setInterior(id: string) {
  const it = interiors.find((i) => i.id === id)
  mock.interior?.dispose(); mock.interior = null
  if (it) mock.interior = await loadTexture(`/interiors/${it.file}`)
  ui.interiorStatus.textContent = it ? (it.approved ? '' : 'Candidate picture: not approved for use yet.') : ''
  recarveNow()
}
ui.interior.onchange = () => setInterior(ui.interior.value)
function placeInterior(carve: Carve | null) {
  if (mock.mesh) { mock.mesh.geometry.dispose(); (mock.mesh.material as THREE.Material).dispose(); houseGroup.remove(mock.mesh); mock.mesh = null }
  if (!mock.interior || !carve) return
  // An opaque picture plane just in front of the hollow's back (the door glass's transmission only sees opaque
  // objects), covering the door's quad with a margin
  const back = carve.c.clone().sub(carve.n.clone().multiplyScalar(carve.back * 0.97))
  const nb = carve.n.dot(back)
  const cx = carve.quad.reduce((s, p) => s + p.x, 0) / 4, cy = carve.quad.reduce((s, p) => s + p.y, 0) / 4
  const pts = carve.quad.map((p) => {
    const dir = rayDir(cx + (p.x - cx) * 1.25, cy + (p.y - cy) * 1.12)
    return dir.multiplyScalar(nb / carve.n.dot(dir))
  }) // TL, TR, BR, BL
  const geo = new THREE.BufferGeometry()
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pts.flatMap((p) => [p.x, p.y, p.z])), 3))
  // Centre-crop the picture to the plane's aspect ("cover")
  const aspect = pts[0].distanceTo(pts[1]) / pts[0].distanceTo(pts[3])
  const img = mock.interior.image as { width: number; height: number }
  const ia = img.width / img.height
  const sx = aspect < ia ? aspect / ia : 1, sy = aspect < ia ? 1 : ia / aspect
  const u0 = 0.5 - sx / 2, u1 = 0.5 + sx / 2, v0 = 0.5 - sy / 2, v1 = 0.5 + sy / 2
  geo.setAttribute('uv', new THREE.BufferAttribute(new Float32Array([u0, v1, u1, v1, u1, v0, u0, v0]), 2))
  geo.setIndex([0, 3, 1, 1, 3, 2])
  const mat = new THREE.MeshBasicMaterial({ map: mock.interior, toneMapped: false, side: THREE.DoubleSide })
  mat.color.setScalar(mock.gain)
  mock.mesh = new THREE.Mesh(geo, mat)
  houseGroup.add(mock.mesh)
}
async function loadTexture(url: string) {
  const img = new Image()
  img.src = url
  await img.decode()
  const t = new THREE.Texture(img)
  t.colorSpace = THREE.SRGBColorSpace
  t.anisotropy = 8
  t.needsUpdate = true
  return t
}

// ---- Opening (from the 4 corners) ----
function symEigenSmallest(m: number[][]) {
  // Jacobi rotation on a 3x3 symmetric matrix; returns the eigenvector of the smallest eigenvalue
  const a = m.map((r) => r.slice())
  const v = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
  for (let sweep = 0; sweep < 30; sweep++) {
    for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
      if (Math.abs(a[p][q]) < 1e-12) continue
      const th = (a[q][q] - a[p][p]) / (2 * a[p][q])
      const t = Math.sign(th || 1) / (Math.abs(th) + Math.sqrt(th * th + 1))
      const c = 1 / Math.sqrt(t * t + 1), s = t * c
      for (let k = 0; k < 3; k++) { const akp = a[k][p], akq = a[k][q]; a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq }
      for (let k = 0; k < 3; k++) { const apk = a[p][k], aqk = a[q][k]; a[p][k] = c * apk - s * aqk; a[q][k] = s * apk + c * aqk }
      for (let k = 0; k < 3; k++) { const vkp = v[k][p], vkq = v[k][q]; v[k][p] = c * vkp - s * vkq; v[k][q] = s * vkp + c * vkq }
    }
  }
  const i = [0, 1, 2].reduce((best, k) => (a[k][k] < a[best][best] ? k : best), 0)
  return new THREE.Vector3(v[0][i], v[1][i], v[2][i]).normalize()
}
const lerp2 = (a: P2, b: P2, t: number): P2 => ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t })

type Opening = {
  n: THREE.Vector3; c: THREE.Vector3 // fitted plane, house units
  TL: THREE.Vector3; TR: THREE.Vector3; BR: THREE.Vector3; BL: THREE.Vector3
  X: THREE.Vector3; Y: THREE.Vector3; Z: THREE.Vector3
  widthLocal: number; heightLocal: number
}
let opening: Opening | null = null
let fit: null | { k: number; binds: 'width' | 'height'; center: THREE.Vector3 } = null

function measureOpening(): Opening {
  const [tl, tr, br, bl] = state.corners
  // Plane through the depth samples inside the marked opening (the old door / frame face)
  const pts: THREE.Vector3[] = []
  for (let a = 0; a <= 12; a++) for (let b = 0; b <= 12; b++) {
    const s = 0.08 + (0.84 * a) / 12, t = 0.08 + (0.84 * b) / 12
    const q = lerp2(lerp2(tl, tr, s), lerp2(bl, br, s), t)
    pts.push(unproject(q.x, q.y))
  }
  const c = pts.reduce((acc, p) => acc.add(p), new THREE.Vector3()).multiplyScalar(1 / pts.length)
  const cov = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
  for (const p of pts) {
    const d = [p.x - c.x, p.y - c.y, p.z - c.z]
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) cov[i][j] += d[i] * d[j]
  }
  const n = symEigenSmallest(cov)
  if (n.dot(c) > 0) n.negate() // normal faces the camera (at the origin)
  // Corner rays meet that plane -> four coplanar 3D corners
  const hit = (q: P2) => { const dir = rayDir(q.x, q.y); return dir.multiplyScalar(n.dot(c) / n.dot(dir)) }
  const [TL, TR, BR, BL] = [tl, tr, br, bl].map(hit)
  const X = TR.clone().sub(TL).add(BR.clone().sub(BL)).normalize()
  const yRaw = TL.clone().sub(BL).add(TR.clone().sub(BR))
  const Y = yRaw.sub(X.clone().multiplyScalar(yRaw.dot(X))).normalize()
  const Z = new THREE.Vector3().crossVectors(X, Y)
  return {
    n, c, TL, TR, BR, BL, X, Y, Z,
    widthLocal: (TL.distanceTo(TR) + BL.distanceTo(BR)) / 2,
    heightLocal: (TL.distanceTo(BL) + TR.distanceTo(BR)) / 2,
  }
}

// Scale the house so the door (at its real GLB size) fits inside the opening, touching on its binding side
function fitDoor(resetPose: boolean) {
  if (!opening || !door) return
  if (resetPose) Object.assign(pose, { x: 0, y: 0, setback: 0, turn: 0, size: 100 })
  const size = door.box.getSize(new THREE.Vector3())
  const kW = size.x / opening.widthLocal, kH = size.y / opening.heightLocal
  const k = Math.max(kW, kH)
  houseGroup.scale.setScalar(k)
  const bottomMid = opening.BL.clone().add(opening.BR).multiplyScalar(0.5 * k)
  doorGroup.matrix.makeBasis(opening.X, opening.Y, opening.Z).setPosition(bottomMid)
  doorGroup.matrixWorldNeedsUpdate = true
  const center = bottomMid.clone().add(opening.Y.clone().multiplyScalar((opening.heightLocal * k) / 2))
  fit = { k, binds: kW >= kH ? 'width' : 'height', center }
  doorGroup.visible = ui.showDoor.checked && !state.editing
  applyPose()
  recarveNow()
  setupOrbit()
  // The light estimate takes a few hundred ms: at once on placement, after a pause while sliders are dragged
  if (resetPose) updateLighting()
  else { clearTimeout(lightTimer); lightTimer = setTimeout(updateLighting, 150) }
  updateOpenUi()
}
let lightTimer: ReturnType<typeof setTimeout> | undefined

function applyPose() {
  poseGroup.position.set(pose.x * IN, pose.y * IN, -pose.setback * IN)
  poseGroup.rotation.set(0, THREE.MathUtils.degToRad(pose.turn), 0)
  poseGroup.scale.setScalar(pose.size / 100)
  syncPoseUi()
  scheduleRecarve()
  updateDoorInfo()
}

// The hollow follows the door's front face as projected into the photo
function currentCarve(): Carve | null {
  // No hollow while the door is hidden (the "before" view) or while corners are being edited
  if (!opening || !door || !fit || !ui.showDoor.checked || state.editing) return null
  doorGroup.updateMatrixWorld(true)
  const s = door.box.getSize(new THREE.Vector3())
  const toWorld = door.wrap.matrixWorld
  const corners = [[-s.x / 2, s.y], [s.x / 2, s.y], [s.x / 2, 0], [-s.x / 2, 0]].map(([x, y]) => new THREE.Vector3(x, y, 0).applyMatrix4(toWorld))
  return { quad: corners.map(project), n: opening.n, c: opening.c, back: (RECESS_IN * IN) / fit.k }
}
let recarveQueued = false
function scheduleRecarve() {
  if (recarveQueued) return
  recarveQueued = true
  requestAnimationFrame(() => { recarveQueued = false; recarveNow() })
}
function recarveNow() { buildHouse(currentCarve()) }

function updateDoorInfo() {
  if (!fit || !door || !opening) { ui.doorInfo.innerHTML = ''; return }
  const s = door.box.getSize(new THREE.Vector3()).multiplyScalar(pose.size / 100 / IN)
  ui.doorInfo.innerHTML = `
    <dt>Shown at</dt><dd>${fmtIn(s.x)} × ${fmtIn(s.y)}${pose.size !== 100 ? ` (${pose.size}% of GLB)` : ''}</dd>
    <dt>Fit</dt><dd>fills the opening's ${fit.binds}</dd>
    <dt>Opening</dt><dd>≈ ${fmtIn((opening.widthLocal * fit.k) / IN)} × ${fmtIn((opening.heightLocal * fit.k) / IN)}<br><span style="color:var(--muted)">(follows from the fit; not a measurement)</span></dd>
    <dt>Distance</dt><dd>≈ ${fit.center.length().toFixed(1)} m from camera</dd>`
}

const fmtIn = (x: number) => `${x.toFixed(2)}″`

async function placeDoor() {
  if (state.corners.length !== 4 || !state.depth) return
  opening = measureOpening()
  state.placed = true
  ui.viewbar.hidden = false
  markStep('step4', true)
  markStep('step5', true)
  if (door) fitDoor(true)
  ensurePlate()
}

// Rough match of the door to the photo's light: mean luminance around the opening
function autoExposure() {
  const p = state.photo!
  const xs = state.corners.map((q) => q.x * p.w), ys = state.corners.map((q) => q.y * p.h)
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys)
  const pad = (x1 - x0) * 0.6
  const ctx = p.canvas.getContext('2d')!
  const rx = Math.max(0, x0 - pad), ry = Math.max(0, y0 - pad * 0.3)
  const img = ctx.getImageData(rx, ry, Math.max(1, Math.min(p.w - rx, x1 - x0 + 2 * pad)), Math.max(1, Math.min(p.h - ry, y1 - y0 + pad * 0.6))).data
  let sum = 0, cnt = 0
  for (let i = 0; i < img.length; i += 16) { sum += 0.2126 * img[i] + 0.7152 * img[i + 1] + 0.0722 * img[i + 2]; cnt++ }
  const lum = sum / cnt / 255
  ui.exposure.value = Math.min(1.6, Math.max(0.35, lum / 0.42)).toFixed(2)
  syncOutputs()
}

// ---- Lighting ----
const occTex = new THREE.DataTexture(new Uint8Array(OCC_GX * OCC_GY).fill(128), OCC_GX, OCC_GY, THREE.RedFormat, THREE.UnsignedByteType)
occTex.magFilter = occTex.minFilter = THREE.LinearFilter
occTex.needsUpdate = true
doorLightUniforms.uOccMap.value = occTex

// Photo mode: estimate light from the photo + depth around the opening (photoLight.ts). Studio mode: the original set-up.
function updateLighting() {
  const photoMode = ui.photoLight.checked
  key.visible = hemi.visible = !photoMode
  const ready = photoMode && !!opening && !!fit && !!state.depth && !!state.pixels && state.corners.length === 4
  doorLightUniforms.uOccOn.value = ready ? 1 : 0
  // The photo around the door is shown untouched (not tone mapped). A photo-lit door is calibrated to the same
  // values, so it must not be tone mapped either: Neutral's toe alone made it ~30% darker than the wall.
  renderer.toneMapping = ready ? THREE.NoToneMapping : THREE.NeutralToneMapping
  if (!ready) {
    probe.intensity = 0
    scene.environment = studioEnv
    ;(scene as any).environmentIntensity = 0.9
    if (!photoMode && state.placed) autoExposure()
    ui.lightInfo.textContent = photoMode ? '' : 'Studio lighting: fixed lights, brightness guessed from the photo.'
    applySun()
    return
  }
  const { f, cx, cy, W, H } = intrinsics()
  const est = estimateLighting({ f, cx, cy, W, H }, { ...state.depth!, zf: Number(ui.depthRange.value) }, state.pixels!, opening!, state.corners)
  state.light = est
  probe.sh.copy(est.sh)
  probe.intensity = 1
  ;(occTex.image.data as Uint8Array).set(est.occ)
  occTex.needsUpdate = true
  // World -> shade-map grid: u, v on the grid, z = metres behind the opening plane
  const g = occGridFrame(opening!)
  const k = fit!.k, { X, Y, Z } = opening!, o = g.origin
  const dx = g.xMax - g.xMin, dy = g.yMax - g.yMin
  doorLightUniforms.uWorldToOcc.value.set(
    X.x / (k * dx), X.y / (k * dx), X.z / (k * dx), -(X.dot(o) + g.xMin) / dx,
    Y.x / (k * dy), Y.y / (k * dy), Y.z / (k * dy), -(Y.dot(o) + g.yMin) / dy,
    -Z.x, -Z.y, -Z.z, k * Z.dot(o),
    0, 0, 0, 1,
  )
  photoEnv?.dispose()
  photoEnv = buildReflectionEnv(pmrem, state.photo!.blur, { f, cx, cy, W, H }, est, opening!.Y)
  scene.environment = photoEnv.texture
  ;(scene as any).environmentIntensity = 1
  ui.lightInfo.textContent = est.skyFrom === 'wall'
    ? `Matched to the photo: light from the surroundings, sky brightness from ${est.wallPoints} spots on the wall around the door.${est.gainFrom === 'floor' ? ' The door is deep in shade, so it is shown brighter than the photo alone suggests.' : ''}`
    : 'Matched to the photo: light from the surroundings. Too little plain wall around the door to calibrate the sky, so a default is used; adjust "Door brightness" if needed.'
  applySun()
}

// Optional sun, relative to the door: direction left/right of straight-on, height above the horizon
function applySun() {
  const allowed = ui.photoLight.checked
  ui.sun.disabled = !allowed
  ui.sunControls.hidden = !(allowed && ui.sun.checked)
  const on = allowed && ui.sun.checked && !!fit && !!opening && !!state.light
  sun.visible = on
  $('sunAzOut').textContent = `${ui.sunAz.value}°`
  $('sunElOut').textContent = `${ui.sunEl.value}°`
  $('sunStrengthOut').textContent = Number(ui.sunStrength.value).toFixed(2)
  if (!on) return
  const up = opening!.Y
  const front = opening!.Z.clone().addScaledVector(up, -opening!.Z.dot(up)).normalize()
  const az = THREE.MathUtils.degToRad(Number(ui.sunAz.value)), el = THREE.MathUtils.degToRad(Number(ui.sunEl.value))
  const dir = front.multiplyScalar(Math.cos(az)).addScaledVector(opening!.X, Math.sin(az)).multiplyScalar(Math.cos(el)).addScaledVector(up, Math.sin(el))
  sun.target.position.copy(fit!.center)
  sun.position.copy(fit!.center).addScaledVector(dir, 8)
  sun.target.updateMatrixWorld()
  const sc = sun.shadow.camera
  sc.left = sc.bottom = -3.5; sc.right = sc.top = 3.5; sc.near = 1; sc.far = 20
  sc.updateProjectionMatrix()
  // Colour: the photo's light colour, a little warmer (direct sun); strength relative to the calibrated sky
  const est = state.light!
  const c = est.sky.map((x) => x / est.skyScale)
  sun.color.setRGB(c[0] * 1.0, c[1] * 0.96, c[2] * 0.88)
  sun.intensity = Number(ui.sunStrength.value) * Math.PI * est.skyScale * 1.2
}

// ---- Camera / orbit ----
let orbit0: null | { az: number; pol: number; dist: number } = null
function photoView() {
  if (!state.photo) return
  const { f, H } = intrinsics()
  camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(H / 2 / f))
  camera.aspect = state.photo.w / state.photo.h
  camera.updateProjectionMatrix()
  camera.position.set(0, 0, 0)
  camera.up.set(0, 1, 0)
  camera.lookAt(0, 0, -1)
}
function setupOrbit() {
  if (!fit) return
  photoView()
  // Limits from an earlier photo would clamp this one's start distance; clear them first
  controls.minDistance = 0; controls.maxDistance = Infinity
  controls.minAzimuthAngle = -Infinity; controls.maxAzimuthAngle = Infinity
  controls.minPolarAngle = 0; controls.maxPolarAngle = Math.PI
  // Orbit about the point on the camera axis at the door's depth, so the start view is the photo exactly
  controls.target.set(0, 0, fit.center.z)
  controls.update()
  const s = new THREE.Spherical().setFromVector3(camera.position.clone().sub(controls.target))
  orbit0 = { az: s.theta, pol: s.phi, dist: s.radius }
  const deg = THREE.MathUtils.degToRad
  controls.minAzimuthAngle = s.theta - deg(20)
  controls.maxAzimuthAngle = s.theta + deg(20)
  controls.minPolarAngle = s.phi - deg(14)
  controls.maxPolarAngle = s.phi + deg(10)
  controls.minDistance = s.radius * 0.4
  controls.maxDistance = s.radius * 1.05
  controls.enabled = !state.editing
}
let tween: null | { from: THREE.Spherical; to: THREE.Spherical; t0: number; dur: number } = null
function goView(dAz: number, distScale: number, dPol = 0) {
  if (!orbit0) return
  const from = new THREE.Spherical().setFromVector3(camera.position.clone().sub(controls.target))
  const to = new THREE.Spherical(orbit0.dist * distScale, orbit0.pol + THREE.MathUtils.degToRad(dPol), orbit0.az + THREE.MathUtils.degToRad(dAz))
  tween = { from, to, t0: performance.now(), dur: 900 }
}

// ---- Layout ----
function layout() {
  const r = ui.main.getBoundingClientRect()
  const pad = 28
  let w = r.width - pad * 2, h = w / state.photoAspect
  if (h > r.height - pad * 2) { h = r.height - pad * 2; w = h * state.photoAspect }
  ui.stage.style.width = `${Math.round(w)}px`
  ui.stage.style.height = `${Math.round(h)}px`
  renderer.setSize(Math.round(w), Math.round(h), false)
  ui.overlay.width = Math.round(w * devicePixelRatio)
  ui.overlay.height = Math.round(h * devicePixelRatio)
  camera.aspect = w / h
  camera.updateProjectionMatrix()
  drawOverlay()
}
addEventListener('resize', layout)

// ---- Corner editor (overlay, photo view only) ----
const LABELS = ['TL', 'TR', 'BR', 'BL']
const NEXT = ['top-left', 'top-right', 'bottom-right', 'bottom-left']
function drawOverlay() {
  const ctx = ui.overlay.getContext('2d')!
  const W = ui.overlay.width, H = ui.overlay.height
  ctx.clearRect(0, 0, W, H)
  if (!state.editing) return
  const pts = state.corners.map((q) => ({ x: q.x * W, y: q.y * H }))
  ctx.lineWidth = 2 * devicePixelRatio
  ctx.strokeStyle = '#ffd34d'
  ctx.fillStyle = 'rgba(255, 211, 77, .14)'
  if (pts.length > 1) {
    ctx.beginPath(); pts.forEach((p, i) => (i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)))
    if (pts.length === 4) { ctx.closePath(); ctx.fill() }
    ctx.stroke()
  }
  pts.forEach((p, i) => {
    ctx.beginPath(); ctx.arc(p.x, p.y, 7 * devicePixelRatio, 0, Math.PI * 2)
    ctx.fillStyle = '#ffd34d'; ctx.fill(); ctx.strokeStyle = '#1f2328'; ctx.stroke()
    ctx.fillStyle = '#fff'; ctx.font = `${11 * devicePixelRatio}px system-ui`
    ctx.fillText(LABELS[i], p.x + 10 * devicePixelRatio, p.y - 8 * devicePixelRatio)
  })
}
let cornerDrag = -1
function evtToNorm(e: PointerEvent): P2 {
  const r = ui.overlay.getBoundingClientRect()
  return { x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height }
}
ui.overlay.addEventListener('pointerdown', (e) => {
  if (!state.editing) return
  const q = evtToNorm(e)
  const r = ui.overlay.getBoundingClientRect()
  cornerDrag = state.corners.findIndex((c) => Math.hypot((c.x - q.x) * r.width, (c.y - q.y) * r.height) < 14)
  if (cornerDrag < 0 && state.corners.length < 4) { state.corners.push(q); cornerDrag = state.corners.length - 1 }
  ui.overlay.setPointerCapture(e.pointerId)
  updateCornerUi(); drawOverlay()
})
ui.overlay.addEventListener('pointermove', (e) => {
  if (cornerDrag < 0) return
  state.corners[cornerDrag] = evtToNorm(e)
  drawOverlay()
})
ui.overlay.addEventListener('pointerup', () => { cornerDrag = -1 })

function setEditing(on: boolean) {
  state.editing = on
  ui.overlay.classList.toggle('passive', !on)
  ui.editCorners.textContent = on ? 'Done editing' : 'Edit corners'
  controls.enabled = !on && state.placed
  if (on) { tween = null; photoView(); doorGroup.visible = false }
  else doorGroup.visible = state.placed && ui.showDoor.checked
  if (state.depth) recarveNow()
  updateCornerUi(); drawOverlay()
}
function updateCornerUi() {
  const n = state.corners.length
  ui.placeDoor.disabled = n !== 4 || !state.depth
  ui.cornerStatus.textContent = n < 4 ? `${n}/4 corners${state.editing ? ` — next: ${NEXT[n]}` : ''}` : '4/4 corners'
  ui.hint.hidden = !state.editing
  ui.hint.textContent = n < 4 ? `Click the ${NEXT[n]} corner of the door frame` : 'Drag a dot to adjust, then Place door'
}
ui.editCorners.onclick = () => setEditing(!state.editing)
ui.clearCorners.onclick = () => { state.corners = []; setEditing(true) }
ui.placeDoor.onclick = async () => { setEditing(false); await placeDoor() }

// ---- Drag the door along the wall ----
const raycaster = new THREE.Raycaster()
function pointerRay(e: PointerEvent) {
  const r = ui.gl.getBoundingClientRect()
  raycaster.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1), camera)
  return raycaster.ray
}
function hitDoor(e: PointerEvent) {
  if (!door || !doorGroup.visible || state.editing) return null
  pointerRay(e)
  return raycaster.intersectObjects(door.meshes, false)[0] ?? null
}
let doorDrag: null | { plane: THREE.Plane; startLocal: THREE.Vector3; startX: number; startY: number } = null
const toDoorLocal = (p: THREE.Vector3) => p.clone().applyMatrix4(doorGroup.matrixWorld.clone().invert())
// Capture phase, so it runs before OrbitControls' own pointerdown on the same canvas
ui.gl.addEventListener('pointerdown', (e) => {
  const hit = hitDoor(e)
  if (!hit) return
  const normal = new THREE.Vector3().setFromMatrixColumn(doorGroup.matrixWorld, 2).normalize()
  doorDrag = { plane: new THREE.Plane().setFromNormalAndCoplanarPoint(normal, hit.point), startLocal: toDoorLocal(hit.point), startX: pose.x, startY: pose.y }
  controls.enabled = false
  tween = null
  ui.sway.checked = false
  ui.gl.setPointerCapture(e.pointerId)
  ui.gl.classList.add('grabbing')
}, { capture: true })
ui.gl.addEventListener('pointermove', (e) => {
  if (!doorDrag) { ui.gl.classList.toggle('grab', !!hitDoor(e)); return }
  const p = pointerRay(e).intersectPlane(doorDrag.plane, new THREE.Vector3())
  if (!p) return
  const d = toDoorLocal(p).sub(doorDrag.startLocal)
  pose.x = clampPose('x', doorDrag.startX + d.x / IN)
  pose.y = clampPose('y', doorDrag.startY + d.y / IN)
  applyPose()
})
const endDoorDrag = () => {
  if (!doorDrag) return
  doorDrag = null
  controls.enabled = state.placed && !state.editing
  ui.gl.classList.remove('grabbing')
}
ui.gl.addEventListener('pointerup', endDoorDrag)
ui.gl.addEventListener('pointercancel', endDoorDrag)

const POSE_INPUTS = { x: ui.posX, y: ui.posY, setback: ui.setback, turn: ui.turn, size: ui.size } as const
function clampPose(k: keyof typeof pose, v: number) {
  const el = POSE_INPUTS[k]
  return Math.min(Number(el.max), Math.max(Number(el.min), Math.round(v / Number(el.step)) * Number(el.step)))
}
function syncPoseUi() {
  for (const [k, el] of Object.entries(POSE_INPUTS)) el.value = String(pose[k as keyof typeof pose])
  $('posXOut').textContent = pose.x.toFixed(2)
  $('posYOut').textContent = pose.y.toFixed(2)
  $('setbackOut').textContent = pose.setback.toFixed(2)
  $('turnOut').textContent = pose.turn.toFixed(1)
  $('sizeOut').textContent = String(pose.size)
}
for (const [k, el] of Object.entries(POSE_INPUTS)) {
  el.addEventListener('input', () => { pose[k as keyof typeof pose] = Number(el.value); applyPose() })
}
addEventListener('keydown', (e) => {
  if (!state.placed || state.editing || (document.activeElement as HTMLElement)?.tagName === 'INPUT' || (document.activeElement as HTMLElement)?.tagName === 'SELECT') return
  const step = e.shiftKey ? 2 : 0.5
  const d = { ArrowLeft: [-step, 0], ArrowRight: [step, 0], ArrowUp: [0, step], ArrowDown: [0, -step] }[e.key]
  if (!d) return
  e.preventDefault()
  pose.x = clampPose('x', pose.x + d[0])
  pose.y = clampPose('y', pose.y + d[1])
  applyPose()
})
ui.fitDoor.onclick = () => fitDoor(true)
ui.toggleOpen.onclick = () => setDoorOpen(!doorOpen)
ui.viewOpen.onclick = () => setDoorOpen(!doorOpen)

// ---- Door model picker ----
function addModelOption(m: DoorModel) {
  const o = document.createElement('option')
  o.value = m.id; o.textContent = m.label
  ui.model.appendChild(o)
}
MODELS.forEach(addModelOption)
ui.model.onchange = () => { const m = MODELS.find((x) => x.id === ui.model.value); if (m) loadDoorModel(m.url, m.label) }
ui.glbFile.onchange = () => {
  const f = ui.glbFile.files?.[0]
  if (!f) return
  const m: DoorModel = { id: `upload-${MODELS.length}`, label: `Uploaded: ${f.name}`, url: URL.createObjectURL(f) }
  MODELS.push(m); addModelOption(m)
  ui.model.value = m.id
  ui.glbFile.value = ''
  loadDoorModel(m.url, m.label)
}

// ---- Photo + depth ----
const markStep = (id: string, done: boolean) => $(id).classList.toggle('done', done)

async function loadPhoto(src: string | Blob, presetCorners: P2[] | null) {
  ui.busy.hidden = false
  ui.busy.textContent = 'Loading photo…'
  state.placed = false; opening = null; fit = null; orbit0 = null; base = null; bgBase = null
  state.light = null; state.pixels = null; state.sharp = null
  if (state.bg) { state.bg.texture.dispose(); state.bg.ai?.texture.dispose(); state.bg = null }
  ;(window as any).__fillReady = false
  if (bgMesh) { bgMesh.geometry.dispose(); houseGroup.remove(bgMesh); bgMesh = null }
  updateLighting()
  doorGroup.visible = false; ui.viewbar.hidden = true; controls.enabled = false
  houseGroup.scale.setScalar(1)
  ui.doorInfo.innerHTML = ''
  if (doorOpen) setDoorOpen(false)
  updateOpenUi()
  ;['step2', 'step4', 'step5'].forEach((s) => markStep(s, false))

  const blob = typeof src === 'string' ? await (await fetch(src)).blob() : src
  const url = URL.createObjectURL(blob)
  const img = new Image()
  img.src = url
  await img.decode()
  URL.revokeObjectURL(url)
  state.lens = await readLens(blob).catch(() => null)
  const scale = Math.min(1, 1600 / Math.max(img.naturalWidth, img.naturalHeight))
  const cv = document.createElement('canvas')
  cv.width = Math.round(img.naturalWidth * scale); cv.height = Math.round(img.naturalHeight * scale)
  cv.getContext('2d', { willReadFrequently: true })!.drawImage(img, 0, 0, cv.width, cv.height)
  const tex = new THREE.CanvasTexture(cv)
  tex.colorSpace = THREE.SRGBColorSpace
  tex.anisotropy = 8
  const small = document.createElement('canvas')
  small.width = 256; small.height = Math.round((256 * cv.height) / cv.width)
  const sctx = small.getContext('2d')!
  sctx.filter = 'blur(10px)'
  sctx.drawImage(cv, -20, -20, small.width + 40, small.height + 40)
  const blur = new THREE.CanvasTexture(small)
  blur.colorSpace = THREE.SRGBColorSpace
  state.photoSeq++
  state.plate?.texture?.dispose(); state.plate = null
  ;(window as any).__plateReady = false
  ui.plateStatus.textContent = ''
  state.photo?.texture.dispose(); state.photo?.blur.dispose()
  state.photo = { canvas: cv, w: cv.width, h: cv.height, texture: tex, blur }
  photoMat.map = tex; photoMat.needsUpdate = true
  seamMat.map = tex; seamMat.needsUpdate = true
  state.photoAspect = cv.width / cv.height
  ui.photoStatus.textContent = `${img.naturalWidth} × ${img.naturalHeight} px`
  // Lens: from the photo's EXIF (35 mm-equivalent focal) when it has one, else the default. Per photo.
  const lensExif = lensFromExif(state.lens, cv.width, cv.height)
  const lensVal = lensExif !== undefined ? Math.min(1.6, Math.max(0.5, lensExif)) : 0.8
  ui.lens.value = lensVal.toFixed(2)
  ui.lensInfo.textContent = lensExif !== undefined
    ? `Lens from the photo: ${state.lens!.f35} mm equivalent${state.lens!.model ? ` (${state.lens!.model})` : ''}${lensVal !== lensExif ? ', limited to the slider range' : ''}.`
    : 'The photo has no lens data; using the default (typical phone camera). Adjust if the perspective looks off.'
  if (ui.photoLight.checked) ui.exposure.value = '1'
  syncOutputs()
  markStep('step1', true)
  layout(); photoView()

  // Show the flat photo straight away while depth runs
  state.depth = null
  if (houseMesh) { houseGroup.remove(houseMesh); houseMesh = null }
  if (backPlane) { houseGroup.remove(backPlane); backPlane = null }
  const flatMat = new THREE.MeshBasicMaterial({ map: tex, toneMapped: false })
  const flat = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), flatMat)
  const { f } = intrinsics()
  flat.scale.set((cv.width / f) * 3, (cv.height / f) * 3, 1); flat.position.z = -3
  houseGroup.add(flat)

  ui.busy.textContent = 'Estimating depth…'
  const t0 = performance.now()
  const depth = await runDepth(cv)
  houseGroup.remove(flat); flat.geometry.dispose(); flatMat.dispose()
  state.depth = depth
  const tDepth = performance.now() - t0
  const t1 = performance.now()
  state.pixels = photoPixels(cv)
  const layer = buildBgLayer(depth, cv)
  const tBg = performance.now() - t1
  const t2 = performance.now()
  state.sharp = sharpenDepth(depth, cv)
  // The background layer must stay behind the photo surface. Snapping moves some edge pixels farther than the raw
  // depth the layer was built from, so clamp it to the sharpened depth too (min over a 1-pixel neighbourhood, because
  // the layer is sampled bilinear and the photo mesh nearest at edges). Farther = smaller disparity.
  const sharpMin = minFilter(state.sharp.data, depth.w, depth.h, 1)
  for (let i = 0; i < layer.disp.length; i++) if (sharpMin[i] < layer.disp[i]) layer.disp[i] = sharpMin[i]
  const tEdges = performance.now() - t2
  const bgTex = new THREE.CanvasTexture(layer.canvas)
  bgTex.colorSpace = THREE.SRGBColorSpace
  state.bg = { layer, texture: bgTex, ai: null, aiError: null }
  runAiFill(state.bg)
  ui.depthStatus.textContent = `Depth ready in ${(tDepth / 1000).toFixed(1)} s (${depth.w}×${depth.h}, ${depthDevice}); background layer ${Math.round(tBg)} ms, edges ${Math.round(tEdges)} ms`
  markStep('step2', true)
  buildHouse()
  ui.busy.hidden = true

  state.corners = presetCorners ? presetCorners.map((c) => ({ ...c })) : []
  if (presetCorners) { updateCornerUi(); await placeDoor() } else setEditing(true)
  ;(window as any).__ready = true
}

// ---- Hidden-area fill (background layer colour) ----
// 'classic' = row mirroring + push-pull (deterministic, bgLayer.ts); 'ai' = MI-GAN inpainting (inpaint.ts).
// Only the colour of areas the photo never saw differs; the photo's own pixels and all geometry are the same.
function bgTexture() {
  const b = state.bg!
  return ui.fill.value === 'ai' && b.ai ? b.ai.texture : b.texture
}
function applyFill() {
  const b = state.bg
  if (b && bgMat.map !== bgTexture()) { bgMat.map = bgTexture(); bgMat.needsUpdate = true }
  const holes = b ? b.layer.hole.reduce((a, v) => a + v, 0) / b.layer.hole.length : 0
  ui.fillStatus.textContent = !b ? ''
    : ui.fill.value !== 'ai' ? `Extended from neighbouring pixels (${Math.round(holes * 100)}% of the picture is hidden-area fill).`
    : b.ai ? `AI fill ready in ${(b.ai.ms / 1000).toFixed(1)} s (${b.ai.device}), ${Math.round(holes * 100)}% of the picture. Areas the photo never saw are AI guesses.`
    : b.aiError ? `AI fill failed (${b.aiError}); showing the extended fill.`
    : 'AI fill running… showing the extended fill until it is ready.'
}
async function runAiFill(b: NonNullable<typeof state.bg>) {
  applyFill()
  try {
    const r = await inpaint(b.layer.photoSmall, b.layer.hole)
    const tex = new THREE.CanvasTexture(r.canvas)
    tex.colorSpace = THREE.SRGBColorSpace
    if (state.bg !== b) { tex.dispose(); return } // a newer photo has replaced this one
    b.ai = { texture: tex, device: r.device, ms: r.ms }
  } catch (e) {
    console.warn('AI fill failed', e)
    if (state.bg !== b) return
    b.aiError = e instanceof Error ? e.message : String(e)
  }
  applyFill()
  ;(window as any).__fillReady = true
}
ui.fill.onchange = applyFill

let depthPipe: any = null
let depthDevice = ''
env.allowRemoteModels = false
env.allowLocalModels = true
env.localModelPath = '/models/'
;(env.backends.onnx as any).wasm.wasmPaths = { mjs: ortMjsUrl, wasm: ortWasmUrl }
async function getPipe() {
  if (depthPipe) return depthPipe
  const tries: [string, string][] = (navigator as any).gpu ? [['webgpu', 'fp16'], ['wasm', 'q8']] : [['wasm', 'q8']]
  for (const [device, dtype] of tries) {
    try {
      depthPipe = await ortSerial(() => pipeline('depth-estimation', 'onnx-community/depth-anything-v2-small', { device, dtype } as any)) // see ortQueue.ts
      depthDevice = `${device} ${dtype}`
      return depthPipe
    } catch (e) { console.warn('depth pipeline failed on', device, e) }
  }
  throw new Error('No depth backend')
}
async function runDepth(cv: HTMLCanvasElement) {
  const pipe = await getPipe()
  // Model input is 518 px anyway; a 1024 px copy keeps the upsampled output small
  const s = Math.min(1, 1024 / Math.max(cv.width, cv.height))
  const c2 = document.createElement('canvas')
  c2.width = Math.round(cv.width * s); c2.height = Math.round(cv.height * s)
  c2.getContext('2d')!.drawImage(cv, 0, 0, c2.width, c2.height)
  const blob: Blob = await new Promise((r) => c2.toBlob((b) => r(b!), 'image/jpeg', 0.92))
  const url = URL.createObjectURL(blob)
  const img = await RawImage.fromURL(url)
  const out: any = await ortSerial(() => pipe(img)) // one onnxruntime run at a time (ortQueue.ts)
  URL.revokeObjectURL(url)
  const t = out.predicted_depth
  const [h, w] = t.dims.slice(-2)
  const data = Float32Array.from(t.data as ArrayLike<number>)
  const sorted = Float32Array.from(data).sort()
  return { data, w, h, lo: sorted[Math.floor(sorted.length * 0.01)], hi: sorted[Math.floor(sorted.length * 0.995)] }
}

// ---- View controls ----
function syncOutputs() {
  $('depthRangeOut').textContent = `${Number(ui.depthRange.value).toFixed(1)}× near`
  $('lensOut').textContent = Number(ui.lens.value).toFixed(2)
  $('exposureOut').textContent = Number(ui.exposure.value).toFixed(2)
  renderer.toneMappingExposure = Number(ui.exposure.value)
}
// Depth/lens change the geometry the opening was measured on: re-measure and re-fit, keeping the user's pose
const remeasure = () => {
  syncOutputs()
  if (!state.depth) return
  if (state.placed && door) { opening = measureOpening(); fitDoor(false) } else buildHouse()
}
ui.depthRange.oninput = remeasure
ui.lens.oninput = () => { remeasure(); if (!state.placed) photoView() }
ui.cutEdges.onchange = () => recarveNow()
ui.sharpen.onchange = () => recarveNow() // ensureBase's key includes the switch
ui.exposure.oninput = syncOutputs
ui.showDoor.onchange = () => { doorGroup.visible = state.placed && ui.showDoor.checked && !state.editing; recarveNow() }
ui.contactShadow.onchange = () => door?.shadows.forEach((s) => (s.visible = ui.contactShadow.checked))
ui.depthView.onchange = () => {
  if (!houseMesh) return
  const g = houseMesh.geometry
  g.setAttribute('color', new THREE.BufferAttribute(ui.depthView.checked ? g.userData.depthColors : g.userData.shade, 3))
  houseMesh.material = houseMaterials()
  if (bgMesh) bgMesh.visible = !ui.depthView.checked
}
ui.photoLight.onchange = () => {
  if (ui.photoLight.checked) ui.exposure.value = '1' // calibrated; the slider is a trim on top
  updateLighting()
  syncOutputs()
}
ui.sun.onchange = applySun
ui.sunAz.oninput = ui.sunEl.oninput = ui.sunStrength.oninput = applySun
$('viewPhoto').onclick = () => goView(0, 1)
$('viewLeft').onclick = () => goView(-12, 0.95, -2)
$('viewRight').onclick = () => goView(12, 0.95, -2)
$('viewClose').onclick = () => goView(6, 0.55, -2)

ui.file.onchange = () => {
  const f = ui.file.files?.[0]
  if (!f) return
  document.querySelectorAll('.samples button').forEach((b) => b.classList.remove('on'))
  loadPhoto(f, null)
}
for (const s of SAMPLES) {
  const b = document.createElement('button')
  b.title = `${s.label} — ${s.credit}`
  b.innerHTML = `<img src="${s.url}" alt="${s.label}">`
  b.onclick = () => {
    document.querySelectorAll('.samples button').forEach((x) => x.classList.remove('on'))
    b.classList.add('on')
    loadPhoto(s.url, s.corners)
  }
  ui.samples.appendChild(b)
}

// ---- Hooks for the screenshot probe ----
Object.assign(window as any, {
  __state: state, __pose: pose,
  __loadSample: (id: string) => (document.querySelectorAll('.samples button')[SAMPLES.findIndex((s) => s.id === id)] as HTMLButtonElement).click(),
  __selectModel: async (id: string) => { ui.model.value = id; const m = MODELS.find((x) => x.id === id)!; await loadDoorModel(m.url, m.label) },
  __setPose: (p: Partial<typeof pose>) => { Object.assign(pose, p); applyPose(); recarveNow() },
  // Show only some layers, to check them one by one: 'photo' (incl. seams), 'bg' (background layer), 'back' (blurred plane)
  __layers: (on: { photo?: boolean; bg?: boolean; back?: boolean }) => {
    if (houseMesh && on.photo !== undefined) houseMesh.visible = on.photo
    if (bgMesh && on.bg !== undefined) bgMesh.visible = on.bg
    if (backPlane && on.back !== undefined) backPlane.visible = on.back
    return { bgTriangles: bgMesh ? (bgMesh.geometry.index!.count / 3) : 0, fgShare: state.bg?.layer.fgShare }
  },
  // Hidden-area fill: 'classic' | 'ai'. Returns the state; `__fillReady` turns true once the AI fill finished or failed.
  __fill: (mode?: 'classic' | 'ai') => {
    if (mode) { ui.fill.value = mode; applyFill() }
    const b = state.bg
    return { mode: ui.fill.value, ai: b?.ai ? { device: b.ai.device, ms: Math.round(b.ai.ms) } : null, aiError: b?.aiError ?? null, showing: b && bgMat.map === b.ai?.texture ? 'ai' : 'classic' }
  },
  // Sharpened depth edges for the photo mesh on/off; returns the share of depth pixels that were snapped
  __sharpen: (on?: boolean) => {
    if (on !== undefined) { ui.sharpen.checked = on; recarveNow() }
    return { on: ui.sharpen.checked, edgeShare: state.sharp?.edgeShare ?? null }
  },
  // Mockup experiment: plate = URL of a clean-plate image (same framing as the photo), null = back to the photo;
  // interior = URL of a picture to stand behind the door, null = the flat dark hollow; gain = its brightness.
  // Returns the new door's front-face quad in photo coordinates (0..1, y down), for building the plate's mask.
  __mockup: async (o: { plate?: string | null; interior?: string | null; gain?: number } = {}) => {
    if (o.plate !== undefined) {
      mock.plate?.dispose(); mock.plate = o.plate ? await loadTexture(o.plate) : null
    }
    if (o.interior !== undefined) { mock.interior?.dispose(); mock.interior = o.interior ? await loadTexture(o.interior) : null }
    if (o.gain !== undefined) mock.gain = o.gain
    recarveNow()
    return { quad: currentCarve()?.quad ?? null, photo: state.photo ? { w: state.photo.w, h: state.photo.h } : null }
  },
  // Finished look: clean plate / trim on-off, interior by id ('' = dark). Returns the plate's state.
  // `__plateReady` turns true once the removal finished or failed for the current photo + corners.
  __look: async (o: { clean?: boolean; trim?: boolean; interior?: string } = {}) => {
    if (o.trim !== undefined) ui.trim.checked = o.trim
    if (o.interior !== undefined) { ui.interior.value = o.interior; await setInterior(o.interior) }
    if (o.clean !== undefined) { ui.cleanPlate.checked = o.clean; ui.cleanPlate.onchange!(new Event('change')) } else recarveNow()
    const sp = state.plate?.plate
    return { ready: !!sp, error: state.plate?.error ?? null, device: sp?.device, ms: sp ? Math.round(sp.ms) : null, removedShare: sp?.removedShare, fgShare: sp?.fgShare,
      trim: sp?.trim ? { left: sp.trim.left, right: sp.trim.right, top: sp.trim.top, gapL: sp.trim.gapL, gapR: sp.trim.gapR, gapT: sp.trim.gapT, over: sp.trim.over } : null,
      showing: photoMat.map === state.photo?.texture ? 'photo' : 'plate', interior: ui.interior.value }
  },
  // Trim detection only (no removal), for checking it quickly on the current photo + corners
  __trim: () => {
    const p = state.photo!, d = state.depth!
    const q = state.corners.map((c) => ({ x: c.x * p.w, y: c.y * p.h }))
    const { fg, trim } = analyse(p.canvas, q, (u, v) => Math.min(1, Math.max(0, (disparityAt(u, v) - d.lo) / (d.hi - d.lo))))
    return { fgPixels: fg.reduce((a, v) => a + v, 0), trim: trim && { ...trim, header: !!trim.header, profL: trim.profL.length, profR: trim.profR.length } }
  },
  // Render the current view at the photo's own resolution (or `width`) and return a PNG data URL
  __renderAt: (width?: number) => {
    const p = state.photo!
    const w = Math.round(width ?? p.w), h = Math.round((w * p.h) / p.w)
    const pr = renderer.getPixelRatio()
    renderer.setPixelRatio(1); renderer.setSize(w, h, false)
    camera.aspect = w / h; camera.updateProjectionMatrix()
    renderer.render(scene, camera)
    const url = renderer.domElement.toDataURL('image/png')
    renderer.setPixelRatio(pr); layout()
    return url
  },
  __setLighting: (photo: boolean) => { ui.photoLight.checked = photo; ui.photoLight.onchange!(new Event('change')) },
  __setSun: (o: { on?: boolean; az?: number; el?: number; strength?: number }) => {
    if (o.on !== undefined) ui.sun.checked = o.on
    if (o.az !== undefined) ui.sunAz.value = String(o.az)
    if (o.el !== undefined) ui.sunEl.value = String(o.el)
    if (o.strength !== undefined) ui.sunStrength.value = String(o.strength)
    applySun()
  },
  __light: () => {
    const l = state.light
    if (!l) return null
    return { skyScale: l.skyScale, skyFrom: l.skyFrom, wallPoints: l.wallPoints, gain: l.gain, gainFrom: l.gainFrom, diag: l.diag, centreLum: l.centreLum, ms: Math.round(l.ms), sky: l.sky, ground: l.ground, horizon: l.horizon, occ: Array.from(l.occ), fgShare: state.bg?.layer.fgShare, lens: ui.lens.value }
  },
  __setOpen: (open: boolean, instant = false) => {
    setDoorOpen(open)
    if (instant && door?.action) { door.mixer.update(10) }
  },
  __view: (dAz: number, distScale = 1, dPol = 0) => {
    if (!orbit0) return
    tween = null
    const s = new THREE.Spherical(orbit0.dist * distScale, orbit0.pol + THREE.MathUtils.degToRad(dPol), orbit0.az + THREE.MathUtils.degToRad(dAz))
    camera.position.copy(new THREE.Vector3().setFromSpherical(s).add(controls.target))
    camera.lookAt(controls.target)
  },
})

// ---- Loop ----
const clock = new THREE.Clock()
renderer.setAnimationLoop(() => {
  const dt = clock.getDelta()
  const t = clock.elapsedTime
  door?.mixer.update(dt)
  if (tween) {
    const a = Math.min(1, (performance.now() - tween.t0) / tween.dur)
    const e = a < 0.5 ? 2 * a * a : 1 - Math.pow(-2 * a + 2, 2) / 2
    const s = new THREE.Spherical(
      tween.from.radius + (tween.to.radius - tween.from.radius) * e,
      tween.from.phi + (tween.to.phi - tween.from.phi) * e,
      tween.from.theta + (tween.to.theta - tween.from.theta) * e,
    )
    camera.position.copy(new THREE.Vector3().setFromSpherical(s).add(controls.target))
    camera.lookAt(controls.target)
    if (a >= 1) tween = null
  } else if (ui.sway.checked && orbit0 && !state.editing) {
    const s = new THREE.Spherical(orbit0.dist * 0.92, orbit0.pol - 0.03, orbit0.az + Math.sin(t * 0.7) * THREE.MathUtils.degToRad(9))
    camera.position.copy(new THREE.Vector3().setFromSpherical(s).add(controls.target))
    camera.lookAt(controls.target)
  } else if (controls.enabled) controls.update()
  // Seams are exact only from the photo's own viewpoint (the camera at the origin): fade them as the view moves away
  const dev = fit ? camera.position.length() / fit.center.length() : 0
  seamMat.opacity = 1 - THREE.MathUtils.smoothstep(dev, 0.004, 0.03)
  seamMat.visible = seamMat.opacity > 0.01
  renderer.render(scene, camera)
})

syncOutputs()
syncPoseUi()
applySun()
layout()
// Starter model first, then the first sample photo (placement waits for both)
loadInteriorList()
loadDoorModel(MODELS[0].url, MODELS[0].label).then(() => (window as any).__loadSample('quebec'))
