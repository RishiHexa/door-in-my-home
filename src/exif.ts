// Minimal JPEG EXIF reader: only the lens fields used to set the camera model's focal length.
// Display only: the lens sets the 3D photo's perspective, it never feeds a measurement.

export type LensInfo = { f35?: number; focalMm?: number; make?: string; model?: string }

export async function readLens(src: Blob): Promise<LensInfo | null> {
  const buf = new DataView(await src.slice(0, 256 * 1024).arrayBuffer())
  if (buf.byteLength < 4 || buf.getUint16(0) !== 0xffd8) return null // not a JPEG
  let i = 2
  while (i + 4 <= buf.byteLength) {
    if (buf.getUint8(i) !== 0xff) return null
    const marker = buf.getUint8(i + 1)
    const len = buf.getUint16(i + 2)
    if (marker === 0xda || marker === 0xd9) return null // image data started: no EXIF
    if (marker === 0xe1 && i + 10 <= buf.byteLength && buf.getUint32(i + 4) === 0x45786966 /* "Exif" */) {
      return parseTiff(buf, i + 10, Math.min(buf.byteLength, i + 2 + len))
    }
    i += 2 + len
  }
  return null
}

function parseTiff(v: DataView, t0: number, end: number): LensInfo | null {
  if (t0 + 8 > end) return null
  const le = v.getUint16(t0) === 0x4949
  const u16 = (o: number) => v.getUint16(t0 + o, le)
  const u32 = (o: number) => v.getUint32(t0 + o, le)
  const ok = (o: number, n: number) => t0 + o + n <= end
  const out: LensInfo = {}
  const ascii = (o: number, n: number) => {
    if (!ok(o, n)) return undefined
    let s = ''
    for (let k = 0; k < n; k++) { const c = v.getUint8(t0 + o + k); if (!c) break; s += String.fromCharCode(c) }
    return s.trim() || undefined
  }
  const readIfd = (off: number, onTag: (tag: number, type: number, count: number, valOff: number) => void) => {
    if (!ok(off, 2)) return
    const n = u16(off)
    for (let k = 0; k < n; k++) {
      const e = off + 2 + k * 12
      if (!ok(e, 12)) return
      onTag(u16(e), u16(e + 2), u32(e + 4), e + 8)
    }
  }
  let exifIfd = 0
  readIfd(u32(4), (tag, _type, count, vo) => {
    if (tag === 0x8769) exifIfd = u32(vo)
    if (tag === 0x010f) out.make = ascii(count > 4 ? u32(vo) : vo, count)
    if (tag === 0x0110) out.model = ascii(count > 4 ? u32(vo) : vo, count)
  })
  if (exifIfd) {
    readIfd(exifIfd, (tag, type, _count, vo) => {
      if (tag === 0xa405 && type === 3) { const f = u16(vo); if (f > 0) out.f35 = f } // FocalLengthIn35mmFilm
      if (tag === 0x920a && type === 5) { // FocalLength (RATIONAL)
        const p = u32(vo); if (ok(p, 8)) { const den = u32(p + 4); if (den) out.focalMm = u32(p) / den }
      }
    })
  }
  return out.f35 || out.focalMm || out.make ? out : null
}

// 35 mm-equivalent focal is defined against the 36 × 24 mm frame's diagonal (43.27 mm).
// Returns focal / long side, the unit of the "Lens" slider. Undefined when the photo doesn't say.
export function lensFromExif(info: LensInfo | null, w: number, h: number): number | undefined {
  if (!info?.f35) return undefined
  return (info.f35 / Math.hypot(36, 24)) * Math.hypot(w, h) / Math.max(w, h)
}
