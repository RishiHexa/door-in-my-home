// One onnxruntime-web run at a time, across ALL sessions (depth, MI-GAN, LaMa). The WebGPU backend keeps a single
// "current session": a run that starts while another session's run is in progress fails with "Session already
// started" or "Session mismatch". Seen when the old-door removal, the background fill and a new photo's depth overlap.
// Session creation goes through it as well: two sessions initialising the runtime at once fail ("multiple calls to
// 'initWasm()'").
let chain: Promise<unknown> = Promise.resolve()
export function ortSerial<T>(f: () => Promise<T>): Promise<T> {
  const p = chain.then(f, f)
  chain = p.catch(() => undefined)
  return p
}
