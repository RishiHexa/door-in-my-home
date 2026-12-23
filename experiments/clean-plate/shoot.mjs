// Drives the door-in-my-home dev page (port 5241) for the mockup experiment.
// node shoot.mjs <outDir> <jobs.json>
// jobs: [{ sample, model, plate?, interior?, gain?, shots: [{ name, open?, view?: [dAz, dist, dPol], width? }] }]
import puppeteer from 'puppeteer-core'
import fs from 'node:fs'
import path from 'node:path'

const [outDir, jobsFile] = process.argv.slice(2)
const jobs = JSON.parse(fs.readFileSync(jobsFile, 'utf8'))
fs.mkdirSync(outDir, { recursive: true })
async function open() {
const browser = await puppeteer.launch({
  executablePath: 'C:/Program Files/Google/Chrome/Application/chrome.exe',
  headless: true, protocolTimeout: 900000,
  args: ['--use-angle=d3d11', '--ignore-gpu-blocklist', '--enable-unsafe-webgpu'],
  defaultViewport: { width: 1500, height: 1000 },
})
const page = await browser.newPage()
page.on('console', (m) => { if (m.type() === 'error' || m.type() === 'warn') console.log('[page]', m.text()) })
await page.goto('http://localhost:5241/', { waitUntil: 'load' })
await page.waitForFunction(() => window.__ready === true, { timeout: 600000 })
return { browser, page }
}
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

for (const job of jobs) {
  // One browser per job: a second photo load in the same page never reached __ready in these runs (not investigated)
  const { browser, page } = await open()
  await page.evaluate(() => { window.__ready = false; window.__fillReady = false })
  await page.evaluate((id) => window.__selectModel(id), job.model)
  await page.evaluate((id) => window.__loadSample(id), job.sample)
  await page.waitForFunction(() => window.__ready === true, { timeout: 600000 })
  await page.waitForFunction(() => window.__fillReady === true, { timeout: 120000 }).catch(() => console.log('fill not ready after 120 s'))
  console.log(job.sample, 'fill', JSON.stringify(await page.evaluate(() => window.__fill())))
  // Files are served from the scratch dir through a data URL (the page can't read local paths)
  const asData = (f) => (f ? `data:image/${f.endsWith('.png') ? 'png' : 'jpeg'};base64,${fs.readFileSync(f).toString('base64')}` : f)
  const info = await page.evaluate(
    (o) => window.__mockup(o),
    { plate: job.plate === undefined ? undefined : asData(job.plate), interior: job.interior === undefined ? undefined : asData(job.interior), gain: job.gain },
  )
  fs.writeFileSync(path.join(outDir, `${job.sample}_${job.tag ?? 'job'}_info.json`), JSON.stringify(info, null, 1))
  await sleep(1500) // lighting debounce, texture upload
  for (const s of job.shots) {
    await page.evaluate((open) => window.__setOpen(!!open, true), s.open)
    const v = s.view ?? [0, 1, 0]
    await page.evaluate((v) => window.__view(v[0], v[1], v[2]), v)
    await sleep(400)
    const url = await page.evaluate((w) => window.__renderAt(w), s.width)
    fs.writeFileSync(path.join(outDir, `${job.sample}_${s.name}.png`), Buffer.from(url.split(',')[1], 'base64'))
    console.log('wrote', job.sample, s.name)
  }
  await browser.close()
}
