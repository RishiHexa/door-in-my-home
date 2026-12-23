# Door in my home (prototype)

A homeowner uploads **one photo** of the front of their house and sees our configured entry door standing in the doorway in 3D. They can turn the view a little, open and close the door, and swap models.

Standalone tool. It is **not** part of the DaVinci frontend and imports nothing from it. It is **display only**: nothing set or measured here is saved, and none of it feeds dimensions, pricing or the BOM.

## Run

```
npm install      # also downloads the depth model (~75 MB), the inpainting model (~28 MB) and LaMa (~208 MB) into public/models
npm run dev      # http://localhost:5241
```

Needs a browser with WebGPU (current Chrome or Edge) for the fast path. It falls back to WebAssembly (slower).

## How it works

1. **Photo → depth.** The lens is read from the photo's EXIF data when it has some (an original phone photo does), which sets the perspective. Otherwise a typical phone lens is assumed. Depth Anything V2 Small (Apache-2.0) runs *in the browser* via transformers.js and estimates how far away every pixel is. The photo never leaves the machine. Takes ~1–2 s once the model is loaded.
2. **Depth → 3D surface.** The photo becomes a 3D surface in Three.js, seen from where the camera stood. From the start view it looks exactly like the photo, and turning the view gives real parallax.
3. **Mark the opening.** The user clicks the 4 outer corners of the existing door frame. A plane is fitted through the depth inside them.
4. **Place the door.** The door GLB (exported by the configurator's `generateSceneGLB`, exterior facing +Z) is fitted at its real proportions inside the marked opening, standing on that plane. The wall behind it is hollowed out, so the old door disappears and an open leaf swings into a dark interior.
5. **Light it like the photo.** The door isn't lit by a studio. Rays from the doorway through the depth scene collect what really surrounds it: sky where the view is open, and the photo's own colours where a porch roof, posts or the recess block the sky. The brightness is calibrated on the wall around the door, and a shade map darkens the parts under a roof or deep in a recess. Glass and paint reflect sky and ground estimated from the photo. Optional sunlight casts the house's own shadows (porch roof, posts) onto the door. A checkbox switches back to the old studio lighting to compare.
6. **Fill what the photo couldn't see.** When the view turns, areas behind posts, trees and porch edges come into view. A background layer continues the surface behind them. Its colour comes from one of two fills (a choice under "View"):
   - **AI inpainting** (default): MI-GAN (MIT, Picsart AI Research) runs once per photo in the browser (about 0.5–3.5 s on WebGPU, about 3 s on CPU) and paints in what is probably behind the foreground objects. The photo never leaves the machine. The extended fill is shown until it is ready.
   - **Extend neighbouring pixels** (no AI): colours are extended from the side that is actually behind (siding and brick courses carry on).

   From the photo's own angle the picture stays the photo either way. The AI fill only changes areas the photo never saw, and those are guesses.

   **Sharp depth edges** (on by default, a checkbox under "View"): the depth model blurs a post into the wall behind it over several pixels, and that blur used to stretch into a sideways smear when the view turned. Pixels on such a blurred edge are now snapped to the post or the wall, whichever their colour matches, so the surface splits cleanly and the fill shows behind. This only affects the 3D surface: the door's fit, the lighting and anything else read from the depth use the original depth.
7. **Finished look** (step 6 in the panel, on by default). Two problems made the "after" picture look wrong: wherever the new door is smaller than the old unit, the old unit still showed around it (half an old sidelite, the old frame, the top of an arched door), and behind the glass and the open leaf was a black box.
   - **Old door removed.** Once the door is placed, the old unit and its trim are removed from the photo and the wall is rebuilt by LaMa (big-lama, Apache-2.0), in the browser, once per photo and set of corners. LaMa continues siding and brick and doesn't invent objects. Plants, posts and bins in front (clearly nearer in the depth map) are kept. The trim is found automatically: a band of even colour just outside the marked corners, on both sides and above.
   - **Trim fitted.** The house's own trim (its real pixels, not AI) is re-cut and drawn around the new door, and follows it when the door moves, is resized or swapped.
   - **Room behind the door.** A picture from a fixed set (`public/interiors/`) stands behind the door. The set is AI-generated once by `scripts/generate_interiors.py` and approved by hand; until then the picker labels candidates as not approved.
   - Generative image models are deliberately not used near the door: one tried in the mockups painted extra sidelites and a different door around the new one (`experiments/clean-plate/`).
   - The rebuilt wall, trim and interior are illustrations. The door is the model's own render, drawn on top, and the lighting still comes from the original photo.
8. **Adjust.** The user can drag the door along the wall, use the arrow keys, or set offset/turn/size with the sliders. Open/close plays the GLB's own `DoorOpen` clip forwards and backwards, the same way the AR viewer does.

Scale is relative: the photo has no real-world size, so the door's own size sets the scale. In the product, the line item's stored unit size would take that role.

## What one photo can and can't do

- **Flat fronts** (door in a wall or on an open porch) look convincing up to about ±12°.
- **Deep recessed entries** (an arched porch) are perfect from the photo's own angle, but turning shows gaps. One photo cannot see behind the porch walls.
- Thin objects in front (posts, railings) smear when the view turns.

## Would a video or more photos help?

Yes, but it means a different technique, not a better input to this one.

| Input | Technique | What changes | Cost |
|---|---|---|---|
| 1 photo (this tool) | Monocular depth | ±12° of believable movement; anything hidden in the photo is missing | Seconds, in the browser |
| 3–10 photos from slightly different spots | Multi-view depth / feed-forward splats | Fills most gaps behind posts and porch walls; ±30° | Seconds to a minute on a server GPU |
| 15–30 s video walking an arc | Camera tracking + Gaussian splat training | Full walk-around of the entrance, deep porches work | 3–10 min on a server GPU, plus bad-capture handling |

Two catches with splats: they need a GPU server (the photos leave the device), and our transmissive door glass hides transparent splats behind it, so the glass would need a special material.

Suggested path: keep one photo as the zero-effort default, and add "scan with a short video" as an optional upgrade for deep porches.

## Files

- `src/main.ts`: the app (depth, mesh, opening fit, door placement, pose, open/close, UI wiring)
- `src/photoLight.ts`: lighting the door from the photo (light probe, shade map, reflections, material patch)
- `src/bgLayer.ts`: background layer behind foreground objects
- `src/inpaint.ts`: AI fill of that layer's hidden areas (MI-GAN via onnxruntime-web)
- `src/depthEdges.ts`: sharpened depth edges for the 3D surface
- `src/cleanPlate.ts`: removing the old door unit (LaMa via onnxruntime-web), trim detection and re-cutting
- `src/ortQueue.ts`: one onnxruntime run at a time across depth, MI-GAN and LaMa (the WebGPU backend rejects overlapping runs)
- `src/exif.ts`: lens from the photo's EXIF
- `public/interiors/`: pictures shown behind the door (`index.json` lists them with an `approved` flag)
- `scripts/generate_interiors.py`: generates the interior candidates (FLUX.1 schnell, Apache-2.0), once
- `experiments/clean-plate/`: the mockups and findings that led to the finished look
- `public/doors/`: `starter-door-sidelite-transom.glb` (configurator export, 2026-12-03) and `sample-door.glb` (the Experience's built-in `sampleGrid`, slab face replaced by a white stand-in because the real face picture needs a login)
- `public/samples/`: two CC0 house photos (see `CREDITS.md`)
- `scripts/setup.mjs`: downloads the depth, inpainting and LaMa models if they are missing (LaMa pinned by revision and SHA-256)

## Known gaps

- No door handle (handle models are served by the backend).
- Pose and size reset on reload. Nothing is stored.
- Lighting is estimated from one photo, so it is a heuristic. The overall level assumes the brighter part of the wall around the door is a light-medium surface. "Door brightness" trims it.
- The sun's direction is set by hand; it isn't detected from the photo.
- Filled-in areas behind objects are guesses. The AI fill continues siding and steps well on an open porch; with a deep porch (Marshall) most of the picture counts as hidden, and it invents structure (a white wall inside the arch). The extended fill still smears large hidden areas.
- Posts smear much less when the view turns, but where a post meets something of the same colour (a white post against snow or a white railing) the edge can't be placed by colour, and a narrower white ribbon remains.
- Finished look: the old-door removal takes about 8–20 s on a desktop CPU the first time per photo (LaMa runs on the CPU in the browser; its WebGPU path fails in the current onnxruntime). The door shows on the plain photo until it is ready.
- Finished look: the trim is only redrawn when a clear band of even colour is found around the marked corners (works on the Quebec sample; Marshall has none). Its legs are drawn from an average cross-section, so detailed mouldings come out flat.
- Finished look: when the view turns, streaks of the old trim can appear next to the new one, because the layer behind foreground objects is still built from the original photo.
- Interiors: until the AI-generated set is generated and approved, the picker shows two Wikimedia photos marked as unapproved placeholders.
- Not tested on phones or touch input.
