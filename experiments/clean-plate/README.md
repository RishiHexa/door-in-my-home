# Clean-plate mockups (experiment, 2026-12-09)

Question: can AI make the "after" picture make sense to a homeowner, not just patch gaps? Two things were tried on the two sample photos only (both CC0, Wikimedia):

1. **Clean plate**: remove the old door unit and its trim from the photo and rebuild the wall, so nothing of the old unit shows around a new door of a different size. On Quebec, the house's own casing is then re-cut to the new unit's width.
2. **Curated interior**: a fixed interior photo behind the new door instead of the flat dark hollow, seen through the glass and the open leaf.

`mockups.png` shows the app today next to the mockup with the door closed and open. The app renders the mockups itself through the `__mockup` test hook: depth, door fit, lighting and the door are unchanged.

## What was learned

- **FLUX.1 Fill invents product.** When asked to fill the strips beside the new door with siding, it drew two extra sidelites in the new door's style (`out/quebec_raw_flux_7.png`). When asked for a plain wall with no door in view, it drew a different door (`out/quebec_raw_flux_7_wall.png`). A generative fill near the door cannot be trusted not to show the customer a product they did not configure.
- **LaMa removal works.** It continues the siding (Quebec) and the vestibule brick (Marshall) and invents no objects. Masked areas only; the plate is the original photo outside the mask (checked: max difference 0).
- **Trim is deterministic.** The new casing is the photo's real casing pixels: the header is cut to width, and each leg is rebuilt from its median cross-section with a smooth vertical shading. Repeating the strip itself showed brightness bands. Measurements are by eye for this photo; a product version would need the casing detected.
- **The new door is never touched.** In both approaches the door is drawn by the app on top of the plate.
- **Interior photos** make the open door and the glass read as a real house. The two used here are historic houses (museum entrances), fine for judging the effect but not a final set.
- **Not improved:** turned views (`out/quebec_mock_left.png`, `out/quebec_mock_open_left.png`) still smear posts and fill the ground with zigzags. That is the depth and background-layer pipeline, not this experiment. In these runs MI-GAN had failed ("Session already started"), so the classic fill showed.
- **Marshall** needed no trim: the new door fits the old frame's width, so removing the old arched frame leaves the door under a bricked-in arch head. The sheet's middle label says "+ trim" for both rows; on Marshall it is the clean plate only.

## How it was made

Scripts were run from a scratch folder with `out/` beside them; they are kept here as the record, not as tooling.

- `shoot.mjs`: puppeteer drives the dev page (`__selectModel`, `__loadSample`, `__mockup`, `__setOpen`, `__view`, `__renderAt`) and saves renders at photo resolution. It uses one browser per job (see below).
- `plate.py`: FLUX.1 Fill attempts (`black-forest-labs/FLUX.1-Fill-dev` Space; the model is non-commercial, used here as a benchmark only).
- `lama.py`: LaMa through the public IOPaint Space (`Sanster/iopaint-lama`, CPU, ~40-60 s per image). `quebec_trees.py` keeps the potted trees out of the mask.
- `compose_quebec.py`: LaMa wall plus the re-cut casing gives `out/quebec_plate.png`. Marshall's plate is the LaMa output composited into the photo inside `out/marshall_mask_wall.png`.
- `interiors.py`: FLUX.1-schnell attempt for generated interiors. Not used: the free anonymous GPU quota ran out. Hugging Face asks for an account token for more.
- The `linoyts/Qwen-Image-Edit-Inpaint` Space (Apache-2.0 model) refused anonymous use (it requests 240 s of GPU).

## Credits

- `out/interior_hall.jpg`: "City Tavern interior entryway", public domain, https://commons.wikimedia.org/wiki/File:City_Tavern_interior_entryway_(fc5c9d17-360b-46f5-be98-cc9c3a540272).jpg
- `out/interior_stairs.jpg`: "Robert Frost Stone House hallway", CC0, https://commons.wikimedia.org/wiki/File:Robert_Frost_Stone_House_hallway.jpg
- House photos: see `public/samples/CREDITS.md`.
- LaMa: Apache-2.0. FLUX.1 Fill [dev]: FLUX.1 [dev] Non-Commercial License (benchmark only).

## Seen while running (not investigated)

- `inpaint.ts`: when a second photo loads before the first photo's MI-GAN fill finished (the startup Quebec, then `__loadSample`), the fill fails with "Session already started". Two runs share one onnxruntime session.
- In the same page, the third photo load (startup, then two `__loadSample` calls) never reached `__ready` in three attempts. Possibly the same cause.
