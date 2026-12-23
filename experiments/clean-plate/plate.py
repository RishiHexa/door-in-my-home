"""Clean-plate mockups: mask the old door unit (minus the new door), fill it with a hosted inpainting Space,
composite the fill back into the original photo (pixels outside the mask stay the original).

python plate.py <sample> <engine: flux|qwen> <seed> [tag]
Inputs (mock/out): <sample>_current.png (app render with the new door, photo resolution), <sample>_current_info.json
Outputs (mock/out): <sample>_mask.png, <sample>_plate_<engine>_<seed>.png, <sample>_raw_<engine>_<seed>.png
"""
import json, sys, shutil, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from gradio_client import Client, handle_file

ROOT = Path(__file__).parent
OUT = ROOT / "out"
SAMPLES = Path(r"C:/Users/VICTUS/Desktop/Projects/Davinci/Tools/door-in-my-home/public/samples")

# Region of the old unit incl. its trim, in photo coords (0..1, y down); read off the renders by eye
REGION = {
    "quebec": (0.208, 0.078, 0.776, 0.624),   # white casing around the old door + both sidelites
    "marshall": (0.386, 0.428, 0.563, 0.727),  # the old door's arched frame inside the brick arch
}
PROMPT = {
    "quebec": "Photo of a house porch: a new beige entry door with a sidelite and transom, surrounded by a new white painted wood trim casing, "
              "and horizontal sage-green lap siding continuing evenly on both sides of the door up to the trim. Potted small christmas trees beside the door. "
              "Soft winter daylight, realistic photograph, consistent lighting and perspective.",
    "marshall": "Photo of an arched brick entry porch with a new rectangular beige front door. Above the door, the arch is filled with a "
                "white painted wooden arched panel and the door is framed by white wood trim, neatly finished as if professionally installed. "
                "Overcast daylight, realistic photograph, consistent lighting and perspective.",
}
NEG = "blurry, distorted, text, watermark, extra doors, windows, people"


WALL_PROMPT = {
    "quebec": "Photo of a house porch wall: plain horizontal sage-green lap siding boards, evenly spaced, flat wall with nothing on it. "
              "Soft winter daylight, realistic photograph, consistent lighting and perspective.",
    "marshall": "Photo of an arched brick entry porch: the back wall inside the arch is plain dark brown brick, flat, nothing on it. "
                "Overcast daylight, realistic photograph, consistent lighting and perspective.",
}


def build(sample: str, mode: str = "ring"):
    info = json.loads((OUT / f"{sample}_current_info.json").read_text())
    W, H = info["photo"]["w"], info["photo"]["h"]
    x0, y0, x1, y1 = REGION[sample]
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    d.rectangle([x0 * W, y0 * H, x1 * W, y1 * H], fill=255)
    # Never let the model touch the new door: its quad is cut out of the mask
    if mode == "ring": d.polygon([(p["x"] * W, p["y"] * H) for p in info["quad"]], fill=0)
    m.save(OUT / f"{sample}_mask_{mode}.png")
    photo = Image.open(SAMPLES / f"{sample}.jpg").convert("RGB").resize((W, H), Image.LANCZOS)
    render = Image.open(OUT / f"{sample}_current.png").convert("RGB")
    assert render.size == (W, H), (render.size, W, H)
    return photo, render, m


def call(engine: str, render: Image.Image, mask: Image.Image, prompt: str, seed: int):
    tmp = OUT / "tmp"; tmp.mkdir(exist_ok=True)
    rp, mp = tmp / "in.png", tmp / "layer.png"
    render.save(rp)
    layer = Image.merge("RGBA", [mask, mask, mask, mask])  # white + opaque where to fill
    layer.save(mp)
    ed = {"background": handle_file(str(rp)), "layers": [handle_file(str(mp))], "composite": handle_file(str(rp)), "id": None}
    t0 = time.time()
    if engine == "flux":
        c = Client("black-forest-labs/FLUX.1-Fill-dev", verbose=False)
        res, s = c.predict(ed, prompt, seed, False, render.size[0], render.size[1], 30, 28, api_name="/infer")
    else:
        c = Client("linoyts/Qwen-Image-Edit-Inpaint", verbose=False)
        res, s = c.predict(ed, prompt, NEG, seed, False, 1.0, 8, 1.0, False, api_name="/infer")
        if isinstance(res, (list, tuple)): res = res[-1]
    path = res["path"] if isinstance(res, dict) else res
    print(f"{engine} seed {s}: {time.time() - t0:.1f}s -> {path}")
    return Image.open(path).convert("RGB")


def main():
    sample, engine, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    mode = sys.argv[4] if len(sys.argv) > 4 else "ring"
    photo, render, mask = build(sample, mode)
    # "wall": the model sees the original photo (no new door anywhere) and rebuilds a plain wall
    src, prompt = (photo, WALL_PROMPT[sample]) if mode == "wall" else (render, PROMPT[sample])
    raw = call(engine, src, mask, prompt, seed)
    seed = f"{seed}_{mode}"
    raw.save(OUT / f"{sample}_raw_{engine}_{seed}.png")
    raw = raw.resize(photo.size, Image.LANCZOS)
    # Composite: the fill only inside the mask (feathered a few px outward), the original photo everywhere else
    soft = mask.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(2))
    plate = Image.composite(raw, photo, soft)
    plate.save(OUT / f"{sample}_plate_{engine}_{seed}.png")
    a = np.asarray(soft) == 0
    print("outside-mask max diff vs photo:", int(np.abs(np.asarray(plate, int) - np.asarray(photo, int))[a].max()))


if __name__ == "__main__":
    main()
