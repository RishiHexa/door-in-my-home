"""Curated interior backdrops (behind the door glass / through the open door), FLUX.1-schnell (Apache-2.0) Space."""
import shutil, time
from gradio_client import Client
c = Client("black-forest-labs/FLUX.1-schnell", verbose=False)
BASE = ("Photograph taken from just outside an open front door, looking straight into the entrance hall of a house at eye level, "
        "symmetrical one-point perspective, the hallway recedes into the distance. No people, no text, no door frame in view. ")
STYLES = {
    "warm": "Traditional home: warm honey oak hardwood floor, beige walls, white wainscoting, a wooden staircase on the right, a small console table with a lamp, warm tungsten light, cozy.",
    "bright": "Modern home: light oak floor, white walls, bright soft daylight from a window at the end of the hall, a slim bench and a round mirror, minimal and airy.",
    "classic": "Classic home: dark walnut floor with a runner rug, muted grey-green walls, framed pictures, a staircase with white balusters, soft evening lamp light.",
}
for name, s in STYLES.items():
    t0 = time.time()
    res, seed = c.predict(BASE + s, 11, False, 768, 1024, 4, api_name="/infer")
    path = res["path"] if isinstance(res, dict) else res
    shutil.copy(path, f"out/interior_{name}.webp")
    print(name, f"{time.time() - t0:.1f}s")
