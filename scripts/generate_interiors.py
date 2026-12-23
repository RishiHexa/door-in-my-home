"""Generate the candidate interiors shown behind the new door (once; each must then be approved by hand).

Model: FLUX.1 [schnell] (Black Forest Labs, Apache-2.0: outputs may be used commercially), run on its public
Hugging Face Space. The Space's free anonymous quota is small; set HF_TOKEN (a free Hugging Face account token,
read access is enough) for more.

    pip install gradio_client
    set HF_TOKEN=hf_...            (PowerShell: $env:HF_TOKEN = "hf_...")
    python scripts/generate_interiors.py

Writes public/interiors/<id>.webp and adds each to public/interiors/index.json with "approved": false (existing
entries are kept as they are). The app lists candidates as "(candidate, not approved yet)". To approve one, set its
"approved" to true in index.json; delete the ones you reject (entry and file). Prompts, seed and model go into
public/interiors/PROVENANCE.json.
"""
import json, os, shutil, sys, time
from pathlib import Path
from gradio_client import Client

ROOT = Path(__file__).resolve().parent.parent
DIR = ROOT / "public" / "interiors"
SPACE, MODEL, SEED = "black-forest-labs/FLUX.1-schnell", "FLUX.1 [schnell] (Apache-2.0)", 11
BASE = ("Interior photograph taken from the front doorway of a house, looking straight into the entrance hall at eye level, "
        "one-point perspective down the hall, realistic real-estate photo, natural colours. No people, no text. ")
STYLES = {
    "warm-oak": ("Warm oak hallway", "Warm honey oak floor, cream walls, white wainscoting, wooden staircase on the right, console table with a lamp, warm evening light."),
    "bright-modern": ("Bright modern hallway", "Light oak floor, white walls, bright soft daylight from a window at the end of the hall, slim bench, round mirror, minimal."),
    "classic-runner": ("Classic hall with runner", "Dark walnut floor with a patterned runner rug, muted sage walls, framed pictures, staircase with white balusters, soft lamp light."),
    "farmhouse": ("Farmhouse entry", "Wide plank pine floor, white shiplap walls, black iron light fixture, a woven basket and boots on a mat, bright daylight."),
    "contemporary-grey": ("Contemporary grey", "Large light grey stone tiles, warm grey walls, recessed ceiling lights, a modern sideboard with a vase, an open living room beyond."),
    "craftsman": ("Craftsman hall", "Quarter-sawn oak floor, wood panelled walls in a craftsman style, built-in bench, warm amber light from a pendant."),
}


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    idx_path, prov_path = DIR / "index.json", DIR / "PROVENANCE.json"
    index = json.loads(idx_path.read_text()) if idx_path.exists() else []
    prov = json.loads(prov_path.read_text()) if prov_path.exists() else {}
    have = {e["id"] for e in index}
    client = Client(SPACE, token=os.environ.get("HF_TOKEN") or None, verbose=False)
    for iid, (label, style) in STYLES.items():
        if iid in have:
            print(f"{iid}: already listed, skipped")
            continue
        t0 = time.time()
        try:
            res, seed = client.predict(BASE + style, SEED, False, 768, 1024, 4, api_name="/infer")
        except Exception as e:  # quota, Space down: keep what was made so far
            print(f"{iid}: failed: {str(e)[:200]}")
            break
        src = res["path"] if isinstance(res, dict) else res
        shutil.copy(src, DIR / f"{iid}.webp")
        index.append({"id": iid, "label": label, "file": f"{iid}.webp", "approved": False})
        prov[iid] = {"model": MODEL, "space": SPACE, "seed": seed, "size": [768, 1024], "steps": 4, "prompt": BASE + style,
                     "generated": time.strftime("%Y-%m-%d")}
        idx_path.write_text(json.dumps(index, indent=2) + "\n")
        prov_path.write_text(json.dumps(prov, indent=2) + "\n")
        print(f"{iid}: {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
