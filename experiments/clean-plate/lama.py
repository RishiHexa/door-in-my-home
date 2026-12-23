"""LaMa removal via the public IOPaint Space. python lama.py <image> <mask(white=fill)> <out>"""
import base64, sys, time, io, requests
from PIL import Image
img, mask, out = sys.argv[1:4]
b64 = lambda p: base64.b64encode(open(p, 'rb').read()).decode()
t0 = time.time()
r = requests.post('https://sanster-iopaint-lama.hf.space/api/v1/inpaint', json={
    'image': b64(img), 'mask': b64(mask), 'hd_strategy': 'Original', 'sd_seed': 7,
}, timeout=600)
print(r.status_code, r.headers.get('content-type'), f'{time.time() - t0:.1f}s')
if r.status_code != 200: print(r.text[:800]); sys.exit(1)
Image.open(io.BytesIO(r.content)).convert('RGB').save(out)
