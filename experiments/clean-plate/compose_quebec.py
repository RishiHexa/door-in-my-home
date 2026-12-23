"""Quebec clean plate: LaMa wall (old unit removed) + the house's own casing, re-cut to the new unit's width.
The casing is the photo's real pixels moved, not generated."""
import json
from PIL import Image, ImageFilter
import numpy as np
photo = Image.open('out/quebec_photo.png').convert('RGB')
lama = Image.open('out/quebec_lama_wall2.png').convert('RGB')
mask = Image.open('out/quebec_mask_wall2.png').convert('L')
plate = Image.composite(lama, photo, mask)  # outside the mask: the photo exactly
q = json.load(open('out/quebec_current_info.json'))['quad']
W, H = photo.size
L = round((q[0]['x'] + q[3]['x']) / 2 * W); R = round((q[1]['x'] + q[2]['x']) / 2 * W)
# Old casing, measured on the photo (1322 x 1600): legs x 284-338 / 968-1019, header y 134-197, legs down to y 995
LL, LR, RL, RR, HT, HB, BOT = 294, 337, 970, 1013, 134, 197, 995
HL, HR = 284, 1019  # the header overhangs the legs
gap = 3  # casing inner edge to frame
lw, rw = LR - LL, RR - RL
nl0, nr1 = L - gap - lw, R + gap + rw  # new casing outer edges
def tile(src_box, h):
    # A leg from its average cross-section (per-column median over a clean stretch) with a smooth vertical shading
    # ramp from the same stretch: repeating the strip itself showed brightness bands where the copies meet
    a = np.asarray(photo.crop(src_box)).astype(float)
    prof = np.median(a, axis=0)                      # (w, 3)
    lum = a.mean(axis=(1, 2)); n = len(lum)
    top, bot = lum[: n // 4].mean(), lum[-n // 4:].mean()
    ramp = np.interp(np.arange(h), [0, h - 1], [top, top + (bot - top) * h / n * 0.5]) / prof.mean()
    leg = prof[None, :, :] * ramp[:, None, None]
    rng = np.random.default_rng(0)
    leg += rng.normal(0, 1.2, leg.shape)             # fine grain like the photo's
    return Image.fromarray(np.clip(leg, 0, 255).astype(np.uint8))
legH = BOT - HB
plate.paste(tile((LL, 210, LR, 500), legH), (nl0, HB))
plate.paste(tile((RL, 210, RR, 480), legH), (R + gap, HB))
h0, h1 = nl0 - (LL - HL), nr1 + (HR - RR)
hw = h1 - h0
left = photo.crop((HL, HT, HL + hw // 2, HB)); right = photo.crop((HR - (hw - hw // 2), HT, HR, HB))
plate.paste(left, (h0, HT)); plate.paste(right, (h0 + hw // 2, HT))
# Leg bottoms: the old legs' last 30 px (base/floor contact), moved with them
plate.paste(photo.crop((LL, BOT - 30, LR, BOT)), (nl0, BOT - 30))
plate.paste(photo.crop((RL, BOT - 30, RR, BOT)), (R + gap, BOT - 30))
plate.save('out/quebec_plate.png')
print('new casing x', nl0, nr1, 'door', L, R)
w, h = plate.size
plate.crop((int(.12*w), int(.03*h), int(.88*w), int(.68*h))).save('out/q_plate_view.png')
