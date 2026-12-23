from PIL import Image, ImageFilter; import numpy as np
p = np.asarray(Image.open('out/quebec_photo.png').convert('RGB')).astype(int)
m = np.asarray(Image.open('out/quebec_mask_wall.png')) > 0
r, g, b = p[..., 0], p[..., 1], p[..., 2]
tree = ((g - np.maximum(r, b) > 12) | (r - g > 40)) & ~((r + g + b) / 3 > 200)
box = np.zeros_like(m)
box[520:1010, 120:350] = True; box[520:1010, 955:1235] = True
tree &= box
t = Image.fromarray((tree * 255).astype(np.uint8)).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(3))
tree = np.asarray(t) > 0
fill = m & ~tree
print('mask px', m.sum(), 'kept as tree', (m & tree).sum())
Image.fromarray((fill * 255).astype(np.uint8)).save('out/quebec_mask_wall2.png')
