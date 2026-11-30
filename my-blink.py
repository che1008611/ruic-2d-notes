"""重绘眨眼差分：合成肤色填充（不 inpaint，防串色）+ 保留刘海 + 同风格睫毛线。

几何实测（source.png 1254x1254）:
  左眼虹膜 bbox x373..505 y744..886 -> 眼心 (437,823)
  右眼虹膜 bbox x782..913 y744..892 -> 眼心 (845,826)
"""
import os, time, math
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter

ID = 'avatar-7d35df5f'
P = os.path.join('projects', ID)
S = 4
src_img = Image.open(os.path.join(P, 'source.png')).convert('RGBA')
W, H = src_img.size
A = np.array(src_img.convert('RGB')).astype(float)
R, G, B = A[:, :, 0], A[:, :, 1], A[:, :, 2]

EYES = [(437, 822), (845, 824)]
ERX, ERY = 134, 126
LASH_C = np.array([14, 18, 40], float)

# bangs/hair: blue and bright, keep as is, but exclude the iris (also blue and bright)
hair = (((B - R) > 45) & (B > 90)).astype(np.uint8)
hair = cv2.morphologyEx(hair, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
n, lab, st, cen = cv2.connectedComponentsWithStats(hair, 8)
for i in range(1, n):
    x, y, w0, h0 = st[i, 0], st[i, 1], st[i, 2], st[i, 3]
    for cx, cy in EYES:
        if x > cx - 145 and x + w0 < cx + 145 and y > cy - 135 and y + h0 < cy + 135:
            hair[lab == i] = 0   # blue blobs inside the eye area are never hair
            break
# dark eyelashes/shadow inside the eye area must not be kept as hair
gray = cv2.cvtColor(A.astype(np.uint8), cv2.COLOR_RGB2GRAY)
inside = np.zeros((H, W), np.uint8)
for cx, cy in EYES:
    cv2.ellipse(inside, (cx, cy), (ERX + 16, ERY + 16), 0, 0, 360, 255, -1)
hair[(inside > 0) & (gray < 88)] = 0
hair_f = cv2.GaussianBlur(hair.astype(float), (0, 0), 1.6)[..., None]

SK_TOP = np.array([246, 219, 208], float)    # slightly darker above the socket
SK_MID = np.array([254, 231, 217], float)    # main skin tone
SK_LOW = np.array([255, 233, 221], float)    # slightly brighter below


def skin_gradient():
    """整图合成一块平滑肤色：上暗下亮，四周略暗"""
    yy = np.linspace(0, 1, H)[:, None, None]
    base = SK_TOP * (1 - yy) + SK_LOW * yy
    base = np.repeat(base, W, axis=1)
    mid = (SK_TOP + SK_MID + SK_LOW) / 3
    return base * 0.55 + mid * 0.45


SKIN = skin_gradient()


def eye_alpha(half):
    """掩版只覆盖真实眼眶（虹膜/眼白/睫毛），不再用大椭圆，避免烘焙出方块灰雾"""
    m = np.zeros((H, W), np.uint8)
    Rr, Gg, Bb = A[:, :, 0], A[:, :, 1], A[:, :, 2]
    iris = ((Bb - Rr) > 45) & (Bb > 90)
    dark = gray < 95
    sclera = (Rr > 225) & (Gg > 225) & (Bb >= Rr - 6)
    for cx, cy in EYES:
        box = np.zeros((H, W), bool)
        box[max(0, cy - 110):cy + 105, max(0, cx - 120):cx + 120] = True
        eye = box & (iris | dark | sclera)
        eye = cv2.morphologyEx(eye.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        eye = cv2.morphologyEx(eye, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n2, lab2, st2, _ = cv2.connectedComponentsWithStats(eye, 8)
        keep = np.zeros((H, W), np.uint8)
        for i in range(1, n2):
            if st2[i, 4] > 900:
                keep[lab2 == i] = 255
        keep = cv2.dilate(keep, np.ones((7, 7), np.uint8))
        keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        m = np.maximum(m, keep)
    if half:
        yy, xx = np.mgrid[0:H, 0:W]
        keep2 = np.zeros((H, W), np.uint8)
        for cx, cy in EYES:
            bound = cy - 4 + 0.0005 * np.clip((xx - cx) ** 2, 0, ERX ** 2)
            keep2 |= ((yy < bound) & (m > 0)).astype(np.uint8) * 255
        m = keep2
    return cv2.GaussianBlur(m, (0, 0), 1.0).astype(float)[..., None] / 255


def compose(half):
    """扩散填充：局部调和插值，得到与原图一致的肤色光影"""
    mfull = (eye_alpha(half)[..., 0] > 0.5).astype(np.uint8)
    out = A.copy()
    for cx, cy in EYES:
        y0, y1 = max(0, cy - 150), min(H, cy + 150)
        x0, x1 = max(0, cx - 170), min(W, cx + 170)
        sub = out[y0:y1, x0:x1].copy()
        m = mfull[y0:y1, x0:x1]
        if m.sum() == 0:
            continue
        known = (m == 0)
        ring = (cv2.dilate(m, np.ones((25, 25), np.uint8)) > 0) & known
        if ring.any():
            med = np.median(sub[ring], axis=0)
            sub[m > 0] = med
        for _ in range(300):
            blur = cv2.blur(sub, (3, 3))
            sub[m > 0] = blur[m > 0]
        out[y0:y1, x0:x1] = sub
    return np.clip(out, 0, 255)


def draw_lid(base_arr, cx, cy, half):
    layer = Image.new('RGBA', (W * S, H * S), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    span = 94 if not half else 90
    y0 = cy + (8 if not half else -2)
    maxth = 15 if not half else 16
    top, bot = [], []
    for i in range(97):
        t = i / 96
        x = cx - span + 2 * span * t
        bow = -12 * math.sin(math.pi * t) ** 0.85
        wt = maxth * (0.10 + 0.90 * math.sin(math.pi * t) ** 0.38)
        top.append((x, y0 + bow - wt / 2))
        bot.append((x, y0 + bow + wt / 2))
    d.polygon([(int(x * S), int(y * S)) for x, y in top + bot[::-1]],
              fill=tuple(int(v) for v in LASH_C) + (255,))
    sign = 1 if cx > 640 else -1
    for dx, ln, ang in [(-8, 15, 0.7), (2, 11, 0.45)]:
        bx = cx + sign * (span - 8 + dx)
        by = y0 + 3
        d.line([(bx * S, by * S), ((bx + sign * ln * 0.7) * S, (by + ln * ang) * S)],
               fill=tuple(int(v) for v in LASH_C) + (255,), width=int(6 * S))
    layer = layer.resize((W, H), Image.LANCZOS)
    arr = np.array(layer).astype(float)
    # never paint over the bangs
    arr[..., 3] *= (1 - hair_f[..., 0])
    rgba = np.dstack([arr[..., :3], arr[..., 3:4]])
    lay = Image.fromarray(rgba.astype(np.uint8), 'RGBA')
    return Image.alpha_composite(Image.fromarray(base_arr.astype(np.uint8)).convert('RGBA'), lay)


folder = os.path.join(P, 'generated', 'blink3-' + str(int(time.time() * 1000)))
os.makedirs(folder, exist_ok=True)
for name, half in [('eyes_half', True), ('eyes_closed', False)]:
    base = compose(half)
    im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8))
    for cx, cy in EYES:
        im = draw_lid(np.array(im), cx, cy, half)
    im.convert('RGBA').save(os.path.join(folder, name + '.png'))
    print('saved', name)

sheet = Image.new('RGB', (3 * 360, 700), 'white')
d = ImageDraw.Draw(sheet)
items = [('open(source)', os.path.join(P, 'source.png')),
         ('half NEW', os.path.join(folder, 'eyes_half.png')),
         ('closed NEW', os.path.join(folder, 'eyes_closed.png'))]
for i, (tag, f) in enumerate(items):
    im = Image.open(f).convert('RGBA').crop((280, 660, 1010, 1010)).resize((350, 336), Image.LANCZOS)
    bg = Image.new('RGBA', (350, 336), (240, 240, 240, 255))
    bg.alpha_composite(im)
    sheet.paste(bg.convert('RGB'), (i * 360, 26))
    d.text((i * 360 + 6, 8), tag, fill=(0, 0, 0))
for i, (tag, f) in enumerate(items):
    im = Image.open(f).convert('RGBA').crop((320, 700, 640, 930)).resize((350, 252), Image.LANCZOS)
    bg = Image.new('RGBA', (350, 252), (240, 240, 240, 255))
    bg.alpha_composite(im)
    sheet.paste(bg.convert('RGB'), (i * 360, 400))
    d.text((i * 360 + 6, 382), tag + ' 1:1 zoom', fill=(0, 0, 0))
sheet.save('exports/blink_compare_v3.png')
print('folder', folder)
