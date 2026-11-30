# -*- coding: utf-8 -*-
"""
只从 Flow 生成图里取「睫毛/眼睑线」的形状，其余全部用原图像素。
- 原眼区：用周围肤色扩散填充（保留刘海）
- 眼线：从生成图提取深色笔画，按质心对齐后贴回，颜色取原图睫毛色
这样不会带入生成图的腮红/肤色/脸型差异。
"""
import sys, os
import numpy as np
import cv2
from PIL import Image, ImageDraw

REF = "projects/avatar-7d35df5f/source.png"
EYES = [(437, 822), (845, 824)]   # left and right eye centers in source coords
ERX, ERY = 132, 124


def load_ref():
    im = np.array(Image.open(REF).convert("RGB")).astype(np.float32)
    a = np.array(Image.open(REF).convert("RGBA"))[..., 3]
    return im, a


def ref_eye_mask(ref):
    """眼眶用椭圆界定（覆盖虹膜+眼白+睫毛），比形态学检测稳定"""
    h, w = ref.shape[:2]
    m = np.zeros((h, w), np.uint8)
    for cx, cy in EYES:
        cv2.ellipse(m, (cx, cy), (ERX, ERY), 0, 0, 360, 255, -1)
    m = cv2.dilate(m, np.ones((9, 9), np.uint8))
    return m


def hair_mask(ref):
    r, g, b = ref[:, :, 0], ref[:, :, 1], ref[:, :, 2]
    hm = (((b - r) > 45) & (b > 90)).astype(np.uint8)
    hm = cv2.morphologyEx(hm, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    # exclude the iris (blue and bright, but inside the eye area)
    n, lab, st, _ = cv2.connectedComponentsWithStats(hm, 8)
    for i in range(1, n):
        x, y, w0, h0 = st[i, :4]
        for cx, cy in EYES:
            if x > cx - 140 and x + w0 < cx + 140 and y > cy - 130 and y + h0 < cy + 130:
                hm[lab == i] = 0
                break
    gray = cv2.cvtColor(ref.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    ins = np.zeros(hm.shape, np.uint8)
    for cx, cy in EYES:
        cv2.ellipse(ins, (cx, cy), (ERX + 14, ERY + 14), 0, 0, 360, 255, -1)
    hm[(ins > 0) & (gray < 88)] = 0
    return cv2.GaussianBlur(hm.astype(np.float32), (0, 0), 1.6)[..., None]


def fill_skin(ref, mask, hair):
    """局部扩散填充：以纯肤色为初值，迭代取邻域均值，得到原图的光影过渡"""
    out = ref.copy()
    m = (mask > 0).astype(np.uint8)
    skin = np.median(ref[860:905, 600:680].reshape(-1, 3), axis=0)
    for cx, cy in EYES:
        y0, y1 = max(0, cy - 150), min(ref.shape[0], cy + 150)
        x0, x1 = max(0, cx - 165), min(ref.shape[1], cx + 165)
        sub = out[y0:y1, x0:x1].copy()
        sm = m[y0:y1, x0:x1]
        if sm.sum() == 0:
            continue
        sub[sm > 0] = skin
        for _ in range(400):
            blur = cv2.blur(sub, (3, 3))
            sub[sm > 0] = blur[sm > 0]
        out[y0:y1, x0:x1] = sub
    soft = cv2.GaussianBlur((m * 255).astype(np.uint8), (0, 0), 2.5).astype(np.float32)[..., None] / 255
    out = ref * (1 - soft) + out * soft
    hb = hair[..., 0:1]
    out = out * (1 - hb) + ref * hb
    return np.clip(out, 0, 255)


def extract_lash(gen, ref):
    """从生成图提取眼睑/睫毛深色笔画，并按质心对齐到原图眼位"""
    h, w = ref.shape[:2]
    if gen.shape[:2] != (h, w):
        gen = cv2.resize(gen, (w, h), interpolation=cv2.INTER_LANCZOS4)
    gray = cv2.cvtColor(gen, cv2.COLOR_RGB2GRAY)
    lash_all = np.zeros((h, w), np.uint8)
    for cx, cy in EYES:
        y0, y1 = max(0, cy - 110), min(h, cy + 100)
        x0, x1 = max(0, cx - 140), min(w, cx + 140)
        sub = (gray[y0:y1, x0:x1] < 95).astype(np.uint8)
        sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(sub, 8)
        if n <= 1:
            continue
        areas = st[1:, 4]
        best = 1 + int(np.argmax(areas))
        piece = np.zeros_like(sub)
        piece[lab == best] = 1
        lash_all[y0:y1, x0:x1] = np.maximum(lash_all[y0:y1, x0:x1], piece * 255)
    return lash_all


def align_lash(lash, ref, mode="none"):
    """生成图与原图构图已对齐（ECC≈单位变换），默认不做位移；
    如需微调，用 mode='center' 把眼线质心对到眼睛中心。"""
    if mode == "none":
        return lash
    h, w = lash.shape
    out = np.zeros_like(lash)
    for cx, cy in EYES:
        y0, y1 = max(0, cy - 130), min(h, cy + 120)
        x0, x1 = max(0, cx - 160), min(w, cx + 160)
        sub = lash[y0:y1, x0:x1]
        ys, xs = np.where(sub > 0)
        if len(xs) < 50:
            continue
        gy, gx = ys.mean() + y0, xs.mean() + x0
        dx, dy = int(round(cx - gx)), int(round(cy - 12 - gy))
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        moved = cv2.warpAffine(sub, M, (sub.shape[1], sub.shape[0]), flags=cv2.INTER_NEAREST, borderValue=0)
        out[y0:y1, x0:x1] = np.maximum(out[y0:y1, x0:x1], moved)
    return out


def compose(gen_path, out_path, lash_color=None):
    ref, alpha = load_ref()
    gen = cv2.cvtColor(cv2.imread(gen_path), cv2.COLOR_BGR2RGB).astype(np.float32)
    if gen.shape[:2] != ref.shape[:2]:
        gen = cv2.resize(gen, (ref.shape[1], ref.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    em = ref_eye_mask(ref)
    hm = hair_mask(ref)
    base = fill_skin(ref, em, hm)

    lash = extract_lash(gen, ref)
    lash = align_lash(lash, ref, "none")

    if lash_color is None:
        # take dark pixels inside the eye bbox and skip bluish hair pixels
        region = np.zeros(lash.shape, bool)
        for cx, cy in EYES:
            region[max(0, cy - 120):cy + 110, max(0, cx - 135):cx + 135] = True
        dark_sel = (lash > 0) & region & (ref[:, :, 1] < 80) & ((ref[:, :, 2] - ref[:, :, 0]) < 40)
        lash_color = (np.median(ref[dark_sel], axis=0) if dark_sel.sum() > 200
                      else np.array([58, 32, 40], np.float32))
    print("lash color", lash_color.round(1), "lash px", int((lash > 0).sum()))

    soft = cv2.GaussianBlur(lash, (0, 0), 1.1).astype(np.float32)[..., None] / 255
    out = base * (1 - soft) + lash_color.reshape(1, 1, 3) * soft
    out = np.clip(out, 0, 255)

    # paste back with the source alpha
    rgba = np.dstack([out.astype(np.uint8), alpha])
    Image.fromarray(rgba, "RGBA").save(out_path)
    return out, base


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "exports/incoming/flow_eyes_closed_v2.png"
    dst = sys.argv[2] if len(sys.argv) > 2 else "exports/lash_merged.png"
    out, base = compose(src, dst)
    a = Image.open(REF).convert("RGB")
    b = Image.open(dst).convert("RGB")
    sheet = Image.new("RGB", (3 * 400, 440), "white")
    d = ImageDraw.Draw(sheet)
    for i, (t, im) in enumerate([("reference", a), ("lash-merged", b), ("generated", Image.open(src).convert("RGB"))]):
        sheet.paste(im.resize((400, 400)), (i * 400, 30))
        d.text((i * 400 + 6, 10), t, fill=(0, 0, 0))
    sheet.save("exports/cmp_lash.png")
    z = Image.new("RGB", (3 * 380, 310), "white")
    dz = ImageDraw.Draw(z)
    for i, (t, p) in enumerate([("ref", REF), ("lash-merged", dst), ("gen", src)]):
        im = Image.open(p).convert("RGB").resize((1254, 1254), Image.LANCZOS).crop((290, 690, 990, 970)).resize((380, 145))
        z.paste(im, (i * 380, 30)); dz.text((i * 380 + 6, 10), t, fill=(0, 0, 0))
    z.save("exports/cmp_lash_zoom.png")
    print("done", dst)
