# -*- coding: utf-8 -*-
"""把 Flow 生成的睫毛形状，贴进「真实眼眶掩膜 + 扩散填充」的干净底子。
base 用 my-blink 验证过的算法（真实眼眶检测 + 扩散填充），line 用生成图。"""
import sys, os
import numpy as np
import cv2
from PIL import Image, ImageDraw

REF = "projects/avatar-7d35df5f/source.png"
EYES = [(437, 822), (845, 824)]


def load():
    rgba = np.array(Image.open(REF).convert("RGBA"))
    return rgba[:, :, :3].astype(np.float32), rgba[..., 3]


def eye_alpha(A, half=False):
    H, W = A.shape[:2]
    Rr, Gg, Bb = A[:, :, 0], A[:, :, 1], A[:, :, 2]
    gray = cv2.cvtColor(A.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    iris = ((Bb - Rr) > 45) & (Bb > 90)
    dark = gray < 95
    sclera = (Rr > 225) & (Gg > 225) & (Bb >= Rr - 6)
    m = np.zeros((H, W), np.uint8)
    for cx, cy in EYES:
        box = np.zeros((H, W), bool)
        box[max(0, cy - 105):cy + 100, max(0, cx - 118):cx + 118] = True
        e = (box & (iris | dark | sclera)).astype(np.uint8)
        e = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        e = cv2.morphologyEx(e, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(e, 8)
        keep = np.zeros((H, W), np.uint8)
        for i in range(1, n):
            if st[i, 4] > 900:
                keep[lab == i] = 255
        keep = cv2.dilate(keep, np.ones((7, 7), np.uint8))
        keep = cv2.morphologyEx(keep, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        m = np.maximum(m, keep)
    if half:
        yy, xx = np.mgrid[0:H, 0:W]
        k2 = np.zeros((H, W), np.uint8)
        for cx, cy in EYES:
            bound = cy - 6 + 0.0004 * np.clip((xx - cx) ** 2, 0, 120 ** 2)
            k2 |= ((yy < bound) & (m > 0)).astype(np.uint8) * 255
        m = k2
    return m


def fill(A, mask):
    """归一化卷积填充：只用掩膜外的像素做加权平均，不会把眼白/高光带进来"""
    H, W = A.shape[:2]
    m = (mask > 0).astype(np.float32)
    keep = (1 - m)[..., None]
    sig = 34
    num = cv2.GaussianBlur(A * keep, (0, 0), sig)
    den = cv2.GaussianBlur(keep[:, :, 0], (0, 0), sig)[..., None]
    fillv = num / np.maximum(den, 1e-4)
    out = A.copy()
    mm = m > 0
    out[mm] = fillv[mm]
    soft = cv2.GaussianBlur((m * 255).astype(np.uint8), (0, 0), 3.0).astype(np.float32)[..., None] / 255
    out = A * (1 - soft) + out * soft
    return np.clip(out, 0, 255)


def lash_from(gen, mask, A):
    """在眼眶 bbox 内从生成图取深色眼睑线"""
    H, W = A.shape[:2]
    if gen.shape[:2] != (H, W):
        gen = cv2.resize(gen, (W, H), interpolation=cv2.INTER_LANCZOS4)
    gray = cv2.cvtColor(gen.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    lash = np.zeros((H, W), np.uint8)
    ys, xs = np.where(mask > 0)
    for cx, cy in EYES:
        y0, y1 = max(0, cy - 62), min(H, cy + 78)
        x0, x1 = max(0, cx - 130), min(W, cx + 130)
        sub = (gray[y0:y1, x0:x1] < 100).astype(np.uint8)
        sub = cv2.morphologyEx(sub, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        sub = cv2.morphologyEx(sub, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(sub, 8)
        if n <= 1:
            continue
        # take the horizontal strip closest to the eye center
        best, bestscore = None, -1
        for i in range(1, n):
            x, y, w0, h0, area = st[i]
            if area < 400:
                continue
            aspect = w0 / max(1, h0)
            score = area * (1 + min(aspect, 6))
            if score > bestscore:
                bestscore, best = score, i
        if best is None:
            continue
        piece = np.zeros((H, W), np.uint8)
        piece[y0:y1, x0:x1] = (lab == best).astype(np.uint8) * 255
        lash = np.maximum(lash, piece)
    return lash


def run(gen_path, out_path, half=False):
    A, alpha = load()
    m = eye_alpha(A, half=half)
    base = fill(A, m)
    gen = cv2.cvtColor(cv2.imread(gen_path), cv2.COLOR_BGR2RGB).astype(np.float32)
    lash = lash_from(gen, m, A)

    # lid line color: median of the dark lash pixels in the source
    region = np.zeros(lash.shape, bool)
    for cx, cy in EYES:
        region[max(0, cy - 110):cy + 100, max(0, cx - 132):cx + 132] = True
    sel = region & (A[:, :, 1] < 80) & ((A[:, :, 2] - A[:, :, 0]) < 45)
    lash_color = np.median(A[sel], axis=0) if sel.sum() > 200 else np.array([58, 32, 40], np.float32)
    lash_color = np.clip(lash_color, 38, 120)

    a = cv2.GaussianBlur(lash, (0, 0), 1.0).astype(np.float32)[..., None] / 255
    out = base * (1 - a) + lash_color.reshape(1, 1, 3) * a
    out = np.clip(out, 0, 255)
    Image.fromarray(np.dstack([out.astype(np.uint8), alpha]).astype(np.uint8), "RGBA").save(out_path)
    print(out_path, "lash px", int((lash > 0).sum()), "color", lash_color.round(1))
    return out


if __name__ == "__main__":
    gen = sys.argv[1]
    dst = sys.argv[2]
    half = len(sys.argv) > 3 and sys.argv[3] == "half"
    run(gen, dst, half)
    ref = Image.open(REF).convert("RGB")
    got = Image.open(dst).convert("RGB")
    z = Image.new("RGB", (3 * 380, 320), "white")
    d = ImageDraw.Draw(z)
    for i, (t, im) in enumerate([("ref", ref), ("result", got), ("gen", Image.open(gen).convert("RGB"))]):
        c = im.resize((1254, 1254), Image.LANCZOS).crop((290, 690, 990, 975)).resize((380, 156))
        z.paste(c, (i * 380, 30)); d.text((i * 380 + 6, 12), t, fill=(0, 0, 0))
    z.save("exports/cmp_gen_blink.png")
