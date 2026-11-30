# -*- coding: utf-8 -*-
"""把 Flow 生成的闭眼/口型图，按真实眼眶掩版融合进原图，输出 RuiC-2D 差分。"""
import sys, os
import numpy as np
import cv2
from PIL import Image

REF = "projects/avatar-7d35df5f/source.png"
EYES = [(437, 822), (845, 824)]


def eye_mask(ref_bgr, pad=9, upper_only=False):
    """椭圆眼眶；upper_only 时只取上半（替换上眼睑，留下半虹膜用原图像素）"""
    h, w = ref_bgr.shape[:2]
    m = np.zeros((h, w), np.uint8)
    for cx, cy in EYES:
        cv2.ellipse(m, (cx, cy), (112, 92), 0, 0, 360, 255, -1)
        if upper_only:
            m[int(cy) + 4:, :] = 0 if cx < 640 else m[int(cy) + 4:, :]
    if upper_only:
        mm = np.zeros((h, w), np.uint8)
        for cx, cy in EYES:
            tmp = np.zeros((h, w), np.uint8)
            cv2.ellipse(tmp, (cx, cy), (112, 92), 0, 0, 360, 255, -1)
            tmp[int(cy) + 4:, :] = 0
            mm = np.maximum(mm, tmp)
        m = mm
    m = cv2.dilate(m, np.ones((pad, pad), np.uint8))
    return m


def tone_match(src, dst_patch, ring_mask, ref_bgr, strength=0.7):
    """把生成图色调轻度对齐到原图环带统计量，避免贴上去偏色"""
    if ring_mask.sum() < 100:
        return dst_patch
    s_mean, s_std = ref_bgr[ring_mask].mean(axis=0), ref_bgr[ring_mask].std(axis=0) + 1e-6
    d_mean, d_std = dst_patch[ring_mask].mean(axis=0), dst_patch[ring_mask].std(axis=0) + 1e-6
    matched = (dst_patch - d_mean) / d_std * s_std + s_mean
    return np.clip(matched * strength + dst_patch * (1 - strength), 0, 255)


def merge(gen_path, out_name, feather=8, strength=0.85, upper_only=False):
    ref = cv2.imread(REF, cv2.IMREAD_UNCHANGED)
    ref_bgr = ref[:, :, :3]
    h, w = ref_bgr.shape[:2]
    gen = cv2.imread(gen_path)
    if gen.shape[:2] != (h, w):
        gen = cv2.resize(gen, (w, h), interpolation=cv2.INTER_LANCZOS4)

    m = eye_mask(ref_bgr, upper_only=upper_only)
    mm = m > 0
    ring = mm  # match statistics on the same-region content inside the socket
    ring = (ring > 0)

    gen_f = tone_match(ref_bgr, gen.astype(float), ring, ref_bgr.astype(float), strength)

    soft = cv2.GaussianBlur(m, (0, 0), feather).astype(float)[..., None] / 255
    gate = cv2.dilate(m, np.ones((feather * 4 + 1,) * 2, np.uint8)) > 0
    a = np.where(gate, soft[:, :, 0], 0)[..., None]

    out = ref.copy()
    out[:, :, :3] = np.clip(ref_bgr.astype(float) * (1 - a) + gen_f * a, 0, 255).astype(np.uint8)
    os.makedirs("projects/avatar-7d35df5f/variants", exist_ok=True)
    cv2.imwrite(out_name, out)
    return out, ref


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else "exports/incoming/flow_eyes_closed_v2.png"
    dst = sys.argv[2] if len(sys.argv) > 2 else "exports/merged_eyes_closed.png"
    upper = len(sys.argv) > 3 and sys.argv[3] == "upper"
    out, ref = merge(src, dst, upper_only=upper)
    from PIL import Image as I, ImageDraw
    a = I.open(REF).convert("RGB")
    b = I.open(dst).convert("RGB")
    sheet = I.new("RGB", (3 * 400, 440), "white")
    d = ImageDraw.Draw(sheet)
    for i, (t, im) in enumerate([("reference", a), ("merged", b), ("generated", I.open(src).convert("RGB"))]):
        sheet.paste(im.resize((400, 400)), (i * 400, 30))
        d.text((i * 400 + 6, 10), t, fill=(0, 0, 0))
    sheet.save("exports/cmp_merged.png")
    z = I.new("RGB", (3 * 360, 300), "white")
    dz = ImageDraw.Draw(z)
    for i, (t, p) in enumerate([("ref", REF), ("merged", dst), ("gen", src)]):
        im = I.open(p).convert("RGB").resize((1254, 1254), I.LANCZOS).crop((300, 700, 980, 960)).resize((360, 137))
        z.paste(im, (i * 360, 30)); dz.text((i * 360 + 6, 10), t, fill=(0, 0, 0))
    z.save("exports/cmp_merged_zoom.png")
    print("done", dst)
