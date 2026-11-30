# -*- coding: utf-8 -*-
"""
把外部生成的素材（差分图 / 短视频）灌进 RuiC-2D 工程。

核心策略：以原图 source.png 为唯一底图，只在"新图与原图真正不同"的像素上做羽化融合。
这样非编辑区保持 100% 原始像素，引擎烘焙 sprite 时不会出现色块补丁。

用法：
  # 1) diff images (file name decides the target)
  python ingest.py images eyes_half=out/half.png eyes_closed=out/closed.png \
                        mouth_a=out/a.png mouth_i=out/i.png mouth_o=out/o.png

  # 2) short clip (fixed camera, no displacement)
  python ingest.py video clip.mp4

  # 3) preview only, do not write into the project
  python ingest.py images eyes_closed=out/closed.png --dry

  # 4) allow uniform rescale on size mismatch (off by default, rescaling blurs)
  python ingest.py images eyes_closed=out/closed.png --allow-resize

可选 --import 立即调用 tools/art.py 重新烘焙 sprite。
"""
import os, sys, json, time, shutil, subprocess, argparse

import numpy as np
import cv2
from PIL import Image

PROJECT = "avatar-7d35df5f"
P = os.path.join("projects", PROJECT)
SRC = os.path.join(P, "source.png")
VAR = os.path.join(P, "variants")
OUT = "exports/ingest"

# allowed diff names -> only these ROIs may change (keeps a new image from repainting the whole face)
ROI = {
    "eyes_half":   [(300, 660, 580, 960), (700, 660, 980, 960)],
    "eyes_closed": [(300, 660, 580, 960), (700, 660, 980, 960)],
    "mouth_a":     [(430, 880, 850, 1060)],
    "mouth_a_half":[(430, 880, 850, 1060)],
    "mouth_i":     [(430, 880, 850, 1060)],
    "mouth_o":     [(430, 880, 850, 1060)],
}


def load_src():
    return np.array(Image.open(SRC).convert("RGBA"))


def roi_mask(shape, name, pad=10):
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    for x0, y0, x1, y1 in ROI.get(name, [(0, 0, w, h)]):
        m[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)] = 255
    return m


def blend(base, new, name, diff_thr=14, feather=3):
    """仅在差异区融合；返回 (结果图, 实际改动像素数)"""
    a = base[..., :3].astype(np.int16)
    b = new[..., :3].astype(np.int16)
    d = np.abs(a - b).max(axis=2)
    m = ((d > diff_thr).astype(np.uint8)) * 255
    m = cv2.bitwise_and(m, roi_mask(base.shape, name))
    if m.max() == 0:
        return base, 0
    # closing to fill holes and drop isolated noise
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    keep = m > 0
    soft = cv2.GaussianBlur(m, (0, 0), feather).astype(np.float32)
    gate = cv2.dilate(m, np.ones((feather * 4 + 1,) * 2, np.uint8)) > 0
    alpha = np.where(gate, soft, 0).astype(float)[..., None] / 255
    out = base[..., :3].astype(float) * (1 - alpha) + new[..., :3].astype(float) * alpha
    merged = base.copy()
    merged[..., :3] = np.clip(out, 0, 255).astype(np.uint8)
    # carry over a denser alpha from the new image (sprite edges)
    if new.shape[2] == 4:
        am = alpha[..., 0] > 0.5
        merged[..., 3][am] = new[..., 3][am]
    return merged, int(keep.sum())


def fit_size(img, allow):
    src = Image.open(SRC)
    if img.size == src.size:
        return img
    if not allow:
        raise SystemExit(
            f"尺寸不一致：新图 {img.size} vs 原图 {src.size}。"
            f"\n请按原图尺寸重新导出（别缩放/裁剪），或加 --allow-resize 强制等比缩放（会变糊）。"
        )
    return img.resize(src.size, Image.LANCZOS)


def preview_pairs(pairs, tag):
    os.makedirs(OUT, exist_ok=True)
    src = Image.open(SRC).convert("RGBA")
    n = len(pairs)
    cw = 300
    sheet = Image.new("RGB", (cw * (n + 1), cw + 30), "white")
    from PIL import ImageDraw
    d = ImageDraw.Draw(sheet)
    bg = Image.new("RGBA", (cw, cw), (241, 242, 245, 255))
    bg.alpha_composite(src.resize((cw, cw), Image.LANCZOS))
    sheet.paste(bg.convert("RGB"), (0, 26))
    d.text((6, 8), "source", fill=(0, 0, 0))
    for i, (name, im) in enumerate(pairs, 1):
        bg = Image.new("RGBA", (cw, cw), (241, 242, 245, 255))
        bg.alpha_composite(im.resize((cw, cw), Image.LANCZOS))
        sheet.paste(bg.convert("RGB"), (i * cw, 26))
        d.text((i * cw + 6, 8), name, fill=(0, 0, 0))
    path = os.path.join(OUT, f"compare_{tag}.png")
    sheet.save(path)
    print("预览:", path)


def do_import():
    sp = os.path.join(P, "built", "sprites", "sprites.json")
    if os.path.exists(sp):
        m = json.load(open(sp))
        m["geometry"] = "force-recrop"
        json.dump(m, open(sp, "w"))
    r = subprocess.run([sys.executable, "tools/art.py", "import", PROJECT, os.path.join(P, "variants")],
                       capture_output=True, text=True, timeout=600)
    print("烘焙 rc", r.returncode)
    if r.returncode != 0:
        print(r.stdout[-400:], r.stderr[-400:])


def cmd_images(args):
    base = load_src()
    os.makedirs(VAR, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    pairs = []
    for spec in args.specs:
        if "=" not in spec:
            raise SystemExit(f"格式应为 name=path，收到 {spec}")
        name, path = spec.split("=", 1)
        if name not in ROI:
            raise SystemExit(f"未知差分名 {name}，可用：{', '.join(ROI)}")
        im = fit_size(Image.open(path).convert("RGBA"), args.allow_resize)
        merged, npx = blend(base, np.array(im), name)
        print(f"{name}: 改动像素 {npx} ({npx / merged[..., 0].size * 100:.2f}%)")
        pairs.append((name, Image.fromarray(merged)))
        if not args.dry:
            dst = os.path.join(VAR, name + ".png")
            Image.fromarray(merged).save(dst)
            print("  写入", dst)
    preview_pairs(pairs, time.strftime("%H%M%S"))
    if not args.dry and args.import_now:
        do_import()


def cmd_video(args):
    """固定机位短视频 -> 抽帧 -> 取闭眼/睁眼 -> 生成差分"""
    os.makedirs(OUT, exist_ok=True)
    frames_dir = os.path.join(OUT, "frames")
    shutil.rmtree(frames_dir, ignore_errors=True)
    os.makedirs(frames_dir)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", args.path, "-vf", "fps=20",
                    os.path.join(frames_dir, "f%04d.png")], check=True)
    fs = sorted(os.listdir(frames_dir))
    if not fs:
        raise SystemExit("抽帧失败")
    src = np.array(Image.open(SRC).convert("RGB")).astype(np.int16)
    h, w = src.shape[:2]
    scores = []
    for f in fs:
        a = np.array(Image.open(os.path.join(frames_dir, f)).convert("RGB")).astype(np.int16)
        if a.shape[:2] != (h, w):
            continue
        eye = a[700:960, 300:980]
        blue = (((eye[:, :, 2] - eye[:, :, 0]) > 45) & (eye[:, :, 2] > 90)).sum()
        scores.append((int(blue), f))
    scores.sort()
    print("帧数", len(scores), "虹膜像素范围", scores[0][0], "~", scores[-1][0])
    for tag, (_, f) in [("eyes_closed", scores[0]), ("eyes_half", scores[len(scores) // 6])]:
        im = Image.open(os.path.join(frames_dir, f)).convert("RGBA")
        dst = os.path.join(OUT, tag + ".png")
        im.save(dst)
        print(f"{tag} <- {f} -> {dst}")
    print("如需写入工程：python ingest.py images eyes_closed=exports/ingest/eyes_closed.png ...")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("images")
    a.add_argument("specs", nargs="+")
    a.add_argument("--allow-resize", action="store_true")
    a.add_argument("--dry", action="store_true")
    a.add_argument("--import", dest="import_now", action="store_true")
    b = sub.add_parser("video")
    b.add_argument("path")
    args = ap.parse_args()
    {"images": cmd_images, "video": cmd_video}[args.cmd](args)


if __name__ == "__main__":
    main()
