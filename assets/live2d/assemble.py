"""Assemble a flat character sheet from the loose layer renders in raw/.

The parts were rendered independently (each in its own framing), so every
part needs an explicit scale and offset. Adjust TUNE and re-run; check
build/preview.png.
"""
import json
import math
import os

import numpy as np
from PIL import Image, ImageFilter

import head_gen

ROOT = "D:/<archive>/RuiC-2D"
RAW = os.path.join(ROOT, "assets/live2d/raw")
OUT = os.path.join(ROOT, "assets/live2d/build")
CELL = "C:/Users/<user>/Downloads/dl_character/cell_head_base.png"
DFY = os.path.join(ROOT, "projects/da-fei-yu-1/built/sprites")
os.makedirs(OUT, exist_ok=True)

W, H = 768, 1100
CX = W // 2

HEAD_W = 300
HEAD_TOP = 96

# name: (scale, center_x, center_y)
TUNE = {
    "back_hair":     (0.60, CX, 474),
    "side_hair":     (0.58, CX, 600),
    "torso":         (1.25, CX, 727),
    "face_features": (0.70, CX, 0),
    "bangs":         (1.62, CX, 250),
}

EYE_SPAN_RATIO = 0.60   # eye span / head width
HEAD_AR = 1.32          # head height / head width
EYE_Y_R = 0.53          # eye line, fraction of head height
MOUTH_Y_R = 0.76
MOUTH_W = 40
HEAD_TOP = 110


def load(name):
    return Image.open(os.path.join(RAW, name + ".png")).convert("RGBA")


def trim(img):
    a = np.asarray(img)[:, :, 3] > 30
    ys, xs = np.where(a)
    return img.crop((xs.min(), ys.min(), xs.max() + 1, ys.max() + 1))


def place(canvas, part, scale, cx, cy):
    w = max(1, int(round(part.width * scale)))
    h = max(1, int(round(part.height * scale)))
    canvas.alpha_composite(part.resize((w, h), Image.LANCZOS),
                           (int(cx - w / 2), int(cy - h / 2)))


def head_mask():
    cell = Image.open(CELL).convert("RGB")
    a = np.asarray(cell).astype(np.int16)[14:-4, 4:-4]
    r, g, b = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    mag = (r > 140) & (b > 140) & (g < 130) & (np.abs(r - b) < 80)
    m = Image.fromarray(((~mag).astype(np.uint8) * 255))
    m = m.crop(m.getbbox())
    mm = np.asarray(m) > 127
    rows = mm.sum(axis=1)
    # scan down from the widest row (the cheekbones) to where the neck starts
    widest = int(np.argmax(rows))
    below = np.where(rows[widest:] < rows.max() * 0.30)[0]
    cut = widest + int(below[0]) if len(below) else mm.shape[0]
    keep = mm.copy()
    keep[cut:, :] = False
    m = Image.fromarray((keep.astype(np.uint8) * 255))
    return m.crop(m.getbbox())


def head_skin(width_px):
    m = head_mask()
    s = width_px / m.width
    nw, nh = int(m.width * s), int(m.height * s)
    m = m.resize((nw, nh), Image.LANCZOS).filter(ImageFilter.GaussianBlur(0.8))
    m = m.point(lambda v: 255 if v > 128 else 0)

    skin = Image.new("RGBA", (nw, nh), (253, 231, 219, 255))
    grad = Image.new("L", (1, nh))
    for y in range(nh):
        t = y / max(1, nh - 1)
        grad.putpixel((0, y), int(abs(math.sin(t * 2.2)) * 255))
    shade = Image.new("RGBA", (nw, nh), (206, 166, 155, 0))
    shade.putalpha(grad.resize((nw, nh)).point(lambda v: int(v * 0.30)))
    skin = Image.alpha_composite(skin, shade)
    skin.putalpha(m)

    ring = np.asarray(m.filter(ImageFilter.MaxFilter(3))).astype(int) - np.asarray(m).astype(int)
    out = Image.new("RGBA", (nw, nh), (152, 96, 82, 0))
    out.putalpha(Image.fromarray(np.clip(ring, 0, 255).astype(np.uint8)).point(lambda v: 220 if v > 40 else 0))
    return Image.alpha_composite(skin, out)


def dfy_mouths():
    out = {}
    for n in ("mouth_a", "mouth_a_half", "mouth_i", "mouth_o"):
        out[n] = Image.open(os.path.join(DFY, n + ".png")).convert("RGBA")
    return out


def main():
    canvas = Image.new("RGBA", (W, H), (0, 0, 0, 0))

    face_src = trim(load("face_features"))
    eye_span = face_src.width * TUNE["face_features"][0]
    head_w = int(round(eye_span / EYE_SPAN_RATIO))
    head_h = int(round(head_w * HEAD_AR))
    head = head_gen.build(head_w, head_h)
    eye_y = HEAD_TOP + int(head_h * EYE_Y_R)
    mouth_y = HEAD_TOP + int(head_h * MOUTH_Y_R)

    place(canvas, trim(load("back_hair")), *TUNE["back_hair"])
    canvas.alpha_composite(head, (int(CX - head.width / 2), HEAD_TOP))
    place(canvas, trim(load("torso")), *TUNE["torso"])

    fs = TUNE["face_features"][0]
    fw, fh = int(face_src.width * fs), int(face_src.height * fs)
    face = face_src.resize((fw, fh), Image.LANCZOS)
    canvas.alpha_composite(face, (int(CX - fw / 2), int(eye_y - fh * 0.27)))

    mouths = dfy_mouths()
    m = mouths["mouth_a"]
    m = m.resize((MOUTH_W, int(m.height * MOUTH_W / m.width)), Image.LANCZOS)
    mouth_box = (int(CX - m.width / 2), int(mouth_y - m.height / 2))
    canvas.alpha_composite(m, mouth_box)

    place(canvas, trim(load("side_hair")), *TUNE["side_hair"])
    place(canvas, trim(load("bangs")), *TUNE["bangs"])

    canvas.save(os.path.join(OUT, "sheet.png"))
    flat = Image.new("RGB", (W, H), (238, 238, 238))
    flat.paste(canvas, (0, 0), canvas)
    flat.save(os.path.join(OUT, "preview.png"))

    meta = {"canvas": [W, H], "headTop": HEAD_TOP, "headW": HEAD_W, "headH": head_h,
            "eyeY": eye_y, "mouthY": mouth_y, "mouthBox": list(mouth_box), "tune": TUNE}
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    print("head", head.width, head_h, "eyeY", eye_y, "mouthY", mouth_y)


if __name__ == "__main__":
    main()
