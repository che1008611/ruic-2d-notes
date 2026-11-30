"""Build a flat anime head silhouette from the eye layer geometry.

The mannequin head from the reference sheet is drawn at a completely
different scale than the eye layer, so it cannot be matched directly.
This draws the skull + jaw procedurally instead, sized off the eye span.
"""
import math

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SS = 4  # supersample factor


def bez(p0, p1, p2, n=40):
    out = []
    for i in range(n + 1):
        t = i / n
        u = 1 - t
        out.append((u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0],
                    u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1]))
    return out


def head_outline(w, h):
    """Clockwise outline of a front-facing anime head, w x h pixels."""
    cx = w / 2
    pts = []
    cy = h * 0.30
    rx = cx * 0.99
    ry = h * 0.30
    for i in range(121):
        a = math.pi + i * math.pi / 120
        pts.append((cx + rx * math.cos(a), cy + ry * math.sin(a)))
    # right temple -> jaw -> chin
    pts += bez((cx + rx * 0.99, cy + ry * 0.95),
               (cx + rx * 0.95, h * 0.66),
               (cx + rx * 0.62, h * 0.90), 20)
    pts += bez((cx + rx * 0.62, h * 0.90),
               (cx + rx * 0.30, h * 0.98),
               (cx, h * 0.985), 20)
    # mirror back up the left side
    left = []
    for fx, fy in [(cx - rx * 0.62, h * 0.90), (cx - rx * 0.99, cy + ry * 0.95)]:
        pass
    left += bez((cx - rx * 0.62, h * 0.90),
                (cx - rx * 0.30, h * 0.98),
                (cx, h * 0.985), 20)[::-1]
    left += bez((cx - rx * 0.99, cy + ry * 0.95),
                (cx - rx * 0.95, h * 0.66),
                (cx - rx * 0.62, h * 0.90), 20)[::-1]
    pts += left
    return pts


def build(w, h, skin=(253, 232, 221), shade=(206, 168, 158), line=(150, 96, 84)):
    W, H = w * SS, h * SS
    mask = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(mask)
    d.polygon(head_outline(W, H), fill=255)
    mask = mask.resize((w, h), Image.LANCZOS)

    base = Image.new("RGBA", (w, h), skin + (255,))
    # vertical shading: slightly darker at the jaw, warmer at the temples
    g = Image.new("L", (1, h))
    for y in range(h):
        t = y / max(1, h - 1)
        g.putpixel((0, y), int(255 * min(1.0, abs(math.sin(t * 1.9)) * 1.15)))
    sh = Image.new("RGBA", (w, h), shade + (0,))
    sh.putalpha(g.resize((w, h)).point(lambda v: int(v * 0.34)))
    base = Image.alpha_composite(base, sh)
    base.putalpha(mask)

    ring = np.asarray(mask.filter(ImageFilter.MaxFilter(3))).astype(int) - np.asarray(mask).astype(int)
    ln = Image.new("RGBA", (w, h), line + (0,))
    ln.putalpha(Image.fromarray(np.clip(ring, 0, 255).astype(np.uint8)).point(lambda v: 235 if v > 40 else 0))
    # inner shadow along the jaw so the head does not read as a flat cutout
    inner = Image.new("RGBA", (w, h), shade + (0,))
    inner.putalpha(Image.fromarray(np.clip(ring, 0, 255).astype(np.uint8)).point(lambda v: 60 if v > 40 else 0))
    inner = inner.filter(ImageFilter.GaussianBlur(3))
    return Image.alpha_composite(Image.alpha_composite(base, inner), ln)


if __name__ == "__main__":
    build(340, 450).save("D:/<archive>/RuiC-2D/assets/live2d/build/_head.png")
    print("ok")
