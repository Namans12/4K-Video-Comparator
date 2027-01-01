#!/usr/bin/env python3
"""Generate the application icon and the installer artwork (needs Pillow).

    python tools/make_icon.py

Writes
    assets/app.ico                       multi-size Windows icon (16..256) - shortcuts, installer, window icon
    assets/app_256.png                   preview / window icon fallback
    installer/assets/wizard-*.png        large wizard panel (164x314 at 100/150/200 % scaling)
    installer/assets/small-*.png         small wizard header image (55x58 at 100/150/200 % scaling)

The motif is the app's own comparison slider: one picture split down the middle into two
treatments (cool = A, warm = B), a white divider and a round handle with arrows.
Everything is drawn at 4x and downsampled, so edges are clean at every size.
"""

from __future__ import annotations

import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
INSTALLER_ASSETS = ROOT / "installer" / "assets"

NAVY_TOP = (13, 27, 52)
NAVY_BOTTOM = (7, 14, 30)
COOL_A = (36, 160, 255)          # left half
COOL_B = (18, 84, 190)
WARM_A = (255, 150, 60)          # right half
WARM_B = (230, 70, 110)
WHITE = (255, 255, 255)


def _vgradient(size, top, bottom):
    w, h = size
    img = Image.new("RGB", size)
    px = img.load()
    for y in range(h):
        t = y / max(1, h - 1)
        c = tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3))
        for x in range(w):
            px[x, y] = c
    return img


def _diag_gradient(size, c1, c2):
    w, h = size
    img = Image.new("RGB", size)
    px = img.load()
    for y in range(h):
        for x in range(w):
            t = (x / max(1, w - 1) * 0.5 + y / max(1, h - 1) * 0.5)
            px[x, y] = tuple(int(c1[i] + (c2[i] - c1[i]) * t) for i in range(3))
    return img


def _rounded_mask(size, radius):
    m = Image.new("L", size, 0)
    ImageDraw.Draw(m).rounded_rectangle([0, 0, size[0] - 1, size[1] - 1], radius=radius, fill=255)
    return m


def render_icon(px: int = 1024) -> Image.Image:
    """The square app icon at ``px`` x ``px`` (RGBA)."""
    s = px
    base = _vgradient((s, s), NAVY_TOP, NAVY_BOTTOM).convert("RGBA")
    # soft glow behind the picture
    glow = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse([s * 0.12, s * 0.2, s * 0.88, s * 0.9], fill=(60, 120, 255, 70))
    base = Image.alpha_composite(base, glow.filter(ImageFilter.GaussianBlur(s * 0.06)))

    # the picture: 16:9-ish frame, split in two
    fw, fh = int(s * 0.74), int(s * 0.46)
    fx, fy = (s - fw) // 2, int(s * 0.27)
    radius = int(s * 0.05)
    half = fw // 2
    left = _diag_gradient((half, fh), COOL_A, COOL_B)
    right = _diag_gradient((fw - half, fh), WARM_A, WARM_B)
    frame = Image.new("RGB", (fw, fh))
    frame.paste(left, (0, 0))
    frame.paste(right, (half, 0))
    # simple "scene" shapes so the halves read as pictures, not flat colour
    d = ImageDraw.Draw(frame)
    d.ellipse([fw * 0.12, fh * 0.14, fw * 0.28, fh * 0.14 + fw * 0.16], fill=(255, 255, 255, 255))   # sun (left)
    d.ellipse([fw * 0.72, fh * 0.14, fw * 0.88, fh * 0.14 + fw * 0.16], fill=(255, 245, 210))        # sun (right)
    for (x0, x1, y0, c_left, c_right) in ((0.0, 0.5, 0.62, (20, 70, 150), (190, 50, 90)),):
        d.polygon([(0, fh), (fw * 0.18, fh * y0), (fw * 0.34, fh * 0.76), (fw * 0.5, fh * 0.66), (fw * 0.5, fh)],
                  fill=c_left)
        d.polygon([(fw * 0.5, fh), (fw * 0.5, fh * 0.66), (fw * 0.68, fh * 0.78), (fw * 0.84, fh * 0.64), (fw, fh * 0.8), (fw, fh)],
                  fill=c_right)
    mask = _rounded_mask((fw, fh), radius)

    # drop shadow under the frame
    shadow = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ImageDraw.Draw(shadow).rounded_rectangle([fx, fy + s * 0.025, fx + fw, fy + fh + s * 0.025], radius=radius, fill=(0, 0, 0, 150))
    base = Image.alpha_composite(base, shadow.filter(ImageFilter.GaussianBlur(s * 0.025)))
    base.paste(frame, (fx, fy), mask)

    # white outline of the frame
    ol = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ImageDraw.Draw(ol).rounded_rectangle([fx, fy, fx + fw, fy + fh], radius=radius, outline=(255, 255, 255, 235), width=max(2, int(s * 0.012)))
    base = Image.alpha_composite(base, ol)

    # divider + handle
    cx = fx + half
    d2 = ImageDraw.Draw(base)
    lw = max(3, int(s * 0.014))
    d2.rectangle([cx - lw // 2, fy - int(s * 0.03), cx + lw // 2, fy + fh + int(s * 0.03)], fill=WHITE)
    r = int(s * 0.105)
    cy = fy + fh // 2
    ring = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    ImageDraw.Draw(ring).ellipse([cx - r, cy - r + s * 0.01, cx + r, cy + r + s * 0.01], fill=(0, 0, 0, 130))
    base = Image.alpha_composite(base, ring.filter(ImageFilter.GaussianBlur(s * 0.014)))
    d2 = ImageDraw.Draw(base)
    d2.ellipse([cx - r, cy - r, cx + r, cy + r], fill=WHITE)
    a = int(r * 0.52)
    t = max(2, int(s * 0.016))
    navy = (13, 27, 52)
    d2.line([(cx - r * 0.18, cy - a), (cx - r * 0.5, cy), (cx - r * 0.18, cy + a)], fill=navy, width=t, joint="curve")
    d2.line([(cx + r * 0.18, cy - a), (cx + r * 0.5, cy), (cx + r * 0.18, cy + a)], fill=navy, width=t, joint="curve")

    # "4K" mark under the picture
    try:
        font = ImageFont.truetype(r"C:\Windows\Fonts\segoeuib.ttf", int(s * 0.115))
    except OSError:
        font = ImageFont.load_default()
    text = "4K"
    bbox = d2.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    d2.text(((s - tw) / 2 - bbox[0], fy + fh + s * 0.07 - bbox[1]), text, font=font, fill=(235, 242, 255))

    # rounded-square icon silhouette
    out = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    out.paste(base, (0, 0), _rounded_mask((s, s), int(s * 0.22)))
    return out


def _write_icons() -> None:
    ASSETS.mkdir(exist_ok=True)
    master = render_icon(1024)
    sizes = [16, 24, 32, 48, 64, 128, 256]
    frames = [master.resize((n, n), Image.LANCZOS) for n in sizes]
    frames[-1].save(ASSETS / "app.ico", format="ICO", sizes=[(n, n) for n in sizes], append_images=frames[:-1])
    master.resize((256, 256), Image.LANCZOS).save(ASSETS / "app_256.png")
    print("wrote", ASSETS / "app.ico", "and app_256.png")


def _font(size, bold=True):
    for name in (("segoeuib.ttf" if bold else "segoeui.ttf"),):
        try:
            return ImageFont.truetype(os.path.join(r"C:\Windows\Fonts", name), size)
        except OSError:
            pass
    return ImageFont.load_default()


def _wizard_large(scale: float) -> Image.Image:
    w, h = int(164 * scale), int(314 * scale)
    img = _vgradient((w, h), (16, 38, 74), (6, 12, 26)).convert("RGBA")
    glow = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse([-w * 0.3, h * 0.05, w * 1.3, h * 0.55], fill=(60, 130, 255, 85))
    img = Image.alpha_composite(img, glow.filter(ImageFilter.GaussianBlur(h * 0.05)))
    icon = render_icon(int(w * 0.78))
    img.alpha_composite(icon, ((w - icon.width) // 2, int(h * 0.09)))
    d = ImageDraw.Draw(img)
    f1, f2, f3 = _font(int(17 * scale)), _font(int(11 * scale), bold=False), _font(int(9.5 * scale), bold=False)
    y = int(h * 0.09) + icon.height + int(14 * scale)
    for text, font, color in (("4K Video", f1, (240, 246, 255)), ("Comparator", f1, (240, 246, 255))):
        tw = d.textlength(text, font=font)
        d.text(((w - tw) / 2, y), text, font=font, fill=color)
        y += int(22 * scale)
    y += int(8 * scale)
    for text in ("One trustworthy verdict", "for every encode."):
        tw = d.textlength(text, font=f2)
        d.text(((w - tw) / 2, y), text, font=f2, fill=(150, 175, 215))
        y += int(15 * scale)
    # accent bar
    bar_y = h - int(26 * scale)
    d.rounded_rectangle([int(w * 0.2), bar_y, int(w * 0.5), bar_y + int(4 * scale)], radius=2, fill=COOL_A)
    d.rounded_rectangle([int(w * 0.5), bar_y, int(w * 0.8), bar_y + int(4 * scale)], radius=2, fill=WARM_A)
    return img.convert("RGB")


def _wizard_small(scale: float) -> Image.Image:
    w, h = int(55 * scale), int(58 * scale)
    img = Image.new("RGBA", (w, h), (255, 255, 255, 255))
    icon = render_icon(int(h * 0.94))
    img.alpha_composite(icon, ((w - icon.width) // 2, (h - icon.height) // 2))
    return img.convert("RGB")


def _write_wizard() -> None:
    INSTALLER_ASSETS.mkdir(parents=True, exist_ok=True)
    for scale, tag in ((1.0, "100"), (1.5, "150"), (2.0, "200")):
        _wizard_large(scale).save(INSTALLER_ASSETS / f"wizard-{tag}.png")
        _wizard_small(scale).save(INSTALLER_ASSETS / f"small-{tag}.png")
    print("wrote wizard / small images to", INSTALLER_ASSETS)


if __name__ == "__main__":
    _write_icons()
    _write_wizard()
