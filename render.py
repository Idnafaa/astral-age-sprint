"""Astral Age Sprint — original procedural video renderer.

Every pixel is drawn by this program with numpy + Pillow: layered gaussian
nebulae, seeded starfields, chrome geometry, rotating sigil rings and one
original hooded traveller who opens and closes the film. No images, clips,
fonts or music are read from anywhere — the video is made from numbers.
Runs: python3 render.py  ->  writes video.mp4 (1080x1920, 24 fps, 60 s)
"""
import math
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter

W, H = 1080, 1920
BW, BH = 1188, 2112          # overscan base for slow camera zoom
FPS = 24
DURATION = 60.0
SCENES = 8
SCENE_FRAMES = int(FPS * DURATION / SCENES)   # 180


# ---------------------------------------------------------------- utilities
def nebula(seed, palette, w=BW, h=BH, blobs=14):
    """Soft multi-hue nebula: gaussian blobs over a dark gradient + grain."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.zeros((h, w, 3), np.float32)
    # Vertical base gradient (deep indigo to near-black).
    base = np.linspace(0.05, 0.16, h)[:, None, None]
    img += base * np.array(palette[0], np.float32)
    for _ in range(blobs):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        sx, sy = rng.uniform(120, 420), rng.uniform(120, 420)
        col = np.array(palette[rng.integers(1, len(palette))], np.float32)
        g = np.exp(-(((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2))
        img += g[:, :, None] * col * rng.uniform(0.15, 0.45)
    # Fractal-ish grain: smoothed noise at two scales.
    for scale, amp in ((24, 0.05), (90, 0.08)):
        n = gaussian_filter(rng.normal(0, 1, (h // 8, w // 8)), scale / 8)
        n = np.array(Image.fromarray(((n - n.min()) / (n.ptp() + 1e-9) * 255)
                                     .astype(np.uint8)).resize((w, h)))
        img += (n[:, :, None].astype(np.float32) / 255.0 - 0.5) * amp
    # Reinhard tone map: overlapping blobs used to clip to flat white.
    # This keeps deep space dark and nebula cores glowing, not blown out.
    x = np.clip(img, 0, None) / 255.0
    img = 255.0 * x / (1.0 + x)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def star_points(seed, n, w=BW, h=BH):
    rng = np.random.default_rng(seed)
    xs = rng.uniform(0, w, n)
    ys = rng.uniform(0, h, n)
    br = rng.uniform(0.3, 1.0, n) ** 2
    cols = rng.choice(
        [(255, 255, 255), (200, 220, 255), (255, 230, 200), (255, 200, 220)],
        size=n)
    sizes = rng.choice([1, 1, 2, 2, 3], size=n, p=[.45, .25, .15, .1, .05])
    return list(zip(xs, ys, br, cols, sizes))


def draw_stars(draw, stars, tw, t, ox=0, oy=0):
    """Twinkling star layer; tw = twinkle speed, t = seconds."""
    for x, y, br, col, s in stars:
        a = br * (0.55 + 0.45 * math.sin(t * tw + x * 0.13 + y * 0.07))
        if a < 0.08:
            continue
        c = tuple(int(v * a) for v in col)
        r = s / 2
        draw.ellipse([ox + x - r, oy + y - r, ox + x + r, oy + y + r], fill=c)


def traveller(size=760, rim=(120, 240, 255), cloak=(8, 8, 20)):
    """Original hooded traveller, drawn as a silhouette with a glowing rim.

    Returns an RGBA image. Hood, cloak, face shadow, two ember eyes and a
    staff tipped with a small star orb.
    """
    s = size
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    cx = s * 0.50
    # Cloak: flared silhouette from shoulders to hem.
    cloak_poly = [
        (cx - s * 0.10, s * 0.30), (cx + s * 0.10, s * 0.30),
        (cx + s * 0.16, s * 0.62), (cx + s * 0.24, s * 0.97),
        (cx - s * 0.24, s * 0.97), (cx - s * 0.16, s * 0.62),
    ]
    # Hood: pointed cowl over a round head.
    hood_poly = [
        (cx - s * 0.115, s * 0.30), (cx + s * 0.115, s * 0.30),
        (cx + s * 0.10, s * 0.10), (cx + s * 0.02, s * 0.015),
        (cx - s * 0.06, s * 0.09),
    ]
    glow = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.polygon(cloak_poly, fill=rim + (255,))
    gd.polygon(hood_poly, fill=rim + (255,))
    gd.ellipse([cx - s * 0.09, s * 0.10, cx + s * 0.09, s * 0.28],
               fill=rim + (255,))
    glow = glow.filter(ImageFilter.GaussianBlur(s * 0.012))
    img = Image.alpha_composite(img, glow)
    d = ImageDraw.Draw(img)
    d.polygon(cloak_poly, fill=cloak + (255,))
    d.polygon(hood_poly, fill=cloak + (255,))
    d.ellipse([cx - s * 0.085, s * 0.115, cx + s * 0.085, s * 0.27],
              fill=(2, 2, 8, 255))
    # Ember eyes.
    for ex in (-0.032, 0.032):
        d.ellipse([cx + s * ex - s * 0.008, s * 0.185,
                   cx + s * ex + s * 0.008, s * 0.20],
                  fill=(255, 190, 90, 255))
    # Staff with star orb, held to the right.
    sx = cx + s * 0.20
    d.line([sx, s * 0.34, sx, s * 0.96], fill=cloak + (255,), width=max(3, s // 90))
    d.ellipse([sx - s * 0.035, s * 0.26, sx + s * 0.035, s * 0.33],
              fill=(200, 240, 255, 255))
    return img


def sigil_ring(size, glyphs=12, color=(255, 215, 130), alpha=220):
    """Rotating astrological ring: two circles + glyph ticks + dots."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c = size / 2
    r1, r2 = size * 0.46, size * 0.36
    lw = max(2, size // 220)
    d.ellipse([c - r1, c - r1, c + r1, c + r1], outline=color + (alpha,), width=lw)
    d.ellipse([c - r2, c - r2, c + r2, c + r2], outline=color + (alpha,), width=lw)
    for i in range(glyphs):
        a = 2 * math.pi * i / glyphs
        x1, y1 = c + r2 * math.cos(a), c + r2 * math.sin(a)
        x2, y2 = c + r1 * math.cos(a), c + r1 * math.sin(a)
        d.line([x1, y1, x2, y2], fill=color + (alpha,), width=lw)
        # A tiny glyph: triangle / cross / dot, cycling.
        gx, gy = c + (r1 + r2) / 2 * math.cos(a), c + (r1 + r2) / 2 * math.sin(a)
        k = size * 0.02
        if i % 3 == 0:
            d.polygon([(gx, gy - k), (gx + k, gy + k), (gx - k, gy + k)],
                      outline=color + (alpha,))
        elif i % 3 == 1:
            d.line([gx - k, gy, gx + k, gy], fill=color + (alpha,), width=lw)
            d.line([gx, gy - k, gx, gy + k], fill=color + (alpha,), width=lw)
        else:
            d.ellipse([gx - k / 2, gy - k / 2, gx + k / 2, gy + k / 2],
                      fill=color + (alpha,))
    return img


def ringed_planet(size, body=(210, 170, 220), glow=(255, 190, 200)):
    """A banded planet with a tilted ring, drawn procedurally."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    c = size / 2
    r = size * 0.30
    # Glow halo.
    halo = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ImageDraw.Draw(halo).ellipse([c - r * 1.15, c - r * 1.15, c + r * 1.15,
                                  c + r * 1.15], fill=glow + (60,))
    img = Image.alpha_composite(img, halo.filter(ImageFilter.GaussianBlur(size * 0.05)))
    d = ImageDraw.Draw(img)
    d.ellipse([c - r, c - r, c + r, c + r], fill=body + (255,))
    # Bands across the disc, clipped by the disc.
    bands = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    bd = ImageDraw.Draw(bands)
    for i, tone in enumerate([(235, 200, 220), (180, 140, 190), (240, 220, 230),
                              (160, 120, 175)]):
        y0 = c - r + i * r * 0.5
        bd.rectangle([c - r, y0, c + r, y0 + r * 0.16], fill=tone + (120,))
    mask = Image.new("L", (size, size), 0)
    ImageDraw.Draw(mask).ellipse([c - r, c - r, c + r, c + r], fill=255)
    img = Image.composite(Image.alpha_composite(img, bands), img, mask)
    d = ImageDraw.Draw(img)
    # Tilted ring: two arcs, front half brighter.
    for rr, al in ((r * 1.55, 200), (r * 1.42, 140)):
        d.arc([c - rr, c - rr * 0.32, c + rr, c + rr * 0.32], 200, 340,
              fill=(255, 230, 240, al), width=max(3, size // 160))
        d.arc([c - rr, c - rr * 0.32, c + rr, c + rr * 0.32], 20, 160,
              fill=(255, 230, 240, al // 2), width=max(3, size // 160))
    return img


# ------------------------------------------------------------------- scenes
PALETTES = [
    [(16, 10, 48), (120, 60, 160), (40, 160, 200), (255, 120, 180)],
    [(10, 8, 40), (150, 80, 30), (255, 200, 110), (90, 60, 180)],
    [(8, 12, 44), (30, 120, 180), (180, 80, 220), (255, 160, 90)],
    [(12, 10, 50), (200, 60, 140), (80, 200, 220), (255, 210, 130)],
    [(10, 10, 46), (255, 190, 90), (140, 90, 220), (60, 180, 200)],
    [(8, 16, 48), (60, 220, 180), (120, 80, 220), (255, 150, 200)],
    [(14, 8, 42), (220, 100, 160), (90, 140, 255), (255, 220, 140)],
    [(20, 12, 54), (255, 170, 90), (160, 80, 220), (120, 220, 255)],
]

TRAV = traveller(760)
RING = sigil_ring(900)
PLANET = ringed_planet(900)
# Pre-rotated rings (24 angles): per-frame rotate() of a 900px image is slow.
RING_ROTS = [RING.rotate(a, resample=Image.BICUBIC, center=(450, 450))
             for a in range(0, 360, 15)]


def ring_at(angle):
    return RING_ROTS[int(angle // 15) % 24]


def _camera(base, f, total):
    """Slow push-in: crop a shrinking window of the overscan base."""
    z = 1.0 + 0.06 * (f / max(1, total - 1))
    cw, ch = int(BW / z), int(BH / z)
    x0 = (BW - cw) // 2
    y0 = (BH - ch) // 2
    return base.crop((x0, y0, x0 + cw, y0 + ch)).resize((W, H), Image.BILINEAR).convert("RGBA")


def _ridge(draw, y, w=BW, color=(6, 6, 18)):
    pts = [(0, y + 60), (w * 0.25, y - 40), (w * 0.5, y + 20),
           (w * 0.75, y - 60), (w, y + 40), (w, BH), (0, BH)]
    draw.polygon(pts, fill=color)


def scene0(base, stars, f, t):
    img = _camera(base, f, SCENE_FRAMES)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    draw_stars(d, [(x * W / BW, y * H / BH, b, c, s) for x, y, b, c, s in stars],
               1.6, t)
    img = Image.alpha_composite(img.convert("RGBA"), ov)
    pl = PLANET.resize((760, 760))
    img.alpha_composite(pl, (W - 700, 90))
    d = ImageDraw.Draw(img)
    _ridge(ImageDraw.Draw(img), 1500)
    d = ImageDraw.Draw(img)
    tr = TRAV.resize((560, 560))
    img.alpha_composite(tr, (W // 2 - 280, 1080))
    return img


def scene1(base, stars, f, t):
    img = _camera(base, f, SCENE_FRAMES)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    draw_stars(d, [(x * W / BW, y * H / BH, b, c, s) for x, y, b, c, s in stars],
               2.0, t)
    img = Image.alpha_composite(img.convert("RGBA"), ov)
    # Rotating sigil rings around the traveller's raised hand.
    ang = t * 18
    ring = ring_at(ang)
    img.alpha_composite(ring.resize((620, 620)), (W // 2 - 310, 330))
    ring2 = ring_at(-ang * 1.6).resize((420, 420))
    img.alpha_composite(ring2, (W // 2 - 210, 430))
    # Rising spark particles.
    rng = np.random.default_rng(5)
    d = ImageDraw.Draw(img)
    for i in range(46):
        px = W * 0.5 + rng.uniform(-260, 260)
        py = 1250 - ((t * 90 + i * 47) % 900)
        a = max(0, 255 - int((1250 - py) * 0.25))
        r = rng.uniform(2, 6)
        d.ellipse([px - r, py - r, px + r, py + r], fill=(255, 220, 140, a))
    tr = TRAV.resize((600, 600))
    img.alpha_composite(tr, (W // 2 - 300, 1150))
    return img


def scene2(base, stars, f, t):
    """Star warp: streaks rush past a floating chrome pyramid."""
    img = _camera(base, f, SCENE_FRAMES)
    d = ImageDraw.Draw(img)
    cx, cy = W / 2, H * 0.42
    rng = np.random.default_rng(11)
    for i in range(90):
        a = rng.uniform(0, 2 * math.pi)
        r0 = rng.uniform(60, 700)
        r1 = r0 + 60 + 120 * (0.5 + 0.5 * math.sin(t * 3 + i))
        x0, y0 = cx + r0 * math.cos(a), cy + r0 * math.sin(a) * 1.6
        x1, y1 = cx + r1 * math.cos(a), cy + r1 * math.sin(a) * 1.6
        d.line([x0, y0, x1, y1], fill=(220, 235, 255, 170), width=2)
    # Chrome pyramid: two shaded faces + glowing edge.
    px, py, s = cx, cy - 60, 300 + 40 * math.sin(t * 1.2)
    d.polygon([(px, py - s), (px - s * 0.8, py + s * 0.55),
               (px, py + s * 0.55)], fill=(150, 170, 205, 255))
    d.polygon([(px, py - s), (px, py + s * 0.55), (px + s * 0.8, py + s * 0.55)],
              fill=(225, 235, 250, 255))
    d.line([px, py - s, px - s * 0.8, py + s * 0.55], fill=(255, 255, 255, 255), width=3)
    d.line([px, py - s, px + s * 0.8, py + s * 0.55], fill=(255, 255, 255, 255), width=3)
    tr = TRAV.resize((300, 300))
    img.alpha_composite(tr, (W // 2 - 150, 1420))
    return img


def scene3(base, stars, f, t):
    """Faceted crystal prism throwing rainbow beams."""
    img = _camera(base, f, SCENE_FRAMES)
    d = ImageDraw.Draw(img)
    cx, cy = W / 2, H * 0.40
    # Rainbow beams fanning from the crystal.
    for i, col in enumerate([(255, 90, 120), (255, 170, 60), (255, 240, 120),
                             (120, 230, 150), (90, 180, 255), (190, 120, 255)]):
        a = -0.9 + i * 0.36 + 0.08 * math.sin(t * 0.8 + i)
        x2, y2 = cx + 900 * math.cos(a + math.pi / 2), cy + 900 * math.sin(a + math.pi / 2)
        d.line([cx, cy, x2, y2], fill=col + (70,), width=26)
    # Crystal: stacked facets.
    facets = [
        ([(cx, cy - 320), (cx - 150, cy - 40), (cx, cy + 60), (cx + 150, cy - 40)],
         (200, 230, 255)),
        ([(cx, cy - 320), (cx - 150, cy - 40), (cx - 60, cy + 200), (cx, cy + 60)],
         (150, 190, 245)),
        ([(cx, cy - 320), (cx, cy + 60), (cx + 60, cy + 200), (cx + 150, cy - 40)],
         (230, 245, 255)),
        ([(cx - 60, cy + 200), (cx, cy + 60), (cx + 60, cy + 200)],
         (120, 160, 230)),
    ]
    for poly, col in facets:
        d.polygon(poly, fill=col + (235,), outline=(255, 255, 255, 255))
    d = ImageDraw.Draw(img)
    _ridge(d, 1560)
    tr = TRAV.resize((430, 430))
    img.alpha_composite(tr, (W // 2 - 215, 1180))
    return img


def scene4(base, stars, f, t):
    """The zodiac wheel: traveller at its centre, arms to the sky."""
    img = _camera(base, f, SCENE_FRAMES)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    draw_stars(d, [(x * W / BW, y * H / BH, b, c, s) for x, y, b, c, s in stars],
               1.4, t)
    img = Image.alpha_composite(img.convert("RGBA"), ov)
    ang = t * 12
    ring = ring_at(ang)
    img.alpha_composite(ring.resize((980, 980)), (W // 2 - 490, 300))
    ring2 = ring_at(-ang * 2.2).resize((760, 760))
    img.alpha_composite(ring2, (W // 2 - 380, 410))
    # Radiating rays.
    d = ImageDraw.Draw(img)
    cx, cy = W / 2, 790
    for i in range(12):
        a = 2 * math.pi * i / 12 + t * 0.2
        x2, y2 = cx + 480 * math.cos(a), cy + 480 * math.sin(a)
        d.line([cx, cy, x2, y2], fill=(255, 215, 130, 60), width=4)
    tr = TRAV.resize((520, 520))
    img.alpha_composite(tr, (W // 2 - 260, 560))
    return img


def scene5(base, stars, f, t):
    """Aurora ribbons over a chrome sea, twin crescent moons."""
    img = _camera(base, f, SCENE_FRAMES)
    d = ImageDraw.Draw(img)
    # Aurora ribbons: stacked sine waves.
    for j, col in enumerate([(90, 230, 180), (120, 140, 255), (200, 110, 240)]):
        pts = []
        for x in range(0, W + 20, 20):
            y = 500 + j * 130 + 70 * math.sin(x / 260.0 + t * 0.9 + j * 2.1)
            pts.append((x, y))
        d.line(pts, fill=col + (150,), width=34, joint="curve")
    # Crescent moons.
    for mx, my, mr in ((820, 300, 90), (240, 210, 60)):
        d.ellipse([mx - mr, my - mr, mx + mr, my + mr], fill=(245, 240, 220, 255))
        d.ellipse([mx - mr + 34, my - mr - 12, mx + mr + 34, my + mr - 12],
                  fill=(10, 12, 40, 255))
    # Chrome sea: horizontal shimmer lines.
    for i in range(26):
        y = 1300 + i * 22
        a = 40 + 60 * abs(math.sin(t * 1.5 + i * 0.7))
        x0 = 200 + 120 * math.sin(i * 1.3 + t)
        d.line([x0, y, x0 + 500 + 200 * math.sin(i + t), y],
               fill=(180, 210, 240, int(a)), width=3)
    tr = TRAV.resize((480, 480))
    img.alpha_composite(tr, (W // 2 - 240, 1150))
    return img


def scene6(base, stars, f, t):
    """Constellation phoenix: stars joined into a bird of light."""
    img = _camera(base, f, SCENE_FRAMES)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    draw_stars(d, [(x * W / BW, y * H / BH, b, c, s) for x, y, b, c, s in stars],
               1.8, t)
    img = Image.alpha_composite(img.convert("RGBA"), ov)
    # Phoenix constellation: body, wings, tail, head.
    bird = [(540, 620), (430, 700), (300, 560), (180, 640), (260, 760),
            (430, 820), (620, 880), (760, 780), (900, 860), (820, 700),
            (700, 640), (620, 520), (540, 620)]
    d = ImageDraw.Draw(img)
    pulse = 0.6 + 0.4 * math.sin(t * 2)
    for (x1, y1), (x2, y2) in zip(bird, bird[1:]):
        d.line([x1, y1, x2, y2], fill=(255, 200, 120, int(200 * pulse)), width=3)
    for x, y in bird:
        r = 7 + 3 * pulse
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 230, 160, 255))
    # Floating island.
    d.polygon([(300, 1500), (780, 1500), (690, 1640), (390, 1640)],
              fill=(30, 24, 60, 255), outline=(150, 120, 220, 255))
    tr = TRAV.resize((500, 500))
    img.alpha_composite(tr, (W // 2 - 250, 1010))
    return img


def _dawn_glow():
    """Pre-blurred dawn glow (blurred once, alpha scaled per frame)."""
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ImageDraw.Draw(glow).ellipse([W // 2 - 700, 800, W // 2 + 700, 1900],
                                 fill=(255, 190, 120, 90))
    return glow.filter(ImageFilter.GaussianBlur(120))


DAWN_GLOW = _dawn_glow()


def scene7(base, stars, f, t):
    """Finale: the ridge from the opening, dawn breaking, star in hand."""
    img = _camera(base, f, SCENE_FRAMES)
    ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    draw_stars(d, [(x * W / BW, y * H / BH, b, c, s) for x, y, b, c, s in stars],
               1.6, t)
    img = Image.alpha_composite(img.convert("RGBA"), ov)
    # Dawn glow rising with time (alpha scaled from the pre-blurred layer).
    k = (40 + 50 * f / SCENE_FRAMES) / 90.0
    g = DAWN_GLOW.copy()
    r, gg, b, a = g.split()
    g.putalpha(a.point(lambda v: int(v * k)))
    img = Image.alpha_composite(img, g)
    pl = PLANET.resize((560, 560))
    img.alpha_composite(pl, (W - 560, 80))
    ring = ring_at(t * 10).resize((520, 520))
    img.alpha_composite(ring, (W // 2 - 260, 700))
    d = ImageDraw.Draw(img)
    _ridge(d, 1500)
    tr = TRAV.resize((560, 560))
    img.alpha_composite(tr, (W // 2 - 280, 1080))
    # The star held high: bright orb + rays above the traveller.
    sx, sy = W // 2 + 150, 1150 - int(60 * f / SCENE_FRAMES)
    for i in range(8):
        a = 2 * math.pi * i / 8
        d.line([sx, sy, sx + 120 * math.cos(a), sy + 120 * math.sin(a)],
               fill=(255, 240, 180, 220), width=4)
    d.ellipse([sx - 34, sy - 34, sx + 34, sy + 34], fill=(255, 250, 220, 255))
    return img


SCENES_FN = [scene0, scene1, scene2, scene3, scene4, scene5, scene6, scene7]


def main(out="video.mp4"):
    from audio import render_audio
    import os
    bases = [nebula(100 + i, PALETTES[i]) for i in range(SCENES)]
    star_layers = [star_points(200 + i, 260) for i in range(SCENES)]
    wav = render_audio("audio.wav")
    cmd = ["ffmpeg", "-v", "error", "-y",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-",
           "-i", wav,
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
           "-preset", "medium",
           "-c:a", "aac", "-b:a", "160k", "-shortest", out]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    total = SCENES * SCENE_FRAMES
    for si, fn in enumerate(SCENES_FN):
        for f in range(SCENE_FRAMES):
            t = f / FPS
            frame = fn(bases[si], star_layers[si], f, t)
            proc.stdin.write(frame.convert("RGB").tobytes())
            n = si * SCENE_FRAMES + f + 1
            if n % 120 == 0 or n == total:
                print(f"frame {n}/{total}", flush=True)
    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit("ffmpeg failed")
    print(os.path.abspath(out))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "video.mp4")
