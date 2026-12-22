"""Generate the 4 PNG textures used by the bindless sprite demo.

Outputs (512x512 RGBA, committed under textures/, no Python needed at runtime):
  player.png       - colourful Vulkan badge (player, tint = white)
  enemy_idle.png   - bright neutral rounded badge with a calm visor face
  enemy_chase.png  - bright neutral circular badge with an angry face
  obstacle.png     - warm octagonal hazard badge (spinning object, tint = white)

The two enemy textures are deliberately almost greyscale: the fragment shader
multiplies them by the FSM state tint (Idle grey, Patrol blue, Chase yellow,
Attack red), so a neutral base keeps all four state colours clean.

Requires Pillow + numpy:  python tools/generate_textures.py
"""

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

SIZE = 512
SS = 2  # supersampling factor for crisp edges
W = SIZE * SS

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "textures"


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    for candidate in (
        Path(r"C:\Windows\Fonts") / name,
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ):
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def gradient(stops) -> Image.Image:
    y, x = np.mgrid[0:W, 0:W].astype(np.float32)
    t = (x + y) / (2.0 * (W - 1))  # 0 = top-left, 1 = bottom-right
    rgb = np.zeros((W, W, 3), dtype=np.float32)
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        mask = (t >= t0) & (t <= t1)
        local = ((t[mask] - t0) / (t1 - t0))[:, None]
        rgb[mask] = np.array(c0, np.float32) * (1.0 - local) + np.array(c1, np.float32) * local
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


def rounded_mask(pad: int, radius: int) -> Image.Image:
    mask = Image.new("L", (W, W), 0)
    ImageDraw.Draw(mask).rounded_rectangle([pad, pad, W - pad, W - pad], radius=radius, fill=255)
    return mask


def circle_mask(pad: int) -> Image.Image:
    mask = Image.new("L", (W, W), 0)
    ImageDraw.Draw(mask).ellipse([pad, pad, W - pad, W - pad], fill=255)
    return mask


def octagon_points(pad: int, cut: int):
    a, b = pad, W - pad
    return [
        (a + cut, a), (b - cut, a), (b, a + cut), (b, b - cut),
        (b - cut, b), (a + cut, b), (a, b - cut), (a, a + cut),
    ]


def octagon_mask(points) -> Image.Image:
    mask = Image.new("L", (W, W), 0)
    ImageDraw.Draw(mask).polygon(points, fill=255)
    return mask


def make_badge(mask: Image.Image, stops, gloss_alpha: int = 46) -> Image.Image:
    badge = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    badge.paste(gradient(stops), (0, 0), mask)

    gloss = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    ImageDraw.Draw(gloss).ellipse(
        [-W * 0.25, -W * 0.80, W * 0.95, W * 0.36], fill=(255, 255, 255, gloss_alpha)
    )
    gloss = gloss.filter(ImageFilter.GaussianBlur(22 * SS))
    gloss.putalpha(ImageChops.multiply(gloss.getchannel("A"), mask))
    return Image.alpha_composite(badge, gloss)


def layer_clipped(layer: Image.Image, mask: Image.Image) -> Image.Image:
    layer.putalpha(ImageChops.multiply(layer.getchannel("A"), mask))
    return layer


def centered(draw, text: str, fnt, cx: float, cy: float, fill, shadow=(0, 0, 0, 85)) -> None:
    if shadow is not None:
        draw.text((cx + 7 * SS, cy + 9 * SS), text, font=fnt, fill=shadow, anchor="mm")
    draw.text((cx, cy), text, font=fnt, fill=fill, anchor="mm")


def sparkle(draw, cx: float, cy: float, outer: float, inner: float, fill) -> None:
    points = []
    for i in range(8):
        angle = -math.pi / 2 + i * math.pi / 4
        r = outer if i % 2 == 0 else inner
        points.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    draw.polygon(points, fill=fill)


def save(final: Image.Image, name: str) -> None:
    out = OUT_DIR / name
    final = final.resize((SIZE, SIZE), Image.LANCZOS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    final.save(out)
    print(f"Wrote {out} ({final.size[0]}x{final.size[1]}, {final.mode})")


# ---------------------------------------------------------------- player.png

def make_player() -> Image.Image:
    pad, radius = 40 * SS, 96 * SS
    mask = rounded_mask(pad, radius)
    badge = make_badge(mask, [
        (0.00, (0x19, 0xC8, 0xE8)),  # cyan
        (0.48, (0x6D, 0x3A, 0xED)),  # violet
        (1.00, (0xF4, 0x63, 0xA8)),  # pink
    ])

    border = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    bd = ImageDraw.Draw(border)
    bd.rounded_rectangle([pad, pad, W - pad, W - pad], radius=radius,
                         outline=(255, 255, 255, 235), width=10 * SS)
    bd.rounded_rectangle([pad + 18 * SS, pad + 18 * SS, W - pad - 18 * SS, W - pad - 18 * SS],
                         radius=max(radius - 18 * SS, 8), outline=(255, 255, 255, 70), width=2 * SS)
    badge = Image.alpha_composite(badge, border)

    draw = ImageDraw.Draw(badge)
    centered(draw, "V", font("segoeuib.ttf", 340 * SS), W * 0.5, W * 0.44, (255, 255, 255, 255))
    centered(draw, "VULKAN", font("bahnschrift.ttf", 62 * SS), W * 0.5, W * 0.76,
             (255, 255, 255, 238))
    sparkle(draw, W * 0.765, W * 0.235, 32 * SS, 9 * SS, (255, 224, 102, 255))
    return badge


# ---------------------------------------------------------------- enemy_idle.png (Idle + Patrol)

def make_enemy_idle() -> Image.Image:
    pad, radius = 40 * SS, 96 * SS
    mask = rounded_mask(pad, radius)
    badge = make_badge(mask, [
        (0.00, (252, 252, 254)),  # neutral bright grey -> takes the FSM tint cleanly
        (0.50, (226, 228, 236)),
        (1.00, (182, 186, 200)),
    ])

    dark = (48, 52, 66, 235)
    border = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    bd = ImageDraw.Draw(border)
    bd.rounded_rectangle([pad, pad, W - pad, W - pad], radius=radius,
                         outline=dark, width=10 * SS)
    badge = Image.alpha_composite(badge, border)

    draw = ImageDraw.Draw(badge)
    # Calm robot visor: one rounded slot with two round eyes and a short mouth.
    visor = [W * 0.21, W * 0.27, W * 0.79, W * 0.57]
    draw.rounded_rectangle(visor, radius=66 * SS, fill=dark)
    eye_r = 36 * SS
    for cx in (W * 0.39, W * 0.61):
        draw.ellipse([cx - eye_r, W * 0.42 - eye_r, cx + eye_r, W * 0.42 + eye_r],
                     fill=(250, 250, 252, 255))
    draw.rounded_rectangle([W * 0.42, W * 0.645, W * 0.58, W * 0.645 + 16 * SS],
                           radius=8 * SS, fill=dark)
    centered(draw, "GUARD", font("bahnschrift.ttf", 56 * SS), W * 0.5, W * 0.80,
             dark, shadow=(255, 255, 255, 90))
    return badge


# ---------------------------------------------------------------- enemy_chase.png (Chase + Attack)

def make_enemy_chase() -> Image.Image:
    pad = 42 * SS
    mask = circle_mask(pad)
    badge = make_badge(mask, [
        (0.00, (255, 253, 248)),  # neutral, slightly warm bright grey
        (0.50, (236, 232, 224)),
        (1.00, (194, 188, 178)),
    ])

    dark = (46, 44, 56, 240)
    border = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    ImageDraw.Draw(border).ellipse([pad, pad, W - pad, W - pad], outline=dark, width=10 * SS)
    badge = Image.alpha_composite(badge, border)

    draw = ImageDraw.Draw(badge)
    # Angry slanted eyes.
    draw.polygon([(W * 0.26, W * 0.34), (W * 0.47, W * 0.42), (W * 0.28, W * 0.50)], fill=dark)
    draw.polygon([(W * 0.74, W * 0.34), (W * 0.53, W * 0.42), (W * 0.72, W * 0.50)], fill=dark)
    # Jagged mouth.
    mouth = [(W * 0.32, W * 0.68), (W * 0.41, W * 0.61), (W * 0.50, W * 0.68),
             (W * 0.59, W * 0.61), (W * 0.68, W * 0.68)]
    draw.line(mouth, fill=dark, width=15 * SS, joint="curve")
    for px, py in mouth:
        r = 7.5 * SS
        draw.ellipse([px - r, py - r, px + r, py + r], fill=dark)
    centered(draw, "CHASE", font("bahnschrift.ttf", 54 * SS), W * 0.5, W * 0.80,
             dark, shadow=(255, 255, 255, 90))
    return badge


# ---------------------------------------------------------------- obstacle.png (spinning object)

def make_obstacle() -> Image.Image:
    pad, cut = 40 * SS, 150 * SS
    points = octagon_points(pad, cut)
    mask = octagon_mask(points)
    badge = make_badge(mask, [
        (0.00, (255, 221, 100)),  # amber
        (0.50, (255, 140, 48)),   # orange
        (1.00, (204, 62, 42)),    # deep red
    ])

    # Hazard stripes clipped to the octagon.
    stripes = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    sd = ImageDraw.Draw(stripes)
    step = 74 * SS
    for x in range(-W, W * 2, step):
        sd.line([(x, W), (x + W, 0)], fill=(0, 0, 0, 34), width=30 * SS)
    badge = Image.alpha_composite(badge, layer_clipped(stripes, mask))

    border = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    bd = ImageDraw.Draw(border)
    bd.line(points + [points[0]], fill=(255, 255, 255, 235), width=10 * SS, joint="curve")
    badge = Image.alpha_composite(badge, border)

    draw = ImageDraw.Draw(badge)
    # Bold crate "X".
    x0, y0, x1, y1 = W * 0.31, W * 0.27, W * 0.69, W * 0.63
    for dx, dy in ((6 * SS, 8 * SS),):
        draw.line([(x0 + dx, y0 + dy), (x1 + dx, y1 + dy)], fill=(0, 0, 0, 70), width=46 * SS)
        draw.line([(x1 + dx, y0 + dy), (x0 + dx, y1 + dy)], fill=(0, 0, 0, 70), width=46 * SS)
    draw.line([(x0 - 8 * SS, y0 - 8 * SS), (x1 - 8 * SS, y1 - 8 * SS)],
              fill=(255, 255, 255, 245), width=44 * SS)
    draw.line([(x1 - 8 * SS, y0 - 8 * SS), (x0 - 8 * SS, y1 - 8 * SS)],
              fill=(255, 255, 255, 245), width=44 * SS)
    centered(draw, "OBSTACLE", font("bahnschrift.ttf", 46 * SS), W * 0.5, W * 0.80,
             (255, 255, 255, 245), shadow=(0, 0, 0, 110))
    return badge


def main() -> None:
    save(make_player(), "player.png")
    save(make_enemy_idle(), "enemy_idle.png")
    save(make_enemy_chase(), "enemy_chase.png")
    save(make_obstacle(), "obstacle.png")


if __name__ == "__main__":
    main()
