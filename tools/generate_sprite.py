"""Generate textures/sprite.png (512x512 RGBA) used by the Vulkan triangle app.

Requires Pillow and numpy. The output is committed to textures/ so the app does
not need Python at build/run time.
"""

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

SIZE = 512
SS = 2  # supersampling factor for crisp edges
W = SIZE * SS

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "textures" / "sprite.png"


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    for candidate in (
        Path(r"C:\Windows\Fonts") / name,
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
    ):
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size)
    return ImageFont.load_default()


def gradient_image() -> Image.Image:
    y, x = np.mgrid[0:W, 0:W].astype(np.float32)
    t = (x + y) / (2.0 * (W - 1))  # 0 = top-left, 1 = bottom-right

    stops = [
        (0.00, (0x19, 0xC8, 0xE8)),  # cyan
        (0.48, (0x6D, 0x3A, 0xED)),  # violet
        (1.00, (0xF4, 0x63, 0xA8)),  # pink
    ]
    rgb = np.zeros((W, W, 3), dtype=np.float32)
    for (t0, c0), (t1, c1) in zip(stops, stops[1:]):
        mask = (t >= t0) & (t <= t1)
        local = ((t[mask] - t0) / (t1 - t0))[:, None]
        rgb[mask] = np.array(c0, np.float32) * (1.0 - local) + np.array(c1, np.float32) * local

    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB").convert("RGBA")


def main() -> None:
    pad = 40 * SS
    radius = 96 * SS

    mask = Image.new("L", (W, W), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        [pad, pad, W - pad, W - pad], radius=radius, fill=255
    )

    badge = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    badge.paste(gradient_image(), (0, 0), mask)

    # Soft glossy highlight in the upper-left, clipped to the badge.
    gloss = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    ImageDraw.Draw(gloss).ellipse(
        [-W * 0.25, -W * 0.80, W * 0.95, W * 0.36], fill=(255, 255, 255, 46)
    )
    gloss = gloss.filter(ImageFilter.GaussianBlur(22 * SS))
    gloss.putalpha(ImageChops.multiply(gloss.getchannel("A"), mask))
    badge = Image.alpha_composite(badge, gloss)

    # Borders.
    border = Image.new("RGBA", (W, W), (0, 0, 0, 0))
    bd = ImageDraw.Draw(border)
    bd.rounded_rectangle(
        [pad, pad, W - pad, W - pad],
        radius=radius,
        outline=(255, 255, 255, 235),
        width=10 * SS,
    )
    bd.rounded_rectangle(
        [pad + 18 * SS, pad + 18 * SS, W - pad - 18 * SS, W - pad - 18 * SS],
        radius=max(radius - 18 * SS, 8),
        outline=(255, 255, 255, 70),
        width=2 * SS,
    )
    badge = Image.alpha_composite(badge, border)

    draw = ImageDraw.Draw(badge)

    def centered(text: str, fnt, cx: float, cy: float, fill, shadow: bool = True) -> None:
        if shadow:
            draw.text(
                (cx + 7 * SS, cy + 9 * SS),
                text,
                font=fnt,
                fill=(0, 0, 0, 85),
                anchor="mm",
            )
        draw.text((cx, cy), text, font=fnt, fill=fill, anchor="mm")

    centered("V", font("segoeuib.ttf", 340 * SS), W * 0.5, W * 0.44, (255, 255, 255, 255))
    centered("VULKAN", font("bahnschrift.ttf", 62 * SS), W * 0.5, W * 0.76,
             (255, 255, 255, 238))
    # Four-point sparkle in the top-right corner.
    cx, cy = W * 0.765, W * 0.235
    outer, inner = 32 * SS, 9 * SS
    points = []
    for i in range(8):
        angle = -math.pi / 2 + i * math.pi / 4
        radius = outer if i % 2 == 0 else inner
        points.append((cx + radius * math.cos(angle), cy + radius * math.sin(angle)))
    draw.polygon(points, fill=(255, 224, 102, 255))

    final = badge.resize((SIZE, SIZE), Image.LANCZOS)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    final.save(OUT)
    print(f"Wrote {OUT} ({final.size[0]}x{final.size[1]}, {final.mode})")


if __name__ == "__main__":
    main()
