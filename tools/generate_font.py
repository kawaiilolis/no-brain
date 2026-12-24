"""Generate the bitmap font atlas used by the Step 17 UI text (HUD).

Outputs (committed under textures/ and tools/, no Python needed at runtime):
  textures/font_atlas.png  - 16 columns x 6 rows of 32x32 px cells = 512x192 px
                             RGBA, ASCII 0x20..0x7F in row-major order
                             (cell index = codepoint - 0x20).
                             White glyphs (255,255,255) on a fully transparent
                             background: alpha = glyph coverage.
  tools/font_atlas.json    - metadata mirrored by the constants in src/main.cpp
                             (kFontColumns, kFontRows, kFontCellPx,
                              kFontFirstChar, kFontLastChar, kFontAdvanceRatio).

Layout contract (src/main.cpp + shaders/sprite.vert/frag):
  * monospace font, bold, every glyph drawn with Pillow anchor "mm" at the cell
    centre -> same vertical baseline for all characters, ink centred in cell;
  * the cell is square and the on-screen glyph quad is the whole cell, so the
    font's horizontal advance (advance_px / cell_px = advance_ratio) is the only
    spacing value the C++ text renderer needs;
  * the font size is auto-fitted so all ink stays >= 2 px inside the 32x32 cell
    (no bilinear bleeding between neighbour cells);
  * codepoints whose cell would be empty (0x7F DEL has no glyph in most fonts)
    get a small hollow placeholder box; space (0x20) stays empty and is skipped
    by the renderer.

Requires Pillow:  python tools/generate_font.py
"""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

CELL = 32
COLS = 16
ROWS = 6
FIRST_CODEPOINT = 0x20
LAST_CODEPOINT = 0x7F
PADDING = 2  # minimum transparent margin inside every cell (px)

ROOT = Path(__file__).resolve().parent.parent
OUT_PNG = ROOT / "textures" / "font_atlas.png"
OUT_JSON = Path(__file__).resolve().parent / "font_atlas.json"

FONT_CANDIDATES = (
    # Windows
    Path(r"C:\Windows\Fonts\consolab.ttf"),
    Path(r"C:\Windows\Fonts\courbd.ttf"),
    # Linux / MSYS2
    Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
    Path("/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf"),
    # macOS
    Path("/Library/Fonts/Courier New Bold.ttf"),
)


def load_font(size: int):
    for candidate in FONT_CANDIDATES:
        if candidate.exists():
            return ImageFont.truetype(str(candidate), size), candidate.name
    return ImageFont.load_default(), "<PIL default>"


def ink_bounds(font) -> tuple[int, int, int, int]:
    """Union of the ink bounding boxes of all glyphs, relative to anchor 'mm'."""
    boxes = []
    for cp in range(FIRST_CODEPOINT, LAST_CODEPOINT + 1):
        box = font.getbbox(chr(cp), anchor="mm")
        if box is not None:
            boxes.append(box)
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def pick_font():
    """Largest size whose ink fits inside [-(CELL/2-PADDING), +(CELL/2-PADDING)]."""
    limit = CELL / 2 - PADDING
    for size in range(30, 11, -1):
        font, name = load_font(size)
        x0, y0, x1, y1 = ink_bounds(font)
        if x0 >= -limit and y0 >= -limit and x1 <= limit and y1 <= limit:
            return font, name, size, (x0, y0, x1, y1)
    raise RuntimeError("No font candidate fits the 32x32 cell")


def main() -> None:
    font, font_name, font_size, bounds = pick_font()
    ascent, descent = font.getmetrics()
    advance = float(font.getlength("M"))
    atlas_w, atlas_h = COLS * CELL, ROWS * CELL

    mask = Image.new("L", (atlas_w, atlas_h), 0)
    draw = ImageDraw.Draw(mask)
    placeholders = []
    for cp in range(FIRST_CODEPOINT, LAST_CODEPOINT + 1):
        index = cp - FIRST_CODEPOINT
        col, row = index % COLS, index // COLS
        cx, cy = col * CELL + CELL // 2, row * CELL + CELL // 2
        ch = chr(cp)
        draw.text((cx, cy), ch, font=font, fill=255, anchor="mm")
        if cp == 0x20:
            continue
        cell_box = mask.crop((col * CELL, row * CELL, (col + 1) * CELL, (row + 1) * CELL)).getbbox()
        if cell_box is None:
            # No usable glyph in this font (typically 0x7F DEL): hollow box.
            draw.rectangle([cx - 6, cy - 8, cx + 6, cy + 8], outline=255, width=2)
            placeholders.append(cp)

    # Verify every cell keeps the requested transparent padding.
    for cp in range(FIRST_CODEPOINT, LAST_CODEPOINT + 1):
        index = cp - FIRST_CODEPOINT
        col, row = index % COLS, index // COLS
        box = mask.crop((col * CELL, row * CELL, (col + 1) * CELL, (row + 1) * CELL)).getbbox()
        if box is None:
            continue
        if box[0] < 1 or box[1] < 1 or box[2] > CELL - 1 or box[3] > CELL - 1:
            raise RuntimeError(f"Glyph 0x{cp:02X} touches cell edge: {box}")

    # White RGB (so the tint colour in the shader is the text colour) + coverage alpha.
    white = Image.new("L", (atlas_w, atlas_h), 255)
    atlas = Image.merge("RGBA", (white, white, white, mask))
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    atlas.save(OUT_PNG, optimize=True)

    meta = {
        "atlas": "textures/font_atlas.png",
        "atlas_width": atlas_w,
        "atlas_height": atlas_h,
        "columns": COLS,
        "rows": ROWS,
        "cell_px": CELL,
        "first_codepoint": FIRST_CODEPOINT,
        "last_codepoint": LAST_CODEPOINT,
        "glyph_count": LAST_CODEPOINT - FIRST_CODEPOINT + 1,
        "index_rule": "index = codepoint - first_codepoint; col = index % columns; row = index // columns",
        "uv_rect_glsl": "u0 = col / columns, v0 = row / rows, u1 = (col+1) / columns, v1 = (row+1) / rows (v=0 is the top row)",
        "font_file": font_name,
        "font_px": font_size,
        "ascent_px": ascent,
        "descent_px": descent,
        "advance_px": round(advance, 4),
        "advance_ratio": round(advance / CELL, 6),
        "ink_bounds_px_anchor_mm": list(bounds),
        "placeholder_codepoints": placeholders,
        "padding_px": PADDING,
    }
    OUT_JSON.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT_PNG} ({atlas_w}x{atlas_h}, {OUT_PNG.stat().st_size} bytes)")
    print(f"wrote {OUT_JSON}: {json.dumps(meta)}")


if __name__ == "__main__":
    main()
