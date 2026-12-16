"""Draws a flat potion icon for local demos and tests."""

from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent / "sample_potion.png"
SCALE = 3
W = H = 768


def box(x0, y0, x1, y1):
    return [int(v * SCALE) for v in (x0, y0, x1, y1)]


def ellipse(draw, cx, cy, rx, ry, fill, outline=None, width=0):
    draw.ellipse(box(cx - rx, cy - ry, cx + rx, cy + ry), fill=fill, outline=outline, width=width * SCALE)


def main():
    img = Image.new("RGB", (W * SCALE, H * SCALE), (250, 248, 243))
    d = ImageDraw.Draw(img)
    ink = (30, 26, 46)
    ellipse(d, 384, 475, 208, 196, ink)
    d.rounded_rectangle(box(332, 228, 436, 350), radius=10 * SCALE, fill=ink)
    ellipse(d, 384, 238, 62, 22, ink)
    ellipse(d, 384, 478, 190, 178, (172, 222, 224))
    d.rectangle(box(344, 242, 424, 330), fill=(172, 222, 224))
    ellipse(d, 384, 474, 158, 150, (222, 80, 72))
    d.pieslice(box(384 - 158, 474 - 150, 384 + 158, 474 + 150), 200, 340, fill=(240, 122, 108))
    d.ellipse(box(232, 400, 288, 480), fill=(255, 255, 255))
    d.ellipse(box(250, 545, 275, 570), fill=(255, 255, 255))
    ellipse(d, 384, 478, 190, 178, None, outline=ink, width=12)
    d.rounded_rectangle(box(314, 160, 454, 248), radius=14 * SCALE, fill=(198, 139, 89))
    d.rectangle(box(314, 160, 356, 248), fill=(224, 168, 110))
    ellipse(d, 384, 158, 72, 20, (198, 139, 89))
    d.ellipse(box(342, 145, 382, 163), fill=(232, 184, 132))
    for i in range(0, W, 4):
        d.line([(i * SCALE, 0), (i * SCALE, 6 * SCALE)], fill=(250, 248, 243), width=2 * SCALE)
    out = img.resize((W, H), Image.Resampling.LANCZOS)
    out.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
