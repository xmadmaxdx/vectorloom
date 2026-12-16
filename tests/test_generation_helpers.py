import numpy as np
from PIL import Image, ImageDraw

from vectorloom.generation import expand_prompt, prepare_sketch


def _dark_ratio(arr):
    return float((np.asarray(arr.convert("L")) < 128).mean())


def test_expand_prompt_strips_commas():
    assert expand_prompt("health potion,", "flat icon") == "health potion, flat icon"
    assert expand_prompt("orb", "") == "orb"


def test_prepare_sketch_white_paper():
    img = Image.new("RGB", (800, 600), "white")
    d = ImageDraw.Draw(img)
    d.ellipse([250, 150, 550, 450], outline="black", width=14)
    out = prepare_sketch(img, size=512)
    assert out.size == (512, 512)
    assert out.mode == "RGB"
    arr = np.asarray(out.convert("L"))
    assert arr.min() < 60
    assert float((arr > 200).mean()) > 0.7
    assert 0.01 < float((arr < 128).mean()) < 0.5


def test_prepare_sketch_dark_canvas_is_inverted():
    img = Image.new("RGB", (400, 400), (12, 12, 16))
    d = ImageDraw.Draw(img)
    d.rectangle([120, 90, 280, 310], outline=(235, 235, 235), width=12)
    out = prepare_sketch(img, size=384)
    arr = np.asarray(out.convert("L"))
    assert float((arr > 200).mean()) > 0.7
    assert float((arr < 128).mean()) > 0.02


def test_prepare_sketch_transparent_png():
    img = Image.new("RGBA", (300, 300), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.line([(60, 250), (150, 60), (240, 250), (60, 250)], fill=(10, 10, 10, 255), width=12)
    out = prepare_sketch(img, size=256, thicken=1)
    arr = np.asarray(out.convert("L"))
    assert float((arr > 200).mean()) > 0.7
    assert float((arr < 100).mean()) > 0.02


def test_pad_square_white_flattens_alpha():
    from vectorloom.lora import _pad_square_white

    img = Image.new("RGBA", (120, 60), (0, 0, 0, 0))
    ImageDraw.Draw(img).rectangle([30, 10, 90, 50], fill=(200, 30, 40, 255))
    out = _pad_square_white(img, 128)
    assert out.size == (128, 128)
    assert out.mode == "RGB"
    assert out.getpixel((0, 0)) == (255, 255, 255)
    assert out.getpixel((64, 64))[0] > 150
