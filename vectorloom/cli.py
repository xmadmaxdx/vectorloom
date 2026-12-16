"""Command line entry point: vectorize one image or run the built-in demo."""

import argparse
import json
import sys
from pathlib import Path

from .export import save_asset, summary_lines
from .vectorize import vectorize_file

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "examples" / "sample_potion.png"


def _add_common(p):
    p.add_argument("--out", default="outputs/asset")
    p.add_argument("--name", default=None)
    p.add_argument("--colors", type=int, default=6)
    p.add_argument("--tolerance", type=float, default=1.5)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--bg-tolerance", type=float, default=0.085)
    p.add_argument("--keep-background", action="store_true")
    p.add_argument("--min-region-pct", type=float, default=0.00014)
    p.add_argument("--seam-stroke", type=float, default=0.6)
    p.add_argument("--corner-deg", type=float, default=60.0)
    p.add_argument("--save-baseline", action="store_true")
    p.add_argument("--quiet", action="store_true")


def _run(args, input_path):
    result = vectorize_file(
        input_path,
        asset_name=args.name or Path(input_path).stem,
        max_colors=args.colors,
        simplify_tolerance=args.tolerance,
        work_size=args.size,
        background_tolerance=args.bg_tolerance,
        keep_background=args.keep_background,
        min_region_pct=args.min_region_pct,
        seam_stroke=args.seam_stroke,
        corner_deg=args.corner_deg,
    )
    saved = save_asset(result, args.out, name=args.name, save_baseline=args.save_baseline)
    print(summary_lines(saved["hitbox_data"]))
    print(f"saved      : {saved['dir']}")
    if not args.quiet:
        print("files      : asset.svg, hitbox.json, preview.png, quantized.png, input_512.png")
    return saved


def main(argv=None):
    parser = argparse.ArgumentParser(prog="vectorloom", description="Layered SVG + hitbox generator for flat game icons.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    pv = sub.add_parser("vectorize", help="raster image -> SVG + hitbox JSON")
    pv.add_argument("--input", required=True)
    _add_common(pv)
    pd = sub.add_parser("demo", help="vectorize the bundled sample potion icon")
    _add_common(pd)
    pd.set_defaults(out="outputs/demo_potion", name="health_potion")
    args = parser.parse_args(argv)
    if args.cmd == "demo":
        if not SAMPLE.exists():
            print(f"sample not found: {SAMPLE}", file=sys.stderr)
            return 2
        _run(args, SAMPLE)
        return 0
    _run(args, args.input)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
