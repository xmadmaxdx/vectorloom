"""Interactive Colab dashboard: sliders re-run the vectorizer on the current image."""

from pathlib import Path

from .export import save_asset, summary_lines
from .vectorize import vectorize_array


def _draw_collider(ax, hitbox):
    from matplotlib.patches import Polygon

    poly = hitbox.get("collider_polygon") or []
    if len(poly) >= 3:
        ax.add_patch(Polygon(poly, closed=True, fill=False, edgecolor="#00E5FF", linewidth=2.0))
        pts = poly + [poly[0]]
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "o", color="#00E5FF", markersize=3)
    hull = hitbox.get("convex_hull") or []
    if len(hull) >= 3:
        ax.add_patch(Polygon(hull, closed=True, fill=False, edgecolor="#FFEA00", linewidth=1.2, linestyle="--"))


def build_dashboard(
    image,
    asset_name="asset",
    generator=None,
    prompt=None,
    sketch=None,
    seed=42,
    max_colors=6,
    simplify_tolerance=1.5,
    background_tolerance=0.085,
    seam_stroke=0.6,
    work_size=512,
    out_root="outputs",
    generation_meta=None,
    **gen_kwargs,
):
    import ipywidgets as widgets

    state = {
        "image": image,
        "seed": int(seed),
        "generation_meta": dict(generation_meta or {}),
        "result": None,
    }
    colors = widgets.IntSlider(value=max_colors, min=2, max=12, step=1, description="Colors")
    smooth = widgets.FloatSlider(
        value=simplify_tolerance, min=0.3, max=4.0, step=0.1, description="Smooth", continuous_update=False
    )
    bgcut = widgets.FloatSlider(
        value=background_tolerance, min=0.02, max=0.25, step=0.005, description="BG cut", continuous_update=False
    )
    seam = widgets.FloatSlider(value=seam_stroke, min=0.0, max=1.5, step=0.1, description="Seam", continuous_update=False)
    keep_bg = widgets.Checkbox(value=False, description="Keep background")
    show_hitbox = widgets.Checkbox(value=True, description="Collider overlay")
    note = widgets.HTML(value="")
    out = widgets.Output()
    save_btn = widgets.Button(description="Save output", button_style="success", icon="save")
    reroll = None
    if generator is not None and prompt:
        reroll = widgets.Button(description="New seed", button_style="info", icon="refresh")

    def render():
        with out:
            out.clear_output(wait=True)
            try:
                result = vectorize_array(
                    state["image"],
                    max_colors=int(colors.value),
                    simplify_tolerance=float(smooth.value),
                    work_size=int(work_size),
                    background_tolerance=float(bgcut.value),
                    keep_background=bool(keep_bg.value),
                    seam_stroke=float(seam.value),
                    asset_name=asset_name,
                    seed=0,
                )
            except Exception as exc:
                print("Vectorize failed:", exc)
                return
            state["result"] = result
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 4, figsize=(19, 5.2))
            axes[0].imshow(state["image"].convert("RGB"))
            axes[0].set_title(f"Raster input  (seed {state['seed']})")
            axes[1].imshow(result["quantized"])
            axes[1].set_title(f"Flat palette ({len(result['layers'])} colors)")
            axes[2].imshow(result["preview"])
            axes[2].set_title("Vector render")
            axes[3].imshow(result["preview"])
            if show_hitbox.value:
                _draw_collider(axes[3], result["hitbox"])
                axes[3].set_title("Collider: polygon + hull")
            else:
                axes[3].set_title("Collider hidden")
            for ax in axes:
                ax.axis("off")
            fig.tight_layout()
            plt.show()
            plt.close(fig)
            print(summary_lines(result["hitbox"]))

    def on_save(_):
        if state["result"] is None:
            return
        saved = save_asset(
            state["result"],
            Path(out_root) / asset_name,
            name=asset_name,
            extra_meta=state["generation_meta"] or None,
        )
        with out:
            print("saved:", saved["dir"])

    def on_reroll(_):
        if generator is None or not prompt:
            return
        with out:
            out.clear_output(wait=True)
            print("generating a new image ...")
        try:
            new_seed = (state["seed"] + 1) % 2147483647
            gen_res = generator.generate(prompt=prompt, sketch=sketch, seed=new_seed, **gen_kwargs)
            state["image"] = gen_res.image
            state["seed"] = new_seed
            state["generation_meta"] = gen_res.meta
        except Exception as exc:
            with out:
                print("Generation failed:", exc)
            return
        render()

    for w in (colors, smooth, bgcut, seam, keep_bg, show_hitbox):
        w.observe(lambda change: render(), names="value")
    save_btn.on_click(on_save)
    if reroll is not None:
        reroll.on_click(on_reroll)
    buttons = [save_btn] + ([reroll] if reroll is not None else [])
    box = widgets.VBox(
        [
            note,
            widgets.HBox([colors, smooth]),
            widgets.HBox([bgcut, seam]),
            widgets.HBox([keep_bg, show_hitbox] + buttons),
            out,
        ]
    )
    render()
    return box


def launch_dashboard(*args, **kwargs):
    from IPython.display import display

    box = build_dashboard(*args, **kwargs)
    display(box)
    return box
