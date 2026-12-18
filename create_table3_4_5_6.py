#!/usr/bin/env python3
"""
Build Tables 3-6 (seed-aggregated, mean ± std) from the JSON files written by train.py.

    Table 3: In-sample IoU            (test_metrics, or validation_metrics with --validation)
    Table 4: In-sample accuracy       (test_metrics, or validation_metrics with --validation)
    Table 5: Out-of-sample IoU        (bolivia_metrics)
    Table 6: Out-of-sample accuracy   (bolivia_metrics)

Usage (from the repo root, after the five train.py runs have finished):

    python make_tables.py
    python make_tables.py --logs-dir ./logs/Table_3_4_5_6 --out-dir ./tables
    python make_tables.py --validation        # in-sample tables use "validation_metrics"

Each cell is  mean ± std  over the seeds (std = sample std, ddof=1, computed from the
per-seed values stored in the JSON). The best mean per column (i.e. per model and
metric, across losses) is shown in bold, as in the reference tables.

Outputs per table N: tableN.png, tableN.csv, tableN.md, tableN.tex
Plus: all_results_long.csv (every mean/std/per-seed value).

With --validation and no explicit --out-dir, outputs go to <logs-dir>/tables_validation
so the test-based tables are not overwritten.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# (loss key used for matching, label in the table)
LOSSES = [
    ("bce", "WCE"),
    ("diceloss", "Dice"),
    ("focal", "Focal"),
    ("tversky", "Tversky"),
    ("lovasz", "Lovasz"),
]
# result-file prefix (upper-cased --loss_func) -> loss key
PREFIX_TO_LOSS = {k.upper(): k for k, _ in LOSSES}

MODELS = [
    ("unet", "U-Net"),
    ("prithvi", "Prithvi"),
    ("prithvi_unet", "Prithvi U-Net"),
]

IOU_METRICS = [("Avg_IOU", "Avg IoU"), ("IOU_floods", "Flood IoU"), ("IOU_non_floods", "Non-flood IoU")]
ACC_METRICS = [("Avg_ACC", "Avg Acc"), ("ACC_floods", "Flood Acc"), ("ACC_non_floods", "Non-flood Acc")]

TABLES = {
    3: dict(split="test_metrics", metrics=IOU_METRICS, caption="Table 3: In-sample IoU results."),
    4: dict(split="test_metrics", metrics=ACC_METRICS, caption="Table 4: In-sample test accuracy."),
    5: dict(split="bolivia_metrics", metrics=IOU_METRICS, caption="Table 5: Out-of-sample IoU results (Bolivia)."),
    6: dict(split="bolivia_metrics", metrics=ACC_METRICS, caption="Table 6: Out-of-sample accuracy results (Bolivia)."),
}

TEST_SPLIT = "test_metrics"
VALIDATION_SPLIT = "validation_metrics"
OUT_OF_SAMPLE_SPLIT = "bolivia_metrics"


def get_tables(use_validation: bool = False):
    """Return the table specs; with use_validation, the in-sample split becomes validation_metrics."""
    if not use_validation:
        return {num: dict(spec) for num, spec in TABLES.items()}
    tables = {}
    for num, spec in TABLES.items():
        spec = dict(spec)
        if spec["split"] == TEST_SPLIT:
            spec["split"] = VALIDATION_SPLIT
            spec["caption"] = (spec["caption"]
                               .replace("In-sample test accuracy", "In-sample validation accuracy")
                               .replace("In-sample IoU results", "In-sample validation IoU results"))
        tables[num] = spec
    return tables


# --------------------------------------------------------------------------- loading
def load_results(logs_dir: Path, seeds_tag: str = None):
    """Return {loss_key: {model_key: (entry, path)}}. Newest file wins on duplicates."""
    files = []
    for p in logs_dir.rglob("*.json"):
        loss = PREFIX_TO_LOSS.get(p.name.split("_")[0].upper())
        if loss is None:
            continue
        if seeds_tag and seeds_tag not in p.name:
            continue
        files.append((p.stat().st_mtime, loss, p))

    results = {}
    for _, loss, p in sorted(files):  # oldest first -> newest overwrites
        try:
            data = json.loads(p.read_text())
        except Exception as e:
            print(f"[warn] cannot parse {p}: {e}", file=sys.stderr)
            continue
        if not isinstance(data, list):
            continue
        for entry in data:
            if isinstance(entry, dict) and "aggregate" in entry and "model_name" in entry:
                results.setdefault(loss, {})[entry["model_name"]] = (entry, p)
    return results


def get_stat(entry, split, metric):
    """(mean, std, n_seeds, per_seed) across seeds."""
    m = entry["aggregate"][split][metric]
    per_seed = m.get("per_seed")
    if per_seed and len(per_seed) > 1:
        arr = np.asarray(per_seed, dtype=float)
        return float(arr.mean()), float(arr.std(ddof=1)), len(arr), list(arr)
    return float(m["mean"]), float(m.get("std", 0.0)), len(per_seed) if per_seed else 1, per_seed or []


def has_split(entry, split):
    return split in entry.get("aggregate", {})


def build_grid(results, spec):
    """grid[loss][model][metric] = (mean, std) or None ; best[model][metric] = max mean."""
    grid = {}
    for loss, _ in LOSSES:
        grid[loss] = {}
        for model, _ in MODELS:
            grid[loss][model] = {}
            item = results.get(loss, {}).get(model)
            if item is not None and not has_split(item[0], spec["split"]):
                print(f"[warn] {loss}/{model}: no '{spec['split']}' in {item[1].name}", file=sys.stderr)
                item = None
            for metric, _ in spec["metrics"]:
                if item is None:
                    grid[loss][model][metric] = None
                else:
                    mean, std, _, _ = get_stat(item[0], spec["split"], metric)
                    grid[loss][model][metric] = (mean, std)
    best = {}
    for model, _ in MODELS:
        best[model] = {}
        for metric, _ in spec["metrics"]:
            vals = [grid[l][model][metric][0] for l, _ in LOSSES if grid[l][model][metric] is not None]
            best[model][metric] = max(vals) if vals else None
    return grid, best


def cell_text(cell):
    return "n/a" if cell is None else f"{cell[0]:.4f} ± {cell[1]:.4f}"


def is_best(cell, best_val):
    return cell is not None and best_val is not None and round(cell[0], 4) == round(best_val, 4)


# --------------------------------------------------------------------------- writers
def write_csv(path, grid, spec):
    cols = ["Loss"] + [f"{ml} | {mtl}" for _, ml in MODELS for _, mtl in spec["metrics"]]
    rows = []
    for loss, ll in LOSSES:
        row = [ll]
        for model, _ in MODELS:
            for metric, _ in spec["metrics"]:
                row.append(cell_text(grid[loss][model][metric]))
        rows.append(row)
    pd.DataFrame(rows, columns=cols).to_csv(path, index=False)


def write_markdown(path, grid, best, spec):
    cols = ["Loss"] + [f"{ml} {mtl}" for _, ml in MODELS for _, mtl in spec["metrics"]]
    lines = [f"**{spec['caption']}**", "",
             "| " + " | ".join(cols) + " |",
             "|" + "|".join(["---"] * len(cols)) + "|"]
    for loss, ll in LOSSES:
        cells = [f"**{ll}**"]
        for model, _ in MODELS:
            for metric, _ in spec["metrics"]:
                c = grid[loss][model][metric]
                t = cell_text(c)
                cells.append(f"**{t}**" if is_best(c, best[model][metric]) else t)
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Values are mean ± std over seeds (sample std, ddof=1); best mean per column in bold."]
    Path(path).write_text("\n".join(lines) + "\n")


def write_latex(path, grid, best, spec):
    n = len(spec["metrics"])
    out = [r"\begin{table}[t]", r"\centering", rf"\caption{{{spec['caption']}}}",
           r"\resizebox{\textwidth}{!}{%",
           r"\begin{tabular}{l" + (" " + "c" * n) * len(MODELS) + "}", r"\toprule"]
    head = " & ".join(rf"\multicolumn{{{n}}}{{c}}{{{ml}}}" for _, ml in MODELS)
    out.append(rf" & {head} \\")
    out.append(" ".join(rf"\cmidrule(lr){{{2 + i * n}-{1 + (i + 1) * n}}}" for i in range(len(MODELS))))
    out.append("Loss & " + " & ".join(mtl for _ in MODELS for _, mtl in spec["metrics"]) + r" \\")
    out.append(r"\midrule")
    for loss, ll in LOSSES:
        cells = [rf"\textbf{{{ll}}}"]
        for model, _ in MODELS:
            for metric, _ in spec["metrics"]:
                c = grid[loss][model][metric]
                if c is None:
                    t = "n/a"
                else:
                    t = rf"{c[0]:.4f} $\pm$ {c[1]:.4f}"
                cells.append(rf"\textbf{{{t}}}" if is_best(c, best[model][metric]) else t)
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    Path(path).write_text("\n".join(out) + "\n")


def write_png(path, grid, best, spec, dpi=200):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    n = len(spec["metrics"])
    w_loss, w_cell = 1.3, 1.95
    h_h1, h_h2, h_row = 0.6, 1.0, 0.55
    W = w_loss + w_cell * n * len(MODELS)
    H = h_h1 + h_h2 + h_row * len(LOSSES)
    edge = "#b0b0b0"

    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    def box(x, y, w, h, text, bold=False, size=13):
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=edge, linewidth=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
                fontweight="bold" if bold else "normal")

    box(0, 0, w_loss, h_h1 + h_h2, "Loss", bold=True, size=15)
    for mi, (_, ml) in enumerate(MODELS):
        x0 = w_loss + mi * n * w_cell
        box(x0, 0, n * w_cell, h_h1, ml, bold=True, size=15)
        for k, (_, mtl) in enumerate(spec["metrics"]):
            label = mtl.replace("Non-flood ", "Non-flood\n").replace("Avg ", "Avg\n").replace("Flood ", "Flood\n") \
                if not mtl.startswith("Non-flood") else mtl.replace("Non-flood ", "Non-flood\n")
            box(x0 + k * w_cell, h_h1, w_cell, h_h2, label, bold=True, size=12)

    for ri, (loss, ll) in enumerate(LOSSES):
        y = h_h1 + h_h2 + ri * h_row
        box(0, y, w_loss, h_row, ll, bold=True, size=13)
        for mi, (model, _) in enumerate(MODELS):
            for k, (metric, _) in enumerate(spec["metrics"]):
                c = grid[loss][model][metric]
                x = w_loss + (mi * n + k) * w_cell
                box(x, y, w_cell, h_row, cell_text(c), bold=is_best(c, best[model][metric]), size=11)

    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_long_csv(path, results, in_sample_split):
    rows = []
    for loss, ll in LOSSES:
        for model, ml in MODELS:
            item = results.get(loss, {}).get(model)
            if item is None:
                continue
            entry, src = item
            for split in (in_sample_split, OUT_OF_SAMPLE_SPLIT):
                if not has_split(entry, split):
                    continue
                for metric in entry["aggregate"][split]:
                    mean, std, n, per_seed = get_stat(entry, split, metric)
                    rows.append(dict(loss=ll, model=ml, split=split, metric=metric, mean=mean, std=std,
                                     n_seeds=n, per_seed=json.dumps(per_seed), source=str(src)))
    pd.DataFrame(rows).to_csv(path, index=False)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Generate Tables 3-6 from train.py result JSONs.")
    ap.add_argument("--logs-dir", default="./logs/Table_3_4_5_6", help="Directory searched recursively for result JSONs.")
    ap.add_argument("--out-dir", default=None,
                    help="Output directory (default: <logs-dir>/tables, or <logs-dir>/tables_validation with --validation).")
    ap.add_argument("--seeds-tag", default="seeds_12-21-48-80-124",
                    help="Only use result files whose name contains this string ('' to disable).")
    ap.add_argument("--validation", action="store_true",
                    help="Use 'validation_metrics' instead of 'test_metrics' for the in-sample tables (3 and 4).")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    logs_dir = Path(args.logs_dir)
    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        out_dir = logs_dir / ("tables_validation" if args.validation else "tables")
    out_dir.mkdir(parents=True, exist_ok=True)

    in_sample_split = VALIDATION_SPLIT if args.validation else TEST_SPLIT
    tables = get_tables(args.validation)

    results = load_results(logs_dir, args.seeds_tag or None)
    if not results:
        sys.exit(f"No result JSON files found under {logs_dir} (seeds filter: '{args.seeds_tag}').")

    print(f"[info] in-sample split: {in_sample_split}")

    # report what was found
    for loss, ll in LOSSES:
        for model, ml in MODELS:
            item = results.get(loss, {}).get(model)
            if item is None:
                print(f"[warn] missing: {ll} / {ml}")
            elif not has_split(item[0], in_sample_split):
                print(f"[warn] {ll} / {ml}: '{in_sample_split}' not found in {item[1].name}")
            else:
                n = get_stat(item[0], in_sample_split, "Avg_IOU")[2]
                print(f"[ok] {ll:8s} / {ml:14s} {n} seeds  <- {item[1].name}")

    for num, spec in tables.items():
        grid, best = build_grid(results, spec)
        write_csv(out_dir / f"table{num}.csv", grid, spec)
        write_markdown(out_dir / f"table{num}.md", grid, best, spec)
        write_latex(out_dir / f"table{num}.tex", grid, best, spec)
        write_png(out_dir / f"table{num}.png", grid, best, spec, dpi=args.dpi)
        print(f"[saved] {spec['caption']} -> {out_dir}/table{num}.(png|csv|md|tex)")

    write_long_csv(out_dir / "all_results_long.csv", results, in_sample_split)
    print(f"[saved] {out_dir}/all_results_long.csv")


if __name__ == "__main__":
    main()