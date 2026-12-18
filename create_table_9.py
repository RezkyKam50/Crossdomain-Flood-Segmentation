#!/usr/bin/env python3
"""
Standalone script for Table 9: summary of the best loss per model and the IoU drop across domains.

Columns (as in the reference table)
    Model | Total Params | Best Loss (In-Dom) | Avg IoU (In-Dom) | Best Loss (Bolivia) | Avg IoU (Bolivia)
          | Best Loss (Timor) | Avg IoU (Timor) | IoU Drop (Bol) | IoU Drop (Tim)

Definitions
    * For every model and domain, the "best loss" is the loss (WCE, Dice, Focal, Tversky, Lovasz) with the highest
      Avg IoU, where Avg IoU is the mean over seeds. Each domain picks its best loss independently.
    * IoU Drop (Bol) = Avg IoU (In-Dom) - Avg IoU (Bolivia)
      IoU Drop (Tim) = Avg IoU (In-Dom) - Avg IoU (Timor)
    * Bold: the model name always; the smallest drop per drop column.

Inputs
    In-domain + Bolivia : the JSON files written by train.py for the Table 3-6 runs
                          (aggregate -> test_metrics / bolivia_metrics -> Avg_IOU), same files create_table3_4_5_6.py reads.
    Timor               : timor_per_seed_results.json written by create_table_7_8.py (default mode, not --mode_2).
    Params              : default values below (taken from the reference table); pass --count_params to count them
                          from the actual models (needs torch + the repo's models), or --params to override by hand.

Usage
    python create_table9.py
    python create_table9.py --validation                 # in-domain = validation_metrics
    python create_table9.py --count_params --weights_path ./Prithvi_EO_V1_100M/Prithvi_EO_V1_100M.pt
    python create_table9.py --params unet=37.65 prithvi=100.93 prithvi_unet=125.29

Outputs (in --output_path): table9.png / .csv / .md / .tex
"""
import os
import sys
import csv
import json
import argparse
from pathlib import Path

import numpy as np

LOSSES = [("bce", "WCE"), ("diceloss", "Dice"), ("focal", "Focal"), ("tversky", "Tversky"), ("lovasz", "Lovasz")]
PREFIX_TO_LOSS = {k.upper(): k for k, _ in LOSSES}
LOSS_LABEL = dict(LOSSES)
MODELS = [("unet", "U-Net"), ("prithvi", "Prithvi"), ("prithvi_unet", "Prithvi U-Net")]

DEFAULT_PARAMS_M = {"unet": 37.65, "prithvi": 100.93, "prithvi_unet": 125.29}   # millions, from the reference table
METRIC = "Avg_IOU"

COLUMNS = ["Model", "Total\nParams", "Best Loss\n(In-Dom)", "Avg IoU\n(In-Dom)", "Best Loss\n(Bolivia)",
           "Avg IoU\n(Bolivia)", "Best Loss\n(Timor)", "Avg IoU\n(Timor)", "IoU Drop\n(Bol)", "IoU Drop\n(Tim)"]
DROP_COLS = (8, 9)   # column indices that are drops (lower is better -> bold)


def parse_arguments():
    p = argparse.ArgumentParser(description="Table 9: best loss per model + IoU drop across domains")
    p.add_argument("--logs_dir", default="./logs/Table_3_4_5_6", help="Directory searched recursively for train.py result JSONs.")
    p.add_argument("--seeds_tag", default="seeds_12-21-48-80-124",
                   help="Only use result files whose name contains this string ('' to disable).")
    p.add_argument("--timor_results", default="./outputs/timor_results/timor_per_seed_results.json",
                   help="JSON written by create_table_7_8.py (default mode).")
    p.add_argument("--output_path", default="./outputs/table9")
    p.add_argument("--validation", action="store_true", help="Use 'validation_metrics' instead of 'test_metrics' for In-Dom.")
    p.add_argument("--dpi", type=int, default=200)
    p.add_argument("--seeds", type=int, nargs="+", default=[12, 21, 48, 80, 124])
    p.add_argument("--paired_drop", action="store_true",
                   help="Use the in-domain best loss in every domain and compute the drop per seed (same checkpoint); "
                        "drop std = std of the per-seed differences. Written to table9_paired.*")
    p.add_argument("--params", nargs="+", default=None, help="Override params in millions, e.g. unet=37.65 prithvi=100.93")
    p.add_argument("--count_params", action="store_true", help="Count parameters from the real models (needs torch + repo).")
    p.add_argument("--weights_path", default="./Prithvi_EO_V1_100M/Prithvi_EO_V1_100M.pt")
    return p.parse_args()


# --------------------------------------------------------------------------- loading
def load_train_results(logs_dir, seeds_tag):
    """-> {loss: {model: entry}}; the newest file wins on duplicates."""
    files = []
    for p in Path(logs_dir).rglob("*.json"):
        loss = PREFIX_TO_LOSS.get(p.name.split("_")[0].upper())
        if loss is None or (seeds_tag and seeds_tag not in p.name):
            continue
        files.append((p.stat().st_mtime, loss, p))
    out = {}
    for _, loss, p in sorted(files):
        try:
            data = json.loads(p.read_text())
        except Exception as e:
            print(f"[warn] cannot parse {p}: {e}", file=sys.stderr)
            continue
        if isinstance(data, list):
            for e in data:
                if isinstance(e, dict) and "aggregate" in e and "model_name" in e:
                    out.setdefault(loss, {})[e["model_name"]] = e
    return out


def train_mean(entry, split):
    """(mean, std) over seeds of Avg_IOU for one train.py entry (None if the split is missing). Sample std, ddof=1."""
    m = entry.get("aggregate", {}).get(split, {}).get(METRIC)
    if m is None:
        return None
    ps = m.get("per_seed")
    if ps and len(ps) > 1:
        return float(np.mean(ps)), float(np.std(ps, ddof=1))
    return float(m["mean"]), float(m.get("std", 0.0))


def load_timor(path):
    """-> {loss: {model: mean Avg_IOU over seeds}}"""
    if not os.path.isfile(path):
        print(f"[warn] Timor results not found: {path} (Timor columns will be n/a)", file=sys.stderr)
        return {}, {}
    with open(path) as f:
        res = json.load(f)
    out, seed_out = {}, {}   # out: {loss: {model: (mean, std)}}; seed_out: {loss: {model: {seed: Avg IoU}}}
    for loss, models in res.items():
        if not isinstance(models, dict):
            continue
        for m, seeds in models.items():
            if not isinstance(seeds, dict):
                continue
            vals, sv = [], {}
            for s, r in seeds.items():
                if not isinstance(r, dict):
                    continue
                if "metrics" in r:                       # default-mode layout
                    vals.append(r["metrics"][METRIC])
                    sv[int(s)] = vals[-1]
                elif "per_aoi" in r:                     # --mode_2 layout: pool confusion matrices over AOIs
                    cm = {k: sum(a["confusion_matrix"][k] for a in r["per_aoi"].values()) for k in ("TP", "FP", "TN", "FN")}
                    iou_f = cm["TP"] / max(cm["TP"] + cm["FP"] + cm["FN"], 1)
                    iou_n = cm["TN"] / max(cm["TN"] + cm["FP"] + cm["FN"], 1)
                    vals.append((iou_f + iou_n) / 2)
                    sv[int(s)] = vals[-1]
            if vals:
                std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
                out.setdefault(loss, {})[m] = (float(np.mean(vals)), std)
                seed_out.setdefault(loss, {})[m] = sv
    if not out:
        print(f"[warn] {path} exists but no usable results were parsed from it "
              f"(top-level keys: {list(res)[:6]}). Timor columns will be n/a.", file=sys.stderr)
    return out, seed_out


def train_seed_vals(entry, split, seeds):
    """{seed: Avg_IOU} for one train.py entry and split (needed for the paired drop)."""
    rows = entry.get("per_seed")
    if isinstance(rows, list) and rows and isinstance(rows[0], dict) and "seed" in rows[0]:
        out = {}
        for r in rows:
            v = r.get(split, {}).get(METRIC)
            if v is not None:
                out[int(r["seed"])] = float(v)
        if out:
            return out
    ps = entry.get("aggregate", {}).get(split, {}).get(METRIC, {}).get("per_seed")
    return {int(s): float(v) for s, v in zip(seeds, ps)} if ps and len(ps) == len(seeds) else {}


def paired_diff(a, b):
    """(mean, std ddof=1) of a[seed] - b[seed] over the common seeds, or None."""
    common = sorted(set(a) & set(b))
    if not common:
        return None
    d = np.array([a[s] - b[s] for s in common], dtype=float)
    return float(d.mean()), (float(d.std(ddof=1)) if len(d) > 1 else 0.0)


def best_loss(per_loss):
    """per_loss: {loss: (mean, std)} -> (loss, (mean, std)) with the highest mean, or None."""
    cands = [(v, l) for l, v in per_loss.items() if v is not None]
    if not cands:
        return None
    v, l = max(cands, key=lambda t: t[0][0])
    return l, v


# --------------------------------------------------------------------------- params
def count_params_m(model_key, weights_path):
    sys.path.insert(0, os.getcwd())
    sys.path.insert(0, os.path.join(os.getcwd(), "exp"))
    import torch
    from exp.models.prithvi.u_net import UNet
    from exp.models.prithvi.prithvi_segmenter import PritviSegmenter
    from exp.models.prithvi.prithvi_unet import PrithviUNet
    dev = torch.device("cpu")
    if model_key == "unet":
        m = UNet(in_channels=6, out_channels=2, unet_encoder_size=768)
    elif model_key == "prithvi":
        m = PritviSegmenter(weights_path=weights_path, device=dev, output_channels=2, prithvi_encoder_size=768)
    else:
        m = PrithviUNet(in_channels=6, out_channels=2, weights_path=weights_path, device=dev, prithvi_encoder_size=768,
                        unet_encoder_size=768, combine_method="concat", dropout_prob=2 / 3)
    return sum(p.numel() for p in m.parameters()) / 1e6


def get_params(args):
    params = dict(DEFAULT_PARAMS_M)
    if args.count_params:
        for k, _ in MODELS:
            params[k] = count_params_m(k, args.weights_path)
    if args.params:
        for kv in args.params:
            k, v = kv.split("=")
            if k not in params:
                raise SystemExit(f"Unknown model in --params: {k}")
            params[k] = float(v)
    return params


# --------------------------------------------------------------------------- table
def build_table(train, timor, params, in_split, paired=False, timor_seeds=None, seeds=None):
    """paired=False: best loss chosen independently per domain, drop std = sqrt(s1^2 + s2^2).
    paired=True : the in-domain best loss is used in all domains; drop = mean ± std of the per-seed difference."""
    timor_seeds = timor_seeds or {}
    rows, raw = [], []
    for mk, ml in MODELS:
        ind = best_loss({l: train_mean(train[l][mk], in_split) for l in train if mk in train[l]})
        if paired:
            L = ind[0] if ind else None
            b_val = train_mean(train[L][mk], "bolivia_metrics") if L else None
            bol = (L, b_val) if b_val is not None else None
            tim = (L, timor[L][mk]) if L and mk in timor.get(L, {}) else None
            in_s = train_seed_vals(train[L][mk], in_split, seeds) if L else {}
            d_bol = paired_diff(in_s, train_seed_vals(train[L][mk], "bolivia_metrics", seeds)) if L else None
            d_tim = paired_diff(in_s, timor_seeds.get(L, {}).get(mk, {})) if L else None
        else:
            bol = best_loss({l: train_mean(train[l][mk], "bolivia_metrics") for l in train if mk in train[l]})
            tim = best_loss({l: v[mk] for l, v in timor.items() if mk in v})
            # drop = difference of means; std propagated assuming independent runs: sqrt(s1^2 + s2^2)
            diff = lambda a, b: None if a is None or b is None else (a[1][0] - b[1][0], float(np.hypot(a[1][1], b[1][1])))
            d_bol, d_tim = diff(ind, bol), diff(ind, tim)
        raw.append((None if d_bol is None else d_bol[0], None if d_tim is None else d_tim[0]))

        name = lambda b: "n/a" if b is None else LOSS_LABEL[b[0]]
        val = lambda b: "n/a" if b is None else f"{b[1][0]:.4f} ± {b[1][1]:.4f}"
        dd = lambda d: "n/a" if d is None else f"{d[0]:.4f} ± {d[1]:.4f}"
        rows.append([ml, f"{params[mk]:.2f}M", name(ind), val(ind), name(bol), val(bol), name(tim), val(tim),
                     dd(d_bol), dd(d_tim)])

    bold = set()   # (row, col): smallest drop per drop column
    for ci, col in enumerate(DROP_COLS):
        vals = [(r[ci], ri) for ri, r in enumerate(raw) if r[ci] is not None]   # compare on the mean drop
        if vals:
            best = round(min(v for v, _ in vals), 4)
            bold |= {(ri, col) for v, ri in vals if round(v, 4) == best}
    cols = list(COLUMNS)
    if paired:
        cols[4], cols[6] = "Loss\n(Bolivia)", "Loss\n(Timor)"
        note = ("Paired mode: the loss with the best In-Dom mean Avg IoU is used in all three domains. Avg IoU values are "
                "mean ± std over seeds (sample std, ddof=1). IoU drop = mean ± std over seeds of the per-seed difference "
                "(In-Dom - out-of-domain, same checkpoint); smallest mean drop per column in bold.")
    else:
        note = ("Avg IoU values are mean ± std over seeds (sample std, ddof=1). Best loss = highest mean Avg IoU "
                "(chosen independently per domain). IoU drop = In-Dom Avg IoU - out-of-domain Avg IoU, with std "
                "propagated as sqrt(s1^2 + s2^2); smallest mean drop per column in bold.")
    return dict(columns=cols, rows=rows, bold=bold, note=note)


# --------------------------------------------------------------------------- writers
def one_line(s):
    return s.replace("\n", " ")


def write_csv(path, t):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([one_line(c) for c in t["columns"]])
        for r in t["rows"]:
            w.writerow(r)


def write_markdown(path, t, caption):
    br = lambda s: s.replace("\n", "<br>")
    lines = [f"**{caption}**", "", "| " + " | ".join(br(c) for c in t["columns"]) + " |",
             "|" + "|".join(["---"] * len(t["columns"])) + "|"]
    for ri, r in enumerate(t["rows"]):
        cells = [f"**{r[0]}**"] + [f"**{c}**" if (ri, ci) in t["bold"] else c for ci, c in enumerate(r) if ci > 0]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", t["note"]]
    Path(path).write_text("\n".join(lines) + "\n")


def write_latex(path, t, caption):
    n = len(t["columns"])
    cell = lambda s, b=False: (rf"\textbf{{{s}}}" if b else s)
    head = " & ".join(r"\shortstack{" + r" \\ ".join(rf"\textbf{{{x}}}" for x in c.split("\n")) + "}" for c in t["columns"])
    out = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", r"\resizebox{\textwidth}{!}{%",
           r"\begin{tabular}{l" + "c" * (n - 1) + "}", r"\toprule", head + r" \\", r"\midrule"]
    for ri, r in enumerate(t["rows"]):
        cells = [cell(r[0], True)] + [cell(c.replace("±", r"$\pm$"), (ri, ci) in t["bold"]) for ci, c in enumerate(r) if ci > 0]
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    Path(path).write_text("\n".join(out) + "\n")


def write_png(path, t, dpi=200):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    widths = [1.9, 1.3, 1.3, 2.0, 1.4, 2.0, 1.4, 2.0, 2.0, 2.0]
    h_head, h_row = 1.2, 0.8
    W, H = sum(widths), h_head + h_row * len(t["rows"])
    xs = np.concatenate([[0], np.cumsum(widths)])

    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    def box(x, y, w, h, text, bold=False, size=13, fill=None):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=fill or "none", fill=fill is not None,
                               edgecolor="#808080", linewidth=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
                fontweight="bold" if bold else "normal", linespacing=1.3)

    for ci, c in enumerate(t["columns"]):
        box(xs[ci], 0, widths[ci], h_head, c, bold=True, size=13, fill="#f0f0f0")
    for ri, r in enumerate(t["rows"]):
        y = h_head + ri * h_row
        for ci, c in enumerate(r):
            box(xs[ci], y, widths[ci], h_row, c, bold=(ci == 0 or (ri, ci) in t["bold"]), size=12)

    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    args = parse_arguments()
    in_split = "validation_metrics" if args.validation else "test_metrics"
    os.makedirs(args.output_path, exist_ok=True)

    train = load_train_results(args.logs_dir, args.seeds_tag or None)
    if not train:
        sys.exit(f"No result JSON files found under {args.logs_dir} (seeds filter: '{args.seeds_tag}').")
    timor_path = args.timor_results
    if not os.path.isfile(timor_path):   # fall back to the --mode_2 output next to it
        alt = os.path.join(os.path.dirname(timor_path), "timor_per_aoi_results.json")
        if os.path.isfile(alt):
            print(f"[info] {timor_path} not found; using {alt} (confusion matrices pooled over AOIs)")
            timor_path = alt
    timor, timor_seeds = load_timor(timor_path)
    params = get_params(args)

    t = build_table(train, timor, params, in_split, paired=args.paired_drop, timor_seeds=timor_seeds, seeds=args.seeds)
    caption = ("Table 9: Best loss per model and IoU drop across domains"
               + (" (paired drop, in-domain best loss)" if args.paired_drop else "")
               + (" (in-domain = validation)." if args.validation else "."))

    base = os.path.join(args.output_path, "table9_paired" if args.paired_drop else "table9")
    write_csv(base + ".csv", t)
    write_markdown(base + ".md", t, caption)
    write_latex(base + ".tex", t, caption)
    write_png(base + ".png", t, dpi=args.dpi)
    print(f"[saved] {caption} -> {base}.(png|csv|md|tex)")
    for r in t["rows"]:
        print("  " + " | ".join(one_line(str(c)) for c in r))


if __name__ == "__main__":
    main()