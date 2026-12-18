#!/usr/bin/env python3
"""
Tversky ablation tables 11, 12 and 13.

    Table 11: In-sample Test   Flood IoU, mean ± std across seeds (+ min)   S1-S5 x {U-Net, Prithvi, Prithvi U-Net}
    Table 12: Out-of-sample Bolivia Flood IoU, same layout
    Table 13: Flood IoU across domains (Test / Bolivia / Timor) for three hand-picked checkpoints,
              plus the drops  Test-Bolivia  and  Test-Timor.

With --validation, the in-sample split is read from 'validation_metrics' instead of 'test_metrics'
(Table 11 and the first column of Table 13 become "Validation"). Bolivia and Timor are unchanged.
Tables are then written to <output_path>/validation so the test-based tables are not overwritten;
the Timor cache stays in <output_path> and is shared.

Inputs
    Tables 11/12: the JSON files written by train.py for the ablation runs (revision.ps1, --version Table_11_12_13):
        <logs_dir>/Bolivia_<E>E_TVERSKY_A<a>_B<b>_G<g>_E<E>_seeds_<tag>/TVERSKY_A<a>_B<b>_G<g>_E<E>_seeds_<tag>.json
      (per-seed 'test_metrics' (or 'validation_metrics') / 'bolivia_metrics' -> IOU_floods)
    Table 13: Test / Bolivia IoU of the chosen seed come from the same JSON; Timor IoU is computed here by running the
      chosen checkpoint through infer_timor.py's pipeline (sliding window, pooled confusion matrix on clear annotated pixels).
      Timor results are cached in <output_path>/timor_table13_results.json, so re-runs are free.

Usage (from the repo root, next to train.py / infer_timor.py):
    python exp/make_tables_11_12_13.py                 # tables 11, 12 (+ Timor inference for table 13)
    python exp/make_tables_11_12_13.py --validation    # in-sample = validation_metrics
    python exp/make_tables_11_12_13.py --skip_timor    # no torch needed; Timor column shows n/a
    python exp/make_tables_11_12_13.py --tables_only   # rebuild everything from cached results, no inference
    python exp/make_tables_11_12_13.py --t13 prithvi_unet:0.3:0.7:0.75:48 unet:0.3:0.7:2.0:12 prithvi:0.3:0.7:2.0:124

Outputs (in --output_path, or --output_path/validation): table11/12/13 .png .csv .md .tex
Best (bold) in tables 11/12 = highest mean Flood IoU per model column.
Std is the sample std (ddof=1) across seeds.
"""
import os
import sys
import csv
import glob
import json
import argparse
import logging
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.getcwd())                                   # so `models.*` resolves when run from repo root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))    # so `infer_timor` resolves

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s', handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger(__name__)

# Table 10 scenarios (must match revision.ps1)
SCENARIOS = [
    ("S1", 0.3, 0.7, 1.0),
    ("S2", 0.3, 0.7, 0.75),
    ("S3", 0.3, 0.7, 2.0),
    ("S4", 0.5, 0.5, 1.0),
    ("S5", 0.7, 0.3, 1.0),
]
MODELS = [("unet", "U-Net"), ("prithvi", "Prithvi"), ("prithvi_unet", "Prithvi U-Net")]
MODEL_LABEL = dict(MODELS)

# Table 13 picks (paper): model, alpha, beta, gamma, seed
DEFAULT_T13 = ["prithvi_unet:0.3:0.7:0.75:48", "unet:0.3:0.7:2.0:12", "prithvi:0.3:0.7:2.0:124"]

TABLE_CAPTIONS = {
    11: ("Table 11", "In-Sample Test (Flood IoU: Mean ± Std Across 5 Seeds)"),
    12: ("Table 12", "Out-of-Sample Bolivia Test (Flood IoU: Mean ± Std Across 5 Seeds)"),
    13: ("Table 13", "Flood IoU Across Domains (Most Shift-Sensitive Metric)"),
}

# In-sample split settings (switched by --validation)
IN_SAMPLE = dict(json_key='test_metrics', name='Test')


def set_in_sample_split(use_validation):
    if use_validation:
        IN_SAMPLE.update(json_key='validation_metrics', name='Validation')
        TABLE_CAPTIONS[11] = ("Table 11", "In-Sample Validation (Flood IoU: Mean ± Std Across 5 Seeds)")


def parse_arguments():
    p = argparse.ArgumentParser(description='Tables 11, 12, 13 (Tversky ablation)')
    p.add_argument('--version', type=str, default='Table_11_12_13', help='--version used for the ablation train.py runs.')
    p.add_argument('--logs_dir', type=str, default=None, help='Default: ./logs/<version>')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--seeds', type=int, nargs='+', default=[12, 21, 48, 80, 124])
    p.add_argument('--output_path', type=str, default='./outputs/ablation_results')
    p.add_argument('--dpi', type=int, default=200)
    p.add_argument('--validation', action='store_true',
                   help="Use 'validation_metrics' instead of 'test_metrics' for the in-sample column (Table 11, Table 13).")

    # Table 13
    p.add_argument('--t13', type=str, nargs='+', default=DEFAULT_T13,
                   help='Picks as model:alpha:beta:gamma:seed (model in unet|prithvi|prithvi_unet).')
    p.add_argument('--skip_timor', action='store_true', help='Do not run Timor inference (Timor column = n/a unless cached).')
    p.add_argument('--tables_only', action='store_true', help='Never run inference; use cached Timor results only.')
    p.add_argument('--fresh', action='store_true', help='Ignore cached Timor results.')
    p.add_argument('--data_path', type=str, default='./datasets/Timor_ML4FLood')
    p.add_argument('--weights_path', type=str, default='./Prithvi_EO_V1_100M/Prithvi_EO_V1_100M.pt')
    p.add_argument('--bands', type=int, nargs='+', default=[1, 2, 3, 8, 11, 12])
    p.add_argument('--aoi', type=str, default='all')
    p.add_argument('--no_cache', action='store_true', help='Do not keep Timor rasters in RAM.')

    args = p.parse_args()
    if args.logs_dir is None:
        args.logs_dir = f'./logs/{args.version}'
    return args


# --------------------------------------------------------------------------- locating train.py outputs
def run_name_parts(a, b, g, epochs, seeds):
    tag = '-'.join(str(s) for s in seeds)
    run = f'Bolivia_{epochs}E_TVERSKY_A{a}_B{b}_G{g}_E{epochs}_seeds_{tag}'
    js = f'TVERSKY_A{a}_B{b}_G{g}_E{epochs}_seeds_{tag}.json'
    return run, js, tag


def find_results_json(args, a, b, g):
    run, js, tag = run_name_parts(a, b, g, args.epochs, args.seeds)
    exact = os.path.join(args.logs_dir, run, js)
    if os.path.isfile(exact):
        return exact
    hits = sorted(glob.glob(os.path.join(args.logs_dir, f'*TVERSKY_A{a}_B{b}_G{g}_*seeds_{tag}', '*.json')), key=os.path.getmtime)
    return hits[-1] if hits else None


def load_per_seed(args):
    """-> {scenario: {model: {seed: {'insample': IoU, 'bolivia': IoU}}}}  ('insample' = test or validation)"""
    out = {}
    key = IN_SAMPLE['json_key']
    for sid, a, b, g in SCENARIOS:
        path = find_results_json(args, a, b, g)
        if path is None:
            logger.warning(f'{sid}: results JSON not found under {args.logs_dir} (A{a} B{b} G{g})')
            continue
        with open(path) as f:
            entries = json.load(f)
        for e in entries:
            for r in e['per_seed']:
                if key not in r:
                    logger.warning(f"{sid}/{e['model_name']}/seed {r.get('seed')}: '{key}' not found in {path}; skipped")
                    continue
                out.setdefault(sid, {}).setdefault(e['model_name'], {})[int(r['seed'])] = {
                    'insample': float(r[key]['IOU_floods']),
                    'bolivia': float(r['bolivia_metrics']['IOU_floods']),
                }
        logger.info(f'{sid}: loaded {path}')
    return out


def cell_stats(per_seed, sid, model, split):
    vals = [v[split] for _, v in sorted(per_seed.get(sid, {}).get(model, {}).items())]
    if not vals:
        return None
    arr = np.asarray(vals, dtype=float)
    return dict(mean=float(arr.mean()), std=float(arr.std(ddof=1)) if len(arr) > 1 else 0.0,
                min=float(arr.min()), n=len(arr))


# --------------------------------------------------------------------------- tables 11 / 12
def build_ablation_table(per_seed, split, n_seeds):
    """-> dict(columns, rows=[(label, [cell_text...])], bold=set((row, col)), raw)"""
    columns = ["Tversky (α, β, γ)"] + [ml for _, ml in MODELS]
    stats = {sid: {m: cell_stats(per_seed, sid, m, split) for m, _ in MODELS} for sid, *_ in SCENARIOS}

    bold = set()
    for ci, (m, _) in enumerate(MODELS, start=1):
        cand = [(stats[sid][m]['mean'], ri) for ri, (sid, *_) in enumerate(SCENARIOS) if stats[sid][m]]
        if cand:
            best = round(max(c[0] for c in cand), 4)
            bold |= {(ri, ci) for v, ri in cand if round(v, 4) == best}

    rows = []
    for sid, a, b, g in SCENARIOS:
        cells = []
        for m, _ in MODELS:
            s = stats[sid][m]
            if s is None:
                cells.append("n/a")
            else:
                warn = "" if s['n'] == n_seeds else f" [{s['n']} seeds]"
                cells.append(f"{s['mean']:.4f} ± {s['std']:.4f}\n(min {s['min']:.4f}){warn}")
        rows.append((f"{sid} ({a}, {b}, {g})", cells))
    return dict(columns=columns, rows=rows, bold=bold, raw=stats)


# --------------------------------------------------------------------------- table 13
def parse_pick(s):
    model, a, b, g, seed = s.split(':')
    if model not in MODEL_LABEL:
        raise SystemExit(f'Unknown model in --t13: {model}')
    return dict(model=model, a=float(a), b=float(b), g=float(g), seed=int(seed))


def pick_key(p):
    return f"{p['model']}|{p['a']}|{p['b']}|{p['g']}|{p['seed']}"


def scenario_of(p):
    for sid, a, b, g in SCENARIOS:
        if (a, b, g) == (p['a'], p['b'], p['g']):
            return sid
    return None


def timor_flood_iou(picks, args, cache, cache_path):
    """Fill cache[key] = {'IOU_floods':..., 'confusion_matrix':..., 'checkpoint':...} for picks that are missing."""
    todo = [p for p in picks if pick_key(p) not in cache]
    if not todo or args.skip_timor or args.tables_only:
        if todo:
            logger.warning(f'Timor IoU unavailable for {len(todo)} pick(s) (inference skipped).')
        return

    import os, sys
    EXP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp")
    sys.path.insert(0, EXP_DIR)   # makes `models.*` and `utils.*` resolve, same as `python exp/train.py`
    import torch
    import create_table_7_8 as it

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device('mps') if torch.backends.mps.is_available() else device
    logger.info(f'Using device: {device}')

    store = it.build_store(SimpleNamespace(data_path=args.data_path, aoi=args.aoi, bands=args.bands, no_cache=args.no_cache))

    for p in todo:
        # find_checkpoint/get_run_dir from infer_timor expect these fields; tv_* select the ablation run folder
        ia = SimpleNamespace(logs_dir=args.logs_dir, epochs=args.epochs, seeds=args.seeds, version=args.version,
                             tv_alpha=p['a'], tv_beta=p['b'], tv_gamma=p['g'], wce_zero=0.7, wce_one=0.3)
        ckpt = it.find_checkpoint(ia, 'tversky', p['model'], p['seed'])
        if ckpt is None:
            logger.warning(f'Checkpoint not found for {pick_key(p)}')
            continue
        tag = f"{p['model']} A{p['a']} B{p['b']} G{p['g']} seed {p['seed']}"
        logger.info(f'Timor inference: {tag}  ({ckpt})')
        model = it.load_model(p['model'], ckpt, device, args.weights_path)
        cm = it.evaluate_checkpoint(model, store, device, tag)
        m = it.calculate_metrics_from_confusion(cm)
        cache[pick_key(p)] = {'IOU_floods': float(m['IOU_floods']), 'metrics': {k: float(v) for k, v in m.items()},
                              'confusion_matrix': cm, 'checkpoint': ckpt}
        logger.info(f'{tag}: Timor flood IoU {m["IOU_floods"]:.4f}')
        it.save_json(cache, cache_path)
        del model
        it.free_memory(device)


def fmt_drop(x):
    return f"{x:.4f}".replace('-', '−')


def build_table13(per_seed, picks, cache):
    name = IN_SAMPLE['name']
    columns = ["Experiment", f"{name}\nFlood IoU", "Bolivia\nFlood IoU", "Timor\nFlood IoU",
               f"Drop\n({name} − Bolivia)", f"Drop\n({name} − Timor)"]
    rows = []
    for p in picks:
        sid = scenario_of(p)
        d = per_seed.get(sid, {}).get(p['model'], {}).get(p['seed']) if sid else None
        insample = d['insample'] if d else None
        bol = d['bolivia'] if d else None
        tim = cache.get(pick_key(p), {}).get('IOU_floods')
        label = f"{MODEL_LABEL[p['model']]}\n(Tversky α={p['a']}, β={p['b']}, γ={p['g']};\nseed {p['seed']})"
        f = lambda x: "n/a" if x is None else f"{x:.4f}"
        drop = lambda x, y: "n/a" if x is None or y is None else fmt_drop(x - y)
        rows.append((label, [f(insample), f(bol), f(tim), drop(insample, bol), drop(insample, tim)]))
    return dict(columns=columns, rows=rows, bold=set())


# --------------------------------------------------------------------------- writers
def one_line(s):
    return s.replace("\n", " ")


def write_csv(path, t):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow([one_line(c) for c in t['columns']])
        for label, cells in t['rows']:
            w.writerow([one_line(label)] + [one_line(c) for c in cells])


def write_markdown(path, t, num):
    cap = " ".join(TABLE_CAPTIONS[num])
    br = lambda s: s.replace("\n", "<br>")
    lines = [f"**{cap}**", "", "| " + " | ".join(br(c) for c in t['columns']) + " |",
             "|" + "|".join(["---"] * len(t['columns'])) + "|"]
    for ri, (label, cells) in enumerate(t['rows']):
        out = [f"**{br(label)}**" if num != 13 else br(label)]
        for ci, c in enumerate(cells, start=1):
            out.append(f"**{br(c)}**" if (ri, ci) in t['bold'] else br(c))
        lines.append("| " + " | ".join(out) + " |")
    if num in (11, 12):
        lines += ["", "Values are mean ± std over seeds (sample std, ddof=1) with the minimum seed in brackets; "
                      "best mean per model column in bold."]
    with open(path, 'w') as f:
        f.write("\n".join(lines) + "\n")


def tex(s):
    for a, b in [("α", r"$\alpha$"), ("β", r"$\beta$"), ("γ", r"$\gamma$"), ("±", r"$\pm$"), ("−", r"$-$"), ("_", r"\_")]:
        s = s.replace(a, b)
    return s


def tex_cell(s, bold=False):
    parts = [tex(x) for x in s.split("\n")]
    if bold:
        parts = [rf"\textbf{{{x}}}" for x in parts]
    return parts[0] if len(parts) == 1 else r"\shortstack{" + r" \\ ".join(parts) + "}"


def write_latex(path, t, num):
    n = len(t['columns'])
    num_label, cap = TABLE_CAPTIONS[num]
    out = [r"\begin{table}[t]", r"\centering", rf"\caption{{{num_label}: {tex(cap)}}}",
           r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "c" * (n - 1) + "}", r"\toprule",
           " & ".join(tex_cell(c, True) for c in t['columns']) + r" \\", r"\midrule"]
    for ri, (label, cells) in enumerate(t['rows']):
        row = [tex_cell(label)] + [tex_cell(c, (ri, ci) in t['bold']) for ci, c in enumerate(cells, start=1)]
        out.append(" & ".join(row) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(path, 'w') as f:
        f.write("\n".join(out) + "\n")


def write_png(path, t, num, dpi=200):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    n = len(t['columns'])
    wide = num == 13
    widths = [2.9] + [1.7] * (n - 1) if wide else [2.3] + [2.1] * (n - 1)
    h_head = 0.8
    h_row = 1.0 if wide else 0.8
    W, H = sum(widths), h_head + h_row * len(t['rows'])

    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    def box(x, y, w, h, text, bold=False, size=11):
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="#b0b0b0", linewidth=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
                fontweight="bold" if bold else "normal", linespacing=1.4)

    xs = np.concatenate([[0], np.cumsum(widths)])
    for ci, c in enumerate(t['columns']):
        box(xs[ci], 0, widths[ci], h_head, c, bold=True, size=12)
    for ri, (label, cells) in enumerate(t['rows']):
        y = h_head + ri * h_row
        box(xs[0], y, widths[0], h_row, label, bold=not wide, size=10 if wide else 11)
        for ci, c in enumerate(cells, start=1):
            box(xs[ci], y, widths[ci], h_row, c, bold=(ri, ci) in t['bold'], size=11)

    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_all(out_dir, num, t, dpi):
    base = os.path.join(out_dir, f'table{num}')
    write_csv(base + '.csv', t)
    write_markdown(base + '.md', t, num)
    write_latex(base + '.tex', t, num)
    write_png(base + '.png', t, num, dpi=dpi)
    logger.info(f'Saved {" ".join(TABLE_CAPTIONS[num])} -> {base}.(png|csv|md|tex)')


# --------------------------------------------------------------------------- main
def main():
    args = parse_arguments()
    set_in_sample_split(args.validation)
    os.makedirs(args.output_path, exist_ok=True)
    table_dir = os.path.join(args.output_path, 'validation') if args.validation else args.output_path
    os.makedirs(table_dir, exist_ok=True)
    logger.info(f"In-sample split: {IN_SAMPLE['json_key']}")

    per_seed = load_per_seed(args)
    if not per_seed:
        sys.exit(f'No ablation results found under {args.logs_dir}. Run the Table_11_12_13 commands in revision.ps1 first.')

    write_all(table_dir, 11, build_ablation_table(per_seed, 'insample', len(args.seeds)), args.dpi)
    write_all(table_dir, 12, build_ablation_table(per_seed, 'bolivia', len(args.seeds)), args.dpi)

    picks = [parse_pick(s) for s in args.t13]
    cache_path = os.path.join(args.output_path, 'timor_table13_results.json')   # shared between test/validation runs
    cache = {}
    if os.path.exists(cache_path) and not args.fresh:
        with open(cache_path) as f:
            cache = json.load(f)
        logger.info(f'Loaded cached Timor results from {cache_path}')
    timor_flood_iou(picks, args, cache, cache_path)

    write_all(table_dir, 13, build_table13(per_seed, picks, cache), args.dpi)


if __name__ == '__main__':
    main()