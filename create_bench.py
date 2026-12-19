import json
import math
import matplotlib.pyplot as plt

JSON_224 = "logs/Bench_224/224.json"
JSON_512 = "logs/Bench_512/512.json"
OUT = "table.png"

# Training setup (not in the JSON) -> edit these
TRAIN_SAMPLES = 5000
EPOCHS_PHASE1 = 20
EPOCHS_PHASE2 = 30

NAMES = {"unet": "U-Net", "prithvi": "Prithvi", "prithvi_unet": "Prithvi U-Net"}
HEADERS = [
    "Model", "Total\nparams", "Trainable params\n(Phase 1 / 2)", "Training time\nper run (h)",
    "Inference time per\n224 × 224 patch (ms)", "Inference time per\n512 × 512 tile (ms)",
    "Peak GPU memory\ntraining / inference (GB)",
]

d224 = json.load(open(JSON_224))
d512 = json.load(open(JSON_512))
steps_per_epoch = math.ceil(TRAIN_SAMPLES / d224["meta"]["batch_size"])

rows = []
for key, name in NAMES.items():
    r224 = d224["results"][key]
    r512 = d512["results"][key]
    phases = list(r224["training"]["phases"].values())

    trainable = f"{phases[0]['trainable_params'] / 1e6:.2f}M / " + (
        f"{phases[1]['trainable_params'] / 1e6:.2f}M" if len(phases) > 1 else "N/A")

    epochs = [EPOCHS_PHASE1, EPOCHS_PHASE2] if len(phases) > 1 else [EPOCHS_PHASE1 + EPOCHS_PHASE2]
    train_h = sum(e * steps_per_epoch * p["train_step_time_ms"]["mean"]
                  for e, p in zip(epochs, phases)) / 3.6e6

    inf224 = f"{r224['inference']['inference_time_per_sample_ms_mean']:.2f}"
    inf512 = (f"{r512['inference']['inference_time_per_sample_ms_mean']:.2f}"
              if not r512.get("error") else "N/A")

    mem = (f"{r224['training']['train_peak_gpu_mem_mb'] / 1024:.2f} / "
           f"{r224['inference']['inference_peak_gpu_mem_mb'] / 1024:.2f}")

    rows.append([name, f"{r224['num_total_params'] / 1e6:.2f}M", trainable,
                 f"{train_h:.2f}", inf224, inf512, mem])

fig, ax = plt.subplots(figsize=(13, 2.5))
ax.axis("off")
tbl = ax.table(cellText=rows, colLabels=HEADERS, cellLoc="center", loc="center")
tbl.auto_set_font_size(False)
tbl.set_fontsize(10)
tbl.scale(1.2, 2.4)
for (r, c), cell in tbl.get_celld().items():
    if r == 0:
        cell.set_text_props(weight="bold")
        cell.set_facecolor("#f0f0f0")
fig.savefig(OUT, dpi=200, bbox_inches="tight")
print(f"Saved {OUT}")