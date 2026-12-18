#!/usr/bin/env python3
"""
Timor-Leste inference + Tables 7 / 8.

Evaluates every model trained by train.py for the Table 3-6 experiment
(5 losses x 3 models x 5 seeds = 75 checkpoints) on the Timor flood dataset and builds

    Table 7: Timor IoU results       (Avg / Flood / Non-flood IoU)
    Table 8: Timor accuracy results  (Avg / Flood / Non-flood Acc)

For every checkpoint the confusion matrix is pooled over all clear, annotated Timor pixels
(cloud and no-data pixels are excluded), and the metrics are computed from it. Each table cell is
mean ± std over the seeds (sample std, ddof=1). The best mean per column is shown in bold.

Two modes:
  default  : one pooled set of Tables 7 / 8 over all AOIs.
  --mode_2 : inference is evaluated separately for every entry of the SATS dict (one AOI = one
             satellite/sensor). For each AOI a dedicated, labelled Table 7 and Table 8 is written
             (caption carries satellite, #images, #valid pixels and flood share), plus a summary
             table (best loss per model per AOI) and a long-format CSV. All AOIs are evaluated in a
             single pass per checkpoint (confusion matrices are accumulated per AOI).
  --efficient_mode_2 : like --mode_2, but instead of writing many individual tables, generates
             a single comprehensive figure summarizing all AOIs and both metrics in a compact,
             publication-friendly layout.

Checkpoints are read from (as written by train.py):
    <logs_dir>/Bolivia_<E>E_<LOSS...>_seeds_<tag>/seed_<seed>/<model>/models/model_final.pt

Usage:
    python infer_timor.py                       # full run (resumes if results already exist)
    python infer_timor.py --tables_only         # rebuild the tables from saved results, no inference
    python infer_timor.py --aoi 05              # restrict to one AOI
    python infer_timor.py --mode_2              # per-AOI / per-satellite tables
    python infer_timor.py --mode_2 --tables_only
    python infer_timor.py --efficient_mode_2    # single summary figure (implies --mode_2)
    python infer_timor.py --save_vis            # also save comparison images for one (loss, seed)

Outputs (in --output_path):
    default : timor_per_seed_results.json, table7.(png|csv|md|tex), table8.(png|csv|md|tex),
              timor_all_results_long.csv
    mode_2  : timor_per_aoi_results.json,
              table7_AOI<id>_<satellite>.(png|csv|md|tex), table8_AOI<id>_<satellite>.(png|csv|md|tex),
              summary_best_loss_per_aoi.(csv|md), timor_per_aoi_results_long.csv
    efficient_mode_2 : timor_per_aoi_results.json,
              efficient_summary_table7_8.png, efficient_summary_table7_8.pdf,
              summary_best_loss_per_aoi.(csv|md), timor_per_aoi_results_long.csv
"""
import os
import sys
import csv
import glob
import json
import argparse
import logging

import numpy as np
import torch
import rasterio
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms
from tqdm import tqdm

# make `models.*` importable the same way it is when running train.py from exp/
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp"))

 
from exp.models.prithvi.u_net import UNet
from exp.models.prithvi.prithvi_segmenter import PritviSegmenter
from exp.models.prithvi.prithvi_unet import PrithviUNet

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

torch.manual_seed(124)

NUM_CLASSES = 2
IN_CHANNELS = 6

# (loss_func value used in train.py, label in the table)
LOSSES = [
    ("bce", "WCE"),
    ("diceloss", "Dice"),
    ("focal", "Focal"),
    ("tversky", "Tversky"),
    ("lovasz", "Lovasz"),
]
MODELS = [
    ("unet", "U-Net"),
    ("prithvi", "Prithvi"),
    ("prithvi_unet", "Prithvi U-Net"),
]
IOU_METRICS = [("Avg_IOU", "Avg IoU"), ("IOU_floods", "Flood IoU"), ("IOU_non_floods", "Non-flood IoU")]
ACC_METRICS = [("Avg_ACC", "Avg Acc"), ("ACC_floods", "Flood Acc"), ("ACC_non_floods", "Non-flood Acc")]
TABLES = {
    7: dict(metrics=IOU_METRICS, caption="Table 7: Timor-Leste IoU results."),
    8: dict(metrics=ACC_METRICS, caption="Table 8: Timor-Leste accuracy results."),
}
METRIC_KEYS = ['IOU_floods', 'IOU_non_floods', 'Avg_IOU', 'ACC_floods', 'ACC_non_floods', 'Avg_ACC']


SATS = {
    "EMSR507_AOI01_DEL_PRODUCT": "Pleiades-1A-1B",
    "EMSR507_AOI02_DEL_PRODUCT": "PlanetScope",
    "EMSR507_AOI03_DEL_PRODUCT": "PlanetScope",
    "EMSR507_AOI05_DEL_PRODUCT": "Sentinel-2",
    "EMSR507_AOI07_GRA_PRODUCT": "PlanetScope"
}
# AOI id ("01", "02", ...) -> satellite, derived from SATS (used by --mode_2)
AOI_SAT = {k.split('_')[1].replace('AOI', ''): v for k, v in SATS.items()}

# Ground Truth Specification:
# Band 0 (Cloud/Validity Mask):  0 -> Ignore (no-data), 1 -> Valid clear land, 2 -> Cloud
# Band 1 (Flood Annotation):     0 -> Ignore (no-data), 1 -> Non-Flood,        2 -> Flood

# means and std from sen1floods11
MEANS = [0.14245495, 0.13921481, 0.12434631, 0.31420089, 0.20743526, 0.12046503]
STDS = [0.04036231, 0.04186983, 0.05267646, 0.0822221, 0.06834774, 0.05294205]

# means and std for timor (welfords online algorithm)
# MEANS = [1478.32529030, 1242.15067974, 1182.46893299, 2522.65887867, 12.16115611, 1769.97315294]
# STDS  = [749.55484295, 827.16092973, 828.88616174, 1142.21153924, 13.36843455, 967.22151682]

INPUT_SIZE = 224


def processTestIm(img, bands):
    img = img[bands, :, :].astype(np.float32)
    img = torch.tensor(img)
    norm = transforms.Normalize(MEANS, STDS)
    img = norm(img)
    return img.unsqueeze(0)


def parse_arguments():
    p = argparse.ArgumentParser(description='Timor inference over all trained models -> Tables 7 and 8')
    p.add_argument('--data_path', type=str, default='./datasets/Timor_ML4FLood', help='Path to the Timor data directory.')
    p.add_argument('--output_path', type=str, default='./outputs/timor_results', help='Where results/tables are saved.')
    p.add_argument('--bands', type=int, nargs='+', default=[1, 2, 3, 8, 11, 12],
                   help='Band indices used for segmentation (B, G, R, NIR, SWIR1, SWIR2).')
    p.add_argument('--weights_path', type=str, default='./Prithvi_EO_V1_100M/Prithvi_EO_V1_100M.pt',
                   help='Prithvi pretrained weights (same file train.py uses).')
    p.add_argument('--aoi', type=str, default='all', help='Which AOI to process: all, 01, 02, 03, 05, 07')
    p.add_argument('--mode_2', action='store_true',
                   help='Evaluate separately for every SATS entry (AOI/satellite) and write a dedicated, '
                        'informative Table 7 / Table 8 per AOI plus a summary table.')
    p.add_argument('--efficient_mode_2', action='store_true',
                   help='Like --mode_2, but instead of many individual tables, generate a single '
                        'comprehensive figure summarizing all AOIs. Implies --mode_2.')

    # Which trained models to evaluate (must match the train.py runs)
    p.add_argument('--version', type=str, default='Table_3_4_5_6', help='--version used for the train.py runs.')
    p.add_argument('--logs_dir', type=str, default=None, help='Default: ./logs/<version>')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--seeds', type=int, nargs='+', default=[12, 21, 48, 80, 124])
    p.add_argument('--tv_alpha', type=float, default=0.3)
    p.add_argument('--tv_beta', type=float, default=0.7)
    p.add_argument('--tv_gamma', type=float, default=1.33)
    p.add_argument('--wce_zero', type=float, default=0.7)
    p.add_argument('--wce_one', type=float, default=0.3)
    p.add_argument('--losses', type=str, nargs='+', default=[k for k, _ in LOSSES], choices=[k for k, _ in LOSSES])
    p.add_argument('--models', type=str, nargs='+', default=[k for k, _ in MODELS], choices=[k for k, _ in MODELS])

    # Run control
    p.add_argument('--no_cache', action='store_true', help='Re-read rasters for every checkpoint instead of keeping them in RAM.')
    p.add_argument('--fresh', action='store_true', help='Ignore previously saved results instead of resuming.')
    p.add_argument('--tables_only', action='store_true', help='Skip inference; rebuild tables from saved results.')
    p.add_argument('--dpi', type=int, default=200)

    # Optional comparison images (one loss / one seed, all three models)
    p.add_argument('--save_vis', action='store_true', help='Also save per-image comparison PNGs for --vis_loss / --vis_seed.')
    p.add_argument('--vis_loss', type=str, default='tversky', choices=[k for k, _ in LOSSES])
    p.add_argument('--vis_seed', type=int, default=124)

    args = p.parse_args()
    if args.logs_dir is None:
        args.logs_dir = f'./logs/{args.version}'
    # --efficient_mode_2 implies --mode_2
    if args.efficient_mode_2:
        args.mode_2 = True
    return args


# --------------------------------------------------------------------------- metrics
def accumulate_confusion_matrix(prediction, ground_truth):
    """
    Confusion matrix on clear, annotated pixels only (band0 == 1 and band1 != 0).
    Cloud pixels (band0 == 2) are excluded from all metrics.
    """
    prediction = prediction.squeeze()
    ground_truth = ground_truth.squeeze()

    if len(ground_truth.shape) != 3 or ground_truth.shape[0] != 2:
        raise ValueError(f"Expected ground truth shape (2, H, W), got {ground_truth.shape}")

    band0 = ground_truth[0].astype(np.int32)  # Validity: 0=Ignore, 1=Valid, 2=Cloud
    band1 = ground_truth[1].astype(np.int32)  # Flood: 0=Ignore, 1=Non-Flood, 2=Flood

    valid_mask = (band0 == 1) & (band1 != 0)
    valid_count = np.sum(valid_mask)
    if valid_count == 0:
        return {'TP': 0, 'FP': 0, 'TN': 0, 'FN': 0, 'valid_pixels': 0}

    gt_binary = np.zeros_like(band1)
    gt_binary[band1 == 1] = 0
    gt_binary[band1 == 2] = 1

    pred_valid = prediction[valid_mask]
    gt_valid = gt_binary[valid_mask]

    TP = np.sum((pred_valid == 1) & (gt_valid == 1))
    FP = np.sum((pred_valid == 1) & (gt_valid == 0))
    TN = np.sum((pred_valid == 0) & (gt_valid == 0))
    FN = np.sum((pred_valid == 0) & (gt_valid == 1))

    return {'TP': int(TP), 'FP': int(FP), 'TN': int(TN), 'FN': int(FN), 'valid_pixels': int(valid_count)}


def calculate_metrics_from_confusion(m):
    TP, FP, TN, FN = m['TP'], m['FP'], m['TN'], m['FN']

    IOU_floods = TP / (TP + FN + FP) if (TP + FN + FP) > 0 else 0
    IOU_non_floods = TN / (TN + FP + FN) if (TN + FP + FN) > 0 else 0
    Avg_IOU = (IOU_floods + IOU_non_floods) / 2

    ACC_floods = TP / (TP + FN) if (TP + FN) > 0 else 0
    ACC_non_floods = TN / (TN + FP) if (TN + FP) > 0 else 0
    Avg_ACC = (ACC_floods + ACC_non_floods) / 2

    return {
        'IOU_floods': IOU_floods,
        'IOU_non_floods': IOU_non_floods,
        'Avg_IOU': Avg_IOU,
        'ACC_floods': ACC_floods,
        'ACC_non_floods': ACC_non_floods,
        'Avg_ACC': Avg_ACC,
    }


# --------------------------------------------------------------------------- visualisation helpers
PERCENTILES = (0.1, 99.9)


def enhance_input_for_visualization(image):
    image = image.cpu().numpy()
    image = image.squeeze()[[2, 1, 0], :, :].transpose((1, 2, 0))
    mins, maxs = np.percentile(image, PERCENTILES)
    image = (image - mins) / (maxs - mins) * 255
    image = np.clip(image, 0, 255)
    return image.astype(np.uint8)


CLOUD_COLOR_MODEL1 = (255, 165, 0)    # Orange: model1 predicts flood on cloud
CLOUD_COLOR_MODEL2 = (0, 220, 220)    # Cyan:   model2 predicts flood on cloud


def get_2_models_visualization(good, bad, gt):
    """
    White: both correct | Gray: no-data | Blue: both wrong | Red: model1 correct only |
    Green: model2 correct only | Orange/Cyan: model1/model2 flood prediction on cloud (excluded from metrics).
    """
    good, bad = good.squeeze(), bad.squeeze()
    gt = gt.squeeze()

    if len(gt.shape) == 3:
        band0 = gt[0].astype(np.int32)
        band1 = gt[1].astype(np.int32)
        gt_binary = np.zeros_like(band1)
        gt_binary[band1 == 2] = 1
        no_data = (band0 != 1) | (band1 == 0)
        cloud_mask = (band0 == 2)
    else:
        gt_binary = gt
        no_data = (gt == -1)
        cloud_mask = np.zeros_like(gt, dtype=bool)

    output = np.zeros((good.shape[0], good.shape[1], 3), dtype=np.uint8)
    output[good == 1] = [255, 255, 255]
    output[bad == 1] = [255, 255, 255]
    output[no_data] = [128, 128, 128]

    both_wrong = (((good == 0) & (bad == 0) & (gt_binary == 1)) |
                  ((good == 1) & (bad == 1) & (gt_binary == 0)))
    output[both_wrong & ~no_data] = [100, 100, 255]

    good_only = (((good == 0) & (bad == 1) & (gt_binary == 1)) |
                 ((good == 1) & (bad == 0) & (gt_binary == 0)))
    output[good_only & ~no_data] = [255, 100, 100]

    bad_only = (((good == 1) & (bad == 0) & (gt_binary == 1)) |
                ((good == 0) & (bad == 1) & (gt_binary == 0)))
    output[bad_only & ~no_data] = [0, 255, 0]

    output[(good == 1) & cloud_mask] = list(CLOUD_COLOR_MODEL1)
    output[(bad == 1) & cloud_mask] = list(CLOUD_COLOR_MODEL2)
    return output


def _fonts(title_size, text_size):
    try:
        return (ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", title_size),
                ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", text_size))
    except Exception:
        try:
            return ImageFont.truetype("arial.ttf", title_size), ImageFont.truetype("arial.ttf", text_size)
        except Exception:
            f = ImageFont.load_default()
            return f, f


def create_legend(comparison_title, model1_name, model2_name, height=280, width=480):
    legend_img = Image.fromarray(np.ones((height, width, 3), dtype=np.uint8) * 250)
    draw = ImageDraw.Draw(legend_img)
    font_title, font_text = _fonts(16, 13)

    y_offset = 15
    draw.text((width // 2, y_offset), comparison_title, fill=(0, 0, 0), font=font_title, anchor="mt")
    y_offset += 35

    entries = [
        ((255, 255, 255), "Both models correct (White)"),
        ((128, 128, 128), "No data / cloud region (Gray)"),
        ((100, 100, 255), "Both models wrong (Blue)"),
        ((255, 100, 100), f"{model1_name} correct only (Red)"),
        ((0, 255, 0), f"{model2_name} correct only (Green)"),
        (CLOUD_COLOR_MODEL1, f"{model1_name} flood pred on cloud (Orange)"),
        (CLOUD_COLOR_MODEL2, f"{model2_name} flood pred on cloud (Cyan)"),
    ]
    box_size = 22
    for color, description in entries:
        draw.rectangle([20, y_offset, 20 + box_size, y_offset + box_size], fill=color, outline=(0, 0, 0), width=2)
        draw.text((50, y_offset + 2), description, fill=(0, 0, 0), font=font_text)
        y_offset += 32
    return np.array(legend_img)


def create_input_label(text, width, height=None):
    lines = text.split('\n')
    if height is None:
        height = 40 + (len(lines) - 1) * 20

    label_img = Image.fromarray(np.ones((height, width, 3), dtype=np.uint8) * 250)
    draw = ImageDraw.Draw(label_img)
    font_title, font_subtitle = _fonts(18, 12)

    y_offset = 15
    draw.text((width // 2, y_offset), lines[0], fill=(0, 0, 0), font=font_title, anchor="mt")
    y_offset += 30
    for line in lines[1:]:
        draw.text((width // 2, y_offset), line, fill=(50, 50, 50), font=font_subtitle, anchor="mt")
        y_offset += 20
    return np.array(label_img)


def add_blue_gap(images, gap_size=10):
    total_width = sum(img.shape[1] for img in images) + (len(images) - 1) * gap_size
    max_height = max(img.shape[0] for img in images)
    result = np.ones((max_height, total_width, 3), dtype=np.uint8) * 255
    result[:, :, 0:2] = 0
    current_x = 0
    for img in images:
        result[:img.shape[0], current_x:current_x + img.shape[1]] = img
        current_x += img.shape[1] + gap_size
    return result


def stack_vertically(images, gap_size=5):
    total_height = sum(img.shape[0] for img in images) + (len(images) - 1) * gap_size
    max_width = max(img.shape[1] for img in images)
    result = np.ones((total_height, max_width, 3), dtype=np.uint8) * 255
    current_y = 0
    for img in images:
        x_offset = (max_width - img.shape[1]) // 2
        result[current_y:current_y + img.shape[0], x_offset:x_offset + img.shape[1]] = img
        current_y += img.shape[0] + gap_size
    return result


# --------------------------------------------------------------------------- models / inference
def load_model(model_type, model_path, device, weights_path):
    """Build the model exactly like train.py's build_model, then load the trained weights."""
    if model_type == 'unet':
        model = UNet(in_channels=IN_CHANNELS, out_channels=NUM_CLASSES, unet_encoder_size=768)
    elif model_type == 'prithvi':
        model = PritviSegmenter(weights_path=weights_path, device=device,
                                output_channels=NUM_CLASSES, prithvi_encoder_size=768)
    elif model_type == 'prithvi_unet':
        model = PrithviUNet(in_channels=IN_CHANNELS, out_channels=NUM_CLASSES, weights_path=weights_path,
                            device=device, prithvi_encoder_size=768, unet_encoder_size=768,
                            combine_method='concat', dropout_prob=2 / 3)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    state = torch.load(model_path, map_location=device)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        logger.warning(f'{model_type}: {len(missing)} missing / {len(unexpected)} unexpected keys when loading '
                       f'{model_path} (first missing: {missing[:2]}, first unexpected: {unexpected[:2]})')
    model = model.to(device)
    model.eval()
    return model


def segment_image_with_sliding_window(model, image, window_size, stride, device):
    model.eval()
    _, _, h_img, w_img = image.shape
    h_stride, w_stride = stride
    h_crop, w_crop = window_size
    h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
    w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1

    preds = torch.zeros((1, NUM_CLASSES, h_img, w_img), device=device)
    count_mat = torch.zeros((1, 1, h_img, w_img), device=device)

    for h_idx in range(h_grids):
        for w_idx in range(w_grids):
            y1 = h_idx * h_stride
            x1 = w_idx * w_stride
            y2 = min(y1 + h_crop, h_img)
            x2 = min(x1 + w_crop, w_img)
            y1 = max(y2 - h_crop, 0)
            x1 = max(x2 - w_crop, 0)

            crop_img = image[:, :, y1:y2, x1:x2]
            with torch.no_grad():
                crop_seg = torch.softmax(model(crop_img), dim=1)

            preds[:, :, y1:y2, x1:x2] += crop_seg
            count_mat[:, :, y1:y2, x1:x2] += 1

    preds = preds / count_mat
    return torch.argmax(preds, dim=1)


# --------------------------------------------------------------------------- data
def _aoi_files(root, sub, suffix_key):
    base = f"{root}/{sub}"
    dirs = {
        "01": f"{base}/EMSR507_AOI01_DEL_PRODUCT",   # Pleiades-1A-1B
        "02": f"{base}/EMSR507_AOI02_DEL_PRODUCT",   # PlanetScope
        "03": f"{base}/EMSR507_AOI03_DEL_PRODUCT",   # PlanetScope
        "05": f"{base}/EMSR507_AOI05_DEL_PRODUCT",   # Sentinel-2
        "07": f"{base}/EMSR507_AOI07_GRA_PRODUCT",   # PlanetScope
    }
    out = {}
    for aoi, d in dirs.items():
        incl = f"{d}/include.txt"
        if not os.path.exists(incl):
            logger.warning(f"Include file not found: {incl}")
            out[f"tif{aoi}_{suffix_key}"] = []
            continue
        with open(incl, 'r') as f:
            indices = [line.strip() for line in f if line.strip()]
        name = os.path.basename(d)
        out[f"tif{aoi}_{suffix_key}"] = [f"{d}/{name}_{i}.tif" for i in indices]
    return out


def get_gt(data_root):
    return _aoi_files(data_root, "GT", "gt")


def get_s2(data_root):
    return _aoi_files(data_root, "S2", "s2")


class SampleStore:
    """List of (aoi, s2_file, gt_file). Rasters are read lazily and optionally cached in RAM."""

    def __init__(self, items, bands, cache=True):
        self.items = items
        self.bands = bands
        self.cache = cache
        self._cache = {}

    def __len__(self):
        return len(self.items)

    def name(self, i):
        return os.path.basename(self.items[i][1])

    def load(self, i):
        """-> (normalised image tensor [1,C,H,W] on CPU, mask ndarray [2,H,W]) or None if unreadable."""
        if self.cache and i in self._cache:
            return self._cache[i]
        aoi, s2_file, gt_file = self.items[i]
        try:
            with rasterio.open(s2_file) as src:
                image = src.read()
            with rasterio.open(gt_file) as src:
                mask = src.read()
            if mask.shape[0] != 2:
                logger.error(f'Ground truth must have 2 bands, got {mask.shape[0]} ({gt_file})')
                out = None
            else:
                out = (processTestIm(image, self.bands), mask)
        except Exception as e:
            logger.error(f'Error reading {s2_file}: {e}')
            out = None
        if self.cache:
            self._cache[i] = out
        return out


def build_store(args):
    s2_data = get_s2(args.data_path)
    gt_data = get_gt(args.data_path)

    if args.aoi != 'all':
        s2_key, gt_key = f'tif{args.aoi}_s2', f'tif{args.aoi}_gt'
        if s2_key not in s2_data or gt_key not in gt_data:
            sys.exit(f"AOI {args.aoi} not found in data")
        s2_data, gt_data = {s2_key: s2_data[s2_key]}, {gt_key: gt_data[gt_key]}

    items = []
    for s2_key, s2_files in s2_data.items():
        aoi = s2_key.split('_')[0].replace('tif', '')
        gt_files = gt_data[f'tif{aoi}_gt']
        if len(s2_files) != len(gt_files):
            logger.warning(f'Mismatch in file counts for AOI {aoi}: {len(s2_files)} S2 vs {len(gt_files)} GT')
        items += [(aoi, s, g) for s, g in zip(s2_files, gt_files)]

    if not items:
        sys.exit(f'No Timor samples found under {args.data_path} (check --data_path and the include.txt files).')
    logger.info(f'Loaded {len(items)} Timor samples')
    return SampleStore(items, args.bands, cache=not args.no_cache)


# --------------------------------------------------------------------------- checkpoints
def get_run_dir(args, loss):
    """Mirror of the base_log_dir naming in train.py."""
    tag = '-'.join(str(s) for s in args.seeds)
    E = args.epochs
    if loss == 'tversky':
        name = f'Bolivia_{E}E_TVERSKY_A{args.tv_alpha}_B{args.tv_beta}_G{args.tv_gamma}_E{E}_seeds_{tag}'
    elif loss == 'bce':
        name = f'Bolivia_{E}E_BCE_Z{args.wce_zero}_O{args.wce_one}_E{E}_seeds_{tag}'
    else:
        name = f'Bolivia_{E}E_{loss.upper()}_{args.version}_seeds_{tag}'
    return os.path.join(args.logs_dir, name)


def find_checkpoint(args, loss, model_type, seed):
    rel = os.path.join(f'seed_{seed}', model_type, 'models', 'model_final.pt')
    exact = os.path.join(get_run_dir(args, loss), rel)
    if os.path.isfile(exact):
        return exact
    tag = '-'.join(str(s) for s in args.seeds)
    hits = sorted(glob.glob(os.path.join(args.logs_dir, f'*{loss.upper()}*seeds_{tag}', rel)), key=os.path.getmtime)
    if hits:
        logger.warning(f'{exact} not found; using {hits[-1]}')
        return hits[-1]
    return None


# --------------------------------------------------------------------------- evaluation
def evaluate_checkpoint(model, store, device, desc):
    total = {'TP': 0, 'FP': 0, 'TN': 0, 'FN': 0}
    for i in tqdm(range(len(store)), desc=desc, leave=False):
        loaded = store.load(i)
        if loaded is None:
            continue
        image, mask = loaded
        pred = segment_image_with_sliding_window(model, image.to(device), (INPUT_SIZE, INPUT_SIZE),
                                                 (128, 128), device).cpu().numpy()
        cm = accumulate_confusion_matrix(pred, mask)
        for k in total:
            total[k] += cm[k]
    return total


def evaluate_checkpoint_per_aoi(model, store, device, desc):
    """mode_2: one pass over all images, confusion matrix accumulated separately for every AOI."""
    per_aoi = {}
    for i in tqdm(range(len(store)), desc=desc, leave=False):
        loaded = store.load(i)
        if loaded is None:
            continue
        image, mask = loaded
        aoi = store.items[i][0]
        pred = segment_image_with_sliding_window(model, image.to(device), (INPUT_SIZE, INPUT_SIZE),
                                                 (128, 128), device).cpu().numpy()
        cm = accumulate_confusion_matrix(pred, mask)
        tot = per_aoi.setdefault(aoi, {'TP': 0, 'FP': 0, 'TN': 0, 'FN': 0, 'valid_pixels': 0, 'n_images': 0})
        for k in ('TP', 'FP', 'TN', 'FN', 'valid_pixels'):
            tot[k] += cm[k]
        tot['n_images'] += 1
    return per_aoi


def free_memory(device):
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    elif device.type == 'mps':
        torch.mps.empty_cache()


def save_json(obj, path):
    tmp = path + '.tmp'
    with open(tmp, 'w') as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


def run_inference(args, store, device, results, results_path):
    total = len(args.losses) * len(args.models) * len(args.seeds)
    done = 0
    for loss in args.losses:
        for model_type in args.models:
            for seed in args.seeds:
                done += 1
                tag = f'[{done}/{total}] {loss}/{model_type}/seed {seed}'
                if str(seed) in results.get(loss, {}).get(model_type, {}):
                    logger.info(f'{tag}: already done, skipping')
                    continue
                ckpt = find_checkpoint(args, loss, model_type, seed)
                if ckpt is None:
                    logger.warning(f'{tag}: checkpoint not found under {get_run_dir(args, loss)}')
                    continue

                logger.info(f'{tag}: {ckpt}')
                model = load_model(model_type, ckpt, device, args.weights_path)
                cm = evaluate_checkpoint(model, store, device, tag)
                metrics = calculate_metrics_from_confusion(cm)
                logger.info(f'{tag}: Avg IoU {metrics["Avg_IOU"]:.4f} (flood {metrics["IOU_floods"]:.4f}) | '
                            f'Avg Acc {metrics["Avg_ACC"]:.4f} (flood {metrics["ACC_floods"]:.4f})')

                results.setdefault(loss, {}).setdefault(model_type, {})[str(seed)] = {
                    'metrics': {k: float(v) for k, v in metrics.items()},
                    'confusion_matrix': cm,
                    'checkpoint': ckpt,
                }
                save_json(results, results_path)   # incremental save -> safe to resume

                del model
                free_memory(device)


def run_inference_mode2(args, store, device, results, results_path):
    """mode_2: results[loss][model][seed] = {'per_aoi': {aoi: {'metrics', 'confusion_matrix'}}, 'checkpoint'}."""
    total = len(args.losses) * len(args.models) * len(args.seeds)
    done = 0
    for loss in args.losses:
        for model_type in args.models:
            for seed in args.seeds:
                done += 1
                tag = f'[{done}/{total}] {loss}/{model_type}/seed {seed}'
                if str(seed) in results.get(loss, {}).get(model_type, {}):
                    logger.info(f'{tag}: already done, skipping')
                    continue
                ckpt = find_checkpoint(args, loss, model_type, seed)
                if ckpt is None:
                    logger.warning(f'{tag}: checkpoint not found under {get_run_dir(args, loss)}')
                    continue

                logger.info(f'{tag}: {ckpt}')
                model = load_model(model_type, ckpt, device, args.weights_path)
                per_aoi_cm = evaluate_checkpoint_per_aoi(model, store, device, tag)

                per_aoi = {}
                for aoi, cm in sorted(per_aoi_cm.items()):
                    metrics = calculate_metrics_from_confusion(cm)
                    per_aoi[aoi] = {'metrics': {k: float(v) for k, v in metrics.items()}, 'confusion_matrix': cm}
                    logger.info(f'{tag}: AOI {aoi} ({AOI_SAT.get(aoi, "?")}): '
                                f'Avg IoU {metrics["Avg_IOU"]:.4f} (flood {metrics["IOU_floods"]:.4f}) | '
                                f'Avg Acc {metrics["Avg_ACC"]:.4f} (flood {metrics["ACC_floods"]:.4f})')

                results.setdefault(loss, {}).setdefault(model_type, {})[str(seed)] = {
                    'per_aoi': per_aoi,
                    'checkpoint': ckpt,
                }
                save_json(results, results_path)   # incremental save -> safe to resume

                del model
                free_memory(device)


def save_visualizations(args, store, device):
    loss, seed = args.vis_loss, args.vis_seed
    models = {}
    for m, _ in MODELS:
        ckpt = find_checkpoint(args, loss, m, seed)
        if ckpt is None:
            logger.warning(f'Visualisation skipped: no checkpoint for {loss}/{m}/seed {seed}')
            return
        models[m] = load_model(m, ckpt, device, args.weights_path)

    out_dir = os.path.join(args.output_path, f'vis_{loss}_seed{seed}')
    os.makedirs(out_dir, exist_ok=True)

    for i in tqdm(range(len(store)), desc='visualisations'):
        loaded = store.load(i)
        if loaded is None:
            continue
        image, mask = loaded
        image = image.to(device)
        preds = {m: segment_image_with_sliding_window(mdl, image, (INPUT_SIZE, INPUT_SIZE), (128, 128), device)
                 .cpu().numpy() for m, mdl in models.items()}
        aoi = store.items[i][0]

        input_vis = enhance_input_for_visualization(image)
        input_with_label = stack_vertically(
            [create_input_label(f"RGB Input Image\nAOI {aoi}", input_vis.shape[1]), input_vis], gap_size=0)

        comp1 = stack_vertically([create_legend("Prithvi-UNet vs UNet", "Prithvi-UNet", "UNet"),
                                  get_2_models_visualization(preds['prithvi_unet'], preds['unet'], mask)], gap_size=5)
        comp2 = stack_vertically([create_legend("Prithvi vs Prithvi-UNet", "Prithvi", "Prithvi-UNet"),
                                  get_2_models_visualization(preds['prithvi'], preds['prithvi_unet'], mask)], gap_size=5)
        comp3 = stack_vertically([create_legend("Prithvi vs UNet", "Prithvi", "UNet"),
                                  get_2_models_visualization(preds['prithvi'], preds['unet'], mask)], gap_size=5)

        final = add_blue_gap([input_with_label, comp1, comp2, comp3], gap_size=15)
        out_name = f'AOI{aoi}_{store.name(i).replace(".tif", "_comparison.png")}'
        Image.fromarray(final).save(os.path.join(out_dir, out_name))
    logger.info(f'Visualisations saved to {out_dir}')


# --------------------------------------------------------------------------- tables
def get_cell(results, loss, model, metric):
    """-> (mean, std over seeds [ddof=1], n_seeds, per_seed list) or None."""
    runs = results.get(loss, {}).get(model, {})
    vals = [runs[s]['metrics'][metric] for s in sorted(runs, key=int)]
    if not vals:
        return None
    arr = np.asarray(vals, dtype=float)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    return float(arr.mean()), std, len(arr), arr.tolist()


def build_grid(results, metrics):
    grid, best = {}, {}
    for loss, _ in LOSSES:
        grid[loss] = {m: {k: get_cell(results, loss, m, k) for k, _ in metrics} for m, _ in MODELS}
    for m, _ in MODELS:
        best[m] = {}
        for k, _ in metrics:
            vals = [grid[l][m][k][0] for l, _ in LOSSES if grid[l][m][k] is not None]
            best[m][k] = max(vals) if vals else None
    return grid, best


def cell_text(c):
    return "n/a" if c is None else f"{c[0]:.4f} ± {c[1]:.4f}"


def is_best(c, best_val):
    return c is not None and best_val is not None and round(c[0], 4) == round(best_val, 4)


def write_csv(path, grid, metrics):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["Loss"] + [f"{ml} | {mtl}" for _, ml in MODELS for _, mtl in metrics])
        for loss, ll in LOSSES:
            w.writerow([ll] + [cell_text(grid[loss][m][k]) for m, _ in MODELS for k, _ in metrics])


def write_markdown(path, grid, best, metrics, caption):
    cols = ["Loss"] + [f"{ml} {mtl}" for _, ml in MODELS for _, mtl in metrics]
    lines = [f"**{caption}**", "", "| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for loss, ll in LOSSES:
        cells = [f"**{ll}**"]
        for m, _ in MODELS:
            for k, _ in metrics:
                c = grid[loss][m][k]
                t = cell_text(c)
                cells.append(f"**{t}**" if is_best(c, best[m][k]) else t)
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Values are mean ± std over seeds (sample std, ddof=1); best mean per column in bold."]
    with open(path, 'w') as f:
        f.write("\n".join(lines) + "\n")


def write_latex(path, grid, best, metrics, caption):
    n = len(metrics)
    out = [r"\begin{table}[t]", r"\centering", rf"\caption{{{caption}}}", r"\resizebox{\textwidth}{!}{%",
           r"\begin{tabular}{l" + (" " + "c" * n) * len(MODELS) + "}", r"\toprule",
           " & " + " & ".join(rf"\multicolumn{{{n}}}{{c}}{{{ml}}}" for _, ml in MODELS) + r" \\",
           " ".join(rf"\cmidrule(lr){{{2 + i * n}-{1 + (i + 1) * n}}}" for i in range(len(MODELS))),
           "Loss & " + " & ".join(mtl for _ in MODELS for _, mtl in metrics) + r" \\", r"\midrule"]
    for loss, ll in LOSSES:
        cells = [rf"\textbf{{{ll}}}"]
        for m, _ in MODELS:
            for k, _ in metrics:
                c = grid[loss][m][k]
                t = "n/a" if c is None else rf"{c[0]:.4f} $\pm$ {c[1]:.4f}"
                cells.append(rf"\textbf{{{t}}}" if is_best(c, best[m][k]) else t)
        out.append(" & ".join(cells) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    with open(path, 'w') as f:
        f.write("\n".join(out) + "\n")


def write_png(path, grid, best, metrics, dpi=200, title=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    n = len(metrics)
    w_loss, w_cell, h_h1, h_h2, h_row = 1.3, 1.95, 0.6, 1.0, 0.55
    W = w_loss + w_cell * n * len(MODELS)
    H = h_h1 + h_h2 + h_row * len(LOSSES)

    fig, ax = plt.subplots(figsize=(W, H))
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    def box(x, y, w, h, text, bold=False, size=13):
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor="#b0b0b0", linewidth=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size,
                fontweight="bold" if bold else "normal")

    box(0, 0, w_loss, h_h1 + h_h2, "Loss", bold=True, size=15)
    for mi, (_, ml) in enumerate(MODELS):
        x0 = w_loss + mi * n * w_cell
        box(x0, 0, n * w_cell, h_h1, ml, bold=True, size=15)
        for ki, (_, mtl) in enumerate(metrics):
            box(x0 + ki * w_cell, h_h1, w_cell, h_h2, mtl.replace(" ", "\n", 1), bold=True, size=12)

    for ri, (loss, ll) in enumerate(LOSSES):
        y = h_h1 + h_h2 + ri * h_row
        box(0, y, w_loss, h_row, ll, bold=True)
        for mi, (m, _) in enumerate(MODELS):
            for ki, (k, _) in enumerate(metrics):
                c = grid[loss][m][k]
                box(w_loss + (mi * n + ki) * w_cell, y, w_cell, h_row, cell_text(c),
                    bold=is_best(c, best[m][k]), size=11)

    if title:
        fig.suptitle(title, fontsize=14, fontweight="bold", y=1.02)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_long_csv(path, results):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["loss", "model", "metric", "mean", "std", "n_seeds", "per_seed"])
        for loss, ll in LOSSES:
            for m, ml in MODELS:
                for k in METRIC_KEYS:
                    c = get_cell(results, loss, m, k)
                    if c is not None:
                        w.writerow([ll, ml, k, c[0], c[1], c[2], json.dumps(c[3])])


def make_tables(args, results):
    for loss, ll in LOSSES:
        for m, ml in MODELS:
            n = len(results.get(loss, {}).get(m, {}))
            if n == 0:
                logger.warning(f'No results for {ll} / {ml}')
            elif n < len(args.seeds):
                logger.warning(f'{ll} / {ml}: only {n}/{len(args.seeds)} seeds')

    for num, spec in TABLES.items():
        grid, best = build_grid(results, spec['metrics'])
        base = os.path.join(args.output_path, f'table{num}')
        write_csv(base + '.csv', grid, spec['metrics'])
        write_markdown(base + '.md', grid, best, spec['metrics'], spec['caption'])
        write_latex(base + '.tex', grid, best, spec['metrics'], spec['caption'])
        write_png(base + '.png', grid, best, spec['metrics'], dpi=args.dpi)
        logger.info(f'Saved {spec["caption"]} -> {base}.(png|csv|md|tex)')
    write_long_csv(os.path.join(args.output_path, 'timor_all_results_long.csv'), results)


# --------------------------------------------------------------------------- mode_2 tables (per AOI / satellite)
def aoi_view(results, aoi):
    """Re-shape mode_2 results into the results[loss][model][seed]['metrics'] layout for one AOI."""
    view = {}
    for loss, models in results.items():
        for m, seeds in models.items():
            for s, r in seeds.items():
                entry = r.get('per_aoi', {}).get(aoi)
                if entry is not None:
                    view.setdefault(loss, {}).setdefault(m, {})[s] = {'metrics': entry['metrics']}
    return view


def aoi_stats(results, aoi):
    """Dataset facts for an AOI (identical for every checkpoint): images, valid pixels, flood pixels."""
    for models in results.values():
        for seeds in models.values():
            for r in seeds.values():
                entry = r.get('per_aoi', {}).get(aoi)
                if entry is not None:
                    cm = entry['confusion_matrix']
                    flood = cm['TP'] + cm['FN']
                    valid = cm['valid_pixels']
                    return {'n_images': cm.get('n_images', 0), 'valid_pixels': valid, 'flood_pixels': flood,
                            'flood_pct': 100.0 * flood / valid if valid else 0.0}
    return {'n_images': 0, 'valid_pixels': 0, 'flood_pixels': 0, 'flood_pct': 0.0}


def aoi_caption(num, spec, aoi, stats):
    sat = AOI_SAT.get(aoi, "unknown")
    kind = "IoU" if num == 7 else "accuracy"
    return (f"Table {num} (AOI {aoi}, {sat}): Timor-Leste {kind} results on {stats['n_images']} image(s), "
            f"{stats['valid_pixels']:,} valid pixels, {stats['flood_pct']:.2f}% flood")


def write_summary_mode2(args, results, aois):
    header = ["AOI", "Satellite", "Images", "Valid pixels", "Flood %"] + \
             [f"{ml}: best loss (Avg IoU ± std | Flood IoU)" for _, ml in MODELS]
    rows = []
    for aoi in aois:
        view, st = aoi_view(results, aoi), aoi_stats(results, aoi)
        row = [aoi, AOI_SAT.get(aoi, "unknown"), st['n_images'], f"{st['valid_pixels']:,}", f"{st['flood_pct']:.2f}"]
        for m, _ in MODELS:
            cands = []
            for loss, ll in LOSSES:
                c = get_cell(view, loss, m, 'Avg_IOU')
                if c is not None:
                    cands.append((c[0], c[1], ll, loss))
            if not cands:
                row.append("n/a")
                continue
            mean, std, ll, loss = max(cands, key=lambda t: t[0])
            f = get_cell(view, loss, m, 'IOU_floods')
            row.append(f"{ll}: {mean:.4f} ± {std:.4f} | {f[0]:.4f}")
        rows.append(row)

    base = os.path.join(args.output_path, 'summary_best_loss_per_aoi')
    with open(base + '.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    lines = ["**Summary: best loss per model for every AOI / satellite (ranked by mean Avg IoU over seeds)**", "",
             "| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    with open(base + '.md', 'w') as f:
        f.write("\n".join(lines) + "\n")
    logger.info(f'Saved summary -> {base}.(csv|md)')


def write_long_csv_mode2(path, results, aois):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(["aoi", "satellite", "loss", "model", "metric", "mean", "std", "n_seeds", "per_seed"])
        for aoi in aois:
            view = aoi_view(results, aoi)
            for loss, ll in LOSSES:
                for m, ml in MODELS:
                    for k in METRIC_KEYS:
                        c = get_cell(view, loss, m, k)
                        if c is not None:
                            w.writerow([aoi, AOI_SAT.get(aoi, "unknown"), ll, ml, k, c[0], c[1], c[2],
                                        json.dumps(c[3])])


def make_tables_mode2(args, results):
    aois = sorted({aoi for models in results.values() for seeds in models.values()
                   for r in seeds.values() for aoi in r.get('per_aoi', {})})
    if not aois:
        sys.exit('No per-AOI results available - nothing to tabulate.')

    if args.efficient_mode_2:
        write_efficient_summary(args, results, aois)
        write_summary_mode2(args, results, aois)
        write_long_csv_mode2(os.path.join(args.output_path, 'timor_per_aoi_results_long.csv'), results, aois)
        return

    for aoi in aois:
        sat = AOI_SAT.get(aoi, "unknown")
        view, stats = aoi_view(results, aoi), aoi_stats(results, aoi)
        for loss, ll in LOSSES:
            for m, ml in MODELS:
                n = len(view.get(loss, {}).get(m, {}))
                if n == 0:
                    logger.warning(f'AOI {aoi}: no results for {ll} / {ml}')
                elif n < len(args.seeds):
                    logger.warning(f'AOI {aoi}: {ll} / {ml}: only {n}/{len(args.seeds)} seeds')

        for num, spec in TABLES.items():
            caption = aoi_caption(num, spec, aoi, stats)
            grid, best = build_grid(view, spec['metrics'])
            base = os.path.join(args.output_path, f'table{num}_AOI{aoi}_{sat}')
            write_csv(base + '.csv', grid, spec['metrics'])
            write_markdown(base + '.md', grid, best, spec['metrics'], caption)
            write_latex(base + '.tex', grid, best, spec['metrics'], caption)
            write_png(base + '.png', grid, best, spec['metrics'], dpi=args.dpi, title=caption)
            logger.info(f'Saved {caption} -> {base}.(png|csv|md|tex)')

    write_summary_mode2(args, results, aois)
    write_long_csv_mode2(os.path.join(args.output_path, 'timor_per_aoi_results_long.csv'), results, aois)


# --------------------------------------------------------------------------- efficient mode_2 single figure
def write_efficient_summary(args, results, aois):
    """
    Generate a single, compact, publication-friendly figure that summarizes the per-AOI
    results for both Table 7 (IoU) and Table 8 (accuracy) in one plot.

    Layout:
      - Rows    = AOIs (satellite label + dataset stats)
      - Columns = Models (U-Net, Prithvi, Prithvi U-Net)
      - Each cell shows a small grouped bar chart: x-axis = losses, y-axis = metric value,
        with two bars per loss (Avg IoU and Flood IoU for Table 7; Avg Acc and Flood Acc for Table 8).
      - Bars are colored by LOSS (x-axis category), and the two metrics within a loss group are
        distinguished by alpha/hatch (solid = Avg, lighter/hatched = Flood).
      - A second figure is produced for the accuracy metrics (Table 8).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    loss_labels = [ll for _, ll in LOSSES]
    loss_colors = plt.cm.tab10(np.linspace(0, 1, len(LOSSES)))
    # Distinguish the two metrics within each loss group by style, not color
    metric_styles = [
        dict(alpha=0.95, hatch=None),   # Avg  -> solid
        dict(alpha=0.55, hatch="//"),   # Flood -> lighter + hatched
    ]

    bar_width = 0.38
    x_pos = np.arange(len(LOSSES))
    metrics_spec = [
        (7, [("Avg_IOU", "Avg IoU"), ("IOU_floods", "Flood IoU")], "IoU"),
        (8, [("Avg_ACC", "Avg Acc"), ("ACC_floods", "Flood Acc")], "Accuracy"),
    ]

    for table_num, metrics, metric_kind in metrics_spec:
        fig, axes = plt.subplots(len(aois), len(MODELS),
                                 figsize=(4.2 * len(MODELS), 2.6 * len(aois)),
                                 squeeze=False, sharey=True)

        for r, aoi in enumerate(aois):
            view = aoi_view(results, aoi)
            for c, (m, ml) in enumerate(MODELS):
                ax = axes[r, c]
                # Collect means/stds for both metrics for this (aoi, model)
                per_metric = []
                for (k, mtl) in metrics:
                    means, stds = [], []
                    for loss, _ in LOSSES:
                        cell = get_cell(view, loss, m, k)
                        if cell is None:
                            means.append(0.0)
                            stds.append(0.0)
                        else:
                            means.append(cell[0])
                            stds.append(cell[1])
                    per_metric.append((mtl, means, stds))

                # Best loss index per metric (for black-edge highlight)
                best_idx_per_metric = [int(np.argmax(means)) if means else -1
                                       for _, means, _ in per_metric]

                for mi, (mtl, means, stds) in enumerate(per_metric):
                    offset = (mi - 0.5) * bar_width
                    for li, (loss, _) in enumerate(LOSSES):
                        bar = ax.bar(x_pos[li] + offset, means[li], bar_width,
                                     yerr=stds[li], capsize=2,
                                     color=loss_colors[li],
                                     **metric_styles[mi])
                        # black-edge highlight for the best loss of this metric
                        if li == best_idx_per_metric[mi]:
                            bar[0].set_edgecolor("black")
                            bar[0].set_linewidth(1.5)

                ax.set_xticks(x_pos)
                ax.set_xticklabels(loss_labels, rotation=25, ha="right", fontsize=8)
                ax.set_ylim(0, 1.0)
                ax.grid(axis="y", linestyle="--", alpha=0.4)
                if r == 0:
                    ax.set_title(f"{ml}", fontsize=12, fontweight="bold")
                if c == 0:
                    sat = AOI_SAT.get(aoi, "unknown")
                    ax.set_ylabel(f"AOI {aoi}\n({sat})\n{metric_kind}", fontsize=9,
                                  fontweight="bold")
                if r == len(aois) - 1 and c == 0:
                    ax.set_xlabel("Loss", fontsize=9)

        # Figure-level legend: one entry per loss (color) + one per metric (style)
        loss_handles = [Patch(facecolor=loss_colors[i], label=ll)
                        for i, (_, ll) in enumerate(LOSSES)]
        metric_handles = [
            Patch(facecolor="gray", alpha=metric_styles[0]["alpha"],
                  label=metrics[0][1]),
            Patch(facecolor="gray", alpha=metric_styles[1]["alpha"],
                  hatch=metric_styles[1]["hatch"], label=metrics[1][1]),
        ]
        fig.legend(handles=loss_handles + metric_handles, loc="upper center",
                   ncol=len(loss_handles) + len(metric_handles), fontsize=8,
                   frameon=True, bbox_to_anchor=(0.5, 1.04))
        fig.suptitle(f"Timor-Leste per-AOI {metric_kind} "
                     f"(mean ± std over seeds; best loss per model/metric)",
                     fontsize=13, fontweight="bold", y=1.08)
        fig.tight_layout(rect=[0, 0, 1, 0.98])

        base = os.path.join(args.output_path, f'efficient_summary_table{table_num}')
        fig.savefig(base + '.png', dpi=args.dpi, bbox_inches="tight", facecolor="white")
        try:
            fig.savefig(base + '.pdf', bbox_inches="tight", facecolor="white")
        except Exception as e:
            logger.warning(f'Could not save PDF for efficient summary: {e}')
        plt.close(fig)
        logger.info(f'Saved efficient {metric_kind} summary -> {base}.(png|pdf)')

    # Also produce a compact "best loss" table as a heatmap-style figure
    write_best_loss_heatmap(args, results, aois)


def write_best_loss_heatmap(args, results, aois):
    """Compact heatmap: rows=AOI, cols=model, cell=best-loss name & Avg IoU value."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_aois, n_models = len(aois), len(MODELS)
    fig, ax = plt.subplots(figsize=(3.5 * n_models, 0.9 * n_aois + 1.2))
    ax.set_xlim(0, n_models)
    ax.set_ylim(0, n_aois)
    ax.invert_yaxis()
    ax.axis("off")

    # Column headers
    for c, (_, ml) in enumerate(MODELS):
        ax.text(c + 0.5, -0.3, ml, ha="center", va="center",
                fontsize=11, fontweight="bold")

    for r, aoi in enumerate(aois):
        sat = AOI_SAT.get(aoi, "unknown")
        ax.text(-0.1, r + 0.5, f"AOI {aoi}\n({sat})", ha="right", va="center",
                fontsize=9, fontweight="bold")
        view = aoi_view(results, aoi)
        for c, (m, _) in enumerate(MODELS):
            cands = []
            for loss, ll in LOSSES:
                cell = get_cell(view, loss, m, 'Avg_IOU')
                if cell is not None:
                    cands.append((cell[0], cell[1], ll))
            if cands:
                mean, std, ll = max(cands, key=lambda t: t[0])
                text = f"{ll}\n{mean:.3f}±{std:.3f}"
                color = "#c6e2ff" if mean > 0.5 else "#ffe4b5"
            else:
                text = "n/a"
                color = "#dddddd"
            ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor=color, edgecolor="white", linewidth=2))
            ax.text(c + 0.5, r + 0.5, text, ha="center", va="center", fontsize=9)

    ax.set_title("Best loss per model (Avg IoU ± std) per AOI", fontsize=12, fontweight="bold")
    fig.tight_layout()
    base = os.path.join(args.output_path, 'efficient_summary_best_loss_heatmap')
    fig.savefig(base + '.png', dpi=args.dpi, bbox_inches="tight", facecolor="white")
    try:
        fig.savefig(base + '.pdf', bbox_inches="tight", facecolor="white")
    except Exception as e:
        logger.warning(f'Could not save best-loss PDF: {e}')
    plt.close(fig)
    logger.info(f'Saved best-loss heatmap -> {base}.(png|pdf)')


# --------------------------------------------------------------------------- main
def main():
    args = parse_arguments()
    os.makedirs(args.output_path, exist_ok=True)
    results_name = 'timor_per_aoi_results.json' if args.mode_2 else 'timor_per_seed_results.json'
    results_path = os.path.join(args.output_path, results_name)

    results = {}
    if os.path.exists(results_path) and not args.fresh:
        with open(results_path) as f:
            results = json.load(f)
        logger.info(f'Loaded existing results from {results_path}')

    if not args.tables_only:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device('mps') if torch.backends.mps.is_available() else device
        logger.info(f'Using device: {device}')

        store = build_store(args)
        if args.mode_2:
            run_inference_mode2(args, store, device, results, results_path)
        else:
            run_inference(args, store, device, results, results_path)
        if args.save_vis:
            save_visualizations(args, store, device)

    if not results:
        sys.exit('No results available - nothing to tabulate.')
    if args.mode_2:
        make_tables_mode2(args, results)
    else:
        make_tables(args, results)


if __name__ == '__main__':
    main()