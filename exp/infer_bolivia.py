import os
import re
import sys
import argparse
import logging
from enum import Enum
import json
import torch
from data_loading.sen1floods11 import processTestIm
import rasterio
from models.prithvi.u_net import UNet
from models.prithvi.prithvi_segmenter import PritviSegmenter
from models.prithvi.prithvi_unet import PrithviUNet
from PIL import Image, ImageDraw, ImageFont
import numpy as np
from collections import defaultdict


class DatasetType(Enum):
    TRAIN = 'train'
    VALID = 'valid'
    TEST = 'test'
    BOLIVIA = 'bolivia'

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

NUM_CLASSES = 2
IN_CHANNELS = 6

# Same layout as data_loading/sen1_multimodal.py
WATER_OCCUR_DIR = 'data/JRCWaterHand'

seeds = [12, 21, 48, 80, 124]

MODEL_DISPLAY_NAMES = {
    'unet': 'UNet',
    'prithvi': 'Prithvi',
    'prithvi_unet': 'Prithvi UNet',
}


def get_models_paths(seed):
    """Returns the checkpoint paths for a given seed."""
    base = './logs/Table_11_12_13'
    return {
        'unet': f'{base}/Bolivia_100E_TVERSKY_A0.3_B0.7_G0.75_E100_seeds_12-21-48-80-124/seed_{seed}/unet/models/model_final.pt',
        'prithvi': f'{base}/Bolivia_100E_TVERSKY_A0.5_B0.5_G1.0_E100_seeds_12-21-48-80-124/seed_{seed}/prithvi/models/model_final.pt',
        'prithvi_unet': f'{base}/Bolivia_100E_TVERSKY_A0.3_B0.7_G0.75_E100_seeds_12-21-48-80-124/seed_{seed}/prithvi_unet/models/model_final.pt',
    }


def parse_arguments():
    parser = argparse.ArgumentParser(description='Evaluate segmentation models on flood data')
    parser.add_argument('--data_path', type=str, default='./datasets/sen1floods11_v1.1', help='Path to the data directory.')
    parser.add_argument('--split', type=str, default='test', choices=['train', 'valid', 'test', 'bolivia'], help='Dataset split to use.')
    parser.add_argument('--output_path', type=str, required=True, help='Path to save the segmented image.')
    parser.add_argument('--bands', type=list, default=[1, 2, 3, 8, 11, 12], help='Bands indices that need to be used for segmentation.')
    parser.add_argument('--model_type', type=str, default='prithvi_unet', help='Model to use for segmentation (unet, prithvi_unet, prithvi)')
    parser.add_argument('--weights_path', type=str, default='./Prithvi_EO_V1_100M/Prithvi_EO_V1_100M.pt', help='Path to the weights file for Prithvi models.')
    parser.add_argument('--substract_pw', action='store_true',
                        help='Load JRC permanent-water occurrence data and subtract permanent water '
                             'from both the predicted flood and the true flood before computing IoU.')
    return parser.parse_args()

args = parse_arguments()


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
                crop_seg_logit = model(crop_img)
                crop_seg = torch.softmax(crop_seg_logit, dim=1)

            preds[:, :, y1:y2, x1:x2] += crop_seg
            count_mat[:, :, y1:y2, x1:x2] += 1

    preds = preds / count_mat
    preds = torch.argmax(preds, dim=1)
    return preds


def load_model(model_type, model_path, device, weights_path):
    if model_type == 'unet':
        model = UNet(in_channels=IN_CHANNELS, out_channels=NUM_CLASSES)
    elif model_type == 'prithvi_unet':
        model = PrithviUNet(in_channels=IN_CHANNELS, out_channels=NUM_CLASSES, weights_path=weights_path, device=device)
    elif model_type == 'prithvi':
        model = PritviSegmenter(output_channels=NUM_CLASSES, weights_path=weights_path, device=device)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
    model = model.to(device)
    return model


# ----------------------------------------------------------------------------
# Permanent water handling
# ----------------------------------------------------------------------------

def load_permanent_water_mask(data_path, identifier):
    """Loads the JRC water occurrence raster and returns a boolean (H, W) mask
    that is True where the pixel has any permanent-water occurrence (> 0)."""
    water_path = os.path.join(data_path, WATER_OCCUR_DIR, f"{identifier}_JRCWaterHand.tif")
    if not os.path.exists(water_path):
        raise ValueError(f"Water occurrence file not found: {water_path}")

    with rasterio.open(water_path) as src:
        water = np.nan_to_num(src.read()[:1, :, :].astype(np.float32))
    water = water.squeeze()
    return water > 0


def subtract_permanent_water(prediction, ground_truth, pw_mask):
    """Removes permanent water from the flood class of BOTH the prediction and
    the ground truth (flood pixels over permanent water become non-flood).
    No-data pixels (255 / -1) in the ground truth are left untouched."""
    prediction = prediction.squeeze().copy()
    ground_truth = ground_truth.squeeze().copy()

    prediction[pw_mask & (prediction == 1)] = 0
    ground_truth[pw_mask & (ground_truth == 1)] = 0
    return prediction, ground_truth


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------

def accumulate_confusion_matrix(prediction, ground_truth, ignore_index=255):
    prediction = prediction.squeeze()
    ground_truth = ground_truth.squeeze()

    valid_mask = (ground_truth != ignore_index) & (ground_truth != -1)

    pred_valid = prediction[valid_mask]
    gt_valid = ground_truth[valid_mask]

    TP = np.sum((pred_valid == 1) & (gt_valid == 1))
    FP = np.sum((pred_valid == 1) & (gt_valid == 0))
    TN = np.sum((pred_valid == 0) & (gt_valid == 0))
    FN = np.sum((pred_valid == 0) & (gt_valid == 1))

    return {'TP': TP, 'FP': FP, 'TN': TN, 'FN': FN}


def calculate_metrics_from_confusion(metrics_dict):
    TP = metrics_dict['TP']
    FP = metrics_dict['FP']
    TN = metrics_dict['TN']
    FN = metrics_dict['FN']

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
        'Avg_ACC': Avg_ACC
    }


# ----------------------------------------------------------------------------
# Visualization helpers
# ----------------------------------------------------------------------------

PERCENTILES = (0.1, 99.9)
NO_DATA_FLOAT = 255


def get_2_models_visualization(good, bad, gt):
    good, bad = good.squeeze(), bad.squeeze()
    gt = gt.squeeze()

    output = np.zeros((good.shape[0], good.shape[1], 3), dtype=np.uint8)
    output[good == 1] = [255, 255, 255]
    output[bad == 1] = [255, 255, 255]
    output[gt == -1] = [128, 128, 128]
    output[((good == 0) & (bad == 0) & (gt == 1)) | ((good == 1) & (bad == 1) & (gt == 0))] = [100, 100, 255]
    output[((good == 0) & (bad == 1) & (gt == 1)) | ((good == 1) & (bad == 0) & (gt == 0))] = [255, 100, 100]
    output[((good == 1) & (bad == 0) & (gt == 1)) | ((good == 0) & (bad == 1) & (gt == 0))] = [0, 255, 0]
    return output


def enhance_input_for_visualization(image):
    image = image.cpu().numpy()
    image = image.squeeze()[[2, 1, 0], :, :].transpose((1, 2, 0))
    mins, maxs = np.percentile(image, PERCENTILES)
    image = (image - mins) / (maxs - mins) * 255
    image = np.clip(image, 0, 255)
    return image.astype(np.uint8)


def _load_fonts(title_size, text_size, bold_first=True):
    try:
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", title_size)
        font_text = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", text_size)
    except Exception:
        try:
            font_title = ImageFont.truetype("arialbd.ttf", title_size)
            font_text = ImageFont.truetype("arial.ttf", text_size)
        except Exception:
            font_title = ImageFont.load_default()
            font_text = font_title
    return font_title, font_text


def create_legend(comparison_title, model1_name, model2_name, height=220, width=450):
    legend = np.ones((height, width, 3), dtype=np.uint8) * 250
    legend_img = Image.fromarray(legend)
    draw = ImageDraw.Draw(legend_img)
    font_title, font_text = _load_fonts(16, 13)

    y_offset = 15
    draw.text((width // 2, y_offset), comparison_title, fill=(0, 0, 0), font=font_title, anchor="mt")
    y_offset += 35

    legend_entries = [
        ((255, 255, 255), "Both models correct (White)"),
        ((128, 128, 128), "No data available (Gray)"),
        ((100, 100, 255), "Both models wrong (Blue)"),
        ((255, 100, 100), f"{model1_name} correct only (Red)"),
        ((0, 255, 0), f"{model2_name} correct only (Green)"),
    ]

    box_size = 22
    for color, description in legend_entries:
        draw.rectangle([20, y_offset, 20 + box_size, y_offset + box_size],
                       fill=color, outline=(0, 0, 0), width=2)
        draw.text((50, y_offset + 2), description, fill=(0, 0, 0), font=font_text)
        y_offset += 32

    return np.array(legend_img)


def create_input_label(text, width, height=None):
    lines = text.split('\n')
    if height is None:
        base_height = 40
        line_height = 20
        height = base_height + (len(lines) - 1) * line_height

    label = np.ones((height, width, 3), dtype=np.uint8) * 250
    label_img = Image.fromarray(label)
    draw = ImageDraw.Draw(label_img)
    font_title, font_subtitle = _load_fonts(18, 12)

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


# ----------------------------------------------------------------------------
# Results table (mean±std across seeds only)
# ----------------------------------------------------------------------------

def format_config_from_path(model_path):
    m = re.search(r'TVERSKY_A([\d.]+?)_B([\d.]+?)_G([\d.]+?)(?=_|/|$)', model_path)
    if m:
        a, b, g = m.groups()
        return f"Tversky (α={a}, β={b}, γ={g})"
    return os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(model_path)))) or 'N/A'


def build_results_table(per_seed_results, seeds, model_names, header_title):
    """Builds a table with one row per model, reporting mean±std across seeds."""
    header = ['Experiment', header_title, 'Config']
    rows = []

    for model_type in model_names:
        seed_ious = [per_seed_results[model_type][seed]['test_metrics']['IOU_floods']
                     for seed in seeds]
        mean = float(np.mean(seed_ious))
        std = float(np.std(seed_ious))
        rows.append([
            MODEL_DISPLAY_NAMES.get(model_type, model_type),
            f"{mean:.4f} ± {std:.4f}",
            per_seed_results[model_type][seeds[0]]['config'],
        ])

    return header, rows


def save_table_markdown(header, rows, path):
    header_flat = [h.replace('\n', ' ') for h in header]
    lines = ['| ' + ' | '.join(header_flat) + ' |',
             '|' + '|'.join(['---'] * len(header_flat)) + '|']
    for row in rows:
        lines.append('| ' + ' | '.join(row) + ' |')
    with open(path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')


def save_table_image(header, rows, path, col_widths=(300, 200, 380)):
    font_bold, font_text = _load_fonts(17, 16)

    header_line_h = 26
    n_header_lines = max(h.count('\n') + 1 for h in header)
    header_h = n_header_lines * header_line_h + 24
    row_h = 36
    pad = 14

    width = sum(col_widths) + 1
    height = header_h + row_h * len(rows) + 2

    img = Image.new('RGB', (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    grid = (170, 170, 170)

    draw.rectangle([0, 0, width, header_h], fill=(238, 238, 238))

    x = 0
    for text, w in zip(header, col_widths):
        lines = text.split('\n')
        total_h = len(lines) * header_line_h
        y = (header_h - total_h) // 2
        for line in lines:
            draw.text((x + w // 2, y + header_line_h // 2), line,
                      fill=(0, 0, 0), font=font_bold, anchor="mm")
            y += header_line_h
        x += w

    for r_idx, row in enumerate(rows):
        y_top = header_h + r_idx * row_h
        x = 0
        for c_idx, (text, w) in enumerate(zip(row, col_widths)):
            if c_idx == 1:
                draw.text((x + w // 2, y_top + row_h // 2), text,
                          fill=(0, 0, 0), font=font_text, anchor="mm")
            else:
                draw.text((x + pad, y_top + row_h // 2), text,
                          fill=(0, 0, 0), font=font_text, anchor="lm")
            x += w
        draw.line([0, y_top + row_h, width, y_top + row_h], fill=grid, width=1)

    x = 0
    for w in col_widths:
        draw.line([x, 0, x, height], fill=grid, width=1)
        x += w
    draw.line([width - 1, 0, width - 1, height], fill=grid, width=1)
    draw.line([0, 0, width, 0], fill=grid, width=1)
    draw.line([0, header_h, width, header_h], fill=(90, 90, 90), width=3)

    img.save(path)


def log_table(header, rows):
    header_flat = [h.replace('\n', ' ') for h in header]
    widths = [max(len(header_flat[i]), *(len(r[i]) for r in rows)) for i in range(len(header_flat))]
    sep = '+-' + '-+-'.join('-' * w for w in widths) + '-+'
    logger.info(sep)
    logger.info('| ' + ' | '.join(h.ljust(w) for h, w in zip(header_flat, widths)) + ' |')
    logger.info(sep)
    for r in rows:
        logger.info('| ' + ' | '.join(c.ljust(w) for c, w in zip(r, widths)) + ' |')
    logger.info(sep)


# ----------------------------------------------------------------------------
# Data listing
# ----------------------------------------------------------------------------

def load_data_from_txt(data_path, split):
    txt_path = os.path.join(data_path, 'splits', f'flood_{split}_data.txt')
    data_files = []
    with open(txt_path, 'r') as f:
        for line in f:
            identifier = line.strip()
            if identifier:
                img_path = f"{identifier}_S2Hand.tif"
                mask_path = f"{identifier}_LabelHand.tif"
                data_files.append((identifier, img_path, mask_path))
    return data_files


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device('mps') if torch.backends.mps.is_available() else device
    logger.info(f'Using device: {device}')

    os.makedirs(args.output_path, exist_ok=True)

    if args.substract_pw:
        logger.info('Subtracting permanent water (JRC occurrence > 0) '
                    'from predicted and true flood.')

    data_files = load_data_from_txt(args.data_path, args.split)
    logger.info(f'Loaded {len(data_files)} samples from {args.split} split')

    model_names = ['unet', 'prithvi_unet', 'prithvi']

    # per_seed_results[model][seed] = result dict
    per_seed_results = {m: {} for m in model_names}

    for seed in seeds:
        models_paths = get_models_paths(seed)
        logger.info('=' * 60)
        logger.info(f'Evaluating seed {seed}')
        logger.info('=' * 60)

        models = {}
        for model_type in model_names:
            models[model_type] = load_model(
                model_type, models_paths[model_type], device, args.weights_path)

        confusion_matrices = {m: {'TP': 0, 'FP': 0, 'TN': 0, 'FN': 0} for m in model_names}
        per_image_metrics = {m: {
            'IOU_floods': [], 'IOU_non_floods': [], 'Avg_IOU': [],
            'ACC_floods': [], 'ACC_non_floods': [], 'Avg_ACC': []
        } for m in model_names}

        for identifier, filename, mask_filename in data_files:
            image = rasterio.open(os.path.join(args.data_path, 'data/S2L1CHand', filename)).read()
            mask = rasterio.open(os.path.join(args.data_path, 'data/LabelHand', mask_filename)).read()
            image = processTestIm(image, args.bands).to(device)

            window_size = (224, 224)
            stride = (128, 128)

            pw_mask = None
            if args.substract_pw:
                pw_mask = load_permanent_water_mask(args.data_path, identifier)
                if pw_mask.shape != mask.squeeze().shape:
                    raise ValueError(
                        f"Permanent water mask shape {pw_mask.shape} does not match "
                        f"label shape {mask.squeeze().shape} for {identifier}")

            predictions = {}
            eval_mask = mask

            for model_type, model in models.items():
                segmented_image = segment_image_with_sliding_window(
                    model, image, window_size, stride, device)
                pred = segmented_image.cpu().numpy()

                if pw_mask is not None:
                    pred, eval_mask = subtract_permanent_water(pred, mask, pw_mask)

                predictions[model_type] = pred

                cm = accumulate_confusion_matrix(predictions[model_type], eval_mask)
                confusion_matrices[model_type]['TP'] += cm['TP']
                confusion_matrices[model_type]['FP'] += cm['FP']
                confusion_matrices[model_type]['TN'] += cm['TN']
                confusion_matrices[model_type]['FN'] += cm['FN']

                img_metrics = calculate_metrics_from_confusion(cm)
                flood_union = cm['TP'] + cm['FP'] + cm['FN']
                for metric_name, value in img_metrics.items():
                    if metric_name == 'IOU_floods' and flood_union == 0:
                        continue
                    per_image_metrics[model_type][metric_name].append(value)

            # ---- Visualizations (only for the first seed, and never when
            #      --substract_pw is set) ----
            if seed == seeds[0] and not args.substract_pw:
                input_to_stored = enhance_input_for_visualization(image)

                band_mapping = {
                    1: 'Coastal Aerosol', 2: 'Blue', 3: 'Green', 4: 'Red',
                    5: 'Red Edge 1', 6: 'Red Edge 2', 7: 'Red Edge 3', 8: 'NIR',
                    9: 'Water Vapor', 10: 'SWIR-Cirrus', 11: 'SWIR1', 12: 'SWIR2'
                }
                bands_list = [band_mapping.get(i, f'Band {i}') for i in args.bands]
                bands_text = '\n'.join(bands_list)
                input_label = create_input_label(
                    f"RGB Input Image\n{bands_text}", input_to_stored.shape[1])
                input_with_label = stack_vertically([input_label, input_to_stored], gap_size=0)

                uprithvi_unet = get_2_models_visualization(
                    predictions['prithvi_unet'], predictions['unet'], eval_mask)
                uprithvi_prithvi = get_2_models_visualization(
                    predictions['prithvi_unet'], predictions['prithvi'], eval_mask)
                prithvi_unet = get_2_models_visualization(
                    predictions['prithvi'], predictions['unet'], eval_mask)

                legend1 = create_legend("Prithvi-UNet vs UNet", "Prithvi-UNet", "UNet")
                legend2 = create_legend("Prithvi-UNet vs Prithvi", "Prithvi-UNet", "Prithvi")
                legend3 = create_legend("Prithvi vs UNet", "Prithvi", "UNet")

                comp1 = stack_vertically([legend1, uprithvi_unet], gap_size=5)
                comp2 = stack_vertically([legend2, uprithvi_prithvi], gap_size=5)
                comp3 = stack_vertically([legend3, prithvi_unet], gap_size=5)

                final_image = add_blue_gap(
                    [input_with_label, comp1, comp2, comp3], gap_size=15)
                final_image = Image.fromarray(final_image)
                final_image.save(os.path.join(args.output_path, f'{filename}.png'))

        # ---- Aggregate this seed ----
        for model_type in model_names:
            metrics = calculate_metrics_from_confusion(confusion_matrices[model_type])
            std_metrics = {
                metric_name: float(np.std(values)) if len(values) > 0 else 0.0
                for metric_name, values in per_image_metrics[model_type].items()
            }

            logger.info(
                f"[seed {seed}] {model_type:15} - Mean mIoU: {metrics['Avg_IOU']:.4f} ± {std_metrics['Avg_IOU']:.4f} "
                f"(Flood: {metrics['IOU_floods']:.4f} ± {std_metrics['IOU_floods']:.4f}, "
                f"Non-flood: {metrics['IOU_non_floods']:.4f} ± {std_metrics['IOU_non_floods']:.4f})"
            )

            per_seed_results[model_type][seed] = {
                'test_metrics': {
                    'IOU_floods': metrics['IOU_floods'],
                    'IOU_non_floods': metrics['IOU_non_floods'],
                    'Avg_IOU': metrics['Avg_IOU'],
                    'ACC_floods': metrics['ACC_floods'],
                    'ACC_non_floods': metrics['ACC_non_floods'],
                    'Avg_ACC': metrics['Avg_ACC'],
                },
                'std_metrics': std_metrics,
                'confusion_matrix': {k: int(v) for k, v in confusion_matrices[model_type].items()},
                'checkpoint': models_paths[model_type],
                'config': format_config_from_path(models_paths[model_type]),
                'subtract_pw': bool(args.substract_pw),
            }

    # ---- Final summary across seeds ----
    logger.info('\n' + '=' * 60)
    logger.info('OVERALL RESULTS ACROSS SEEDS'
                + (' (permanent water subtracted)' if args.substract_pw else ''))
    logger.info('=' * 60)

    summary = {}
    for model_type in model_names:
        flood_ious = [per_seed_results[model_type][s]['test_metrics']['IOU_floods']
                      for s in seeds]
        miou_vals = [per_seed_results[model_type][s]['test_metrics']['Avg_IOU']
                     for s in seeds]
        summary[model_type] = {
            'seed_flood_iou': {str(s): per_seed_results[model_type][s]['test_metrics']['IOU_floods']
                               for s in seeds},
            'flood_iou_mean': float(np.mean(flood_ious)),
            'flood_iou_std': float(np.std(flood_ious)),
            'mIoU_mean': float(np.mean(miou_vals)),
            'mIoU_std': float(np.std(miou_vals)),
            'config': per_seed_results[model_type][seeds[0]]['config'],
        }
        logger.info(
            f"{model_type:15} - Flood IoU: {summary[model_type]['flood_iou_mean']:.4f} "
            f"± {summary[model_type]['flood_iou_std']:.4f} | "
            f"mIoU: {summary[model_type]['mIoU_mean']:.4f} "
            f"± {summary[model_type]['mIoU_std']:.4f}"
        )

    logger.info("=" * 60)

    # Save per-seed JSON
    json_output_path = os.path.join(args.output_path, 'metrics_results_per_seed.json')
    with open(json_output_path, 'w') as f:
        json.dump({
            'per_seed': {
                m: {str(s): per_seed_results[m][s] for s in seeds}
                for m in model_names
            },
            'summary': summary,
        }, f, indent=4)
    logger.info(f'Metrics saved to: {json_output_path}')

    # Build mean±std table (one row per model)
    region = 'Bolivia' if args.split == 'bolivia' else args.split.capitalize()
    header_title = f"{region}\nFlood IoU\n(PW subtracted)" if args.substract_pw else f"{region}\nFlood IoU"
    header, rows = build_results_table(per_seed_results, seeds, model_names, header_title)

    suffix = 'subtracted_pw' if args.substract_pw else 'no_pw'
    table_png = os.path.join(args.output_path, f'results_table_{suffix}.png')
    table_md = os.path.join(args.output_path, f'results_table_{suffix}.md')
    save_table_image(header, rows, table_png)
    save_table_markdown(header, rows, table_md)
    log_table(header, rows)
    logger.info(f'Table saved to: {table_png} and {table_md}')


if __name__ == '__main__':
    main()