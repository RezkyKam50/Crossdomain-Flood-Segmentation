import os
import argparse
import numpy as np
import rasterio
import matplotlib.pyplot as plt
from matplotlib import colors
from skimage import exposure

ROOT = 'datasets/WorldFloodsv2'
TEST_PATH_S2 = f'{ROOT}/train/S2/'
EXTENSION = '.tif'
OUTPUT_DIR = 'outputs'

TIMOR_LESTE_EVENTS = {
    "EMSR507_AOI01_DEL_PRODUCT": "Pleiades-1A-1B",
    "EMSR507_AOI02_DEL_PRODUCT": "PlanetScope",
    "EMSR507_AOI03_DEL_PRODUCT": "PlanetScope",
    "EMSR507_AOI05_DEL_PRODUCT": "Sentinel-2",
    "EMSR507_AOI07_GRA_PRODUCT": "PlanetScope"
}

# All images are 13-band Sentinel-2; use standard RGB bands
SENTINEL2_RGB_BANDS = [4, 3, 2]

# MNDWI = (Green - SWIR1) / (Green + SWIR1)
# 13-band order (1-based): B1, B2, B3, B4, B5, B6, B7, B8, B8A, B9, B10, B11, B12
SENTINEL2_GREEN_BAND = 3   # B3
SENTINEL2_SWIR1_BAND = 12  # B11

# Colormap settings for MNDWI display (index range is [-1, 1]; > 0 is typically water)
MNDWI_CMAP = 'RdYlBu'
MNDWI_VMIN, MNDWI_VMAX = -1.0, 1.0

# Per-event exposure boost (brightness multiplier) and gamma override.
# Applied after contrast stretching to brighten specific scenes.
EVENT_EXPOSURE = {
    "EMSR507_AOI05_DEL_PRODUCT": {"brightness": 5.0, "gamma": 1.0},
    "EMSR507_AOI03_DEL_PRODUCT": {"brightness": 1.2, "gamma": 1.0}
}
DEFAULT_EXPOSURE = {"brightness": 1.2, "gamma": 2.1}


def stretch_contrast(rgb, method='histogram', percentiles=(1, 99), gamma=1.2):
    rgb = np.clip(rgb, 0, 1)

    if method == 'percentile':
        p_low, p_high = np.percentile(rgb, percentiles, axis=(0, 1))
        stretched = np.zeros_like(rgb)
        for i in range(3):
            band = rgb[:, :, i]
            low, high = p_low[i], p_high[i]
            if high > low:
                band_stretched = np.clip((band - low) / (high - low), 0, 1)
                stretched[:, :, i] = band_stretched
            else:
                stretched[:, :, i] = band
        return stretched

    elif method == 'histogram':
        stretched = np.zeros_like(rgb)
        for i in range(3):
            band_uint8 = (rgb[:, :, i] * 255).astype(np.uint8)
            band_eq = exposure.equalize_hist(band_uint8)
            stretched[:, :, i] = band_eq
        return stretched

    elif method == 'gamma':
        return exposure.adjust_gamma(rgb, gamma=gamma)

    elif method == 'adaptive':
        stretched = np.zeros_like(rgb)
        for i in range(3):
            band_uint8 = (rgb[:, :, i] * 255).astype(np.uint8)
            band_adapteq = exposure.equalize_adapthist(band_uint8, clip_limit=0.03)
            stretched[:, :, i] = band_adapteq
        return stretched

    elif method == 'combined':
        rgb_percentile = stretch_contrast(rgb, method='percentile', percentiles=percentiles)
        rgb_gamma = exposure.adjust_gamma(rgb_percentile, gamma=gamma)
        return rgb_gamma

    else:
        return rgb


def load_and_enhance_rgb(img_path, enhance_method='combined', event_id=None):
    with rasterio.open(img_path) as src:
        img = src.read(SENTINEL2_RGB_BANDS)
        height, width = src.height, src.width

    rgb = np.transpose(img, (1, 2, 0)).astype(np.float32)
    rgb = np.nan_to_num(rgb, nan=0.0, posinf=0.0, neginf=0.0)

    p1, p99 = np.percentile(rgb, [1, 99])
    rgb = np.clip(rgb, p1, p99)

    rgb_min = rgb.min()
    rgb_max = rgb.max()
    if rgb_max > rgb_min:
        rgb = (rgb - rgb_min) / (rgb_max - rgb_min)

    # Resolve per-event exposure settings
    exp = EVENT_EXPOSURE.get(event_id, DEFAULT_EXPOSURE) if event_id else DEFAULT_EXPOSURE
    gamma = exp["gamma"]
    brightness = exp["brightness"]

    if enhance_method:
        # Use gamma override for 'combined' and 'gamma' methods
        if enhance_method in ('combined', 'gamma'):
            rgb = stretch_contrast(rgb, method=enhance_method, gamma=gamma)
        else:
            rgb = stretch_contrast(rgb, method=enhance_method)

    # Apply extra brightness boost for the targeted event
    if brightness != 1.0:
        rgb = np.clip(rgb * brightness, 0, 1)

    return rgb, height, width


def load_mndwi(img_path):
    """Compute the Modified Normalized Difference Water Index.

    MNDWI = (Green - SWIR1) / (Green + SWIR1), range [-1, 1].
    Water pixels are generally > 0. Pixels with no valid data are set to 0.
    """
    with rasterio.open(img_path) as src:
        green = src.read(SENTINEL2_GREEN_BAND).astype(np.float32)
        swir1 = src.read(SENTINEL2_SWIR1_BAND).astype(np.float32)
        height, width = src.height, src.width

    green = np.nan_to_num(green, nan=0.0, posinf=0.0, neginf=0.0)
    swir1 = np.nan_to_num(swir1, nan=0.0, posinf=0.0, neginf=0.0)

    denom = green + swir1
    mndwi = np.zeros_like(denom, dtype=np.float32)
    valid = denom != 0
    mndwi[valid] = (green[valid] - swir1[valid]) / denom[valid]
    mndwi = np.clip(mndwi, -1, 1)

    return mndwi, height, width


def load_image(img_path, enhance_method='combined', event_id=None, mndwi=False):
    """Load either the enhanced RGB image or the MNDWI water index image."""
    if mndwi:
        return load_mndwi(img_path)
    return load_and_enhance_rgb(img_path, enhance_method, event_id=event_id)


def imshow_kwargs(mndwi=False):
    if mndwi:
        return {'cmap': MNDWI_CMAP, 'vmin': MNDWI_VMIN, 'vmax': MNDWI_VMAX}
    return {}


def output_tag(enhance_method, mndwi=False):
    return 'mndwi' if mndwi else enhance_method


def save_individual_samples(enhance_method='combined', include_title=True, mndwi=False):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Saving individual samples to '{OUTPUT_DIR}' directory...")
    print("Mode: MNDWI" if mndwi else f"Enhancement method: {enhance_method}")

    for event_id in TIMOR_LESTE_EVENTS:
        img_path = f"{TEST_PATH_S2}{event_id}{EXTENSION}"

        img, height, width = load_image(img_path, enhance_method, event_id=event_id, mndwi=mndwi)

        if include_title:
            fig, ax = plt.subplots(figsize=(10, 10))
            ax.imshow(img, **imshow_kwargs(mndwi))
            ax.set_title(f"{event_id}    ( {height}x{width} )", fontsize=12, pad=10)

            if mndwi:
                water_frac = np.mean(img > 0)
                ax.set_xlabel(f"MNDWI mean: {np.mean(img):.3f} | Water (>0): {water_frac:.1%}",
                              fontsize=10)
            else:
                contrast = np.std(img)
                brightness = np.mean(img)
                ax.set_xlabel(f"Contrast: {contrast:.3f} | Brightness: {brightness:.3f}",
                              fontsize=10)
            ax.axis('off')
        else:
            fig = plt.figure(figsize=(10, 10))
            plt.imshow(img, **imshow_kwargs(mndwi))
            plt.axis('off')
            plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

        output_filename = f"{event_id}_Sentinel-2_{output_tag(enhance_method, mndwi)}.png"
        output_path = os.path.join(OUTPUT_DIR, output_filename)

        plt.savefig(output_path, dpi=150, bbox_inches='tight', pad_inches=0.1 if include_title else 0)
        plt.close()

        print(f"Saved: {output_filename} ({height}x{width})")

    print(f"All samples saved to '{OUTPUT_DIR}' directory")


def save_clean_samples(enhance_method='combined', mndwi=False):
    clean_dir = f"{OUTPUT_DIR}/clean"
    os.makedirs(clean_dir, exist_ok=True)

    print(f"Saving clean samples (no titles) to '{clean_dir}' directory...")
    print("Mode: MNDWI" if mndwi else f"Enhancement method: {enhance_method}")

    for event_id in TIMOR_LESTE_EVENTS:
        img_path = f"{TEST_PATH_S2}{event_id}{EXTENSION}"

        img, height, width = load_image(img_path, enhance_method, event_id=event_id, mndwi=mndwi)

        suffix = "_mndwi" if mndwi else ""
        output_filename = f"{event_id}_Sentinel-2{suffix}.png"
        output_path = os.path.join(clean_dir, output_filename)

        plt.imsave(output_path, img, dpi=150, **imshow_kwargs(mndwi))

        print(f"Saved: {output_filename} ({height}x{width})")


def plot_timor_leste_samples(enhance_method='combined', mndwi=False):
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, event_id in enumerate(TIMOR_LESTE_EVENTS):
        img_path = f"{TEST_PATH_S2}{event_id}{EXTENSION}"

        img, height, width = load_image(img_path, enhance_method, event_id=event_id, mndwi=mndwi)

        axes[idx].imshow(img, **imshow_kwargs(mndwi))
        axes[idx].set_title(f"{event_id}\nSentinel-2     {height}x{width}", fontsize=9)

        if mndwi:
            axes[idx].set_xlabel(f"MNDWI mean: {np.mean(img):.3f}\nWater (>0): {np.mean(img > 0):.1%}",
                                 fontsize=7)
        else:
            contrast = np.std(img)
            brightness = np.mean(img)
            axes[idx].set_xlabel(f"Contrast: {contrast:.3f}\nBrightness: {brightness:.3f}",
                                 fontsize=7)

        axes[idx].axis('off')

    axes[-1].axis('off')

    method_names = {
        'percentile': 'Percentile Stretching (2-98%)',
        'histogram': 'Histogram Equalization',
        'gamma': 'Gamma Correction (γ=1.2)',
        'adaptive': 'Adaptive Histogram Equalization',
        'combined': 'Combined (Percentile + Gamma)'
    }

    label = 'MNDWI (Water Index)' if mndwi else method_names[enhance_method]
    plt.suptitle(f"Timor-Leste Samples (Sentinel-2) with {label}",
                 fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(f'timor_leste_enhanced_{output_tag(enhance_method, mndwi)}.png',
                dpi=150, bbox_inches='tight')
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Process and save satellite imagery samples')

    parser.add_argument('--enhance-method', type=str, default='combined',
                        choices=['percentile', 'histogram', 'gamma', 'adaptive', 'combined'],
                        help='Enhancement method for contrast improvement')

    parser.add_argument('--mndwi', action='store_true', default=False,
                        help='Output the MNDWI water index image instead of RGB '
                             '(uses Green=B3 and SWIR1=B11; ignores --enhance-method)')

    parser.add_argument('--include-title', action='store_true', default=True,
                        help='Include title and metadata on individual samples')

    parser.add_argument('--no-title', dest='include_title', action='store_false',
                        help='Exclude title and metadata on individual samples')

    parser.add_argument('--skip-individual', action='store_true', default=False,
                        help='Skip saving individual samples')

    parser.add_argument('--skip-clean', action='store_true', default=False,
                        help='Skip saving clean samples')

    parser.add_argument('--plot-grid', action='store_true', default=False,
                        help='Create the original grid view')

    args = parser.parse_args()

    if not args.skip_individual:
        save_individual_samples(enhance_method=args.enhance_method,
                                include_title=args.include_title,
                                mndwi=args.mndwi)

    if not args.skip_clean:
        save_clean_samples(enhance_method=args.enhance_method, mndwi=args.mndwi)

    if args.plot_grid:
        plot_timor_leste_samples(enhance_method=args.enhance_method, mndwi=args.mndwi)


if __name__ == '__main__':
    main()