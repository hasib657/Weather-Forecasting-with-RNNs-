from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Tuple, Dict

import cv2
import numpy as np


def imread_or_fail(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def ensure_odd(n: int) -> int:
    """Ensure kernel sizes are odd and >= 3."""
    if n < 3:
        return 3
    return n if n % 2 == 1 else n + 1


def save_image(out_dir: Path, name: str, img: np.ndarray) -> None:
    out_path = out_dir / name
    ok = cv2.imwrite(str(out_path), img)
    if not ok:
        raise RuntimeError(f"Failed to write image: {out_path}")


def binarize_global(gray_or_blur: np.ndarray, manual_th: int) -> np.ndarray:
    _, b = cv2.threshold(gray_or_blur, manual_th, 255, cv2.THRESH_BINARY)
    return b


def binarize_otsu(gray_or_blur: np.ndarray) -> Tuple[float, np.ndarray]:
    t, b = cv2.threshold(gray_or_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t), b


def binarize_adaptive(
    gray: np.ndarray,
    block_size: int,
    C: int,
    method: str = "gaussian",
) -> np.ndarray:
    block_size = ensure_odd(block_size)
    if method.lower() == "mean":
        am = cv2.ADAPTIVE_THRESH_MEAN_C
    elif method.lower() == "gaussian":
        am = cv2.ADAPTIVE_THRESH_GAUSSIAN_C
    else:
        raise ValueError("method must be 'mean' or 'gaussian'")

    b = cv2.adaptiveThreshold(
        gray,
        255,
        am,
        cv2.THRESH_BINARY,
        block_size,
        C,
    )
    return b


def morph_cleanup(
    binary: np.ndarray,
    kernel_size: int,
    open_iter: int,
    close_iter: int,
) -> Dict[str, np.ndarray]:
    """
    Apply opening then closing.
    Returns intermediates for saving.
    """
    kernel_size = max(1, kernel_size)
    kernel = np.ones((kernel_size, kernel_size), np.uint8)

    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=open_iter)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=close_iter)

    return {"opened": opened, "closed": closed}


def foreground_ratio(binary: np.ndarray) -> float:
    """Simple metric: fraction of foreground pixels (255) in the mask."""
    return float(np.count_nonzero(binary == 255)) / float(binary.size)


def to_binary_mask(img: np.ndarray) -> np.ndarray:
    """
    Convert any mask-like image to {0,255} binary.
    If it's RGB, convert to grayscale then threshold.
    """
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, b = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return b


def iou_and_dice(pred: np.ndarray, gt: np.ndarray) -> Tuple[float, float]:
    """
    Compute IoU and Dice for binary masks (0/255).
    """
    pred = (pred == 255)
    gt = (gt == 255)

    inter = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()

    iou = float(inter) / float(union) if union > 0 else 0.0
    dice = float(2 * inter) / float(pred.sum() + gt.sum()) if (pred.sum() + gt.sum()) > 0 else 0.0
    return iou, dice


def main() -> None:
    ap = argparse.ArgumentParser(description="Threshold-based image segmentation project")
    ap.add_argument("--image", required=True, help="Path to input image (e.g., input.jpg)")
    ap.add_argument("--out", default="outputs", help="Output directory")

    # Preprocessing
    ap.add_argument("--no-blur", action="store_true", help="Disable Gaussian blur prefiltering")
    ap.add_argument("--blur-ksize", type=int, default=5, help="Gaussian blur kernel size (odd int)")
    ap.add_argument("--blur-sigma", type=float, default=0.0, help="Gaussian blur sigma (0=auto)")

    # Thresholding params
    ap.add_argument("--manual-th", type=int, default=127, help="Manual global threshold value [0..255]")
    ap.add_argument("--adaptive-block", type=int, default=21, help="Adaptive threshold block size (odd int)")
    ap.add_argument("--adaptive-C", type=int, default=5, help="Adaptive threshold constant C")

    # Morphology params
    ap.add_argument("--morph-k", type=int, default=3, help="Morphology kernel size")
    ap.add_argument("--open-iter", type=int, default=1, help="Opening iterations")
    ap.add_argument("--close-iter", type=int, default=1, help="Closing iterations")

    # Optional evaluation
    ap.add_argument("--gt-mask", default=None, help="Optional ground-truth mask path for IoU/Dice")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Load + grayscale
    img = imread_or_fail(args.image)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    save_image(out_dir, "01_gray.png", gray)

    # 2) Optional blur
    blur = gray
    if not args.no_blur:
        k = ensure_odd(args.blur_ksize)
        blur = cv2.GaussianBlur(gray, (k, k), args.blur_sigma)
        save_image(out_dir, "02_blur.png", blur)

    # 3a) Global threshold (manual)
    global_bin = binarize_global(blur, int(args.manual_th))
    save_image(out_dir, "03_global_manual.png", global_bin)

    # 3b) Otsu threshold
    otsu_t, otsu_bin = binarize_otsu(blur)
    save_image(out_dir, "04_otsu.png", otsu_bin)

    # 3c) Adaptive thresholding (Mean + Gaussian)
    adaptive_mean = binarize_adaptive(gray, args.adaptive_block, args.adaptive_C, method="mean")
    save_image(out_dir, "05_adaptive_mean.png", adaptive_mean)

    adaptive_gauss = binarize_adaptive(gray, args.adaptive_block, args.adaptive_C, method="gaussian")
    save_image(out_dir, "06_adaptive_gaussian.png", adaptive_gauss)

    # 4) Morphology cleanup on Otsu (you can choose which mask to clean)
    morph = morph_cleanup(otsu_bin, args.morph_k, args.open_iter, args.close_iter)
    save_image(out_dir, "07_otsu_opened.png", morph["opened"])
    save_image(out_dir, "08_otsu_opened_closed.png", morph["closed"])

    # 5) Simple report
    report_lines = []
    report_lines.append("Threshold-based Image Segmentation Report")
    report_lines.append(f"Input: {args.image}")
    report_lines.append(f"Otsu selected threshold: {otsu_t:.2f}")
    report_lines.append("")
    report_lines.append("Foreground pixel ratios:")
    report_lines.append(f"  Global manual: {foreground_ratio(global_bin):.4f}")
    report_lines.append(f"  Otsu:          {foreground_ratio(otsu_bin):.4f}")
    report_lines.append(f"  Adaptive mean: {foreground_ratio(adaptive_mean):.4f}")
    report_lines.append(f"  Adaptive gauss:{foreground_ratio(adaptive_gauss):.4f}")
    report_lines.append(f"  Otsu cleaned:  {foreground_ratio(morph['closed']):.4f}")

    # Optional evaluation if GT mask is available
    if args.gt_mask:
        gt_raw = cv2.imread(args.gt_mask, cv2.IMREAD_UNCHANGED)
        if gt_raw is None:
            raise FileNotFoundError(f"Cannot read ground-truth mask: {args.gt_mask}")
        gt = to_binary_mask(gt_raw)

        iou_g, dice_g = iou_and_dice(global_bin, gt)
        iou_o, dice_o = iou_and_dice(otsu_bin, gt)
        iou_am, dice_am = iou_and_dice(adaptive_mean, gt)
        iou_ag, dice_ag = iou_and_dice(adaptive_gauss, gt)
        iou_c, dice_c = iou_and_dice(morph["closed"], gt)

        report_lines.append("")
        report_lines.append("Evaluation vs Ground Truth (IoU / Dice):")
        report_lines.append(f"  Global manual: {iou_g:.4f} / {dice_g:.4f}")
        report_lines.append(f"  Otsu:          {iou_o:.4f} / {dice_o:.4f}")
        report_lines.append(f"  Adaptive mean: {iou_am:.4f} / {dice_am:.4f}")
        report_lines.append(f"  Adaptive gauss:{iou_ag:.4f} / {dice_ag:.4f}")
        report_lines.append(f"  Otsu cleaned:  {iou_c:.4f} / {dice_c:.4f}")

        # Save GT as standardized binary for reference
        save_image(out_dir, "00_ground_truth_binary.png", gt)

    report_path = out_dir / "report.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print(f"Done. Outputs saved to: {out_dir.resolve()}")
    print(f"Report saved to: {report_path.resolve()}")


if __name__ == "__main__":
    main()