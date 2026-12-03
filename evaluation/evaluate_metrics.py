"""Tính các chỉ số định lượng: IoU, Dice, Boundary F1-Score, MAE/RMSE (L, W, H), Clearance Rate."""

import numpy as np


def compute_mae_rmse(pred_mm: np.ndarray, gt_mm: np.ndarray) -> tuple[float, float]:
    """Tính MAE và RMSE (mm) cho kích thước hộp."""
    err = pred_mm - gt_mm
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return mae, rmse


def compute_mask_iou_dice(pred_bin: np.ndarray, gt_bin: np.ndarray) -> tuple[float, float]:
    """Tính IoU và Dice cho mặt nạ nhị phân."""
    p = pred_bin > 0
    g = gt_bin > 0
    inter = float(np.logical_and(p, g).sum())
    union = float(np.logical_or(p, g).sum())
    iou = inter / max(1.0, union)
    dice = (2.0 * inter) / max(1.0, float(p.sum() + g.sum()))
    return iou, dice


def compute_boundary_f1(pred_bnd: np.ndarray, gt_bnd: np.ndarray) -> float:
    """Tính Boundary F1-Score với dung sai 2 pixel (giãn nở nhẹ GT/Pred)."""
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    p = (pred_bnd > 0.45).astype(np.uint8)
    g = (gt_bnd > 0.5).astype(np.uint8)
    if g.sum() == 0 and p.sum() == 0:
        return 1.0
    if g.sum() == 0 or p.sum() == 0:
        return 0.0
    g_dil = cv2.dilate(g, k)
    p_dil = cv2.dilate(p, k)
    prec = float(np.logical_and(p > 0, g_dil > 0).sum()) / max(1.0, float(p.sum()))
    rec = float(np.logical_and(g > 0, p_dil > 0).sum()) / max(1.0, float(g.sum()))
    if prec + rec == 0.0:
        return 0.0
    return (2.0 * prec * rec) / (prec + rec)
