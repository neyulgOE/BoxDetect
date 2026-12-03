"""Tính các chỉ số định lượng: MAE/RMSE (L, W, H), sai số tâm & góc 6DoF, mAP, Clearance Rate."""

import numpy as np


def compute_mae_rmse(pred_mm: np.ndarray, gt_mm: np.ndarray) -> tuple[float, float]:
    """Tính MAE và RMSE (mm) cho kích thước hộp."""
    err = pred_mm - gt_mm
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return mae, rmse
