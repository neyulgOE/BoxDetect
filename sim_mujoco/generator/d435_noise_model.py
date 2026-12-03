"""Mô hình nhiễu Depth đặc trưng của Intel RealSense D435if (baseline B = 50 mm)."""

import numpy as np


def apply_d435if_noise(
    depth_clean_m: np.ndarray,
    fx: float = 615.0,
    baseline_m: float = 0.050,
    sigma_d_px: float = 0.08,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Áp dụng 4 bước giả lập nhiễu Sim2Real lên ảnh Depth sạch từ MuJoCo."""
    if rng is None:
        rng = np.random.default_rng()

    # 1. Nhiễu lượng tử hóa theo Z^2: sigma_z = (Z^2 * sigma_d) / (f * B)
    valid = depth_clean_m > 0.05
    sigma_z = (depth_clean_m ** 2 * sigma_d_px) / (fx * baseline_m)
    noise = rng.normal(0.0, 1.0, size=depth_clean_m.shape).astype(np.float32) * sigma_z
    depth_noisy = np.where(valid, depth_clean_m + noise, 0.0).astype(np.float32)

    # 2. TODO: Vùng khuất Stereo (Occlusion Shadow) dịch theo trục baseline
    # 3. TODO: Lỗ hổng phản quang (Specular Depth Holes) tại vùng băng keo bóng
    # 4. TODO: Nhiễu rìa (Flying Pixels) tại đường biên gradient độ sâu lớn

    return np.clip(depth_noisy, 0.0, None)
