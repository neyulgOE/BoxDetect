"""On-The-Fly 3D MuJoCo Dataset trong RAM (0 MB lưu đĩa) thông qua libdepallet_sim_gen.so."""

import ctypes
from pathlib import Path
from typing import Tuple
import numpy as np
import torch
from torch.utils.data import Dataset


class OnTheFlyMuJoCo3DDataset(Dataset):
    """Sinh cảnh vật lý 3D MuJoCo + nhiễu D435if trực tiếp trong RAM cho mỗi mẫu."""

    def __init__(
        self,
        lib_path: str = "core_cpp/build/libdepallet_sim_gen.so",
        split: str = "train",
        samples_per_epoch: int = 1600,
        img_size: Tuple[int, int] = (480, 640),
        apply_noise: bool = True,
        ablation_mode: str = "full_6ch",
    ):
        self.lib_path = str(Path(lib_path).resolve())
        self.split = split
        self.samples_per_epoch = int(samples_per_epoch)
        self.img_h, self.img_w = img_size
        self.apply_noise = 1 if apply_noise else 0
        self.ablation_mode = ablation_mode
        self._lib = None

    def _get_lib(self):
        if self._lib is None:
            lib = ctypes.CDLL(self.lib_path)
            lib.generate_mujoco_3d_sample.argtypes = [
                ctypes.c_uint32,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_float),
                ctypes.POINTER(ctypes.c_float),
            ]
            lib.generate_mujoco_3d_sample.restype = ctypes.c_int
            self._lib = lib
        return self._lib

    def __len__(self) -> int:
        return self.samples_per_epoch

    def __getitem__(self, idx: int):
        lib = self._get_lib()
        if self.split == "train":
            seed = int(np.random.SeedSequence().entropy & 0x7FFFFFFF) ^ (idx * 7919 + 17)
            seed = int(seed & 0x7FFFFFFF)
        else:
            seed = 2026000 + int(idx)

        x_np = np.empty((6, self.img_h, self.img_w), dtype=np.float32)
        y_np = np.empty((4, self.img_h, self.img_w), dtype=np.float32)

        rc = lib.generate_mujoco_3d_sample(
            ctypes.c_uint32(seed),
            ctypes.c_int(self.img_w),
            ctypes.c_int(self.img_h),
            ctypes.c_int(self.apply_noise),
            x_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y_np.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"generate_mujoco_3d_sample failed with code {rc} (seed={seed})")

        if self.ablation_mode == "depth_only":
            # Chỉ giữ kênh độ cao H_elev (ch2), đặt các kênh còn lại = 0
            mask_x = np.zeros_like(x_np)
            mask_x[2] = x_np[2]
            x_np = mask_x
        elif self.ablation_mode == "xyz_normal":
            # Bỏ kênh Dihedral Curvature (ch5)
            x_np[5] = 0.0

        return torch.from_numpy(x_np), torch.from_numpy(y_np)
