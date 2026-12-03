"""Procedural pallet packing algorithms (Zero-gap, Mixed-SKU, Unstructured)."""

from dataclasses import dataclass
from typing import List, Literal, Tuple


ScenarioType = Literal["homogeneous_zero_gap", "mixed_sku_layered", "unstructured_tilted"]


@dataclass
class BoxSpec:
    box_id: int
    length_m: float
    width_m: float
    height_m: float
    position_xyz: Tuple[float, float, float]
    quat_wxyz: Tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)


class PalletPacker:
    """Sinh cấu hình xếp hộp 3D trên pallet theo 3 kịch bản kho vận."""

    def __init__(self, pallet_size_xy: Tuple[float, float] = (1.2, 1.0), seed: int = 42):
        self.pallet_size_xy = pallet_size_xy
        self.seed = seed

    def generate_layout(self, scenario: ScenarioType, num_layers: int = 3) -> List[BoxSpec]:
        """Sinh danh sách hộp ban đầu (trước bước thả rơi vật lý MuJoCo)."""
        # TODO: Triển khai 3 kịch bản:
        # 1. Homogeneous Zero-gap (khe hở 0 - 2 mm)
        # 2. Mixed-SKU Layered (2D Guillotine / MaxRects bin packing)
        # 3. Unstructured / Tilted (xếp so le, xoay lệch góc)
        raise NotImplementedError(f"Scenario '{scenario}' not implemented yet.")
