"""Xuất dataset RGB (PNG), Depth 16-bit mm (PNG), Instance Mask (PNG), và JSON Ground Truth."""

import json
from pathlib import Path
from typing import Any, Dict


def save_frame_sample(
    output_dir: Path,
    frame_idx: int,
    metadata: Dict[str, Any],
) -> None:
    """Lưu thông số Ground Truth JSON cho một frame tổng hợp."""
    json_dir = output_dir / "annotations"
    json_dir.mkdir(parents=True, exist_ok=True)
    out_path = json_dir / f"{frame_idx:06d}.json"
    out_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
