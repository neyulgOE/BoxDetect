"""Xuất Geo3DCenterBoundaryNet (.pt) sang chuẩn ONNX (opset 17) và kiểm tra sai số số học."""

import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from models.geo3d_net import Geo3DCenterBoundaryNet


class ExportWrapper(nn.Module):
    """Đóng gói sẵn sigmoid cho top_prob & boundary_prob để C++17 đọc thẳng xác suất [0, 1]."""

    def __init__(self, core: Geo3DCenterBoundaryNet):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.core(x, apply_sigmoid=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Geo3DCenterBoundaryNet to ONNX")
    parser.add_argument("--weights", type=str, required=True, help="Checkpoint .pt")
    parser.add_argument("--out", type=str, default="weights/geo3d_center_boundary.onnx")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=640)
    args = parser.parse_args()

    core = Geo3DCenterBoundaryNet(in_channels=6, base_ch=32)
    core.load_state_dict(torch.load(args.weights, map_location="cpu"))
    core.eval()

    wrapper = ExportWrapper(core).eval()
    dummy = torch.randn(1, 6, args.height, args.width)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        do_constant_folding=True,
    )

    try:
        import onnxruntime as ort
        with torch.no_grad():
            pt_out = wrapper(dummy).numpy()
        sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
        ort_out = sess.run(["output"], {"input": dummy.numpy()})[0]
        max_diff = float(np.max(np.abs(pt_out - ort_out)))
        print(f"[Export] Saved {out_path} | PyTorch vs ORT max_abs_diff = {max_diff:.2e}")
    except ImportError:
        print(f"[Export] Saved {out_path} (onnxruntime Python not installed for parity check).")


if __name__ == "__main__":
    main()
