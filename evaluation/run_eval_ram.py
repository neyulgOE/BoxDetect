"""Đánh giá mô hình Geo3DCenterBoundaryNet ONNX trên 120 cảnh MuJoCo 3D trong RAM (0 MB đĩa)."""

import argparse
from pathlib import Path
import sys
import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from on_the_fly_3d_dataset import OnTheFlyMuJoCo3DDataset  # noqa: E402
from evaluate_metrics import compute_boundary_f1, compute_mask_iou_dice  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ONNX model on unseen RAM 3D scenes")
    parser.add_argument("--onnx", default="weights/geo3d_center_boundary.onnx")
    parser.add_argument("--lib", default="core_cpp/build/libdepallet_sim_gen.so")
    parser.add_argument("--samples", type=int, default=120)
    args = parser.parse_args()

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    ds = OnTheFlyMuJoCo3DDataset(
        lib_path=args.lib,
        split="val",
        samples_per_epoch=args.samples,
        apply_noise=True,
    )

    ious, dices, bf1s = [], [], []
    for i in range(len(ds)):
        x, y = ds[i]
        out = sess.run(["output"], {"input": x.unsqueeze(0).numpy()})[0][0]
        iou, dice = compute_mask_iou_dice(out[0] >= 0.5, y[0].numpy() >= 0.5)
        bf1 = compute_boundary_f1(out[1], y[1].numpy())
        ious.append(iou)
        dices.append(dice)
        bf1s.append(bf1)

    print(
        f"[Eval RAM {args.samples} scenes] "
        f"Top IoU={np.mean(ious):.4f} | Top Dice={np.mean(dices):.4f} | "
        f"Boundary F1={np.mean(bf1s):.4f}"
    )


if __name__ == "__main__":
    main()
