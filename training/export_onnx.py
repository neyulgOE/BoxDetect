"""Xuất mô hình YOLO11-seg 6 kênh sang chuẩn ONNX (opset 17) cho ONNX Runtime C++."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLO11-seg to ONNX opset 17")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", default="weights/yolo11s_seg_rgbn.onnx")
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()
    print(f"[Export] {args.weights} -> {args.output} (opset {args.opset}) (stub).")


if __name__ == "__main__":
    main()
