"""Huấn luyện YOLO11-seg 6 kênh (RGB + Surface Normal) với Boundary-Aware Loss."""

import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 6-channel YOLO11-seg")
    parser.add_argument("--config", default="training/models/yolo11_rgbn.yaml")
    parser.add_argument("--epochs", type=int, default=100)
    args = parser.parse_args()
    print(f"[Train] Config={args.config}, Epochs={args.epochs} (stub).")


if __name__ == "__main__":
    main()
