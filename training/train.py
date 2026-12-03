"""Huấn luyện Geo3DCenterBoundaryNet On-The-Fly 100% trong RAM (0 MB ảnh lưu đĩa)."""

import argparse
from pathlib import Path
import time
import torch
from torch.utils.data import DataLoader

from models.geo3d_net import CenterBoundaryLoss, Geo3DCenterBoundaryNet
from on_the_fly_3d_dataset import OnTheFlyMuJoCo3DDataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Geo3DCenterBoundaryNet On-The-Fly in RAM")
    parser.add_argument("--lib", type=str, default="core_cpp/build/libdepallet_sim_gen.so")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--samples-per-epoch", type=int, default=1200)
    parser.add_argument("--val-samples", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ablation", type=str, default="full_6ch",
                        choices=["full_6ch", "xyz_normal", "depth_only"])
    parser.add_argument("--no-noise", action="store_true", help="Tắt nhiễu D435if (dùng cho Ablation)")
    parser.add_argument("--out", type=str, default="weights/geo3d_center_boundary.pt")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Device={device} | On-The-Fly MuJoCo 3D (0 MB disk) | ablation={args.ablation}")

    train_ds = OnTheFlyMuJoCo3DDataset(
        lib_path=args.lib,
        split="train",
        samples_per_epoch=args.samples_per_epoch,
        apply_noise=not args.no_noise,
        ablation_mode=args.ablation,
    )
    val_ds = OnTheFlyMuJoCo3DDataset(
        lib_path=args.lib,
        split="val",
        samples_per_epoch=args.val_samples,
        apply_noise=True,
        ablation_mode=args.ablation,
    )

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, pin_memory=True, drop_last=True,
        persistent_workers=(args.workers > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=max(1, args.workers // 2), pin_memory=True,
    )

    model = Geo3DCenterBoundaryNet(in_channels=6, base_ch=32).to(device)
    criterion = CenterBoundaryLoss(boundary_pos_weight=6.0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        tr_n = 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad()
            pred = model(x, apply_sigmoid=False)
            loss, _ = criterion(pred, y)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.detach()) * x.size(0)
            tr_n += x.size(0)
        tr_loss /= max(1, tr_n)
        scheduler.step()

        model.eval()
        val_loss = 0.0
        val_n = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                pred = model(x, apply_sigmoid=False)
                loss, _ = criterion(pred, y)
                val_loss += float(loss.detach()) * x.size(0)
                val_n += x.size(0)
        val_loss /= max(1, val_n)

        dt = time.time() - t0
        print(f"Epoch {epoch:03d}/{args.epochs} ({dt:.1f}s) | train_loss={tr_loss:.4f} | val_loss={val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), out_path)

    print(f"[Done] Saved best checkpoint to {out_path} (val_loss={best_val:.4f})")


if __name__ == "__main__":
    main()
