"""Pure PyTorch Geo3DCenterBoundaryNet (Zero-YOLO / Zero-RGB).

Input : [B, 6, H, W] -> 6 kênh Hình học 3D [X, Y, H_elev, nx, ny, dihedral_curvature]
Output: [B, 4, H, W] ->
    ch0: top_prob      [0, 1] (xác suất mặt trên của hộp)
    ch1: boundary_prob [0, 1] (xác suất đường khe hở / biên giữa 2 hộp)
    ch2: offset_dx     [-1,1] (vector X chuẩn hóa theo W trỏ về tâm hộp)
    ch3: offset_dy     [-1,1] (vector Y chuẩn hóa theo H trỏ về tâm hộp)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DSConvBlock(nn.Module):
    """Depthwise-Separable Convolution block gọn nhẹ cho suy luận CPU/Edge."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, kernel_size=3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Geo3DCenterBoundaryNet(nn.Module):
    """Encoder-Decoder FPN nhẹ (~1.1M tham số) học thuần Hình học 3D."""

    def __init__(self, in_channels: int = 6, base_ch: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(base_ch),
            nn.SiLU(inplace=True),
        )
        self.enc2 = nn.Sequential(
            DSConvBlock(base_ch, base_ch * 2, stride=2),
            DSConvBlock(base_ch * 2, base_ch * 2, stride=1),
        )
        self.enc3 = nn.Sequential(
            DSConvBlock(base_ch * 2, base_ch * 4, stride=2),
            DSConvBlock(base_ch * 4, base_ch * 4, stride=1),
        )
        self.enc4 = nn.Sequential(
            DSConvBlock(base_ch * 4, base_ch * 6, stride=2),
            DSConvBlock(base_ch * 6, base_ch * 6, stride=1),
        )

        self.lat4 = nn.Conv2d(base_ch * 6, base_ch * 2, kernel_size=1)
        self.lat3 = nn.Conv2d(base_ch * 4, base_ch * 2, kernel_size=1)
        self.lat2 = nn.Conv2d(base_ch * 2, base_ch * 2, kernel_size=1)
        self.lat1 = nn.Conv2d(base_ch, base_ch, kernel_size=1)

        self.smooth3 = DSConvBlock(base_ch * 2, base_ch * 2)
        self.smooth2 = DSConvBlock(base_ch * 2, base_ch * 2)
        self.smooth1 = DSConvBlock(base_ch * 2 + base_ch, base_ch * 2)

        self.head_seg = nn.Sequential(
            DSConvBlock(base_ch * 2, base_ch),
            nn.Conv2d(base_ch, 2, kernel_size=1),
        )
        self.head_offset = nn.Sequential(
            DSConvBlock(base_ch * 2, base_ch),
            nn.Conv2d(base_ch, 2, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, apply_sigmoid: bool = False) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        c1 = self.stem(x)
        c2 = self.enc2(c1)
        c3 = self.enc3(c2)
        c4 = self.enc4(c3)

        p4 = self.lat4(c4)
        p3 = self.smooth3(
            self.lat3(c3) + F.interpolate(p4, size=c3.shape[2:], mode="bilinear", align_corners=False)
        )
        p2 = self.smooth2(
            self.lat2(c2) + F.interpolate(p3, size=c2.shape[2:], mode="bilinear", align_corners=False)
        )
        p1 = self.smooth1(
            torch.cat(
                [self.lat1(c1), F.interpolate(p2, size=c1.shape[2:], mode="bilinear", align_corners=False)],
                dim=1,
            )
        )

        seg = F.interpolate(self.head_seg(p1), size=(h, w), mode="bilinear", align_corners=False)
        off = torch.tanh(
            F.interpolate(self.head_offset(p1), size=(h, w), mode="bilinear", align_corners=False)
        )

        if apply_sigmoid:
            seg = torch.sigmoid(seg)
        return torch.cat([seg, off], dim=1)


class CenterBoundaryLoss(nn.Module):
    """Boundary-Aware Multi-Task Loss: BCE+Dice (top), Weighted BCE (boundary), SmoothL1 (offset)."""

    def __init__(self, boundary_pos_weight: float = 6.0):
        super().__init__()
        self.register_buffer("bnd_pos_weight", torch.tensor([boundary_pos_weight]))

    def forward(self, pred_logits: torch.Tensor, target: torch.Tensor):
        top_logit = pred_logits[:, 0:1]
        bnd_logit = pred_logits[:, 1:2]
        off_pred = pred_logits[:, 2:4]

        top_gt = target[:, 0:1]
        bnd_gt = target[:, 1:2]
        off_gt = target[:, 2:4]

        loss_top_bce = F.binary_cross_entropy_with_logits(top_logit, top_gt)
        top_prob = torch.sigmoid(top_logit)
        inter = (top_prob * top_gt).sum(dim=(2, 3))
        dice = (2.0 * inter + 1.0) / (top_prob.sum(dim=(2, 3)) + top_gt.sum(dim=(2, 3)) + 1.0)
        loss_top_dice = (1.0 - dice).mean()

        loss_bnd = F.binary_cross_entropy_with_logits(
            bnd_logit, bnd_gt, pos_weight=self.bnd_pos_weight
        )

        fg_count = top_gt.sum().clamp(min=1.0)
        loss_off = (F.smooth_l1_loss(off_pred, off_gt, reduction="none") * top_gt).sum() / (2.0 * fg_count)

        total = loss_top_bce + loss_top_dice + 2.0 * loss_bnd + 3.0 * loss_off
        return total, {
            "top": float((loss_top_bce + loss_top_dice).detach()),
            "bnd": float(loss_bnd.detach()),
            "off": float(loss_off.detach()),
        }
