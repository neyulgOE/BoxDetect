# Zero-Real-Data 3D Depalletizing & Box Dimensioning System (Sim2Real)

Hệ thống thị giác 3D định vị tư thế 6DoF, đo kích thước hộp ($L, W, H$) và lập kế hoạch bóc tách pallet tự động theo kiến trúc **Hybrid (Pure-PyTorch Center-Boundary Net + 3D Geometry Fusion & Fail-Safe Fallback)** trên nền tảng **C++17** — hoàn toàn không phụ thuộc YOLO/Ultralytics.

## Kiến trúc nổi bật

- **Hybrid Segmentation (`HybridSegmenter` trong C++17):**
  1. **Geometric Verification & Split:** Nhánh Hình học 3D (`GeometricSegmenter`) luôn chạy trên Depth + Surface Normal để loại bỏ ảo giác trên sàn và tự động cắt lỗi dính hộp khác tầng.
  2. **AI-Guided Coplanar Split:** Mạng `Center-Boundary Net` tự viết (6 kênh RGB + Normal $\rightarrow$ 4 kênh `top_prob`, `boundary_prob`, `offset_dx`, `offset_dy`) chẻ các mảng hộp đồng phẳng xếp khít $0 - 2\text{ mm}$.
  3. **Fail-Safe Fallback:** Khi gặp thùng lạ (OOD) AI bỏ sót hoặc khi tắt/thiếu file `.onnx`, hệ thống tự động cứu bằng nhánh Hình học 3D (`MaskSource::GEOMETRY_FALLBACK`).
- **Tầng 1 & Tầng 4 hoàn toàn bằng C++17 (`core_cpp/src/sim/`):** `depallet_datagen` và `depallet_sim_loop` dùng chung trực tiếp `NormalEstimator` và `DepalletPipeline` của lõi.
- **Tầng 2 gọn nhẹ thuần PyTorch (`training/`):** Không cần Ultralytics, không cần NMS hay proto-mask.

## Biên dịch & Kiểm thử nhanh (Linux / WSL2)

```bash
mkdir -p core_cpp/build && cd core_cpp/build
cmake .. -DENABLE_ONNXRUNTIME=OFF -DENABLE_MUJOCO=OFF -DENABLE_REALSENSE=OFF -DBUILD_TESTS=ON
cmake --build . -j$(nproc)
ctest --output-on-failure
```

## Huấn luyện & Xuất ONNX (Pure PyTorch)

```bash
pip install -r training/requirements.txt
python training/train.py --data dataset_mujoco --epochs 40 --out weights/center_boundary_rgbn.pt
python training/export_onnx.py --weights weights/center_boundary_rgbn.pt --out weights/center_boundary_rgbn.onnx
```
