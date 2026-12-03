# Zero-Real-Data 3D Depalletizing & Box Dimensioning System (Sim2Real)

Hệ thống thị giác 3D định vị tư thế 6DoF, đo kích thước hộp ($L, W, H$) và lập kế hoạch bóc tách pallet tự động theo phương pháp Sim2Real trên nền tảng C++17.

## Cấu trúc dự án

- `sim_mujoco/` — Tầng 1 & Tầng 4: Bộ sinh dữ liệu tổng hợp MuJoCo, giả lập nhiễu Intel RealSense D435if, và vòng lặp kiểm thử khép kín (UR10e).
- `training/` — Tầng 2: Tạo bản đồ Surface Normal, huấn luyện YOLO11-seg đa phương thức (RGB + Normal) với Boundary-Aware Loss, và xuất ONNX.
- `core_cpp/` — Tầng 3: Lõi xử lý hình học 3D C++17 (Surface Normal, ONNX Runtime, RANSAC Plane Fitting + Rotating Calipers OBB, Height Tracker, Depalletizing Planner, giao diện Qt5, và GoogleTest).
- `configs/` — Tham số nội tại camera, mặt phẳng sàn đã hiệu chuẩn, và cấu hình planner/RANSAC.
- `evaluation/` — Script tính MAE, RMSE, mAP, Clearance Rate và vẽ biểu đồ đánh giá.

## Biên dịch nhanh `core_cpp` (Linux / WSL2)

```bash
mkdir -p core_cpp/build && cd core_cpp/build
cmake .. \
  -DONNXRUNTIME_ROOT=/opt/onnxruntime \
  -DENABLE_REALSENSE=OFF \
  -DENABLE_GUI=OFF \
  -DBUILD_TESTS=ON
cmake --build . -j$(nproc)
ctest --output-on-failure
```

Nếu chưa cài đặt ONNX Runtime hoặc GoogleTest trên máy dev để kiểm tra nhanh phần lõi hình học:

```bash
cmake .. -DENABLE_ONNXRUNTIME=OFF -DBUILD_TESTS=OFF
cmake --build . -j$(nproc)
```
