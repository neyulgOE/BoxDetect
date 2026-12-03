# MuJoCo Simulation Assets

Toàn bộ bộ sinh dữ liệu (`depallet_datagen`) và vòng lặp kiểm thử khép kín (`depallet_sim_loop`) đã được triển khai bằng **C++17** trong `core_cpp/src/sim/` để dùng chung trực tiếp `NormalEstimator` và `DepalletPipeline` từ `depallet_core`.

## Thư mục `assets/`
Đặt các file tài sản bổ sung (tùy chọn) vào `sim_mujoco/assets/`:
- Model cánh tay robot UR10e (MJCF XML / meshes) nếu muốn render đầy đủ cánh tay trong chế độ closed-loop.
- Texture bìa carton / tem vận đơn tùy chỉnh (mặc định `PalletPacker::buildMjcfXml()` tự sinh procedural material và texture trực tiếp trong XML).
