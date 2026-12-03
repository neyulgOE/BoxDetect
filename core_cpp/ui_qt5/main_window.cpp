#include "main_window.hpp"
#include "depallet/geo_feature_extractor.hpp"

#ifdef WITH_MUJOCO
#include "depallet/sim/analytical_projector.hpp"
#include "depallet/sim/d435_noise_model.hpp"
#include "depallet/sim/mujoco_physics_env.hpp"
#include "depallet/sim/pallet_packer.hpp"
#endif

#include <QFileDialog>
#include <QGroupBox>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QMouseEvent>
#include <QSplitter>
#include <QStatusBar>
#include <QVBoxLayout>
#include <QWheelEvent>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace {

cv::Scalar colorForSource(depallet::MaskSource src) {
    switch (src) {
        case depallet::MaskSource::AI_FUSED:          return cv::Scalar(80, 210, 90);
        case depallet::MaskSource::AI_COPLANAR_SPLIT: return cv::Scalar(245, 155, 45);
        case depallet::MaskSource::GEOMETRY_FALLBACK: return cv::Scalar(40, 190, 250);
    }
    return cv::Scalar(200, 200, 200);
}

const char* labelForSource(depallet::MaskSource src) {
    switch (src) {
        case depallet::MaskSource::AI_FUSED:          return "AI+GEO";
        case depallet::MaskSource::AI_COPLANAR_SPLIT: return "SPLIT";
        case depallet::MaskSource::GEOMETRY_FALLBACK: return "FALLBACK";
    }
    return "UNK";
}

} // namespace

PointCloudGLWidget::PointCloudGLWidget(QWidget* parent) : QOpenGLWidget(parent) {
    setMinimumSize(460, 420);
}

void PointCloudGLWidget::resetCamera() {
    yaw_deg_ = 22.0f;
    pitch_deg_ = -32.0f;
    dist_m_ = 1.45f;
    pan_x_ = 0.0f;
    pan_y_ = 0.0f;
    update();
}

void PointCloudGLWidget::updateScene(const depallet::RGBDFrame& frame,
                                     const depallet::PipelineOutput& out) {
    points_.clear();
    boxes_ = out.boxes;
    plan_ = out.plan;

    if (!frame.depth.empty()) {
        cv::Mat depth_m;
        if (frame.depth.type() == CV_32FC1) depth_m = frame.depth;
        else frame.depth.convertTo(depth_m, CV_32FC1, frame.intrinsics.depth_scale);

        const auto& intr = frame.intrinsics;
        const bool has_rgb = !frame.rgb.empty() && frame.rgb.size() == depth_m.size();
        for (int v = 0; v < depth_m.rows; v += 2) {
            const float* zp = depth_m.ptr<float>(v);
            const cv::Vec3b* rp = has_rgb ? frame.rgb.ptr<cv::Vec3b>(v) : nullptr;
            for (int u = 0; u < depth_m.cols; u += 2) {
                const float z = zp[u];
                if (z < 0.15f || z > 2.8f || !std::isfinite(z)) continue;
                ColoredPoint pt;
                pt.x = (static_cast<float>(u) - intr.cx) * z / intr.fx;
                pt.y = -(static_cast<float>(v) - intr.cy) * z / intr.fy;
                pt.z = -z;
                if (rp) {
                    pt.r = rp[u][2] / 255.0f;
                    pt.g = rp[u][1] / 255.0f;
                    pt.b = rp[u][0] / 255.0f;
                } else {
                    const float t = std::clamp((1.45f - z) / 0.70f, 0.0f, 1.0f);
                    pt.r = 0.18f + 0.75f * t;
                    pt.g = 0.45f + 0.45f * (1.0f - std::abs(t - 0.5f) * 2.0f);
                    pt.b = 0.90f - 0.65f * t;
                }
                points_.push_back(pt);
            }
        }
    }
    update();
}

void PointCloudGLWidget::initializeGL() {
    initializeOpenGLFunctions();
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    glClearColor(0.07f, 0.08f, 0.11f, 1.0f);
}

void PointCloudGLWidget::resizeGL(int w, int h) {
    glViewport(0, 0, w, std::max(1, h));
}

void PointCloudGLWidget::drawGrid() {
    glLineWidth(1.0f);
    glColor4f(0.25f, 0.30f, 0.38f, 0.45f);
    glBegin(GL_LINES);
    const float y_floor = -0.35f;
    const float z_center = -1.15f;
    for (int i = -6; i <= 6; ++i) {
        const float k = i * 0.15f;
        glVertex3f(k, y_floor, z_center - 0.9f);
        glVertex3f(k, y_floor, z_center + 0.9f);
        glVertex3f(-0.9f, y_floor, z_center + k);
        glVertex3f(0.9f, y_floor, z_center + k);
    }
    glEnd();
}

void PointCloudGLWidget::drawSuctionCylinder(const Eigen::Vector3f& gp,
                                             const Eigen::Vector3f& ax,
                                             float radius,
                                             float height,
                                             bool safe) {
    const Eigen::Vector3f n = ax.normalized();
    const Eigen::Vector3f ref = (std::abs(n.x()) < 0.9f) ? Eigen::Vector3f::UnitX() : Eigen::Vector3f::UnitY();
    const Eigen::Vector3f u = (ref - ref.dot(n) * n).normalized();
    const Eigen::Vector3f v = n.cross(u).normalized();

    if (safe) glColor4f(0.15f, 0.95f, 0.45f, 0.85f);
    else glColor4f(0.95f, 0.25f, 0.25f, 0.90f);

    const int segs = 18;
    const Eigen::Vector3f top = gp + height * n;
    glLineWidth(1.6f);
    glBegin(GL_LINE_LOOP);
    for (int i = 0; i < segs; ++i) {
        const float ang = 2.0f * 3.14159265f * i / segs;
        const Eigen::Vector3f p = gp + radius * (std::cos(ang) * u + std::sin(ang) * v);
        glVertex3f(p.x(), p.y(), p.z());
    }
    glEnd();
    glBegin(GL_LINE_LOOP);
    for (int i = 0; i < segs; ++i) {
        const float ang = 2.0f * 3.14159265f * i / segs;
        const Eigen::Vector3f p = top + radius * (std::cos(ang) * u + std::sin(ang) * v);
        glVertex3f(p.x(), p.y(), p.z());
    }
    glEnd();
    glBegin(GL_LINES);
    for (int i = 0; i < segs; i += 3) {
        const float ang = 2.0f * 3.14159265f * i / segs;
        const Eigen::Vector3f off = radius * (std::cos(ang) * u + std::sin(ang) * v);
        const Eigen::Vector3f p0 = gp + off;
        const Eigen::Vector3f p1 = top + off;
        glVertex3f(p0.x(), p0.y(), p0.z());
        glVertex3f(p1.x(), p1.y(), p1.z());
    }
    glEnd();
}

void PointCloudGLWidget::paintGL() {
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glMatrixMode(GL_PROJECTION);
    glLoadIdentity();
    const float aspect = static_cast<float>(width()) / std::max(1, height());
    const float near_p = 0.05f, far_p = 10.0f;
    const float top = near_p * std::tan(45.0f * 3.14159265f / 360.0f);
    const float right = top * aspect;
    glFrustum(-right, right, -top, top, near_p, far_p);

    glMatrixMode(GL_MODELVIEW);
    glLoadIdentity();
    glTranslatef(pan_x_, pan_y_, -dist_m_);
    glRotatef(pitch_deg_, 1.0f, 0.0f, 0.0f);
    glRotatef(yaw_deg_, 0.0f, 1.0f, 0.0f);
    glTranslatef(0.0f, 0.0f, 1.05f);

    drawGrid();

    // 1. Đám mây điểm 3D
    glPointSize(2.0f);
    glBegin(GL_POINTS);
    for (const auto& p : points_) {
        glColor3f(p.r, p.g, p.b);
        glVertex3f(p.x, p.y, p.z);
    }
    glEnd();

    // 2. Khung hộp 3D OBB đầy đủ (mặt trên + đùn xuống theo chiều cao H)
    glLineWidth(2.0f);
    for (const auto& b : boxes_) {
        if (b.top_corners_3d.size() < 4) continue;
        if (b.source == depallet::MaskSource::AI_FUSED) glColor3f(0.25f, 0.90f, 0.40f);
        else if (b.source == depallet::MaskSource::AI_COPLANAR_SPLIT) glColor3f(0.25f, 0.65f, 1.0f);
        else glColor3f(1.0f, 0.78f, 0.15f);

        const float h = std::max(0.03f, b.height_m);
        const Eigen::Vector3f down_cv = b.top_plane.normal.normalized() * (-h);

        glBegin(GL_LINE_LOOP);
        for (const auto& c : b.top_corners_3d) glVertex3f(c.x(), -c.y(), -c.z());
        glEnd();

        glBegin(GL_LINE_LOOP);
        for (const auto& c : b.top_corners_3d) {
            const Eigen::Vector3f cb = c + down_cv;
            glVertex3f(cb.x(), -cb.y(), -cb.z());
        }
        glEnd();

        glBegin(GL_LINES);
        for (const auto& c : b.top_corners_3d) {
            const Eigen::Vector3f cb = c + down_cv;
            glVertex3f(c.x(), -c.y(), -c.z());
            glVertex3f(cb.x(), -cb.y(), -cb.z());
        }
        glEnd();
    }

    // 3. Hệ trục 6DoF & Hình trụ an toàn giác hút
    for (const auto& t : plan_) {
        const Eigen::Vector3f gp(t.grasp_point.x(), -t.grasp_point.y(), -t.grasp_point.z());
        const Eigen::Vector3f ax(t.approach_normal.x(), -t.approach_normal.y(), -t.approach_normal.z());
        drawSuctionCylinder(gp, ax, 0.035f, 0.12f, t.is_collision_free);

        const Eigen::Matrix3f R = t.tool_orientation.toRotationMatrix();
        const float axis_len = 0.06f;
        glLineWidth(2.5f);
        glBegin(GL_LINES);
        // X (Red), Y (Green), Z (Blue)
        glColor3f(1.0f, 0.25f, 0.25f);
        glVertex3f(gp.x(), gp.y(), gp.z());
        glVertex3f(gp.x() + axis_len * R(0, 0), gp.y() - axis_len * R(1, 0), gp.z() - axis_len * R(2, 0));
        glColor3f(0.25f, 1.0f, 0.35f);
        glVertex3f(gp.x(), gp.y(), gp.z());
        glVertex3f(gp.x() + axis_len * R(0, 1), gp.y() - axis_len * R(1, 1), gp.z() - axis_len * R(2, 1));
        glColor3f(0.30f, 0.65f, 1.0f);
        glVertex3f(gp.x(), gp.y(), gp.z());
        glVertex3f(gp.x() + axis_len * R(0, 2), gp.y() - axis_len * R(1, 2), gp.z() - axis_len * R(2, 2));
        glEnd();
    }
}

void PointCloudGLWidget::mousePressEvent(QMouseEvent* event) {
    last_mouse_ = event->pos();
    drag_btn_ = event->button();
}

void PointCloudGLWidget::mouseMoveEvent(QMouseEvent* event) {
    const QPoint delta = event->pos() - last_mouse_;
    last_mouse_ = event->pos();
    if (drag_btn_ == Qt::RightButton) {
        pan_x_ += delta.x() * 0.002f;
        pan_y_ -= delta.y() * 0.002f;
    } else {
        yaw_deg_ += delta.x() * 0.45f;
        pitch_deg_ = std::clamp(pitch_deg_ + delta.y() * 0.45f, -89.0f, 89.0f);
    }
    update();
}

void PointCloudGLWidget::wheelEvent(QWheelEvent* event) {
    dist_m_ = std::clamp(dist_m_ - event->angleDelta().y() * 0.001f, 0.3f, 5.0f);
    update();
}

// -----------------------------------------------------------------------------

MainWindow::MainWindow(const std::string& config_path, QWidget* parent)
    : QMainWindow(parent), config_path_(config_path) {
    setWindowTitle("BoXDetect Studio — 3D Hybrid Depalletizing & Box Dimensioning");
    resize(1480, 860);
    applyDarkTheme();

    pipeline_ = std::make_unique<depallet::DepalletPipeline>(config_path_);

    auto* central = new QWidget(this);
    auto* main_layout = new QHBoxLayout(central);
    main_layout->setContentsMargins(10, 10, 10, 10);
    main_layout->setSpacing(10);

    // ---------------- Left Sidebar (Controls + Pick Queue) ----------------
    auto* sidebar = new QWidget(this);
    sidebar->setFixedWidth(360);
    auto* side_layout = new QVBoxLayout(sidebar);
    side_layout->setContentsMargins(0, 0, 0, 0);
    side_layout->setSpacing(10);

    // Header + FPS Badge
    auto* header_row = new QHBoxLayout();
    auto* title_lbl = new QLabel("BoXDetect 3D", this);
    title_lbl->setStyleSheet("font-size: 18px; font-weight: 700; color: #f8fafc;");
    fps_badge_ = new QLabel("-- FPS", this);
    fps_badge_->setStyleSheet(
        "background-color: #065f46; color: #6ee7b7; font-weight: 700; "
        "padding: 4px 10px; border-radius: 6px; font-size: 13px;");
    header_row->addWidget(title_lbl);
    header_row->addStretch();
    header_row->addWidget(fps_badge_);
    side_layout->addLayout(header_row);

    // Group 1: Input Source
    auto* src_group = new QGroupBox("Input Source", this);
    auto* src_lay = new QVBoxLayout(src_group);
    sim_scenario_combo_ = new QComboBox(this);
    sim_scenario_combo_->addItems({"Auto Rotate Scenarios", "Homogeneous Zero-Gap", "Mixed-SKU Layered", "Unstructured Tilted"});
    auto* btn_sim = new QPushButton("Generate MuJoCo 3D Scene", this);
    btn_sim->setObjectName("primaryBtn");
    auto* row_hw = new QHBoxLayout();
    auto* btn_bag = new QPushButton("Open .bag", this);
    btn_live_ = new QPushButton("Live D435if", this);
    btn_live_->setObjectName("greenBtn");
    row_hw->addWidget(btn_bag);
    row_hw->addWidget(btn_live_);
    source_label_ = new QLabel("Source: Idle", this);
    source_label_->setStyleSheet("color: #94a3b8; font-size: 11px;");
    src_lay->addWidget(sim_scenario_combo_);
    src_lay->addWidget(btn_sim);
    src_lay->addLayout(row_hw);
    src_lay->addWidget(source_label_);
    side_layout->addWidget(src_group);

    // Group 2: Visualization & Calibration
    auto* vis_group = new QGroupBox("View & Calibration", this);
    auto* vis_lay = new QVBoxLayout(vis_group);
    view_mode_combo_ = new QComboBox(this);
    view_mode_combo_->addItems({"RGB + Hybrid Mask & OBB", "Surface Normal + Overlay", "Depth Colormap + Overlay"});
    auto* row_cal = new QHBoxLayout();
    auto* btn_calib = new QPushButton("Auto-Calibrate Floor", this);
    auto* btn_reset_cam = new QPushButton("Reset 3D View", this);
    row_cal->addWidget(btn_calib);
    row_cal->addWidget(btn_reset_cam);
    vis_lay->addWidget(view_mode_combo_);
    vis_lay->addLayout(row_cal);
    side_layout->addWidget(vis_group);

    // Group 3: Pick Queue Table
    auto* plan_group = new QGroupBox("Depalletizing Pick Plan", this);
    auto* plan_lay = new QVBoxLayout(plan_group);
    pick_table_ = new QTableWidget(0, 4, this);
    pick_table_->setHorizontalHeaderLabels({"#", "Source", "L x W x H (mm)", "Status"});
    pick_table_->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    pick_table_->verticalHeader()->setVisible(false);
    pick_table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    pick_table_->setSelectionBehavior(QAbstractItemView::SelectRows);
    plan_lay->addWidget(pick_table_);
    side_layout->addWidget(plan_group, 1);

    // Group 4: Pipeline Latency
    auto* perf_group = new QGroupBox("Pipeline Latency (ms)", this);
    auto* perf_lay = new QVBoxLayout(perf_group);
    metrics_label_ = new QLabel("Waiting for frame...", this);
    metrics_label_->setWordWrap(true);
    metrics_label_->setStyleSheet("font-family: monospace; font-size: 11px; color: #cbd5e1;");
    perf_lay->addWidget(metrics_label_);
    side_layout->addWidget(perf_group);

    main_layout->addWidget(sidebar);

    // ---------------- Right Viewports (2D Top + 3D PointCloud) ----------------
    auto* splitter = new QSplitter(Qt::Horizontal, this);
    view_2d_ = new QLabel("Click 'Generate MuJoCo 3D Scene' or 'Open .bag' to start", this);
    view_2d_->setMinimumSize(520, 420);
    view_2d_->setAlignment(Qt::AlignCenter);
    view_2d_->setStyleSheet("background-color: #0f1218; border: 1px solid #262e3d; border-radius: 8px; color: #64748b;");

    view_3d_ = new PointCloudGLWidget(this);
    splitter->addWidget(view_2d_);
    splitter->addWidget(view_3d_);
    splitter->setStretchFactor(0, 1);
    splitter->setStretchFactor(1, 1);
    main_layout->addWidget(splitter, 1);

    setCentralWidget(central);
    statusBar()->showMessage("Ready — Drag Left: Orbit 3D | Drag Right: Pan | Scroll: Zoom");

    timer_ = new QTimer(this);
    connect(timer_, &QTimer::timeout, this, &MainWindow::onTimerTick);
    connect(btn_sim, &QPushButton::clicked, this, &MainWindow::onLoadMujocoScene);
    connect(btn_bag, &QPushButton::clicked, this, &MainWindow::onOpenBagFile);
    connect(btn_live_, &QPushButton::clicked, this, &MainWindow::onToggleLiveD435);
    connect(btn_calib, &QPushButton::clicked, this, &MainWindow::onAutoCalibrateFloor);
    connect(btn_reset_cam, &QPushButton::clicked, this, &MainWindow::onReset3DView);
    connect(view_mode_combo_, QOverload<int>::of(&QComboBox::currentIndexChanged),
            this, &MainWindow::onViewModeChanged);
}

MainWindow::~MainWindow() {
    if (active_source_) active_source_->close();
}

void MainWindow::applyDarkTheme() {
    setStyleSheet(R"(
        QMainWindow, QWidget { background-color: #12151c; color: #e2e8f0; font-size: 12px; }
        QGroupBox {
            background-color: #181c26; border: 1px solid #272f40; border-radius: 8px;
            margin-top: 12px; padding: 10px; font-weight: 600; color: #94a3b8;
        }
        QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
        QPushButton {
            background-color: #262e3f; border: 1px solid #364156; border-radius: 6px;
            padding: 7px 10px; color: #f1f5f9; font-weight: 600;
        }
        QPushButton:hover { background-color: #313b52; }
        QPushButton#primaryBtn { background-color: #2563eb; border-color: #3b82f6; }
        QPushButton#primaryBtn:hover { background-color: #1d4ed8; }
        QPushButton#greenBtn { background-color: #059669; border-color: #10b981; }
        QPushButton#greenBtn:hover { background-color: #047857; }
        QComboBox {
            background-color: #1f2533; border: 1px solid #333d52; border-radius: 6px;
            padding: 5px 8px; color: #f1f5f9;
        }
        QTableWidget {
            background-color: #11151d; border: 1px solid #252c3b; border-radius: 6px;
            gridline-color: #1f2633;
        }
        QHeaderView::section {
            background-color: #1b202c; color: #94a3b8; border: none; padding: 5px; font-weight: 600;
        }
    )");
}

void MainWindow::onReset3DView() {
    view_3d_->resetCamera();
}

void MainWindow::onViewModeChanged() {
    if (has_last_frame_) processAndRender(last_frame_);
}

void MainWindow::onLoadMujocoScene() {
    timer_->stop();
    if (active_source_) {
        active_source_->close();
        active_source_.reset();
    }
#ifdef WITH_MUJOCO
    depallet::sim::PalletPacker packer;
    const int idx = sim_scenario_combo_->currentIndex();
    const auto sc = (idx == 0)
        ? static_cast<depallet::sim::ScenarioType>(sim_seed_ % 3u)
        : static_cast<depallet::sim::ScenarioType>(idx - 1);

    auto layout = packer.generateLayout(sc, 2, sim_seed_++);
    auto xml = packer.buildMjcfXml(layout, false);

    depallet::sim::MuJoCoPhysicsEnv env;
    if (!env.loadAndSettle(xml, layout, 0.50)) return;

    Eigen::Vector3f cam_pos;
    Eigen::Matrix3f R_world_cam;
    env.getCameraPoseCV("d435if_cam", cam_pos, R_world_cam);

    depallet::CameraIntrinsics intr;
    intr.width = 640; intr.height = 480;
    intr.fx = 608.215f; intr.fy = 608.128f;
    intr.cx = 341.473f; intr.cy = 228.438f;
    intr.depth_scale = 0.001f;

    depallet::sim::AnalyticalProjector projector;
    auto proj = projector.project(env.getSettledBoxes(), cam_pos, R_world_cam, intr, sim_seed_);
    pipeline_->setFloorPlane(proj.floor_plane_cam);

    depallet::sim::D435NoiseModel noise;
    cv::Mat depth_noisy = noise.apply(proj.depth_clean_m, intr, sim_seed_ + 1u, proj.tape_mask);

    depallet::RGBDFrame frame;
    frame.frame_id = sim_seed_;
    // Sinh ảnh giả lập carton nhẹ để xem cùng overlay khi ở chế độ RGB
    frame.rgb = cv::Mat(intr.height, intr.width, CV_8UC3, cv::Scalar(48, 52, 62));
    frame.rgb.setTo(cv::Scalar(115, 145, 175), proj.top_instance_id > 0);
    frame.rgb.setTo(cv::Scalar(195, 195, 190), proj.tape_mask > 0);
    frame.depth = depth_noisy;
    frame.intrinsics = intr;

    source_label_->setText(QString("Source: MuJoCo 3D (%1)").arg(
        QString::fromStdString(depallet::sim::toString(sc))));
    processAndRender(frame);
#else
    statusBar()->showMessage("MuJoCo support not compiled.");
#endif
}

void MainWindow::onOpenBagFile() {
    timer_->stop();
    if (active_source_) {
        active_source_->close();
        active_source_.reset();
    }
#ifdef WITH_REALSENSE
    const QString path = QFileDialog::getOpenFileName(
        this, "Open RealSense .bag", QString(), "ROS Bag (*.bag)");
    if (path.isEmpty()) return;

    auto src = std::make_unique<depallet::RealSenseBagSource>(path.toStdString(), true, false);
    if (!src->open()) {
        statusBar()->showMessage("Failed to open .bag file.");
        return;
    }
    source_label_->setText("Source: " + QFileInfo(path).fileName());
    active_source_ = std::move(src);
    timer_->start(60);
#else
    statusBar()->showMessage("RealSense support not compiled.");
#endif
}

void MainWindow::onToggleLiveD435() {
    if (timer_->isActive() && active_source_) {
        timer_->stop();
        active_source_->close();
        active_source_.reset();
        btn_live_->setText("Live D435if");
        source_label_->setText("Source: Stopped");
        return;
    }
#ifdef WITH_REALSENSE
    auto src = std::make_unique<depallet::RealSenseD435Source>(true, true);
    if (!src->open()) {
        statusBar()->showMessage("No Intel RealSense D435if detected.");
        return;
    }
    source_label_->setText("Source: Live Intel RealSense D435if");
    active_source_ = std::move(src);
    btn_live_->setText("Stop Live");
    timer_->start(33);
#else
    statusBar()->showMessage("RealSense support not compiled.");
#endif
}

void MainWindow::onAutoCalibrateFloor() {
    if (!has_last_frame_) {
        statusBar()->showMessage("Load a frame first to calibrate floor plane.");
        return;
    }
    const auto floor = pipeline_->calibrateFloor({last_frame_});
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3)
        << "Floor calibrated: n=[" << floor.normal.x() << ", " << floor.normal.y()
        << ", " << floor.normal.z() << "], d=" << floor.d;
    statusBar()->showMessage(QString::fromStdString(oss.str()));
    processAndRender(last_frame_);
}

void MainWindow::onTimerTick() {
    if (!active_source_) return;
    if (auto frame = active_source_->nextFrame()) {
        processAndRender(*frame);
    } else {
        timer_->stop();
        statusBar()->showMessage("Playback finished.");
    }
}

void MainWindow::processAndRender(const depallet::RGBDFrame& frame) {
    last_frame_ = frame;
    has_last_frame_ = true;

    const auto out = pipeline_->process(frame);

    cv::Mat depth_m;
    if (frame.depth.type() == CV_32FC1) depth_m = frame.depth;
    else frame.depth.convertTo(depth_m, CV_32FC1, frame.intrinsics.depth_scale);

    cv::Mat vis;
    const int mode = view_mode_combo_->currentIndex();
    if (mode == 1 || frame.rgb.empty()) {
        depallet::GeoFeatureExtractor::extract6Ch(depth_m, frame.intrinsics, std::nullopt, &vis, 3);
    } else if (mode == 2) {
        cv::Mat d_norm;
        cv::normalize(depth_m, d_norm, 0, 255, cv::NORM_MINMAX, CV_8UC1);
        cv::applyColorMap(d_norm, vis, cv::COLORMAP_TURBO);
    } else {
        vis = frame.rgb.clone();
    }

    // Vẽ overlay mask + viền OBB chiếu 2D + nhãn pill tối
    for (const auto& m : out.masks) {
        if (m.mask.empty()) continue;
        const cv::Scalar col = colorForSource(m.source);
        cv::Mat colored(vis.size(), CV_8UC3, col);
        cv::Mat blended;
        cv::addWeighted(vis, 0.74, colored, 0.26, 0.0, blended);
        blended.copyTo(vis, m.mask);
    }

    for (const auto& b : out.boxes) {
        if (b.top_corners_3d.size() == 4) {
            std::vector<cv::Point> poly;
            for (const auto& c : b.top_corners_3d) {
                poly.emplace_back(
                    static_cast<int>(std::round(c.x() * frame.intrinsics.fx / c.z() + frame.intrinsics.cx)),
                    static_cast<int>(std::round(c.y() * frame.intrinsics.fy / c.z() + frame.intrinsics.cy)));
            }
            cv::polylines(vis, poly, true, colorForSource(b.source), 2, cv::LINE_AA);
        }
    }

    pick_table_->setRowCount(static_cast<int>(out.plan.size()));
    int row_idx = 0;
    for (const auto& t : out.plan) {
        for (const auto& b : out.boxes) {
            if (b.id != t.box_id) continue;
            const int u = static_cast<int>(t.grasp_point.x() * frame.intrinsics.fx / t.grasp_point.z() + frame.intrinsics.cx);
            const int v = static_cast<int>(t.grasp_point.y() * frame.intrinsics.fy / t.grasp_point.z() + frame.intrinsics.cy);
            cv::circle(vis, cv::Point(u, v), 5,
                       t.is_collision_free ? cv::Scalar(60, 240, 100) : cv::Scalar(50, 60, 240), -1, cv::LINE_AA);

            std::ostringstream lbl;
            lbl << "#" << t.pick_order << " "
                << static_cast<int>(std::round(b.length_m * 1000)) << "x"
                << static_cast<int>(std::round(b.width_m * 1000)) << "x"
                << static_cast<int>(std::round(b.height_m * 1000));
            const cv::Point org(std::clamp(u - 48, 4, vis.cols - 125), std::clamp(v - 10, 18, vis.rows - 6));
            cv::rectangle(vis, org + cv::Point(-3, -13), org + cv::Point(118, 4), cv::Scalar(15, 18, 25), -1);
            cv::putText(vis, lbl.str(), org, cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(245, 248, 255), 1, cv::LINE_AA);

            std::ostringstream dim_str;
            dim_str << static_cast<int>(std::round(b.length_m * 1000)) << " x "
                    << static_cast<int>(std::round(b.width_m * 1000)) << " x "
                    << static_cast<int>(std::round(b.height_m * 1000));
            pick_table_->setItem(row_idx, 0, new QTableWidgetItem("#" + QString::number(t.pick_order)));
            pick_table_->setItem(row_idx, 1, new QTableWidgetItem(labelForSource(b.source)));
            pick_table_->setItem(row_idx, 2, new QTableWidgetItem(QString::fromStdString(dim_str.str())));
            const QString st_txt = !t.is_collision_free ? "BLOCKED" : (t.used_offset_grasp ? "OFFSET" : "SAFE");
            pick_table_->setItem(row_idx, 3, new QTableWidgetItem(st_txt));
            row_idx++;
            break;
        }
    }

    view_2d_->setPixmap(QPixmap::fromImage(matToQImage(vis)).scaled(
        view_2d_->size(), Qt::KeepAspectRatio, Qt::SmoothTransformation));
    view_3d_->updateScene(frame, out);

    const double fps = (out.metrics.total_ms > 0.0) ? (1000.0 / out.metrics.total_ms) : 0.0;
    fps_badge_->setText(QString("%1 FPS").arg(static_cast<int>(std::round(fps))));

    std::ostringstream st;
    st << std::fixed << std::setprecision(1)
       << "Total    : " << out.metrics.total_ms << " ms (" << out.boxes.size() << " boxes)\n"
       << "GeoFeat  : " << out.metrics.normal_ms << " ms\n"
       << "GeoSeg   : " << out.metrics.geo_seg_ms << " ms\n"
       << "ONNX 3D  : " << out.metrics.onnx_ms << " ms\n"
       << "Fusion   : " << out.metrics.fusion_ms << " ms\n"
       << "OBB 3D   : " << out.metrics.obb_ransac_ms << " ms\n"
       << "Planner  : " << out.metrics.planner_ms << " ms";
    metrics_label_->setText(QString::fromStdString(st.str()));
}

QImage MainWindow::matToQImage(const cv::Mat& bgr) const {
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    return QImage(rgb.data, rgb.cols, rgb.rows, static_cast<int>(rgb.step), QImage::Format_RGB888).copy();
}
