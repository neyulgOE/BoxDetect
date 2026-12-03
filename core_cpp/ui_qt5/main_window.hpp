#pragma once

#include "depallet/frame_source.hpp"
#include "depallet/pipeline.hpp"
#include <QComboBox>
#include <QLabel>
#include <QMainWindow>
#include <QOpenGLFunctions>
#include <QOpenGLWidget>
#include <QPushButton>
#include <QTableWidget>
#include <QTimer>
#include <memory>
#include <vector>

class PointCloudGLWidget : public QOpenGLWidget, protected QOpenGLFunctions {
    Q_OBJECT
public:
    explicit PointCloudGLWidget(QWidget* parent = nullptr);

    void updateScene(const depallet::RGBDFrame& frame, const depallet::PipelineOutput& out);
    void resetCamera();

protected:
    void initializeGL() override;
    void resizeGL(int w, int h) override;
    void paintGL() override;
    void mousePressEvent(QMouseEvent* event) override;
    void mouseMoveEvent(QMouseEvent* event) override;
    void wheelEvent(QWheelEvent* event) override;

private:
    void drawGrid();
    void drawSuctionCylinder(const Eigen::Vector3f& gp,
                             const Eigen::Vector3f& ax,
                             float radius,
                             float height,
                             bool safe);

    struct ColoredPoint {
        float x, y, z;
        float r, g, b;
    };
    std::vector<ColoredPoint> points_;
    std::vector<depallet::Box3D> boxes_;
    std::vector<depallet::SuctionTarget> plan_;

    float yaw_deg_ = 22.0f;
    float pitch_deg_ = -32.0f;
    float dist_m_ = 1.45f;
    float pan_x_ = 0.0f;
    float pan_y_ = 0.0f;
    QPoint last_mouse_;
    Qt::MouseButton drag_btn_ = Qt::NoButton;
};

class MainWindow : public QMainWindow {
    Q_OBJECT
public:
    explicit MainWindow(const std::string& config_path = "configs/planner_params.yaml",
                        QWidget* parent = nullptr);
    ~MainWindow() override;

private slots:
    void onLoadMujocoScene();
    void onOpenBagFile();
    void onToggleLiveD435();
    void onAutoCalibrateFloor();
    void onReset3DView();
    void onViewModeChanged();
    void onTimerTick();

private:
    void applyDarkTheme();
    void processAndRender(const depallet::RGBDFrame& frame);
    QImage matToQImage(const cv::Mat& bgr) const;

    std::string config_path_;
    std::unique_ptr<depallet::DepalletPipeline> pipeline_;
    std::unique_ptr<depallet::IFrameSource> active_source_;
    QTimer* timer_ = nullptr;

    QLabel* view_2d_ = nullptr;
    PointCloudGLWidget* view_3d_ = nullptr;
    QLabel* fps_badge_ = nullptr;
    QLabel* metrics_label_ = nullptr;
    QLabel* source_label_ = nullptr;
    QTableWidget* pick_table_ = nullptr;
    QComboBox* view_mode_combo_ = nullptr;
    QComboBox* sim_scenario_combo_ = nullptr;
    QPushButton* btn_live_ = nullptr;

    uint32_t sim_seed_ = 100;
    depallet::RGBDFrame last_frame_;
    bool has_last_frame_ = false;
};
