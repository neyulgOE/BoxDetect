#include "depallet/sim/mujoco_renderer.hpp"

#include <mujoco/mujoco.h>
#if defined(WITH_MUJOCO_EGL)
#include <EGL/egl.h>
#elif defined(WITH_MUJOCO_GLFW)
#include <GLFW/glfw3.h>
#endif

#include <opencv2/imgproc.hpp>
#include <cmath>
#include <cstring>
#include <iostream>
#include <unordered_map>

namespace depallet::sim {

struct MuJoCoSimEnv::Impl {
    int width = 640;
    int height = 480;

    mjModel* m = nullptr;
    mjData* d = nullptr;
    mjvScene scn{};
    mjvOption opt{};
    mjvCamera cam{};
    mjrContext con{};
    bool gl_ready = false;

    SceneLayout current_layout;
    std::unordered_map<int, int> geom_to_box_id;
    std::unordered_map<int, bool> geom_is_tape;

#if defined(WITH_MUJOCO_EGL)
    EGLDisplay egl_dpy = EGL_NO_DISPLAY;
    EGLContext egl_ctx = EGL_NO_CONTEXT;
#elif defined(WITH_MUJOCO_GLFW)
    GLFWwindow* window = nullptr;
#endif

    bool initOffscreenGL() {
        if (gl_ready) return true;
#if defined(WITH_MUJOCO_EGL)
        egl_dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
        if (egl_dpy == EGL_NO_DISPLAY || !eglInitialize(egl_dpy, nullptr, nullptr)) {
            std::cerr << "[MuJoCoSimEnv] Failed to initialize EGL.\n";
            return false;
        }
        const EGLint cfg_attribs[] = {
            EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
            EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
            EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8,
            EGL_DEPTH_SIZE, 24, EGL_NONE
        };
        EGLConfig cfg;
        EGLint num_cfg = 0;
        if (!eglChooseConfig(egl_dpy, cfg_attribs, &cfg, 1, &num_cfg) || num_cfg < 1) {
            return false;
        }
        eglBindAPI(EGL_OPENGL_API);
        egl_ctx = eglCreateContext(egl_dpy, cfg, EGL_NO_CONTEXT, nullptr);
        if (egl_ctx == EGL_NO_CONTEXT) return false;
        if (!eglMakeCurrent(egl_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, egl_ctx)) return false;
        gl_ready = true;
        return true;
#elif defined(WITH_MUJOCO_GLFW)
        if (!glfwInit()) return false;
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        window = glfwCreateWindow(width, height, "MuJoCoOffscreen", nullptr, nullptr);
        if (!window) return false;
        glfwMakeContextCurrent(window);
        gl_ready = true;
        return true;
#else
        std::cerr << "[MuJoCoSimEnv] No OpenGL offscreen backend enabled (EGL/GLFW).\n";
        return false;
#endif
    }

    void freeModel() {
        if (d) { mj_deleteData(d); d = nullptr; }
        if (m) {
            mjr_freeContext(&con);
            mjv_freeScene(&scn);
            mj_deleteModel(m);
            m = nullptr;
        }
        geom_to_box_id.clear();
        geom_is_tape.clear();
    }

    ~Impl() {
        freeModel();
#if defined(WITH_MUJOCO_EGL)
        if (egl_dpy != EGL_NO_DISPLAY) {
            eglMakeCurrent(egl_dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
            if (egl_ctx != EGL_NO_CONTEXT) eglDestroyContext(egl_dpy, egl_ctx);
            eglTerminate(egl_dpy);
        }
#elif defined(WITH_MUJOCO_GLFW)
        if (window) glfwDestroyWindow(window);
        glfwTerminate();
#endif
    }
};

MuJoCoSimEnv::MuJoCoSimEnv(int width, int height) : impl_(std::make_unique<Impl>()) {
    impl_->width = width;
    impl_->height = height;
}

MuJoCoSimEnv::~MuJoCoSimEnv() = default;

bool MuJoCoSimEnv::loadSceneXml(const std::string& mjcf_xml,
                                const SceneLayout& layout,
                                double settle_time_sec) {
    if (!impl_->initOffscreenGL()) return false;
    impl_->freeModel();
    impl_->current_layout = layout;

    // Nạp XML trực tiếp từ RAM thông qua mjVFS
    mjVFS vfs;
    mj_defaultVFS(&vfs);
    const char* filename = "scene.xml";
    mj_addBufferVFS(&vfs, filename, mjcf_xml.data(), static_cast<int>(mjcf_xml.size()));

    char err[1024] = {0};
    impl_->m = mj_loadXML(filename, &vfs, err, sizeof(err));
    mj_deleteVFS(&vfs);

    if (!impl_->m) {
        std::cerr << "[MuJoCoSimEnv] mj_loadXML error: " << err << "\n";
        return false;
    }

    impl_->d = mj_makeData(impl_->m);
    mjv_defaultOption(&impl_->opt);
    mjv_defaultScene(&impl_->scn);
    mjv_makeScene(impl_->m, &impl_->scn, 2000);
    mjr_defaultContext(&impl_->con);
    mjr_makeContext(impl_->m, &impl_->con, mjFONTSCALE_150);

    // Ánh xạ geom ID -> box ID và tape mask
    for (const auto& b : layout.boxes) {
        const int g_box = mj_name2id(impl_->m, mjOBJ_GEOM, ("box_geom_" + std::to_string(b.id)).c_str());
        if (g_box >= 0) impl_->geom_to_box_id[g_box] = b.id;

        const int g_tape = mj_name2id(impl_->m, mjOBJ_GEOM, ("tape_geom_" + std::to_string(b.id)).c_str());
        if (g_tape >= 0) {
            impl_->geom_to_box_id[g_tape] = b.id;
            impl_->geom_is_tape[g_tape] = true;
        }
        const int g_label = mj_name2id(impl_->m, mjOBJ_GEOM, ("label_geom_" + std::to_string(b.id)).c_str());
        if (g_label >= 0) impl_->geom_to_box_id[g_label] = b.id;
    }

    // Chạy mô phỏng vật lý để các hộp rơi nhẹ và ổn định
    const int steps = static_cast<int>(settle_time_sec / impl_->m->opt.timestep);
    for (int i = 0; i < steps; ++i) {
        mj_step(impl_->m, impl_->d);
    }
    mj_forward(impl_->m, impl_->d);
    return true;
}

RenderedScene MuJoCoSimEnv::renderTopDown(const std::string& camera_name) {
    RenderedScene out;
    const int W = impl_->width;
    const int H = impl_->height;

    const int cam_id = mj_name2id(impl_->m, mjOBJ_CAMERA, camera_name.c_str());
    mjv_defaultCamera(&impl_->cam);
    impl_->cam.type = mjCAMERA_FIXED;
    impl_->cam.fixedcamid = std::max(0, cam_id);

    const mjrRect viewport = {0, 0, W, H};
    mjr_setBuffer(mjFB_OFFSCREEN, &impl_->con);

    // 1. Render RGB + Depth
    impl_->scn.flags[mjRND_SEGMENT] = 0;
    mjv_updateScene(impl_->m, impl_->d, &impl_->opt, nullptr, &impl_->cam, mjCAT_ALL, &impl_->scn);
    mjr_render(viewport, &impl_->scn, &impl_->con);

    std::vector<uint8_t> rgb_buf(static_cast<size_t>(W * H * 3));
    std::vector<float> z_buf(static_cast<size_t>(W * H));
    mjr_readPixels(rgb_buf.data(), z_buf.data(), viewport, &impl_->con);

    // Chuyển buffer OpenGL (gốc dưới-trái, RGB) -> OpenCV (gốc trên-trái, BGR)
    cv::Mat rgb_gl(H, W, CV_8UC3, rgb_buf.data());
    cv::Mat rgb_flipped;
    cv::flip(rgb_gl, rgb_flipped, 0);
    cv::cvtColor(rgb_flipped, out.rgb, cv::COLOR_RGB2BGR);

    // Tuyến tính hóa OpenGL depth buffer [0, 1] -> mét thực tế
    const double extent = impl_->m->stat.extent;
    const double near_z = impl_->m->vis.map.znear * extent;
    const double far_z = impl_->m->vis.map.zfar * extent;
    out.depth_clean_m = cv::Mat(H, W, CV_32FC1);
    for (int r = 0; r < H; ++r) {
        const int src_r = H - 1 - r;
        float* dst = out.depth_clean_m.ptr<float>(r);
        for (int c = 0; c < W; ++c) {
            const float z_ndc = z_buf[static_cast<size_t>(src_r * W + c)];
            if (z_ndc >= 0.99999f) {
                dst[c] = 0.0f;
            } else {
                dst[c] = static_cast<float>(near_z / (1.0 - z_ndc * (1.0 - near_z / far_z)));
            }
        }
    }

    // 2. Render Segmentation pass để lấy Instance Mask và Tape Mask chính xác từng pixel
    impl_->scn.flags[mjRND_SEGMENT] = 1;
    impl_->scn.flags[mjRND_IDCOLOR] = 1;
    mjv_updateScene(impl_->m, impl_->d, &impl_->opt, nullptr, &impl_->cam, mjCAT_ALL, &impl_->scn);
    mjr_render(viewport, &impl_->scn, &impl_->con);
    mjr_readPixels(rgb_buf.data(), nullptr, viewport, &impl_->con);
    impl_->scn.flags[mjRND_SEGMENT] = 0;
    impl_->scn.flags[mjRND_IDCOLOR] = 0;

    out.instance_mask = cv::Mat(H, W, CV_16UC1, cv::Scalar(0));
    out.tape_mask = cv::Mat(H, W, CV_8UC1, cv::Scalar(0));
    std::unordered_map<int, int> pixel_counts;

    for (int r = 0; r < H; ++r) {
        const int src_r = H - 1 - r;
        uint16_t* m_ptr = out.instance_mask.ptr<uint16_t>(r);
        uint8_t* t_ptr = out.tape_mask.ptr<uint8_t>(r);
        for (int c = 0; c < W; ++c) {
            const size_t idx = static_cast<size_t>((src_r * W + c) * 3);
            const int seg_id = static_cast<int>(rgb_buf[idx]) +
                               (static_cast<int>(rgb_buf[idx + 1]) << 8) +
                               (static_cast<int>(rgb_buf[idx + 2]) << 16) - 1;
            if (seg_id >= 0 && seg_id < impl_->scn.ngeom) {
                const int geom_id = impl_->scn.geoms[seg_id].objid;
                auto it = impl_->geom_to_box_id.find(geom_id);
                if (it != impl_->geom_to_box_id.end()) {
                    m_ptr[c] = static_cast<uint16_t>(it->second);
                    pixel_counts[it->second]++;
                }
                if (impl_->geom_is_tape.count(geom_id)) {
                    t_ptr[c] = 255;
                }
            }
        }
    }

    // 3. Tính CameraIntrinsics chuẩn từ fovy của MuJoCo
    const double fovy_rad = impl_->m->cam_fovy[impl_->cam.fixedcamid] * M_PI / 180.0;
    const float fy = static_cast<float>(0.5 * H / std::tan(0.5 * fovy_rad));
    out.intrinsics.fx = fy;
    out.intrinsics.fy = fy;
    out.intrinsics.cx = 0.5f * W;
    out.intrinsics.cy = 0.5f * H;
    out.intrinsics.width = W;
    out.intrinsics.height = H;
    out.intrinsics.depth_scale = 0.001f;

    // 4. Trích xuất Ground Truth 6DoF trong hệ tọa độ World & Camera (OpenCV convention: +Z forward, +Y down)
    const int cid = impl_->cam.fixedcamid;
    Eigen::Vector3f cam_pos(static_cast<float>(impl_->d->cam_xpos[3 * cid + 0]),
                            static_cast<float>(impl_->d->cam_xpos[3 * cid + 1]),
                            static_cast<float>(impl_->d->cam_xpos[3 * cid + 2]));
    Eigen::Matrix3f R_world_cam_gl;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            R_world_cam_gl(r, c) = static_cast<float>(impl_->d->cam_xmat[9 * cid + 3 * r + c]);

    // MuJoCo camera nhìn theo -Z, +Y lên trên -> đổi sang OpenCV (+Z trước, +Y xuống dưới)
    Eigen::Matrix3f gl_to_cv = Eigen::Matrix3f::Identity();
    gl_to_cv(1, 1) = -1.0f;
    gl_to_cv(2, 2) = -1.0f;
    const Eigen::Matrix3f R_world_cam = R_world_cam_gl * gl_to_cv;
    const Eigen::Matrix3f R_cam_world = R_world_cam.transpose();

    for (const auto& b : impl_->current_layout.boxes) {
        const int bid = mj_name2id(impl_->m, mjOBJ_BODY, ("box_" + std::to_string(b.id)).c_str());
        if (bid < 0) continue;

        BoxGroundTruth gt;
        gt.id = b.id;
        gt.length_m = b.length_m;
        gt.width_m = b.width_m;
        gt.height_m = b.height_m;
        gt.pos_world = Eigen::Vector3f(static_cast<float>(impl_->d->xpos[3 * bid + 0]),
                                       static_cast<float>(impl_->d->xpos[3 * bid + 1]),
                                       static_cast<float>(impl_->d->xpos[3 * bid + 2]));
        gt.quat_world = Eigen::Quaternionf(static_cast<float>(impl_->d->xquat[4 * bid + 0]),
                                           static_cast<float>(impl_->d->xquat[4 * bid + 1]),
                                           static_cast<float>(impl_->d->xquat[4 * bid + 2]),
                                           static_cast<float>(impl_->d->xquat[4 * bid + 3]));
        gt.pos_cam = R_cam_world * (gt.pos_world - cam_pos);
        gt.quat_cam = Eigen::Quaternionf(R_cam_world * gt.quat_world.toRotationMatrix());
        gt.visible_pixels = pixel_counts[b.id];
        out.ground_truth.push_back(gt);
    }

    return out;
}

bool MuJoCoSimEnv::executeSuctionPick(const SuctionTarget& target,
                                      int& picked_box_id,
                                      bool& had_collision) {
    picked_box_id = -1;
    had_collision = false;

    const int cid = impl_->cam.fixedcamid;
    Eigen::Vector3f cam_pos(static_cast<float>(impl_->d->cam_xpos[3 * cid + 0]),
                            static_cast<float>(impl_->d->cam_xpos[3 * cid + 1]),
                            static_cast<float>(impl_->d->cam_xpos[3 * cid + 2]));
    Eigen::Matrix3f R_world_cam_gl;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c)
            R_world_cam_gl(r, c) = static_cast<float>(impl_->d->cam_xmat[9 * cid + 3 * r + c]);

    Eigen::Matrix3f gl_to_cv = Eigen::Matrix3f::Identity();
    gl_to_cv(1, 1) = -1.0f;
    gl_to_cv(2, 2) = -1.0f;
    const Eigen::Matrix3f R_world_cam = R_world_cam_gl * gl_to_cv;

    const Eigen::Vector3f grasp_world = cam_pos + R_world_cam * target.grasp_point;

    // Tìm hộp gần điểm gắp nhất trong cảnh vật lý
    float best_dist = 0.08f; // 8 cm tolerance
    int best_body_id = -1;
    for (const auto& b : impl_->current_layout.boxes) {
        const int bid = mj_name2id(impl_->m, mjOBJ_BODY, ("box_" + std::to_string(b.id)).c_str());
        if (bid < 0) continue;
        Eigen::Vector3f top_pos(static_cast<float>(impl_->d->xpos[3 * bid + 0]),
                                static_cast<float>(impl_->d->xpos[3 * bid + 1]),
                                static_cast<float>(impl_->d->xpos[3 * bid + 2]) + 0.5f * b.height_m);
        const float dist = (top_pos - grasp_world).norm();
        if (dist < best_dist) {
            best_dist = dist;
            picked_box_id = b.id;
            best_body_id = bid;
        }
    }
    if (best_body_id < 0) return false;

    // Di chuyển mocap suction_head tới điểm tiếp cận -> kiểm tra va chạm với các hộp khác
    const int mocap_body = mj_name2id(impl_->m, mjOBJ_BODY, "suction_head");
    if (mocap_body >= 0 && impl_->m->body_mocapid[mocap_body] >= 0) {
        const int mid = impl_->m->body_mocapid[mocap_body];
        impl_->d->mocap_pos[3 * mid + 0] = grasp_world.x();
        impl_->d->mocap_pos[3 * mid + 1] = grasp_world.y();
        impl_->d->mocap_pos[3 * mid + 2] = grasp_world.z() + 0.018;
        mj_forward(impl_->m, impl_->d);

        for (int c = 0; c < impl_->d->ncon; ++c) {
            const mjContact& con = impl_->d->contact[c];
            const int b1 = impl_->m->geom_bodyid[con.geom1];
            const int b2 = impl_->m->geom_bodyid[con.geom2];
            if ((b1 == mocap_body && b2 != best_body_id) ||
                (b2 == mocap_body && b1 != best_body_id)) {
                had_collision = true;
                break;
            }
        }
        // Đưa đầu hút về vị trí chờ
        impl_->d->mocap_pos[3 * mid + 2] = 1.0;
    }

    if (had_collision) return false;

    // Nhấc hộp ra khỏi pallet (chuyển hộp sang khu vực băng tải xả hàng) và cho chồng hàng ổn định
    const int jid = impl_->m->body_jntadr[best_body_id];
    const int qadr = impl_->m->jnt_qposadr[jid];
    impl_->d->qpos[qadr + 0] = 5.0 + 0.5 * picked_box_id;
    impl_->d->qpos[qadr + 1] = 0.0;
    impl_->d->qpos[qadr + 2] = 0.2;

    for (int i = 0; i < 120; ++i) {
        mj_step(impl_->m, impl_->d);
    }
    return true;
}

int MuJoCoSimEnv::countRemainingBoxesOnPallet(float pallet_top_z_m) const {
    int count = 0;
    for (const auto& b : impl_->current_layout.boxes) {
        const int bid = mj_name2id(impl_->m, mjOBJ_BODY, ("box_" + std::to_string(b.id)).c_str());
        if (bid < 0) continue;
        const double x = impl_->d->xpos[3 * bid + 0];
        const double y = impl_->d->xpos[3 * bid + 1];
        const double z = impl_->d->xpos[3 * bid + 2];
        if (std::abs(x) < 0.8 && std::abs(y) < 0.7 && z > pallet_top_z_m * 0.5) {
            count++;
        }
    }
    return count;
}

} // namespace depallet::sim
