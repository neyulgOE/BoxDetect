#include "main_window.hpp"
#include <QApplication>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

std::string resolveConfigPath(const char* argv0, int argc, char* argv[]) {
    if (argc > 1) {
        return argv[1];
    }
    std::vector<fs::path> candidates = {
        "configs/planner_params.yaml",
        "../configs/planner_params.yaml",
        "../../configs/planner_params.yaml",
    };
    std::error_code ec;
    const fs::path exe_dir = fs::weakly_canonical(fs::path(argv0), ec).parent_path();
    if (!exe_dir.empty()) {
        candidates.push_back(exe_dir / "configs/planner_params.yaml");
        candidates.push_back(exe_dir / "../configs/planner_params.yaml");
    }
    for (const auto& p : candidates) {
        if (fs::exists(p, ec)) {
            return fs::weakly_canonical(p, ec).string();
        }
    }
    return "configs/planner_params.yaml";
}

} // namespace

int main(int argc, char* argv[]) {
    QApplication app(argc, argv);
    const std::string cfg = resolveConfigPath(argv[0], argc, argv);
    MainWindow win(cfg);
    win.show();
    return app.exec();
}
