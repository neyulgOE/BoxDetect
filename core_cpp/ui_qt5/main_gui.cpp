#include "main_window.hpp"
#include <QApplication>

int main(int argc, char* argv[]) {
    QApplication app(argc, argv);
    const std::string cfg = (argc > 1) ? argv[1] : "configs/planner_params.yaml";
    MainWindow win(cfg);
    win.show();
    return app.exec();
}
