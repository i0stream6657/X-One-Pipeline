# -*- coding: utf-8 -*-
"""
Glove + Camera Data Collection UI (No OpenGL)
Based on collect_visual.py with runtime-configurable robot config.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path


def _configure_qt_plugin_env():
    """Prefer PyQt5 Qt plugins over OpenCV Qt plugins to avoid xcb conflicts."""
    conda_prefix = os.environ.get("CONDA_PREFIX")
    candidates = []

    if conda_prefix:
        prefix_path = Path(conda_prefix)
        py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
        candidates.append(prefix_path / "lib" / py_ver / "site-packages" / "PyQt5" / "Qt5" / "plugins")
        candidates.extend((prefix_path / "lib").glob("python*/site-packages/PyQt5/Qt5/plugins"))

    # Fallbacks for non-conda execution.
    candidates.append(Path(sys.prefix) / "lib" / "python3" / "site-packages" / "PyQt5" / "Qt5" / "plugins")

    chosen_plugins_dir = None
    for c in candidates:
        platforms_dir = c / "platforms"
        if platforms_dir.exists() and (platforms_dir / "libqxcb.so").exists():
            chosen_plugins_dir = c
            break

    if chosen_plugins_dir is not None:
        os.environ["QT_PLUGIN_PATH"] = str(chosen_plugins_dir)
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(chosen_plugins_dir / "platforms")


_configure_qt_plugin_env()

import numpy as np
import pyqtgraph as pg
from PyQt5 import QtCore, QtGui, QtWidgets


def _prefer_pyqt5_plugins_runtime():
    """Re-apply plugin path at runtime in case other libs mutate Qt env."""
    try:
        plugins_dir = Path(QtCore.QLibraryInfo.location(QtCore.QLibraryInfo.PluginsPath))
        platforms_dir = plugins_dir / "platforms"
        if platforms_dir.exists() and (platforms_dir / "libqxcb.so").exists():
            os.environ["QT_PLUGIN_PATH"] = str(plugins_dir)
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = str(platforms_dir)
            os.environ.setdefault("QT_QPA_PLATFORM", "xcb")
    except Exception:
        pass


_prefer_pyqt5_plugins_runtime()

import cv2

# OpenCV may override Qt plugin env on import; force PyQt5 path again.
_prefer_pyqt5_plugins_runtime()

# Resolve repository root robustly so running from any cwd works.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(REPO_ROOT))


LEFT_GLOVE_VIS_MAP = [
    [31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 0, 0, 0, 0],
    [15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 0, 0, 0, 0],
    [255, 254, 253, 252, 251, 250, 249, 248, 247, 246, 245, 244, 0, 19, 18, 17],
    [239, 238, 237, 236, 235, 234, 233, 232, 231, 230, 229, 228, 0, 3, 2, 1],
    [0, 222, 0, 0, 219, 0, 0, 216, 0, 0, 213, 0, 0, 243, 242, 241],
    [0, 222, 0, 0, 219, 0, 0, 216, 0, 0, 213, 0, 0, 227, 226, 225],
    [0, 222, 0, 0, 219, 0, 0, 216, 0, 0, 213, 0, 0, 0, 210, 0],
    [207, 206, 205, 204, 203, 202, 201, 200, 199, 198, 197, 196, 0, 0, 210, 0],
    [191, 190, 189, 188, 187, 186, 185, 184, 183, 182, 181, 180, 179, 178, 177, 0],
    [175, 174, 173, 172, 171, 170, 169, 168, 167, 166, 165, 164, 163, 162, 161, 0],
    [159, 158, 157, 156, 155, 154, 153, 152, 151, 150, 149, 148, 147, 146, 145, 0],
    [143, 142, 141, 140, 139, 138, 137, 136, 135, 134, 133, 132, 131, 130, 129, 0],
]

RIGHT_GLOVE_VIS_MAP = [
    [0, 0, 0, 0, 237, 236, 235, 234, 233, 232, 231, 230, 229, 228, 227, 226],
    [0, 0, 0, 0, 253, 252, 251, 250, 249, 248, 247, 246, 245, 244, 243, 242],
    [240, 239, 238, 0, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2],
    [256, 255, 254, 0, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18],
    [16, 15, 14, 0, 0, 44, 0, 0, 41, 0, 0, 38, 0, 0, 35, 0],
    [32, 31, 30, 0, 0, 44, 0, 0, 41, 0, 0, 38, 0, 0, 35, 0],
    [0, 47, 0, 0, 0, 44, 0, 0, 41, 0, 0, 38, 0, 0, 35, 0],
    [0, 47, 0, 61, 60, 59, 58, 57, 56, 55, 54, 53, 52, 51, 50, 0],
    [0, 80, 79, 78, 77, 76, 75, 74, 73, 72, 71, 70, 69, 68, 67, 66],
    [0, 96, 95, 94, 93, 92, 91, 90, 89, 88, 87, 86, 85, 84, 83, 82],
    [0, 112, 111, 110, 109, 108, 107, 106, 105, 104, 103, 102, 101, 100, 99, 98],
    [0, 128, 127, 126, 125, 124, 123, 122, 121, 120, 119, 118, 117, 116, 115, 114],
]

MARKER_HEX = ["AA", "55", "03", "99"]
HEAT_STOPS = [
    (0.00, (0, 0, 139)),
    (0.20, (0, 255, 255)),
    (0.40, (0, 200, 0)),
    (0.65, (255, 255, 0)),
    (0.82, (255, 165, 0)),
    (1.00, (139, 0, 0)),
]


class StopWorker(QtCore.QThread):
    finished = QtCore.pyqtSignal()

    def __init__(self, robot, is_save=False):
        super().__init__()
        self.robot = robot
        self.is_save = is_save

    def run(self):
        if self.is_save:
            self.robot.reset()
            self.robot.finish()
        elif getattr(self.robot, "first_start", False):
            self.robot.first_start = False
            self.robot.reset()
        self.finished.emit()


class DataCollectorUI(QtWidgets.QWidget):
    def __init__(self, robot, preset_task_name=None):
        super().__init__()
        self.setWindowTitle("Glove + Camera Data Collection UI")
        self.is_running = False
        self.robot = robot
        self.robot.first_start = True
        self.last_glove_frame_count = 0

        if hasattr(self.robot, "_change_mode"):
            self.robot._change_mode(teleop=False)

        # Data collection metadata
        self.data_type = "Normal"  # Normal or Trial
        self.worker_name = ""  # Worker name
        self.head_zoom = 1.0

        # Layout
        main_layout = QtWidgets.QVBoxLayout(self)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)
        main_layout.setSizeConstraint(QtWidgets.QLayout.SetNoConstraint)

        # --- 0. Top Bar (Reload Cameras + Normal/Trial Toggle) ---
        top_bar_layout = QtWidgets.QHBoxLayout()

        # Left: Reload Cameras button
        self.btn_reload_cameras = QtWidgets.QPushButton("Reload Cameras")
        self.btn_reload_cameras.setFixedSize(140, 35)
        self._apply_button_style(self.btn_reload_cameras, "#607D8B", 13, 8)
        top_bar_layout.addWidget(self.btn_reload_cameras)

        # Head Crop Button
        self.btn_crop_head = QtWidgets.QPushButton("Head Zoom: 1.0X")
        self.btn_crop_head.setFixedSize(140, 35)
        self._apply_button_style(self.btn_crop_head, "#607D8B", 13, 8)
        self.btn_crop_head.clicked.connect(self.cycle_head_zoom)
        top_bar_layout.addWidget(self.btn_crop_head)

        top_bar_layout.addStretch()

        # Info Label (Task | Worker | Stats | Glove)
        self.lbl_info = QtWidgets.QLabel("Task: None | Worker: None | Today: 0.00h | GloveFrames: 0")
        self.lbl_info.setStyleSheet("font-size: 16px; font-weight: bold; color: #1976D2;")
        self.lbl_info.setAlignment(QtCore.Qt.AlignCenter)
        top_bar_layout.addWidget(self.lbl_info)

        top_bar_layout.addStretch()

        # Right: Current collection type label and toggle button
        type_label = QtWidgets.QLabel("当前采集: ")
        type_label.setStyleSheet("font-size: 13px; font-weight: bold;")
        top_bar_layout.addWidget(type_label)

        # Toggle button for Normal/Trial
        self.btn_toggle_type = QtWidgets.QPushButton("Normal")
        self.btn_toggle_type.setFixedSize(100, 35)
        self._set_data_type_button_style()
        self.btn_toggle_type.clicked.connect(self.toggle_data_type)
        top_bar_layout.addWidget(self.btn_toggle_type)

        main_layout.addLayout(top_bar_layout)

        # --- 1. Camera Views ---
        cam_layout = QtWidgets.QHBoxLayout()
        cam_layout.setContentsMargins(0, 0, 0, 0)
        cam_layout.setSpacing(8)

        self.img_main = pg.ImageView()
        self.img_main.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.table_left_glove = self._build_glove_hex_table(rows=12, cols=16)
        self.table_right_glove = self._build_glove_hex_table(rows=12, cols=16)

        for img in [self.img_main]:
            img.ui.histogram.hide()
            img.ui.roiBtn.hide()
            img.ui.menuBtn.hide()

        def add_cam(layout, label, widget):
            v = QtWidgets.QVBoxLayout()
            v.setContentsMargins(0, 0, 0, 0)
            v.setSpacing(0)
            lbl = QtWidgets.QLabel(label)
            lbl.setAlignment(QtCore.Qt.AlignCenter)
            lbl.setStyleSheet("font-weight: bold; font-size: 14px;")
            v.addWidget(lbl)
            v.addWidget(widget, 1)
            layout.addLayout(v, stretch=1)

        # Order: Left Glove, Camera, Right Glove
        add_cam(cam_layout, "Left Glove", self.table_left_glove)
        add_cam(cam_layout, "Camera", self.img_main)
        add_cam(cam_layout, "Right Glove", self.table_right_glove)

        main_layout.addLayout(cam_layout, stretch=2)

        # --- 2. Buttons ---
        btn_layout = QtWidgets.QHBoxLayout()
        self.btn_start = QtWidgets.QPushButton("Start")
        self.btn_stop = QtWidgets.QPushButton("Stop")
        self.btn_abort = QtWidgets.QPushButton("Abort")

        right_btn_layout = QtWidgets.QVBoxLayout()
        self.btn_set_dataset = QtWidgets.QPushButton("Set Dataset")
        self.btn_set_worker = QtWidgets.QPushButton("Set Worker")

        base_style = "font-size: 24px; font-weight: bold; border-radius: 12px; margin: 5px;"
        disabled_style = "QPushButton:disabled { background-color: #A9A9A9; color: #E0E0E0; }"

        for btn in [self.btn_start, self.btn_stop, self.btn_abort]:
            btn.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

        for btn in [self.btn_set_dataset, self.btn_set_worker]:
            btn.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

        self._apply_large_action_style(self.btn_start, "#4CAF50", base_style, disabled_style)
        self._apply_large_action_style(self.btn_stop, "#f44336", base_style, disabled_style)
        self._apply_large_action_style(self.btn_abort, "#FF9800", base_style, disabled_style)
        self._apply_large_action_style(self.btn_set_dataset, "#2196F3", base_style, disabled_style)
        self._apply_large_action_style(self.btn_set_worker, "#9C27B0", base_style, disabled_style)

        right_btn_layout.addWidget(self.btn_set_dataset)
        right_btn_layout.addWidget(self.btn_set_worker)

        btn_layout.addWidget(self.btn_start)
        btn_layout.addWidget(self.btn_stop)
        btn_layout.addWidget(self.btn_abort)
        btn_layout.addLayout(right_btn_layout)

        main_layout.addLayout(btn_layout, stretch=1)

        # Connections
        self.btn_start.clicked.connect(self.start_capture)
        self.btn_stop.clicked.connect(self.stop_capture)
        self.btn_abort.clicked.connect(self.abort_capture)
        self.btn_set_dataset.clicked.connect(self.set_dataset)
        self.btn_set_worker.clicked.connect(self.set_worker)
        self.btn_reload_cameras.clicked.connect(self.reload_cameras)

        # Timer
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.update_views)

        self.set_initial_state(dataset_set=False)

        # Auto-open set dataset when task name not pre-specified.
        if preset_task_name:
            self.robot.collector.collect_cfg["task_name"] = preset_task_name
            self.robot.collector.episode_index = self.robot.collector._get_next_episode_index()
            self.set_initial_state(dataset_set=True)
            self.update_stats()
        else:
            QtCore.QTimer.singleShot(100, self.set_dataset)

        self.showMaximized()
        QtCore.QTimer.singleShot(0, self._ensure_window_inside_screen)
        QtCore.QTimer.singleShot(0, self._sync_glove_tables_square_cells)

    def _sync_glove_tables_square_cells(self):
        self._sync_one_glove_table_square_cells(self.table_left_glove)
        self._sync_one_glove_table_square_cells(self.table_right_glove)

    def _sync_one_glove_table_square_cells(self, table):
        if table is None:
            return
        rows = table.rowCount()
        if rows <= 0 or table.columnCount() <= 0:
            return

        # Keep width behavior from layout; only derive square cell height from current column width.
        cell_w = table.columnWidth(0)
        if cell_w <= 0:
            return

        for r in range(rows):
            table.setRowHeight(r, cell_w)

        # Reserve exact content height so table stretches upward and avoids unused blank area.
        target_h = rows * cell_w + table.horizontalHeader().height() + 2 * table.frameWidth()
        table.setMinimumHeight(target_h)

    def _ensure_window_inside_screen(self):
        # Guard against oversized minimum size hints from child widgets.
        screen = QtWidgets.QApplication.primaryScreen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        g = self.frameGeometry()

        overflow = (
            g.width() > avail.width()
            or g.height() > avail.height()
            or g.left() < avail.left()
            or g.top() < avail.top()
            or g.right() > avail.right()
            or g.bottom() > avail.bottom()
        )
        if overflow:
            self.setGeometry(avail)
            self.showMaximized()
        self._sync_glove_tables_square_cells()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._sync_glove_tables_square_cells()

    def set_initial_state(self, dataset_set=False):
        if not dataset_set:
            self.btn_start.setEnabled(False)
            self.btn_stop.setEnabled(False)
            self.btn_abort.setEnabled(False)
            self.btn_set_dataset.setEnabled(True)
            self.btn_set_worker.setEnabled(True)
            self.btn_crop_head.setEnabled(True)
        else:
            can_start = bool(self.worker_name)
            self.btn_start.setEnabled(can_start)
            self.btn_stop.setEnabled(False)
            self.btn_abort.setEnabled(True)
            self.btn_set_dataset.setEnabled(True)
            self.btn_set_worker.setEnabled(True)
            self.btn_crop_head.setEnabled(True)

    def set_capture_state(self):
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_abort.setEnabled(True)
        self.btn_set_dataset.setEnabled(False)
        self.btn_set_worker.setEnabled(False)
        self.btn_crop_head.setEnabled(False)

    def show_message(self, title, text, timeout=2000):
        self.msg = QtWidgets.QMessageBox(self)
        self.msg.setWindowTitle(title)
        self.msg.setText(text)
        self.msg.setStandardButtons(QtWidgets.QMessageBox.NoButton)
        self.msg.setWindowModality(QtCore.Qt.NonModal)
        self.msg.show()
        QtCore.QTimer.singleShot(timeout, self.msg.accept)

    def update_stats(self):
        task_name = self.robot.collector.collect_cfg.get("task_name", "None")
        if not task_name:
            task_name = "None"

        worker_name = self.worker_name if self.worker_name else "None"
        hours = 0.0

        if self.worker_name and task_name != "None":
            ratings_file = self._get_ratings_file_path(task_name)

            total_frames = 0
            today_str = datetime.now().strftime("%Y-%m-%d")

            if os.path.exists(ratings_file):
                try:
                    ratings = self._load_ratings(ratings_file)

                    for _, val in ratings.items():
                        if val.get("worker") != self.worker_name:
                            continue

                        ts = val.get("timestamp", "")
                        if not ts.startswith(today_str):
                            continue

                        total_frames += val.get("frames", 0)
                except Exception as e:
                    print(f"Error reading ratings for stats: {e}")

            hours = total_frames / 30 / 3600

        self.lbl_info.setText(
            f"Task: {task_name} | Worker: {worker_name} | Today: {hours:.2f}h | "
            f"GloveFrames: {self.last_glove_frame_count}"
        )

    def cycle_head_zoom(self):
        zooms = [1.0, 1.5, 2.0, 2.5, 3.0]
        try:
            idx = zooms.index(self.head_zoom)
            next_idx = (idx + 1) % len(zooms)
            self.head_zoom = zooms[next_idx]
        except ValueError:
            self.head_zoom = 1.0

        self.btn_crop_head.setText(f"Head Zoom: {self.head_zoom}X")

    def toggle_data_type(self):
        self.data_type = "Trial" if self.data_type == "Normal" else "Normal"
        self._set_data_type_button_style()

    def set_worker(self):
        workers = ["Default Worker", "Alice", "Bob", "Charlie", "David"]
        worker, ok = QtWidgets.QInputDialog.getItem(self, "Set Worker", "Select Worker:", workers, 0, False)
        if ok and worker:
            self.worker_name = worker
            print(f"Worker set to: {worker}")
            self.show_message("Info", f"Worker: {worker}", 2000)
            self.update_stats()
            self.set_initial_state(dataset_set=True)

    def set_dataset(self):
        text, ok = QtWidgets.QInputDialog.getText(self, "Set Dataset", "Dataset Name:")
        if ok and text:
            self.robot.collector.collect_cfg["task_name"] = text
            self.robot.collector.episode_index = self.robot.collector._get_next_episode_index()

            print(f"Dataset set to: {text}, Next Episode ID: {self.robot.collector.episode_index}")

            self.update_stats()
            self.set_initial_state(dataset_set=True)

    def start_capture(self):
        if self.is_running:
            return

        self.robot.collector.episode = []

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.btn_abort.setEnabled(False)
        self.btn_set_dataset.setEnabled(False)
        self.btn_set_worker.setEnabled(False)

        self.stop_worker = StopWorker(self.robot, is_save=False)
        self.stop_worker.finished.connect(self.on_start_finished)
        self.stop_worker.start()

        # 33ms ~= 30Hz UI refresh.
        self.timer.start(33)

    def on_start_finished(self):
        self.is_running = True
        self.set_capture_state()
        self.show_message("Info", "Start processing finished!", 2000)
        if hasattr(self.robot, "_change_mode"):
            self.robot._change_mode(teleop=True)

    def stop_capture(self):
        if not self.is_running:
            return
        self.is_running = False

        self.last_episode_frames = len(self.robot.collector.episode)

        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(False)
        self.btn_abort.setEnabled(False)
        self.btn_set_dataset.setEnabled(False)
        self.btn_set_worker.setEnabled(False)

        if hasattr(self.robot, "_change_mode"):
            self.robot._change_mode(teleop=False)

        self.stop_worker = StopWorker(self.robot, is_save=True)
        self.stop_worker.finished.connect(self.on_stop_finished)
        self.stop_worker.start()

    def on_stop_finished(self):
        self.save_ratings_json()
        self.update_stats()
        self.set_initial_state(dataset_set=True)
        self.show_message("Info", "Stop processing finished!", 2000)

    def save_ratings_json(self):
        task_name = self.robot.collector.collect_cfg["task_name"]
        ratings_file = self._get_ratings_file_path(task_name)
        ratings = self._load_ratings(ratings_file)

        episode_idx = self.robot.collector.episode_index - 1
        file_name = f"{episode_idx}.hdf5"

        ratings[file_name] = {
            "type": self.data_type,
            "worker": self.worker_name,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "frames": getattr(self, "last_episode_frames", 0),
            "glove_frame_count": self.last_glove_frame_count,
        }

        self._save_ratings(ratings_file, ratings)

        print(f"Saved ratings for {file_name}: type={self.data_type}, worker={self.worker_name}")

    def remove_from_ratings_json(self, file_name):
        task_name = self.robot.collector.collect_cfg["task_name"]
        ratings_file = self._get_ratings_file_path(task_name)

        if os.path.exists(ratings_file):
            ratings = self._load_ratings(ratings_file)

            if file_name in ratings:
                del ratings[file_name]

                self._save_ratings(ratings_file, ratings)

                print(f"Removed ratings for {file_name}")
            else:
                print(f"Rating entry for {file_name} not found in ratings.json")
        else:
            print(f"ratings.json not found at {ratings_file}")

    def _get_ratings_file_path(self, task_name):
        save_dir = self.robot.collector.collect_cfg["save_dir"]
        dataset_path = os.path.join(save_dir, task_name)
        return os.path.join(dataset_path, "ratings.json")

    def _load_ratings(self, ratings_file):
        if os.path.exists(ratings_file):
            with open(ratings_file, "r", encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _save_ratings(self, ratings_file, ratings):
        with open(ratings_file, "w", encoding="utf-8") as f:
            json.dump(ratings, f, indent=4, ensure_ascii=False)

    def abort_capture(self):
        if self.is_running:
            self.is_running = False
            self.robot.collector.episode = []

            self.stop_worker = StopWorker(self.robot, is_save=False)
            self.stop_worker.finished.connect(self.on_abort_reset_finished)
            self.stop_worker.start()

            self.btn_start.setEnabled(False)
            self.btn_stop.setEnabled(False)
            self.btn_abort.setEnabled(False)
            self.btn_set_dataset.setEnabled(False)
            self.btn_set_worker.setEnabled(False)

        else:
            idx = self.robot.collector.episode_index - 1
            if idx < 0:
                self.show_message("Warning", "No previous data to discard!", 2000)
                return

            save_dir = self.robot.collector.collect_cfg["save_dir"]
            task_name = self.robot.collector.collect_cfg["task_name"]
            collect_type = self.robot.collector.collect_cfg["type"]
            file_path = os.path.join(save_dir, task_name, collect_type, f"{idx}.hdf5")

            if os.path.exists(file_path):
                try:
                    os.remove(file_path)
                    self.remove_from_ratings_json(f"{idx}.hdf5")
                    self.robot.collector.episode_index = idx
                    self.update_stats()
                    self.show_message("Info", f"Discarded episode {idx}", 2000)
                except Exception as e:
                    self.show_message("Error", f"Failed to delete: {e}", 2000)
            else:
                self.show_message("Warning", f"File not found: {idx}.hdf5", 2000)

    def on_abort_reset_finished(self):
        self.set_initial_state(dataset_set=True)
        self.show_message("Info", "Aborted and Reset!", 2000)

    def update_views(self):
        data = self.robot.get_obs()
        if self.is_running:
            self.robot.collect(data)

        sensor_obs = data[1] if isinstance(data, (list, tuple)) and len(data) > 1 else {}
        glove_data = self._resolve_glove_data_for_visual(sensor_obs)

        self.last_glove_frame_count = int(glove_data.get("frame_count", 0) or 0)

        vis_obs = dict(sensor_obs) if isinstance(sensor_obs, dict) else {}
        vis_obs["glove"] = glove_data

        self.update_images(vis_obs)
        self.update_stats()

    def _build_glove_hex_table(self, rows=12, cols=16):
        table = QtWidgets.QTableWidget(rows, cols)
        # Let layout shrink table freely to avoid forcing main window width.
        table.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        table.setSizeAdjustPolicy(QtWidgets.QAbstractScrollArea.AdjustIgnored)
        table.setMinimumSize(0, 0)
        table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        table.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        table.setFocusPolicy(QtCore.Qt.NoFocus)
        table.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        table.setVerticalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        table.horizontalHeader().setVisible(False)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setMinimumSectionSize(1)
        table.verticalHeader().setMinimumSectionSize(1)
        table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        table.verticalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Fixed)
        table.setStyleSheet("QTableWidget { font-family: monospace; font-size: 6px; }")

        for r in range(rows):
            for c in range(cols):
                item = QtWidgets.QTableWidgetItem("00")
                item.setTextAlignment(QtCore.Qt.AlignCenter)
                table.setItem(r, c, item)
        return table

    def _extract_latest_pressure_tokens(self, glove_payload, hand):
        if glove_payload is None:
            return None

        if isinstance(glove_payload, bytes):
            text = glove_payload.decode("ascii", errors="ignore").strip()
        else:
            text = str(glove_payload).strip()

        if not text:
            return None

        tokens = text.split()
        if len(tokens) < 284:
            return None

        if hand == "left":
            header1, header2 = "01", "01"
            header3, header4 = "02", "01"
        elif hand == "right":
            header1, header2 = "01", "02"
            header3, header4 = "02", "02"
        else:
            return None

        # Each glove frame has 284 tokens:
        # c1(130) + marker(4) + c2(146) + marker(4)
        # Payload is assembled from complete frames in glove_sensor, so
        # split by fixed-size blocks and pick the latest valid frame.
        latest = None
        frame_num = len(tokens) // 284
        for i in range(frame_num):
            candidate = tokens[i * 284 : (i + 1) * 284]

            if (
                candidate[130:134] == MARKER_HEX
                and candidate[280:284] == MARKER_HEX
                and len(candidate) == 284
                and candidate[0].upper() == header1
                and candidate[1].upper() == header2
                and candidate[134].upper() == header3
                and candidate[135].upper() == header4
            ):
                latest = candidate

        if latest is None:
            return None

        # pressure bytes = c1[2:130] + c2[2:130] -> total 256 bytes
        pressure_tokens = latest[2:130] + latest[136:264]
        if len(pressure_tokens) != 256:
            return None

        return [x.upper().zfill(2) for x in pressure_tokens]

    def _apply_glove_visual_mapping(self, pressure_tokens, mapping):
        if pressure_tokens is None:
            return None

        mapped = []
        for row in mapping:
            out_row = []
            for idx in row:
                if idx == 0:
                    out_row.append("00")
                elif 1 <= idx <= len(pressure_tokens):
                    out_row.append(pressure_tokens[idx - 1])
                else:
                    out_row.append("00")
            mapped.append(out_row)
        return mapped

    def _update_glove_table(self, table, matrix_hex):
        if matrix_hex is None:
            return

        rows = len(matrix_hex)
        cols = len(matrix_hex[0]) if rows > 0 else 0
        for r in range(rows):
            for c in range(cols):
                item = table.item(r, c)
                if item is None:
                    item = QtWidgets.QTableWidgetItem()
                    item.setTextAlignment(QtCore.Qt.AlignCenter)
                    table.setItem(r, c, item)
                txt = matrix_hex[r][c]
                item.setText(txt)
                item.setBackground(QtGui.QBrush(self._value_to_heat_color(txt)))
                item.setForeground(QtGui.QBrush(QtGui.QColor(0, 0, 0)))

    def _value_to_heat_color(self, hex_text):
        try:
            val = int(hex_text, 16)
        except Exception:
            val = 0

        val = max(0, min(127, val))
        t = (val / 127.0) ** 0.2

        r, g, b = HEAT_STOPS[-1][1]
        for i in range(len(HEAT_STOPS) - 1):
            p0, c0 = HEAT_STOPS[i]
            p1, c1 = HEAT_STOPS[i + 1]
            if p0 <= t <= p1:
                local_t = 0.0 if p1 == p0 else (t - p0) / (p1 - p0)
                r = int(c0[0] + (c1[0] - c0[0]) * local_t)
                g = int(c0[1] + (c1[1] - c0[1]) * local_t)
                b = int(c0[2] + (c1[2] - c0[2]) * local_t)
                break
        return QtGui.QColor(r, g, b)

    def _resolve_glove_data_for_visual(self, sensor_obs):
        glove_data = sensor_obs.get("glove", {}) if isinstance(sensor_obs, dict) else {}

        if self.is_running and getattr(self.robot, "collector", None) is not None:
            episode = getattr(self.robot.collector, "episode", None)
            if isinstance(episode, list) and len(episode) > 0:
                latest_saved = episode[-1]
                if isinstance(latest_saved, dict) and isinstance(latest_saved.get("glove"), dict):
                    glove_data = latest_saved.get("glove", glove_data)
        return glove_data

    def _apply_button_style(self, button, color, font_size, radius):
        button.setStyleSheet(
            f"""
            QPushButton {{
                font-size: {font_size}px;
                font-weight: bold;
                border-radius: {radius}px;
                background-color: {color};
                color: white;
            }}
            QPushButton:hover {{
                background-color: {color};
            }}
        """
        )

    def _set_data_type_button_style(self):
        if self.data_type == "Trial":
            self.btn_toggle_type.setText("Trial")
            self._apply_button_style(self.btn_toggle_type, "#FF9800", 14, 8)
        else:
            self.btn_toggle_type.setText("Normal")
            self._apply_button_style(self.btn_toggle_type, "#4CAF50", 14, 8)

    def _apply_large_action_style(self, button, color, base_style, disabled_style):
        button.setStyleSheet(
            f"""
            QPushButton {{
                {base_style}
                background-color: {color};
                color: white;
            }}
            {disabled_style}
        """
        )

    def _decode_jpeg_or_array(self, raw):
        if raw is None:
            return None
        if isinstance(raw, np.ndarray):
            return raw
        try:
            nparr = np.frombuffer(raw, dtype=np.uint8)
            img = cv2.imdecode(nparr, 1)
            return img
        except Exception:
            return None

    def _show_image_if_available(self, view, image, apply_zoom=False):
        if image is None:
            return

        disp = np.transpose(image, (1, 0, 2))
        view.setImage(disp, autoRange=not apply_zoom)

        if apply_zoom:
            w, h = disp.shape[0], disp.shape[1]
            center_w, center_h = w / 2, h / 2
            span_w = w / self.head_zoom
            span_h = h / self.head_zoom
            view.getView().setRange(
                xRange=(center_w - span_w / 2, center_w + span_w / 2),
                yRange=(center_h - span_h / 2, center_h + span_h / 2),
                padding=0,
            )

    def update_images(self, data):
        if not isinstance(data, dict):
            return

        cam_head = self._decode_jpeg_or_array(data.get("cam_head", {}).get("color"))
        glove_data = data.get("glove", {}) if isinstance(data.get("glove", {}), dict) else {}
        left_glove_payload = glove_data.get("left_glove")
        right_glove_payload = glove_data.get("right_glove")

        left_pressure_tokens = self._extract_latest_pressure_tokens(left_glove_payload, hand="left")
        right_pressure_tokens = self._extract_latest_pressure_tokens(right_glove_payload, hand="right")

        left_matrix = self._apply_glove_visual_mapping(left_pressure_tokens, LEFT_GLOVE_VIS_MAP)
        right_matrix = self._apply_glove_visual_mapping(right_pressure_tokens, RIGHT_GLOVE_VIS_MAP)

        self._show_image_if_available(self.img_main, cam_head, apply_zoom=True)
        self._update_glove_table(self.table_left_glove, left_matrix)
        self._update_glove_table(self.table_right_glove, right_matrix)

    def reload_cameras(self):
        if hasattr(self.robot, "reload_cameras"):
            self.robot.reload_cameras()
            self.show_message("Info", "Cameras reloaded!", 1000)
        else:
            self.show_message("Warning", "Current robot does not support camera reload.", 1500)


# ------------ Mock Robot for Testing ------------
class MockCollection:
    def __init__(self):
        self.episode = []
        self.episode_index = 0
        self.collect_cfg = {
            "save_dir": "./save/",
            "task_name": "abc",
            "type": "x-one-camera-glove",
        }

    def _get_next_episode_index(self):
        return self.episode_index


class MockRobot:
    def __init__(self):
        self.collector = MockCollection()
        self.first_start = True

    def set_up(self, teleop=True):
        print(f"Mock Robot Setup (teleop={teleop})")

    def reset(self):
        print("Mock Robot Reset")

    def finish(self):
        self.collector.episode_index += 1
        print("Mock Robot Finish")

    def get_obs(self):
        h, w = 480, 640
        img_head = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        images = {
            "cam_head": {"color": img_head},
            "glove": {"frame_count": int(np.random.randint(0, 10))},
        }
        return [None, images]

    def collect(self, data):
        self.collector.episode.append(data)

    def _change_mode(self, teleop=True):
        return


def parse_args():
    parser = argparse.ArgumentParser(description="Glove + Camera visual data collection UI")
    parser.add_argument("--base_cfg", type=str, default="x-one-camera-glove", help="config/<base_cfg>.yml")
    parser.add_argument("--task_name", type=str, default=None, help="optional preset task name")
    parser.add_argument("--test_mode", action="store_true", help="run with built-in mock robot")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.test_mode:
        robot = MockRobot()
    else:
        from robot.robot import get_robot
        from robot.utils.base.load_file import load_yaml

        cfg_path = REPO_ROOT / "config" / f"{args.base_cfg}.yml"
        base_cfg = load_yaml(str(cfg_path))
        robot = get_robot(base_cfg)

    robot.set_up(teleop=True)

    app = QtWidgets.QApplication(sys.argv)
    ui = DataCollectorUI(robot, preset_task_name=args.task_name)
    ui.show()
    sys.exit(app.exec_())
