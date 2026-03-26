import os
from datetime import datetime

from robot.config._GLOBAL_CONFIG import ROOT_DIR
from robot.robot.base_robot import Robot
from robot.sensor.glove_sensor import GloveSensor


class X_One_Glove(Robot):
    def __init__(self, base_config):
        super().__init__(base_config=base_config)

        self.controllers = {}
        self.sensors = {
            "teleop": {
                "glove": GloveSensor("glove"),
            }
        }

    def _resolve_collect_save_freq(self):
        save_freq = self.collect_cfg.get("save_freq")
        if save_freq is None or save_freq <= 0:
            raise ValueError("Please set collect.save_freq (>0) in config/x-one-glove.yml")
        return save_freq

    def _resolve_glove_runtime_config(self):
        glove_cfg = self.robot_config.get("GLOVE_SERIALS", {})
        left_port = glove_cfg.get("left")
        right_port = glove_cfg.get("right")
        if not left_port or not right_port:
            raise ValueError("Please set robot.GLOVE_SERIALS.left/right in config/x-one-glove.yml")

        baud_rate = self.robot_config.get("GLOVE_BAUD_RATE")
        if baud_rate is None or baud_rate <= 0:
            raise ValueError("Please set robot.GLOVE_BAUD_RATE (>0) in config/x-one-glove.yml")

        calibration_path = self.robot_config.get("GLOVE_CALIB_PATH")
        if not calibration_path:
            raise ValueError("Please set robot.GLOVE_CALIB_PATH in config/x-one-glove.yml")
        if not os.path.isabs(calibration_path):
            calibration_path = os.path.abspath(os.path.join(ROOT_DIR, calibration_path))

        pair_mode = str(self.robot_config.get("GLOVE_PAIR_MODE", "bluetooth"))

        return (
            left_port,
            right_port,
            baud_rate,
            calibration_path,
            pair_mode,
        )

    def set_up(self, teleop=False):
        super().set_up()

        # Validate collect/save setting to preserve existing configuration contract.
        self._resolve_collect_save_freq()
        (
            left_port,
            right_port,
            baud_rate,
            calibration_path,
            pair_mode,
        ) = self._resolve_glove_runtime_config()

        self.sensors["teleop"]["glove"].set_up(
            left_port=left_port,
            right_port=right_port,
            baud_rate=baud_rate,
            calibration_path=calibration_path,
            pair_mode=pair_mode,
        )

        self.set_collect_type({"teleop": ["left_glove", "right_glove", "frame_count"]})
        print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] ✅ Setup complete.")

    def reset(self):
        super().reset()
        self.sensors["teleop"]["glove"].reset_stream()

    def reset_sensor_streams(self):
        self.sensors["teleop"]["glove"].reset_stream()

    def finish(self, episode_id=None):
        glove_sensor = self.sensors["teleop"]["glove"]
        valid_frame_count = glove_sensor.get_episode_valid_frame_count()
        elapsed_seconds = glove_sensor.get_episode_elapsed_seconds()

        print(
            f"[EPISODE STATS] episode_id={episode_id}, "
            f"valid_frames={valid_frame_count}, "
            f"elapsed_time={elapsed_seconds:.3f}s"
        )

        super().finish(episode_id)
