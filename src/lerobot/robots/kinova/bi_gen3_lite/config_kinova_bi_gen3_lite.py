from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig

from ...config import RobotConfig
from ..gen3_lite.config_kinova_gen3_lite import KinovaGen3LiteConfig


@RobotConfig.register_subclass("kinova_bi_gen3_lite")
@dataclass
class KinovaBiGen3LiteConfig(RobotConfig):
    """Bimanual Kinova Gen3 Lite config (ALOHA-style, 14-DOF).

    Cameras on each arm (wrist) go in the respective arm config.
    Central cameras (e.g. top-mounted bird's-eye) go here.

    Example YAML (configs/lerobot/kinova_bi_gen3_lite.yaml):
        type: kinova_bi_gen3_lite
        left_arm_config:
          host: "192.168.131.10"
          cameras:
            wrist_left:
              type: realsense
              serial_number_or_name: "352122274482"
              fps: 30
              width: 640
              height: 480
        right_arm_config:
          host: "192.168.131.11"
          cameras:
            wrist_right:
              type: realsense
              serial_number_or_name: "352122273848"
              fps: 30
              width: 640
              height: 480
        cameras:
          top:
            type: realsense
            serial_number_or_name: "352122274266"
            fps: 30
            width: 640
            height: 480
    """

    left_arm_config: KinovaGen3LiteConfig
    right_arm_config: KinovaGen3LiteConfig

    # Central cameras shared across both arms
    cameras: dict[str, CameraConfig] = field(default_factory=dict)

    # Global safety cap — overridden per-arm if set in arm configs
    max_relative_target: float | dict[str, float] | None = None
