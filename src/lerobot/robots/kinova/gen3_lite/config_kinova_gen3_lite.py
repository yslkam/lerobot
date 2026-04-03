from dataclasses import dataclass, field

from lerobot.cameras import CameraConfig

from ...config import RobotConfig

# Default home position for Gen3 Lite (degrees for joints, % for gripper)
_GEN3_LITE_HOME = {
    "joint_1": 0.0,
    "joint_2": 13.0,
    "joint_3": 111.0,
    "joint_4": 265.0,
    "joint_5": 300.0,
    "joint_6": 297.0,
    "gripper": 0.0,
}


@dataclass
class KinovaGen3LiteConfig:
    """Hardware-level config for one Kinova Gen3 Lite arm.

    Used directly in KinovaGen3LiteRobotConfig (single arm) and composed
    inside KinovaBiGen3LiteConfig (bimanual).
    """

    # Network
    host: str
    port_tcp: int = 10000
    port_udp: int = 10001

    # Safety — max joint change per step (degrees) or per motor
    max_relative_target: float | dict[str, float] | None = None

    # Home position used by connect() to move the arm to a safe start pose
    home_position: dict[str, float] = field(default_factory=lambda: dict(_GEN3_LITE_HOME))

    # Wrist cameras (serial → CameraConfig); central cameras go on the dual config
    cameras: dict[str, CameraConfig] = field(default_factory=dict)


@RobotConfig.register_subclass("kinova_gen3_lite")
@dataclass
class KinovaGen3LiteRobotConfig(RobotConfig, KinovaGen3LiteConfig):
    """Single-arm Kinova Gen3 Lite robot config.

    Example YAML (configs/lerobot/kinova_gen3_lite.yaml):
        type: kinova_gen3_lite
        host: "192.168.131.10"
        cameras:
          wrist:
            type: realsense
            serial_number_or_name: "352122274482"
            fps: 30
            width: 640
            height: 480
    """
