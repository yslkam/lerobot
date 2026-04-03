import logging
import time
from functools import cached_property

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.types import RobotAction, RobotObservation
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from ...robot import Robot
from ...utils import ensure_safe_goal_position
from .config_kinova_gen3_lite import KinovaGen3LiteRobotConfig
from .kinova_gen3_lite_bus import KinovaGen3LiteBus

logger = logging.getLogger(__name__)


class KinovaGen3Lite(Robot):
    """
    Single Kinova Gen3 Lite arm — 7-DOF joint space control.

    Observation / action keys: joint_1.pos … joint_6.pos, gripper.pos
    Gripper is 0–100 % (0 = fully open, 100 = fully closed).
    """

    config_class = KinovaGen3LiteRobotConfig
    name = "kinova_gen3_lite"

    def __init__(self, config: KinovaGen3LiteRobotConfig):
        super().__init__(config)
        self.config = config
        self.bus = KinovaGen3LiteBus(config)
        self.cameras = make_cameras_from_configs(config.cameras)

    # ------------------------------------------------------------------
    # Features
    # ------------------------------------------------------------------

    @property
    def _motors_ft(self) -> dict[str, type]:
        return {f"{motor}.pos": float for motor in self.bus.motors}

    @property
    def _cameras_ft(self) -> dict[str, tuple]:
        return {
            cam: (self.config.cameras[cam].height, self.config.cameras[cam].width, 3)
            for cam in self.cameras
        }

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        return {**self._motors_ft, **self._cameras_ft}

    @cached_property
    def action_features(self) -> dict[str, type]:
        return self._motors_ft

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    @property
    def is_connected(self) -> bool:
        return self.bus.is_connected and all(cam.is_connected for cam in self.cameras.values())

    @property
    def is_calibrated(self) -> bool:
        # Gen3 Lite has no user calibration step — always ready after connect
        return True

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        self.bus.connect()
        for cam in self.cameras.values():
            cam.connect()
        logger.info(f"{self} connected.")

    def calibrate(self) -> None:
        # No-op: Gen3 Lite uses Kortex internal calibration; no user step required.
        pass

    def configure(self) -> None:
        pass

    @check_if_not_connected
    def disconnect(self) -> None:
        self.bus.disconnect()
        for cam in self.cameras.values():
            cam.disconnect()
        logger.info(f"{self} disconnected.")

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        start = time.perf_counter()
        obs = self.bus.sync_read("position")
        obs = {f"{motor}.pos": val for motor, val in obs.items()}
        logger.debug(f"{self} read state: {(time.perf_counter() - start) * 1e3:.1f}ms")

        for cam_key, cam in self.cameras.items():
            obs[cam_key] = cam.read_latest()

        return obs

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        goal_pos = {key.removesuffix(".pos"): val for key, val in action.items() if key.endswith(".pos")}

        if self.config.max_relative_target is not None:
            present_pos = self.bus.sync_read("position")
            goal_present_pos = {k: (goal_pos[k], present_pos[k]) for k in goal_pos}
            goal_pos = ensure_safe_goal_position(goal_present_pos, self.config.max_relative_target)

        self.bus.sync_write("position", goal_pos)
        return {f"{motor}.pos": val for motor, val in goal_pos.items()}
