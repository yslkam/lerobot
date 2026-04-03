import logging
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.types import RobotAction, RobotObservation
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from ...robot import Robot
from .config_kinova_bi_gen3_lite import KinovaBiGen3LiteConfig
from ..gen3_lite.config_kinova_gen3_lite import KinovaGen3LiteRobotConfig
from ..gen3_lite.kinova_gen3_lite import KinovaGen3Lite

logger = logging.getLogger(__name__)


class KinovaBiGen3Lite(Robot):
    """
    Bimanual Kinova Gen3 Lite — 14-DOF joint space control.

    Composes two KinovaGen3Lite instances operated concurrently via
    ThreadPoolExecutor.  Observation / action keys are prefixed:
      left_joint_1.pos … left_gripper.pos
      right_joint_1.pos … right_gripper.pos

    Wrist cameras are held by each arm; central cameras (e.g. top-mounted)
    are held here and appended to every observation.
    """

    config_class = KinovaBiGen3LiteConfig
    name = "kinova_bi_gen3_lite"

    def __init__(self, config: KinovaBiGen3LiteConfig):
        super().__init__(config)
        self.config = config
        self.left_arm  = KinovaGen3Lite(KinovaGen3LiteRobotConfig(**vars(config.left_arm_config)))
        self.right_arm = KinovaGen3Lite(KinovaGen3LiteRobotConfig(**vars(config.right_arm_config)))
        self.central_cameras = make_cameras_from_configs(config.cameras)

    # ------------------------------------------------------------------
    # Features
    # ------------------------------------------------------------------

    @cached_property
    def observation_features(self) -> dict[str, type | tuple]:
        features = {}
        for k, v in self.left_arm.observation_features.items():
            features[f"left_{k}" if k.endswith(".pos") else k] = v
        for k, v in self.right_arm.observation_features.items():
            features[f"right_{k}" if k.endswith(".pos") else k] = v
        for cam, cfg in self.config.cameras.items():
            features[cam] = (cfg.height, cfg.width, 3)
        return features

    @cached_property
    def action_features(self) -> dict[str, type]:
        features = {}
        for k, v in self.left_arm.action_features.items():
            features[f"left_{k}"] = v
        for k, v in self.right_arm.action_features.items():
            features[f"right_{k}"] = v
        return features

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    @property
    def is_connected(self) -> bool:
        return (
            self.left_arm.is_connected
            and self.right_arm.is_connected
            and all(cam.is_connected for cam in self.central_cameras.values())
        )

    @property
    def is_calibrated(self) -> bool:
        return self.left_arm.is_calibrated and self.right_arm.is_calibrated

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        with ThreadPoolExecutor(max_workers=2) as ex:
            lf = ex.submit(self.left_arm.connect,  calibrate)
            rf = ex.submit(self.right_arm.connect, calibrate)
            lf.result()
            rf.result()
        for cam in self.central_cameras.values():
            cam.connect()
        logger.info(f"{self} connected.")

    def calibrate(self) -> None:
        pass

    def configure(self) -> None:
        pass

    @check_if_not_connected
    def disconnect(self) -> None:
        for cam in self.central_cameras.values():
            cam.disconnect()
        with ThreadPoolExecutor(max_workers=2) as ex:
            lf = ex.submit(self.left_arm.disconnect)
            rf = ex.submit(self.right_arm.disconnect)
            lf.result()
            rf.result()
        logger.info(f"{self} disconnected.")

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        with ThreadPoolExecutor(max_workers=2) as ex:
            lf = ex.submit(self.left_arm.get_observation)
            rf = ex.submit(self.right_arm.get_observation)
            left_obs  = lf.result()
            right_obs = rf.result()

        obs = {}
        for k, v in left_obs.items():
            obs[f"left_{k}" if k.endswith(".pos") else k] = v
        for k, v in right_obs.items():
            obs[f"right_{k}" if k.endswith(".pos") else k] = v
        for cam_key, cam in self.central_cameras.items():
            obs[cam_key] = cam.read_latest()
        return obs

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        left_action  = {k.removeprefix("left_"):  v for k, v in action.items() if k.startswith("left_")}
        right_action = {k.removeprefix("right_"): v for k, v in action.items() if k.startswith("right_")}

        with ThreadPoolExecutor(max_workers=2) as ex:
            lf = ex.submit(self.left_arm.send_action,  left_action)
            rf = ex.submit(self.right_arm.send_action, right_action)
            actual_left  = lf.result()
            actual_right = rf.result()

        return (
            {f"left_{k}":  v for k, v in actual_left.items()}
            | {f"right_{k}": v for k, v in actual_right.items()}
        )
