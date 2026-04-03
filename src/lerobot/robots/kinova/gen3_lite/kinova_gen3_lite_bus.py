import logging
import time

from lerobot.motors import Motor, MotorCalibration, MotorNormMode
from lerobot.motors.motors_bus import MotorsBusBase

from .config_kinova_gen3_lite import KinovaGen3LiteConfig
from ..kinova_client import KinovaClient

logger = logging.getLogger(__name__)

# Gen3 Lite has exactly 6 revolute joints + 1 gripper, always.
# Joint IDs 1–6 map directly to actuator indices 0–5 in the Kortex feedback.
# Gripper ID 7 is read/written via the separate gripper API.
_GEN3_LITE_MOTORS = {
    "joint_1": Motor(1, "", MotorNormMode.DEGREES),
    "joint_2": Motor(2, "", MotorNormMode.DEGREES),
    "joint_3": Motor(3, "", MotorNormMode.DEGREES),
    "joint_4": Motor(4, "", MotorNormMode.DEGREES),
    "joint_5": Motor(5, "", MotorNormMode.DEGREES),
    "joint_6": Motor(6, "", MotorNormMode.DEGREES),
    "gripper":  Motor(7, "", MotorNormMode.RANGE_0_100),
}

_GRIPPER_ID = 7


class KinovaGen3LiteBus(MotorsBusBase):
    """
    Thin adapter between LeRobot's MotorsBusBase interface and KinovaClient.

    Converts LeRobot sync_read / sync_write calls into Kortex API round-trips.
    Gripper values are kept in 0–100 % throughout LeRobot; the conversion to
    Kortex finger value (0 = closed, 1 = open) happens here in sync_write.
    """

    def __init__(self, config: KinovaGen3LiteConfig):
        super().__init__(port=config.host, motors=_GEN3_LITE_MOTORS, calibration=None)
        self.config = config
        self._client: KinovaClient | None = None

    # ------------------------------------------------------------------
    # Connection
    # ------------------------------------------------------------------

    @property
    def is_connected(self) -> bool:
        return self._client is not None and self._client.is_connected

    def connect(self, handshake: bool = True) -> None:
        self._client = KinovaClient(
            ip=self.config.host,
            port_tcp=self.config.port_tcp,
            port_udp=self.config.port_udp,
        )
        self._client.connect()

    def disconnect(self, disable_torque: bool = True) -> None:
        if self._client is not None:
            self._client.disconnect()
            self._client = None

    # ------------------------------------------------------------------
    # Calibration — Gen3 Lite needs no user calibration
    # ------------------------------------------------------------------

    @property
    def is_calibrated(self) -> bool:
        return True

    def read_calibration(self) -> dict[str, MotorCalibration]:
        return {}

    def write_calibration(self, calibration: dict[str, MotorCalibration], cache: bool = True) -> None:
        pass

    # ------------------------------------------------------------------
    # No-op torque control (Kortex manages servoing mode globally)
    # ------------------------------------------------------------------

    def enable_torque(self, motors=None, num_retry: int = 0) -> None:
        pass

    def disable_torque(self, motors=None, num_retry: int = 0) -> None:
        pass

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    def read(self, data_name: str, motor: str) -> float:
        return self.sync_read(data_name, motors=[motor])[motor]

    def sync_read(
        self, data_name: str, motors: str | list[str] | None = None
    ) -> dict[str, float]:
        if data_name != "position":
            raise NotImplementedError(f"sync_read('{data_name}') not supported")

        motor_names = (
            list(self.motors.keys())
            if motors is None
            else ([motors] if isinstance(motors, str) else motors)
        )

        # Single round-trip for all motors
        feedback = self._client.read_feedback()

        result = {}
        for name in motor_names:
            mid = self.motors[name].id
            if mid < _GRIPPER_ID:
                result[name] = feedback.actuators[mid - 1].position
            else:
                result[name] = self._client.read_gripper_pct(feedback)
        return result

    # ------------------------------------------------------------------
    # Writes
    # ------------------------------------------------------------------

    def write(self, data_name: str, motor: str, value: float) -> None:
        self.sync_write(data_name, {motor: value})

    def sync_write(self, data_name: str, values: float | dict[str, float]) -> None:
        if data_name != "position":
            raise NotImplementedError(f"sync_write('{data_name}') not supported")

        if isinstance(values, (int, float)):
            values_dict = {name: float(values) for name in self.motors}
        else:
            values_dict = values

        # Read current positions to fill in any unchanged joints
        current = self.sync_read("position")
        angles_deg = [
            float(values_dict.get(f"joint_{i + 1}", current[f"joint_{i + 1}"]))
            for i in range(6)
        ]

        try:
            self._client.send_joint_angles_deg(angles_deg)
        except RuntimeError as e:
            raise RuntimeError(f"Robot arm stopped: {e}") from e

        if "gripper" in values_dict:
            # LeRobot uses 0–100 %; Kortex finger.value is 0 = closed, 1 = open
            self._client.send_gripper_finger_value(float(values_dict["gripper"]) / 100.0)

    # ------------------------------------------------------------------
    # Homing
    # ------------------------------------------------------------------

    def home(self) -> None:
        reached = self._client.home(
            target_deg=self.config.home_position,
            tolerance=1.0,
            timeout=10.0,
        )
        if not reached:
            logger.warning("home() timed out — target not reached within 10 s")
        time.sleep(0.5)
