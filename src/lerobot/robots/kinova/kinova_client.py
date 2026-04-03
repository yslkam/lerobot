"""
KinovaClient — Kortex API wrapper for a single Kinova Gen3 Lite arm.

Only external dependency: kortex_api wheel (installed separately via local wheel).
See pyproject.toml [project.optional-dependencies] kinova section.

Unit conventions (Kortex native):
  - Joint positions : degrees
  - Cartesian xyz   : metres
  - Cartesian angles: degrees (intrinsic-XYZ Euler, Kortex convention)
  - Gripper finger  : 0.0 = fully closed, 1.0 = fully open
                      (this is what Kortex GripperCommand.finger.value uses)

Callers are responsible for any unit conversions on top of these.
"""

import logging
import time

from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
from kortex_api.autogen.client_stubs.ControlConfigClientRpc import ControlConfigClient
from kortex_api.autogen.messages import Base_pb2, BaseCyclic_pb2, Session_pb2
from kortex_api.RouterClient import RouterClient
from kortex_api.SessionManager import SessionManager
from kortex_api.TCPTransport import TCPTransport
from kortex_api.UDPTransport import UDPTransport

logger = logging.getLogger(__name__)


class KinovaClient:
    """
    Raw Kortex API wrapper for a single Kinova Gen3 Lite arm.

    Manages:
      - Dual TCP/UDP transport + session lifecycle
      - High-level writes via ExecuteAction (blocking, SINGLE_LEVEL_SERVOING)
      - Low-level cyclic writes via Refresh (non-blocking, LOW_LEVEL_SERVOING)
      - Reads: cartesian pose, joint positions, gripper position
      - Diagnostics: fault banks, trajectory error report

    Usage::

        client = KinovaClient("192.168.1.10")
        client.connect()
        try:
            pose = client.read_cartesian_pose()
            client.send_cartesian_pose(**pose)
        finally:
            client.disconnect()
    """

    def __init__(
        self,
        ip: str,
        port_tcp: int = 10000,
        port_udp: int = 10001,
        username: str = "admin",
        password: str = "admin",
        session_inactivity_timeout_ms: int = 60000,
        connection_inactivity_timeout_ms: int = 2000,
    ):
        self._ip = ip
        self._port_tcp = port_tcp
        self._port_udp = port_udp
        self._username = username
        self._password = password
        self._session_inactivity_timeout_ms = session_inactivity_timeout_ms
        self._connection_inactivity_timeout_ms = connection_inactivity_timeout_ms

        # Kortex client handles — set by connect()
        self._transport_tcp: TCPTransport | None = None
        self._transport_udp: UDPTransport | None = None
        self._router_tcp: RouterClient | None = None
        self._router_udp: RouterClient | None = None
        self._session_tcp: SessionManager | None = None
        self._session_udp: SessionManager | None = None
        self._base: BaseClient | None = None
        self._base_cyclic: BaseCyclicClient | None = None
        self._control_config: ControlConfigClient | None = None

        # Cached at connect() time
        self._actuator_count: int = 0

        # Low-level cyclic command buffer — initialised in connect()
        self._base_command: BaseCyclic_pb2.Command | None = None
        self._gripper_motor_cmd = None  # reference into _base_command

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_connected(self) -> bool:
        return (
            self._session_tcp is not None
            and self._session_udp is not None
            and self._base is not None
            and self._base_cyclic is not None
        )

    @property
    def actuator_count(self) -> int:
        """Number of arm actuators, cached at connect() time."""
        return self._actuator_count

    @property
    def base(self) -> BaseClient:
        self._assert_connected()
        return self._base

    @property
    def base_cyclic(self) -> BaseCyclicClient:
        self._assert_connected()
        return self._base_cyclic

    @property
    def control_config(self) -> ControlConfigClient:
        self._assert_connected()
        return self._control_config

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def connect(self) -> None:
        """
        Establish TCP + UDP sessions, set SINGLE_LEVEL_SERVOING, cache
        actuator count, and pre-allocate the cyclic command buffer from
        the current actuator state.
        """
        logger.debug("Connecting to %s (tcp=%d, udp=%d)", self._ip, self._port_tcp, self._port_udp)

        # TCP transport (high-level commands)
        self._transport_tcp = TCPTransport()
        self._router_tcp = RouterClient(
            self._transport_tcp, RouterClient.basicErrorCallback
        )
        self._transport_tcp.connect(self._ip, self._port_tcp)

        # UDP transport (cyclic feedback / low-level commands)
        self._transport_udp = UDPTransport()
        self._router_udp = RouterClient(
            self._transport_udp, RouterClient.basicErrorCallback
        )
        self._transport_udp.connect(self._ip, self._port_udp)

        # Session auth
        session_info = Session_pb2.CreateSessionInfo()
        session_info.username = self._username
        session_info.password = self._password
        session_info.session_inactivity_timeout = self._session_inactivity_timeout_ms
        session_info.connection_inactivity_timeout = self._connection_inactivity_timeout_ms

        self._session_tcp = SessionManager(self._router_tcp)
        self._session_tcp.CreateSession(session_info)
        self._session_udp = SessionManager(self._router_udp)
        self._session_udp.CreateSession(session_info)

        # Kortex clients
        self._base = BaseClient(self._router_tcp)
        self._base_cyclic = BaseCyclicClient(self._router_udp)
        self._control_config = ControlConfigClient(self._router_tcp)

        # Default to high-level servoing
        self.set_single_level_servoing()

        # Cache actuator count
        self._actuator_count = self._base.GetActuatorCount().count
        logger.debug("Connected to %s — %d actuators", self._ip, self._actuator_count)

        # Pre-allocate cyclic command buffer mirroring current state
        self._init_cyclic_command()

    def disconnect(self) -> None:
        """
        Reset to SINGLE_LEVEL_SERVOING and close both sessions.
        Safe to call in finally blocks — swallows all exceptions.
        """
        if self._base is not None:
            try:
                self.set_single_level_servoing()
            except Exception:
                pass

        if self._session_tcp is not None:
            try:
                self._session_tcp.CloseSession()
            except Exception:
                pass
            finally:
                self._session_tcp = None

        if self._session_udp is not None:
            try:
                self._session_udp.CloseSession()
            except Exception:
                pass
            finally:
                self._session_udp = None

        self._base = None
        self._base_cyclic = None
        self._control_config = None
        self._base_command = None
        self._gripper_motor_cmd = None
        logger.debug("Disconnected from %s", self._ip)

    # ------------------------------------------------------------------
    # Servoing mode
    # ------------------------------------------------------------------

    def set_single_level_servoing(self) -> None:
        """Switch to SINGLE_LEVEL_SERVOING (required for ExecuteAction)."""
        mode = Base_pb2.ServoingModeInformation()
        mode.servoing_mode = Base_pb2.SINGLE_LEVEL_SERVOING
        self._base.SetServoingMode(mode)

    def set_low_level_servoing(self) -> None:
        """Switch to LOW_LEVEL_SERVOING (required for send_cyclic_ll)."""
        mode = Base_pb2.ServoingModeInformation()
        mode.servoing_mode = Base_pb2.LOW_LEVEL_SERVOING
        self._base.SetServoingMode(mode)

    # ------------------------------------------------------------------
    # Reads
    # ------------------------------------------------------------------

    def read_feedback(self) -> BaseCyclic_pb2.Feedback:
        """
        Single RefreshFeedback() call.
        Pass the result to read_joints_deg() / read_gripper_pct() to avoid
        extra round-trips when you need multiple fields at once.
        """
        self._assert_connected()
        return self._base_cyclic.RefreshFeedback()

    def read_cartesian_pose(self) -> dict[str, float]:
        """
        Return current end-effector pose.
        Keys: x, y, z (metres), theta_x, theta_y, theta_z (degrees).
        """
        self._assert_connected()
        pose = self._base.GetMeasuredCartesianPose()
        return {
            "x": pose.x,
            "y": pose.y,
            "z": pose.z,
            "theta_x": pose.theta_x,
            "theta_y": pose.theta_y,
            "theta_z": pose.theta_z,
        }

    def read_joints_deg(
        self, feedback: BaseCyclic_pb2.Feedback | None = None
    ) -> list[float]:
        """
        Return joint positions in degrees for actuators 0..actuator_count-1.
        Pass a pre-fetched feedback to avoid an extra round-trip.
        """
        self._assert_connected()
        fb = feedback if feedback is not None else self._base_cyclic.RefreshFeedback()
        return [fb.actuators[i].position for i in range(self._actuator_count)]

    def read_gripper_pct(
        self, feedback: BaseCyclic_pb2.Feedback | None = None
    ) -> float:
        """
        Return gripper motor position as Kortex native 0.0–100.0
        (0.0 = fully closed, 100.0 = fully open).
        Pass a pre-fetched feedback to avoid an extra round-trip.
        """
        self._assert_connected()
        fb = feedback if feedback is not None else self._base_cyclic.RefreshFeedback()
        if fb.interconnect.gripper_feedback and fb.interconnect.gripper_feedback.motor:
            return fb.interconnect.gripper_feedback.motor[0].position
        return 0.0

    # ------------------------------------------------------------------
    # High-level writes (blocking, SINGLE_LEVEL_SERVOING)
    # ------------------------------------------------------------------

    def send_joint_angles_deg(self, angles_deg: list[float]) -> None:
        """
        Move all actuators to the given joint positions (degrees).
        angles_deg must have exactly actuator_count elements;
        index i maps to joint_identifier i.
        Raises RuntimeError on ExecuteAction failure.
        """
        self._assert_connected()
        action = Base_pb2.Action()
        for i, angle in enumerate(angles_deg):
            ja = action.reach_joint_angles.joint_angles.joint_angles.add()
            ja.joint_identifier = i
            ja.value = float(angle)
        try:
            self._base.ExecuteAction(action)
        except Exception as e:
            raise RuntimeError(
                f"send_joint_angles_deg failed ({self._ip}): {e}"
            ) from e

    def send_cartesian_pose(
        self,
        x: float,
        y: float,
        z: float,
        theta_x: float,
        theta_y: float,
        theta_z: float,
    ) -> None:
        """
        Move to an absolute cartesian target.
        xyz in metres, angles in degrees (Kortex intrinsic-XYZ Euler).
        Raises RuntimeError on ExecuteAction failure.
        """
        self._assert_connected()
        action = Base_pb2.Action()
        pose = action.reach_pose.target_pose
        pose.x, pose.y, pose.z = x, y, z
        pose.theta_x, pose.theta_y, pose.theta_z = theta_x, theta_y, theta_z
        try:
            self._base.ExecuteAction(action)
        except Exception as e:
            raise RuntimeError(
                f"send_cartesian_pose failed ({self._ip}): {e}"
            ) from e

    def send_gripper_finger_value(self, finger_value: float) -> None:
        """
        Send a gripper position command.

        finger_value uses the Kortex GripperCommand convention:
            0.0 = fully closed
            1.0 = fully open
        Value is clamped to [0.0, 1.0].

        Caller conventions:
            LAP  (0=open, 1=closed) → pass  1.0 - value
            LeRobot 0-100 %         → pass  pct / 100.0
        """
        self._assert_connected()
        cmd = Base_pb2.GripperCommand()
        cmd.mode = Base_pb2.GRIPPER_POSITION
        finger = cmd.gripper.finger.add()
        finger.finger_identifier = 1
        finger.value = max(0.0, min(1.0, float(finger_value)))
        self._base.SendGripperCommand(cmd)

    # ------------------------------------------------------------------
    # Low-level cyclic write (non-blocking, LOW_LEVEL_SERVOING)
    # ------------------------------------------------------------------

    def send_cyclic_ll(
        self,
        joint_positions_deg: list[float] | dict[int, float] | None = None,
        gripper_pct: float | None = None,
    ) -> None:
        """
        Mutate the pre-allocated cyclic command buffer and call Refresh().
        Non-blocking.

        joint_positions_deg:
            Full list  — length must equal actuator_count; all slots updated.
            Partial dict — {joint_index: degrees}; only listed slots updated,
                           the rest remain at their last-sent values.
            None — leave all joint slots unchanged.
        gripper_pct:
            Gripper target as 0.0–100.0 (Kortex native motor position).
            Pass None to leave the gripper command unchanged.

        Call set_low_level_servoing() before using this method.
        """
        self._assert_connected()
        if self._base_command is None:
            raise RuntimeError(
                "Cyclic command buffer not initialised — call connect() first."
            )

        if isinstance(joint_positions_deg, dict):
            for idx, pos in joint_positions_deg.items():
                self._base_command.actuators[idx].position = float(pos)
        elif joint_positions_deg is not None:
            for i, pos in enumerate(joint_positions_deg):
                self._base_command.actuators[i].position = float(pos)

        if gripper_pct is not None and self._gripper_motor_cmd is not None:
            self._gripper_motor_cmd.position = float(gripper_pct)

        self._base_command.frame_id += 1
        self._base_cyclic.Refresh(self._base_command)

    # ------------------------------------------------------------------
    # Homing helper
    # ------------------------------------------------------------------

    def home(
        self,
        target_deg: dict[str, float],
        tolerance: float = 1.0,
        timeout: float = 10.0,
    ) -> bool:
        """
        Send a joint-angle target and poll until all joints are within
        tolerance degrees of the target, or until timeout expires.

        target_deg: {joint_name: degrees, ...}
            Keys must match the order used by send_joint_angles_deg.
            The gripper key (if present) is sent via send_gripper_finger_value
            and excluded from the joint-angle action.
        tolerance:  per-joint convergence threshold in degrees.
        timeout:    maximum wait time in seconds.

        Returns True if the target was reached, False if timeout expired.
        """
        self._assert_connected()

        joint_targets = {k: v for k, v in target_deg.items() if k != "gripper"}
        gripper_target = target_deg.get("gripper")

        angles_list = [joint_targets[f"joint_{i + 1}"] for i in range(len(joint_targets))]
        self.send_joint_angles_deg(angles_list)

        if gripper_target is not None:
            self.send_gripper_finger_value(gripper_target / 100.0)

        deadline = time.perf_counter() + timeout
        while time.perf_counter() < deadline:
            fb = self._base_cyclic.RefreshFeedback()
            joints_deg = [fb.actuators[i].position for i in range(len(joint_targets))]
            target_list = [joint_targets[f"joint_{i + 1}"] for i in range(len(joint_targets))]
            if all(abs(j - t) < tolerance for j, t in zip(joints_deg, target_list)):
                return True
            time.sleep(0.1)

        logger.warning("home() timed out after %.1fs — target not reached", timeout)
        return False

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def read_fault_banks(
        self, feedback: BaseCyclic_pb2.Feedback | None = None
    ) -> dict:
        """
        Return fault register values from cyclic feedback.

        Returns::

            {
                "base_fault_bank_a": int,
                "base_fault_bank_b": int,
                "actuators": [
                    {"fault_bank_a": int, "fault_bank_b": int},
                    ...
                ],
            }
        """
        self._assert_connected()
        fb = feedback if feedback is not None else self._base_cyclic.RefreshFeedback()
        return {
            "base_fault_bank_a": fb.base.fault_bank_a,
            "base_fault_bank_b": fb.base.fault_bank_b,
            "actuators": [
                {
                    "fault_bank_a": act.fault_bank_a,
                    "fault_bank_b": act.fault_bank_b,
                }
                for act in fb.actuators
            ],
        }

    def read_trajectory_error_report(self) -> list[dict]:
        """
        Fetch the trajectory error report from the arm.

        Returns a list of dicts with keys ``error_identifier`` and ``message``.
        Empty list if no errors are reported.
        """
        self._assert_connected()
        try:
            report = self._base.GetTrajectoryErrorReport()
            return [
                {
                    "error_identifier": str(element.error_identifier),
                    "message": element.message,
                }
                for element in report.trajectory_error_elements
            ]
        except Exception:
            return []

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _assert_connected(self) -> None:
        if not self.is_connected:
            raise RuntimeError(
                f"KinovaClient ({self._ip}) is not connected. "
                "Call connect() first."
            )

    def _init_cyclic_command(self) -> None:
        """
        Pre-allocate the BaseCyclic_pb2.Command buffer by mirroring the
        current actuator positions from a live RefreshFeedback() call.
        Must be called after the session is established.
        """
        self._base_command = BaseCyclic_pb2.Command()
        self._base_command.frame_id = 0
        feedback = self._base_cyclic.RefreshFeedback()

        for actuator in feedback.actuators:
            act_cmd = self._base_command.actuators.add()
            act_cmd.position = actuator.position
            act_cmd.velocity = 0.0

        if (
            feedback.interconnect.gripper_feedback
            and len(feedback.interconnect.gripper_feedback.motor) > 0
        ):
            self._gripper_motor_cmd = (
                self._base_command.interconnect.gripper_command.motor_cmd.add()
            )
            self._gripper_motor_cmd.position = (
                feedback.interconnect.gripper_feedback.motor[0].position
            )
            self._gripper_motor_cmd.velocity = 100.0
            self._gripper_motor_cmd.force = 100.0
