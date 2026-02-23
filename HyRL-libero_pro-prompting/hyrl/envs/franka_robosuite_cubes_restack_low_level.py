"""Low-level Robosuite Franka environment compatible with FrankaControlApi.

This module provides a thin wrapper around Robosuite's Stack environment
that implements the same interface as FrankaPickPlaceLowLevel, making it
hot-swappable for code execution environments.
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import robosuite as suite
import viser

# Temporary viser debugging imports
import viser.extras
import viser.transforms as vtf
from robosuite.controllers.composite.composite_controller_factory import (
    load_composite_controller_config,
)
from robosuite.models.objects.primitive.box import BoxObject
from robosuite.utils.camera_utils import get_real_depth_map
from robosuite.utils.placement_samplers import ObjectPositionSampler, UniformRandomSampler

from hyrl.envs.base_env import BaseEnv
from hyrl.utils.camera_utils import obs_get_rgb
from hyrl.utils.depth_utils import depth_color_to_pointcloud

os.environ.setdefault("MUJOCO_GL", "egl")


class StackedObjectRandomSampler(ObjectPositionSampler):
    """
    Places all objects within the table uniformly random.

    Args:
        name (str): Name of this sampler.

        mujoco_objects (None or MujocoObject or list of MujocoObject): single model or list of MJCF object models

        x_range (2-array of float): Specify the (min, max) relative x_range used to uniformly place objects

        y_range (2-array of float): Specify the (min, max) relative y_range used to uniformly place objects

        rotation (None or float or Iterable):
            :`None`: Add uniform random random rotation
            :`Iterable (a,b)`: Uniformly randomize rotation angle between a and b (in radians)
            :`value`: Add fixed angle rotation

        rotation_axis (str): Can be 'x', 'y', or 'z'. Axis about which to apply the requested rotation

        ensure_object_boundary_in_range (bool):
            :`True`: The center of object is at position:
                 [uniform(min x_range + radius, max x_range - radius)], [uniform(min x_range + radius, max x_range - radius)]
            :`False`:
                [uniform(min x_range, max x_range)], [uniform(min x_range, max x_range)]

        ensure_valid_placement (bool): If True, will check for correct (valid) object placements

        reference_pos (3-array): global (x,y,z) position relative to which sampling will occur

        z_offset (float): Add a small z-offset to placements. This is useful for fixed objects
            that do not move (i.e. no free joint) to place them above the table.
    """

    def __init__(
        self,
        name,
        mujoco_objects=None,
        x_range=(0, 0),
        y_range=(0, 0),
        rotation=None,
        rotation_axis="z",
        ensure_object_boundary_in_range=True,
        ensure_valid_placement=True,
        reference_pos=(0, 0, 0),
        z_offset=0.0,
        rng=None,
    ):
        self.x_range = x_range
        self.y_range = y_range
        self.rotation = rotation
        self.rotation_axis = rotation_axis

        super().__init__(
            name=name,
            mujoco_objects=mujoco_objects,
            ensure_object_boundary_in_range=ensure_object_boundary_in_range,
            ensure_valid_placement=ensure_valid_placement,
            reference_pos=reference_pos,
            z_offset=z_offset,
            rng=rng,
        )

    def _sample_x(self, object_horizontal_radius):
        """
        Samples the x location for a given object

        Args:
            object_horizontal_radius (float): Radius of the object currently being sampled for

        Returns:
            float: sampled x position
        """
        minimum, maximum = self.x_range
        if self.ensure_object_boundary_in_range:
            minimum += object_horizontal_radius
            maximum -= object_horizontal_radius
        return self.rng.uniform(high=maximum, low=minimum)

    def _sample_y(self, object_horizontal_radius):
        """
        Samples the y location for a given object

        Args:
            object_horizontal_radius (float): Radius of the object currently being sampled for

        Returns:
            float: sampled y position
        """
        minimum, maximum = self.y_range
        if self.ensure_object_boundary_in_range:
            minimum += object_horizontal_radius
            maximum -= object_horizontal_radius
        return self.rng.uniform(high=maximum, low=minimum)

    def _sample_quat(self):
        """
        Samples the orientation for a given object

        Returns:
            np.array: sampled object quaternion in (w,x,y,z) form

        Raises:
            ValueError: [Invalid rotation axis]
        """
        if self.rotation is None:
            rot_angle = self.rng.uniform(high=2 * np.pi, low=0)
        elif isinstance(self.rotation, collections.abc.Iterable):
            rot_angle = self.rng.uniform(high=max(self.rotation), low=min(self.rotation))
        else:
            rot_angle = self.rotation

        # Return angle based on axis requested
        if self.rotation_axis == "x":
            return np.array([np.cos(rot_angle / 2), np.sin(rot_angle / 2), 0, 0])
        elif self.rotation_axis == "y":
            return np.array([np.cos(rot_angle / 2), 0, np.sin(rot_angle / 2), 0])
        elif self.rotation_axis == "z":
            return np.array([np.cos(rot_angle / 2), 0, 0, np.sin(rot_angle / 2)])
        else:
            # Invalid axis specified, raise error
            raise ValueError(
                f"Invalid rotation axis specified. Must be 'x', 'y', or 'z'. Got: {self.rotation_axis}"
            )

    def sample(self, fixtures=None, reference=None, on_top=True):
        """
        Uniformly sample relative to this sampler's reference_pos or @reference (if specified).

        Args:
            fixtures (dict): dictionary of current object placements in the scene as well as any other relevant
                obstacles that should not be in contact with newly sampled objects. Used to make sure newly
                generated placements are valid. Should be object names mapped to (pos, quat, MujocoObject)

            reference (str or 3-tuple or None): if provided, sample relative placement. Can either be a string, which
                corresponds to an existing object found in @fixtures, or a direct (x,y,z) value. If None, will sample
                relative to this sampler's `'reference_pos'` value.

            on_top (bool): if True, sample placement on top of the reference object. This corresponds to a sampled
                z-offset of the current sampled object's bottom_offset + the reference object's top_offset
                (if specified)

        Return:
            dict: dictionary of all object placements, mapping object_names to (pos, quat, obj), including the
                placements specified in @fixtures. Note quat is in (w,x,y,z) form

        Raises:
            RandomizationError: [Cannot place all objects]
            AssertionError: [Reference object name does not exist, invalid inputs]
        """
        # Standardize inputs
        placed_objects = {} if fixtures is None else copy(fixtures)
        if reference is None:
            base_offset = self.reference_pos
        elif type(reference) is str:
            assert reference in placed_objects, (
                f"Invalid reference received. Current options are: {placed_objects.keys()}, requested: {reference}"
            )
            ref_pos, _, ref_obj = placed_objects[reference]
            base_offset = np.array(ref_pos)
            if on_top:
                base_offset += np.array((0, 0, ref_obj.top_offset[-1]))
        else:
            base_offset = np.array(reference)
            assert base_offset.shape[0] == 3, (
                f"Invalid reference received. Should be (x,y,z) 3-tuple, but got: {base_offset}"
            )

        def _location_valid(object_x, object_y, object_z, horizontal_radius, bottom_offset):
            if not self.ensure_valid_placement:
                return True
            for (x, y, z), _, other_obj in placed_objects.values():
                if (
                    np.linalg.norm((object_x - x, object_y - y))
                    <= other_obj.horizontal_radius + horizontal_radius
                ) and (object_z - z <= other_obj.top_offset[-1] - bottom_offset[-1]):
                    return False
            return True

        mujoco_objects = list(self.mujoco_objects)

        # Special-case: place the second object directly on top of the first.
        if len(mujoco_objects) >= 2:
            first_obj = mujoco_objects[0]
            second_obj = mujoco_objects[1]

            # Make sure these objects haven't already been sampled
            assert first_obj.name not in placed_objects, (
                f"Object '{first_obj.name}' has already been sampled!"
            )
            assert second_obj.name not in placed_objects, (
                f"Object '{second_obj.name}' has already been sampled!"
            )

            first_hr = first_obj.horizontal_radius
            first_bo = first_obj.bottom_offset
            second_hr = second_obj.horizontal_radius
            second_bo = second_obj.bottom_offset

            success = False
            for _ in range(5000):  # retries for the joint placement of (first, second)
                # --- sample the first object with the existing uniform strategy ---
                object_x = self._sample_x(first_hr) + base_offset[0]
                object_y = self._sample_y(first_hr) + base_offset[1]
                object_z = self.z_offset + base_offset[2]
                if on_top:
                    object_z -= first_bo[-1]

                if not _location_valid(object_x, object_y, object_z, first_hr, first_bo):
                    continue

                quat1 = self._sample_quat()
                if hasattr(first_obj, "init_quat"):
                    quat1 = quat_multiply(quat1, first_obj.init_quat)
                pos1 = (object_x, object_y, object_z)
                placed_objects[first_obj.name] = (pos1, quat1, first_obj)

                # --- force the second object to sit on top of the first ---
                # Use object offsets if available, and add a small gap (>= 0.05) to avoid "touching counts as overlap".
                z_gap = max(float(self.z_offset), 0.01)
                object2_x = object_x - 0.01
                object2_y = object_y
                object2_z = object_z + first_obj.top_offset[-1] - second_bo[-1] + z_gap

                if not _location_valid(object2_x, object2_y, object2_z, second_hr, second_bo):
                    # remove the first object and resample
                    placed_objects.pop(first_obj.name, None)
                    continue

                quat2 = self._sample_quat()
                if hasattr(second_obj, "init_quat"):
                    quat2 = quat_multiply(quat2, second_obj.init_quat)
                pos2 = (object2_x, object2_y, object2_z)
                placed_objects[second_obj.name] = (pos2, quat2, second_obj)

                success = True
                break

            if not success:
                raise RandomizationError("Cannot place all objects ):")

            # Sample any remaining objects (3rd and onward) with the original strategy
            remaining_objects = mujoco_objects[2:]
        else:
            remaining_objects = mujoco_objects

        # Sample pos and quat for all remaining objects assigned to this sampler
        for obj in remaining_objects:
            # First make sure the currently sampled object hasn't already been sampled
            assert obj.name not in placed_objects, f"Object '{obj.name}' has already been sampled!"

            horizontal_radius = obj.horizontal_radius
            bottom_offset = obj.bottom_offset
            success = False
            for _ in range(5000):  # 5000 retries
                object_x = self._sample_x(horizontal_radius) + base_offset[0]
                object_y = self._sample_y(horizontal_radius) + base_offset[1]
                object_z = self.z_offset + base_offset[2]
                if on_top:
                    object_z -= bottom_offset[-1]

                if _location_valid(object_x, object_y, object_z, horizontal_radius, bottom_offset):
                    # random rotation
                    quat = self._sample_quat()

                    # multiply this quat by the object's initial rotation if it has the attribute specified
                    if hasattr(obj, "init_quat"):
                        quat = quat_multiply(quat, obj.init_quat)

                    # location is valid, put the object down
                    pos = (object_x, object_y, object_z)
                    placed_objects[obj.name] = (pos, quat, obj)
                    success = True
                    break

            if not success:
                raise RandomizationError("Cannot place all objects ):")

        return placed_objects


class FrankaRobosuiteCubesRestackLowLevel(BaseEnv):
    """Robosuite Franka Stack environment with FrankaPickPlaceLowLevel-compatible interface.

    This wrapper provides the same control interface as FrankaPickPlaceLowLevel
    (move_to_joints_blocking, _set_gripper, _step_once) but uses Robosuite's
    Stack environment as the backend.
    """

    def __init__(
        self,
        controller_cfg: str = "hyrl/integrations/robosuite/controllers/config/robots/panda_joint_ctrl.json",
        max_steps: int = 1500,
        seed: int | None = None,
        viser_debug: bool = False,  # TODO: move the viser visualization manager into a separate class, low level env agnostic
        privileged: bool = False,
        enable_render: bool = False,
    ) -> None:
        super().__init__()
        self.controller_cfg = controller_cfg
        self.max_steps = max_steps
        self.save_camera_name = "robot0_robotview"
        self.render_camera_names = [self.save_camera_name]
        self.segmentation_level = "instance"

        self._render_width = 512
        self._render_height = 512

        self.cube_A_length = 0.02
        self.cube_B_length = 0.02

        # Initialize Robosuite environment
        if privileged:
            if not enable_render:
                self.render_camera_names = []
                self.robosuite_env = suite.environments.manipulation.stack.Stack(
                    robots=["Panda"],
                    use_camera_obs=False,
                    has_renderer=False,
                    has_offscreen_renderer=False,
                    camera_names=self.render_camera_names,
                    renderer="mujoco",
                    reward_shaping=True,
                    camera_heights=self._render_height,
                    camera_widths=self._render_width,
                    controller_configs=load_composite_controller_config(
                        controller=self.controller_cfg
                    ),
                    horizon=max_steps,
                    cube_A_length=self.cube_A_length,
                    cube_B_length=self.cube_B_length,
                )
            else:
                self.robosuite_env = suite.environments.manipulation.stack.Stack(
                    robots=["Panda"],
                    has_renderer=True,
                    has_offscreen_renderer=True,
                    camera_names=self.render_camera_names,
                    renderer="mujoco",
                    camera_heights=self._render_height,
                    camera_widths=self._render_width,
                    controller_configs=load_composite_controller_config(
                        controller=self.controller_cfg
                    ),
                    horizon=max_steps,
                    reward_shaping=True,
                    cube_A_length=self.cube_A_length,
                    cube_B_length=self.cube_B_length,
                )
        else:
            self.robosuite_env = suite.environments.manipulation.stack.Stack(
                robots=["Panda"],
                has_renderer=True,
                has_offscreen_renderer=True,
                camera_names=self.render_camera_names,
                # camera_segmentations=self.segmentation_level,
                camera_depths=True,
                renderer="mujoco",
                camera_heights=self._render_height,
                camera_widths=self._render_width,
                controller_configs=load_composite_controller_config(controller=self.controller_cfg),
                horizon=max_steps,
                reward_shaping=True,
                cube_A_length=self.cube_A_length,
                cube_B_length=self.cube_B_length,
            )

        self.robosuite_env.cubeA = BoxObject(
            name="cubeA",
            size=[self.cube_A_length, self.cube_A_length, self.cube_A_length],
            rgba=[1, 0, 0, 1],
        )
        self.robosuite_env.cubeB = BoxObject(
            name="cubeB",
            size=[self.cube_B_length, self.cube_B_length, self.cube_B_length],
            rgba=[0, 1, 0, 1],
        )
        cubes = [self.robosuite_env.cubeA, self.robosuite_env.cubeB]

        self.robosuite_env.placement_initializer = StackedObjectRandomSampler(
            name="ObjectSampler",
            mujoco_objects=cubes,
            x_range=[-0.12, 0.16],
            y_range=[-0.12, 0.12],
            rotation=None,
            ensure_object_boundary_in_range=False,
            ensure_valid_placement=True,
            reference_pos=self.robosuite_env.table_offset,
            z_offset=0.01,
            rng=self.robosuite_env.rng,
        )

        # State tracking
        self._step_count = 0
        self._sim_step_count = 0
        self._rng = np.random.default_rng(seed)

        # Video capture
        self._record_frames = False
        self._frame_buffer: list[np.ndarray] = []
        self._subsample_rate = 5

        # Robot link indices for transforms
        self.gripper_metric_length = 0.04
        self.base_link_idx = self.robosuite_env.sim.model.body_name2id("fixed_mount0_base")
        self.gripper_link_idx = self.robosuite_env.sim.model.body_name2id("gripper0_right_eef")

        self.base_link_wxyz_xyz = np.concatenate(
            [
                self.robosuite_env.sim.data.xquat[self.base_link_idx],
                self.robosuite_env.sim.data.xpos[self.base_link_idx],
            ]
        )

        self.gripper_link_wxyz_xyz = np.concatenate(
            [
                self.robosuite_env.sim.data.xquat[self.gripper_link_idx],
                self.robosuite_env.sim.data.xpos[self.gripper_link_idx],
            ]
        )

        # Control state
        self._current_joints = np.zeros(7, dtype=np.float64)
        self._gripper_fraction = 1.0  # 1.0 = open, 0.0 = closed

        # Temporary viser debugging
        if viser_debug:
            self.viser_server = viser.ViserServer()

            self.pyroki_ee_frame_handle = None
            self.mjcf_ee_frame_handle = None
            self.urdf_vis = None
            self.viser_img_handle = None
            self.image_frustum_handle = None
            self.gripper_metric_length = 0.0584
            self.cube_points = None
            self.cube_color = None
            self.cube_center = None
            self.cube_rot = None

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        self.robosuite_env.reset()
        # Adjust initial orientation
        self.robosuite_env.sim.data.qpos[6] -= np.pi

        self._step_count = 0
        self._sim_step_count = 0

        robosuite_obs = self.robosuite_env._get_observations()
        self._current_joints = np.array(robosuite_obs["robot0_joint_pos"], dtype=np.float64)
        # We do this because for some reason modifying qpos does not update robot0_joint_pos
        self._current_joints[6] -= np.pi

        obs = self.get_observation()
        self.gripper_link_wxyz_xyz = np.concatenate(
            [
                self.robosuite_env.sim.data.xquat[self.gripper_link_idx],
                self.robosuite_env.sim.data.xpos[self.gripper_link_idx],
            ]
        )
        self.robosuite_env.cubeA = BoxObject(
            name="cubeA",
            size=[self.cube_A_length, self.cube_A_length, self.cube_A_length],
            rgba=[1, 0, 0, 1],
        )
        self.robosuite_env.cubeB = BoxObject(
            name="cubeB",
            size=[self.cube_B_length, self.cube_B_length, self.cube_B_length],
            rgba=[0, 1, 0, 1],
        )

        # Settle the environment
        for _ in range(50):
            self.robosuite_env.sim.forward()
            self.robosuite_env.sim.step()
            self._set_gripper(1.0)

        info = {
            "task_prompt": "Place the primary cube on top of the secondary cube. Quaternions are WXYZ."
        }
        return obs, info

    def step(self, action: Any) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        """Low-level step - not typically called directly in code execution mode."""
        self._step_count += 1
        # This is a fallback; normally FrankaControlApi methods are used
        obs = self.get_observation()
        reward = self.compute_reward()
        terminated = False
        truncated = self._step_count >= self.max_steps
        info: dict[str, Any] = {}
        return obs, reward, terminated, truncated, info

    # ----------------------- FrankaControlApi Interface -----------------------

    def move_to_joints_blocking(
        self, joints: np.ndarray, *, tolerance: float = 0.02, max_steps: int = 100
    ) -> None:
        """Move to target joint positions using Robosuite's controller.

        Args:
            joints: (7,) target joint positions in radians
            tolerance: Position tolerance for convergence
            max_steps: Maximum simulation steps to reach target
        """
        target = np.asarray(joints, dtype=np.float64).reshape(7)
        self._current_joints = target

        steps = 0
        while steps < max_steps:
            # if self._sim_step_count >= self.max_steps:
            #     raise ValueError(f"Max steps reached: {self._sim_step_count} in move_to_joints_blocking")
            # Get current joint positions
            robosuite_obs = self.robosuite_env._get_observations()
            current = np.array(robosuite_obs["robot0_joint_pos"], dtype=np.float64)

            # Check convergence
            error = np.linalg.norm(current - target)
            if error < tolerance:
                break

            # Build Robosuite action: [7 joint positions + 2 gripper controls]
            action = np.concatenate([target, [self._gripper_fraction, self._gripper_fraction]])
            # Map gripper: 1.0 (open) -> -1.0, 0.0 (closed) -> 1.0
            action[-2:] = 1.0 - action[-2:] * 2.0

            # Step the environment (use first 7 joint actions + gripper)
            if self._record_frames and self._sim_step_count % self._subsample_rate == 0:
                self.robosuite_env.step(action[:-1])
            else:
                self.robosuite_env.step(action[:-1], skip_render_images=True)

            if hasattr(self, "viser_server"):
                self._update_viser_server()

            if self._record_frames and self._sim_step_count % self._subsample_rate == 0:
                self._record_frame()

            steps += 1
            self._sim_step_count += 1

    def _set_gripper(self, fraction: float) -> None:
        """Set gripper opening fraction.

        Args:
            fraction: 0.0 (closed) to 1.0 (open)
        """
        self._gripper_fraction = float(np.clip(fraction, 0.0, 1.0))

    def _step_once(self) -> None:
        """Execute one simulation step with current control state."""
        # if self._sim_step_count >= self.max_steps:
        #     raise ValueError(f"Max steps reached: {self._sim_step_count} in _step_once")
        # Build action from current state
        action = np.concatenate(
            [self._current_joints, [self._gripper_fraction, self._gripper_fraction]]
        )
        # Map gripper: 1.0 (open) -> -1.0, 0.0 (closed) -> 1.0
        action[-2:] = 1.0 - action[-2:] * 2.0

        if self._record_frames and self._sim_step_count % self._subsample_rate == 0:
            self.robosuite_env.step(action[:-1])
        else:
            self.robosuite_env.step(action[:-1], skip_render_images=True)

        self.gripper_link_wxyz_xyz = np.concatenate(
            [
                self.robosuite_env.sim.data.xquat[self.gripper_link_idx],
                self.robosuite_env.sim.data.xpos[self.gripper_link_idx],
            ]
        )
        if hasattr(self, "viser_server"):
            self._update_viser_server()

        if self._record_frames and self._sim_step_count % self._subsample_rate == 0:
            self._record_frame()
        self._sim_step_count += 1

    def _cube_pose_dict(self, robosuite_obs: dict[str, Any]) -> dict[str, list[float]]:
        """Get cube poses in robot base frame.

        Returns:
            Dict with "primary" and "secondary" keys, each containing
            [x, y, z, qw, qx, qy, qz] (7-element list)
        """
        # robosuite_obs = self.robosuite_env._get_observations()

        # Get transforms
        base_link_wxyz_xyz = np.concatenate(
            [
                self.robosuite_env.sim.data.xquat[self.base_link_idx],
                self.robosuite_env.sim.data.xpos[self.base_link_idx],
            ]
        )

        # Transform cubes to robot base frame
        cubeA_world = vtf.SE3(
            wxyz_xyz=np.concatenate([robosuite_obs["cubeA_quat"], robosuite_obs["cubeA_pos"]])
        )
        cubeB_world = vtf.SE3(
            wxyz_xyz=np.concatenate([robosuite_obs["cubeB_quat"], robosuite_obs["cubeB_pos"]])
        )

        base_transform = vtf.SE3(wxyz_xyz=base_link_wxyz_xyz).inverse()
        cubeA_robot_base = base_transform @ cubeA_world
        cubeB_robot_base = base_transform @ cubeB_world

        return {
            "primary": [
                float(x)
                for x in np.concatenate(
                    [cubeA_robot_base.translation(), cubeA_robot_base.rotation().wxyz]
                )
            ],
            "secondary": [
                float(x)
                for x in np.concatenate(
                    [cubeB_robot_base.translation(), cubeB_robot_base.rotation().wxyz]
                )
            ],
        }

    def compute_reward(self) -> float:
        """Compute dense stacking reward.

        Returns:
            float: reward value
        """

        if self.robosuite_env.reward(action=None) > 0.4:
            # Secondary check to make sure both cubes are not up in the air
            robosuite_obs = self.robosuite_env._get_observations()
            pose_dict = self._cube_pose_dict(robosuite_obs)
            cube_pose_array = np.stack(
                [
                    np.asarray(pose_dict["primary"], dtype=np.float32),
                    np.asarray(pose_dict["secondary"], dtype=np.float32),
                ],
                axis=0,
            )
            if cube_pose_array[0, 2] > 0.04 and cube_pose_array[1, 2] > 0.04:
                return 0.0
            else:
                return self.robosuite_env.reward(action=None)
        else:
            return self.robosuite_env.reward(action=None)

    def task_completed(self) -> bool:
        """Compute if the task is completed."""
        if self.robosuite_env._check_success():
            # Secondary check to make sure both cubes are not up in the air
            robosuite_obs = self.robosuite_env._get_observations()
            pose_dict = self._cube_pose_dict(robosuite_obs)
            cube_pose_array = np.stack(
                [
                    np.asarray(pose_dict["primary"], dtype=np.float32),
                    np.asarray(pose_dict["secondary"], dtype=np.float32),
                ],
                axis=0,
            )
            if cube_pose_array[0, 2] > 0.04 and cube_pose_array[1, 2] > 0.04:
                return False
            else:
                return True
        else:
            return False

    def get_observation(self) -> dict[str, Any]:
        """Get observation in FrankaPickPlaceLowLevel format."""
        robosuite_obs = self.robosuite_env._get_observations()
        pose_dict = self._cube_pose_dict(robosuite_obs)
        cube_pose_array = np.stack(
            [
                np.asarray(pose_dict["primary"], dtype=np.float32),
                np.asarray(pose_dict["secondary"], dtype=np.float32),
            ],
            axis=0,
        )

        robosuite_obs["cube_poses"] = {
            "primary": cube_pose_array[0],
            "secondary": cube_pose_array[1],
        }

        for camera_name in self.render_camera_names:
            if camera_name not in robosuite_obs:
                robosuite_obs[camera_name] = {}

            cam_world_wxyz_xyz = np.concatenate(
                [
                    vtf.SO3.from_matrix(
                        self.robosuite_env.sim.data.get_camera_xmat(camera_name)
                    ).wxyz,
                    self.robosuite_env.sim.data.get_camera_xpos(camera_name),
                ]
            )
            cam_robot_tf = (
                (
                    vtf.SE3(wxyz_xyz=self.base_link_wxyz_xyz).inverse()
                    @ vtf.SE3(wxyz_xyz=cam_world_wxyz_xyz)
                )
                @ vtf.SE3.from_rotation_and_translation(
                    rotation=vtf.SO3.from_rpy_radians(0.0, np.pi, 0.0),
                    translation=np.array([0, 0, 0]),
                )
                @ vtf.SE3.from_rotation_and_translation(
                    rotation=vtf.SO3.from_rpy_radians(0.0, 0.0, np.pi),
                    translation=np.array([0, 0, 0]),
                )
            )

            robosuite_obs[camera_name]["pose"] = np.concatenate(
                [
                    cam_robot_tf.translation(),
                    cam_robot_tf.rotation().wxyz,
                ]
            )
            robosuite_obs[camera_name]["pose_mat"] = cam_robot_tf.as_matrix()

            cam_id = self.robosuite_env.sim.model.camera_name2id(camera_name)
            fovy = self.robosuite_env.sim.model.cam_fovy[cam_id]
            f = 0.5 * self._render_height / np.tan(fovy * np.pi / 360.0)

            K = np.array(
                [[f, 0, 0.5 * self._render_width], [0, f, 0.5 * self._render_height], [0, 0, 1]]
            )
            robosuite_obs[camera_name]["intrinsics"] = K

            robosuite_obs[camera_name]["images"] = {}
            if camera_name + "_image" in robosuite_obs:
                robosuite_obs[camera_name]["images"]["rgb"] = robosuite_obs[camera_name + "_image"][
                    ::-1
                ]
            if camera_name + "_depth" in robosuite_obs:
                # converts openGL z buffer to metric
                depth_metric = get_real_depth_map(
                    self.robosuite_env.sim, robosuite_obs[camera_name + "_depth"][::-1]
                )

                robosuite_obs[camera_name]["images"]["depth"] = depth_metric
            if camera_name + "_segmentation_" + self.segmentation_level in robosuite_obs:
                robosuite_obs[camera_name]["images"]["segmentation"] = robosuite_obs[
                    camera_name + "_segmentation_" + self.segmentation_level
                ][::-1]

        gripper_robot_base = (
            vtf.SE3(wxyz_xyz=self.base_link_wxyz_xyz).inverse()
            @ vtf.SE3(wxyz_xyz=self.gripper_link_wxyz_xyz)
            @ vtf.SE3.from_rotation_and_translation(
                rotation=vtf.SO3.from_rpy_radians(0.0, 0.0, np.pi / 2.0),
                translation=np.array([0, 0, -0.107]),
            )
        )

        robosuite_obs["robot_joint_pos"] = np.concatenate(
            [
                robosuite_obs["robot0_joint_pos"],
                [robosuite_obs["robot0_gripper_qpos"][0] / self.gripper_metric_length],
            ]
        )

        robosuite_obs["robot_cartesian_pos"] = np.concatenate(
            [
                gripper_robot_base.translation(),
                gripper_robot_base.rotation().wxyz,
                [robosuite_obs["robot0_gripper_qpos"][0] / self.gripper_metric_length],
            ]
        )

        return robosuite_obs

    # ------------------------- Video Capture -------------------------

    def enable_video_capture(self, enabled: bool = True, *, clear: bool = True) -> None:
        self._record_frames = enabled
        if clear:
            self._frame_buffer.clear()
        if enabled:
            self._record_frame()

    def get_video_frames(self, *, clear: bool = False) -> list[np.ndarray]:
        frames = [frame.copy() for frame in self._frame_buffer]
        if clear:
            self._frame_buffer.clear()
        return frames

    def _record_frame(self) -> None:
        if not self._record_frames:
            return

        frame = self.robosuite_env.sim.render(
            camera_name=self.save_camera_name,
            width=self._render_width,
            height=self._render_height,
            depth=False,
        )
        self._frame_buffer.append(frame[::-1])  # Flip vertically

    def render(self, mode: str = "rgb_array") -> np.ndarray:  # type: ignore[override]
        if mode != "rgb_array":
            raise ValueError("Only rgb_array render mode is supported")
        frame = self.robosuite_env.sim.render(
            camera_name=self.save_camera_name,
            width=self._render_width,
            height=self._render_height,
            depth=False,
        )
        return frame[::-1]

    # Temporary viser debugging
    def _update_viser_server(
        self,
    ) -> None:
        obs = self.get_observation()
        if self.viser_server is not None:
            self._viser_init_check()

            # action_joint = action["arm"]["joint_pos"]
            # action_cartesian = action["arm"]["cartesian_pos"][:-1]

            # obs_joint = obs["robot_joint_pos"]
            obs_cartesian = obs["robot_cartesian_pos"][:-1]

            # action_joint_copy = action_joint.copy()
            # action_joint_copy[-1] /= self.gripper_metric_length

            # self.urdf_vis.update_cfg(action_joint_copy)
            # self.urdf_mj_vis.update_cfg(obs_joint)

            # self.pyroki_ee_frame_handle.position = action_cartesian[:3]
            # self.pyroki_ee_frame_handle.wxyz = action_cartesian[3:]

            self.mjcf_ee_frame_handle.position = obs_cartesian[:3]
            self.mjcf_ee_frame_handle.wxyz = obs_cartesian[3:]

            rbg_imgs = obs_get_rgb(obs)
            # if len(rbg_imgs.keys()) > 0:
            for image_key in rbg_imgs:
                self.viser_img_handle.image = rbg_imgs[image_key]

                if "pose" in obs[image_key]:
                    self.image_frustum_handle.position = obs[image_key]["pose"][:3]
                    self.image_frustum_handle.wxyz = obs[image_key]["pose"][3:]
                    self.image_frustum_handle.image = rbg_imgs[image_key]
                else:
                    self.image_frustum_handle.visible = False

            # Temporary hardcode to visualise some stuff for debugging
            if "depth" in obs["robot0_robotview"]["images"]:
                points, colors = depth_color_to_pointcloud(
                    obs["robot0_robotview"]["images"]["depth"][:, :, 0],
                    rbg_imgs["robot0_robotview"],
                    obs["robot0_robotview"]["intrinsics"],
                )
                self.viser_server.scene.add_point_cloud(
                    "robot0_robotview/point_cloud",
                    points,
                    colors,
                    point_size=0.001,
                    point_shape="square",
                )

            if self.cube_center is not None and self.cube_rot is not None:
                self.viser_server.scene.add_frame(
                    "robot0_robotview/cube_frame",
                    position=self.cube_center,
                    wxyz=vtf.SO3.from_matrix(self.cube_rot).wxyz,
                    axes_length=0.05,
                    axes_radius=0.005,
                )

            if self.cube_points is not None and self.cube_color is not None:
                self.viser_server.scene.add_point_cloud(
                    "robot0_robotview/cube_point_cloud",
                    self.cube_points,
                    self.cube_color,
                    point_size=0.001,
                    point_shape="square",
                )

            if hasattr(self, "grasp_sample") and self.grasp_sample is not None:
                grasp = self.grasp_sample[np.argmax(self.grasp_scores)]

                grasp_tf = vtf.SE3.from_matrix(grasp) @ vtf.SE3.from_translation(
                    np.array([0, 0, 0.1])
                )
                self.grasp_mesh_handle = self.viser_server.scene.add_frame(
                    "robot0_robotview/grasp",
                    position=grasp_tf.wxyz_xyz[-3:],
                    wxyz=grasp_tf.wxyz_xyz[:4],
                    axes_length=0.05,
                    axes_radius=0.0015,
                )

    def update_viser_image(self, frame: np.ndarray) -> None:
        if self.viser_server is None:
            return
        self._viser_init_check()
        if self.viser_img_handle is not None:
            self.viser_img_handle.image = frame

    def _viser_init_check(self) -> None:
        if self.viser_server is None:
            return

        if self.mjcf_ee_frame_handle is None:
            self.mjcf_ee_frame_handle = self.viser_server.scene.add_frame(
                "/panda_ee_target_mjcf", axes_length=0.15, axes_radius=0.005
            )

        if self.viser_img_handle is None:
            img_init = np.zeros((480, 640, 3), dtype=np.uint8)
            self.viser_img_handle = self.viser_server.gui.add_image(img_init, label="Mujoco render")

        if self.image_frustum_handle is None:
            self.image_frustum_handle = self.viser_server.scene.add_camera_frustum(
                name="robot0_robotview",
                position=(0, 0, 0),
                wxyz=(1, 0, 0, 0),
                fov=1.0,
                aspect=self._render_width / self._render_height,
                scale=0.05,
            )


__all__ = ["FrankaRobosuiteCubesLowLevel"]
