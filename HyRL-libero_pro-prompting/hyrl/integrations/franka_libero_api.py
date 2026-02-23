import pathlib
import time
#New Additions for llm continual memory
import ast
import json
import os
import types
import textwrap
from datetime import datetime
#
from typing import Any

import numpy as np
import open3d as o3d
import viser.transforms as vtf
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation as SciRotation

from hyrl.envs.base_env import (
    BaseEnv,
)
from hyrl.integrations.base_api import ApiBase
from hyrl.integrations.grasp_graspnet import init_contact_graspnet, init_contact_graspnet_point_clouds
from hyrl.integrations.molmo import init_molmo
from hyrl.integrations.sam2 import init_sam2_point_prompt
from hyrl.integrations.sam3 import init_sam3, init_sam3_point_prompt
from hyrl.utils.camera_utils import obs_get_rgb
from hyrl.utils.depth_utils import (
    deproject_pixel_to_camera,
    depth_color_to_pointcloud,
    depth_to_pointcloud,
    depth_to_rgb,
)
from hyrl.integrations.franka_libero_privileged_api import FrankaLiberoPrivilegedApi
from hyrl.integrations.curobo_api import (
    create_curobo_world_from_depth,
    create_curobo_world_from_depth_full,
    create_curobo_world_from_depth_with_object,
    create_curobo_world_from_pointcloud,
    plan_to_grasp_poses,
    plan_with_grasped_object,
    robot_joint_position_to_ee_pose,
)

from sklearn.cluster import DBSCAN
#New Additions for llm continual memory
from hyrl.integrations.skill_file_manager import SkillFileManager
from hyrl.integrations.common_mistake_tracker import CommonMistakeTracker
# ------------------------------- Control API ------------------------------
class FrankaLiberoApi(FrankaLiberoPrivilegedApi):
    """Robot control helpers for Franka.

    Functions:
      - get_object_pose(object_name: str) -> (position: np.ndarray, quaternion_wxyz: np.ndarray):
      - sample_grasp_pose(object_name: str) -> (position: np.ndarray, quaternion_wxyz: np.ndarray):
      - get_grasp_poses(object_name: str, top_k: int) -> (positions, quaternions, scores):
      - get_ee_pose() -> (position: np.ndarray, quaternion_wxyz: np.ndarray):
      - goto_pose(position: np.ndarray, quaternion_wxyz: np.ndarray, z_approach: float = 0.0) -> None
      - open_gripper() -> None
      - close_gripper() -> None
      - update_curobo_world(...) -> WorldConfig
      - plan_grasp_trajectory(object_name: str, object_mask=..., grasp_poses=..., ...) -> (success, joint_trajectory, goalset_index)
      - execute_joint_trajectory(joint_trajectory: np.ndarray, ...) -> None
      - update_curobo_world_with_object(object_name: str, object_mask=..., ...) -> WorldConfig
      - plan_with_grasped_object(target_pose: tuple, object_name: str, object_mask=..., ...) -> (success, joint_trajectory)
    """

    def __init__(self, env: BaseEnv, use_sam3: bool = True) -> None:
        super().__init__(env)
        # Initialize perception models for non-privileged API
        self.use_sam3 = use_sam3
        if self.use_sam3:
            self.sam3_seg_fn = init_sam3()
            self.sam3_point_prompt_fn = init_sam3_point_prompt()
        else:
            self.sam2_point_prompt_fn = init_sam2_point_prompt()
        self.molmo_point_fn = init_molmo()
        self.grasp_net_plan_fn = init_contact_graspnet()
        # used for multiview grasps
        self.grasp_net_plan_point_clouds_fn = init_contact_graspnet_point_clouds()
        self.camera_name = "agentview"
        self.wrist_camera_name = "robot0_eye_in_hand"
        self._curobo_world_config = None
                # Skill file management, New Additions
        self._skill_manager = SkillFileManager(
            file_path=os.path.abspath(__file__),
            class_name="FrankaLiberoApi",
        )
        self._dynamic_skills: dict[str, Any] = {}
        self._model_query_fn = None  # Set via set_model_query_fn()
        self._load_learned_skills()
                # Common mistake / success tracker
        self._mistake_tracker = CommonMistakeTracker()


    def functions(self) -> dict[str, Any]:
        fns = {
            "get_object_pose": self.get_object_pose,
            "sample_grasp_pose": self.sample_grasp_pose,
            "get_ee_pose": self.get_ee_pose,
            "goto_pose": self.goto_pose,
            "open_gripper": self.open_gripper,
            "close_gripper": self.close_gripper,
            ###### CuRobo functions ######
            "get_grasp_poses": self.get_grasp_poses,
            "goto_pose_interactive_cartesian": self.goto_pose_interactive_cartesian,
            # "create_curobo_world_from_depth": self.create_curobo_world_from_depth,
            # "create_curobo_world_from_pointcloud": self.create_curobo_world_from_pointcloud,
            # "create_curobo_world_from_observation": self.create_curobo_world_from_observation,
            "plan_grasp_trajectory": self.plan_grasp_trajectory,
            # "update_curobo_world": self.update_curobo_world,
            "execute_joint_trajectory": self.execute_joint_trajectory,
            "get_object_mask": self.get_object_mask,
            # "save_curobo_debug_data": self.save_curobo_debug_data,
            # "update_curobo_world_with_object": self.update_curobo_world_with_object,
            "plan_with_grasped_object": self.plan_with_grasped_object,
            ###### Multiview functions ######
            "multiview_segment_text_prompt": self.multiview_segment_text_prompt,
            "segment_sam3_point_prompt": self.segment_sam3_point_prompt,
            "segment_sam3_text_prompt": self.segment_sam3_text_prompt,
            "point_prompt_molmo": self.point_prompt_molmo,
            "depth_to_pointcloud": depth_to_pointcloud,
            "get_observation": self.get_observation,
            ###### Skill management functions ######
            ###### Skill management functions ######
            "add_skill": self.add_skill,
            "add_general_skill": self.add_general_skill,       # NEW
            "update_skill": self.update_skill,
            "get_skill": self.get_skill,
            "list_skills": self.list_skills,
            "add_skill_note": self.add_skill_note,
            ###### Mistake tracking & success recording ######
            "record_mistake": self.record_mistake,
            "record_task_success": self.record_task_success,
            "get_scenario_briefing": self.get_scenario_briefing,
            "get_common_mistakes": self.get_common_mistakes,
            "resolve_mistake": self.resolve_mistake,
            "list_scenarios": self.list_tracked_scenarios,
            "search_mistakes": self.search_past_mistakes,
            "build_skill_from_success": self.build_skill_from_success,
            "build_skill_from_prompt": self.build_skill_from_prompt,           # NEW
            "refine_skills_from_experience": self.refine_skills_from_experience, # NEW
        }
        fns.update(self._dynamic_skills)
        return fns

    def get_ee_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the current end-effector (panda_hand) pose in the robot/world frame.

        This uses CuRobo FK on the current observed joint positions.

        Returns:
            position: (3,) XYZ in meters.
            quaternion_wxyz: (4,) WXYZ unit quaternion.
        """
        obs = self._env.get_observation()
        q = np.asarray(obs["robot_joint_pos"], dtype=np.float64)
        pos, quat = robot_joint_position_to_ee_pose(q, ee_link_name="panda_hand")
        return pos, quat

    def get_object_pose(self, object_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Get the pose of an object in the environment from a natural language description.
        The quaternion from get_object_pose may be unreliable, so disregard it and use the grasp pose quaternion OR (0, 0, 1, 0) wxyz as the gripper down orientation if using this for placement position.
        It is possible that get_object_pose is sometimes be unreliable and return None for both position and quaternion.

        Args:
            object_name: The name of the object to get the pose of, in underscore separated lowercase words.

        Returns:
            position: (3,) XYZ in meters.
            quaternion_wxyz: (4,) WXYZ unit quaternion.
        """
        start_time = time.time()
        obs = self._env.get_observation()
        print(f"get observation in {time.time() - start_time} seconds")

        rgb_imgs = obs_get_rgb(obs)
        assert len(rgb_imgs.keys()) > 0, "No RGB images in obs"

        rgb = rgb_imgs[self.camera_name]
        pil_rgb = Image.fromarray(rgb).convert("RGB")

        mask_bool, point_px, sam_scores = self._segment_object_from_language(pil_rgb, object_name)
        if point_px is None:
            return None, None

        depth = obs[self.camera_name]["images"]["depth"][:, :, 0]
        if mask_bool.shape != depth.shape:
            raise ValueError(
                f"SAM3 mask shape {mask_bool.shape} does not match depth shape {depth.shape}"
            )

        if self._env.viser_debug:
            depth_img = depth_to_rgb(depth)
            Image.fromarray(depth_img).save("depth_image.jpg")

            mask_overlay = rgb.copy()
            mask_overlay[mask_bool] = np.array([255, 0, 0], dtype=np.uint8)
            overlay_img = Image.fromarray(mask_overlay)
            draw = ImageDraw.Draw(overlay_img)
            radius = 6
            draw.ellipse(
                [
                    point_px[0] - radius,
                    point_px[1] - radius,
                    point_px[0] + radius,
                    point_px[1] + radius,
                ],
                outline=(255, 255, 0),
                width=2,
            )
            overlay_path = pathlib.Path(f"{object_name.replace(' ', '_')}_sam3_overlay.jpg")
            overlay_img.save(overlay_path)
            # print(f"SAM2 mask scores for {object_name}: {sam_scores}")

            mask_binary_path = pathlib.Path(f"{object_name.replace(' ', '_')}_sam3_mask.png")
            Image.fromarray(mask_bool.astype(np.uint8) * 255).save(mask_binary_path)

        mask_idxs = np.where(mask_bool.flatten())
        points = depth_to_pointcloud(depth, obs[self.camera_name]["intrinsics"])[mask_idxs]

        median_depth = np.min(depth[mask_bool])
        camera_point = deproject_pixel_to_camera(
            point_px, median_depth, obs[self.camera_name]["intrinsics"]
        )
        camera_tf = vtf.SE3.from_translation(camera_point)
        world_point = (
            vtf.SE3.from_rotation_and_translation(
                rotation=vtf.SO3(wxyz=obs[self.camera_name]["pose"][3:]),
                translation=obs[self.camera_name]["pose"][:3],
            )
            @ camera_tf
        )

        o3d_points = o3d.geometry.PointCloud()
        o3d_points.points = o3d.utility.Vector3dVector(points)

        o3d_points, ind = o3d_points.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

        obb = o3d_points.get_oriented_bounding_box()

        # Exposing these to the low level environment for viser
        if self._env.viser_debug:
            self._env.cube_center = obb.center
            self._env.cube_rot = obb.R

        cam_extr_tf = vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3(wxyz=obs[self.camera_name]["pose"][3:]),
            translation=obs[self.camera_name]["pose"][:3],
        )
        obb_tf = vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3.from_matrix(obb.R), translation=obb.center
        )
        obb_tf_world = cam_extr_tf @ obb_tf

        # if z axis isn't pointing down, flip the z axis
        R = obb_tf_world.rotation().as_matrix()
        z_axis_world = R[:, 2]
        if z_axis_world[2] > 0:
            obb_tf_world = obb_tf_world @ vtf.SE3.from_rotation(
                rotation=vtf.SO3.from_matrix(np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]]))
            )

        fixed_rotation = obb_tf_world.wxyz_xyz[:4]

        if self._env.viser_server is not None:
            self._env.viser_server.scene.add_frame(
                f"{self.camera_name}/{object_name}_frame",
                position=camera_tf.wxyz_xyz[-3:],
                wxyz=camera_tf.wxyz_xyz[:4],
                axes_length=0.05,
                axes_radius=0.005,
            )

            self._env.viser_server.scene.add_frame(
                f"molmo_point_{object_name}",
                position=world_point.wxyz_xyz[-3:],
                wxyz=fixed_rotation,
                axes_length=0.05,
                axes_radius=0.005,
            )
        print(f"get_object_pose in {time.time() - start_time} seconds")
        # return world_point.wxyz_xyz[-3:], fixed_rotation
        return obb_tf_world.wxyz_xyz[-3:], obb_tf_world.wxyz_xyz[:4]

    def sample_grasp_pose(self, object_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Sample a grasp pose for an object in the environment from a natural language description.
        Do use the grasp sample quaternion from sample_grasp_pose.

        Args:
            object_name: The name of the object to sample a grasp pose for, in underscore separated lowercase words.

        Returns:
            position: (3,) XYZ in meters.
            quaternion_wxyz: (4,) WXYZ unit quaternion.
        """
        start_time = time.time()
        obs = self._env.get_observation()

        rgb_imgs = obs_get_rgb(obs)
        assert len(rgb_imgs.keys()) > 0, "No RGB images in obs"

        rgb = rgb_imgs[self.camera_name]
        pil_rgb = Image.fromarray(rgb).convert("RGB")

        mask_bool, point_px, _ = self._segment_object_from_language(pil_rgb, object_name)
        if point_px is None:
            raise ValueError(f"Could not segment object '{object_name}'")

        depth = obs[self.camera_name]["images"]["depth"][:, :, 0]

        # Debug image saves
        # if self._env.viser_debug:
        depth_img = depth_to_rgb(depth)
        depth_img_out = Image.fromarray(depth_img)
        depth_img_out.save("depth_image.jpg")

        # Create segmentation map from mask
        segmentation = np.zeros_like(depth, dtype=np.int32)
        segmentation[mask_bool] = 1
        segmentation_img = Image.fromarray(segmentation.astype(np.uint8) * 255)
        segmentation_img.save("grasp_sample_segmentation_image.jpg")

        # Get pointcloud and color
        points, color = depth_color_to_pointcloud(
            depth, rgb, obs[self.camera_name]["intrinsics"]
        )

        # Filter to segmented region
        mask_idxs = np.where(mask_bool.flatten())
        self._env.cube_points = points[mask_idxs]
        self._env.cube_color = color[mask_idxs]

        # Run GraspNet on the segmented object
        self._env.grasp_sample, self._env.grasp_scores, self._env.grasp_contact_pts = (
            self.grasp_net_plan_fn(
                depth,
                obs[self.camera_name]["intrinsics"],
                segmentation,
                1,  # queried_instance_idx
            )
        )
        self._env.grasp_sample_tf = vtf.SE3.from_matrix(
            self._env.grasp_sample[self._env.grasp_scores.argmax()]
        ) @ vtf.SE3.from_translation(np.array([0, 0, 0.12]))
        print(f"grasp_sample: {self._env.grasp_sample}")

        cam_extr_tf = vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3(wxyz=obs[self.camera_name]["pose"][3:]),
            translation=obs[self.camera_name]["pose"][:3],
        )
        grasp_sample_tf_world = cam_extr_tf @ self._env.grasp_sample_tf @ vtf.SE3.from_rotation(rotation=vtf.SO3.from_rpy_radians(0.0, 0.0, np.pi/2))
        print(f"sample_grasp_pose in {time.time() - start_time} seconds")
        print(f"Grasp sample position for {object_name}: {grasp_sample_tf_world.wxyz_xyz[-3:]}")
        print(
            f"Grasp sample quaternion wxyz for {object_name}: {grasp_sample_tf_world.wxyz_xyz[:4]}"
        )
        return grasp_sample_tf_world.wxyz_xyz[-3:], grasp_sample_tf_world.wxyz_xyz[:4]

    def get_grasp_poses(
        self, object_name: str, top_k: int = 15, use_multiview: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return top-k grasp poses for the object in world frame.
        Returns (positions (N, 3), quaternions_wxyz (N, 4), scores (N,))."""
        positions, quaternions, scores = self._sample_grasp_poses_for_object(object_name, use_multiview)
        if len(positions) == 0:
            return positions, quaternions, scores
        k = min(top_k, len(positions))
        order = np.argsort(-scores)[:k] if scores is not None and len(scores) else np.arange(k)
        return positions[order], quaternions[order], scores[order] if scores is not None else np.zeros(k)

    def _transform_points(self, points: np.ndarray, transform_matrix: np.ndarray) -> np.ndarray:
        """Transform points by a 4x4 transform matrix.
        Args:
            points: (N, 3) array of points.
            transform_matrix: (4, 4) transform matrix.
        Returns:
            (N, 3) array of transformed points.
        """
        points_homogeneous = np.concatenate([points, np.ones((len(points), 1))], axis=1)
        return (transform_matrix @ points_homogeneous.T).T[:, :3]

    def _get_pc_segmentation_points(self, points: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
        """Get the segmentation points for the object in the point cloud.
        Args:
            points: (N, 3) array of points.
            mask_bool: (H, W) boolean mask.
        Returns:
            (M, 3) array of points.
        """
        mask_flat = mask_bool.flatten()
        if len(points) != len(mask_flat):
            print(f"Warning: Point cloud size ({len(points)}) doesn't match mask size ({len(mask_flat)})")
            min_len = min(len(points), len(mask_flat))
            points = points[:min_len][mask_flat[:min_len]]
        else:
            points = points[mask_flat]
        return points

    def filter_noise(self, points, colors=None):
        """Filter noise from the point cloud.
        Args:
            points: (N, 3) array of points.
            colors: (N, 3) array of colors.
        Returns:
            (M, 3) array of points.
            (M, 3) array of colors.
        """
        eps = 0.005  # Maximum distance between samples to be neighbors
        min_samples = 10
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        labels = dbscan.fit_predict(points)
        filtered_pointcloud = points[labels != -1]
        if colors is not None:
            filtered_colors = colors[labels != -1]
        else:
            filtered_colors = None
        return filtered_pointcloud, filtered_colors

    def _sample_grasp_poses_for_object(
        self, object_name: str, use_multiview: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run grasp net for the object and return all candidates in world frame.
        Returns (positions (N, 3), quaternions_wxyz (N, 4), scores (N,))."""
        obs = self._env.get_observation()
        rgb_imgs = obs_get_rgb(obs)
        assert len(rgb_imgs.keys()) > 0, "No RGB images in obs"
        rgb = rgb_imgs[self.camera_name]
        pil_rgb = Image.fromarray(rgb).convert("RGB")
        mask_bool, point_px, _ = self._segment_object_from_language(pil_rgb, object_name)
        if point_px is None:
            raise ValueError(f"Could not segment object '{object_name}'")
        depth = obs[self.camera_name]["images"]["depth"][:, :, 0]
        segmentation = np.zeros_like(depth, dtype=np.int32)
        segmentation[mask_bool] = 1
        points, color = depth_color_to_pointcloud(
            depth, rgb, obs[self.camera_name]["intrinsics"]
        )
        mask_idxs = np.where(mask_bool.flatten())
        self._env.cube_points = points[mask_idxs]
        self._env.cube_color = color[mask_idxs]
        if not use_multiview:
            grasp_sample, grasp_scores, _ = self.grasp_net_plan_fn(
                depth,
                obs[self.camera_name]["intrinsics"],
                segmentation,
                1,
            )
        else:
            agentview_extrinsics = obs[self.camera_name]["pose_mat"]
            wrist_extrinsics = obs[self.wrist_camera_name]["pose_mat"]
            agentview_intrinsics = obs[self.camera_name]["intrinsics"]
            wrist_intrinsics = obs[self.wrist_camera_name]["intrinsics"]

            agentview_pc = depth_to_pointcloud(depth, agentview_intrinsics)
            wrist_depth = obs[self.wrist_camera_name]["images"]["depth"][:, :, 0]
            wrist_pc = depth_to_pointcloud(wrist_depth, wrist_intrinsics)
            wrist_pc_world = self._transform_points(wrist_pc, wrist_extrinsics)
            wrist_pc_agentview = self._transform_points(wrist_pc_world, np.linalg.inv(agentview_extrinsics))
            
            agentview_pc_segment = self._get_pc_segmentation_points(agentview_pc, mask_bool)
            wrist_pc_agentview_segment = self._get_pc_segmentation_points(wrist_pc_agentview, mask_bool)

            pc_full = np.concatenate([agentview_pc, wrist_pc_agentview], axis=0)
            pc_segment = np.concatenate([agentview_pc_segment, wrist_pc_agentview_segment], axis=0)
            grasp_sample, grasp_scores, _ = self.grasp_net_plan_point_clouds_fn(
                pc_full=pc_full,
                pc_segment=pc_segment,
                segmap_id=1,
            )
        if len(grasp_sample) == 0:
            return np.zeros((0, 3)), np.zeros((0, 4)), np.zeros((0,))
        cam_extr_tf = vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3(wxyz=obs[self.camera_name]["pose"][3:]),
            translation=obs[self.camera_name]["pose"][:3],
        )
        rot_fix = vtf.SE3.from_rotation(
            rotation=vtf.SO3.from_rpy_radians(0.0, 0.0, np.pi / 2)
        )
        z_offset = vtf.SE3.from_translation(np.array([0, 0, 0.12]))
        positions = []
        quaternions = []
        for g in grasp_sample:
            grasp_tf = vtf.SE3.from_matrix(g) @ z_offset
            grasp_tf_world = cam_extr_tf @ grasp_tf @ rot_fix
            wxyz_xyz = grasp_tf_world.wxyz_xyz
            positions.append(wxyz_xyz[-3:])
            quaternions.append(wxyz_xyz[:4])
        return (
            np.array(positions, dtype=np.float64),
            np.array(quaternions, dtype=np.float64),
            np.asarray(grasp_scores, dtype=np.float64),
        )

    def create_curobo_world_from_depth(
        self,
        depth_image: np.ndarray,
        object_mask: np.ndarray,
        intrinsics: np.ndarray,
        camera_pose: np.ndarray | None = None,
        **kwargs: Any,
    ):
        """Create a CuRobo WorldConfig from a depth image and object mask. See hyrl.integrations.curobo.create_curobo_world_from_depth. Stores the result for use by plan_grasp_trajectory."""
        world = create_curobo_world_from_depth(
            depth_image, object_mask, intrinsics, camera_pose=camera_pose, **kwargs
        )
        self._curobo_world_config = world
        return world

    def create_curobo_world_from_pointcloud(
        self, point_cloud: np.ndarray, object_mask: np.ndarray, **kwargs: Any
    ):
        """Create a CuRobo WorldConfig from a point cloud and per-point object mask. See hyrl.integrations.curobo.create_curobo_world_from_pointcloud. Stores the result for use by plan_grasp_trajectory."""
        world = create_curobo_world_from_pointcloud(point_cloud, object_mask, **kwargs)
        self._curobo_world_config = world
        return world

    def create_curobo_world_from_observation(
        self,
        object_mask: np.ndarray,
        *,
        camera_name: str | None = None,
        object_name: str = "object",
        scene_name: str = "scene",
        **kwargs: Any,
    ):
        """Create a CuRobo WorldConfig from the current observation: uses this camera's depth, intrinsics, and pose to build the world, split by object_mask. Stores the result for use by plan_grasp_trajectory."""
        obs = self._env.get_observation()
        cam = camera_name or self.camera_name
        depth = obs[cam]["images"]["depth"]
        if depth.ndim == 3:
            depth = depth[:, :, 0]
        intrinsics = obs[cam]["intrinsics"]
        pose = obs[cam]["pose"]
        camera_pose_4x4 = vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3(wxyz=pose[3:]),
            translation=pose[:3],
        ).as_matrix()
        world = create_curobo_world_from_depth(
            depth,
            object_mask,
            intrinsics,
            camera_pose=camera_pose_4x4,
            object_name=object_name,
            scene_name=scene_name,
            **kwargs,
        )
        self._curobo_world_config = world
        return world

    def update_curobo_world(
        self,
        *,
        camera_name: str | None = None,
        robot_distance_threshold: float = 0.15,
        robot_file: str = "franka.yml",
        **kwargs: Any,
    ) -> Any:
        """Build CuRobo world from current observation (full depth, robot excluded) and store it.

        Uses create_curobo_world_from_depth_full: single scene mesh with points near the
        robot removed (robot_distance_threshold) so start/IK configs are not in collision.
        Same logic as curobo_test script. Use before plan_grasp_trajectory when using
        collision checking.

        Args:
            camera_name: Camera to use; default is self.camera_name.
            robot_distance_threshold: Distance (m) to exclude points near the robot.
            robot_file: CuRobo robot config for segmenter.
            **kwargs: Passed to create_curobo_world_from_depth_full.

        Returns:
            The WorldConfig that was stored in self._curobo_world_config.
        """
        obs = self._env.get_observation()
        cam = camera_name or self.camera_name
        depth = obs[cam]["images"]["depth"]
        if depth.ndim == 3:
            depth = np.asarray(depth[:, :, 0], dtype=np.float64)
        else:
            depth = np.asarray(depth, dtype=np.float64)
        intrinsics = np.asarray(obs[cam]["intrinsics"], dtype=np.float64)
        pose = obs[cam]["pose"]
        camera_pose_4x4 = vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3(wxyz=pose[3:]),
            translation=np.asarray(pose[:3], dtype=np.float64),
        ).as_matrix()
        robot_joint_pos = np.asarray(obs["robot_joint_pos"], dtype=np.float64)
        world = create_curobo_world_from_depth_full(
            depth,
            intrinsics,
            camera_pose=camera_pose_4x4,
            robot_joint_position=robot_joint_pos,
            robot_file=robot_file,
            robot_distance_threshold=robot_distance_threshold,
            **kwargs,
        )
        self._curobo_world_config = world
        return world

    def plan_grasp_trajectory(
        self,
        object_name: str,
        *,
        object_mask: np.ndarray | None = None,
        grasp_poses: list[tuple[np.ndarray, np.ndarray]] | None = None,
        top_k_grasps: int = 15,
        use_world_collision: bool = True,
        robot_distance_threshold: float = 0.15,
        robot_collision_sphere_buffer: float | None = -0.01,
        collision_activation_distance: float | None = 0.001,
        world_config: Any = None,
        use_multiview: bool = False,
        **kwargs: Any,
    ) -> tuple[bool, np.ndarray | None, int | None]:
        """Plan a collision-free trajectory to one of the top-k grasp poses.

        Builds a CuRobo world with object mesh + scene mesh (robot excluded via segmenter).
        Collision between the object and the rest of the world is disabled so the robot
        can approach the object. If grasp_poses is None, samples grasps for object_name.

        Args:
            object_name: Name of the object (used for mask and grasps if not provided).
            object_mask: Optional precomputed mask (H, W). If None, get_object_mask(object_name) is used.
            grasp_poses: Optional list of (position (3,), quaternion_wxyz (4,)) in world frame.
                If None, grasps are sampled for object_name.
            top_k_grasps: Number of top grasps to try (by score). Default 15.
            use_world_collision: If True, use world for collision (scene only; object ignored for grasp).
            use_multiview: If True, uses the wrist camera as well as the main camera for grasp sampling.
            robot_distance_threshold: Passed when building world.
            robot_collision_sphere_buffer: Passed to plan_to_grasp_poses.
            collision_activation_distance: Passed to plan_to_grasp_poses.
            world_config: Optional WorldConfig. If None, builds via update_curobo_world_with_object.
            **kwargs: Passed through to plan_to_grasp_poses.

        Returns:
            (success, joint_trajectory, goalset_index): joint_trajectory is (T, 7) or None.
        """
        if grasp_poses is None:
            positions, quaternions, scores = self._sample_grasp_poses_for_object(object_name, use_multiview=use_multiview)
            if len(positions) == 0:
                print(f"[plan_grasp_trajectory] No grasp poses sampled for '{object_name}'; returning failure.")
                return False, None, None
            k = min(top_k_grasps, len(positions))
            order = np.argsort(-scores)[:k] if scores is not None and len(scores) else np.arange(k)
            grasps_to_try = [(positions[i], quaternions[i]) for i in order]
            print(f"[plan_grasp_trajectory] Sampled {len(positions)} grasps, using top {k} for '{object_name}'.")
        else:
            grasps_to_try = [(np.asarray(p), np.asarray(q)) for p, q in grasp_poses]
            if len(grasps_to_try) == 0:
                print(f"[plan_grasp_trajectory] Caller provided empty grasp_poses list for '{object_name}'; returning failure.")
                return False, None, None
            print(f"[plan_grasp_trajectory] Using {len(grasps_to_try)} caller-provided grasp poses for '{object_name}'.")

        world = world_config
        if world is None:
            self.update_curobo_world_with_object(
                object_name,
                object_mask=object_mask,
                robot_distance_threshold=robot_distance_threshold,
            )
            world = self._curobo_world_config
            # Disable collision with the object so the robot can reach into it
            ignore_obstacle_names = [getattr(self, "_curobo_world_object_name", object_name.replace(" ", "_"))]
        else:
            ignore_obstacle_names = []

        obs = self._env.get_observation()
        start_joint_position = obs["robot_joint_pos"]

        success, joint_traj, goalset_idx = plan_to_grasp_poses(
            world,
            start_joint_position,
            grasps_to_try,
            use_world_collision=use_world_collision,
            robot_collision_sphere_buffer=robot_collision_sphere_buffer,
            collision_activation_distance=collision_activation_distance,
            ignore_obstacle_names=ignore_obstacle_names if use_world_collision else None,
            **kwargs,
        )
        return success, joint_traj, goalset_idx

    def execute_joint_trajectory(
        self,
        joint_trajectory: np.ndarray,
        *,
        subsample: int = 1,
        tolerance: float = 0.01,
        max_steps: int = 120,
    ) -> None:
        """Execute a joint-space trajectory (T, 7) by moving to each waypoint with move_to_joints_blocking.

        Args:
            joint_trajectory: (T, 7) joint positions in radians.
            subsample: Use every Nth waypoint (1 = all). Larger values speed up execution.
            tolerance: Passed to move_to_joints_blocking.
            max_steps: Passed to move_to_joints_blocking.
        """
        traj = np.asarray(joint_trajectory, dtype=np.float64)
        if traj.ndim != 2 or traj.shape[1] < 7:
            raise ValueError(f"joint_trajectory must be (T, 7), got shape {traj.shape}")
        indices = list(range(0, len(traj), subsample))
        if indices and indices[-1] != len(traj) - 1:
            indices.append(len(traj) - 1)
        for i in indices:
            joints = traj[i, :7]
            self._env.move_to_joints_blocking(
                joints, tolerance=tolerance, max_steps=max_steps
            )

    def save_curobo_debug_data(
        self,
        save_dir: str | pathlib.Path = "curobo_debug",
        object_name: str = "alphabet soup can",
        *,
        camera_name: str | None = None,
        sample_grasps: bool = True,
    ) -> pathlib.Path:
        """Save depth, rgb, intrinsics, camera extrinsics (4x4), object mask, robot_joint_pos, and optionally sampled grasp poses to disk for offline CuRobo testing. Returns the save directory path."""
        save_path = pathlib.Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        obs = self._env.get_observation()
        cam = camera_name or self.camera_name
        depth = obs[cam]["images"]["depth"]
        if depth.ndim == 3:
            depth = np.asarray(depth[:, :, 0], dtype=np.float64)
        else:
            depth = np.asarray(depth, dtype=np.float64)
        rgb = np.asarray(obs[cam]["images"]["rgb"])
        intrinsics = np.asarray(obs[cam]["intrinsics"], dtype=np.float64)
        pose = obs[cam]["pose"]  # (7,) xyz wxyz
        camera_pose_4x4 = vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3(wxyz=pose[3:]),
            translation=np.asarray(pose[:3], dtype=np.float64),
        ).as_matrix()
        robot_joint_pos = np.asarray(obs["robot_joint_pos"], dtype=np.float64)
        mask = self.get_object_mask(object_name)
        if mask is None:
            mask = self.get_object_mask("alphabet_soup_can")
        mask = np.asarray(mask, dtype=np.uint8) if mask is not None else None
        np.save(save_path / "depth.npy", depth)
        np.save(save_path / "rgb.npy", rgb)
        np.save(save_path / "intrinsics.npy", intrinsics)
        np.save(save_path / "camera_extrinsics_4x4.npy", camera_pose_4x4)
        np.save(save_path / "camera_pose_7.npy", np.asarray(pose, dtype=np.float64))
        np.save(save_path / "robot_joint_pos.npy", robot_joint_pos)
        if mask is not None:
            np.save(save_path / "object_mask.npy", mask)
        if sample_grasps:
            positions, quaternions, scores = self._sample_grasp_poses_for_object(
                object_name
            )
            # grasp_poses: (N, 7) — position (3) + quaternion wxyz (4)
            grasp_poses = np.hstack([positions, quaternions]).astype(np.float64)
            np.save(save_path / "grasp_poses.npy", grasp_poses)
            np.save(save_path / "grasp_scores.npy", scores)
        return save_path

    def get_object_mask(self, object_name: str) -> np.ndarray | None:
        """Return a binary mask (H, W) for the given object from the current RGB observation. Returns None if segmentation fails."""
        obs = self._env.get_observation()
        rgb_imgs = obs_get_rgb(obs)
        if not rgb_imgs:
            return None
        rgb = rgb_imgs[self.camera_name]
        pil_rgb = Image.fromarray(rgb).convert("RGB")
        mask_bool, _, _ = self._segment_object_from_language(pil_rgb, object_name)
        return mask_bool

    def _save_rgb_with_object_mask(
        self,
        rgb: np.ndarray,
        mask_bool: np.ndarray,
        object_name: str,
        *,
        suffix: str = "",
    ) -> None:
        """Save an RGB image with object mask overlay and object name to the trial output_dir if set."""
        out_dir = getattr(self._env, "output_dir", None)
        if not out_dir:
            return
        out_path = pathlib.Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        if rgb.ndim == 2:
            rgb = np.repeat(rgb[:, :, np.newaxis], 3, axis=-1)
        rgb_u8 = np.asarray(rgb, dtype=np.uint8)
        if rgb_u8.shape[:2] != mask_bool.shape[:2]:
            return
        # Overlay: green tint where mask is true (alpha blend)
        overlay = rgb_u8.copy()
        overlay[mask_bool] = (overlay[mask_bool] * 0.5 + np.array([0, 180, 0], dtype=np.uint8) * 0.5).astype(
            np.uint8
        )
        pil_out = Image.fromarray(overlay).convert("RGB")
        draw = ImageDraw.Draw(pil_out)
        # Object name at top-left
        safe_name = object_name.replace(" ", "_")[:40]
        draw.text((10, 10), safe_name, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        ts = int(time.time() * 1000)
        fname = f"rgb_object_mask_{safe_name}_{ts}.png" if suffix == "" else f"rgb_object_mask_{safe_name}_{suffix}_{ts}.png"
        pil_out.save(out_path / fname)

    def _segment_object_from_language(
        self, image: Image.Image, object_name: str
    ) -> tuple[np.ndarray, tuple[int, int] | None, list[float] | None]:
        """Use SAM3 (or Molmo + SAM2) to return a binary mask for a language-described object.
        
        Args:
            image: The image to segment the object from.
            object_name: The name of the object to segment, in underscore separated lowercase words.
        Returns:
            mask_bool: (H, W) binary mask of the object.
            point_xy: (x, y) center point of the mask, or None if no mask was found.
            scores: (N,) array of scores for the object, or None if no mask was found.
        """
        if self.use_sam3:
            # use Molmo first 
            dets = self.molmo_point_fn(image, objects=[object_name])
            point = dets.get(object_name)
            if point is None or any(coord is None for coord in point):
                return None, None, None
            point_coords = (float(point[0]), float(point[1]))
            results = self.sam3_point_prompt_fn(image, point_coords=point_coords)
            if len(results) == 0:
                results = self.sam3_seg_fn(image, text_prompt=object_name)
                
            
            if len(results) == 0:
                return None, None, None

            scores = [result["score"] for result in results]
            best_result = results[np.argmax(scores)]
            mask_bool = best_result["mask"].astype(bool)

            # Get center point of mask for visualization
            ys, xs = np.where(mask_bool)
            if len(xs) > 0 and len(ys) > 0:
                point_xy = (int(xs.mean()), int(ys.mean()))
            else:
                point_xy = None

            if getattr(self._env, "output_dir", None):
                self._save_rgb_with_object_mask(np.asarray(image), mask_bool, object_name)
            return mask_bool, point_xy, scores
        else:
            # Molmo + SAM2: separate detection and segmentation
            dets = self.molmo_point_fn(image, objects=[object_name])
            point = dets.get(object_name)
            if point is None or any(coord is None for coord in point):
                return None, None, None
            point_coords = (float(point[0]), float(point[1]))
            scores, masks = self.sam2_point_prompt_fn(image, point_coords=point_coords)
            if len(masks) == 0:
                raise ValueError(f"SAM2 returned no masks for '{object_name}'")

            best_mask = np.asarray(masks[0])
            best_mask = np.squeeze(best_mask)
            if best_mask.ndim != 2:
                raise ValueError(f"SAM2 mask must be 2D, got shape {best_mask.shape}")

            mask_bool = best_mask.astype(bool)
            point_xy = (int(round(point_coords[0])), int(round(point_coords[1])))
            if getattr(self._env, "output_dir", None):
                self._save_rgb_with_object_mask(np.asarray(image), mask_bool, object_name)
            return mask_bool, point_xy, scores

    def update_curobo_world_with_object(
        self,
        object_name: str,
        *,
        object_mask: np.ndarray | None = None,
        camera_name: str | None = None,
        robot_distance_threshold: float = 0.15,
        robot_file: str = "franka.yml",
        object_name_in_world: str | None = None,
        scene_name: str = "scene",
        **kwargs: Any,
    ) -> Any:
        """Build CuRobo world from current observation with object/scene split (robot excluded) and store it.

        Uses create_curobo_world_from_depth_with_object: creates two separate meshes:
        - Object mesh (from object_mask)
        - Scene mesh (everything else)

        Robot points are excluded so the start configuration is not in collision. Use this
        before plan_with_grasped_object to attach the object and plan motion.

        Args:
            object_name: Name of the object (used to get object_mask if object_mask is None).
            object_mask: Optional precomputed mask (H, W). If None, get_object_mask(object_name) is used.
            camera_name: Camera to use; default is self.camera_name.
            robot_distance_threshold: Distance (m) to exclude points near the robot.
            robot_file: CuRobo robot config for segmenter.
            object_name_in_world: Name for the object in WorldConfig (default: object_name, spaces → underscores).
            scene_name: Name for the scene mesh in WorldConfig.
            **kwargs: Passed to create_curobo_world_from_depth_with_object.

        Returns:
            The WorldConfig that was stored in self._curobo_world_config.
        """
        obs = self._env.get_observation()
        cam = camera_name or self.camera_name
        depth = obs[cam]["images"]["depth"]
        if depth.ndim == 3:
            depth = np.asarray(depth[:, :, 0], dtype=np.float64)
        else:
            depth = np.asarray(depth, dtype=np.float64)
        intrinsics = np.asarray(obs[cam]["intrinsics"], dtype=np.float64)
        pose = obs[cam]["pose"]
        camera_pose_4x4 = vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3(wxyz=pose[3:]),
            translation=np.asarray(pose[:3], dtype=np.float64),
        ).as_matrix()
        robot_joint_pos = np.asarray(obs["robot_joint_pos"], dtype=np.float64)

        if object_mask is None:
            object_mask = self.get_object_mask(object_name)
        if object_mask is None:
            raise ValueError(f"Could not get object mask for '{object_name}' to create world with object/scene split")
        mask_bool = np.asarray(object_mask, dtype=bool)
        if getattr(self._env, "output_dir", None):
            rgb = np.asarray(obs[cam]["images"]["rgb"])
            self._save_rgb_with_object_mask(rgb, mask_bool, object_name, suffix="world")

        # World-safe name (no spaces) for CuRobo lookup
        world_object_name = object_name_in_world if object_name_in_world is not None else object_name
        mesh_name = world_object_name.replace(" ", "_")
        # Place object mesh at current EE pose so the world matches the grasped location (fixes wrong position in planning/debug)
        ee_pos, ee_quat_wxyz = self.get_ee_pose()
        world = create_curobo_world_from_depth_with_object(
            depth,
            object_mask,
            intrinsics,
            camera_pose=camera_pose_4x4,
            robot_joint_position=robot_joint_pos,
            robot_file=robot_file,
            robot_distance_threshold=robot_distance_threshold,
            object_name=mesh_name,
            scene_name=scene_name,
            object_pose_override=(ee_pos, ee_quat_wxyz),
            **kwargs,
        )
        self._curobo_world_config = world
        self._curobo_world_object_name = mesh_name
        return world

    def plan_with_grasped_object(
        self,
        target_pose: tuple[np.ndarray, np.ndarray],
        object_name: str,
        *,
        object_pose: tuple[np.ndarray, np.ndarray] | None = None,
        object_mask: np.ndarray | None = None,
        world_config: Any = None,
        robot_collision_sphere_buffer: float | None = -0.01,
        collision_activation_distance: float | None = 0.01,
        **kwargs: Any,
    ) -> tuple[bool, np.ndarray | None]:
        """Plan a collision-free trajectory to move a grasped object to a target pose.

        If object_mask is provided, the CuRobo world is rebuilt from the current observation
        so the object mesh is at its current (e.g. post-lift) position; collision between
        object and scene is enabled. The object is then attached to the robot and motion
        is planned to the target pose.

        Args:
            target_pose: (position (3,), quaternion_wxyz (4,)) target pose in world frame (e.g. basket).
            object_name: Name of the object to attach (used for world mesh name: spaces → underscores).
            object_pose: Optional (position, quat_wxyz) of object; unused for now, for API consistency.
            object_mask: If provided, rebuild world from current observation with this mask before planning.
            world_config: Optional WorldConfig. If None, uses stored or rebuilds when object_mask given.
            robot_collision_sphere_buffer: Override robot collision_sphere_buffer (m).
            collision_activation_distance: Distance (m) to activate collision cost.
            **kwargs: Passed through to plan_with_grasped_object.

        Returns:
            (success, joint_trajectory): joint_trajectory is (T, 7) or None.
        """
        if object_mask is not None:
            self.update_curobo_world_with_object(
                object_name,
                object_mask=object_mask,
                robot_distance_threshold=0.15,
            )
        world = world_config if world_config is not None else self._curobo_world_config
        if world is None:
            raise ValueError(
                "No world_config available. Call update_curobo_world_with_object (or pass object_mask) first."
            )

        obs = self._env.get_observation()
        start_joint_position = obs["robot_joint_pos"]
        object_name_for_attach = getattr(
            self, "_curobo_world_object_name", None
        ) or object_name.replace(" ", "_")

        debug_out_dir = getattr(self._env, "output_dir", None)
        success, joint_traj = plan_with_grasped_object(
            world,
            start_joint_position,
            target_pose,
            object_name_for_attach, #go
            robot_collision_sphere_buffer=robot_collision_sphere_buffer,
            collision_activation_distance=collision_activation_distance,
            debug_out_dir=debug_out_dir,
            **kwargs,
        )
        return success, joint_traj
    def query_VLM(self, question: str) -> str:
        """Query the VLM model with a question and return the response given an image of the environment from the agentview camera.
        
        Args:
            question: The question to ask the VLM model.

        Returns:
            The response from the VLM model as a string.
        """
        import os
        from hyrl.utils.launch_utils import (
            ModelQueryArgs,
            _get_visual_feedback,
            _query_model,
        )

        # 1. Get visual feedback from the environment
        if not hasattr(self._env, "render"):
            raise RuntimeError("Environment does not support rendering for VLM query.")

        visual_feedback_base64, _ = _get_visual_feedback(self._env)
        if visual_feedback_base64 is None:
            raise RuntimeError("Failed to get visual feedback from environment.")

        # 2. Construct the prompt
        prompt_content = [
            {
                "type": "text",
                "text": f"{question}",
            },
            {
                "type": "image_url",
                "image_url": {"url": visual_feedback_base64},
            },
        ]

        messages = [
            {
                "role": "user",
                "content": prompt_content,
            }
        ]

        # 3. Configure Model Query
        # Using defaults matching launch.py or env vars
        server_url = os.getenv("HYRL_VLLM_SERVER_URL", "http://128.32.175.42:8110/chat/completions")
        model = os.getenv("HYRL_VLM_MODEL", "gcp/google/gemini-3-pro")

        args = ModelQueryArgs(
            model=model,
            server_url=server_url,
            temperature=0.1,  # Low temperature for deterministic yes/no
            max_tokens=2000,
        )

        # 4. Query the model
        try:
            response = _query_model(args, messages)
            print("the query was:", question)
            content = response["content"]
            if content is not None:
                print("the response was:", content)
            else:
                response = "The VLM model returned None response. Please try again."
                print(response)
                return response
            
            # 5. Parse the answer
            if "yes" in content:
                return True
            elif "no" in content:
                return False
            else:
                print(f"Warning: VLM returned ambiguous response: '{content}'. Defaulting to False.")
                return False
        except Exception as e:
            print(f"Error querying VLM: {e}")
            return False
    
    def query_VLM_yes_no(self, question: str) -> bool:
        """Query the VLM model with a yes or no question and return the response given an image of the environment from the agentview camera as a boolean.
        
        Args:
            question: The yes or no question to ask the VLM model.

        Returns:
            True if the answer is yes, False otherwise.
        """
        import os
        from hyrl.utils.launch_utils import (
            ModelQueryArgs,
            _get_visual_feedback,
            _query_model,
        )

        # 1. Get visual feedback from the environment
        if not hasattr(self._env, "render"):
            raise RuntimeError("Environment does not support rendering for VLM query.")

        visual_feedback_base64, _ = _get_visual_feedback(self._env)
        if visual_feedback_base64 is None:
            raise RuntimeError("Failed to get visual feedback from environment.")

        # 2. Construct the prompt
        prompt_content = [
            {
                "type": "text",
                "text": f"{question}\nPlease answer with exactly 'Yes' or 'No'.",
            },
            {
                "type": "image_url",
                "image_url": {"url": visual_feedback_base64},
            },
        ]

        messages = [
            {
                "role": "user",
                "content": prompt_content,
            }
        ]

        # 3. Configure Model Query
        # Using defaults matching launch.py or env vars
        server_url = os.getenv("HYRL_VLLM_SERVER_URL", "http://128.32.175.42:8110/chat/completions")
        model = os.getenv("HYRL_VLM_MODEL", "gcp/google/gemini-3-pro")

        args = ModelQueryArgs(
            model=model,
            server_url=server_url,
            temperature=0.1,  # Low temperature for deterministic yes/no
            max_tokens=2000,
            debug=True,
        )

        # 4. Query the model
        try:
            response = _query_model(args, messages)
            print("the query was:", question)
            content = response["content"]
            if content is not None:
                content = content.strip().lower()
                print("the response was:", content)
            else:
                print(f"Warning: VLM returned None response. Defaulting to False.")
                return False
            
            # 5. Parse the answer
            if "yes" in content:
                return True
            elif "no" in content:
                return False
            else:
                print(f"Warning: VLM returned ambiguous response: '{content}'. Defaulting to False.")
                return False
        except Exception as e:
            print(f"Error querying VLM: {e}")
            return False
    
    def multiview_segment_text_prompt(
        self,
        text_prompt: str
    ) -> dict[str, Any]:
        """Segment an object using text prompt across multiple views (agentview and wrist).
        
        Uses Molmo to locate the object in both camera views, then SAM3 for
        segmentation. Returns the masks and 3D points that appear in both views.
        
        Args:
            text_prompt: Text description of the object to segment.
            
        Returns:
            dict containing:
                - "agentview_mask": np.ndarray of shape (H, W), dtype bool
                - "wrist_mask": np.ndarray of shape (H, W), dtype bool
                - "points_3d": np.ndarray of shape (N, 3), 3D points in world frame
                - "agentview_score": float, SAM3 confidence score
                - "wrist_score": float, SAM3 confidence score
        """
        obs = self.get_observation()
        
        # get images from both cameras
        agent_rgb = obs[self.camera_name]["images"]["rgb"]
        wrist_rgb = obs[self.wrist_camera_name]["images"]["rgb"]
        
        # use Molmo to point prompt in both views
        agent_points = self.point_prompt_molmo(agent_rgb, text_prompt)
        wrist_points = self.point_prompt_molmo(wrist_rgb, text_prompt)
        
        agent_point = agent_points[text_prompt]
        wrist_point = wrist_points[text_prompt]
        # agent_point = (None, None)
        # wrist_point = (None, None)
        
        # Get SAM3 segmentations for both views
        if agent_point[0] is not None:
            agent_masks = self.segment_sam3_point_prompt(agent_rgb, agent_point)
            agent_mask_data = max(agent_masks, key=lambda x: x["score"])
        else:
            agent_masks = self.segment_sam3_text_prompt(agent_rgb, text_prompt)
            agent_mask_data = max(agent_masks, key=lambda x: x["score"])
        
        if wrist_point[0] is not None:
            wrist_masks = self.segment_sam3_point_prompt(wrist_rgb, wrist_point)
            wrist_mask_data = max(wrist_masks, key=lambda x: x["score"])
        else:
            wrist_masks = self.segment_sam3_text_prompt(wrist_rgb, text_prompt)
            wrist_mask_data = max(wrist_masks, key=lambda x: x["score"])
        
        # Extract masks and scores
        agent_mask = agent_mask_data["mask"]
        wrist_mask = wrist_mask_data["mask"]
        agent_score = agent_mask_data["score"]
        wrist_score = wrist_mask_data["score"]
        
        # Deproject to 3D and find intersection
        agent_depth = obs[self.camera_name]["images"]["depth"]
        wrist_depth = obs[self.wrist_camera_name]["images"]["depth"]
        agent_K = obs[self.camera_name]["intrinsics"]
        wrist_K = obs[self.wrist_camera_name]["intrinsics"]
        agent_extrinsics = obs[self.camera_name]["pose_mat"]
        wrist_extrinsics = obs[self.wrist_camera_name]["pose_mat"]
        
        if agent_depth.ndim == 3 and agent_depth.shape[-1] == 1:
            agent_depth = agent_depth[:, :, 0]
        if wrist_depth.ndim == 3 and wrist_depth.shape[-1] == 1:
            wrist_depth = wrist_depth[:, :, 0]

        # Get 3D points in camera frames
        agent_pts_camera = depth_to_pointcloud(agent_depth, agent_K, subsample_factor=1)
        
        # print(f"agent_pts_camera: {agent_pts_camera}")

        # Transform to world frame
        agent_pts_homogeneous = np.concatenate([agent_pts_camera, np.ones((len(agent_pts_camera), 1))], axis=1) # add column of ones
        agent_pts_world = (agent_extrinsics @ agent_pts_homogeneous.T).T[:, :3]
        
        # Apply mask - ensure shapes match
        mask_flat = agent_mask.flatten()
        if len(agent_pts_world) != len(mask_flat):
            print(f"Warning: Point cloud size ({len(agent_pts_world)}) doesn't match mask size ({len(mask_flat)})")
            # Resize mask or points as needed
            min_len = min(len(agent_pts_world), len(mask_flat))
            agent_pts_3d = agent_pts_world[:min_len][mask_flat[:min_len]]
        else:
            agent_pts_3d = agent_pts_world[mask_flat]
        
        # Get 3D points from wrist view
        wrist_pts_camera = depth_to_pointcloud(wrist_depth, wrist_K, subsample_factor=1)
        
        # print(f"wrist_pts_camera: {wrist_pts_camera}")
        
        # Transform to world frame
        wrist_pts_homogeneous = np.concatenate([wrist_pts_camera, np.ones((len(wrist_pts_camera), 1))], axis=1)
        wrist_pts_world = (wrist_extrinsics @ wrist_pts_homogeneous.T).T[:, :3]
        
        # Apply mask - ensure shapes match
        mask_flat = wrist_mask.flatten()
        if len(wrist_pts_world) != len(mask_flat):
            print(f"Warning: Point cloud size ({len(wrist_pts_world)}) doesn't match mask size ({len(mask_flat)})")
            min_len = min(len(wrist_pts_world), len(mask_flat))
            wrist_pts_3d = wrist_pts_world[:min_len][mask_flat[:min_len]]
        else:
            wrist_pts_3d = wrist_pts_world[mask_flat]
        
        # Find intersection using numpy broadcasting
        if len(wrist_pts_3d) > 0 and len(agent_pts_3d) > 0:
            # Compute pairwise distances between all agent and wrist points
            distances = np.linalg.norm(
                agent_pts_3d[:, np.newaxis, :] - wrist_pts_3d[np.newaxis, :, :], 
                axis=2
            )
            # Find minimum distance for each agent point
            min_distances = np.min(distances, axis=1)
            # Keep agent points within threshold
            threshold = 0.01  # 1cm
            points_3d = agent_pts_3d[min_distances < threshold]
        else:
            # If one view has no points, intersection is empty
            points_3d = np.array([]).reshape(0, 3)
        
        return {
            "agentview_mask": agent_mask,
            "wrist_mask": wrist_mask,
            "points_3d": points_3d,
            "agentview_points_3d": agent_pts_3d,
            "wrist_points_3d": wrist_pts_3d,
            "agentview_score": agent_score,
            "wrist_score": wrist_score,
        }
    
    def segment_sam3_point_prompt(
        self,
        rgb: np.ndarray,
        point_coords: tuple[float, float],
    ) -> list[dict[str, Any]]:
        """Run SAM3 segmentation on an RGB image, optionally conditioned on an image coordinate point prompt.

        Args:
            rgb:
                RGB image array of shape (H, W, 3), dtype uint8.
            point_coords:
                (x, y) pixel coordinates of the point prompt.

        Returns:
            masks:
                A list of dictionaries. Each dict may contain:

                  - "mask":  np.ndarray of shape (H, W), dtype bool,
                              where True means the pixel belongs to the instance.
                  - "score": float confidence score.

        Example:
            >>> rgb = obs["agentview"]["images"]["rgb"]
            >>> masks = segment_sam3_point_prompt(rgb, (100, 100))
        """
        return self.sam3_point_prompt_fn(Image.fromarray(rgb), point_coords)

    def segment_sam3_text_prompt(
        self,
        rgb: np.ndarray,
        text_prompt: str,
    ) -> list[dict[str, Any]]:
        """Run SAM3 segmentation on an RGB image conditioned on a text prompt.

        Args:
            rgb:
                RGB image array of shape (H, W, 3), dtype uint8.
            text_prompt:
                Text prompt for SAM3 segmentation.

        Returns:
            masks:
                A list of dictionaries. Each dict may contain:

                  - "mask":  np.ndarray of shape (H, W), dtype bool,
                              where True means the pixel belongs to the instance.
                  - "box": list [x1, y1, x2, y2] in pixel coordinates.
                  - "score": float confidence score.

        Example:
            >>> rgb = obs["agentview"]["images"]["rgb"]
            >>> masks = segment_sam3(rgb, text_prompt="red mug")
        """
        return self.sam3_seg_fn(rgb, text_prompt=text_prompt)

    # --------------------------------------------------------------------- #
    # Molmo point prompt
    # --------------------------------------------------------------------- #
    def point_prompt_molmo(
        self,
        image: np.ndarray,
        text_prompt: str,
    ) -> dict[str, tuple[int | None, int | None]]:
        """Use Molmo to point to a coordinate in the image based on a text prompt.

        Args:
            image: np.ndarray: The RGB image to process. Shape: (H, W, 3), dtype uint8.
            text_prompt: str: The text prompt to point to.

        Returns:
            dict[str, tuple[int | None, int | None]]: Pixel coordinates for each
            object query; (None, None) if parsing failed.
        """
        return self.molmo_point_fn(Image.fromarray(image), objects=[text_prompt])
    # --------------------------------------------------------------------- #
    # Skill file management
    # --------------------------------------------------------------------- #
    def set_model_query_fn(self, query_fn) -> None:
        """Set the function used by build_skill_from_prompt to query an LLM.
            Args:
                query_fn: Callable that accepts a list of message dicts
                    (OpenAI chat format) and returns a dict with key ``"content"``.
        """
        self._model_query_fn = query_fn
    def _load_learned_skills(self) -> None:
        """Load persisted learned skills from the file and bind them at runtime."""
        try:
            skills = self._skill_manager.list_skills()
            for skill in skills:
                if (skill["is_learned"] or skill.get("is_general", False)) and not skill["name"].startswith("_"):
                    source = self._skill_manager.get_skill_source(skill["name"])
                    if source is not None:
                        self._bind_skill_at_runtime(skill["name"], source)
        except Exception as e:
            print(f"[SkillManager] Warning: failed to load learned skills: {e}")

    def _bind_skill_at_runtime(self, skill_name: str, code: str) -> bool:
        """Compile a method source string and bind it to this instance.

        Args:
            skill_name: Name of the method.
            code: Full method source code (starting with ``def ...``).

        Returns:
            True if binding succeeded.
        """
        try:
            # Dedent to module level for exec
            dedented = textwrap.dedent(code)
            # Provide all commonly-used imports so generated skills can
            # reference them directly (e.g. time.sleep, SciRotation, etc.)
            namespace: dict[str, Any] = {
                "np": np,
                "time": time,
                "json": json,
                "os": os,
                "ast": ast,
                "math": __import__("math"),
                "o3d": o3d,
                "vtf": vtf,
                "Image": Image,
                "ImageDraw": ImageDraw,
                "SciRotation": SciRotation,
                "DBSCAN": DBSCAN,
            }
            exec(dedented, namespace)
            func = namespace.get(skill_name)
            if func is None:
                return False
            bound = types.MethodType(func, self)
            setattr(self, skill_name, bound)
            self._dynamic_skills[skill_name] = bound
            return True
        except Exception as e:
            print(f"[SkillManager] Failed to bind skill '{skill_name}': {e}")
            return False

    def add_skill(self, skill_name: str, code: str, docstring: str = "") -> str:
        """Add a new reusable skill to the persistent skills file.

        The skill becomes immediately available as a callable function in
        the current session and persists across restarts. Include a Notes
        section in the docstring to track context and past mistakes.

        Args:
            skill_name: Name for the new skill/method.
            code: Full method source code starting with ``def skill_name(self, ...):``
                  indented with 4 spaces (class-body level).
            docstring: Description of what the skill does. If not already
                       present in *code*, it will be noted in the skill
                       comments.

        Returns:
            str: Success or error message.

        Notes:
            - The code must be a valid Python method definition.
            - The method should accept ``self`` as its first argument.
            - Use the Notes section in the docstring to record what worked,
              what failed, or other context for future reference.
        """
        success = self._skill_manager.add_skill(skill_name, code, docstring)
        if not success:
            return f"Failed to add skill '{skill_name}'. It may already exist (use update_skill) or the code has a syntax error."
        bound = self._bind_skill_at_runtime(skill_name, code)
        if not bound:
            return f"Skill '{skill_name}' saved to file but failed to bind at runtime."
        return f"Skill '{skill_name}' added successfully and is now available."

    def update_skill(self, skill_name: str, new_code: str, new_docstring: str | None = None) -> str:
        """Update an existing skill in the persistent skills file.

        Can modify both core skills and learned skills. The updated version
        becomes immediately available in the current session.

        Args:
            skill_name: Name of the existing skill/method to update.
            new_code: Full replacement method source code starting with
                      ``def skill_name(self, ...):`` indented with 4 spaces.
            new_docstring: Optional new docstring (should be included in
                           new_code directly).

        Returns:
            str: Success or error message.
        """
        success = self._skill_manager.update_skill(skill_name, new_code, new_docstring)
        if not success:
            return f"Failed to update skill '{skill_name}'. It may not exist or the new code has a syntax error."
        bound = self._bind_skill_at_runtime(skill_name, new_code)
        if not bound:
            return f"Skill '{skill_name}' saved to file but failed to bind at runtime."
        return f"Skill '{skill_name}' updated successfully."

    def get_skill(self, skill_name: str) -> str:
        """Read the source code of an existing skill.

        Use this to understand how a skill works before modifying it.

        Args:
            skill_name: Name of the skill/method to read.

        Returns:
            str: The full source code of the skill, or an error message.
        """
        source = self._skill_manager.get_skill_source(skill_name)
        if source is None:
            return f"Skill '{skill_name}' not found."
        return source

    def list_skills(self) -> str:
        """List all available skills with their names and documentation.

        Returns:
            str: Formatted list of all skills in the API, showing name,
                 first line of docstring, and category (core/learned/general)
        """
        skills = self._skill_manager.list_skills()
        if not skills:
            return "No skills found."
        lines = []
        for s in skills:
            if s.get("is_general", False):
                tag = "[general]"
            elif s["is_learned"]:
                tag = "[learned]"
            else:
                tag = "[core]"
            first_line = s["docstring"].split("\n")[0] if s["docstring"] else "(no description)"
            lines.append(f"  {tag} {s['name']} — {first_line}")
        return "Available skills:\n" + "\n".join(lines)

    def add_skill_note(self, skill_name: str, note: str) -> str:
        """Add a note to a skill's documentation for future reference.

        Notes are timestamped and appended to the skill's Notes section.
        Use this to record what worked, what failed, or other context.

        Args:
            skill_name: Name of the skill to annotate.
            note: Note text describing what happened (e.g. a mistake,
                  a successful approach, a parameter that worked well).

        Returns:
            str: Success or error message.
        """
        success = self._skill_manager.add_note_to_skill(skill_name, note)
        if not success:
            return f"Failed to add note to skill '{skill_name}'. It may not exist or have no docstring."
        return f"Note added to skill '{skill_name}'."
    def add_general_skill(self, skill_name: str, code: str, docstring: str = "") -> str:
        """Add a new general-purpose skill to the persistent skills file.

        General skills are higher-level, task-agnostic methods such as
        utility helpers, geometry computations, or sequencing logic.
        They still receive ``self`` and can call other API methods.

        Args:
            skill_name: Name for the new skill/method.
            code: Full method source code starting with ``def skill_name(self, ...):``
                  indented with 4 spaces (class-body level).
            docstring: Description of what the skill does.

        Returns:
            str: Success or error message.
        """
        success = self._skill_manager.add_general_skill(skill_name, code, docstring)
        if not success:
            return f"Failed to add general skill '{skill_name}'. It may already exist (use update_skill) or the code has a syntax error."
        bound = self._bind_skill_at_runtime(skill_name, code)
        if not bound:
            return f"General skill '{skill_name}' saved to file but failed to bind at runtime."
        return f"General skill '{skill_name}' added successfully and is now available."

    def build_skill_from_prompt(
        self,
        skill_name: str,
        description: str,
        *,
        general: bool = False,
    ) -> str:
        """Generate a new skill from a natural language description using an LLM.

        Queries the configured model server to produce the method source code,
        then persists and binds it via add_skill (or add_general_skill).

        Args:
            skill_name: Name for the new skill/method.
            description: Natural language description of what the skill should
                do, including expected arguments and return values.
            general: If True, store as a general-purpose skill instead of a
                learned skill.

        Returns:
            str: Success message with the generated code, or an error message.
        """
        if self._model_query_fn is None:
            return (
                "Cannot build skill from prompt: no model server configured. "
                "Set model_query_config on the API instance first."
            )

        # Build the prompt for code generation
        existing_functions_doc = self.combined_doc()
        prompt = [
            {
                "role": "system",
                "content": (
                    "You are a robotics skill programmer. You write Python methods "
                    "for a robot control API class. Each method receives `self` as "
                    "the first argument and can call any of the existing API methods "
                    "via self.<method_name>(...).\n\n"
                    "Output ONLY the method definition (starting with `    def ...`) "
                    "with a Google-style docstring. Use 4-space indentation for the "
                    "def line (class-body level). Do NOT include any markdown fences, "
                    "explanations, or text outside the method."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Write a method called `{skill_name}` that does the following:\n\n"
                    f"{description}\n\n"
                    f"The method has access to these existing API functions via self:\n\n"
                    f"{existing_functions_doc}\n\n"
                    f"Remember:\n"
                    f"- The method signature must start with `def {skill_name}(self, ...):`\n"
                    f"- Use 4-space indentation for the def line.\n"
                    f"- Include a Google-style docstring with Args and Returns.\n"
                    f"- Output ONLY the method code, nothing else."
                ),
            },
        ]

        try:
            response = self._model_query_fn(prompt)
            raw_code = response["content"]
        except Exception as e:
            return f"Failed to query model for skill generation: {e}"

        # Clean up: strip markdown fences if the model included them
        code = raw_code.strip()
        if code.startswith("```"):
            # Remove opening fence
            first_newline = code.index("\n")
            code = code[first_newline + 1 :]
        if code.endswith("```"):
            code = code[: code.rfind("```")]
        code = code.rstrip()

        # Validate the generated code parses
        try:
            ast.parse(textwrap.dedent(code))
        except SyntaxError as e:
            return f"Generated code has a syntax error: {e}\n\nGenerated code:\n{code}"

        # Persist and bind
        if general:
            result = self.add_general_skill(skill_name, code, description)
        else:
            result = self.add_skill(skill_name, code, description)

        return f"{result}\n\nGenerated code:\n{code}"

    def refine_skills_from_experience(
        self,
        *,
        task_description: str,
        executed_code: str,
        success: bool,
        reward: float,
        stdout: str = "",
        stderr: str = "",
        trial_number: int = 0,
    ) -> str:
        """Review trial results and create, update, or annotate skills based on experience.

        After each trial, this method queries the LLM with:
        - The current skill library (general + learned)
        - The code that was executed
        - Whether the trial succeeded
        - The task description, stdout/stderr logs

        The LLM then decides what skills to create, update, or annotate.
        Skills are iteratively refined across runs so they improve over time.

        Args:
            task_description: The high-level task the agent was trying to accomplish.
            executed_code: The Python code that was executed during the trial.
            success: Whether the trial was successful (task completed).
            reward: The reward obtained.
            stdout: Standard output from the trial execution.
            stderr: Standard error from the trial execution.
            trial_number: The trial index (for context).

        Returns:
            str: Summary of skill changes made, or an error message.
        """
        if self._model_query_fn is None:
            return "Cannot refine skills: no model server configured."

        # Gather current skill library
        current_skills = self.list_skills()

        # Gather source code for learned and general skills
        skill_sources = {}
        all_skills = self._skill_manager.list_skills()
        for s in all_skills:
            if s["is_learned"] or s.get("is_general", False):
                src = self._skill_manager.get_skill_source(s["name"])
                if src:
                    skill_sources[s["name"]] = {
                        "source": src,
                        "category": "general" if s.get("is_general", False) else "learned",
                    }

        # Truncate stdout/stderr to avoid token overflow
        max_log_chars = 3000
        stdout_trunc = stdout[-max_log_chars:] if len(stdout) > max_log_chars else stdout
        stderr_trunc = stderr[-max_log_chars:] if len(stderr) > max_log_chars else stderr

        skill_library_text = ""
        if skill_sources:
            for name, info in skill_sources.items():
                skill_library_text += f"\n--- [{info['category']}] {name} ---\n{info['source']}\n"
        else:
            skill_library_text = "(No learned or general skills yet)"

        existing_functions_doc = self.combined_doc()

        prompt = [
            {
                "role": "system",
                "content": (
                    "You are a robotics skill learning system. After each trial, you "
                    "analyze what happened and decide how to improve the skill library.\n\n"
                    "You can perform these actions:\n"
                    "1. CREATE a new general skill (task-agnostic utility, e.g. approach_and_grasp, "
                    "   place_at_position, compute_approach_offset)\n"
                    "2. CREATE a new learned skill (task-specific, e.g. grasp_alphabet_soup_can)\n"
                    "3. UPDATE an existing skill (fix bugs, improve parameters, add robustness)\n"
                    "4. ADD_NOTE to an existing skill (record what worked/failed for future reference)\n"
                    "5. NO_CHANGE if the current skills are adequate\n\n"
                    "Output a JSON array of actions. Each action is an object with:\n"
                    "- \"action\": one of \"create_general\", \"create_learned\", \"update\", \"add_note\", \"no_change\"\n"
                    "- \"skill_name\": the method name\n"
                    "- \"code\": (for create/update) full method source starting with `    def skill_name(self, ...):` "
                    "  with 4-space indentation and a Google-style docstring\n"
                    "- \"note\": (for add_note) the note text\n"
                    "- \"reason\": short explanation of why this change helps\n\n"
                    "Output ONLY the JSON array, no markdown fences or extra text.\n\n"
                    "Guidelines:\n"
                    "- General skills should be reusable across different tasks/objects\n"
                    "- Learned skills can be specific to certain objects or scenarios\n"
                    "- If a skill failed, update it with fixes rather than creating a new one\n"
                    "- If the trial succeeded, add notes about what worked\n"
                    "- If you see repeated patterns in the executed code, extract them into skills\n"
                    "- Keep skills focused and composable — prefer small, single-purpose skills\n"
                    "- Skills receive `self` and can call any existing API method via self.<method>()"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"## Trial {trial_number} Results\n"
                    f"**Task:** {task_description}\n"
                    f"**Success:** {success}\n"
                    f"**Reward:** {reward}\n\n"
                    f"## Executed Code\n```python\n{executed_code}\n```\n\n"
                    f"## Console Output\n"
                    f"**stdout:**\n```\n{stdout_trunc}\n```\n"
                    f"**stderr:**\n```\n{stderr_trunc}\n```\n\n"
                    f"## Current Skill Library\n{skill_library_text}\n\n"
                    f"## Available API Methods (via self)\n{existing_functions_doc}\n\n"
                    f"Based on this trial, what skills should be created, updated, or annotated? "
                    f"Output a JSON array of actions."
                ),
            },
        ]

        try:
            response = self._model_query_fn(prompt)
            raw_response = response["content"]
        except Exception as e:
            return f"Failed to query model for skill refinement: {e}"

        # Parse the JSON response
        try:
            # Strip markdown fences if present
            cleaned = raw_response.strip()
            if cleaned.startswith("```"):
                first_nl = cleaned.index("\n")
                cleaned = cleaned[first_nl + 1:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:cleaned.rfind("```")]
            cleaned = cleaned.strip()

            actions = json.loads(cleaned)
        except (json.JSONDecodeError, ValueError) as e:
            return f"Failed to parse skill refinement response: {e}\n\nRaw response:\n{raw_response}"

        if not isinstance(actions, list):
            return f"Expected a JSON array of actions, got: {type(actions).__name__}"

        results = []
        for action in actions:
            act_type = action.get("action", "")
            skill_name = action.get("skill_name", "")
            code = action.get("code", "")
            note = action.get("note", "")
            reason = action.get("reason", "")

            if act_type == "no_change":
                results.append(f"No changes needed: {reason}")
                continue

            if act_type == "create_general":
                result = self.add_general_skill(skill_name, code, reason)
                results.append(f"[create_general] {skill_name}: {result}")
            elif act_type == "create_learned":
                result = self.add_skill(skill_name, code, reason)
                results.append(f"[create_learned] {skill_name}: {result}")
            elif act_type == "update":
                result = self.update_skill(skill_name, code)
                results.append(f"[update] {skill_name}: {result}")
            elif act_type == "add_note":
                result = self.add_skill_note(skill_name, note)
                results.append(f"[add_note] {skill_name}: {result}")
            else:
                results.append(f"[unknown action] {act_type}: skipped")

        return "\n".join(results) if results else "No skill changes made."
        # --------------------------------------------------------------------- #
    # Mistake tracking & success recording
    # --------------------------------------------------------------------- #

    def record_mistake(
        self,
        scenario: str,
        description: str,
        *,
        category: str = "general",
        error_message: str = "",
        code_snippet: str = "",
        resolution: str = "",
        severity: str = "medium",
        context: dict[str, Any] | None = None,
    ) -> str:
        """Record a mistake that happened during a task for future reference.

        Categories to use:
          - ``grasp_failure``, ``collision``, ``perception``, ``planning``,
            ``timing``, ``placement``, ``approach``, ``general``.

        Args:
            scenario: Task name / scenario identifier.
            description: What went wrong in plain language.
            category: One of the categories listed above.
            error_message: Raw error / traceback if available.
            code_snippet: The code that caused the mistake.
            resolution: How to fix or avoid this mistake (if known).
            severity: ``low``, ``medium``, or ``high``.
            context: Any extra key-value context.

        Returns:
            str: Confirmation message with the mistake ID.
        """
        mistake_id = self._mistake_tracker.record_mistake(
            scenario,
            description,
            category=category,
            error_message=error_message,
            code_snippet=code_snippet,
            resolution=resolution,
            severity=severity,
            context=context,
        )
        return f"Mistake recorded for '{scenario}' (id={mistake_id}, category={category})."

    def resolve_mistake(self, scenario: str, mistake_id: str, resolution: str) -> str:
        """Add or update the resolution for a previously recorded mistake.

        Args:
            scenario: The scenario the mistake belongs to.
            mistake_id: The mistake ID (returned by ``record_mistake``).
            resolution: Description of how to avoid this mistake.

        Returns:
            str: Success or error message.
        """
        ok = self._mistake_tracker.resolve_mistake(scenario, mistake_id, resolution)
        if ok:
            return f"Resolution updated for mistake '{mistake_id}' in '{scenario}'."
        return f"Could not find mistake '{mistake_id}' in scenario '{scenario}'."

    def record_task_success(
        self,
        scenario: str,
        code: str,
        *,
        description: str = "",
        reward: float = 1.0,
        task_completed: bool = True,
        context: dict[str, Any] | None = None,
    ) -> str:
        """Record a successful task execution so it can be referenced or
        converted into a reusable skill later.

        Args:
            scenario: Task name / scenario identifier.
            code: The full code that succeeded.
            description: What the code does and why it worked.
            reward: The reward achieved (0.0 to 1.0).
            task_completed: Whether the task was fully completed.
            context: Extra context (e.g. object names, special parameters).

        Returns:
            str: Confirmation message with the success entry ID.
        """
        success_id = self._mistake_tracker.record_success(
            scenario,
            code,
            description=description,
            reward=reward,
            task_completed=task_completed,
            context=context,
        )
        return f"Success recorded for '{scenario}' (id={success_id}, reward={reward})."

    def get_scenario_briefing(self, scenario: str) -> str:
        """Get a summary of past mistakes and successful approaches for a scenario.

        Use this BEFORE attempting a task to learn from past experience.

        Args:
            scenario: Task name / scenario identifier.

        Returns:
            str: Human-readable briefing with mistakes and successes.
        """
        return self._mistake_tracker.get_scenario_summary(scenario)

    def get_common_mistakes(self, *, min_frequency: int = 1) -> str:
        """Get a cross-scenario summary of the most common mistakes.

        Args:
            min_frequency: Only include mistakes seen at least this many times.

        Returns:
            str: Human-readable summary of common mistakes.
        """
        return self._mistake_tracker.get_all_common_mistakes(
            min_frequency=min_frequency,
        )

    def list_tracked_scenarios(self) -> str:
        """List all scenarios that have recorded mistakes or successes.

        Returns:
            str: Formatted list of scenarios with mistake and success counts.
        """
        scenarios = self._mistake_tracker.list_scenarios()
        if not scenarios:
            return "No scenarios tracked yet."
        lines = ["Tracked scenarios:"]
        for sc in scenarios:
            lines.append(
                f"  {sc['name']} — {sc['mistake_count']} mistakes, "
                f"{sc['success_count']} successes"
            )
            if sc["description"]:
                lines.append(f"    {sc['description']}")
        return "\n".join(lines)

    def search_past_mistakes(self, query: str) -> str:
        """Search all recorded mistakes across scenarios by keyword.

        Args:
            query: Search term (case-insensitive).

        Returns:
            str: Matching mistakes with their scenario and resolution.
        """
        results = self._mistake_tracker.search_mistakes(query)
        if not results:
            return f"No mistakes found matching '{query}'."
        lines = [f"Found {len(results)} mistake(s) matching '{query}':"]
        for scenario_name, m in results[:15]:
            freq = m.get("frequency", 1)
            lines.append(
                f"  [{scenario_name}] [{m['category']}] (x{freq}) {m['description']}"
            )
            if m.get("resolution"):
                lines.append(f"    Resolution: {m['resolution']}")
        return "\n".join(lines)

    def build_skill_from_success(
        self,
        scenario: str,
        skill_name: str,
        *,
        success_index: int = 0,
        docstring: str = "",
    ) -> str:
        """Convert a recorded successful approach into a reusable skill.

        Args:
            scenario: The scenario whose success to convert.
            skill_name: Name for the new skill method.
            success_index: Index into the successes list (0 = best reward).
            docstring: Optional docstring override.

        Returns:
            str: Success or error message.
        """
        successes = self._mistake_tracker.get_successes_for_scenario(scenario)
        if not successes:
            return f"No successful approaches recorded for scenario '{scenario}'."
        if success_index >= len(successes):
            return (
                f"Only {len(successes)} successes recorded for '{scenario}'. "
                f"Index {success_index} is out of range."
            )
        success = successes[success_index]
        code = success.get("code", "")
        if not code:
            return f"Success entry {success_index} for '{scenario}' has no code."

        desc = success.get("description", "") or docstring
        notes = (
            f"Built from successful execution of scenario '{scenario}' "
            f"(reward={success.get('reward', '?')}, "
            f"recorded={success.get('timestamp', '?')})."
        )
        code_lines = code.strip().splitlines()
        indented_body = "\n".join(f"        {line}" for line in code_lines)

        method_code = (
            f"    def {skill_name}(self):\n"
            f'        """{desc}\n'
            f"\n"
            f"        Notes:\n"
            f"            {notes}\n"
            f'        """\n'
            f"{indented_body}\n"
        )

        return self.add_skill(skill_name, method_code, desc)
    # === GENERAL SKILLS START ===
    # General-purpose skills below this line. These are task-agnostic methods
    # (utilities, geometry, sequencing) that are dynamically added/modified.
    # === GENERAL SKILLS END ===

    # === LEARNED SKILLS START ===
    # Skills below this line are dynamically added/modified by the LLM.
    # Each skill should have a docstring with Args, Returns, and Notes sections.
    # The Notes section tracks context, past mistakes, and what worked.
    # === LEARNED SKILLS END ===
