import pathlib
import time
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

# ------------------------------- Control API ------------------------------
class FrankaLiberoHillClimbApi(FrankaLiberoPrivilegedApi):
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

    def functions(self) -> dict[str, Any]:
        return {
            # "get_object_pose": self.get_object_pose,
            # "sample_grasp_pose": self.sample_grasp_pose,
            "get_ee_pose": self.get_ee_pose,
            "goto_pose": self.goto_pose,
            "open_gripper": self.open_gripper,
            "close_gripper": self.close_gripper,
            ###### CuRobo functions ######
            # "get_grasp_poses": self.get_grasp_poses,
            # "goto_pose_interactive_cartesian": self.goto_pose_interactive_cartesian,
            "plan_grasp_trajectory": self.plan_grasp_trajectory,
            # "update_curobo_world": self.update_curobo_world,
            "execute_joint_trajectory": self.execute_joint_trajectory,
            "get_object_mask": self.get_object_mask,
            # "update_curobo_world_with_object": self.update_curobo_world_with_object,
            "plan_with_grasped_object": self.plan_with_grasped_object,
            ###### Multiview functions ######
            "get_object_3d_points_and_masks_from_language": self.get_object_3d_points_and_masks_from_language,
            # "segment_sam3_point_prompt": self.segment_sam3_point_prompt,
            # "segment_sam3_text_prompt": self.segment_sam3_text_prompt,
            # "point_prompt_molmo": self.point_prompt_molmo,
            "depth_to_pointcloud": depth_to_pointcloud,
            "get_observation": self.get_observation,
            ###### Hillclimb functions ######
            "query_VLM": self.query_VLM,
            "query_VLM_yes_no": self.query_VLM_yes_no,
            "get_oriented_bounding_box_from_3d_points": self.get_oriented_bounding_box_from_3d_points,
            "get_top_down_grasp_from_obb": self.get_top_down_grasp_from_obb,
            "filter_noise": self.filter_noise,
            "goto_home_joint_position": self.goto_home_joint_position,
        }

    def get_observation(self) -> dict[str, Any]:
        """Get the observation of the environment.
        Returns:
            observation:
                A dictionary containing the observation of the environment.
                The dictionary contains the following keys:
                - ["agentview"]["images"]["rgb"]: Current color camera image as a numpy array of shape (H, W, 3), dtype uint8.
                - ["agentview"]["images"]["depth"]: Current depth camera image as a numpy array of shape (H, W, 1), dtype float32.
                - ["agentview"]["intrinsics"]: Camera intrinsic matrix as a numpy array of shape (3, 3), dtype float64.
                - ["agentview"]["pose_mat"]: Camera extrinsic matrix as a numpy array of shape (4, 4), dtype float64.
                - ["robot0_eye_in_hand"]["images"]["rgb"]: Current wrist camera image as a numpy array of shape (H, W, 3), dtype uint8.
                - ["robot0_eye_in_hand"]["images"]["depth"]: Current wrist camera depth image as a numpy array of shape (H, W, 1), dtype float32.
                - ["robot0_eye_in_hand"]["intrinsics"]: Wrist camera intrinsic matrix as a numpy array of shape (3, 3), dtype float64.
                - ["robot0_eye_in_hand"]["pose_mat"]: Wrist camera extrinsic matrix as a numpy array of shape (4, 4), dtype float64.
                - ["robot_cartesian_pos"]: Current end-effector (panda_hand) pose in the robot/world frame as a numpy array of shape (8,), dtype float64. The first 3 elements are the robot's end-effector XYZ, the next 4 elements are the quaternion wxyz, and the last element is the gripper position normalized, 0 (closed) to 1 (open).
                - ["robot_joint_pos"]: Current joint positions as a numpy array of shape (7,), dtype float64. The last element is the gripper position normalized, 0 (closed) to 1 (open).
        """
        obs = self._env.get_observation()
        return obs

    def get_ee_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the current end-effector pose in the world frame.

        Returns:
            position: (3,) XYZ in meters.
            quaternion_wxyz: (4,) WXYZ unit quaternion.
        """
        obs = self._env.get_observation()
        # q = np.asarray(obs["robot_joint_pos"], dtype=np.float64)
        # # Note: I think this is implementation is quite noisy and should be replaced with a more accurate FK implementation.
        # pos, quat = robot_joint_position_to_ee_pose(q, ee_link_name="panda_hand")
        return obs["robot_cartesian_pos"][:3], obs["robot_cartesian_pos"][3:7]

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

    def get_oriented_bounding_box_from_3d_points(self, points: np.ndarray) -> dict[str, Any]:
        """Get the oriented bounding box from 3D points.

        Args:
            points: np.ndarray: The 3D points to get the oriented bounding box from.
                Shape: (N, 3), dtype float64.

        Returns:
            dict[str, Any]: The oriented bounding box. The dictionary contains the following keys:
                - "center": np.ndarray: The center of the oriented bounding box in point cloud frame.
                - "extent": np.ndarray: The extent of the oriented bounding box.
                - "R": np.ndarray: The rotation matrix of the oriented bounding box in point cloud frame.
        
        Example:
            >>> points = np.random.randn((100, 3))
            >>> obb = get_oriented_bounding_box_from_3d_points(points)
        """
        # inject some noise to the points
        points = points + np.random.normal(0, 0.0001, points.shape)
        o3d_points = o3d.geometry.PointCloud()
        o3d_points.points = o3d.utility.Vector3dVector(points)
        o3d_points, ind = o3d_points.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        obb = o3d_points.get_oriented_bounding_box()
        return {
            "center": obb.center,
            "extent": obb.extent,
            "R": obb.R,
        }

    def get_top_down_grasp_from_obb(
        self, 
        obb: dict[str, Any], 
    ) -> tuple[np.ndarray, np.ndarray]:
        """Generate a top-down grasp pose from an oriented bounding box.

        Args:
            obb: The oriented bounding box dictionary returned by get_oriented_bounding_box_from_3d_points.

        Returns:
            position: (3,) XYZ in meters.
            quaternion_wxyz: (4,) WXYZ unit quaternion.
        """
        center = np.array(obb["center"])
        extent = np.array(obb["extent"])
        R = np.array(obb["R"])

        # 1. Identify vertical axis (closest to world Z)
        z_world = np.array([0, 0, 1])
        dots = np.abs(R.T @ z_world)
        vertical_idx = np.argmax(dots)

        # Calculate top center
        vertical_axis = R[:, vertical_idx]
        if vertical_axis[2] < 0:
            vertical_axis = -vertical_axis
        
        top_center = center + vertical_axis * (extent[vertical_idx] / 2)

        # 2. Identify the horizontal axes
        horizontal_indices = [i for i in range(3) if i != vertical_idx]

        # 3. Choose the shortest horizontal dimension for the gripper closing direction
        if extent[horizontal_indices[0]] < extent[horizontal_indices[1]]:
            grasp_axis_idx = horizontal_indices[0]
        else:
            grasp_axis_idx = horizontal_indices[1]

        grasp_axis = R[:, grasp_axis_idx]
        # Project to horizontal plane
        grasp_axis[2] = 0
        if np.linalg.norm(grasp_axis) < 1e-6:
            grasp_axis = np.array([1, 0, 0])
        else:
            grasp_axis = grasp_axis / np.linalg.norm(grasp_axis)

        # 4. Construct Grasp Rotation Matrix
        # Z_gripper points down (-Z world)
        z_gripper = np.array([0, 0, -1])

        # Y_gripper aligns with the object's shortest horizontal axis
        y_gripper = grasp_axis

        # Ensure orthogonality
        x_gripper = np.cross(y_gripper, z_gripper)
        x_gripper = x_gripper / np.linalg.norm(x_gripper)
        y_gripper = np.cross(z_gripper, x_gripper)

        R_grasp = np.column_stack((x_gripper, y_gripper, z_gripper))

        # Convert to quaternion (wxyz)
        quat = vtf.SO3.from_matrix(R_grasp).wxyz

        # Position
        # z_offset: Vertical offset to apply to the grasp center (in meters). Defaults to -0.04 meters to grasp slightly lower than the center for a secure grip.
        z_offset = -0.04 #idk why this is it but it works
        pos = top_center + np.array([0, 0, z_offset])

        return pos, quat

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

    def filter_noise(self, points: np.ndarray, colors: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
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
        
        Args:
            object_name: The name of the object to sample a grasp pose for, in underscore separated lowercase words.
            use_multiview: If True, uses the wrist camera as well as the main camera for grasp sampling.

        Returns:
            positions: (N, 3) array of grasp positions in world frame.
            quaternions: (N, 4) array of grasp quaternions in world frame.
            scores: (N,) array of grasp scores.
        """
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
            wrist_rgb = obs[self.wrist_camera_name]["images"]["rgb"]
            wrist_rgb_pil = Image.fromarray(wrist_rgb).convert("RGB")

            agentview_pc = depth_to_pointcloud(depth, agentview_intrinsics)
            wrist_depth = obs[self.wrist_camera_name]["images"]["depth"][:, :, 0]
            wrist_pc = depth_to_pointcloud(wrist_depth, wrist_intrinsics)
            wrist_pc_world = self._transform_points(wrist_pc, wrist_extrinsics)
            wrist_pc_agentview = self._transform_points(wrist_pc_world, np.linalg.inv(agentview_extrinsics))
            
            agentview_pc_segment = self._get_pc_segmentation_points(agentview_pc, mask_bool)
            wrist_mask_bool, wrist_point_px, _ = self._segment_object_from_language(wrist_rgb_pil, object_name)
            if wrist_point_px is None:
                raise ValueError(f"Could not segment object '{object_name}'")
            wrist_pc_agentview_segment = self._get_pc_segmentation_points(wrist_pc_agentview, wrist_mask_bool)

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
        """Create a CuRobo WorldConfig from the current observation: uses this camera's depth, intrinsics, and pose to build the world, split by object_mask. Stores the result for use by plan_grasp_trajectory.
        
        """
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
        object_mask: np.ndarray, #| None = None,
        grasp_poses: list[tuple[np.ndarray, np.ndarray]], #| None = None,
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
            object_mask: precomputed mask (H, W) of the object.
            grasp_poses: list of (position (3,), quaternion_wxyz (4,)) in world frame.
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
                return False, None, None
            k = min(top_k_grasps, len(positions))
            order = np.argsort(-scores)[:k] if scores is not None and len(scores) else np.arange(k)
            grasps_to_try = [(positions[i], quaternions[i]) for i in order]
        else:
            grasps_to_try = [(np.asarray(p), np.asarray(q)) for p, q in grasp_poses]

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
            mask_bool: (H, W) binary mask of the object or None if no mask was found.
            point_xy: (x, y) center point of the mask, or None if no mask was found.
            scores: (N,) array of scores for the object, or None if no mask was found.
        """
        if self.use_sam3:
            # use Molmo first 
            dets = self.molmo_point_fn(image, objects=[object_name])
            point = dets.get(object_name)
            if point is None or any(coord is None for coord in point):
                print(f"Molmo returned no points for '{object_name}', using SAM3 to segment the object.")
                results = self.sam3_seg_fn(image, text_prompt=object_name)
            else:
                point_coords = (float(point[0]), float(point[1]))
                results = self.sam3_point_prompt_fn(image, point_coords=point_coords)
                if len(results) == 0:
                    print(f"SAM3 returned no masks for '{object_name}' given Molmo pts, using SAM3 to segment the object.")
                    results = self.sam3_seg_fn(image, text_prompt=object_name)
                
            
            if len(results) == 0:
                print(f"Unable to segment the object '{object_name}' with SAM3 or Molmo, returning None.")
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

        NOTE: the grasped object must not be in collision with the scene before calling this function. First lift the object then plan the trajectory to the target pose.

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
            object_name_for_attach,
            robot_collision_sphere_buffer=robot_collision_sphere_buffer,
            collision_activation_distance=collision_activation_distance,
            debug_out_dir=debug_out_dir,
            **kwargs,
        )
        return success, joint_traj
    
    def get_object_3d_points_and_masks_from_language(
        self,
        text_prompt: str,
        use_multiview: bool = True,
    ) -> dict[str, Any]:
        """Segment an object using text prompt across multiple views (agentview and wrist).
        
        Uses Molmo to locate the object in both camera views, then SAM3 for
        segmentation. Returns the masks and 3D points that appear in both views.
        
        Args:
            text_prompt: Text description of the object to segment.
            use_multiview: If True, uses the wrist camera as well as the main camera for segmentation.
            
        Returns:
            dict containing:
                - "agentview_mask": np.ndarray of shape (H, W), dtype bool
                - "wrist_mask": np.ndarray of shape (H, W), dtype bool (None if single view)
                - "points_3d": np.ndarray of shape (N, 3), 3D points in world frame
                - "agentview_score": float, SAM3 confidence score
                - "wrist_score": float, SAM3 confidence score (None if single view)
        """
        obs = self.get_observation()
        
        cameras = [self.camera_name]
        if use_multiview:
            cameras.append(self.wrist_camera_name)
            
        camera_data = {}
        
        for cam_name in cameras:
            # get images from camera
            rgb = obs[cam_name]["images"]["rgb"]
            depth = obs[cam_name]["images"]["depth"]
            intrinsics = obs[cam_name]["intrinsics"]
            extrinsics = obs[cam_name]["pose_mat"]
            
            # use Molmo to point prompt
            points = self.point_prompt_molmo(rgb, text_prompt)
            point = points[text_prompt]
            
            # Get SAM3 segmentations
            if point[0] is not None:
                masks = self.segment_sam3_point_prompt(rgb, point)
                mask_data = max(masks, key=lambda x: x["score"])
            else:
                masks = self.segment_sam3_text_prompt(rgb, text_prompt)
                mask_data = max(masks, key=lambda x: x["score"])
            
            mask = mask_data["mask"]
            score = mask_data["score"]
            
            # Get 3D points in camera frame
            pts_camera = depth_to_pointcloud(depth, intrinsics, subsample_factor=1)
            
            # Transform to world frame
            pts_homogeneous = np.concatenate([pts_camera, np.ones((len(pts_camera), 1))], axis=1) # add column of ones
            pts_world = (extrinsics @ pts_homogeneous.T).T[:, :3]
            
            # Apply mask - ensure shapes match
            mask_flat = mask.flatten()
            if len(pts_world) != len(mask_flat):
                print(f"Warning: Point cloud size ({len(pts_world)}) doesn't match mask size ({len(mask_flat)}) for {cam_name}")
                min_len = min(len(pts_world), len(mask_flat))
                pts_3d = pts_world[:min_len][mask_flat[:min_len]]
            else:
                pts_3d = pts_world[mask_flat]
            
            camera_data[cam_name] = {
                "mask": mask,
                "score": score,
                "points_3d": pts_3d
            }
        
        agent_data = camera_data[self.camera_name]
        agent_pts_3d = agent_data["points_3d"]
        
        points_3d = agent_pts_3d
        
        wrist_mask = None
        wrist_score = None
        wrist_pts_3d = None
        
        if use_multiview and self.wrist_camera_name in camera_data:
            # Takes the union of the points from the wrist and agent view if they are close enough, otherwise takes the view with the higher score.
            wrist_data = camera_data[self.wrist_camera_name]
            wrist_pts_3d = wrist_data["points_3d"]
            wrist_mask = wrist_data["mask"]
            wrist_score = wrist_data["score"]
            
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
                if min_distances.min() < threshold:
                    points_3d = np.concatenate([agent_pts_3d, wrist_pts_3d])
                else:
                    if wrist_score > agent_data["score"]:
                        points_3d = wrist_pts_3d
                    else:
                        points_3d = agent_pts_3d
            elif len(wrist_pts_3d) > 0:
                points_3d = wrist_pts_3d
            elif len(agent_pts_3d) > 0:
                points_3d = agent_pts_3d
            else:
                print(f"Warning: No points found for {text_prompt}")
                points_3d = np.array([]).reshape(0, 3)
        
        return {
            "agentview_mask": agent_data["mask"],
            "wrist_mask": wrist_mask,
            "points_3d": np.asarray(points_3d),
            "agentview_points_3d": np.asarray(agent_pts_3d),
            "wrist_points_3d": np.asarray(wrist_pts_3d),
            "agentview_score": agent_data["score"],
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
            >>> obs = get_observation()
            >>> rgb = obs["agentview"]["images"]["rgb"]
            >>> masks = segment_sam3(rgb, text_prompt="red mug")
        """
        return self.sam3_seg_fn(rgb, text_prompt=text_prompt)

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
        
        Example:
            >>> image = obs["agentview"]["images"]["rgb"]
            >>> point = point_prompt_molmo(image, text_prompt="red mug")
        """
        return self.molmo_point_fn(Image.fromarray(image), objects=[text_prompt])
    
    def _query_vlm_core(self, question: str, prompt_suffix: str = "", use_multiview: bool = False, debug: bool = False) -> str | None:
        """Core logic for querying VLM."""
        import os
        from hyrl.utils.launch_utils import (
            ModelQueryArgs,
            _get_visual_feedback,
            _query_model,
        )

        # 1. Get visual feedback from the environment
        if not hasattr(self._env, "render"):
            raise RuntimeError("Environment does not support rendering for VLM query.")

        visual_feedback_base64_list, _ = _get_visual_feedback(self._env, use_wrist_camera=use_multiview)
        if visual_feedback_base64_list is None or len(visual_feedback_base64_list) == 0:
            raise RuntimeError("Failed to get visual feedback from environment.")

        # 2. Construct the prompt
        prompt_content = [
            {
                "type": "text",
                "text": f"{question}{prompt_suffix}",
            },
        ]
        for i, visual_feedback_base64 in enumerate(visual_feedback_base64_list):
            if i == 0:
                text = "This is an image of the current state of the environment from the external camera."
            else:
                text = "This is an image of the current state of the environment from the wrist camera."
            prompt_content.append(
                {
                    "type": "text",
                    "text": text,
                },
            )
            prompt_content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": visual_feedback_base64},
                },
            )
        messages = [
            {
                "role": "user",
                "content": prompt_content,
            }
        ]

        # 3. Configure Model Query
        # Using defaults matching launch.py or env vars
        # server_url = os.getenv("HYRL_VLLM_SERVER_URL", "http://128.32.175.42:8110/chat/completions")
        server_url = os.getenv("HYRL_VLLM_SERVER_URL", "http://127.0.0.1:8110/chat/completions")
        model = os.getenv("HYRL_VLM_MODEL", "gcp/google/gemini-3-pro")

        args = ModelQueryArgs(
            model=model,
            server_url=server_url,
            temperature=1.0, #0.1,  # Low temperature for deterministic yes/no
            max_tokens=2000,
            api_key=None,
            debug=debug,
        )

        # 4. Query the model
        try:
            response = _query_model(args, messages)
            print("the query was:", question)
            content = response["content"]
            if content is not None:
                print("the response was:", content)
            else:
                print("Warning: VLM returned None response.")
            return content
        except Exception as e:
            print(f"Error querying VLM: {e}")
            return None

    def query_VLM(self, question: str, use_multiview: bool = False) -> bool:
        """Query the VLM model with a question and return the response given an image of the environment from the agentview camera.
        
        Args:
            question: The question to ask the VLM model.
            use_multiview: If True, uses the wrist camera as well as the main camera as input for asking the question.
        Returns:
            True/False based on the response.
        """
        content = self._query_vlm_core(question, use_multiview=use_multiview)
        
        if content is None:
            return False
            
        # 5. Parse the answer
        if "yes" in content:
            return True
        elif "no" in content:
            return False
        else:
            print(f"Warning: VLM returned ambiguous response: '{content}'. Defaulting to False.")
            return False
    
    def query_VLM_yes_no(self, question: str, use_multiview: bool = False) -> bool:
        """Query the VLM model with a yes or no question and return the response given an image of the environment from the agentview camera as a boolean.
        
        Args:
            question: The yes or no question to ask the VLM model.
            use_multiview: If True, uses the wrist camera as well as the main camera as input for asking the question.
        Returns:
            True if the answer is yes, False otherwise.
        """
        content = self._query_vlm_core(
            question, 
            prompt_suffix="\\nPlease answer with exactly 'Yes' or 'No'.",
            use_multiview=use_multiview,
            debug=False
        )
        
        if content is None:
            return False
            
        content = content.strip().lower()
            
        # 5. Parse the answer
        if "yes" in content:
            return True
        elif "no" in content:
            return False
        else:
            print(f"Warning: VLM returned ambiguous response: '{content}'. Defaulting to False.")
            return False
    
    def goto_home_joint_position(self) -> None:
        """Return the arm to its reset joint configuration with high manipulability"""
        home = getattr(self._env, "home_joint_position", None)
        if home is None:
            raise RuntimeError("Home joint position is unavailable in the current environment.")
        joints = np.asarray(home, dtype=np.float64).reshape(7)
        self._env.move_to_joints_blocking(joints)