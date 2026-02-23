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
class FrankaLiberoApi(FrankaLiberoPrivilegedApi):
    """Robot control helpers for Franka.

    Functions:
      - get_object_pose(object_name: str) -> (position: np.ndarray, quaternion_wxyz: np.ndarray):
      - sample_grasp_pose(object_name: str) -> (position: np.ndarray, quaternion_wxyz: np.ndarray):
      - get_ee_pose() -> (position: np.ndarray, quaternion_wxyz: np.ndarray):
      - goto_pose(position: np.ndarray, quaternion_wxyz: np.ndarray, z_approach: float = 0.0) -> None
      - open_gripper() -> None
      - close_gripper() -> None
      - get_grasp_poses(object_name: str, top_k: int, use_multiview: bool = False) -> (positions, quaternions, scores):
      - update_curobo_world(depth_image: np.ndarray, object_mask: np.ndarray, intrinsics: np.ndarray, camera_pose: np.ndarray | None = None, **kwargs: Any) -> WorldConfig
      - plan_grasp_trajectory(object_name: str, object_mask: np.ndarray | None = None, grasp_poses: list[tuple[np.ndarray, np.ndarray]] | None = None, top_k_grasps: int = 15, use_world_collision: bool = True, robot_distance_threshold: float = 0.15, robot_collision_sphere_buffer: float | None = -0.01, collision_activation_distance: float | None = 0.001, world_config: Any = None, use_multiview: bool = False, **kwargs: Any) -> (success, joint_trajectory, goalset_index)
      - execute_joint_trajectory(joint_trajectory: np.ndarray, subsample: int = 1, tolerance: float = 0.01, max_steps: int = 120) -> None
      - get_object_mask(object_name: str) -> np.ndarray | None
      - update_curobo_world_with_object(object_name: str, object_mask: np.ndarray | None = None, camera_name: str | None = None, robot_distance_threshold: float = 0.15, robot_file: str = "franka.yml", object_name_in_world: str | None = None, scene_name: str = "scene", **kwargs: Any) -> WorldConfig
      - plan_with_grasped_object(target_pose: tuple[np.ndarray, np.ndarray], object_name: str, object_pose: tuple[np.ndarray, np.ndarray] | None = None, object_mask: np.ndarray | None = None, world_config: Any = None, robot_collision_sphere_buffer: float | None = -0.01, collision_activation_distance: float | None = 0.001, **kwargs: Any) -> (success, joint_trajectory)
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
            "get_object_pose": self.get_object_pose,
            "sample_grasp_pose": self.sample_grasp_pose,
            "get_ee_pose": self.get_ee_pose,
            "goto_pose": self.goto_pose,
            "open_gripper": self.open_gripper,
            "close_gripper": self.close_gripper,
            ###### CuRobo functions ######
            "get_grasp_poses": self.get_grasp_poses,
            "plan_grasp_trajectory": self.plan_grasp_trajectory,
            "update_curobo_world": self.update_curobo_world,
            "execute_joint_trajectory": self.execute_joint_trajectory,
            "get_object_mask": self.get_object_mask,
            "update_curobo_world_with_object": self.update_curobo_world_with_object,
            "plan_with_grasped_object": self.plan_with_grasped_object,
        }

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
        
        Args:
            object_name: The name of the object to sample a grasp pose for, in underscore separated lowercase words.
            top_k: The number of grasp poses to return.
            use_multiview: If True, uses the wrist camera as well as the main camera for grasp sampling.

        Returns:
            positions: (N, 3) array of grasp positions in world frame.
            quaternions: (N, 4) array of grasp quaternions in world frame.
            scores: (N,) array of grasp scores.
        """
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
        """Create a CuRobo WorldConfig from a depth image and object mask. See hyrl.integrations.curobo.create_curobo_world_from_depth. Stores the result for use by plan_grasp_trajectory.
        
        Args:
            depth_image: (H, W) depth image in meters.
            object_mask: (H, W) boolean mask of the object to create a world for.
            intrinsics: (3, 3) camera intrinsic matrix.
            camera_pose: (4, 4) camera pose matrix.
            **kwargs: Additional arguments to pass to create_curobo_world_from_depth.

        Returns:
            The WorldConfig that was stored in self._curobo_world_config.
        """
        world = create_curobo_world_from_depth(
            depth_image, object_mask, intrinsics, camera_pose=camera_pose, **kwargs
        )
        self._curobo_world_config = world
        return world

    def create_curobo_world_from_pointcloud(
        self,
        point_cloud: np.ndarray,
        object_mask: np.ndarray,
        **kwargs: Any,
    ):
        """Create a CuRobo WorldConfig from a point cloud and per-point object mask. See hyrl.integrations.curobo.create_curobo_world_from_pointcloud. Stores the result for use by plan_grasp_trajectory.
        
        Args:
            point_cloud: (N, 3) array of points.
            object_mask: (N,) array of object masks.
            **kwargs: Additional arguments to pass to create_curobo_world_from_pointcloud.

        Returns:
            The WorldConfig that was stored in self._curobo_world_config.
        """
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
        
        Args:
            object_mask: (H, W) boolean mask of the object to create a world for.
            camera_name: Name of the camera to use for the world.
            object_name: Name of the object to create a world for.
            scene_name: Name of the scene to create a world for.
            **kwargs: Additional arguments to pass to create_curobo_world_from_depth.

        Returns:
            The WorldConfig that was stored in self._curobo_world_config.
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
            object_name_for_attach,
            robot_collision_sphere_buffer=robot_collision_sphere_buffer,
            collision_activation_distance=collision_activation_distance,
            debug_out_dir=debug_out_dir,
            **kwargs,
        )
        return success, joint_traj
    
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
            >>> obs = get_observation()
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
        
        Example:
            >>> image = obs["agentview"]["images"]["rgb"]
            >>> point = point_prompt_molmo(image, text_prompt="red mug")
        """
        return self.molmo_point_fn(Image.fromarray(image), objects=[text_prompt])