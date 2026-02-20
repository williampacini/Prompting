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
from hyrl.integrations.grasp_graspnet import init_contact_graspnet
from hyrl.integrations.molmo import init_molmo
from hyrl.integrations.sam2 import init_sam2_point_prompt
from hyrl.integrations.sam3 import init_sam3, init_sam3_point_prompt
from hyrl.integrations.pyroki import init_pyroki, init_pyroki_trajopt

from hyrl.utils.camera_utils import obs_get_rgb
from hyrl.utils.depth_utils import (
    deproject_pixel_to_camera,
    depth_color_to_pointcloud,
    depth_to_pointcloud,
    depth_to_rgb,
)
from hyrl.integrations.franka_libero_privileged_api import FrankaLiberoPrivilegedApi

# ------------------------------- Control API ------------------------------
class FrankaLiberoApiReducedMultiview(ApiBase):
    """Robot control helpers for Franka.
    """
    _TCP_OFFSET = np.array([0.0, 0.0, -0.1], dtype=np.float64)

    def __init__(self, env: BaseEnv) -> None:
        super().__init__(env)
        # Initialize perception models for non-privileged API
        # if self.use_sam3:
        self.sam3_seg_fn = init_sam3()
        self.sam3_point_prompt_fn = init_sam3_point_prompt()

        # else:
        self.molmo_point_fn = init_molmo()
            # self.sam2_point_prompt_fn = init_sam2_point_prompt()
        self.grasp_net_plan_fn = init_contact_graspnet()
        self.ik_solve_fn = init_pyroki()
        self.camera_name = "agentview"
        self.wrist_camera_name = "robot0_eye_in_hand"
        self.cfg = None


    def functions(self) -> dict[str, Any]:
        fns = {
            "get_observation": self.get_observation,
            "segment_sam3_text_prompt": self.segment_sam3_text_prompt,
            "segment_sam3_point_prompt": self.segment_sam3_point_prompt,
            "point_prompt_molmo": self.point_prompt_molmo,
        }
        fns["plan_grasp"] = self.plan_grasp
        fns["get_oriented_bounding_box_from_3d_points"] = (
            self.get_oriented_bounding_box_from_3d_points
        )
        fns["solve_ik"] = self.solve_ik
        fns["move_to_joints"] = self.move_to_joints
        fns["open_gripper"] = self.open_gripper
        fns["close_gripper"] = self.close_gripper
        fns["multiview_segment_text_prompt"] = self.multiview_segment_text_prompt

        # skill library functions

        return fns


    def get_observation(self) -> dict[str, Any]:
        """Get the observation of the environment.
        Returns:
            observation:
                A dictionary containing the observation of the environment.
                The dictionary contains the following keys:
                - [camera_name]["images"]["rgb"]: Current color camera image as a numpy array of shape (H, W, 3), dtype uint8.
                - [camera_name]["images"]["depth"]: Current depth camera image as a numpy array of shape (H, W), dtype float32.
                - [camera_name]["intrinsics"]: Camera intrinsic matrix as a numpy array of shape (3, 3), dtype float64.
                - [camera_name]["pose_mat"]: Camera extrinsic matrix as a numpy array of shape (4, 4), dtype float64.
                where camera_name can correspond to "agentview" for an ego view camera or "robot0_eye_in_hand" for a franka wrist view camera (moves with the robot end effector).
        """
        obs = self._env.get_observation()
        obs[self.wrist_camera_name]["images"]["depth"] = obs[self.wrist_camera_name]["images"]["depth"].squeeze(-1)
        obs[self.camera_name]["images"]["depth"] = obs[self.camera_name]["images"]["depth"].squeeze(-1)
        return obs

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

    # --------------------------------------------------------------------- #
    # Grasp planner (Contact-GraspNet)
    # --------------------------------------------------------------------- #
    def plan_grasp(
        self,
        depth: np.ndarray,
        intrinsics: np.ndarray,
        segmentation: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Plan grasp candidates using Contact-GraspNet for a single instance.

        This is a thin wrapper around the Contact-GraspNet planner. It does not
        apply any camera/world transforms or TCP offsets: the caller is
        responsible for transforming the resulting grasp poses into the desired
        frame and applying TCP offsets if necessary.

        Args:
            depth:
                Depth image in meters.
                Shape: (H, W) or (H, W, 1), dtype float32/float64.
            intrinsics:
                Camera intrinsic matrix.
                Shape: (3, 3), dtype float64.
            segmentation:
                Instance segmentation map where each integer > 0 corresponds to a
                unique object instance ID.
                Shape: (H, W) or (H, W, 1), dtype int32/int64.

        Returns:
            grasp_poses:
                np.ndarray of shape (K, 4, 4), dtype float64.
                Homogeneous transforms for each candidate grasp IN THE CAMERA FRAME.
            grasp_scores:
                np.ndarray of shape (K,), dtype float64.
                Confidence score for each candidate grasp.

        Example:
            >>> cam = obs["agentview"]
            >>> rgb = cam["images"]["rgb"]
            >>> depth = cam["images"]["depth"][:, :, 0]
            >>> sam3_results = sam3_seg_fn(rgb, text_prompt="red mug")
            >>> best = max(sam3_results, key=lambda d: d["score"])
            >>> mask = best["mask"]
            >>> K = cam["intrinsics"]
            >>> grasp_sample_tf, grasp_scores = plan_grasp(
            ...     depth=depth,
            ...     intrinsics=K,
            ...     segmentation=mask,
            ... )
            >>> best_idx = grasp_scores.argmax()
            >>> best_T = grasp_poses[best_idx]  # (4, 4)
            >>> camera_extrinsics = cam["pose_mat"]
            >>> grasp_sample_world_frame = camera_extrinsics @ best_T
        """
        if depth.ndim == 3 and depth.shape[-1] == 1:
            depth = depth[:, :, 0]
        if segmentation.ndim == 3 and segmentation.shape[-1] == 1:
            segmentation = segmentation[:, :, 0]

        grasp_sample, grasp_scores, _ = self.grasp_net_plan_fn(
            depth,
            intrinsics,
            segmentation,
            1,
        )

        assert len(grasp_sample) > 0, "No grasp candidates found"

        grasp_sample_tf = (
            vtf.SE3.from_matrix(grasp_sample) @ vtf.SE3.from_translation(np.array([0, 0, 0.12]))
        ).as_matrix()
        return grasp_sample_tf, grasp_scores

    # --------------------------------------------------------------------- #
    # IK / motion primitives
    # --------------------------------------------------------------------- #
    def solve_ik(
        self,
        position: np.ndarray,
        quaternion_wxyz: np.ndarray,
    ) -> np.ndarray:
        """Solve inverse kinematics for the panda_hand link.

        Args:
            position:
                Target position in world frame.
                Shape: (3,), dtype float64.
            quaternion_wxyz:
                Target orientation as a unit quaternion in world frame.
                Shape: (4,), [w, x, y, z], dtype float64.

        Returns:
            joints:
                np.ndarray of shape (7,), dtype float64.
                Joint angles for the 7 DoF Franka arm.

        Example:
            >>> target_pos = np.array([0.5, 0.0, 0.3])
            >>> target_quat = np.array([1.0, 0.0, 0.0, 0.0])  # identity, wxyz
            >>> joints = solve_ik(target_pos, target_quat)
            >>> move_to_joints(joints)
        """
        pos = np.asarray(position, dtype=np.float64).reshape(3)
        quat_wxyz = np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4)
        quat_xyzw = np.array(
            [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]], dtype=np.float64
        )
        rot = SciRotation.from_quat(quat_xyzw)
        offset_pos = pos + rot.apply(self._TCP_OFFSET)

        prev_cfg = self.cfg

        for i in range(15):  # run w/ multiple iterations when using vel_cost ik solver
            self.cfg = self.ik_solve_fn(
                target_pose_wxyz_xyz=np.concatenate([quat_wxyz, offset_pos]),
                prev_cfg=prev_cfg,
            )
            if prev_cfg is not None:
                # print(f"Error: {np.linalg.norm(self.cfg - prev_cfg)}", np.allclose(self.cfg, prev_cfg, atol=1e-3))
                if np.allclose(self.cfg, prev_cfg, atol=1e-3):
                    break
                else:
                    prev_cfg = self.cfg
        joints = np.asarray(self.cfg[:-1], dtype=np.float64).reshape(7)
        return joints

    # Single arm control APIs

    def move_to_joints(self, joints: np.ndarray) -> None:
        """Move the robot to a given joint configuration in a blocking manner.
        Interpolation is slightly rudimentary so it is recommended to keep pre-grasp cartesian offsets smaller e.g. 0.075m.

        Args:
            joints:
                Target joint angles for the 7-DoF Franka arm.
                Shape: (7,), dtype float64.

        Returns:
            None

        Example:
            >>> joints = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8]) # this is an example home joint configuration for the Franka arm
            >>> move_to_joints(joints)
        """
        joints = np.asarray(joints, dtype=np.float64).reshape(7)
        self._env.move_to_joints_blocking(joints)

        # self._env.move_to_joints_non_blocking(joints)

    def open_gripper(self) -> None:
        """Open gripper fully.

        Args:
            None
        """
        self._env._set_gripper(1.0)
        for _ in range(30):
            self._env._step_once()

    def close_gripper(self) -> None:
        """Close gripper fully.

        Args:
            None
        """
        self._env._set_gripper(0.0)
        for _ in range(30):
            self._env._step_once()
