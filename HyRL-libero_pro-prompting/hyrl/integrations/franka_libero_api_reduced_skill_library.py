import math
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
from hyrl.integrations import pyroki_snippets as pks  # type: ignore
from hyrl.integrations.base_api import ApiBase
from hyrl.integrations.franka_libero_api_reduced import FrankaLiberoApiReduced
from hyrl.integrations.grasp_graspnet import init_contact_graspnet, init_contact_graspnet_point_clouds
from hyrl.integrations.molmo import init_molmo
from hyrl.integrations.pyroki import init_pyroki
from hyrl.integrations.curobo_api import (
    create_curobo_world_from_depth,
    create_curobo_world_from_depth_full,
    create_curobo_world_from_depth_with_object,
    create_curobo_world_from_pointcloud,
    plan_to_grasp_poses,
    plan_with_grasped_object,
    robot_joint_position_to_ee_pose,
)

# from hyrl.integrations.owlvit import init_owlvit
from hyrl.integrations.pyroki_context import get_pyroki_context  # type: ignore

# from hyrl.integrations.sam2 import init_sam2
from hyrl.integrations.sam3 import init_sam3, init_sam3_point_prompt
from hyrl.utils.camera_utils import obs_get_rgb
from hyrl.utils.depth_utils import depth_color_to_pointcloud, depth_to_pointcloud, depth_to_rgb

from sklearn.cluster import DBSCAN


# ------------------------------- Control API ------------------------------
class FrankaLiberoApiReducedSkillLibrary(FrankaLiberoApiReduced):
    """
    Robot control helpers for Franka.
    """

    def __init__(
        self,
        env: BaseEnv,
    ) -> None:
        super().__init__(env)
        self.camera_name = "agentview"
        self.wrist_camera_name = "robot0_eye_in_hand"
        self.grasp_net_plan_point_clouds_fn = init_contact_graspnet_point_clouds()
        self._curobo_world_config = None

    def functions(self) -> dict[str, Any]:
        fns = super().functions()
        fns["rotation_matrix_to_quaternion"] = self.rotation_matrix_to_quaternion
        fns["decompose_transform"] = self.decompose_transform
        fns["depth_to_point_cloud"] = self.depth_to_point_cloud
        fns["mask_to_world_points"] = self.mask_to_world_points
        fns["pixel_to_world_point"] = self.pixel_to_world_point
        fns["transform_points"] = self.transform_points
        fns["interpolate_segment"] = self.interpolate_segment
        fns["normalize_vector"] = self.normalize_vector
        fns["select_top_down_grasp"] = self.select_top_down_grasp
        # CaP 2.0 functions
        fns["get_agentview_camera_pose"] = self.get_agentview_camera_pose
        fns["query_VLM"] = self.query_VLM
        fns["query_VLM_yes_no"] = self.query_VLM_yes_no
        fns["multiview_segment_text_prompt"] = self.multiview_segment_text_prompt
        fns["plan_grasp_multiview"] = self.plan_grasp_multiview
        fns["plan_grasp_point_clouds"] = self.plan_grasp_point_clouds
        fns["subsample_point_cloud"] = self.subsample_point_cloud
        fns["filter_noise"] = self.filter_noise
        # CuRobo-related
        fns["parse_grasp_poses_for_curobo"] = self.parse_grasp_poses_for_curobo
        fns["get_ee_pose"] = self.get_ee_pose
        fns["get_object_mask"] = self.get_object_mask
        fns["create_curobo_world_from_depth"] = self.create_curobo_world_from_depth
        fns["create_curobo_world_from_pointcloud"] = self.create_curobo_world_from_pointcloud
        fns["create_curobo_world_from_observation"] = self.create_curobo_world_from_observation
        fns["update_curobo_world"] = self.update_curobo_world
        fns["plan_grasp_trajectory"] = self.plan_grasp_trajectory
        fns["execute_joint_trajectory"] = self.execute_joint_trajectory
        # fns["save_curobo_debug_data"] = self.save_curobo_debug_data
        fns["update_curobo_world_with_object"] = self.update_curobo_world_with_object
        fns["plan_with_grasped_object"] = self.plan_with_grasped_object

        return fns

    # SKILL LIBRARY - Reusable Functions from LLM Robot Code Generation
    # ======================================================================
    # Source: reduced_api and reduced_api_exampleless experiments
    # Total unique functions analyzed: 182
    # Functions after filtering: 73
    # Minimum occurrence threshold: 2
    # ======================================================================

    # Here is a curated library of reusable robotics skills derived from the provided code generations.

    # I have categorized them into **Coordinate Transforms**, **Vision & Perception**, and **Geometry & Math**. I selected implementations that are vectorized (for performance), numerically stable (especially for quaternion conversion), and decoupled from specific environment dictionaries to ensure maximum reusability.

    ### 1. Category: Coordinate Transformations
    # These functions were the most frequent across all experiments (occurring >80 times in total). They are essential because planners often output matrices, but controllers (like `solve_ik`) often require quaternions.
    # **Why Reusable:** Converting between rotation matrices, quaternions, and homogeneous transformation matrices is a fundamental requirement for almost every manipulation task.

    def rotation_matrix_to_quaternion(self, R: np.ndarray) -> np.ndarray:
        """
        Convert a 3x3 rotation matrix to a unit quaternion [w, x, y, z].

        Implements the robust Sheppard's method (checking trace and diagonal elements)
        to avoid numerical instability when the trace is close to zero.

        Args:
            R: (3, 3) rotation matrix.

        Returns:
            np.array: [w, x, y, z] unit quaternion.

        """
        tr = np.trace(R)
        if tr > 0:
            S = np.sqrt(tr + 1.0) * 2
            w = 0.25 * S
            x = (R[2, 1] - R[1, 2]) / S
            y = (R[0, 2] - R[2, 0]) / S
            z = (R[1, 0] - R[0, 1]) / S
        elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
            S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
            w = (R[2, 1] - R[1, 2]) / S
            x = 0.25 * S
            y = (R[0, 1] + R[1, 0]) / S
            z = (R[0, 2] + R[2, 0]) / S
        elif R[1, 1] > R[2, 2]:
            S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
            w = (R[0, 2] - R[2, 0]) / S
            x = (R[0, 1] + R[1, 0]) / S
            y = 0.25 * S
            z = (R[1, 2] + R[2, 1]) / S
        else:
            S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
            w = (R[1, 0] - R[0, 1]) / S
            x = (R[0, 2] + R[2, 0]) / S
            y = (R[1, 2] + R[2, 1]) / S
            z = 0.25 * S
        return np.array([w, x, y, z])

    def decompose_transform(self, T: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """
        Decompose a 4x4 homogeneous transformation matrix into position and quaternion.

        Args:
            T: (4, 4) homogeneous transformation matrix.

        Returns:
            tuple:
                - position: (3,) np.array
                - quaternion: (4,) np.array [w, x, y, z]

        """
        position = T[:3, 3]
        R = T[:3, :3]
        quat = self.rotation_matrix_to_quaternion(R)
        return position, quat

    ### 2. Category: Vision & Perception (Depth to 3D)
    # These functions bridge the gap between 2D camera data and 3D robot actions. They are crucial for converting segmentation masks into grasp targets.

    # **Why Reusable:** They encapsulate the pinhole camera model math, handling intrinsics (projection) and extrinsics (camera pose), allowing the agent to reason in the World Frame.

    def depth_to_point_cloud(self, depth_img: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
        """
        Convert a depth image to a 3D point cloud in the Camera Frame.

        Args:
            depth_img: (H, W) depth map in meters.
            intrinsics: (3, 3) camera intrinsic matrix.

        Returns:
            np.array: (H, W, 3) image of 3D coordinates.

        """
        if depth_img.ndim == 3:
            depth_img = depth_img[:, :, 0]

        h, w = depth_img.shape
        fx = intrinsics[0, 0]
        fy = intrinsics[1, 1]
        cx = intrinsics[0, 2]
        cy = intrinsics[1, 2]

        # Vectorized grid generation
        y_grid, x_grid = np.mgrid[0:h, 0:w]

        z = depth_img
        x = (x_grid - cx) * z / fx
        y = (y_grid - cy) * z / fy

        return np.dstack((x, y, z))

    def mask_to_world_points(
        self, mask: np.ndarray, depth: np.ndarray, intrinsics: np.ndarray, extrinsics: np.ndarray
    ) -> np.ndarray:
        """
        Convert specific pixels defined by a binary mask into 3D points in the World Frame.

        Args:
            mask: (H, W) binary mask (True or False).
            depth: (H, W) depth map.
            intrinsics: (3, 3) camera intrinsics.
            extrinsics: (4, 4) camera-to-world pose matrix.

        Returns:
            np.array: (N, 3) array of valid 3D points in world coordinates.

        """
        if depth.ndim == 3:
            depth = depth[:, :, 0]
        if mask.ndim == 3:
            mask = mask[:, :, 0]

        # Get pixel coordinates
        ys, xs = np.where(mask > 0)
        if len(ys) == 0:
            return np.empty((0, 3))

        z_vals = depth[ys, xs]

        # Filter invalid depth
        valid = z_vals > 0
        ys = ys[valid]
        xs = xs[valid]
        z = z_vals[valid]

        fx = intrinsics[0, 0]
        fy = intrinsics[1, 1]
        cx = intrinsics[0, 2]
        cy = intrinsics[1, 2]

        # Deproject to Camera Frame
        x_cam = (xs - cx) * z / fx
        y_cam = (ys - cy) * z / fy

        # Stack to (N, 3)
        points_cam = np.stack([x_cam, y_cam, z], axis=-1)

        # Transform to World Frame
        # Create homogeneous coordinates (N, 4)
        points_cam_hom = np.hstack([points_cam, np.ones((len(points_cam), 1))])
        points_world_hom = (extrinsics @ points_cam_hom.T).T

        return points_world_hom[:, :3]

    def pixel_to_world_point(
        self, u: int, v: int, z: float, intrinsics: np.ndarray, extrinsics: np.ndarray
    ) -> np.ndarray:
        """
        Deproject a single pixel to a 3D world point.

        Args:
            u, v: Pixel coordinates (col, row).
            z: Depth at that pixel.
            intrinsics: (3, 3) matrix.
            extrinsics: (4, 4) matrix.

        Returns:
            np.array: [x, y, z] in world frame.

        """
        fx = intrinsics[0, 0]
        fy = intrinsics[1, 1]
        cx = intrinsics[0, 2]
        cy = intrinsics[1, 2]

        x_cam = (u - cx) * z / fx
        y_cam = (v - cy) * z / fy

        print(f"u: {u}, v: {v}, z: {z}")

        p_cam = np.array([x_cam, y_cam, z, 1.0])
        p_world = extrinsics @ p_cam
        return p_world[:3]

    ### 3. Category: Geometry & Math
    # These functions help manipulate 3D data once it has been extracted from the camera.

    # **Why Reusable:** The `transform_points` function is particularly useful because it handles both lists of points `(N, 3)` and organized point clouds `(H, W, 3)` via reshaping, making it a "do-it-all" spatial transformer.

    def transform_points(self, points: np.ndarray, transform_matrix: np.ndarray) -> np.ndarray:
        """
        Apply a 4x4 homogeneous transform to a set of 3D points.

        Args:
            points: (N, 3) or (H, W, 3) array of points.
            transform_matrix: (4, 4) homogeneous transformation matrix.

        Returns:
            np.array: Transformed points with same shape as input.

        """
        original_shape = points.shape
        # Flatten to (N, 3)
        points_reshaped = points.reshape(-1, 3)

        # Convert to homogeneous (N, 4)
        ones = np.ones((points_reshaped.shape[0], 1))
        points_hom = np.hstack((points_reshaped, ones))

        # Apply transform: (4,4) @ (4,N) -> (4,N) -> Transpose back to (N,4)
        points_transformed = (transform_matrix @ points_hom.T).T

        # Return to (N, 3) and original shape
        return points_transformed[:, :3].reshape(original_shape)

    def interpolate_segment(
        self, p1: np.ndarray, p2: np.ndarray, step: float = 0.03
    ) -> list[np.ndarray]:
        """
        Generate waypoints along a line segment between two 3D points.

        Args:
            p1: Start point (3,).
            p2: End point (3,).
            step: Distance between waypoints in meters.

        Returns:
            list[np.ndarray]: List of points including p1 and p2.

        """
        dist = np.linalg.norm(p2 - p1)
        if dist < 1e-6:
            return [p1]

        num_points = int(np.ceil(dist / step))
        # Using linspace to ensure we hit the start and end exactly
        return [p1 + (p2 - p1) * t for t in np.linspace(0, 1, num_points + 1)]

    def normalize_vector(self, v: np.ndarray) -> np.ndarray:
        """
        Normalize a vector to unit length.

        Args:
            v: (3,) vector.

        Returns:
            np.array: (3,) unit vector.
        """
        norm = np.linalg.norm(v)
        if norm < 1e-6:
            return v
        return v / norm

    # ### 4. Category: Grasp Heuristics
    # A reusable heuristic for filtering grasps generated by learned models (like Contact-GraspNet).

    def select_top_down_grasp(
        self,
        grasps: np.ndarray,
        scores: np.ndarray,
        cam_to_world: np.ndarray,
        vertical_threshold: float = 0.8,
        pick_most_vertical: bool = False,
    ) -> tuple:
        """
        Selects the best grasp that aligns the gripper vertically (Top-Down).

        Args:
            grasps: (N, 4, 4) Grasp poses in camera frame.
            scores: (N,) Grasp scores.
            cam_to_world: (4, 4) Extrinsics matrix.
            vertical_threshold: Dot product threshold (1.0 is perfectly vertical).
            pick_most_vertical: If True, pick the most vertical grasp regardless of score.

        Returns:
            tuple: (best_grasp_world_matrix, best_score) or (None, -inf)
        """
        best_grasp = None
        best_score = -np.float64("inf")
        best_alignment = -np.float64("inf")

        # World Z axis (vertical)
        world_z = np.array([0, 0, 1])

        for i, g_camera in enumerate(grasps):
            # Transform grasp to world frame
            g_world = cam_to_world @ g_camera

            # Extract rotation
            R = g_world[:3, :3]

            # Assuming Gripper Z or Y is the approach vector depending on gripper definition.
            # For Franka/Robotiq, the approach vector is usually the Z-axis of the end effector.
            gripper_approach = R[:, 2]

            # Check alignment with negative World Z (pointing down)
            # Dot product should be close to -1 for top-down
            alignment = -np.dot(gripper_approach, world_z)
            if pick_most_vertical:
                if alignment > best_alignment:
                    best_alignment = alignment
                    best_score = scores[i]
                    best_grasp = g_world
            else:
                if alignment > vertical_threshold:
                    if scores[i] > best_score:
                        best_score = scores[i]
                        best_grasp = g_world

        return best_grasp, best_score
    
    def get_agentview_camera_pose(self) -> np.ndarray:
        """
        Get the pose of the agentview camera.

        Args:
            None

        Returns:
            position: (3,) np.array [x, y, z]
            quaternion: (4,) np.array [w, x, y, z]
        """
        obs = self._env.get_observation()
        return obs['agentview']['pose'][:3], obs['agentview']['pose'][3:]

    def _query_vlm_core(self, question: str, prompt_suffix: str = "", debug: bool = False) -> str | None:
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

        visual_feedback_base64, _ = _get_visual_feedback(self._env)
        if visual_feedback_base64 is None:
            raise RuntimeError("Failed to get visual feedback from environment.")

        # 2. Construct the prompt
        prompt_content = [
            {
                "type": "text",
                "text": f"{question}{prompt_suffix}",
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

    def query_VLM(self, question: str) -> bool:
        """Query the VLM model with a question and return the response given an image of the environment from the agentview camera.
        
        Args:
            question: The question to ask the VLM model.

        Returns:
            True/False based on the response.
        """
        content = self._query_vlm_core(question)
        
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
    
    def query_VLM_yes_no(self, question: str) -> bool:
        """Query the VLM model with a yes or no question and return the response given an image of the environment from the agentview camera as a boolean.
        
        Args:
            question: The yes or no question to ask the VLM model.

        Returns:
            True if the answer is yes, False otherwise.
        """
        content = self._query_vlm_core(
            question, 
            prompt_suffix="\\nPlease answer with exactly 'Yes' or 'No'.",
            debug=True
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

        merged_environment_points_3d = np.concatenate([agent_pts_world, wrist_pts_world], axis=0)
        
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
            "merged_environment_points_3d": merged_environment_points_3d,
        }
    
    def plan_grasp_multiview(
        self,
        depth_agentview: np.ndarray,
        intrinsics_agentview: np.ndarray,
        segmentation_agentview: np.ndarray,
        extrinsics_agentview: np.ndarray,
        depth_wrist: np.ndarray,
        intrinsics_wrist: np.ndarray,
        segmentation_wrist: np.ndarray,
        extrinsics_wrist: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Plan grasp candidates using Contact-GraspNet for a single instance.

        This is a thin wrapper around the Contact-GraspNet planner. It does not
        apply any camera/world transforms or TCP offsets: the caller is
        responsible for transforming the resulting grasp poses into the desired
        frame and applying TCP offsets if necessary.

        Args:
            depth_agentview:
                Depth image in meters.
                Shape: (H, W), dtype float32/float64.
            intrinsics_agentview:
                Camera intrinsic matrix.
                Shape: (3, 3), dtype float64.
            segmentation_agentview:
                Instance segmentation map where each integer > 0 corresponds to a
                unique object instance ID.
                Shape: (H, W), dtype int32/int64.
            extrinsics_agentview:
                Camera extrinsic matrix.
                Shape: (4, 4), dtype float64.
            depth_wrist:
                Depth image in meters.
                Shape: (H, W), dtype float32/float64.
            intrinsics_wrist:
                Camera intrinsic matrix.
                Shape: (3, 3), dtype float64.
            segmentation_wrist:
                Instance segmentation map where each integer > 0 corresponds to a
                unique object instance ID.
                Shape: (H, W), dtype int32/int64.
            extrinsics_wrist:
                Camera extrinsic matrix.
                Shape: (4, 4), dtype float64.

        Returns:
            grasp_poses:
                np.ndarray of shape (K, 4, 4), dtype float64.
                Homogeneous transforms for each candidate grasp IN THE CAMERA FRAME.
            grasp_scores:
                np.ndarray of shape (K,), dtype float64.
                Confidence score for each candidate grasp.

        Example:
            >>> agentview_extrinsics = obs[self.camera_name]["pose_mat"]
            >>> agentview_intrinsics = obs[self.camera_name]["intrinsics"]
            >>> agentview_mask_bool = segment_sam3_text_prompt(rgb_agentview, text_prompt="alphabet soup can")
            >>> segmentation_agentview = max(agentview_mask_bool, key=lambda x: x["score"])["mask"]
            >>> wrist_extrinsics = obs[self.wrist_camera_name]["pose_mat"]
            >>> wrist_intrinsics = obs[self.wrist_camera_name]["intrinsics"]
            >>> wrist_mask_bool = segment_sam3_text_prompt(rgb_wrist, text_prompt="alphabet soup can")
            >>> segmentation_wrist = max(wrist_mask_bool, key=lambda x: x["score"])["mask"]
            >>> grasp_sample_tf, grasp_scores = plan_grasp_multiview(
            ...     depth_agentview=depth_agentview,
            ...     intrinsics_agentview=agentview_intrinsics,
            ...     segmentation_agentview=segmentation_agentview,
            ...     depth_wrist=depth_wrist,
            ...     intrinsics_wrist=wrist_intrinsics,
            ...     segmentation_wrist=segmentation_wrist,
            ...     extrinsics_agentview=agentview_extrinsics,
            ...     extrinsics_wrist=wrist_extrinsics,
            ... )
        """
        if depth_agentview.ndim == 3 and depth_agentview.shape[-1] == 1:
            depth_agentview = depth_agentview[:, :, 0]
        if segmentation_agentview.ndim == 3 and segmentation_agentview.shape[-1] == 1:
            segmentation_agentview = segmentation_agentview[:, :, 0]
        if depth_wrist.ndim == 3 and depth_wrist.shape[-1] == 1:
            depth_wrist = depth_wrist[:, :, 0]
        if segmentation_wrist.ndim == 3 and segmentation_wrist.shape[-1] == 1:
            segmentation_wrist = segmentation_wrist[:, :, 0]

        agentview_pc = depth_to_pointcloud(depth_agentview, intrinsics_agentview)
        wrist_pc = depth_to_pointcloud(depth_wrist, intrinsics_wrist)
        wrist_pc_world = self.transform_points(wrist_pc, extrinsics_wrist)
        wrist_pc_agentview = self.transform_points(wrist_pc_world, np.linalg.inv(extrinsics_agentview))
        
        agentview_pc_segment = self.get_pc_segmentation_points_from_mask(agentview_pc, segmentation_agentview)
        wrist_pc_agentview_segment = self.get_pc_segmentation_points_from_mask(wrist_pc_agentview, segmentation_wrist)

        pc_full = np.concatenate([agentview_pc, wrist_pc_agentview], axis=0)
        pc_segment = np.concatenate([agentview_pc_segment, wrist_pc_agentview_segment], axis=0)
        grasp_sample, grasp_scores, _ = self.grasp_net_plan_point_clouds_fn(
            pc_full=pc_full,
            pc_segment=pc_segment,
            segmap_id=1,
        )

        assert len(grasp_sample) > 0, "No grasp candidates found"

        grasp_sample_tf = (
            vtf.SE3.from_matrix(grasp_sample) @ vtf.SE3.from_translation(np.array([0, 0, 0.12]))
        ).as_matrix()
        return grasp_sample_tf, grasp_scores
    
    def plan_grasp_from_point_clouds(
        self,
        pc_full: np.ndarray,
        pc_segment: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Plan grasp candidates using Contact-GraspNet given a full point cloud and a segmented point cloud of the object wanting to be grasped.

        Args:
            pc_full:
                Point cloud of the full environment, including the object to be grasped.
                Shape: (N, 3), dtype float32.
            pc_segment:
                Point cloud of the segmented object to be grasped.
                Shape: (N, 3), dtype float32.
        Returns:
            grasp_sample_tf: (4, 4) homogeneous transform for the grasp pose in camera frame.
            grasp_scores: (N,) array of grasp scores.
        """
        return self.grasp_net_plan_point_clouds_fn(pc_full, pc_segment, segmap_id=1)
    
    def subsample_point_cloud(self, pc: np.ndarray, max_points: int = 10000) -> np.ndarray:
        """Subsample a point cloud to a maximum number of points.
        
        Args:
            pc: (N, 3) array of points.
            max_points: The maximum number of points to subsample to.
        Returns:
            subsampled_pc: (M, 3) array of subsampled points where M <= max_points.
        """
        if len(pc) > max_points:
            return pc[np.random.choice(len(pc), max_points, replace=False)]
        return pc
    
    def filter_noise(self, points, colors=None):
        """Filter noise from a point cloud using DBSCAN.
        
        Args:
            points: (N, 3) array of points.
            colors: (N, 3) array of colors.
        Returns:
            filtered_pointcloud: (M, 3) array of filtered points.
            filtered_colors: (M, 3) array of filtered colors.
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

    # --------------------------------------------------------------------- #
    # CuRobo-related (from franka_libero_api.py)
    # --------------------------------------------------------------------- #

    def _get_camera_pose_4x4(self, obs: dict, cam: str) -> np.ndarray:
        """Get camera-to-world (4, 4) from obs[cam], supporting 'pose' (7,) or 'pose_mat' (4, 4).
        
        Args:
            obs: The observation dictionary.
            cam: The name of the camera to get the pose for.
        Returns:
            pose: (4, 4) array of camera-to-world transform.
        """
        if "pose" in obs.get(cam, {}):
            pose = obs[cam]["pose"]
            return vtf.SE3.from_rotation_and_translation(
                rotation=vtf.SO3(wxyz=np.asarray(pose[3:], dtype=np.float64)),
                translation=np.asarray(pose[:3], dtype=np.float64),
            ).as_matrix()
        pose_mat = np.asarray(obs[cam]["pose_mat"], dtype=np.float64)
        return pose_mat if pose_mat.shape == (4, 4) else np.eye(4)

    def get_ee_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return current end-effector (panda_hand) pose: (position (3,), quaternion_wxyz (4,)) in world frame.
        
        Returns:
            pos: (3,) array of position in world frame.
            quat: (4,) array of quaternion in world frame.
        """
        obs = self._env.get_observation()
        q = np.asarray(obs["robot_joint_pos"], dtype=np.float64)
        pos, quat = robot_joint_position_to_ee_pose(q, ee_link_name="panda_hand")
        return pos, quat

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

    def _segment_object_from_language(
        self, image: Image.Image, object_name: str
    ) -> tuple[np.ndarray | None, tuple[int, int] | None, list[float] | None]:
        """Use SAM3 (and fallback Molmo + point) to return (mask_bool, point_xy, scores) for object_name."""
        rgb = np.asarray(image)
        if rgb.ndim == 2:
            rgb = np.repeat(rgb[:, :, np.newaxis], 3, axis=-1)
        results = self.segment_sam3_text_prompt(rgb, object_name)
        if len(results) == 0:
            dets = self.point_prompt_molmo(rgb, object_name)
            pt = dets.get(object_name, (None, None))
            if pt[0] is None or pt[1] is None:
                return None, None, None
            point_coords = (float(pt[0]), float(pt[1]))
            results = self.segment_sam3_point_prompt(rgb, point_coords)
        if len(results) == 0:
            return None, None, None
        scores = [r["score"] for r in results]
        best = results[np.argmax(scores)]
        mask_bool = np.asarray(best["mask"]).astype(bool)
        ys, xs = np.where(mask_bool)
        point_xy = (int(xs.mean()), int(ys.mean())) if len(xs) > 0 else None
        return mask_bool, point_xy, scores

    def _save_rgb_with_object_mask(
        self,
        rgb: np.ndarray,
        mask_bool: np.ndarray,
        object_name: str,
        *,
        suffix: str = "",
    ) -> None:
        """Save RGB with object mask overlay and object name to trial output_dir if set."""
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
        overlay = rgb_u8.copy()
        overlay[mask_bool] = (overlay[mask_bool] * 0.5 + np.array([0, 180, 0], dtype=np.uint8) * 0.5).astype(np.uint8)
        pil_out = Image.fromarray(overlay).convert("RGB")
        draw = ImageDraw.Draw(pil_out)
        safe_name = object_name.replace(" ", "_")[:40]
        draw.text((10, 10), safe_name, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        ts = int(time.time() * 1000)
        fname = f"rgb_object_mask_{safe_name}_{ts}.png" if suffix == "" else f"rgb_object_mask_{safe_name}_{suffix}_{ts}.png"
        pil_out.save(out_path / fname)

    def get_pc_segmentation_points_from_mask(self, points: np.ndarray, mask_bool: np.ndarray) -> np.ndarray:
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
            wrist_pc_world = self.transform_points(wrist_pc, wrist_extrinsics)
            wrist_pc_agentview = self.transform_points(wrist_pc_world, np.linalg.inv(agentview_extrinsics))
            
            agentview_pc_segment = self.get_pc_segmentation_points_from_mask(agentview_pc, mask_bool)
            
            wrist_mask_bool, wrist_point_px, _ = self._segment_object_from_language(wrist_depth, object_name)
            if wrist_point_px is None:
                raise ValueError(f"Could not segment object '{object_name}'")
            wrist_pc_agentview_segment = self.get_pc_segmentation_points_from_mask(wrist_pc_agentview, wrist_mask_bool)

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
        """Create a CuRobo WorldConfig from depth and object mask; store for plan_grasp_trajectory.
        
        Args:
            depth_image: The depth image to create the world for, in (H, W).
            object_mask: The mask of the object to create the world for, in (H, W).
            intrinsics: The intrinsics of the camera to create the world for, in (3, 3).
            camera_pose: The pose of the camera to create the world for, in (4, 4).
            **kwargs: Passed through to create_curobo_world_from_depth.

        Returns:
            world: The created WorldConfig.
        """
        world = create_curobo_world_from_depth(
            depth_image, object_mask, intrinsics, camera_pose=camera_pose, **kwargs
        )
        self._curobo_world_config = world
        return world

    def create_curobo_world_from_pointcloud(
        self, point_cloud: np.ndarray, object_mask: np.ndarray, **kwargs: Any
    ):
        """Create a CuRobo WorldConfig from point cloud and per-point mask; store for plan_grasp_trajectory.
        
        Args:
            point_cloud: The point cloud to create the world for, in (N, 3).
            object_mask: The mask of the object to create the world for, in (H, W).
            **kwargs: Passed through to create_curobo_world_from_pointcloud.

        Returns:
            world: The created WorldConfig.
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
        """Create a CuRobo WorldConfig from current observation (depth, intrinsics, pose) and object_mask.
        
        Args:
            object_mask: The mask of the object to create the world for, in (H, W).
            camera_name: The name of the camera to use for the world. If None, uses the main camera.
            object_name: The name of the object to create the world for, in underscore separated lowercase words.
            scene_name: The name of the scene to create the world for, in underscore separated lowercase words.
            **kwargs: Passed through to create_curobo_world_from_depth.
        
        Returns:
            world: The created WorldConfig.
        """
        obs = self._env.get_observation()
        cam = camera_name or self.camera_name
        depth = obs[cam]["images"]["depth"]
        if depth.ndim == 3:
            depth = depth[:, :, 0]
        intrinsics = np.asarray(obs[cam]["intrinsics"], dtype=np.float64)
        camera_pose_4x4 = self._get_camera_pose_4x4(obs, cam)
        world = create_curobo_world_from_depth(
            depth, object_mask, intrinsics, camera_pose=camera_pose_4x4,
            object_name=object_name, scene_name=scene_name, **kwargs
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
        
        Args:
            camera_name: The name of the camera to use for the world. If None, uses the main camera.
            robot_distance_threshold: Passed when building world.
            robot_file: Passed when building world.
            **kwargs: Passed through to create_curobo_world_from_depth_full.
        
        Returns:
            world: The created WorldConfig.
        """
        obs = self._env.get_observation()
        cam = camera_name or self.camera_name
        depth = obs[cam]["images"]["depth"]
        if depth.ndim == 3:
            depth = np.asarray(depth[:, :, 0], dtype=np.float64)
        else:
            depth = np.asarray(depth, dtype=np.float64)
        intrinsics = np.asarray(obs[cam]["intrinsics"], dtype=np.float64)
        camera_pose_4x4 = self._get_camera_pose_4x4(obs, cam)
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
        """Plan a collision-free trajectory to one of the top-k grasp poses. Returns (success, joint_trajectory, goalset_index).
        
        Args:
            object_name: The name of the object to sample a grasp pose for, in underscore separated lowercase words.
            object_mask: Optional precomputed mask (H, W). If None, get_object_mask(object_name) is used.
            grasp_poses: Optional list of (position (3,), quaternion_wxyz (4,)) in world frame.
                If None, grasps are sampled for object_name.
            top_k_grasps: Number of top grasps to try (by score). Default 15.
            use_world_collision: If True, use world for collision (scene only; object ignored for grasp).
            robot_distance_threshold: Passed when building world.
            robot_collision_sphere_buffer: Passed to plan_to_grasp_poses.
            collision_activation_distance: Passed to plan_to_grasp_poses.
            world_config: Optional WorldConfig. If None, builds via update_curobo_world_with_object.
            use_multiview: If True, uses the wrist camera as well as the main camera for grasp sampling.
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
        # tolerance: float = 0.01,
        # max_steps: int = 120,
    ) -> None:
        """Execute a joint-space trajectory (T, 7) by moving to each waypoint."""
        traj = np.asarray(joint_trajectory, dtype=np.float64)
        if traj.ndim != 2 or traj.shape[1] < 7:
            raise ValueError(f"joint_trajectory must be (T, 7), got shape {traj.shape}")
        indices = list(range(0, len(traj), subsample))
        if indices and indices[-1] != len(traj) - 1:
            indices.append(len(traj) - 1)
        for i in indices:
            self.move_to_joints(traj[i, :7])

    def save_curobo_debug_data(
        self,
        save_dir: str | pathlib.Path = "curobo_debug",
        object_name: str = "alphabet soup can",
        *,
        camera_name: str | None = None,
        sample_grasps: bool = True,
    ) -> pathlib.Path:
        """Save depth, rgb, intrinsics, camera extrinsics, object mask, robot_joint_pos, and optionally grasp poses to disk."""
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
        camera_pose_4x4 = self._get_camera_pose_4x4(obs, cam)
        robot_joint_pos = np.asarray(obs["robot_joint_pos"], dtype=np.float64)
        mask = self.get_object_mask(object_name)
        if mask is None:
            mask = self.get_object_mask("alphabet_soup_can")
        mask = np.asarray(mask, dtype=np.uint8) if mask is not None else None
        np.save(save_path / "depth.npy", depth)
        np.save(save_path / "rgb.npy", rgb)
        np.save(save_path / "intrinsics.npy", intrinsics)
        np.save(save_path / "camera_extrinsics_4x4.npy", camera_pose_4x4)
        np.save(save_path / "robot_joint_pos.npy", robot_joint_pos)
        if mask is not None:
            np.save(save_path / "object_mask.npy", mask)
        if sample_grasps:
            positions, quaternions, scores = self._sample_grasp_poses_for_object(object_name)
            grasp_poses = np.hstack([positions, quaternions]).astype(np.float64)
            np.save(save_path / "grasp_poses.npy", grasp_poses)
            np.save(save_path / "grasp_scores.npy", scores)
        return save_path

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
        """Build CuRobo world from current observation with object/scene split (robot excluded); store for plan_with_grasped_object."""
        obs = self._env.get_observation()
        cam = camera_name or self.camera_name
        depth = obs[cam]["images"]["depth"]
        if depth.ndim == 3:
            depth = np.asarray(depth[:, :, 0], dtype=np.float64)
        else:
            depth = np.asarray(depth, dtype=np.float64)
        intrinsics = np.asarray(obs[cam]["intrinsics"], dtype=np.float64)
        camera_pose_4x4 = self._get_camera_pose_4x4(obs, cam)
        robot_joint_pos = np.asarray(obs["robot_joint_pos"], dtype=np.float64)
        if object_mask is None:
            object_mask = self.get_object_mask(object_name)
        if object_mask is None:
            raise ValueError(f"Could not get object mask for '{object_name}' to create world with object/scene split")
        mask_bool = np.asarray(object_mask, dtype=bool)
        if getattr(self._env, "output_dir", None):
            rgb = np.asarray(obs[cam]["images"]["rgb"])
            self._save_rgb_with_object_mask(rgb, mask_bool, object_name, suffix="world")
        world_object_name = object_name_in_world if object_name_in_world is not None else object_name
        mesh_name = world_object_name.replace(" ", "_")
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
        # object_pose: tuple[np.ndarray, np.ndarray] | None = None,
        object_mask: np.ndarray | None = None,
        world_config: Any = None,
        robot_collision_sphere_buffer: float | None = -0.01,
        collision_activation_distance: float | None = 0.01,
        **kwargs: Any,
    ) -> tuple[bool, np.ndarray | None]:
        """Plan a collision-free trajectory to move a grasped object to a target pose. Returns (success, joint_trajectory).
        
        Args:
            target_pose: The target pose of the object to move to, in world frame.
            object_name: The name of the object to move, in underscore separated lowercase words.
            object_mask: Optional precomputed mask (H, W). If None, get_object_mask(object_name) is used.
            world_config: Optional WorldConfig. If None, builds via update_curobo_world_with_object.
            robot_collision_sphere_buffer: Passed to plan_with_grasped_object.
            collision_activation_distance: Passed to plan_with_grasped_object.
            **kwargs: Passed through to plan_to_grasped_object.

        Returns:
            (success, joint_trajectory): joint_trajectory is (T, 7) or None. Success is True if the trajectory was successfully planned.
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
        object_name_for_attach = getattr(self, "_curobo_world_object_name", None) or object_name.replace(" ", "_")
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

    def parse_grasp_poses_for_curobo(
        self, grasp_poses_world: np.ndarray, grasp_scores: np.ndarray, top_k: int = 15
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Parses grasp poses from the world frame into a format compatible with CuRobo.

        Args:
            grasp_poses_world: (N, 4, 4) array of grasp poses in world frame
            grasp_scores: (N,) array of grasp scores
            top_k: number of top grasp poses to return
        Returns:
            positions: (N, 3) array of grasp positions
            quaternions: (N, 4) array of grasp quaternions
            scores: (N,) array of grasp scores sorted by score
        
        Example:
            >>> grasp_poses_cam, grasp_scores = plan_grasp_multiview(...)
            >>> positions, quaternions, scores = parse_grasp_poses_for_curobo(grasp_poses_cam, grasp_scores, top_k=15)
        """
        grasp_poses_world = np.asarray(grasp_poses_world)
        positions = grasp_poses_world[..., 3][:, :3]
        rotations = grasp_poses_world[..., :3][:, :3, :3]
        quaternions = vtf.SO3.from_matrix(rotations).wxyz
        scores = grasp_scores
        k = min(top_k, len(positions))
        order = np.argsort(-scores)[:k]
        return positions[order], quaternions[order], scores[order]
