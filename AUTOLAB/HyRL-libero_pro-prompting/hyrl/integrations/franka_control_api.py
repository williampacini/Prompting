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
from hyrl.integrations.grasp_graspnet import init_contact_graspnet
from hyrl.integrations.owlvit import init_owlvit
from hyrl.integrations.pyroki import init_pyroki

# from hyrl.integrations.pyroki_context import get_pyroki_context  # type: ignore
from hyrl.integrations.sam2 import init_sam2
from hyrl.integrations.sam3 import init_sam3, visualize_sam3_results
from hyrl.utils.camera_utils import obs_get_rgb
from hyrl.utils.depth_utils import depth_color_to_pointcloud, depth_to_pointcloud, depth_to_rgb


# ------------------------------- Control API ------------------------------
class FrankaControlApi(ApiBase):
    """Robot control helpers for Franka.

    Functions:
      - get_object_pose(object_name: str) -> (position: np.ndarray, quaternion_wxyz: np.ndarray):
      - sample_grasp_pose(object_name: str) -> (position: np.ndarray, quaternion_wxyz: np.ndarray):
      - goto_pose(position: np.ndarray, quaternion_wxyz: np.ndarray, z_approach: float = 0.0) -> None
      - open_gripper() -> None
      - close_gripper() -> None
    """

    def __init__(
        self,
        env: BaseEnv,
        tcp_offset: list[float] = [0.0, 0.0, -0.107],
        use_sam3: bool = True,
        debug: bool = False,
    ) -> None:
        super().__init__(env)
        # Lazy-import to keep startup light
        self._TCP_OFFSET = np.array(tcp_offset, dtype=np.float64)
        # ctx = get_pyroki_context("panda_description", target_link_name="panda_hand")
        print("init franka control api")
        self.grasp_net_plan_fn = (
            init_contact_graspnet()
        )  # TODO: refactor this and use registered api instead
        print("init grasp net plan fn")
        self.use_sam3 = use_sam3
        self.debug = debug
        if self.use_sam3:
            self.sam3_seg_fn = init_sam3()
            print("init sam3 seg fn")
        else:
            self.owl_vit_det_fn = init_owlvit(
                device="cuda"
            )  # TODO: refactor this and use registered api instead
            print("init owlvit det fn")
            self.sam2_seg_fn = init_sam2()
            print("init sam2 seg fn")
        # self._robot = ctx.robot
        # self._target_link_name = ctx.target_link_name
        # self._pks = pks
        self.ik_solve_fn = init_pyroki()
        self.cfg = None

    def functions(self) -> dict[str, Any]:
        fns = {
            "get_object_pose": self.get_object_pose,
            "sample_grasp_pose": self.sample_grasp_pose,
            "goto_pose": self.goto_pose,
            "open_gripper": self.open_gripper,
            "close_gripper": self.close_gripper,
            "home_pose": self.home_pose,
            # "get_observation": self.get_observation,
        }
        return fns

    # def get_observation(self) -> dict[str, Any]:
    #     """Get the observation of the environment.
    #     Returns:
    #         observation:
    #             A dictionary containing the observation of the environment.
    #             The dictionary contains the following keys:
    #             - ["robot_cartesian_pos"]: Current cartesian position of the robot as a numpy array of shape (7,), dtype float64.
    #                 - [0:3]: Position of the robot in the world frame.
    #                 - [3:7]: Quaternion of the robot in the world frame.
    #                 - [7]: Gripper position in metric units.
    #             - ["robot_joint_pos"]: Current joint position of the robot as a numpy array of shape (7,), dtype float64.
    #                 - [0:7]: Joint positions of the robot.
    #                 - [7]: Gripper position in metric units.
    #     """
    #     return self._env.get_observation()

    def _get_segmentation_map(
        self, obs: dict[str, Any], rgb: np.ndarray, box: list[float] = None
    ) -> np.ndarray:
        images = obs["robot0_robotview"]["images"]
        segmentation = images.get("segmentation")
        if segmentation is not None:
            if segmentation.ndim == 2:
                segmentation = segmentation[..., None]
            return segmentation.astype(np.int32, copy=False)

        print("Running SAM2 segmentation with box:", box)

        masks = self.sam2_seg_fn(rgb, box=box)
        if len(masks) == 0:
            raise RuntimeError("SAM2 returned no masks while attempting to segment scene.")

        if box is not None:
            # Just use mask with the highest score
            max_score = -1
            max_idx = -1
            for idx, entry in enumerate(masks, start=1):
                score = entry.get("score")
                if score is not None and score > max_score:
                    max_score = score
                    max_idx = idx
            masks = [masks[max_idx]]

        height, width = rgb.shape[:2]
        seg_map = np.zeros((height, width, 1), dtype=np.int32)
        for idx, entry in enumerate(masks, start=1):
            mask_obj = entry.get("mask") if isinstance(entry, dict) else None
            if mask_obj is None and hasattr(entry, "mask"):
                mask_obj = entry.mask
            if mask_obj is None:
                continue
            mask = np.asarray(mask_obj, dtype=bool)
            if mask.shape != (height, width):
                try:
                    mask = mask.reshape(height, width)
                except ValueError:
                    continue
            if mask.any():
                seg_map[mask, 0] = idx

        if seg_map.max() == 0:
            print("No masks found with box, Running SAM2 segmentation with global method")
            # Try again with global method (without box)
            masks = self.sam2_seg_fn(rgb)
            if len(masks) == 0:
                raise RuntimeError("SAM2 returned no masks while attempting to segment scene.")

            height, width = rgb.shape[:2]
            seg_map = np.zeros((height, width, 1), dtype=np.int32)
            for idx, entry in enumerate(masks, start=1):
                mask_obj = entry.get("mask") if isinstance(entry, dict) else None
                if mask_obj is None and hasattr(entry, "mask"):
                    mask_obj = entry.mask
                if mask_obj is None:
                    continue
                mask = np.asarray(mask_obj, dtype=bool)
                if mask.shape != (height, width):
                    try:
                        mask = mask.reshape(height, width)
                    except ValueError:
                        continue
                if mask.any():
                    seg_map[mask, 0] = idx

        if seg_map.max() == 0:
            raise RuntimeError("SAM2 masks were empty; cannot build segmentation map.")
        return seg_map

    def _save_segmentation_debug(self, segmentation: np.ndarray, path: pathlib.Path) -> None:
        denom = float(segmentation.max()) if segmentation.max() > 0 else 1.0
        vis = ((np.repeat(segmentation, 3, axis=2) / denom) * 255.0).astype(np.uint8)
        img = Image.fromarray(vis)

        try:
            from PIL import ImageDraw, ImageFont
        except ImportError:  # pragma: no cover - Pillow always available in this repo
            img.save(path)
            return

        draw = ImageDraw.Draw(img)
        height, width = segmentation.shape[:2]
        font_size = max(int(min(height, width) * 0.04), 12)
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", font_size)
        except Exception:
            font = ImageFont.load_default()

        unique_vals = np.unique(segmentation)
        for val in unique_vals:
            if val <= 0:
                continue
            mask = segmentation[:, :, 0] == val if segmentation.ndim == 3 else segmentation == val
            if not np.any(mask):
                continue
            ys, xs = np.nonzero(mask)
            cy = float(ys.mean())
            cx = float(xs.mean())
            draw.text(
                (cx, cy),
                str(int(val)),
                fill=(255, 0, 0),
                anchor="mm",
                font=font,
            )

        img.save(path)

    def _compute_bbox_indices(
        self, box: list[float], shape: tuple[int, int]
    ) -> tuple[int, int, int, int]:
        height, width = shape
        x1 = int(np.clip(np.floor(box[0]), 0, width - 1))
        y1 = int(np.clip(np.floor(box[1]), 0, height - 1))
        x2 = int(np.clip(np.ceil(box[2]), x1 + 1, width))
        y2 = int(np.clip(np.ceil(box[3]), y1 + 1, height))
        return x1, x2, y1, y2

    def _select_instance_from_box(
        self, segmentation: np.ndarray, box: list[float]
    ) -> tuple[int, np.ndarray]:
        height, width = segmentation.shape[:2]
        x1, x2, y1, y2 = self._compute_bbox_indices(box, (height, width))
        seg_crop = segmentation[y1:y2, x1:x2]
        unique_vals, counts = np.unique(seg_crop, return_counts=True)
        valid_mask = unique_vals > 0
        if not np.any(valid_mask):
            raise RuntimeError("No segmented instance overlaps detection bounding box.")
        unique_vals = unique_vals[valid_mask]
        counts = counts[valid_mask]
        queried_instance_idx = int(unique_vals[np.argmax(counts)])
        return queried_instance_idx, seg_crop

    def get_object_pose(
        self, object_name: str, return_bbox_extent: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Get the pose of an object in the environment from a natural language description.
        The quaternion from get_object_pose may be unreliable, so disregard it and use the grasp pose quaternion OR (0, 0, 1, 0) wxyz as the gripper down orientation if using this for placement position.

        Args:
            object_name: The name of the object to get the pose of.
            return_bbox_extent:  Whether to return the extent of the oriented bounding box (oriented by quaternion_wxyz). Default is False.

        Returns:
            position: (3,) XYZ in meters.
            quaternion_wxyz: (4,) WXYZ unit quaternion.
            bbox_extent: (3,) XYZ in meters (full side length, not half-length extent). If return_bbox_extent is False, returns None.
        """
        start_time = time.time()
        obs = self._env.get_observation()

        rbg_imgs = obs_get_rgb(obs)
        assert len(rbg_imgs.keys()) > 0, "No RGB images in obs"

        rgb = list(rbg_imgs.values())[0]

        depth = obs["robot0_robotview"]["images"]["depth"]

        # Debug image saves TODO: Remove this eventually, or add a debug mode branch
        # save depth image with colormap
        depth_img = depth_to_rgb(depth[:, :, 0])
        depth_img_out = Image.fromarray(depth_img)
        depth_img_out.save("depth_image.jpg")

        binary_map_nan_is_zero = (~np.isnan(depth[:, :, 0])).astype(int)

        if self.use_sam3:
            results = self.sam3_seg_fn(rgb, text_prompt=object_name)
            if len(results) == 0:
                raise ValueError("No sam3 detections")
            scores = [result["score"] for result in results]

            box = results[np.argmax(scores)]["box"]
            mask = results[np.argmax(scores)]["mask"]

            if self.debug:
                visualize_sam3_results(
                    Image.fromarray(rgb),
                    object_name,
                    results,
                    output_dir=pathlib.Path("."),
                    show=False,
                )
            idxs = np.where(mask.flatten() & binary_map_nan_is_zero.flatten().astype(bool))
        else:
            dets = self.owl_vit_det_fn(rgb, texts=[[object_name]])

            if len(dets) == 0:
                raise ValueError("No detections; environment constraints or model mismatch")

            boxes = [d["box"] for d in dets]
            labels = [d["label"] for d in dets]
            scores = [d["score"] for d in dets]

            box = boxes[np.argmax(scores)]

            if self.debug:
                img_out = _draw_boxes(
                    rgb, [box], [labels[np.argmax(scores)]], scores=[scores[np.argmax(scores)]]
                )
                out_file = pathlib.Path("owlvit_det.jpg")
                img_out.save(out_file)
                assert out_file.exists() and out_file.stat().st_size > 0

            # save segmentation image
            segmentation = self._get_segmentation_map(obs, rgb, box=box)
            if self.debug:
                self._save_segmentation_debug(segmentation, pathlib.Path("segmentation_image.jpg"))

            queried_instance_idx, seg_crop = self._select_instance_from_box(segmentation, box)
            if self.debug:
                self._save_segmentation_debug(seg_crop, pathlib.Path("seg_crop_image.jpg"))

            # idxs = np.where(segmentation.flatten() == queried_instance_idx) # Old assumes there are no Nans in the depth map (happens in real ZED returns)
            idxs = np.where(
                segmentation.flatten()[binary_map_nan_is_zero.flatten().astype(bool)]
                == queried_instance_idx
            )

        points = depth_to_pointcloud(depth[:, :, 0], obs["robot0_robotview"]["intrinsics"])[idxs]

        o3d_points = o3d.geometry.PointCloud()
        o3d_points.points = o3d.utility.Vector3dVector(points)

        o3d_points, ind = o3d_points.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)

        obb = o3d_points.get_oriented_bounding_box()

        # Exposing these to the low level environment for viser
        self._env.cube_center = obb.center
        self._env.cube_rot = obb.R

        cam_extr_tf = vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3(wxyz=obs["robot0_robotview"]["pose"][3:]),
            translation=obs["robot0_robotview"]["pose"][:3],
        )
        obb_tf = vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3.from_matrix(obb.R), translation=obb.center
        )
        obb_tf_world = cam_extr_tf @ obb_tf

        # print(f"get_object_pose in {time.time() - start_time} seconds")
        print(f"Object position for {object_name}: {obb_tf_world.wxyz_xyz[-3:]}")
        print(f"Object quaternion wxyz for {object_name}: {obb_tf_world.wxyz_xyz[:4]}")
        if return_bbox_extent:
            print(f"Object extent for {object_name}: {obb.extent}")
            return obb_tf_world.wxyz_xyz[-3:], obb_tf_world.wxyz_xyz[:4], obb.extent
        else:
            return obb_tf_world.wxyz_xyz[-3:], obb_tf_world.wxyz_xyz[:4], None

    def sample_grasp_pose(self, object_name: str) -> tuple[np.ndarray, np.ndarray]:
        """Sample a grasp pose for an object in the environment from a natural language description.
        Do use the grasp sample quaternion from sample_grasp_pose.

        Args:
            object_name: The name of the object to sample a grasp pose for.

        Returns:
            position: (3,) XYZ in meters.
            quaternion_wxyz: (4,) WXYZ unit quaternion.
        """
        start_time = time.time()
        obs = self._env.get_observation()

        rbg_imgs = obs_get_rgb(obs)
        assert len(rbg_imgs.keys()) > 0, "No RGB images in obs"

        rgb = list(rbg_imgs.values())[0]

        depth = obs["robot0_robotview"]["images"]["depth"]

        # Debug image saves TODO: Remove this eventually, or add a debug mode branch
        # save depth image with colormap
        depth_img = depth_to_rgb(depth[:, :, 0])
        depth_img_out = Image.fromarray(depth_img)
        depth_img_out.save("depth_image.jpg")

        binary_map_nan_is_zero = (~np.isnan(depth[:, :, 0])).astype(int)

        if self.use_sam3:
            results = self.sam3_seg_fn(rgb, text_prompt=object_name)
            if len(results) == 0:
                raise ValueError("No sam3 detections")
            scores = [result["score"] for result in results]

            box = results[np.argmax(scores)]["box"]
            segmentation = results[np.argmax(scores)]["mask"][:, :, None]

            if self.debug:
                visualize_sam3_results(
                    Image.fromarray(rgb),
                    object_name,
                    results,
                    output_dir=pathlib.Path("."),
                    show=False,
                )
            idxs = np.where(segmentation.flatten() & binary_map_nan_is_zero.flatten().astype(bool))
            queried_instance_idx = 1
        else:
            dets = self.owl_vit_det_fn(rgb, texts=[[object_name]])

            if len(dets) == 0:
                raise ValueError("No detections; environment constraints or model mismatch")

            boxes = [d["box"] for d in dets]
            labels = [d["label"] for d in dets]
            scores = [d["score"] for d in dets]

            box = boxes[np.argmax(scores)]

            if self.debug:
                img_out = _draw_boxes(
                    rgb, [box], [labels[np.argmax(scores)]], scores=[scores[np.argmax(scores)]]
                )
                out_file = pathlib.Path("owlvit_det.jpg")
                img_out.save(out_file)
                assert out_file.exists() and out_file.stat().st_size > 0

            # save segmentation image
            segmentation = self._get_segmentation_map(obs, rgb, box=box)
            if self.debug:
                self._save_segmentation_debug(segmentation, pathlib.Path("segmentation_image.jpg"))

            queried_instance_idx, seg_crop = self._select_instance_from_box(segmentation, box)
            if self.debug:
                self._save_segmentation_debug(seg_crop, pathlib.Path("seg_crop_image.jpg"))

            # idxs = np.where(segmentation.flatten() == queried_instance_idx) # Old assumes there are no Nans in the depth map (happens in real ZED returns)
            idxs = np.where(
                segmentation.flatten()[binary_map_nan_is_zero.flatten().astype(bool)]
                == queried_instance_idx
            )

        points = depth_to_pointcloud(depth[:, :, 0], obs["robot0_robotview"]["intrinsics"])[idxs]
        points, color = depth_color_to_pointcloud(
            depth[:, :, 0], rgb, obs["robot0_robotview"]["intrinsics"]
        )

        self._env.cube_points = points[idxs]
        self._env.cube_color = color[idxs]
        
        self._env.grasp_sample, self._env.grasp_scores, self._env.grasp_contact_pts = (
            self.grasp_net_plan_fn(
                depth[:, :, 0],
                obs["robot0_robotview"]["intrinsics"],
                segmentation[:, :, 0],
                queried_instance_idx,
                # local_regions=False,
            )
        )
        self._env.grasp_sample_tf = vtf.SE3.from_matrix(
            self._env.grasp_sample[self._env.grasp_scores.argmax()]
        ) @ vtf.SE3.from_translation(np.array([0, 0, 0.12]))

        cam_extr_tf = vtf.SE3.from_rotation_and_translation(
            rotation=vtf.SO3(wxyz=obs["robot0_robotview"]["pose"][3:]),
            translation=obs["robot0_robotview"]["pose"][:3],
        )
        grasp_sample_tf_world = cam_extr_tf @ self._env.grasp_sample_tf
        # print(f"sample_grasp_pose in {time.time() - start_time} seconds")
        print(f"Grasp sample position for {object_name}: {grasp_sample_tf_world.wxyz_xyz[-3:]}")
        print(
            f"Grasp sample quaternion wxyz for {object_name}: {grasp_sample_tf_world.wxyz_xyz[:4]}"
        )
        return grasp_sample_tf_world.wxyz_xyz[-3:], grasp_sample_tf_world.wxyz_xyz[:4]

    def goto_pose(
        self, position: np.ndarray, quaternion_wxyz: np.ndarray, z_approach: float = 0.0
    ) -> None:
        """Go to pose using Inverse Kinematics.
        There is no need to call a second goto_pose with the same position and quaternion_wxyz after calling it with z_approach.
        Args:
            position: (3,) XYZ in meters.
            quaternion_wxyz: (4,) WXYZ unit quaternion.
            z_approach: (float) Z-axis distance offset for goto_pose insertion approach motion. Will first arrive at position + z_approach meters in Z-axis before moving to the requested pose. Useful for more precise grasp approaches. Default is 0.0.
        Returns:
            None
        """

        pos = np.asarray(position, dtype=np.float64).reshape(3)
        quat_wxyz = np.asarray(quaternion_wxyz, dtype=np.float64).reshape(4)
        # Align with legacy env: apply TCP offset in end-effector frame
        quat_xyzw = np.array(
            [quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]], dtype=np.float64
        )
        rot = SciRotation.from_quat(quat_xyzw)
        offset_pos = pos + rot.apply(self._TCP_OFFSET)

        if (
            z_approach != 0.0
        ):  # If z_approach is not 0.0, approach the object from above by z_approach meters
            z_offset_pos = offset_pos + rot.apply(np.array([0, 0, -z_approach]))

            if self.cfg is None:
                self.cfg = self.ik_solve_fn(
                    target_pose_wxyz_xyz=np.concatenate([quat_wxyz, z_offset_pos]),
                )
            else:
                self.cfg = self.ik_solve_fn(
                    target_pose_wxyz_xyz=np.concatenate([quat_wxyz, z_offset_pos]),
                    prev_cfg=self.cfg,
                )
                # prev_cfg = self.cfg

                # for i in range(15): # run w/ multiple iterations when using vel_cost ik solver
                #     self.cfg = self.ik_solve_fn(
                #         target_pose_wxyz_xyz=np.concatenate([quat_wxyz, offset_pos]),
                #         prev_cfg = prev_cfg,
                #     )
                #     if prev_cfg is not None:
                #         # print(f"Error: {np.linalg.norm(self.cfg - prev_cfg)}", np.allclose(self.cfg, prev_cfg, atol=1e-3))
                #         if np.allclose(self.cfg, prev_cfg, atol=1e-3):
                #             break
                #         else:
                #             prev_cfg = self.cfg

            joints_z_offset = np.asarray(self.cfg[:-1], dtype=np.float64).reshape(7)

            self._env.move_to_joints_blocking(joints_z_offset)

        if self.cfg is None:
            self.cfg = self.ik_solve_fn(
                target_pose_wxyz_xyz=np.concatenate([quat_wxyz, offset_pos]),
            )
        else:
            self.cfg = self.ik_solve_fn(
                target_pose_wxyz_xyz=np.concatenate([quat_wxyz, offset_pos]),
                prev_cfg=self.cfg,
            )
            # prev_cfg = self.cfg

            # for i in range(15): # run w/ multiple iterations when using vel_cost ik solver
            #     self.cfg = self.ik_solve_fn(
            #         target_pose_wxyz_xyz=np.concatenate([quat_wxyz, offset_pos]),
            #         prev_cfg = prev_cfg,
            #     )
            #     if prev_cfg is not None:
            #         # print(f"Error: {np.linalg.norm(self.cfg - prev_cfg)}", np.allclose(self.cfg, prev_cfg, atol=1e-3))
            #         if np.allclose(self.cfg, prev_cfg, atol=1e-3):
            #             break
            #         else:
            #             prev_cfg = self.cfg
        joints = np.asarray(self.cfg[:-1], dtype=np.float64).reshape(7)
        self._env.move_to_joints_blocking(joints)

    def home_pose(self) -> None:
        """
        Move the robot to a safe home pose.
        Args:
            None
        Returns:
            None
        """

        # joints = np.array([0.0, -0.5, 0.0, -2.0, 0.0, 1.5, 0.8])
        joints = np.array(
            [
                -2.95353726e-02,
                1.69197371e-01,
                2.39244731e-03,
                -2.64089311e00,
                -2.01237851e-03,
                2.94565778e00,
                8.31390616e-01,
            ]
        )
        self._env.move_to_joints_blocking(joints)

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

    def breakpoint_code_block(self) -> None:
        """Call this function to mark a significant checkpoint where you want to evaluate progress and potentially regenerate the remaining code.

        Args:
            None
        """
        return None


def _draw_boxes(
    rgb: np.ndarray, boxes: list[list[float]], labels: list[str], scores: list[float] | None = None
) -> Image.Image:
    img = Image.fromarray(rgb.copy())
    draw = ImageDraw.Draw(img)
    for b, lab in zip(boxes, labels, strict=False):
        x1, y1, x2, y2 = b
        draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=3)
        draw.text((x1, max(0, y1 - 12)), lab, fill=(255, 0, 0))
    if scores is not None:
        for b, score in zip(boxes, scores, strict=False):
            x1, y1, x2, y2 = b
            draw.text((x1 + 100, max(0, y1 - 12)), f"{score:.2f}", fill=(255, 0, 0))
    return img
