from hyrl.envs.control.base_executor import CodeExecutionEnvBase

PROMPT = """
You are controlling a Franka Emika robot with API described below.
Goal: pick up the blue alphabet soup can and put it in the basket.
You may write python code comments for reasoning but ONLY write the executable Python code and do not write it in code fences.
The functions (APIs) below are already imported to the environment. If you want to use numpy, you need to import it explicitly.  
"""


# ORACLE_CODE = """
# import numpy as np
# # Plan collision-free trajectory to the alphabet soup can using CuRobo (same flow as curobo_test)
# object_name = "alphabet soup can"
# success, joint_traj, goalset_idx = plan_grasp_trajectory(
#     object_name,
#     top_k_grasps=15,
#     use_world_collision=True,
#     robot_distance_threshold=0.15,
#     robot_collision_sphere_buffer=-0.01,
#     collision_activation_distance=0.001,
# )
# if not success or joint_traj is None:
#     raise RuntimeError("CuRobo plan_grasp_trajectory failed; no collision-free path found.")
# # Execute the planned joint trajectory
# execute_joint_trajectory(joint_traj, subsample=2)
# # Close gripper to grasp, then lift and place in basket
# close_gripper()
# basket_pos, basket_quat = get_object_pose("basket")
# if basket_pos is not None:
#     basket_pos[2] += 0.1
#     goto_pose(basket_pos, basket_quat if basket_quat is not None else np.array([0, 0, 1, 0]))
# open_gripper()
# """

ORACLE_CODE = """
import numpy as np

# Open the gripper
open_gripper()

# Sample a grasp pose for the cream cheese box
soup_pos, soup_quat = sample_grasp_pose('blue alphabet soup can')

# Approach the soup can from above
goto_pose_interactive_cartesian(lambda: (soup_pos, soup_quat), replan_interval_s=0.0, lin_vel_norm=0.2, ang_vel_norm=0.2, z_approach=0.1)

# Close the gripper to grasp the soup can
close_gripper()

# Raise the soup can slightly to ensure it is not in the way
goto_pose(soup_pos + np.array([0.0, 0.0, 0.2]), soup_quat)

# Get the pose of the basket
basket_pos, _ = get_object_pose('basket')

# Adjust basket height to drop from above the basket
basket_pos = basket_pos + np.array([0.0, 0.0, 0.3])

# Approach the basket from above
goto_pose(basket_pos, np.array([0, 1, 0, 0]), z_approach=0.0)

# Open the gripper to release the soup can
open_gripper()
"""

REDUCED_SKILL_LIBRARY_ORACLE_CODE = """
import numpy as np

obs = get_observation()
cam_name = "agentview"
rgb = obs[cam_name]["images"]["rgb"]
depth = obs[cam_name]["images"]["depth"]
intrinsics = obs[cam_name]["intrinsics"]
extrinsics = obs[cam_name]["pose_mat"]

# 2. Identify the Target: Alphabet Soup Can
# Using specific prompts based on previous success and standard Libero objects
soup_prompts = ["blue and yellow alphabet soup can", "alphabet soup can", "soup can"]
soup_mask = None
soup_score = -1.0

for prompt in soup_prompts:
    results = segment_sam3_text_prompt(rgb, prompt)
    if results:
        best = max(results, key=lambda x: x["score"])
        if best["score"] > soup_score:
            soup_score = best["score"]
            soup_mask = best["mask"]
            print(f"Found soup can with prompt '{prompt}' (score: {soup_score:.2f})")

if soup_mask is None:
    print("Could not find the alphabet soup can.")

# 3. Identify the Basket
basket_prompts = ["woven basket", "basket", "container"]
basket_mask = None
basket_score = -1.0

for prompt in basket_prompts:
    results = segment_sam3_text_prompt(rgb, prompt)
    if results:
        best = max(results, key=lambda x: x["score"])
        if best["score"] > basket_score:
            basket_score = best["score"]
            basket_mask = best["mask"]
            print(f"Found basket with prompt '{prompt}' (score: {basket_score:.2f})")

if basket_mask is None:
    print("Could not find the basket.")

# 4. Get Coordinates
# Soup
soup_points = mask_to_world_points(soup_mask, depth, intrinsics, extrinsics)
if len(soup_points) == 0:
    print("No depth points for soup.")
soup_center = np.mean(soup_points, axis=0)
print(f"Soup center: {soup_center}")

# Basket
basket_points = mask_to_world_points(basket_mask, depth, intrinsics, extrinsics)
if len(basket_points) == 0:
    print("No depth points for basket.")
basket_center = np.mean(basket_points, axis=0)

# Target Drop Position: Above basket center
drop_pos = basket_center.copy()
drop_pos[2] += 0.20 # 20cm above basket center to be safe

# 5. Grasp Planning
seg_map = np.zeros(soup_mask.shape, dtype=np.int32)
seg_map[soup_mask] = 1

grasp_poses_cam, grasp_scores = plan_grasp(depth, intrinsics, seg_map)

if len(grasp_poses_cam) == 0:
    print("No grasps found.")

# Try to find a top-down grasp
best_grasp_world, best_score = select_top_down_grasp(
    grasp_poses_cam, grasp_scores, extrinsics, vertical_threshold=0.7
)

if best_grasp_world is None:
    print("No vertical grasp, picking best score.")
    best_idx = np.argmax(grasp_scores)
    best_grasp_world = extrinsics @ grasp_poses_cam[best_idx]

grasp_pos, grasp_quat = decompose_transform(best_grasp_world)

# 6. Trajectory
# Approach vector (negative Z of gripper)
R_grasp = best_grasp_world[:3, :3]
approach_vec = R_grasp[:, 2]

pre_grasp_pos = grasp_pos - (approach_vec * 0.12) # 12cm approach
lift_pos = grasp_pos.copy()
lift_pos[2] += 0.20 # Lift 20cm

# 7. Execution
print("Executing Pick and Place...")
open_gripper()

# Go to pre-grasp
move_to_joints(solve_ik(pre_grasp_pos, grasp_quat))

# Go to grasp
move_to_joints(solve_ik(grasp_pos, grasp_quat))
close_gripper()

# Lift
move_to_joints(solve_ik(lift_pos, grasp_quat))

# Move to Basket (keep height)
travel_pos = drop_pos.copy()
travel_pos[2] = max(travel_pos[2], lift_pos[2]) # ensure we stay high
move_to_joints(solve_ik(travel_pos, grasp_quat))

# Lower slightly into basket if needed, or just drop from height
# Dropping from 20cm above center is usually safe and effective for "tossing" in
move_to_joints(solve_ik(drop_pos, grasp_quat))

open_gripper()

# Retreat
retreat_pos = drop_pos.copy()
retreat_pos[2] += 0.10
move_to_joints(solve_ik(retreat_pos, grasp_quat))
"""

REDUCED_SKILL_LIBRARY_MULTIVIEW_CLOSER_ORACLE_CODE = """
import numpy as np

obs = get_observation()
agentview_extrinsics = obs["agentview"]["pose_mat"]

basket_segments_dict = multiview_segment_text_prompt("woven basket")
basket_pc_world = basket_segments_dict['points_3d']
basket_center = np.mean(basket_pc_world, axis=0)

soup_can_segments_dict = multiview_segment_text_prompt("blue and yellow alphabet soup can")


soup_can_pc_world = soup_can_segments_dict['points_3d']
environment_pc_world = soup_can_segments_dict['merged_environment_points_3d']

agentview_pts_homogeneous = np.concatenate([soup_can_pc_world, np.ones((len(soup_can_pc_world), 1))], axis=1) # add column of ones
soup_can_pc_agentview = (np.linalg.inv(agentview_extrinsics) @ agentview_pts_homogeneous.T).T[:, :3]

environment_pts_homogeneous = np.concatenate([environment_pc_world, np.ones((len(environment_pc_world), 1))], axis=1) # add column of ones
environment_pc_agentview = (np.linalg.inv(agentview_extrinsics) @ environment_pts_homogeneous.T).T[:, :3]

grasp_sample_world, grasp_scores = plan_grasp_point_clouds(
    pc_segment=soup_can_pc_agentview,
    pc_full=environment_pc_agentview,
)

# Try to find a top-down grasp
best_grasp_world, best_score = select_top_down_grasp(
    grasp_poses_cam, grasp_scores, extrinsics, vertical_threshold=0.7
)

if best_grasp_world is None:
    print("No vertical grasp, picking best score.")
    best_idx = np.argmax(grasp_scores)
    best_grasp_world = extrinsics @ grasp_poses_cam[best_idx]

grasp_pos, grasp_quat = decompose_transform(best_grasp_world)

# 6. Trajectory
# Approach vector (negative Z of gripper)
R_grasp = best_grasp_world[:3, :3]
approach_vec = R_grasp[:, 2]

pre_grasp_pos = grasp_pos - (approach_vec * 0.12) # 12cm approach
lift_pos = grasp_pos.copy()
lift_pos[2] += 0.20 # Lift 20cm

# 7. Execution
print("Executing Pick and Place...")
open_gripper()

# Go to pre-grasp
move_to_joints(solve_ik(pre_grasp_pos, grasp_quat))

# Go to grasp
move_to_joints(solve_ik(grasp_pos, grasp_quat))
close_gripper()

# Lift
move_to_joints(solve_ik(lift_pos, grasp_quat))

# Move to Basket (keep height)

# Target Drop Position: Above basket center
drop_pos = basket_center.copy()
drop_pos[2] += 0.20 # 20cm above basket center to be safe

travel_pos = drop_pos.copy()
travel_pos[2] = max(travel_pos[2], lift_pos[2]) # ensure we stay high
move_to_joints(solve_ik(travel_pos, grasp_quat))

# Lower slightly into basket if needed, or just drop from height
# Dropping from 20cm above center is usually safe and effective for "tossing" in
move_to_joints(solve_ik(drop_pos, grasp_quat))

open_gripper()

# Retreat
retreat_pos = drop_pos.copy()
retreat_pos[2] += 0.10
move_to_joints(solve_ik(retreat_pos, grasp_quat))
"""

REDUCED_SKILL_LIBRARY_MULTIVIEW_ORACLE_CODE = """
import numpy as np

obs = get_observation()
cam_name = "agentview"
rgb = obs[cam_name]["images"]["rgb"]
depth = obs[cam_name]["images"]["depth"]
intrinsics = obs[cam_name]["intrinsics"]
extrinsics = obs[cam_name]["pose_mat"]

wrist_cam_name = "robot0_eye_in_hand"
rgb_wrist = obs[wrist_cam_name]["images"]["rgb"]
depth_wrist = obs[wrist_cam_name]["images"]["depth"]
intrinsics_wrist = obs[wrist_cam_name]["intrinsics"]
extrinsics_wrist = obs[wrist_cam_name]["pose_mat"]

if depth.ndim == 3 and depth.shape[-1] == 1:
    depth = depth[:, :, 0]
if depth_wrist.ndim == 3 and depth_wrist.shape[-1] == 1:
    depth_wrist = depth_wrist[:, :, 0]

# 2. Identify the Target: Alphabet Soup Can
# Using specific prompts based on previous success and standard Libero objects
soup_prompts = ["blue and yellow alphabet soup can", "alphabet soup can", "soup can"]
soup_mask_agentview = None
soup_mask_wrist = None
soup_score_agentview = -1.0
soup_score_wrist = -1.0

for prompt in soup_prompts:
    agentview_results = segment_sam3_text_prompt(rgb, prompt)
    wrist_results = segment_sam3_text_prompt(rgb_wrist, prompt)
    if agentview_results:
        best_agentview = max(agentview_results, key=lambda x: x["score"])
        if best_agentview["score"] > soup_score_agentview:
            soup_score_agentview = best_agentview["score"]
            soup_mask_agentview = best_agentview["mask"]
            print(f"Found soup can with prompt '{prompt}' (score: {soup_score_agentview:.2f}) in agentview")
    if wrist_results:
        best_wrist = max(wrist_results, key=lambda x: x["score"])
        if best_wrist["score"] > soup_score_wrist:
            soup_score_wrist = best_wrist["score"]
            soup_mask_wrist = best_wrist["mask"]
            print(f"Found soup can with prompt '{prompt}' (score: {soup_score_wrist:.2f}) in wrist")

if soup_mask_agentview is None:
    print("Could not find the alphabet soup can in agentview.")

if soup_mask_wrist is None:
    print("Could not find the alphabet soup can in wrist.")

# 3. Identify the Basket
basket_prompts = ["woven basket", "basket", "container"]
basket_mask_agentview = None
basket_mask_wrist = None
basket_score = -1.0

for prompt in basket_prompts:
    results = segment_sam3_text_prompt(rgb, prompt)
    if results:
        best = max(results, key=lambda x: x["score"])
        if best["score"] > basket_score:
            basket_score = best["score"]
            basket_mask_agentview = best["mask"]
            print(f"Found basket with prompt '{prompt}' (score: {basket_score:.2f})")

if basket_mask_agentview is None:
    print("Could not find the basket.")

# 4. Get Coordinates
# Soup
soup_points_world = mask_to_world_points(soup_mask_agentview, depth, intrinsics, extrinsics)
if len(soup_points_world) == 0:
    print("No depth points for soup.")
soup_wrist_points_world = mask_to_world_points(soup_mask_wrist, depth_wrist, intrinsics_wrist, extrinsics_wrist)
if len(soup_wrist_points_world) == 0:
    print("No depth points for soup in wrist.")

if len(soup_points_world) > 0 and len(soup_wrist_points_world) > 0:
    soup_points_world = np.concatenate([soup_points_world, soup_wrist_points_world], axis=0)
elif len(soup_wrist_points_world) > 0 and len(soup_points_world) == 0:
    soup_points_world = soup_wrist_points_world
else:
    print("No soup points found.")

soup_center = np.mean(soup_points_world, axis=0)
print(f"Soup center: {soup_center}")

environment_points_world = mask_to_world_points(np.ones_like(depth, dtype=bool), depth, intrinsics, extrinsics)
environment_points_wrist_world = mask_to_world_points(np.ones_like(depth_wrist, dtype=bool), depth_wrist, intrinsics_wrist, extrinsics_wrist)
if len(environment_points_world) == 0:
    print("No depth points for environment.")
if len(environment_points_wrist_world) == 0:
    print("No depth points for environment in wrist.")

if len(environment_points_world) > 0 and len(environment_points_wrist_world) > 0:
    environment_points_world = np.concatenate([environment_points_world, environment_points_wrist_world], axis=0)
elif len(environment_points_wrist_world) > 0 and len(environment_points_world) == 0:
    environment_points_world = environment_points_wrist_world

# apply noise filtering
environment_points_world, _ = filter_noise(environment_points_world, colors=None)
soup_points_world, _ = filter_noise(soup_points_world, colors=None)

environment_points_world = subsample_point_cloud(environment_points_world, max_points=40000)

# filters out robot cause stuff is too tall
environment_points_world = environment_points_world[np.where(environment_points_world[:, 2] < 0.2)]

# Basket
basket_points_world = mask_to_world_points(basket_mask_agentview, depth, intrinsics, extrinsics)
if len(basket_points_world) == 0:
    print("No depth points for basket.")
basket_center = np.mean(basket_points_world, axis=0)

# Target Drop Position: Above basket center
drop_pos = basket_center.copy()
drop_pos[2] += 0.20 # 20cm above basket center to be safe

# 5. Grasp Planning
seg_map_agentview = np.zeros(soup_mask_agentview.shape, dtype=np.int32)
seg_map_agentview[soup_mask_agentview] = 1
seg_map_wrist = np.zeros(soup_mask_wrist.shape, dtype=np.int32)
seg_map_wrist[soup_mask_wrist] = 1

# try using the pointcloud grasper:
soup_can_pts_homogeneous = np.concatenate([soup_points_world, np.ones((len(soup_points_world), 1))], axis=1) # add column of ones
environment_pts_homogeneous = np.concatenate([environment_points_world, np.ones((len(environment_points_world), 1))], axis=1) # add column of ones

if use_wrist_for_grasping:
    soup_can_pc_cam = (np.linalg.inv(extrinsics_wrist) @ soup_can_pts_homogeneous.T).T[:, :3]
    environment_pc_cam = (np.linalg.inv(extrinsics_wrist) @ environment_pts_homogeneous.T).T[:, :3]
else:
    soup_can_pc_cam = (np.linalg.inv(extrinsics) @ soup_can_pts_homogeneous.T).T[:, :3]
    environment_pc_cam = (np.linalg.inv(extrinsics) @ environment_pts_homogeneous.T).T[:, :3]

grasp_poses_cam, grasp_scores = plan_grasp_point_clouds(
    pc_full=environment_pc_cam,
    pc_segment=soup_can_pc_cam,
)


# grasp_poses_cam, grasp_scores = plan_grasp_multiview(depth, intrinsics, seg_map_agentview, extrinsics, depth_wrist, intrinsics_wrist, seg_map_wrist, extrinsics_wrist)

if len(grasp_poses_cam) == 0:
    print("No grasps found.")

# Try to find a top-down grasp
if use_wrist_for_grasping:
    best_grasp_world, best_score = select_top_down_grasp(
        grasp_poses_cam, grasp_scores, extrinsics_wrist, vertical_threshold=0.7, pick_most_vertical=use_most_vertical_grasp
    )
else:
    best_grasp_world, best_score = select_top_down_grasp(
        grasp_poses_cam, grasp_scores, extrinsics, vertical_threshold=0.7, pick_most_vertical=use_most_vertical_grasp
    )


if best_grasp_world is None:
    print("No vertical grasp, picking best score.")
    best_idx = np.argmax(grasp_scores)
    if use_wrist_for_grasping:
        best_grasp_world = extrinsics_wrist @ grasp_poses_cam[best_idx]
    else:
        best_grasp_world = extrinsics @ grasp_poses_cam[best_idx]

grasp_pos, grasp_quat = decompose_transform(best_grasp_world)

grasp_poses_world = []
if use_wrist_for_grasping:
    grasp_poses_world = [extrinsics_wrist @ grasp_pose for grasp_pose in grasp_poses_cam]
else:
    grasp_poses_world = [extrinsics @ grasp_pose for grasp_pose in grasp_poses_cam]

# np.save("/home/hyrl/HyRL/debug_grasping/environment_points_world.npy", environment_points_world)
# np.save("/home/hyrl/HyRL/debug_grasping/soup_points_world.npy", soup_points_world)
# np.save("/home/hyrl/HyRL/debug_grasping/grasp_poses_world.npy", grasp_poses_world)
# np.save("/home/hyrl/HyRL/debug_grasping/grasp_scores.npy", grasp_scores)
# np.save("/home/hyrl/HyRL/debug_grasping/extrinsics.npy", extrinsics)
# np.save("/home/hyrl/HyRL/debug_grasping/best_grasp_world.npy", best_grasp_world)
# np.save("/home/hyrl/HyRL/debug_grasping/grasp_pos.npy", grasp_pos)
# np.save("/home/hyrl/HyRL/debug_grasping/grasp_quat.npy", grasp_quat)

# 6. Trajectory
# Approach vector (negative Z of gripper)
R_grasp = best_grasp_world[:3, :3]
approach_vec = R_grasp[:, 2]

pre_grasp_pos = grasp_pos - (approach_vec * 0.12) # 12cm approach
lift_pos = grasp_pos.copy()
lift_pos[2] += 0.20 # Lift 20cm

# 7. Execution
print("Executing Pick and Place...")
open_gripper()

# Go to pre-grasp
move_to_joints(solve_ik(pre_grasp_pos, grasp_quat))

# Go to grasp
move_to_joints(solve_ik(grasp_pos, grasp_quat))
close_gripper()

# Lift
move_to_joints(solve_ik(lift_pos, grasp_quat))

# Move to Basket (keep height)
travel_pos = drop_pos.copy()
travel_pos[2] = max(travel_pos[2], lift_pos[2]) # ensure we stay high
move_to_joints(solve_ik(travel_pos, grasp_quat))

# Lower slightly into basket if needed, or just drop from height
# Dropping from 20cm above center is usually safe and effective for "tossing" in
move_to_joints(solve_ik(drop_pos, grasp_quat))

open_gripper()

# Retreat
retreat_pos = drop_pos.copy()
retreat_pos[2] += 0.10
move_to_joints(solve_ik(retreat_pos, grasp_quat))
"""

REDUCED_SL_MULTI_CUROBO_ORACLE_CODE = """
use_most_vertical_grasp = False
use_wrist_for_grasping = False

import numpy as np


obs = get_observation()
cam_name = "agentview"
rgb = obs[cam_name]["images"]["rgb"]
depth = obs[cam_name]["images"]["depth"]
intrinsics = obs[cam_name]["intrinsics"]
extrinsics = obs[cam_name]["pose_mat"]

wrist_cam_name = "robot0_eye_in_hand"
rgb_wrist = obs[wrist_cam_name]["images"]["rgb"]
depth_wrist = obs[wrist_cam_name]["images"]["depth"]
intrinsics_wrist = obs[wrist_cam_name]["intrinsics"]
extrinsics_wrist = obs[wrist_cam_name]["pose_mat"]

if depth.ndim == 3 and depth.shape[-1] == 1:
    depth = depth[:, :, 0]
if depth_wrist.ndim == 3 and depth_wrist.shape[-1] == 1:
    depth_wrist = depth_wrist[:, :, 0]

# 2. Identify the Target: Alphabet Soup Can
# Using specific prompts based on previous success and standard Libero objects
soup_prompts = ["blue and yellow alphabet soup can", "alphabet soup can", "soup can"]
soup_mask_agentview = None
soup_mask_wrist = None
soup_score_agentview = -1.0
soup_score_wrist = -1.0

for prompt in soup_prompts:
    agentview_results = segment_sam3_text_prompt(rgb, prompt)
    wrist_results = segment_sam3_text_prompt(rgb_wrist, prompt)
    if agentview_results:
        best_agentview = max(agentview_results, key=lambda x: x["score"])
        if best_agentview["score"] > soup_score_agentview:
            soup_score_agentview = best_agentview["score"]
            soup_mask_agentview = best_agentview["mask"]
            print(f"Found soup can with prompt '{prompt}' (score: {soup_score_agentview:.2f}) in agentview")
    if wrist_results:
        best_wrist = max(wrist_results, key=lambda x: x["score"])
        if best_wrist["score"] > soup_score_wrist:
            soup_score_wrist = best_wrist["score"]
            soup_mask_wrist = best_wrist["mask"]
            print(f"Found soup can with prompt '{prompt}' (score: {soup_score_wrist:.2f}) in wrist")

if soup_mask_agentview is None:
    print("Could not find the alphabet soup can in agentview.")

if soup_mask_wrist is None:
    print("Could not find the alphabet soup can in wrist.")

# 3. Identify the Basket
basket_prompts = ["woven basket", "basket", "container"]
basket_mask_agentview = None
basket_mask_wrist = None
basket_score = -1.0

for prompt in basket_prompts:
    results = segment_sam3_text_prompt(rgb, prompt)
    if results:
        best = max(results, key=lambda x: x["score"])
        if best["score"] > basket_score:
            basket_score = best["score"]
            basket_mask_agentview = best["mask"]
            print(f"Found basket with prompt '{prompt}' (score: {basket_score:.2f})")

if basket_mask_agentview is None:
    print("Could not find the basket.")

# 4. Get Coordinates
# Soup
soup_points_world = mask_to_world_points(soup_mask_agentview, depth, intrinsics, extrinsics)
if len(soup_points_world) == 0:
    print("No depth points for soup.")
soup_wrist_points_world = mask_to_world_points(soup_mask_wrist, depth_wrist, intrinsics_wrist, extrinsics_wrist)
if len(soup_wrist_points_world) == 0:
    print("No depth points for soup in wrist.")

if len(soup_points_world) > 0 and len(soup_wrist_points_world) > 0:
    soup_points_world = np.concatenate([soup_points_world, soup_wrist_points_world], axis=0)
elif len(soup_wrist_points_world) > 0 and len(soup_points_world) == 0:
    soup_points_world = soup_wrist_points_world
else:
    print("No soup points found.")

soup_center = np.mean(soup_points_world, axis=0)
print(f"Soup center: {soup_center}")

environment_points_world = mask_to_world_points(np.ones_like(depth, dtype=bool), depth, intrinsics, extrinsics)
environment_points_wrist_world = mask_to_world_points(np.ones_like(depth_wrist, dtype=bool), depth_wrist, intrinsics_wrist, extrinsics_wrist)
if len(environment_points_world) == 0:
    print("No depth points for environment.")
if len(environment_points_wrist_world) == 0:
    print("No depth points for environment in wrist.")

if len(environment_points_world) > 0 and len(environment_points_wrist_world) > 0:
    environment_points_world = np.concatenate([environment_points_world, environment_points_wrist_world], axis=0)
elif len(environment_points_wrist_world) > 0 and len(environment_points_world) == 0:
    environment_points_world = environment_points_wrist_world

# apply noise filtering
environment_points_world, _ = filter_noise(environment_points_world, colors=None)
soup_points_world, _ = filter_noise(soup_points_world, colors=None)

environment_points_world = subsample_point_cloud(environment_points_world, max_points=40000)

# filters out robot cause stuff is too tall
environment_points_world = environment_points_world[np.where(environment_points_world[:, 2] < 0.2)]

# Basket
basket_points_world = mask_to_world_points(basket_mask_agentview, depth, intrinsics, extrinsics)
if len(basket_points_world) == 0:
    print("No depth points for basket.")
basket_center = np.mean(basket_points_world, axis=0)

# Target Drop Position: Above basket center
drop_pos = basket_center.copy()
drop_pos[2] += 0.20 # 20cm above basket center to be safe

# 5. Grasp Planning
seg_map_agentview = np.zeros(soup_mask_agentview.shape, dtype=np.int32)
seg_map_agentview[soup_mask_agentview] = 1
seg_map_wrist = np.zeros(soup_mask_wrist.shape, dtype=np.int32)
seg_map_wrist[soup_mask_wrist] = 1

# try using the pointcloud grasper:
soup_can_pts_homogeneous = np.concatenate([soup_points_world, np.ones((len(soup_points_world), 1))], axis=1) # add column of ones
environment_pts_homogeneous = np.concatenate([environment_points_world, np.ones((len(environment_points_world), 1))], axis=1) # add column of ones

if use_wrist_for_grasping:
    soup_can_pc_cam = (np.linalg.inv(extrinsics_wrist) @ soup_can_pts_homogeneous.T).T[:, :3]
    environment_pc_cam = (np.linalg.inv(extrinsics_wrist) @ environment_pts_homogeneous.T).T[:, :3]
else:
    soup_can_pc_cam = (np.linalg.inv(extrinsics) @ soup_can_pts_homogeneous.T).T[:, :3]
    environment_pc_cam = (np.linalg.inv(extrinsics) @ environment_pts_homogeneous.T).T[:, :3]

grasp_poses_cam, grasp_scores = plan_grasp_point_clouds(
    pc_full=environment_pc_cam,
    pc_segment=soup_can_pc_cam,
)


if len(grasp_poses_cam) == 0:
    print("No grasps found.")

# Try to find a top-down grasp
if use_wrist_for_grasping:
    best_grasp_world, best_score = select_top_down_grasp(
        grasp_poses_cam, grasp_scores, extrinsics_wrist, vertical_threshold=0.7, pick_most_vertical=use_most_vertical_grasp
    )
else:
    best_grasp_world, best_score = select_top_down_grasp(
        grasp_poses_cam, grasp_scores, extrinsics, vertical_threshold=0.7, pick_most_vertical=use_most_vertical_grasp
    )


if best_grasp_world is None:
    print("No vertical grasp, picking best score.")
    best_idx = np.argmax(grasp_scores)
    if use_wrist_for_grasping:
        best_grasp_world = extrinsics_wrist @ grasp_poses_cam[best_idx]
    else:
        best_grasp_world = extrinsics @ grasp_poses_cam[best_idx]

grasp_pos, grasp_quat = decompose_transform(best_grasp_world)

grasp_poses_world = []
if use_wrist_for_grasping:
    grasp_poses_world = [extrinsics_wrist @ grasp_pose for grasp_pose in grasp_poses_cam]
else:
    grasp_poses_world = [extrinsics @ grasp_pose for grasp_pose in grasp_poses_cam]

grasp_poses_world = np.asarray(grasp_poses_world)

grasp_z_offset = 0.0 #0.05  # TODO: tune this
grasp_poses_world[:, :3, 3] += grasp_poses_world[:, :3, 2] * grasp_z_offset 
grasp_positions, grasp_quaternions, grasp_scores = parse_grasp_poses_for_curobo(grasp_poses_world, grasp_scores)
grasp_poses = [(grasp_positions[i], grasp_quaternions[i]) for i in range(len(grasp_positions))]

# 2) plan_grasp_trajectory: builds curobo world (soup can mesh + rest of world), disables collision
#    between soup can and scene, uses robot segmenter; returns trajectory
success, joint_traj, goalset_idx = plan_grasp_trajectory(
    object_name="soup can",
    object_mask=soup_mask_agentview,
    grasp_poses=grasp_poses,
    use_world_collision=True,
    robot_distance_threshold=0.15,
    robot_collision_sphere_buffer=-0.02,
    collision_activation_distance=0.02,
)
if not success or joint_traj is None:
    raise RuntimeError("plan_grasp_trajectory failed; no collision-free path found.")

# 3) Execute the trajectory
execute_joint_trajectory(joint_traj, subsample=2)

# 4) Close gripper
close_gripper()

# 5) Lift object with goto_pose
LIFT_DZ = 0.12
ee_pos, ee_quat = get_ee_pose()
ee_pos = np.asarray(ee_pos, dtype=np.float64).copy()
ee_quat = np.asarray(ee_quat, dtype=np.float64).copy()
ee_pos[2] += LIFT_DZ
move_to_joints(solve_ik(ee_pos, ee_quat))

# 6) Get object pose and mask of "blue alphabet soup can" (post-lift); get pose of "basket"
obs = get_observation()

rgb = obs[cam_name]["images"]["rgb"]
depth = obs[cam_name]["images"]["depth"]

agentview_results = segment_sam3_text_prompt(rgb, "blue and yellow alphabet soup can")
soup_mask_agentview = max(agentview_results, key=lambda x: x["score"])["mask"]
soup_points_world = mask_to_world_points(soup_mask_agentview, depth, intrinsics, extrinsics)

basket_results = segment_sam3_text_prompt(rgb, "woven basket")
basket_mask_agentview = max(basket_results, key=lambda x: x["score"])["mask"]
basket_points_world = mask_to_world_points(basket_mask_agentview, depth, intrinsics, extrinsics)


obj_pos_lift, obj_quat_lift = np.mean(soup_points_world, axis=0), np.array([0.0, 1.0, 0.0, 0.0])
obj_mask_lift = soup_mask_agentview


basket_pos, basket_quat = np.mean(basket_points_world, axis=0), np.array([0.0, 1.0, 0.0, 0.0])
basket_pos[2] += 0.3
target_quat = basket_quat if basket_quat is not None else np.array([0.0, 0.0, 1.0, 0.0])

# 7) plan_with_grasped_object: updates curobo world with new soup can position (from mask),
#    enables collision between soup can and scene, attaches soup can to robot, plans to basket
success, joint_traj = plan_with_grasped_object(
    (basket_pos, target_quat),
    object_name="blue and yellow alphabet soup can",
    object_pose=(obj_pos_lift, obj_quat_lift),
    object_mask=obj_mask_lift,
    robot_collision_sphere_buffer=-0.01,
    collision_activation_distance=0.01,
)
if success and joint_traj is not None:
    execute_joint_trajectory(joint_traj, subsample=2)
else:
    raise RuntimeError("Could not plan to basket.")
open_gripper()
"""

CUROBO_ORACLE_CODE = f"""
import numpy as np
import viser.transforms as vtf
import os

save_debug_data = False
use_multiview_grasps = True

# Plan collision-free trajectory to the alphabet soup can using CuRobo (same flow as curobo_test)
object_name = "blue and yellowalphabet soup can"
object_name = "blue alphabet soup can"

# 1) Get object pose, mask, and grasps of "blue alphabet soup can"
obj_pos, obj_quat = get_object_pose(object_name)
obj_mask = get_object_mask(object_name)

if obj_mask is None:
    raise RuntimeError("Could not get mask for blue alphabet soup can.")
positions, quaternions, scores = get_grasp_poses(object_name, top_k=15, use_multiview=use_multiview_grasps)
grasp_poses = [(positions[i], quaternions[i]) for i in range(len(positions))]

if save_debug_data:
    save_path = f"/home/karim/hyrl_alt/HyRL/debug_grasping_with_multiview_grasps/" if use_multiview_grasps else f"/home/karim/hyrl_alt/HyRL/debug_grasping_without_multiview_grasps/"
    os.makedirs(save_path, exist_ok=True)
    obs = get_observation()
    depth = obs["agentview"]["images"]["depth"].squeeze()
    intrinsics = obs["agentview"]["intrinsics"]
    extrinsics = obs["agentview"]["pose_mat"]

    env_pc = depth_to_pointcloud(depth, intrinsics)
    env_pc_homogeneous = np.concatenate([env_pc, np.ones((len(env_pc), 1))], axis=1) # add column of ones
    env_pc_world = (extrinsics @ env_pc_homogeneous.T).T[:, :3]

    np.save(save_path + "curobo_environment_points_world.npy", env_pc_world)
    np.save(save_path + "curobo_grasp_positions_world.npy", np.asarray(positions))
    np.save(save_path + "curobo_grasp_quaternions_world.npy", np.asarray(quaternions))
    np.save(save_path + "curobo_grasp_scores.npy", scores)
    np.save(save_path + "curobo_extrinsics.npy", extrinsics)

# 2) plan_grasp_trajectory: builds curobo world (soup can mesh + rest of world), disables collision
#    between soup can and scene, uses robot segmenter; returns trajectory
success, joint_traj, goalset_idx = plan_grasp_trajectory(
    object_name,
    object_mask=obj_mask,
    grasp_poses=grasp_poses,
    use_world_collision=True,
    robot_distance_threshold=0.15,
    robot_collision_sphere_buffer=-0.02,
    collision_activation_distance=0.02,
)
if not success or joint_traj is None:
    raise RuntimeError("plan_grasp_trajectory failed; no collision-free path found.")

# 3) Execute the trajectory
execute_joint_trajectory(joint_traj, subsample=2)

# 4) Close gripper
close_gripper()

# 5) Lift object with goto_pose
LIFT_DZ = 0.12
ee_pos, ee_quat = get_ee_pose()
ee_pos = np.asarray(ee_pos, dtype=np.float64).copy()
ee_quat = np.asarray(ee_quat, dtype=np.float64).copy()
ee_pos[2] += LIFT_DZ
goto_pose(ee_pos, ee_quat)

# have gripper perpendicular to the camera so can is more visible
ee_pos, _ = get_ee_pose()
ee_quat = np.array([0.0, 1.0, 0.0, 0.0])
goto_pose(ee_pos, ee_quat)

# 6) Get object pose and mask of "blue alphabet soup can" (post-lift); get pose of "basket"
obj_pos_lift, obj_quat_lift = get_object_pose(object_name)
obj_mask_lift = get_object_mask(object_name)
basket_pos, basket_quat = get_object_pose("basket")
if basket_pos is None:
    raise RuntimeError("Could not get basket pose.")
basket_pos = np.asarray(basket_pos, dtype=np.float64).copy()
basket_pos[2] += 0.3
# target_quat = basket_quat if basket_quat is not None else np.array([0.0, 0.0, 1.0, 0.0])

# have gripper pointing straight down so release is more stable
target_quat = np.array([0.0, 1.0, 0.0, 0.0])

# 7) plan_with_grasped_object: updates curobo world with new soup can position (from mask),
#    enables collision between soup can and scene, attaches soup can to robot, plans to basket
success, joint_traj = plan_with_grasped_object(
    (basket_pos, target_quat),
    object_name,
    object_pose=(obj_pos_lift, obj_quat_lift),
    object_mask=obj_mask_lift,
    robot_collision_sphere_buffer=-0.01,
    collision_activation_distance=0.01,
)
if success and joint_traj is not None:
    execute_joint_trajectory(joint_traj, subsample=2)
else:
    raise RuntimeError("Could not plan to basket.")

open_gripper()
"""

HILLCLIMB_ORACLE_CODE = f"""
import numpy as np
import viser.transforms as vtf
import os

save_debug_data = False
use_multiview_grasps = True

# Plan collision-free trajectory to the alphabet soup can using CuRobo (same flow as curobo_test)
# object_name = "blue alphabet soup can"
object_name = "alphabet soup can"

states = ['find_object', 'grasp_object', 'lift_object', 'place_object']
current_state = 'find_object'
while True:
    if current_state == 'find_object':
        obj_pos, obj_quat = get_object_pose(object_name)
        obj_mask = get_object_mask(object_name)
        if obj_mask is None:
            raise RuntimeError("Could not get mask for object_name.")
            query_VLM("")
        positions, quaternions, scores = get_grasp_poses(object_name, top_k=15, use_multiview=use_multiview_grasps)
        grasp_poses = [(positions[i], quaternions[i]) for i in range(len(positions))]
        current_state = 'grasp_object'
    elif current_state == 'grasp_object':
        success, joint_traj, goalset_idx = plan_grasp_trajectory(
            object_name,
            object_mask=obj_mask,
            grasp_poses=grasp_poses,
            use_world_collision=True,
            robot_distance_threshold=0.15,
            robot_collision_sphere_buffer=-0.02,
            collision_activation_distance=0.02,
        )
        if not success or joint_traj is None:
            raise RuntimeError("plan_grasp_trajectory failed; no collision-free path found.")
        
        execute_joint_trajectory(joint_traj, subsample=2)
        close_gripper()

        response = query_VLM_yes_no("Is the object grasped?")
        if response:
            current_state = 'lift_object'
        else:
            current_state = 'find_object'
    elif current_state == 'lift_object':
        # LIFT_DZ = 0.12
        # # have gripper perpendicular to the camera so can is more visible
        # ee_pos, _ = get_ee_pose()
        # ee_quat = np.array([0.0, 1.0, 0.0, 0.0])
        # ee_pos[2] += LIFT_DZ
        # goto_pose(ee_pos, ee_quat)
        LIFT_DZ = 0.12
        ee_pos, ee_quat = get_ee_pose()
        ee_pos = np.asarray(ee_pos, dtype=np.float64).copy()
        ee_quat = np.asarray(ee_quat, dtype=np.float64).copy()
        ee_pos[2] += LIFT_DZ
        goto_pose(ee_pos, ee_quat)

        # have gripper perpendicular to the camera so can is more visible
        ee_pos, _ = get_ee_pose()
        ee_quat = np.array([0.0, 1.0, 0.0, 0.0])
        goto_pose(ee_pos, ee_quat)

        response = query_VLM_yes_no("Is the object lifted?")
        if response:
            obj_pos_lift, obj_quat_lift = get_object_pose(object_name)
            obj_mask_lift = get_object_mask(object_name)
            current_state = 'place_object'
        else:
            current_state = 'grasp_object'
    elif current_state == 'place_object':
        basket_pos, _ = get_object_pose("basket")
        if basket_pos is None:
            raise RuntimeError("Could not get basket pose.")
        basket_pos = np.asarray(basket_pos, dtype=np.float64).copy()
        basket_pos[2] += 0.3
        target_quat = np.array([0.0, 1.0, 0.0, 0.0])

        success, joint_traj = plan_with_grasped_object(
            (basket_pos, target_quat),
            object_name,
            object_pose=(obj_pos_lift, obj_quat_lift),
            object_mask=obj_mask_lift,
        )
        if success and joint_traj is not None:
            execute_joint_trajectory(joint_traj, subsample=2)
            open_gripper()
        else:
            raise RuntimeError("Could not plan to basket.")
        response = query_VLM_yes_no("Is the alphabet soup can in the basket?")
        if response:
            break
        else:
            current_state = 'find_object'
"""

HILLCLIMB_ORACLE_CODE_ALT = f"""
import numpy as np
import viser.transforms as vtf
import os

save_debug_data = False
use_multiview_grasps = True
use_multiview_img = True

# Plan collision-free trajectory to the alphabet soup can using CuRobo (same flow as curobo_test)
object_name = "blue alphabet soup can"
# object_name = "alphabet_soup"

states = ['find_object', 'grasp_object', 'lift_object', 'place_object']
current_state = 'find_object'
while True:
    if current_state == 'find_object':
        open_gripper()
        goto_home_joint_position()
        mask_pc_dict = get_object_3d_points_and_masks_from_language(object_name)
        obj_mask = mask_pc_dict["agentview_mask"]
        if mask_pc_dict is None:
            print("Could not get 3D points and masks for" + object_name + ".")
            object_name = query_VLM("The segmentation perception model failed to segment the object. When the object name was '" + object_name + "', what is the correct object name?")
            continue
        object_3d_points = mask_pc_dict["points_3d"]
        object_3d_points, _ = filter_noise(object_3d_points)
        object_oriented_bounding_box = get_oriented_bounding_box_from_3d_points(object_3d_points)
        grasp_pos, grasp_quat = get_top_down_grasp_from_obb(object_oriented_bounding_box)
        grasp_poses = [(grasp_pos, grasp_quat)]
        # # old GraspNet version
        # positions, quaternions, scores = get_grasp_poses(object_name, top_k=15, use_multiview=use_multiview_grasps)
        # grasp_poses = [(positions[i], quaternions[i]) for i in range(len(positions))]
        
        # np.save(f"/home/karim/hyrl_alt2/HyRL/debug_grasping_feb21/curobo_grasp_positions_world.npy", np.asarray([grasp_pos]))
        # np.save(f"/home/karim/hyrl_alt2/HyRL/debug_grasping_feb21/curobo_grasp_quaternions_world.npy", np.asarray([grasp_quat]))
        # np.save(f"/home/karim/hyrl_alt2/HyRL/debug_grasping_feb21/object_pc_points_world.npy", np.asarray(object_3d_points))
        current_state = 'grasp_object'
    elif current_state == 'grasp_object':
        open_gripper()
        success, joint_traj, goalset_idx = plan_grasp_trajectory(
            object_name,
            object_mask=obj_mask,
            grasp_poses=grasp_poses,
            use_world_collision=True,
            robot_distance_threshold=0.15,
            robot_collision_sphere_buffer=-0.02,
            collision_activation_distance=0.02,
        )
        if not success or joint_traj is None:
            raise RuntimeError("plan_grasp_trajectory failed; no collision-free path found.")
        
        execute_joint_trajectory(joint_traj, subsample=2)
        close_gripper()

        response = query_VLM_yes_no("Is the object grasped?", use_multiview=use_multiview_img)
        if response:
            current_state = 'lift_object'
        else:
            current_state = 'find_object'
    elif current_state == 'lift_object':
        # LIFT_DZ = 0.12
        # # have gripper perpendicular to the camera so can is more visible
        # ee_pos, _ = get_ee_pose()
        # ee_quat = np.array([0.0, 1.0, 0.0, 0.0])
        # ee_pos[2] += LIFT_DZ
        # goto_pose(ee_pos, ee_quat)
        LIFT_DZ = 0.12
        ee_pos, ee_quat = get_ee_pose()
        ee_pos = np.asarray(ee_pos, dtype=np.float64).copy()
        ee_quat = np.asarray(ee_quat, dtype=np.float64).copy()
        ee_pos[2] += LIFT_DZ
        goto_pose(ee_pos, ee_quat)

        # have gripper perpendicular to the camera so can is more visible
        ee_pos, _ = get_ee_pose()
        ee_quat = np.array([0.0, 1.0, 0.0, 0.0])
        goto_pose(ee_pos, ee_quat)

        response = query_VLM_yes_no("Is the object lifted?", use_multiview=use_multiview_img)
        if response:
            obj_pos_lift, obj_quat_lift = get_object_pose(object_name)
            obj_mask_lift = get_object_mask(object_name)
            current_state = 'place_object'
        else:
            current_state = 'find_object'
        # break
    elif current_state == 'place_object':
        basket_mask_pc_dict = get_object_3d_points_and_masks_from_language("basket")
        basket_mask = basket_mask_pc_dict["agentview_mask"]
        basket_3d_points = basket_mask_pc_dict["points_3d"]
        basket_3d_points, _ = filter_noise(basket_3d_points)
        basket_oriented_bounding_box = get_oriented_bounding_box_from_3d_points(basket_3d_points)
        basket_pos = basket_oriented_bounding_box['center']
        basket_pos = np.asarray(basket_pos, dtype=np.float64).copy()
        basket_pos[2] += 0.3
        target_quat = np.array([0.0, 1.0, 0.0, 0.0])

        success, joint_traj = plan_with_grasped_object(
            (basket_pos, target_quat),
            object_name,
            object_pose=(obj_pos_lift, obj_quat_lift),
            object_mask=obj_mask_lift,
        )
        if success and joint_traj is not None:
            execute_joint_trajectory(joint_traj, subsample=2)
            open_gripper()
        else:
            raise RuntimeError("Could not plan to basket.")

        # # shift robot end effector slightly back so it can better see inside of the basket 
        # # NOTE: idt this really helps much :(
        # shifted_basket_pos = basket_pos + np.array([-0.05, 0.0, 0.0])
        # goto_pose(shifted_basket_pos, target_quat)
        query_str = "Is the alphabet soup can in the basket?"
        response = query_VLM_yes_no(query_str, use_multiview=use_multiview_img)
        # obs = get_observation()
        # wrist_rgb = obs["robot0_eye_in_hand"]["images"]["rgb"]
        # import PIL.Image as Image
        # Image.fromarray(wrist_rgb).save(f"/home/karim/hyrl_alt2/HyRL/debug_grasping_feb21/wrist_rgb.png")
        if response:
            break
        else:
            current_state = 'find_object'
"""


PRIVILEGED_ORACLE_CODE = """
"""

# ---------------------------- High-level Env -----------------------------
class FrankaLiberoPickAlphabetSoupCodeEnv(CodeExecutionEnvBase):
    """High-level code environment for Franka Libero pick-and-place using SimpleExecutor."""

    prompt = PROMPT
    # oracle_code = ORACLE_CODE
    # oracle_code = CUROBO_ORACLE_CODE
    oracle_code = HILLCLIMB_ORACLE_CODE_ALT
    # oracle_code = HILLCLIMB_ORACLE_CODE
    # oracle_code = REDUCED_SL_MULTI_CUROBO_ORACLE_CODE
    # oracle_code = REDUCED_SKILL_LIBRARY_ORACLE_CODE
    # oracle_code = REDUCED_SKILL_LIBRARY_MULTIVIEW_ORACLE_CODE
    # oracle_code = REDUCED_SKILL_LIBRARY_MULTIVIEW_CLOSER_ORACLE_CODE
    # oracle_code = PRIVILEGED_ORACLE_CODE

    def compute_reward(self) -> float:
        # NOTE: I think the reward computation needs to be handled here. The low level environment should only deal with control
        return self.low_level_env.compute_reward()


__all__ = ["FrankaLiberoPickAlphabetSoupCodeEnv"]
