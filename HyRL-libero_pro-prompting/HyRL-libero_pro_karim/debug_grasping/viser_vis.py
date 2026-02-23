import numpy as np

import viser
import viser.transforms as vtf


def main():
    server = viser.ViserServer()

    object_points = np.load("/home/hyrl/HyRL/debug_grasping/soup_points_world.npy")
    object_colors = np.zeros_like(object_points, dtype=np.uint8)
    object_colors[:, 0] = 255
    object_colors[:, 1] = 0
    object_colors[:, 2] = 0
    object_colors = object_colors.reshape(-1, 3)
    object_points = object_points.reshape(-1, 3)
    object_points = object_points.astype(np.float32)
    object_colors = object_colors.astype(np.float32)

    environment_points = np.load("/home/hyrl/HyRL/debug_grasping/environment_points_world.npy")
    environment_colors = np.zeros_like(environment_points, dtype=np.uint8)
    environment_colors[:, 0] = 0
    environment_colors[:, 1] = 255
    environment_colors[:, 2] = 0
    environment_colors = environment_colors.reshape(-1, 3)
    environment_points = environment_points.reshape(-1, 3)
    environment_points = environment_points.astype(np.float32)
    environment_colors = environment_colors.astype(np.float32)

    best_grasp_world = np.load("/home/hyrl/HyRL/debug_grasping/best_grasp_world.npy")
    best_grasp_pos = best_grasp_world[:3, 3]

    best_grasp_quat = vtf.SO3.from_matrix(best_grasp_world[:3, :3]).wxyz

    # Add the point cloud to the scene.
    server.scene.add_point_cloud(
        name="/object_cloud",
        points=object_points,
        colors=object_colors,
        point_size=0.005,
    )

    server.scene.add_point_cloud(
        name="/environment_cloud",
        points=environment_points,
        colors=environment_colors,
        point_size=0.005,
    )

    server.scene.add_frame(
        name="/best_grasp_frame",
        wxyz=best_grasp_quat,
        position=best_grasp_pos,
    )

    grasp_poses_world = np.load("/home/hyrl/HyRL/debug_grasping/grasp_poses_world.npy")
    grasp_scores = np.load("/home/hyrl/HyRL/debug_grasping/grasp_scores.npy")
    for grasp_pose_world, grasp_score in zip(grasp_poses_world, grasp_scores):
        grasp_pos = grasp_pose_world[:3, 3]
        grasp_quat = vtf.SO3.from_matrix(grasp_pose_world[:3, :3]).wxyz
        server.scene.add_frame(
            name=f"/grasp_frame_{grasp_score:.2f}",
            wxyz=grasp_quat,
            position=grasp_pos,
            visible=False,
        )

    while True:
        pass


if __name__ == "__main__":
    main()