"""Trajectory Planning via Linear Interpolation + IK

Simple trajectory planner that:
1. Linearly interpolates positions between start and end
2. SLERPs rotations between start and end orientations
3. Solves IK for each intermediate waypoint
"""

import sys
import time
from pathlib import Path

import numpy as np
import pyroki as pk
import tyro
import viser
from robot_descriptions.loaders.yourdfpy import load_robot_description
from scipy.spatial.transform import Rotation, Slerp
from viser.extras import ViserUrdf

# Add parent directory to path for pyroki_snippets
sys.path.insert(0, str(Path(__file__).parent.parent / "hyrl" / "integrations"))
import pyroki_snippets as pks


def slerp_quaternions(
    q_start: np.ndarray,  # wxyz format
    q_end: np.ndarray,  # wxyz format
    num_steps: int,
) -> np.ndarray:
    """SLERP interpolation between two quaternions.

    Args:
        q_start: Start quaternion in wxyz format
        q_end: End quaternion in wxyz format
        num_steps: Number of interpolation steps

    Returns:
        Array of shape (num_steps, 4) with interpolated quaternions in wxyz format
    """
    # scipy uses xyzw format, so convert
    r_start = Rotation.from_quat([q_start[1], q_start[2], q_start[3], q_start[0]])
    r_end = Rotation.from_quat([q_end[1], q_end[2], q_end[3], q_end[0]])

    # Create slerp interpolator
    key_rots = Rotation.concatenate([r_start, r_end])
    key_times = [0, 1]
    slerp = Slerp(key_times, key_rots)

    # Interpolate
    times = np.linspace(0, 1, num_steps)
    interp_rots = slerp(times)

    # Convert back to wxyz format
    quats_xyzw = interp_rots.as_quat()
    quats_wxyz = np.column_stack(
        [quats_xyzw[:, 3], quats_xyzw[:, 0], quats_xyzw[:, 1], quats_xyzw[:, 2]]
    )
    return quats_wxyz


def plan_trajectory_linear_ik(
    robot: pk.Robot,
    target_link_name: str,
    start_pos: np.ndarray,
    start_wxyz: np.ndarray,
    end_pos: np.ndarray,
    end_wxyz: np.ndarray,
    num_waypoints: int = 25,
    use_prev_cfg: bool = True,
    jump_threshold: float = 0.5,
) -> np.ndarray:
    """Plan a trajectory by linear interpolation + IK at each waypoint.

    Args:
        robot: PyRoKi robot model
        target_link_name: Name of the end-effector link
        start_pos: Start position (3,)
        start_wxyz: Start orientation quaternion in wxyz format (4,)
        end_pos: End position (3,)
        end_wxyz: End orientation quaternion in wxyz format (4,)
        num_waypoints: Number of waypoints in the trajectory
        use_prev_cfg: If True, use previous IK solution to bias next solve
        jump_threshold: Max allowed joint change (radians) between waypoints before warning

    Returns:
        Array of shape (num_waypoints, num_joints) with joint configurations
    """
    # Linear interpolation for positions
    positions = np.linspace(start_pos, end_pos, num_waypoints)

    # SLERP for orientations
    orientations = slerp_quaternions(start_wxyz, end_wxyz, num_waypoints)

    # Solve IK for each waypoint
    trajectory = []
    prev_cfg = None
    jump_warnings = []

    for i, (pos, wxyz) in enumerate(zip(positions, orientations)):
        if use_prev_cfg and prev_cfg is not None:
            # Use velocity-cost IK to stay close to previous solution
            cfg = pks.solve_ik_vel_cost(
                robot=robot,
                target_link_name=target_link_name,
                target_wxyz=wxyz,
                target_position=pos,
                prev_cfg=prev_cfg,
            )
        else:
            cfg = pks.solve_ik(
                robot=robot,
                target_link_name=target_link_name,
                target_wxyz=wxyz,
                target_position=pos,
            )
        cfg = np.array(cfg)

        # Check for large joint jumps
        if prev_cfg is not None:
            joint_diff = np.abs(cfg - prev_cfg)
            large_jumps = np.where(joint_diff > jump_threshold)[0]
            if len(large_jumps) > 0:
                for joint_idx in large_jumps:
                    jump_warnings.append(
                        f"  Waypoint {i}: joint {joint_idx} jumped {np.degrees(joint_diff[joint_idx]):.1f}° "
                        f"({joint_diff[joint_idx]:.3f} rad)"
                    )

        trajectory.append(cfg)
        prev_cfg = cfg

    # Print warnings summary
    if jump_warnings:
        print(f"\nWARNING: {len(jump_warnings)} large joint jump(s) detected (threshold: {np.degrees(jump_threshold):.1f}°):")
        for warning in jump_warnings:
            print(warning)
        print()

    return np.array(trajectory)


def main(
    num_waypoints: int = 50,
    dt: float = 0.02,
    use_prev_cfg: bool = True,
):
    """Main function for linear interpolation trajectory planning.

    Args:
        num_waypoints: Number of waypoints in the trajectory
        dt: Time step between waypoints (for playback speed)
        use_prev_cfg: Use previous IK solution to bias next solve
    """
    # Load robot
    urdf = load_robot_description("panda_description")
    target_link_name = "panda_hand"
    robot = pk.Robot.from_urdf(urdf)

    # Define start and end poses
    down_wxyz = np.array([0.0, 0.0, 1.0, 0.0])  # pointing down for panda
    down_wxyz2 = np.array([0.0, 1.0, 0.0, 0.0])
    start_pos = np.array([0.5, -0.35, 0.2])
    end_pos = np.array([0.5, 0.35, 0.5])
    start_wxyz = down_wxyz

    end_wxyz = down_wxyz2

    # Plan trajectory
    print(f"Planning trajectory with {num_waypoints} waypoints...")
    start_time = time.time()

    traj = plan_trajectory_linear_ik(
        robot=robot,
        target_link_name=target_link_name,
        start_pos=start_pos,
        start_wxyz=start_wxyz,
        end_pos=end_pos,
        end_wxyz=end_wxyz,
        num_waypoints=num_waypoints,
        use_prev_cfg=use_prev_cfg,
    )

    elapsed = time.time() - start_time
    print(f"Planning complete in {elapsed:.3f}s ({elapsed/num_waypoints*1000:.1f}ms per waypoint)")

    # Visualize
    server = viser.ViserServer()
    urdf_vis = ViserUrdf(server, urdf)
    server.scene.add_grid("/grid", width=2, height=2, cell_size=0.1)

    # Show start and end frames
    for name, pos, wxyz in [("start", start_pos, start_wxyz), ("end", end_pos, end_wxyz)]:
        server.scene.add_frame(
            f"/{name}",
            position=pos,
            wxyz=wxyz,
            axes_length=0.05,
            axes_radius=0.01,
        )

    # Show interpolated path as a line
    positions = np.linspace(start_pos, end_pos, num_waypoints)
    for i in range(num_waypoints - 1):
        server.scene.add_spline_catmull_rom(
            f"/path/segment_{i}",
            positions=np.array([positions[i], positions[i + 1]]),
            color=(0, 255, 100),
            line_width=2.0,
        )

    # GUI controls
    slider = server.gui.add_slider(
        "Timestep", min=0, max=num_waypoints - 1, step=1, initial_value=0
    )
    playing = server.gui.add_checkbox("Playing", initial_value=True)
    speed = server.gui.add_slider("Speed", min=0.1, max=3.0, step=0.1, initial_value=1.0)

    print(f"\nVisualization server running at http://localhost:8080")
    print("Use the slider to scrub through the trajectory, or toggle 'Playing' to animate.")

    while True:
        if playing.value:
            slider.value = (slider.value + 1) % num_waypoints

        urdf_vis.update_cfg(traj[slider.value])
        time.sleep(dt / speed.value)


if __name__ == "__main__":
    tyro.cli(main)
