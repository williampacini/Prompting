import math
import time
from pathlib import Path

import cv2
import mujoco
import mujoco.viewer
import numpy as np
from mujoco import mjtObj

# ------------------------------- Constants -------------------------------
ASSET_ROOT = Path(__file__).resolve().parent / "assets" / "yam_models"
MODEL_XML = ASSET_ROOT / "station_towel_fold.xml"

m = mujoco.MjModel.from_xml_path(MODEL_XML)
d = mujoco.MjData(m)

# set grippers to open
# Get joint id and its qpos address (scalar joint => one index)
jid = mujoco.mj_name2id(m, mjtObj.mjOBJ_JOINT, "left_left_finger")
adr = m.jnt_qposadr[jid]
d.qpos[adr] = 0.041  # pick a value near the 'open' end of its range
jid = mujoco.mj_name2id(m, mjtObj.mjOBJ_JOINT, "left_right_finger")
adr = m.jnt_qposadr[jid]
d.qpos[adr] = -0.041  # pick a value near the 'open' end of its range
jid = mujoco.mj_name2id(m, mjtObj.mjOBJ_JOINT, "right_left_finger")
adr = m.jnt_qposadr[jid]
d.qpos[adr] = 0.041  # pick a value near the 'open' end of its range
jid = mujoco.mj_name2id(m, mjtObj.mjOBJ_JOINT, "right_right_finger")
adr = m.jnt_qposadr[jid]
d.qpos[adr] = -0.041  # pick a value near the 'open' end of its range
mujoco.mj_forward(m, d)


# Discover all cameras in the model and prepare rendering layout
cam_ids = list(range(m.ncam))
cam_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_CAMERA, cid) for cid in cam_ids]

# Offscreen tile size per camera (match camera's 16:9 intrinsics)
tile_w, tile_h = 320, 240
cols = max(1, int(math.ceil(math.sqrt(len(cam_ids)))))
rows = max(1, int(math.ceil(len(cam_ids) / cols)))
frame_size = (cols * tile_w, rows * tile_h)

# Set up video writer for a composite of all camera views
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
video_writer = cv2.VideoWriter("simulation.mp4", fourcc, 1.0 / m.opt.timestep, frame_size)

# Also set up dedicated writers for wrist cameras (if present)
left_cam_name = "left_camera_d405"
right_cam_name = "right_camera_d405"
left_cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, left_cam_name)
right_cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, right_cam_name)
left_writer = (
    cv2.VideoWriter(f"{left_cam_name}.mp4", fourcc, 1.0 / m.opt.timestep, (tile_w, tile_h))
    if left_cam_id != -1
    else None
)
right_writer = (
    cv2.VideoWriter(f"{right_cam_name}.mp4", fourcc, 1.0 / m.opt.timestep, (tile_w, tile_h))
    if right_cam_id != -1
    else None
)

# Set up a single renderer reused for all cameras
renderer = mujoco.Renderer(m, height=tile_h, width=tile_w)

# Helper: compute four corner vertices of the cloth flex (by AABB in XY)
flex_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_FLEX, "f1")
flex_vert_adr = m.flex_vertadr[flex_id] if flex_id != -1 else -1
flex_vert_num = m.flex_vertnum[flex_id] if flex_id != -1 else 0

with mujoco.viewer.launch_passive(m, d) as viewer:
    # Close the viewer automatically after 5 wall-seconds.
    start = time.time()
    while viewer.is_running() and time.time() - start < 10:
        step_start = time.time()

        # mj_step can be replaced with code that also evaluates
        # a policy and applies a control signal before stepping the physics.
        mujoco.mj_step(m, d)

        # Render all cameras and tile into a composite
        composite = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)

        for idx, cid in enumerate(cam_ids):
            renderer.update_scene(d, camera=cid)
            rgb = renderer.render()
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            # If this is one of the wrist cameras, save its frame
            if left_writer is not None and cid == left_cam_id:
                left_writer.write(bgr)
            if right_writer is not None and cid == right_cam_id:
                right_writer.write(bgr)
            r, c = divmod(idx, cols)
            y0, y1 = r * tile_h, (r + 1) * tile_h
            x0, x1 = c * tile_w, (c + 1) * tile_w
            composite[y0:y1, x0:x1] = bgr
            # Annotate each tile with the camera name
            name = cam_names[idx] if idx < len(cam_names) else f"cam_{cid}"
            cv2.putText(
                composite,
                name,
                (x0 + 10, y0 + 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        # Write the composite to video (no GUI window to avoid headless issues)
        video_writer.write(composite)

        # Example modification of a viewer option: toggle contact points every two seconds.
        with viewer.lock():
            viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_CONTACTPOINT] = int(d.time % 2)

        # Pick up changes to the physics state, apply perturbations, update options from GUI.
        viewer.sync()

        # Rudimentary time keeping, will drift relative to wall clock.
        time_until_next_step = m.opt.timestep - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)

# Clean up video writers
video_writer.release()
if left_writer is not None:
    left_writer.release()
if right_writer is not None:
    right_writer.release()
