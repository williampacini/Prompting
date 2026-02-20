from hyrl.envs.control.base_executor import CodeExecutionEnvBase

PROMPT = """
You are controlling a Franka Emika robot with API described below.
Goal: put both the cream cheese and the butter in the basket.
You may write python code comments for reasoning but ONLY write the executable Python code and do not write it in code fences.
The functions (APIs) below are already imported to the environment. If you want to use numpy, you need to import it explicitly.  
"""
ORACLE_CODE = """
import numpy as np

# Open the gripper
open_gripper()

# Sample a grasp pose for the cream cheese box
cream_cheese_pos, cream_cheese_quat = sample_grasp_pose('cream cheese')

# Approach the cream cheese box from above
goto_pose_interactive_cartesian(lambda: (cream_cheese_pos, cream_cheese_quat), replan_interval_s=0.0, lin_vel_norm=0.2, ang_vel_norm=0.2, z_approach=0.1)

# Close the gripper to grasp the cream cheese box
close_gripper()

# Raise the cream cheese box slightly to ensure it is not in the way
goto_pose(cream_cheese_pos + np.array([0.0, 0.0, 0.2]), cream_cheese_quat)

# Get the pose of the basket
basket_pos, _ = get_object_pose('basket')

# Adjust basket height to drop from above the basket
basket_pos = basket_pos + np.array([0.0, 0.0, 0.3])

# Approach the basket from above
goto_pose(basket_pos, np.array([0, 1, 0, 0]), z_approach=0.0)

# Open the gripper to release the cream cheese box
open_gripper()

# Get the pose of the butter
butter_pos, butter_quat = sample_grasp_pose('butter')

# Approach the butter from above
goto_pose(butter_pos, butter_quat, z_approach=0.1)

# Close the gripper to grasp the butter
close_gripper()

# Raise the butter slightly to ensure it is not in the way
goto_pose(butter_pos + np.array([0.0, 0.0, 0.2]), butter_quat)

# Get the pose of the basket
basket_pos, _ = get_object_pose('basket')


# Adjust basket height to drop from above the basket
basket_pos = basket_pos + np.array([0.0, 0.0, 0.3])

# Approach the basket from above
goto_pose(basket_pos, np.array([0, 1, 0, 0]), z_approach=0.0)

# Open the gripper to release the butter
open_gripper()
"""


# ---------------------------- High-level Env -----------------------------
class FrankaLiberoPickPlaceCodeEnv(CodeExecutionEnvBase):
    """High-level code environment for Franka Libero pick-and-place using SimpleExecutor."""

    prompt = PROMPT
    oracle_code = ORACLE_CODE

    def compute_reward(self) -> float:
        # NOTE: I think the reward computation needs to be handled here. The low level environment should only deal with control
        return self.low_level_env.compute_reward()


__all__ = ["FrankaLiberoPickPlaceCodeEnv"]
