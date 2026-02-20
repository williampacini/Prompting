from hyrl.envs.control.base_executor import CodeExecutionEnvBase

PROMPT = """
You are controlling a Franka Emika robot with API described below.
Goal: open the microwave.
You may write python code comments for reasoning but ONLY write the executable Python code and do not write it in code fences.
The functions (APIs) below are already imported to the environment. If you want to use numpy, you need to import it explicitly.  
"""
ORACLE_CODE = """
import numpy as np

# # Approach the microwave from the side
# goto_pose([0.6, -0.13, 0.1], [0.5, 0.5, -0.5, 0.5], z_approach=0.1)

# # Close the gripper
# close_gripper()

# # Open the microwave
# goto_pose([0.75, 0.02, 0.1], [0.5, 0.5, -0.5, 0.5])

# # version that might once work:
# microwave_pos, _ = get_object_pose('microwave door handle')
# import viser.transforms as vtf
# microwave_quat = np.array([0.5, 0.5, -0.5, 0.5])
# goto_pose(microwave_pos, microwave_quat, z_approach=0.1)
# close_gripper()
# z_axis = vtf.SO3(wxyz=microwave_quat).as_matrix()[:3, 2]
# goto_pose(microwave_pos + z_axis * -0.05, microwave_quat)

# goto_pose(microwave_pos + np.array([0.02, 0.02, 0.0]), microwave_quat)

microwave_pos, _ = get_object_pose('microwave door handle')
import viser.transforms as vtf
microwave_pos, _ = get_object_pose('microwave door handle')
import viser.transforms as vtf
microwave_quat = vtf.SO3(wxyz=[0, 1, 0, 0]).wxyz
goto_pose(microwave_pos, microwave_quat, z_approach=0.1)
goto_pose(microwave_pos + np.array([0.0, 0.1, 0.0]), microwave_quat)
"""


# ---------------------------- High-level Env -----------------------------
class FrankaLiberoOpenMicrowaveCodeEnv(CodeExecutionEnvBase):
    """High-level code environment for Franka Libero open microwave using SimpleExecutor."""

    prompt = PROMPT
    oracle_code = ORACLE_CODE

    def compute_reward(self) -> float:
        # NOTE: I think the reward computation needs to be handled here. The low level environment should only deal with control
        return self.low_level_env.compute_reward()


__all__ = ["FrankaLiberoOpenMicrowaveCodeEnv"]
