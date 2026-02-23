# import all environments here to register them!
from .base_env import list_envs, register_env

# NOTE: Can only have one of Robosuite or LIBERO installed at a time!
# Using Robosuite run: uv sync --extra robosuite
try:
    from .franka_robosuite_cube_lift_low_level import FrankaRobosuiteCubeLiftLowLevel
    from .franka_robosuite_cubes_low_level import FrankaRobosuiteCubesLowLevel
    from .franka_robosuite_cubes_restack_low_level import FrankaRobosuiteCubesRestackLowLevel
    from .franka_robosuite_spill_wipe_low_level import FrankaRobosuiteSpillWipeLowLevel
    from .two_arm_handover_robosuite import RobosuiteHandoverEnv
    from .two_arm_lift_robosuite import RobosuiteTwoArmLiftEnv

    register_env("franka_robosuite_cube_lift_low_level", FrankaRobosuiteCubeLiftLowLevel)
    register_env("franka_robosuite_cubes_low_level", FrankaRobosuiteCubesLowLevel)
    register_env("franka_robosuite_cubes_restack_low_level", FrankaRobosuiteCubesRestackLowLevel)

    register_env("franka_robosuite_spill_wipe_low_level", FrankaRobosuiteSpillWipeLowLevel)

    from .franka_robosuite_nut_assembly import FrankaRobosuiteNutAssembly

    register_env("franka_robosuite_nut_assembly_low_level", FrankaRobosuiteNutAssembly)

    from .franka_robosuite_nut_assembly import FrankaRobosuiteNutAssemblyVisual

    register_env("franka_robosuite_nut_assembly_low_level_visual", FrankaRobosuiteNutAssemblyVisual)

    register_env("two_arm_handover_robosuite", RobosuiteHandoverEnv)
    register_env("two_arm_lift_robosuite", RobosuiteTwoArmLiftEnv)
except Exception:
    print("Robosuite not installed!")

# NOTE: Can only have one of LIBERO or Robosuite installed at a time!
# Using LIBERO run: uv sync --extra libero --extra contactgraspnet
try:
    from .libero_low_level import FrankaLiberoOpenMicrowave, FrankaLiberoPickPlace, FrankaLiberoPickAlphabetSoup

    register_env("franka_libero_pick_place_low_level", FrankaLiberoPickPlace)
    register_env("franka_libero_open_microwave_low_level", FrankaLiberoOpenMicrowave)
    register_env("franka_libero_pick_alphabet_soup_low_level", FrankaLiberoPickAlphabetSoup)
except Exception as e:
    print(e)
    print("LIBERO not installed!")

try:
    from .r1pro_b1k_low_level import R1ProBehaviourLowLevel
    register_env("r1pro_b1k_low_level", R1ProBehaviourLowLevel)
except Exception:
    print("R1Pro not installed!")
