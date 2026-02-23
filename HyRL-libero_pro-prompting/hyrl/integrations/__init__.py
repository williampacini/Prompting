from .base_api import list_apis, register_api
from .franka_control_api import FrankaControlApi
from .franka_control_api_reduced import FrankaControlApiReduced
from .franka_control_api_reduced_exampleless import FrankaControlApiReducedExampleless
from .franka_control_api_reduced_sam3 import FrankaControlApiReducedSam3
from .franka_control_api_reduced_skill_library import FrankaControlApiReducedSkillLibrary

from .franka_control_api_reduced_sam3_exampleless import FrankaControlApiReducedSam3Exampleless
from .franka_control_nut_assembly_privileged_api import FrankaControlNutAssemblyPrivilegedApi
from .franka_control_nut_assembly_visual_api import FrankaControlNutAssemblyVisualApi
from .franka_control_privileged_api import FrankaControlPrivilegedApi
from .franka_control_spill_wipe_api import FrankaControlSpillWipeApi
from .franka_control_spill_wipe_privileged_api import FrankaControlSpillWipePrivilegedApi
from .franka_handover_privileged_api import FrankaHandoverPrivilegedApi
from .franka_handover_api import FrankaHandoverApi
from .franka_handover_api_reduced import FrankaHandoverApiReduced
from .franka_handover_api_reduced_exampleless import FrankaHandoverApiReducedExampleless
from .franka_two_arm_lift_api import FrankaTwoArmLiftApi
from .franka_two_arm_lift_privileged_api import FrankaTwoArmLiftPrivilegedApi
#### Libero APIs ####
from .franka_libero_api import FrankaLiberoApi
from .franka_libero_api_hillclimb import FrankaLiberoHillClimbApi   
from .franka_libero_privileged_api import FrankaLiberoPrivilegedApi
from .franka_libero_api_reduced import FrankaLiberoApiReduced
# from .franka_libero_api_reduced_multiview import FrankaLiberoApiReducedMultiview
from .franka_libero_api_reduced_skill_library import FrankaLiberoApiReducedSkillLibrary

register_api("FrankaControlPrivilegedApi", FrankaControlPrivilegedApi)
register_api("FrankaControlApi", lambda env: FrankaControlApi(env, use_sam3=True))
register_api("FrankaControlApiReduced", FrankaControlApiReducedSam3)
register_api(
    "FrankaControlApiReducedBimanual", lambda env: FrankaControlApiReducedSam3(env, bimanual=True)
)
register_api(
    "FrankaControlApiReducedExamplelessBimanual", lambda env: FrankaControlApiReducedSam3Exampleless(env, bimanual=True)
)
register_api(
    "FrankaControlApiReducedBimanualHandover", lambda env: FrankaControlApiReducedSam3(env, bimanual=True, is_handover=True)
)
register_api(
    "FrankaControlApiReducedExamplelessBimanualHandover", lambda env: FrankaControlApiReducedSam3Exampleless(env, bimanual=True, is_handover=True)
)
register_api(
    "FrankaControlApiReducedSpillWipe",
    lambda env: FrankaControlApiReducedSam3(env, tcp_offset=[0.0, 0.0, -0.0158]),
)
register_api("FrankaControlApiReducedExampleless", FrankaControlApiReducedExampleless)

register_api("FrankaControlApiReducedSkillLibrary", FrankaControlApiReducedSkillLibrary)
register_api(
    "FrankaControlApiReducedSkillLibraryBimanual",
    lambda env: FrankaControlApiReducedSkillLibrary(env, bimanual=True),
)
register_api(
    "FrankaControlApiReducedSkillLibrarySpillWipe",
    lambda env: FrankaControlApiReducedSkillLibrary(env, tcp_offset=[0.0, 0.0, -0.0158]),
)
register_api(
    "FrankaControlApiReducedSkillLibraryBimanualHandover",
    lambda env: FrankaControlApiReducedSkillLibrary(env, bimanual=True, is_handover=True)
)

register_api(
    "FrankaControlSpillWipeApi",
    lambda env: FrankaControlSpillWipeApi(env, tcp_offset=[0.0, 0.0, -0.0158], use_sam3=True),
)
register_api(
    "FrankaControlSpillWipeApiReduced",
    lambda env: FrankaControlApiReducedSam3(
        env, tcp_offset=[0.0, 0.0, -0.0158], is_spill_wipe=True
    ),
)
register_api(
    "FrankaControlSpillWipePrivilegedApi",
    lambda env: FrankaControlSpillWipePrivilegedApi(env, tcp_offset=[0.0, 0.0, -0.0158]),
)
register_api(
    "FrankaControlSpillWipeApiReducedExampleless",
    lambda env: FrankaControlApiReducedExampleless(
        env, tcp_offset=[0.0, 0.0, -0.0158], is_spill_wipe=True
    ),
)

# For spill wipe environment, we use a custom tcp offset of -0.0158m since panda end effector has been modified by robosuite to have the sponge attachement

register_api("FrankaHandoverPrivilegedApi", FrankaHandoverPrivilegedApi)
register_api("FrankaHandoverApi", FrankaHandoverApi)
register_api("FrankaHandoverApiReduced", FrankaHandoverApiReduced)
register_api("FrankaHandoverApiReducedExampleless", FrankaHandoverApiReducedExampleless)

register_api("FrankaTwoArmLiftApi", FrankaTwoArmLiftApi)
register_api("FrankaTwoArmLiftPrivilegedApi", FrankaTwoArmLiftPrivilegedApi)
register_api("FrankaControlNutAssemblyPrivilegedApi", FrankaControlNutAssemblyPrivilegedApi)
register_api("FrankaControlNutAssemblyVisualApi", FrankaControlNutAssemblyVisualApi)
register_api(
    "FrankaControlNutAssemblyApiReduced",
    lambda env: FrankaControlApiReducedSam3(env, is_peg_assembly=True),
)
register_api(
    "FrankaControlNutAssemblyApiReducedExampleless",
    lambda env: FrankaControlApiReducedExampleless(env, is_peg_assembly=True),
)
# Register multi-turn variant with multi_turn=True
register_api(
    "FrankaControlMultiPrivilegedApi",
    lambda env: FrankaControlPrivilegedApi(env, multi_turn=True),
)

from .r1pro_control_api import R1ProControlApi
register_api("R1ProControlApi", lambda env: R1ProControlApi(env, use_sam3=True))
register_api("FrankaLiberoPrivilegedApi", FrankaLiberoPrivilegedApi)
register_api("FrankaLiberoApi", lambda env: FrankaLiberoApi(env, use_sam3=True))
register_api("FrankaLiberoHillClimbApi", lambda env: FrankaLiberoHillClimbApi(env, use_sam3=True))
register_api("FrankaLiberoApiReduced", FrankaLiberoApiReduced)
register_api("FrankaLiberoApiReducedSkillLibrary", FrankaLiberoApiReducedSkillLibrary)
