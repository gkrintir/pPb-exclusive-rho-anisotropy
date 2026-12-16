"""
First-principles QCD+QED spin-density predictions and relativistic 4-vector
fiducial-acceptance calculations for exclusive rho0 -> pi+ pi- photoproduction
in ultra-peripheral proton-nucleus and heavy-ion collisions.
"""

__version__ = "0.2.0"

from .kinematics import (
    analytical_cos_dphi_max,
    collinear_pt_threshold,
    generate_events,
    relativistic_d_max,
    run_kinematic_study,
    soding_breit_wigner_amplitude,
)
from .star_pau_benchmark import run_star_pau_benchmark
from .theory import (
    compute_kinematic_x,
    evaluate_collision_system,
    evaluate_zeus_hera_sdme_benchmark,
    run_theory_predictions,
)

__all__ = [
    "__version__",
    "analytical_cos_dphi_max",
    "collinear_pt_threshold",
    "compute_kinematic_x",
    "evaluate_collision_system",
    "evaluate_zeus_hera_sdme_benchmark",
    "generate_events",
    "relativistic_d_max",
    "run_kinematic_study",
    "run_star_pau_benchmark",
    "run_theory_predictions",
    "soding_breit_wigner_amplitude",
]
