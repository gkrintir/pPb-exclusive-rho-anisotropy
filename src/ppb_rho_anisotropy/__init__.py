"""
First-principles QCD+QED predictions and relativistic fiducial-acceptance
calculations for exclusive rho0 -> pi+ pi- photoproduction in ultra-peripheral
proton-nucleus and heavy-ion collisions.
"""

__version__ = "0.1.0"

from .theory import evaluate_collision_system, run_theory_predictions
from .star_pau_benchmark import run_star_pau_benchmark
from .kinematics import analytical_cos_dphi_max, generate_events, run_kinematic_study

__all__ = [
    "__version__",
    "analytical_cos_dphi_max",
    "evaluate_collision_system",
    "generate_events",
    "run_kinematic_study",
    "run_star_pau_benchmark",
    "run_theory_predictions",
]
