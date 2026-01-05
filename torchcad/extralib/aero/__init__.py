import importlib.util as _importlib_util

if _importlib_util.find_spec("neuralfoil") is None:
    raise ImportError(
        "torchcad.extralib.aero requires the [aero] optional extras. "
        "Install with: pip install torchcad[aero]"
    )

from .assembly import AssemblyResult as AssemblyResult
from .assembly import StabilityResult as StabilityResult
from .assembly import assemble_surfaces as assemble_surfaces
from .assembly import collect_wing_shapes as collect_wing_shapes
from .assembly import solve_assembly_lifting_line as solve_assembly_lifting_line
from .assembly import (
    solve_assembly_nonlinear_lifting_line as solve_assembly_nonlinear_lifting_line,
)
from .assembly import solve_assembly_vlm as solve_assembly_vlm
from .assembly import stability_derivatives as stability_derivatives
from .atmosphere import dynamic_viscosity as dynamic_viscosity
from .atmosphere import flight_conditions as flight_conditions
from .atmosphere import isa as isa
from .atmosphere import speed_of_sound as speed_of_sound
from .cst import cst_airfoil_2d as cst_airfoil_2d
from .lifting_line import LiftingLineResult as LiftingLineResult
from .lifting_line import solve_wing_lifting_line as solve_wing_lifting_line
from .lifting_line import (
    solve_wing_nonlinear_lifting_line as solve_wing_nonlinear_lifting_line,
)
from .neuralfoil import NeuralFoil as NeuralFoil
from .neuralfoil import predict_aero as predict_aero
from .vlm import VLMResult as VLMResult
from .vlm import solve_wing_vlm as solve_wing_vlm
from .wing import camber_grid as camber_grid
from .wing import cst_wing as cst_wing
from .wing import trapezoidal_cst_wing as trapezoidal_cst_wing
