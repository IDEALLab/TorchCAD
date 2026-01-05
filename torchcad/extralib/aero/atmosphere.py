"""Simplified torch-native ISA atmosphere. NOT a faithful aerosandbox port.

Diverges from aerosandbox.atmosphere.Atmosphere: module-level functions vs class
API, troposphere-only (≤ 11 km), missing density_altitude / kinematic_viscosity /
mean_free_path / knudsen. Sutherland constants are numerically equivalent but in
a different reference form.

For full-altitude ISA or COESA fit, use aerosandbox.atmosphere directly.
"""

import torch
from torch import Tensor

# ISA sea-level constants
T0 = 288.15  # K
P0 = 101325.0  # Pa
RHO0 = 1.225  # kg/m³
LAPSE = 0.0065  # K/m (temperature lapse rate)
R = 287.058  # J/(kg·K) specific gas constant for dry air
GAMMA = 1.4  # ratio of specific heats
G = 9.80665  # m/s²
MU_REF = 1.716e-5  # Pa·s (Sutherland reference viscosity)
T_REF = 273.15  # K (Sutherland reference temperature)
S_SUTH = 110.4  # K (Sutherland constant)


def isa(alt: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """ISA temperature, pressure, density at altitude.

    Args:
        alt: [B] or scalar altitude in meters (troposphere, ≤ 11 km)

    Returns:
        (T, p, rho) — temperature [K], pressure [Pa], density [kg/m³]
    """
    T = T0 - LAPSE * alt
    p = P0 * (T / T0) ** (G / (LAPSE * R))
    rho = p / (R * T)
    return T, p, rho


def speed_of_sound(T: Tensor) -> Tensor:
    """Speed of sound from temperature.

    Args:
        T: [B] temperature in Kelvin

    Returns:
        [B] speed of sound in m/s
    """
    return torch.sqrt(torch.tensor(GAMMA * R, dtype=T.dtype, device=T.device) * T)


def dynamic_viscosity(T: Tensor) -> Tensor:
    """Dynamic viscosity via Sutherland's law.

    Args:
        T: [B] temperature in Kelvin

    Returns:
        [B] dynamic viscosity in Pa·s
    """
    return MU_REF * (T / T_REF) ** 1.5 * (T_REF + S_SUTH) / (T + S_SUTH)


def flight_conditions(
    V: Tensor,
    alt: Tensor,
    chord: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Compute Ma, Re from velocity, altitude, chord length.

    Args:
        V: [B] airspeed in m/s
        alt: [B] altitude in meters
        chord: [B] chord length in meters

    Returns:
        (Ma, Re, rho, a) — Mach number, Reynolds number, density, speed of sound
    """
    T, _p, rho = isa(alt)
    a = speed_of_sound(T)
    mu = dynamic_viscosity(T)
    Ma = V / a
    Re = rho * V * chord / mu
    return Ma, Re, rho, a
