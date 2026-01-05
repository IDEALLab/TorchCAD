"""Scratch: PAL differentiable design loop on the CST wing (NOT committed).

Maximizes L/D of the trapezoidal_cst_wing subject to a lift equality L = W
(W = MASS_KG * g) using PAL (the algorithm from ~/Code/pal, method/loggap +
projection/projector), specialized to a single wing: B = 1, one equality
constraint K = 1.

PAL per step (see pal/method/loggap/solver.py):
    y         = physical design vector (44 dims; see _COLS below)
    obj, c    = forward(y) -> -L/D and the live lift residual c_pre = (L-W)/W
    y_tilde   = clamp_box(y - J^T (J J^T + lam)^-1 c)      # LM Gauss-Newton
                lam = max(delta * ||c||^2, 1e-6)            #  projection
    loss      = obj + w * |c_pre| + w_disp * ||y_tilde - y||
    backward; optimizer.step()
    w, w_disp <- log-gap update from the POST-projection residual c_post
                 (pal/method/loggap/loss.py; symmetric [-md, +md] clamp per the
                 rebuttal fix, 1e-6 weight floor)

Box caps (chord <= 0.5 m, span <= 3 m, alpha <= 2 deg, TE > 0) stay on a sigmoid
reparam of the raw leaves; PAL handles only the lift equality. The reported wing
is the PROJECTED (feasible) design, matching PAL inference.

Run:  python tests/design_loop.py
"""

import os
import sys
import time
from typing import cast

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib.pyplot as plt
import torch

from torchcad import CADProgram
from torchcad.extralib.aero import (
    camber_grid,
    cst_airfoil_2d,
    solve_wing_lifting_line,
    solve_wing_vlm,
    trapezoidal_cst_wing,
)
from torchcad.extralib.aero.wing import WingShape

F64 = torch.float64
DEVICE = "cpu"
YAML = "examples/aero/yaml/trapezoidal_cst_wing.yaml"

# Operating point + optimizer settings.
VELOCITY = 25.0  # m/s
N_SPAN = 20
N_STEPS = 1000
PRINT_EVERY = 10

# Lift target: L = W = MASS_KG * g.
MASS_KG = 5.0
G = 9.81
W = MASS_KG * G  # N

# Box caps:  theta = lo + (hi - lo) * sigmoid(raw).
CHORD_LO, CHORD_HI = 0.2, 0.5  # m
SPAN_LO, SPAN_HI = 0.5, 3.0  # m
ALPHA_LO, ALPHA_HI = -2.0, 2.0  # deg
TE_LO, TE_HI = 1e-3, 0.05  # y/c

# PAL knobs (pal/method/loggap defaults).
TAU = 1e-3  # lift-residual feasibility tolerance (|c| = |L-W|/W)
DISP_TOL = 1e-4  # displacement tolerance ||y_tilde - y||
RATE = 1e-2  # log-gap weight rate
MAX_DECADES = 1.0  # symmetric per-step log-gap clamp
PROJ_DELTA = 1e-3  # LM Yamashita-Fukushima coefficient
LAMBDA_MIN = 1e-6  # LM damping floor (_LM_LAMBDA_MIN)
FINAL_PROJ_ITERS = 40
PROJ_TOL = 1e-6


def _logit_init(value: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """raw such that lo + (hi - lo) * sigmoid(raw) == value (clamped inside)."""
    frac = ((value - lo) / (hi - lo)).clamp(1e-4, 1.0 - 1e-4)
    return torch.log(frac / (1.0 - frac))


def _squash(raw: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return lo + (hi - lo) * torch.sigmoid(raw)


def _leaf(value, requires_grad=True) -> torch.Tensor:
    return (
        value.to(device=DEVICE, dtype=F64)
        .detach()
        .clone()
        .requires_grad_(requires_grad)
    )


def _scalar(value: float) -> torch.Tensor:
    return torch.tensor([[value]], device=DEVICE, dtype=F64, requires_grad=True)


def _f(t) -> float:
    return float(t.detach()) if torch.is_tensor(t) else float(t)


class MetricLogGap:
    """Log-gap multiplier (verbatim port of pal/method/loggap/loss.py).

    Linear w * residual loss; w updated from a detached residual via the
    log-space gap rule with a symmetric per-step decade clamp (the rebuttal
    fix) and a 1e-6 absolute floor.
    """

    W_FLOOR = 1e-6

    def __init__(self, n_metrics, tau, rate=1e-2, max_decades=1.0, monotone=False):
        self.tau = tau
        self.rate = rate
        self.max_decades = max_decades
        self.monotone = monotone
        self.weights = torch.full((n_metrics,), self.W_FLOOR, device=DEVICE, dtype=F64)

    def compute_loss(self, residuals: torch.Tensor) -> torch.Tensor:
        return (self.weights.detach().unsqueeze(0) * residuals).sum(dim=1)

    def update(self, residuals: torch.Tensor) -> None:
        with torch.no_grad():
            c_mean = residuals.mean(dim=0)
            gap = torch.log10(c_mean.clamp(min=1e-30) / self.tau).clamp(
                min=-self.max_decades, max=self.max_decades
            )
            if self.monotone:
                gap = gap.clamp(min=0.0)
            self.weights = (self.weights + self.rate * gap).clamp(min=self.W_FLOOR)


# --------------------------------------------------------------------------- #
# Design vector layout (44 dims)                                              #
# --------------------------------------------------------------------------- #
# 0 root_chord | 1 tip_chord | 2 span | 3 alpha | 4 twist_root | 5 twist_tip
# 6 sweep | 7 dihedral | 8 te_root | 9 te_tip
# 10:18 root_up | 18:26 root_lo | 26 root_le | 27:35 tip_up | 35:43 tip_lo | 43 tip_le
D = 44
ZEROS2 = torch.zeros(1, 2, device=DEVICE, dtype=F64)

_NEG, _POS = -1e30, 1e30
BOX_LO = torch.tensor(
    [
        [CHORD_LO, CHORD_LO, SPAN_LO, ALPHA_LO, _NEG, _NEG, _NEG, _NEG, TE_LO, TE_LO]
        + [_NEG] * 34
    ],
    device=DEVICE,
    dtype=F64,
)
BOX_HI = torch.tensor(
    [
        [CHORD_HI, CHORD_HI, SPAN_HI, ALPHA_HI, _POS, _POS, _POS, _POS, TE_HI, TE_HI]
        + [_POS] * 34
    ],
    device=DEVICE,
    dtype=F64,
)


def _clamp_box(p: torch.Tensor) -> torch.Tensor:
    return torch.maximum(torch.minimum(p, BOX_HI), BOX_LO)


# --------------------------------------------------------------------------- #
# Initial design from the YAML                                                 #
# --------------------------------------------------------------------------- #
prog = CADProgram.load_from_yaml(YAML, device=DEVICE)
shp = cast(WingShape, prog.get_shape("wing"))
wp = shp.wing_params
cfg = prog.config["shapes"]["wing"]

root_up = _leaf(wp["upper_root"])
root_lo = _leaf(wp["lower_root"])
root_le = _leaf(wp["le_root"])
tip_up = _leaf(wp["upper_tip"])
tip_lo = _leaf(wp["lower_tip"])
tip_le = _leaf(wp["le_tip"])
twist_root_t = _scalar(float(cfg.get("twist_root_deg", 0.0)))
twist_tip_t = _scalar(float(cfg.get("twist_tip_deg", 0.0)))
sweep_t = _scalar(float(cfg.get("sweep_c4_deg", 0.0)))
dihedral_t = _scalar(float(cfg.get("dihedral_deg", 0.0)))
raw_root_chord = _leaf(
    _logit_init(torch.tensor([[float(cfg["root_chord"])]]), CHORD_LO, CHORD_HI)
)
raw_tip_chord = _leaf(
    _logit_init(torch.tensor([[float(cfg["tip_chord"])]]), CHORD_LO, CHORD_HI)
)
raw_span = _leaf(_logit_init(torch.tensor([[float(cfg["span"])]]), SPAN_LO, SPAN_HI))
raw_alpha = _leaf(_logit_init(torch.tensor([[1.0]]), ALPHA_LO, ALPHA_HI))
raw_te_root = _leaf(_logit_init(wp["te_root"].to(F64), TE_LO, TE_HI))
raw_te_tip = _leaf(_logit_init(wp["te_tip"].to(F64), TE_LO, TE_HI))

LEAVES = [
    root_up,
    root_lo,
    root_le,
    tip_up,
    tip_lo,
    tip_le,
    twist_root_t,
    twist_tip_t,
    sweep_t,
    dihedral_t,
    raw_root_chord,
    raw_tip_chord,
    raw_span,
    raw_alpha,
    raw_te_root,
    raw_te_tip,
]


def assemble_p() -> torch.Tensor:
    """Physical design vector [1, D] from the raw leaves (box dims squashed)."""
    return torch.cat(
        [
            _squash(raw_root_chord, CHORD_LO, CHORD_HI),
            _squash(raw_tip_chord, CHORD_LO, CHORD_HI),
            _squash(raw_span, SPAN_LO, SPAN_HI),
            _squash(raw_alpha, ALPHA_LO, ALPHA_HI),
            twist_root_t,
            twist_tip_t,
            sweep_t,
            dihedral_t,
            _squash(raw_te_root, TE_LO, TE_HI),
            _squash(raw_te_tip, TE_LO, TE_HI),
            root_up,
            root_lo,
            root_le,
            tip_up,
            tip_lo,
            tip_le,
        ],
        dim=1,
    )


def forward(p: torch.Tensor):
    """Physical vector -> (-L/D [1], lift_N [1], result, wing)."""
    root_af = cst_airfoil_2d(
        upper_weights=p[:, 10:18],
        lower_weights=p[:, 18:26],
        leading_edge_weight=p[:, 26:27],
        te_thickness=p[:, 8:9],
        center=ZEROS2,
        plane="xz",
    )
    tip_af = cst_airfoil_2d(
        upper_weights=p[:, 27:35],
        lower_weights=p[:, 35:43],
        leading_edge_weight=p[:, 43:44],
        te_thickness=p[:, 9:10],
        center=ZEROS2,
        plane="xz",
    )
    wing = trapezoidal_cst_wing(
        root_af,
        tip_af,
        root_chord=p[:, 0:1],
        tip_chord=p[:, 1:2],
        span=p[:, 2:3],
        sweep_c4_deg=p[:, 6:7],
        dihedral_deg=p[:, 7:8],
        twist_root_deg=p[:, 4:5],
        twist_tip_deg=p[:, 5:6],
    )
    res = solve_wing_lifting_line(
        wing,
        velocity=VELOCITY,
        alpha_deg=p[:, 3].reshape(1),
        n_span=N_SPAN,
    )
    obj = -(res.outputs["CL"][0] / res.outputs["CD"][0])  # -L/D, [1]
    lift = res.outputs["L"][0]  # dimensional N, [1]
    return obj.reshape(1), lift.reshape(1), res, wing


def project_step(p: torch.Tensor, c_pre: torch.Tensor):
    """One LM Gauss-Newton step toward c=0 (K=1, eq, no prescale).

    Returns (y_tilde detached, c_post detached [1], displacement_live [1, D]).
    Mirrors Projector._project_step_inner_lm_k + Projector.step.
    """
    J = (
        torch.autograd.grad(c_pre.sum(), p, retain_graph=True, create_graph=False)[0]
        .detach()
        .view(1, D)
    )  # dc/dp, detached
    c_det = c_pre.detach()  # [1]
    bbt = (J * J).sum(dim=1)  # ||J||^2, [1]
    lam = (PROJ_DELTA * c_det.pow(2)).clamp(min=LAMBDA_MIN)
    denom = bbt + lam  # [1]

    # Detached projection -> post-projection residual for the multiplier.
    p_tilde = _clamp_box(p.detach() - J * (c_det / denom).unsqueeze(-1))
    with torch.no_grad():
        c_post = (forward(p_tilde)[1] - W) / W  # [1]

    # Live displacement proxy: detached J/denom, live c_pre -> grad to leaves.
    disp_raw = J * (c_pre / denom.detach()).unsqueeze(-1)  # [1, D], live
    p_tilde_live = _clamp_box(p - disp_raw)
    disp_live = p_tilde_live - p  # [1, D]
    return p_tilde, c_post, disp_live


lg = MetricLogGap(1, TAU, rate=RATE, max_decades=MAX_DECADES)
lg_disp = MetricLogGap(1, DISP_TOL, rate=RATE, max_decades=MAX_DECADES)

opt = torch.optim.Adam(
    [
        {"params": [root_up, root_lo, root_le, tip_up, tip_lo, tip_le], "lr": 1.5e-3},
        {"params": [twist_root_t, twist_tip_t, sweep_t, dihedral_t], "lr": 0.08},
        {
            "params": [
                raw_root_chord,
                raw_tip_chord,
                raw_span,
                raw_alpha,
                raw_te_root,
                raw_te_tip,
            ],
            "lr": 0.05,
        },
    ]
)


print(f"PAL L/D-max | V={VELOCITY} m/s | n_span={N_SPAN} | {N_STEPS} steps")
print(f"lift target W = {MASS_KG} kg * g = {W:.2f} N | tau={TAU} (|L-W|/W)")
print(f"caps: chord<= {CHORD_HI} m, span<= {SPAN_HI} m, alpha<= {ALPHA_HI} deg\n")
print("columns: L/D at pre-projection design; |c| = |L-W|/W; w,w_d = PAL weights\n")

# Baseline. obj_scale (PAL solver knob: obj_term = obj.mean() / obj_scale)
# normalizes the objective to O(1) so the ramping multiplier can actually
# enforce the lift constraint rather than be swamped by raw L/D.
with torch.no_grad():
    p0 = assemble_p()
    obj0, lift0, _, _ = forward(p0)
ld0 = -float(obj0)
OBJ_SCALE = ld0
print(
    f"initial: L/D={ld0:.3f}  lift={float(lift0):.2f}N  "
    f"|c|={abs(float(lift0) - W) / W:.2e}  (obj_scale={OBJ_SCALE:.2f})\n"
)

ld_history: list[float] = []
c_history: list[float] = []
t0 = time.time()
for step in range(N_STEPS):
    opt.zero_grad()
    p = assemble_p()
    obj, lift, res, _ = forward(p)
    c_pre = (lift - W) / W  # [1] live
    ld_history.append(-_f(obj))
    c_history.append(_f(c_pre.abs()))
    p_tilde, c_post, disp_live = project_step(p, c_pre)
    disp_mag = disp_live.pow(2).sum(dim=1).add(1e-12).sqrt()  # [1]

    residual_loss = lg.compute_loss(c_pre.abs().view(1, 1))  # [1]
    disp_loss = lg_disp.compute_loss(disp_mag.view(1, 1))  # [1]
    loss = obj.mean() / OBJ_SCALE + residual_loss.mean() + disp_loss.mean()
    if not torch.isfinite(loss):
        print(f"step {step:3d}: non-finite loss, stopping")
        break
    loss.backward()
    opt.step()

    lg.update(c_post.abs().view(1, 1))
    lg_disp.update(disp_mag.detach().view(1, 1))

    if step % PRINT_EVERY == 0 or step == N_STEPS - 1:
        print(
            f"step {step:3d} | L/D={-_f(obj):7.3f} | |c_pre|={_f(c_pre.abs()):.2e} "
            f"|c_post|={_f(c_post.abs()):.2e} w={_f(lg.weights[0]):6.3f} "
            f"w_d={_f(lg_disp.weights[0]):6.3f} |disp|={_f(disp_mag):.2e} | "
            f"lift={_f(lift):6.2f}N a={_f(p[:, 3]):5.2f} "
            f"ch r/t={_f(p[:, 0]):.3f}/{_f(p[:, 1]):.3f} span={_f(p[:, 2]):.3f}"
        )

print(f"\noptimized in {time.time() - t0:.1f}s")

# --------------------------------------------------------------------------- #
# Final feasibility projection (PAL inference) -> report + render              #
# --------------------------------------------------------------------------- #
p_cur = assemble_p().detach()
for it in range(FINAL_PROJ_ITERS):
    p_req = p_cur.detach().requires_grad_(True)
    with torch.enable_grad():
        lift = forward(p_req)[1]
        c = (lift - W) / W
    if float(c.abs()) < PROJ_TOL:
        break
    J = torch.autograd.grad(c.sum(), p_req)[0].detach().view(1, D)
    bbt = (J * J).sum(dim=1)
    lam = (PROJ_DELTA * c.detach().pow(2)).clamp(min=LAMBDA_MIN)
    p_cur = _clamp_box(p_cur - J * (c.detach() / (bbt + lam)).unsqueeze(-1))

with torch.no_grad():
    obj_f, lift_f, res_f, wing_f = forward(p_cur)

print(f"\nfinal feasible design (projected, {it} proj iters):")
print(
    f"  L/D       {-float(obj_f):.3f}   (was {ld0:.3f}, "
    f"{100 * (-float(obj_f) / ld0 - 1):+.1f}%)"
)
print(
    f"  lift      {float(lift_f):.3f} N   target {W:.3f} N   "
    f"|c|={abs(float(lift_f) - W) / W:.2e}"
)
print(
    f"  CL / CD   {res_f.CL:.3f} / {res_f.CD:.4f}   "
    f"(CDi={res_f.CDi:.4f} CDp={res_f.CDp:.4f})"
)
print(f"  alpha     {float(p_cur[:, 3]):.3f} deg")
print(f"  chord r/t {float(p_cur[:, 0]):.3f} / {float(p_cur[:, 1]):.3f} m")
print(f"  span      {float(p_cur[:, 2]):.3f} m")
print(f"  twist r/t {float(p_cur[:, 4]):.2f} / {float(p_cur[:, 5]):.2f} deg")
print(
    f"  sweep     {float(p_cur[:, 6]):.2f} deg   dihedral {float(p_cur[:, 7]):.2f} deg"
)

# L/D-per-step curve with the lift-feasibility residual on a twin log axis.
fig, ax = plt.subplots(figsize=(7.5, 4.2))
steps = range(len(ld_history))
ax.plot(steps, ld_history, color="#1f77b4", lw=1.8, label="L/D (pre-projection)")
ax.axhline(
    -float(obj_f),
    color="#1f77b4",
    ls=":",
    lw=1.0,
    label=f"final feasible L/D = {-float(obj_f):.1f}",
)
ax.set_xlabel("optimizer step")
ax.set_ylabel("L/D", color="#1f77b4")
ax.tick_params(axis="y", labelcolor="#1f77b4")
ax2 = ax.twinx()
ax2.semilogy(
    steps, c_history, color="#d62728", alpha=0.55, lw=1.2, label="|c| = |L-W|/W"
)
ax2.axhline(TAU, color="grey", ls="--", lw=0.8, label=f"tau = {TAU:g}")
ax2.set_ylabel("lift residual |c|", color="#d62728")
ax2.tick_params(axis="y", labelcolor="#d62728")
ax.set_title(f"PAL design loop (target {MASS_KG} kg, V={VELOCITY} m/s)")
lines = ax.get_lines() + ax2.get_lines()
ax.legend(
    lines,
    [cast(str, ln.get_label()) for ln in lines],
    loc="upper center",
    bbox_to_anchor=(0.5, -0.16),
    ncol=2,
    fontsize=8,
)
fig.subplots_adjust(left=0.09, right=0.91, top=0.92, bottom=0.28)
plt.show()

grid = camber_grid(wing_f, n_span=N_SPAN, n_chord=1).detach()[0]
gx, gy, gz = -grid[..., 0], grid[..., 1], grid[..., 2]
pad = 0.6 * float(max(p_cur[:, 0], p_cur[:, 1]))
xyz_min = (float(gx.min()) - pad, float(gy.min()) - 0.1, float(gz.min()) - pad)
xyz_max = (float(gx.max()) + pad, float(gy.max()) + 0.1, float(gz.max()) + pad)

# Final VLM solve on the optimized wing — cross-check + flow tracers overlay.
alpha_f = float(p_cur[:, 3])
print("\nfinal VLM solve (cross-check + flow tracers)...")
with torch.no_grad():
    vlm_f = solve_wing_vlm(
        wing_f,
        velocity=VELOCITY,
        alpha_deg=alpha_f,
        n_span=N_SPAN,
        n_chord=12,
    )
print(f"  VLM (inviscid):  CL={vlm_f.CL:.3f}  CDi={vlm_f.CD:.5f}")
print(f"  LL  (viscous):   CL={res_f.CL:.3f}  CD ={res_f.CD:.5f}")

print("\nmeshing optimized wing for render...")
mesh = wing_f.get_mesh(xyz_min, xyz_max, resolution=128, mesher="sparse-dmc")
# VLM delta-Cp panels + flow tracers (streamlines on by default), overlaid with
# the lifting-line span loading, on the translucent optimized-wing mesh.
prog.visualize(mesh, origin=True, show_bounds=False, vlm=vlm_f, ll=res_f)
