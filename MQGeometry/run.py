"""mqgeometry-run: one wind-driven multi-layer QG run from a JSON config (the ``mqgeometry-run/1`` contract).

    mqgeometry-run --config config.json [--resume]
    mqgeometry-run --check --config config.json --report check.json [--max-wall-s N]

The config (``MQGeometry/schema/mqgeometry-run-1.schema.json``) describes a flat-bottomed basin drawn as one
polygon, the layers (thicknesses and densities), f0, beta, drag, an analytic wind profile and the run length.
Everything is written into ``output_dir``:

    progress.json         {"step", "t", "t_end", "eta_s"}, replaced atomically about once a second
    diagnostics.ndjson    one {"t", "step", "ke", "ke_top", "enstrophy", "max_speed", "cfl"} per line
    fields/<k>.vti        VTK ImageData (raw appended Float32, UInt32 headers) with ``vorticity`` (top-layer
                          relative vorticity over f0) and ``psi`` (top-layer streamfunction, m^2/s) at cell
                          centres, every n-th cell (``output.field_px``), NaN on land
    fields/index.json     {"snapshots": [{"k", "t", "path"}]}, replaced after each snapshot is complete
    checkpoint.pt         the state, replaced atomically every ``time.checkpoint_every_wall_s``
    state.npz             the final psi and q (all layers), the mask and the grid
    run.done | run.failed exit marker; run.failed holds the reason

``--resume`` continues from ``output_dir/checkpoint.pt`` if there is one (and starts afresh if not): the
diagnostics and snapshots written after the checkpoint are dropped, so the output reads as one run. A checkpoint
from a different config is refused.

``--check`` does everything a run does short of integrating: the config, the basin mask, the model (including the
capacitance matrices), a few timed steps, and the wall-time estimate against ``--max-wall-s``. It writes
``mqgeometry-run-check/1`` (``ok``, ``stage``, ``reason``, ``warnings`` and facts) to ``--report``, as a failure
in each stage before the stage runs, so a check that crashes still names its stage.
"""

import argparse
import collections
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

FORMAT = "mqgeometry-run/1"
CHECK_FORMAT = "mqgeometry-run-check/1"
CHECKPOINT_FORMAT = "mqgeometry-checkpoint/1"
SCHEMA = Path(__file__).parent / "schema" / "mqgeometry-run-1.schema.json"
TRIAL_STEPS = 10
MAX_CFL = 1.0
PROGRESS_EVERY_WALL_S = 1.0
# Keys that do not change the solution: a checkpoint written under one value resumes under another.
NOT_HASHED = ("output_dir", "compile", "device", "output")


class RunError(Exception):
    """A refusal or failure with a reason meant for the person who set up the run."""


# -- config -------------------------------------------------------------------------------------------------------

def load_config(path):
    with open(path) as f:
        cfg = json.load(f)
    validate(cfg)
    return cfg


def validate(cfg):
    """Check ``cfg`` against the schema (if jsonschema is installed) and the rules a schema cannot state."""
    try:
        import jsonschema
    except ImportError:
        jsonschema = None
    if jsonschema is not None:
        schema = json.loads(SCHEMA.read_text())
        errors = sorted(jsonschema.Draft202012Validator(schema).iter_errors(cfg), key=lambda e: list(e.path))
        if errors:
            e = errors[0]
            where = "/".join(map(str, e.path)) or "config"
            raise RunError(f"{where}: {e.message}")
    elif cfg.get("format") != FORMAT:
        raise RunError(f"format must be {FORMAT!r}")
    H, rho = cfg["layers"]["H"], cfg["layers"]["rho"]
    if len(H) != len(rho):
        raise RunError(f"layers: {len(H)} thicknesses but {len(rho)} densities")
    if any(b <= a for a, b in zip(rho, rho[1:])):
        raise RunError("layers: densities must increase strictly downward")
    if cfg["physics"]["f0"] == 0:
        raise RunError("physics.f0 must be nonzero")
    g = cfg["grid"]
    tol = 1e-6 * max(g["Lx"], g["Ly"])
    for x, y in cfg["basin"]["outer"]:
        if not (-tol <= x <= g["Lx"] + tol and -tol <= y <= g["Ly"] + tol):
            raise RunError(f"basin: the point ({x:.6g}, {y:.6g}) m is outside the box "
                           f"[0, {g['Lx']:.6g}] x [0, {g['Ly']:.6g}]")


def config_hash(cfg):
    kept = {k: v for k, v in cfg.items() if k not in NOT_HASHED}
    return hashlib.sha256(json.dumps(kept, sort_keys=True).encode()).hexdigest()


def reduced_gravities(cfg):
    """g'_1 = g (the free surface), g'_k = g (rho_k - rho_{k-1}) / rho0."""
    rho = cfg["layers"]["rho"]
    g = cfg.get("g", 9.81)
    rho0 = cfg.get("rho0", rho[0])
    return [g] + [g * (b - a) / rho0 for a, b in zip(rho, rho[1:])]


# The automatic time step is sized for the fastest current the inputs imply (``speed_estimate``).
BOUNDARY_CELLS = 2  # the narrowest a western boundary current gets on the grid (WENO's implicit dissipation)
U_FLOOR = 0.05  # m/s: no wind still leaves the initial noise and the spin-up to resolve
U_CAP = 5.0  # m/s: beyond any wind-driven current; keeps a degenerate input from asking for dt -> 0
MAX_DT_S = 86400.0


def speed_estimate(cfg):
    """The fastest current (m/s) the run should reach, from its inputs, with how it was reached.

    With beta: the Sverdrup transport, max over latitudes of |curl(tau) / rho0| * (ocean width) / |beta|, must
    return northward or southward in a western boundary current. With no explicit lateral viscosity here the
    current is as narrow as the grid allows, BOUNDARY_CELLS cells, and it is carried by the top layer, which
    the wind forces: U = transport / (H_top * BOUNDARY_CELLS * dx). On the default double gyre (3000 km,
    0.08 Pa, H_top 1000 m) that is 1.2 m/s at 256 cells; MQGeometry reached 1.09 m/s there after five years.
    Without beta there is no Sverdrup balance: the wind is balanced by bottom drag on the whole column,
    U = (tau0 / rho0) / (H_total * drag). ``time.u_ref`` overrides the estimate. Clamped to [U_FLOOR, U_CAP].
    """
    g, t, w = cfg["grid"], cfg["time"], cfg["wind"]
    dx, dy = g["Lx"] / g["nx"], g["Ly"] / g["ny"]
    H = cfg["layers"]["H"]
    beta, drag = cfg["physics"]["beta"], cfg["physics"].get("bottom_drag_s", 0.0)
    rho0 = cfg.get("rho0", cfg["layers"]["rho"][0])
    if t.get("u_ref"):
        return float(t["u_ref"]), {"rule": "time.u_ref"}
    basis = {}
    if w["profile"] == "none" or w["tau0_Pa"] == 0:
        u, basis["rule"] = 0.0, "no wind"
    elif beta:
        mask = rasterize(cfg["basin"]["outer"], g["nx"], g["ny"], g["Lx"], g["Ly"])
        curl = wind_curl(cfg, 1, g["ny"]).reshape(-1).numpy()  # curl(tau) / rho0 per row of cells (y)
        width = mask.sum(axis=0) * dx  # ocean width of each row
        transport = float(np.max(np.abs(curl) * width)) / abs(beta)
        delta = BOUNDARY_CELLS * min(dx, dy)
        u = transport / (H[0] * delta)
        basis.update(rule="Sverdrup transport in a grid-wide western boundary current",
                     transport_sv=round(transport / 1e6, 2), boundary_width_m=round(delta, 1))
    elif drag:
        u = (w["tau0_Pa"] / rho0) / (sum(H) * drag)
        basis["rule"] = "wind against bottom drag (no beta)"
    else:
        u, basis["rule"] = U_CAP, "no beta and no drag: nothing bounds the flow"
    return min(max(u, U_FLOOR), U_CAP), basis


def time_step_basis(cfg):
    """The time step and why: ``dt_s`` if given, else CFL ``time.cfl`` (0.5) for the estimated speed in both
    directions at once (the ``cfl`` diagnostic is u dt/dx + v dt/dy), capped so beta's fastest (basin-scale,
    barotropic) Rossby wave and a model day stay resolved. ``cfl_estimate`` is what the diagnostic should
    reach at the estimated speed."""
    g, t = cfg["grid"], cfg["time"]
    dx = min(g["Lx"] / g["nx"], g["Ly"] / g["ny"])
    u, basis = speed_estimate(cfg)
    basis["speed_m_s"] = round(u, 3)
    if t.get("dt_s"):
        dt, basis["limit"] = float(t["dt_s"]), "given"
    else:
        dt, basis["limit"] = t.get("cfl", 0.5) * dx / (2 * u), "advection"
        beta = abs(cfg["physics"]["beta"])
        if beta:
            omega = beta * max(g["Lx"], g["Ly"]) / (2 * math.pi)
            if 1 / omega < dt:
                dt, basis["limit"] = 1 / omega, "Rossby waves"
        if MAX_DT_S < dt:
            dt, basis["limit"] = MAX_DT_S, "one day"
    basis["dt_s"] = dt
    basis["cfl_estimate"] = round(2 * u * dt / dx, 3)
    return basis


def time_step(cfg):
    return time_step_basis(cfg)["dt_s"]


def every(interval_s, dt):
    return max(1, int(round(interval_s / dt)))


# -- basin --------------------------------------------------------------------------------------------------------

def rasterize(outer, nx, ny, Lx, Ly):
    """Cells (nx, ny) whose centres are inside the polygon (even-odd rule), as a float array of 0 and 1."""
    p = np.asarray(outer, dtype=np.float64)
    if np.allclose(p[0], p[-1]):
        p = p[:-1]
    x0, y0 = p[:, 0], p[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    dx, dy = Lx / nx, Ly / ny
    xc = (np.arange(nx) + 0.5) * dx
    mask = np.zeros((nx, ny))
    for j in range(ny):
        yc = (j + 0.5) * dy
        cross = (y0 > yc) != (y1 > yc)
        if not cross.any():
            continue
        xs = np.sort(x0[cross] + (yc - y0[cross]) * (x1[cross] - x0[cross]) / (y1[cross] - y0[cross]))
        right = len(xs) - np.searchsorted(xs, xc, side="right")  # crossings to the right of each centre
        mask[:, j] = right % 2
    return mask


def label(cells):
    """4-connected components of the True cells: (labels, sizes), labels 0 for False and 1.. for components."""
    nx, ny = cells.shape
    labels = np.zeros((nx, ny), dtype=np.int64)
    sizes = [0]
    for i0, j0 in zip(*np.nonzero(cells)):
        if labels[i0, j0]:
            continue
        n = len(sizes)
        labels[i0, j0] = n
        queue, size = collections.deque([(i0, j0)]), 0
        while queue:
            i, j = queue.popleft()
            size += 1
            for a, b in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                if 0 <= a < nx and 0 <= b < ny and cells[a, b] and not labels[a, b]:
                    labels[a, b] = n
                    queue.append((a, b))
        sizes.append(size)
    return labels, sizes


def basin_mask(cfg):
    """The ocean mask (nx, ny) and facts about it. Keeps the largest connected ocean; refuses islands."""
    g = cfg["grid"]
    mask = rasterize(cfg["basin"]["outer"], g["nx"], g["ny"], g["Lx"], g["Ly"])
    if mask.sum() == 0:
        raise RunError("basin: no cell centre is inside the coastline")
    labels, sizes = label(mask > 0)
    keep = int(np.argmax(sizes))
    dropped = int(mask.sum()) - sizes[keep]
    mask = (labels == keep).astype(np.float64)
    # Land that does not reach the box edge is an island: the capacitance method here conserves mass for one
    # coastline only.
    land = np.pad(mask == 0, 1, constant_values=True)
    land_labels, land_sizes = label(land)
    islands = sum(s for n, s in enumerate(land_sizes) if n and n != land_labels[0, 0])
    if islands:
        raise RunError(f"basin: {islands} land cells are islands inside the ocean; islands are not supported yet")
    if mask.sum() < 64:
        raise RunError(f"basin: only {int(mask.sum())} ocean cells; draw a larger basin or use a finer grid")
    return mask, {"ocean_cells": int(mask.sum()), "dropped_cells": dropped}


def wind_curl(cfg, nx, ny):
    """curl(tau) / rho0 (1/s^2 * m) on the cells, shape (1, 1, nx, ny), as MQGeometry's set_wind_forcing wants."""
    w, Ly = cfg["wind"], cfg["grid"]["Ly"]
    rho0 = cfg.get("rho0", cfg["layers"]["rho"][0])
    tau0 = w["tau0_Pa"] / rho0
    yc = (torch.arange(ny, dtype=torch.float64) + 0.5) * (Ly / ny)
    if w["profile"] == "double_gyre":  # tau_x = tau0 cos(2 pi y / Ly)
        curl = -tau0 * 2 * math.pi / Ly * torch.sin(2 * math.pi * yc / Ly)
    elif w["profile"] == "single_gyre":  # tau_x = -tau0 cos(pi y / Ly)
        curl = -tau0 * math.pi / Ly * torch.sin(math.pi * yc / Ly)
    else:
        curl = torch.zeros(ny, dtype=torch.float64)
    return curl.tile((nx, 1)).reshape(1, 1, nx, ny)


# -- model --------------------------------------------------------------------------------------------------------

def pick_device(cfg):
    want = cfg.get("device", "auto")
    if want == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if want == "cuda" and not torch.cuda.is_available():
        raise RunError("device: cuda requested, but torch sees no GPU")
    return want


def build_model(cfg, mask, device, compile_):
    from MQGeometry.qgm import QGFV

    g, phys = cfg["grid"], cfg["physics"]
    nl = len(cfg["layers"]["H"])
    kw = {"dtype": torch.float64, "device": device}
    H = torch.tensor(cfg["layers"]["H"], **kw).reshape(nl, 1, 1)
    g_prime = torch.tensor(reduced_gravities(cfg), **kw).reshape(nl, 1, 1)
    param = {
        "nx": g["nx"], "ny": g["ny"], "nl": nl, "n_ens": 1, "mask": torch.from_numpy(mask),
        "Lx": float(g["Lx"]), "Ly": float(g["Ly"]), "flux_stencil": 5, "H": H, "g_prime": g_prime,
        "f0": float(phys["f0"]), "beta": float(phys["beta"]), "bottom_drag_coef": float(phys["bottom_drag_s"]),
        "device": device, "dt": time_step(cfg), "compile": compile_,
    }
    qg = QGFV(param)
    qg.set_wind_forcing(wind_curl(cfg, g["nx"], g["ny"]).to(device))
    side = float(phys.get("side_wall_drag_s", 0.0))
    if side:
        qg.side_wall_drag = side * qg.masks.q_distbound1.expand(1, nl, -1, -1).clone()
    init = cfg.get("init") or {}
    if init.get("noise_psi"):
        gen = torch.Generator(device="cpu").manual_seed(int(init.get("seed", 0)))
        noise = torch.randn(qg.psi.shape, generator=gen, dtype=torch.float64).to(device)
        qg.psi = float(init["noise_psi"]) * noise * qg.masks.psi
        qg.compute_q_from_psi()
    return qg


def make_model(cfg, mask, device, log):
    """The model, compiled if asked and if compiling works here, and whether it is compiled. A first step
    exercises the compiled kernels; on failure ("auto") the model is rebuilt eagerly. The state is reset either
    way, so the first step taken here is not part of the run."""
    mode = cfg.get("compile", "auto")
    if mode != "off":
        try:
            qg = build_model(cfg, mask, device, True)
            psi0, q0 = qg.psi.clone(), qg.q.clone()
            qg.step()
            sync(device)
            qg.psi, qg.q = psi0, q0
            return qg, True
        except Exception as e:  # noqa: BLE001 - torch.compile fails in many ways (no compiler, no Triton, sm70...)
            if mode == "on":
                raise RunError(f"torch.compile failed: {type(e).__name__}: {e}") from e
            log(f"torch.compile failed ({type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}); "
                f"running eagerly")
    return build_model(cfg, mask, device, False), False


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def diagnostics(qg, dt):
    """Area means over the ocean: depth-weighted and top-layer kinetic energy (m^2/s^2), top-layer enstrophy
    of vorticity / f0, the largest speed (m/s) and the advective CFL number."""
    from MQGeometry.fd import grad_perp, interp_TP, laplacian_h

    u, v = grad_perp(qg.psi, qg.dx, qg.dy)
    mu, mv = qg.masks.u, qg.masks.v
    u2 = (u ** 2 * mu).sum((-1, -2)) / mu.sum()
    v2 = (v ** 2 * mv).sum((-1, -2)) / mv.sum()
    ke_l = 0.5 * (u2 + v2)[0]
    H = qg.H.reshape(-1)
    umax, vmax = (u.abs() * mu).max(), (v.abs() * mv).max()
    zeta = interp_TP(laplacian_h(qg.psi, qg.dx, qg.dy) * qg.masks.psi)[0, 0] / qg.f0
    mq = qg.masks.q[0, 0]
    enstrophy = (zeta ** 2 * mq).sum() / mq.sum()
    out = {
        "ke": float((ke_l * H).sum() / H.sum()),
        "ke_top": float(ke_l[0]),
        "enstrophy": float(enstrophy),
        "max_speed": float(torch.maximum(umax, vmax)),
        "cfl": float(umax * dt / qg.dx + vmax * dt / qg.dy),
    }
    return out


def snapshot_fields(qg, stride):
    """Top-layer vorticity / f0 and psi at cell centres, every ``stride``-th cell, NaN on land, as (nx, ny)
    float32 arrays."""
    from MQGeometry.fd import interp_TP, laplacian_h

    land = qg.masks.q[0, 0] == 0
    zeta = interp_TP(laplacian_h(qg.psi, qg.dx, qg.dy) * qg.masks.psi)[0, 0] / qg.f0
    psi = interp_TP(qg.psi)[0, 0]
    out = []
    for a in (zeta, psi):
        a = a.masked_fill(land, float("nan"))[::stride, ::stride]
        out.append(a.to(torch.float32).cpu().numpy())
    return out


# -- output -------------------------------------------------------------------------------------------------------

def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def write_vti(path, arrays, origin, spacing):
    """2-D VTK ImageData, raw appended Float32 with UInt32 byte counts. ``arrays`` maps name -> (nx, ny)."""
    names = list(arrays)
    nx, ny = arrays[names[0]].shape
    blobs = [np.ascontiguousarray(arrays[n].T, dtype="<f4").tobytes() for n in names]  # x fastest
    offsets, off = [], 0
    for b in blobs:
        offsets.append(off)
        off += 4 + len(b)
    ext = f"0 {nx - 1} 0 {ny - 1} 0 0"
    head = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="ImageData" version="1.0" byte_order="LittleEndian" header_type="UInt32">\n'
        f'  <ImageData WholeExtent="{ext}" Origin="{origin[0]!r} {origin[1]!r} 0" '
        f'Spacing="{spacing[0]!r} {spacing[1]!r} 1">\n'
        f'    <Piece Extent="{ext}">\n'
        f'      <PointData Scalars="{names[0]}">\n'
        + "".join(f'        <DataArray type="Float32" Name="{n}" format="appended" offset="{o}"/>\n'
                  for n, o in zip(names, offsets))
        + "      </PointData>\n    </Piece>\n  </ImageData>\n  <AppendedData encoding=\"raw\">\n   _"
    )
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        f.write(head.encode())
        for b in blobs:
            f.write(np.uint32(len(b)).tobytes())
            f.write(b)
        f.write(b"\n  </AppendedData>\n</VTKFile>\n")
    os.replace(tmp, path)


def save_checkpoint(path, cfg, qg, step, t, next_k):
    tmp = Path(str(path) + ".tmp")
    torch.save({"format": CHECKPOINT_FORMAT, "config_hash": config_hash(cfg), "step": step, "t": t,
                "next_k": next_k, "psi": qg.psi.cpu(), "q": qg.q.cpu()}, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, cfg):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("format") != CHECKPOINT_FORMAT:
        raise RunError(f"{path}: not a {CHECKPOINT_FORMAT} checkpoint")
    if ck.get("config_hash") != config_hash(cfg):
        raise RunError(f"{path}: the checkpoint is from a different config")
    return ck


def trim_outputs(out, step, next_k):
    """Drop diagnostics rows after ``step`` and snapshots from ``next_k`` on, written after the checkpoint."""
    diag = out / "diagnostics.ndjson"
    if diag.exists():
        keep = [ln for ln in diag.read_text().splitlines() if ln.strip() and json.loads(ln).get("step", 0) <= step]
        diag.write_text("".join(ln + "\n" for ln in keep))
    idx = out / "fields" / "index.json"
    if idx.exists():
        snaps = [s for s in json.loads(idx.read_text()).get("snapshots", []) if s["k"] < next_k]
        write_json(idx, {"snapshots": snaps})


# -- run ----------------------------------------------------------------------------------------------------------

def run(cfg, resume, log):
    out = Path(cfg.get("output_dir") or ".")
    (out / "fields").mkdir(parents=True, exist_ok=True)
    for marker in ("run.done", "run.failed"):
        (out / marker).unlink(missing_ok=True)
    device = pick_device(cfg)
    mask, facts = basin_mask(cfg)
    if facts["dropped_cells"]:
        log(f"basin: dropped {facts['dropped_cells']} ocean cells not connected to the main basin")
    dt = time_step(cfg)
    tcfg = cfg["time"]
    n_steps = max(1, int(math.ceil(tcfg["t_end_s"] / dt)))
    frame_every = every(tcfg["frame_every_s"], dt)
    diag_every = every(tcfg.get("diag_every_s") or tcfg["frame_every_s"] / 4, dt)
    ckpt_wall = tcfg.get("checkpoint_every_wall_s", 60.0)
    g = cfg["grid"]
    stride = max(1, math.ceil(max(g["nx"], g["ny"]) / (cfg.get("output") or {}).get("field_px", 256)))
    dx, dy = g["Lx"] / g["nx"], g["Ly"] / g["ny"]
    origin, spacing = (0.5 * dx, 0.5 * dy), (dx * stride, dy * stride)

    qg, compiled = make_model(cfg, mask, device, log)
    log(f"{g['nx']}x{g['ny']}x{len(cfg['layers']['H'])} on {device}{' (compiled)' if compiled else ''}, "
        f"dt {dt:.0f} s, {n_steps} steps, Rossby radii {[round(r / 1e3, 1) for r in rossby_radii(qg)]} km")

    step, k = 0, 0
    ckpt = out / "checkpoint.pt"
    if resume and ckpt.exists():
        ck = load_checkpoint(ckpt, cfg)
        step, k = int(ck["step"]), int(ck["next_k"])
        qg.psi, qg.q = ck["psi"].to(device), ck["q"].to(device)
        trim_outputs(out, step, k)
        log(f"resumed at step {step} (t = {step * dt:.0f} s)")
    else:
        (out / "diagnostics.ndjson").write_text("")
        write_json(out / "fields" / "index.json", {"snapshots": []})
    snaps = json.loads((out / "fields" / "index.json").read_text())["snapshots"]

    def snapshot():
        nonlocal k
        zeta, psi = snapshot_fields(qg, stride)
        rel = f"fields/{k:05d}.vti"
        write_vti(out / rel, {"vorticity": zeta, "psi": psi}, origin, spacing)
        snaps.append({"k": k, "t": step * dt, "path": rel})
        write_json(out / "fields" / "index.json", {"snapshots": snaps})
        k += 1

    def progress(wall0, step0):
        done = step - step0
        eta = (time.monotonic() - wall0) / done * (n_steps - step) if done else None
        write_json(out / "progress.json", {"step": step, "t": step * dt, "t_end": n_steps * dt, "eta_s": eta})

    if step == 0:
        snapshot()
    wall0, step0 = time.monotonic(), step
    last_progress = last_ckpt = wall0
    progress(wall0, step0)
    with open(out / "diagnostics.ndjson", "a") as diag:
        while step < n_steps:
            qg.step()
            step += 1
            if step % diag_every == 0 or step == n_steps:
                d = diagnostics(qg, dt)
                if not all(math.isfinite(v) for v in d.values()):
                    raise RunError(f"the run blew up at t = {step * dt / 86400:.1f} days (NaN); try weaker wind, "
                                   f"more drag or a smaller time step")
                if d["cfl"] > MAX_CFL:
                    raise RunError(f"CFL {d['cfl']:.2f} at t = {step * dt / 86400:.1f} days (max speed "
                                   f"{d['max_speed']:.2f} m/s): the time step {dt:.0f} s is too long for this flow; "
                                   f"try weaker wind or a smaller time step")
                diag.write(json.dumps({"t": step * dt, "step": step, **d}) + "\n")
                diag.flush()
            if step % frame_every == 0 or step == n_steps:
                snapshot()
            now = time.monotonic()
            if now - last_progress >= PROGRESS_EVERY_WALL_S:
                progress(wall0, step0)
                last_progress = now
            if now - last_ckpt >= ckpt_wall:
                save_checkpoint(ckpt, cfg, qg, step, step * dt, k)
                last_ckpt = now
    progress(wall0, step0)
    np.savez_compressed(out / "state.npz", psi=qg.psi.cpu().numpy(), q=qg.q.cpu().numpy(), mask=mask,
                        Lx=g["Lx"], Ly=g["Ly"], t=step * dt)
    ckpt.unlink(missing_ok=True)
    (out / "run.done").write_text(f"{step} steps, t = {step * dt:.0f} s\n")


def rossby_radii(qg):
    """The deformation radii (m), largest (barotropic) first."""
    r = qg.rossby_radii.reshape(-1).cpu().tolist()
    return sorted((x for x in r if math.isfinite(x)), reverse=True)


# -- check --------------------------------------------------------------------------------------------------------

def check(config_path, report_path, max_wall_s, log):
    report = {"format": CHECK_FORMAT, "ok": False, "stage": "config", "reason": "the check did not finish",
              "warnings": []}

    def stage(name):
        report["stage"] = name
        report["reason"] = f"the check stopped in stage {name}"
        write_json(report_path, report)

    stage("config")
    cfg = load_config(config_path)
    basis = time_step_basis(cfg)
    dt = basis["dt_s"]
    report["time_step"] = basis
    if basis["cfl_estimate"] > MAX_CFL:
        report["warnings"].append(f"dt {dt:.0f} s reaches CFL {basis['cfl_estimate']:.2f} at the estimated "
                                  f"{basis['speed_m_s']:.2f} m/s; the run stops if the CFL passes {MAX_CFL}")
    n_steps = max(1, int(math.ceil(cfg["time"]["t_end_s"] / dt)))
    g = cfg["grid"]
    report.update(dt_s=dt, steps=n_steps, nx=g["nx"], ny=g["ny"], layers=len(cfg["layers"]["H"]),
                  g_prime=reduced_gravities(cfg))

    stage("basin")
    mask, facts = basin_mask(cfg)
    report.update(facts)
    if facts["dropped_cells"]:
        report["warnings"].append(f"{facts['dropped_cells']} ocean cells are not connected to the main basin "
                                  f"and are treated as land")

    stage("model")
    device = pick_device(cfg)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    qg, compiled = make_model(cfg, mask, device, log)
    report.update(device=device, compiled=compiled, setup_s=round(time.monotonic() - t0, 3),
                  boundary_points=int(len(qg.masks.psi_irrbound_xids)))
    if cfg.get("compile", "auto") == "auto" and not compiled:
        report["warnings"].append("torch.compile failed here; the run will be eager (slower)")
    radii = rossby_radii(qg)
    report["rossby_radii_m"] = radii
    dx = min(g["Lx"] / g["nx"], g["Ly"] / g["ny"])
    if len(radii) > 1 and radii[1] < 2 * dx:
        report["warnings"].append(f"the first baroclinic Rossby radius ({radii[1] / 1e3:.1f} km) is under "
                                  f"two cells ({2 * dx / 1e3:.1f} km): eddies will not be resolved")

    stage("steps")
    qg.step()  # warm-up, outside the timing
    sync(device)
    t0 = time.monotonic()
    for _ in range(TRIAL_STEPS):
        qg.step()
    sync(device)
    step_s = (time.monotonic() - t0) / TRIAL_STEPS
    d = diagnostics(qg, dt)
    if not all(math.isfinite(v) for v in d.values()):
        raise RunError("the trial steps produced NaN")
    report.update(step_s=step_s, wall_estimate_s=round(step_s * n_steps + report["setup_s"], 1))
    if device == "cuda":
        report["peak_memory_bytes"] = int(torch.cuda.max_memory_allocated())

    stage("estimate")
    if max_wall_s and report["wall_estimate_s"] > max_wall_s:
        raise RunError(f"the run would take about {report['wall_estimate_s']:.0f} s ({n_steps} steps of "
                       f"{step_s * 1e3:.1f} ms), over the {max_wall_s:.0f} s limit; shorten it or use a coarser grid")
    report.update(ok=True, stage="done", reason=None)
    write_json(report_path, report)
    return report


# -- main ---------------------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(prog="mqgeometry-run", description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--check", action="store_true", help="check the run and write --report; do not run it")
    ap.add_argument("--report", help="where --check writes its report")
    ap.add_argument("--max-wall-s", type=float, default=None)
    ap.add_argument("--resume", action="store_true", help="continue from output_dir/checkpoint.pt if present")
    args = ap.parse_args(argv)

    def log(msg):
        print(f"mqgeometry-run: {msg}", flush=True)

    if args.check:
        report_path = Path(args.report or "check.json")
        try:
            r = check(args.config, report_path, args.max_wall_s, log)
            log(f"check ok: {r['steps']} steps, about {r['wall_estimate_s']:.0f} s")
            return 0
        except Exception as e:  # noqa: BLE001 - every failure goes into the report
            r = json.loads(report_path.read_text()) if report_path.exists() else {"format": CHECK_FORMAT}
            r.update(ok=False, reason=str(e) if isinstance(e, RunError) else f"{type(e).__name__}: {e}")
            r.setdefault("warnings", [])
            write_json(report_path, r)
            log(f"check failed ({r.get('stage')}): {r['reason']}")
            if not isinstance(e, RunError):
                traceback.print_exc()
            return 1

    out = None
    try:
        cfg = load_config(args.config)
        out = Path(cfg.get("output_dir") or ".")
        run(cfg, args.resume, log)
        return 0
    except Exception as e:  # noqa: BLE001
        reason = str(e) if isinstance(e, RunError) else f"{type(e).__name__}: {e}"
        log(f"failed: {reason}")
        if not isinstance(e, RunError):
            traceback.print_exc()
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            (out / "run.failed").write_text(reason + "\n")
        return 1


if __name__ == "__main__":
    sys.exit(main())
