"""mqgeometry-run on the CPU: config rules, the basin mask, the wind, check, run, and resume after a kill."""

import json
import math

import numpy as np
import pytest
import torch

from MQGeometry import run as R
from MQGeometry.qgm import QGFV

L = 1000e3


def config(tmp_path, **over):
    cfg = {
        "format": "mqgeometry-run/1",
        "grid": {"nx": 32, "ny": 32, "Lx": L, "Ly": L},
        "basin": {"outer": [[0, 0], [L, 0], [L, L], [0.2 * L, L], [0, 0.8 * L]]},
        "layers": {"H": [500.0, 1500.0], "rho": [1025.0, 1027.0]},
        "physics": {"f0": 9.4e-5, "beta": 1.75e-11, "bottom_drag_s": 5e-8},
        "wind": {"profile": "double_gyre", "tau0_Pa": 0.08},
        "time": {"t_end_s": 40 * 5000.0, "dt_s": 5000.0, "frame_every_s": 10 * 5000.0,
                 "checkpoint_every_wall_s": 1e-9},
        "compile": "off", "device": "cpu",
        "output_dir": str(tmp_path / "out"),
    }
    for k, v in over.items():
        cfg[k] = v
    return cfg


def write(tmp_path, cfg, name="config.json"):
    p = tmp_path / name
    p.write_text(json.dumps(cfg))
    return p


# -- config -------------------------------------------------------------------------------------------------------

def test_reduced_gravities():
    cfg = {"layers": {"H": [1, 1, 1], "rho": [1000.0, 1002.0, 1003.0]}, "g": 10.0}
    assert R.reduced_gravities(cfg) == pytest.approx([10.0, 0.02, 0.01])


@pytest.mark.parametrize("change, message", [
    (lambda c: c["layers"].update(rho=[1027.0, 1025.0]), "increase"),
    (lambda c: c["layers"].update(rho=[1025.0]), "densities"),
    (lambda c: c["basin"]["outer"].append([2 * L, 0]), "outside the box"),
    (lambda c: c["physics"].update(f0=0), "nonzero"),
    (lambda c: c["wind"].update(profile="hurricane"), "wind/profile"),
    (lambda c: c.update(format="esatmo-run/1"), "format"),
])
def test_refusals(tmp_path, change, message):
    cfg = config(tmp_path)
    change(cfg)
    with pytest.raises(R.RunError, match=message):
        R.validate(cfg)


def test_hash_ignores_output_settings(tmp_path):
    a = config(tmp_path)
    b = dict(a, output_dir="/elsewhere", compile="on", output={"field_px": 64})
    assert R.config_hash(a) == R.config_hash(b)
    assert R.config_hash(a) != R.config_hash(dict(a, wind={"profile": "none", "tau0_Pa": 0}))


def gyre(n=256, side=3000e3, tau0=0.08, beta=1.75e-11, profile="double_gyre", H=(1000.0, 3000.0), **time):
    """A square basin, as mode 8 sends it by default."""
    return {"grid": {"nx": n, "ny": n, "Lx": side, "Ly": side},
            "basin": {"outer": [[0, 0], [side, 0], [side, side], [0, side]]},
            "layers": {"H": list(H), "rho": [1025.0, 1027.0][:len(H)]},
            "physics": {"f0": 9.4e-5, "beta": beta, "bottom_drag_s": 1e-7},
            "wind": {"profile": profile, "tau0_Pa": tau0},
            "time": {"t_end_s": 5 * 365 * 86400.0, "frame_every_s": 15 * 86400.0, **time}}


def test_speed_estimate_is_the_sverdrup_transport_in_a_grid_wide_boundary_current():
    u, basis = R.speed_estimate(gyre())
    transport = (0.08 / 1025) * 2 * math.pi / 3000e3 * 3000e3 / 1.75e-11  # max |curl| * width / beta
    assert basis["transport_sv"] == pytest.approx(transport / 1e6, rel=0.01)
    assert u == pytest.approx(transport / (1000.0 * 2 * 3000e3 / 256), rel=0.01)
    # MQGeometry reached 1.09 m/s on this setup (with a cape) after five model years on oram.
    assert 1.09 < u < 1.5


@pytest.mark.parametrize("change, factor", [
    (dict(tau0=0.16), 2.0),  # twice the wind, twice the transport
    (dict(n=512), 2.0),  # half the cell, half the boundary current's width
    (dict(beta=3.5e-11), 0.5),  # more beta, less transport
    (dict(H=(500.0, 3500.0)), 2.0),  # a thinner top layer carries it faster
    (dict(profile="single_gyre"), 0.5),  # half the curl
])
def test_speed_estimate_follows_the_inputs(change, factor):
    assert R.speed_estimate(gyre(**change))[0] == pytest.approx(factor * R.speed_estimate(gyre())[0], rel=0.02)


def test_speed_estimate_without_wind_or_beta():
    assert R.speed_estimate(gyre(profile="none"))[0] == R.U_FLOOR
    u, basis = R.speed_estimate(gyre(beta=0.0))
    assert u == pytest.approx(0.08 / 1025 / (4000.0 * 1e-7)) and "drag" in basis["rule"]
    assert R.speed_estimate(gyre(tau0=2.0, H=(50.0, 50.0)))[0] == R.U_CAP


def test_automatic_time_step():
    b = R.time_step_basis(gyre())
    dx = 3000e3 / 256
    # CFL 0.5 on the cfl diagnostic (u dt/dx + v dt/dy) at the estimated speed
    assert b["dt_s"] == pytest.approx(0.5 * dx / (2 * b["speed_m_s"]), rel=1e-3)
    assert b["limit"] == "advection" and b["cfl_estimate"] == pytest.approx(0.5, abs=1e-3)
    assert R.time_step(gyre(cfl=0.25)) == pytest.approx(b["dt_s"] / 2)
    assert R.time_step(gyre(u_ref=2.0)) == pytest.approx(0.5 * dx / 4.0)


def test_time_step_caps():
    # a weak wind on a huge coarse grid: the basin-scale Rossby wave, then one day
    rossby = R.time_step_basis(gyre(n=64, side=10000e3, tau0=0.001))
    assert rossby["limit"] == "Rossby waves"
    assert rossby["dt_s"] == pytest.approx(2 * math.pi / (1.75e-11 * 10000e3))
    assert R.time_step_basis(gyre(n=64, profile="none", beta=0.0))["limit"] == "one day"


def test_a_given_time_step_is_used_and_its_cfl_reported():
    b = R.time_step_basis(gyre(dt_s=10000.0))
    assert b["dt_s"] == 10000.0 and b["limit"] == "given"
    assert b["cfl_estimate"] == pytest.approx(2 * b["speed_m_s"] * 10000.0 / (3000e3 / 256), rel=1e-3)


# -- basin --------------------------------------------------------------------------------------------------------

def test_rasterize_square_and_triangle():
    sq = R.rasterize([[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]], 8, 8, 1.0, 1.0)
    assert sq.sum() == 16 and sq[2:6, 2:6].all()
    tri = R.rasterize([[0, 0], [1, 0], [0, 1], [0, 0]], 100, 100, 1.0, 1.0)  # repeated first point is fine
    assert tri.sum() == pytest.approx(0.5 * 100 * 100, rel=0.02)
    assert tri[0, 0] == 1 and tri[-1, -1] == 0


def test_mask_keeps_the_largest_ocean(tmp_path):
    cfg = config(tmp_path)
    # Two squares joined only at a corner: 4-connected, they are two oceans.
    cfg["basin"]["outer"] = [[0, 0], [0.5 * L, 0], [0.5 * L, 0.5 * L], [L, 0.5 * L], [L, 0.75 * L],
                             [0.5 * L, 0.75 * L], [0.5 * L, 0.5 * L], [0, 0.5 * L]]
    mask, facts = R.basin_mask(cfg)
    assert facts["dropped_cells"] == 16 * 8
    assert facts["ocean_cells"] == 16 * 16 and mask.sum() == 16 * 16


def test_islands_are_refused(tmp_path):
    cfg = config(tmp_path)
    # A square with a square hole, joined to the outside by a zero-width slit: even-odd makes the hole land.
    cfg["basin"]["outer"] = [[0, 0], [L, 0], [L, L], [0, L], [0, 0.5 * L], [0.3 * L, 0.5 * L], [0.3 * L, 0.7 * L],
                             [0.7 * L, 0.7 * L], [0.7 * L, 0.3 * L], [0.3 * L, 0.3 * L], [0.3 * L, 0.5 * L],
                             [0, 0.5 * L]]
    with pytest.raises(R.RunError, match="islands"):
        R.basin_mask(cfg)


def test_tiny_basin_is_refused(tmp_path):
    cfg = config(tmp_path)
    cfg["basin"]["outer"] = [[0, 0], [0.1 * L, 0], [0.1 * L, 0.1 * L], [0, 0.1 * L]]
    with pytest.raises(R.RunError, match="ocean cells"):
        R.basin_mask(cfg)


# -- wind ---------------------------------------------------------------------------------------------------------

def test_wind_curl_matches_double_gyre_example(tmp_path):
    cfg = config(tmp_path)
    curl = R.wind_curl(cfg, 32, 32)
    assert curl.shape == (1, 1, 32, 32)
    yc = (torch.arange(32, dtype=torch.float64) + 0.5) * L / 32
    tau0 = 0.08 / 1025.0
    expect = -tau0 * 2 * torch.pi / L * torch.sin(2 * torch.pi * yc / L)
    assert torch.allclose(curl[0, 0, 5], expect)
    single = R.wind_curl(dict(cfg, wind={"profile": "single_gyre", "tau0_Pa": 0.08}), 32, 32)
    assert (single < 0).all()  # an anticyclonic (subtropical) gyre everywhere
    assert R.wind_curl(dict(cfg, wind={"profile": "none", "tau0_Pa": 0.08}), 32, 32).abs().max() == 0


# -- check --------------------------------------------------------------------------------------------------------

def test_check_ok(tmp_path):
    cfg = config(tmp_path)
    rc = R.main(["--check", "--config", str(write(tmp_path, cfg)), "--report", str(tmp_path / "check.json")])
    r = json.loads((tmp_path / "check.json").read_text())
    assert rc == 0 and r["ok"] is True and r["format"] == R.CHECK_FORMAT
    assert r["steps"] == 40 and r["dt_s"] == 5000.0 and r["boundary_points"] > 0
    assert r["rossby_radii_m"][0] > r["rossby_radii_m"][1]
    assert r["wall_estimate_s"] > 0
    assert r["time_step"]["limit"] == "given" and r["time_step"]["speed_m_s"] > 0
    assert not any("CFL" in w for w in r["warnings"])


def test_check_warns_when_a_given_time_step_outruns_the_estimate(tmp_path):
    cfg = config(tmp_path)
    cfg["time"].update(dt_s=1e5, t_end_s=40 * 1e5, frame_every_s=4e5)
    R.main(["--check", "--config", str(write(tmp_path, cfg)), "--report", str(tmp_path / "check.json")])
    r = json.loads((tmp_path / "check.json").read_text())
    assert r["time_step"]["cfl_estimate"] > R.MAX_CFL
    assert any("CFL" in w and "estimated" in w for w in r["warnings"])


def test_check_refuses_a_run_over_max_wall(tmp_path):
    cfg = config(tmp_path)
    cfg["time"]["t_end_s"] = 1e12
    rc = R.main(["--check", "--config", str(write(tmp_path, cfg)), "--report", str(tmp_path / "check.json"),
                 "--max-wall-s", "60"])
    r = json.loads((tmp_path / "check.json").read_text())
    assert rc == 1 and r["ok"] is False and r["stage"] == "estimate" and "limit" in r["reason"]


def test_check_names_the_stage_it_failed_in(tmp_path):
    cfg = config(tmp_path)
    cfg["basin"]["outer"] = [[0, 0], [0.1 * L, 0], [0.1 * L, 0.1 * L]]
    rc = R.main(["--check", "--config", str(write(tmp_path, cfg)), "--report", str(tmp_path / "check.json")])
    r = json.loads((tmp_path / "check.json").read_text())
    assert rc == 1 and r["stage"] == "basin"


# -- run ----------------------------------------------------------------------------------------------------------

def read_vti(path, name):
    """A minimal reader for the files write_vti makes: (nx, ny) float32 for ``name``."""
    import re
    raw = path.read_bytes()
    head = raw[:raw.index(b"<AppendedData")].decode()
    start = raw.index(b"_", raw.index(b"<AppendedData")) + 1
    ext = [int(v) for v in re.search(r'WholeExtent="([^"]+)"', head).group(1).split()]
    nx, ny = ext[1] + 1, ext[3] + 1
    off = int(re.search(r'Name="%s" format="appended" offset="(\d+)"' % name, head).group(1))
    vals = np.frombuffer(raw, dtype="<f4", count=nx * ny, offset=start + off + 4)
    return vals.reshape(ny, nx).T


def test_run_writes_the_contract(tmp_path):
    cfg = config(tmp_path)
    assert R.main(["--config", str(write(tmp_path, cfg))]) == 0
    out = tmp_path / "out"
    assert (out / "run.done").exists() and not (out / "run.failed").exists()
    assert not (out / "checkpoint.pt").exists()
    prog = json.loads((out / "progress.json").read_text())
    assert prog["step"] == 40 and prog["t"] == prog["t_end"] == 200000.0
    rows = [json.loads(ln) for ln in (out / "diagnostics.ndjson").read_text().splitlines()]
    assert rows and set(rows[0]) == {"t", "step", "ke", "ke_top", "enstrophy", "max_speed", "cfl"}
    assert rows[-1]["step"] == 40 and rows[-1]["ke"] > 0
    snaps = json.loads((out / "fields" / "index.json").read_text())["snapshots"]
    assert [s["k"] for s in snaps] == [0, 1, 2, 3, 4] and snaps[-1]["t"] == 200000.0
    z = read_vti(out / snaps[-1]["path"], "vorticity")
    mask, _ = R.basin_mask(cfg)
    assert z.shape == (32, 32)
    assert np.isnan(z[mask == 0]).all() and np.isfinite(z[mask == 1]).all()
    assert np.nanmax(np.abs(z)) > 0
    st = np.load(out / "state.npz")
    assert st["psi"].shape == (1, 2, 33, 33)


def test_one_step_matches_qgfv_directly(tmp_path):
    """The driver builds the same model as a hand-written script (double_gyre.py's recipe)."""
    cfg = config(tmp_path)
    mask, _ = R.basin_mask(cfg)
    qg = R.build_model(cfg, mask, "cpu", False)
    H = torch.tensor([500.0, 1500.0], dtype=torch.float64).reshape(2, 1, 1)
    gp = torch.tensor([9.81, 9.81 * 2 / 1025], dtype=torch.float64).reshape(2, 1, 1)
    ref = QGFV({"nx": 32, "ny": 32, "nl": 2, "n_ens": 1, "mask": torch.from_numpy(mask), "Lx": L, "Ly": L,
                "flux_stencil": 5, "H": H, "g_prime": gp, "f0": 9.4e-5, "beta": 1.75e-11,
                "bottom_drag_coef": 5e-8, "device": "cpu", "dt": 5000.0, "compile": False})
    yc = (torch.arange(32, dtype=torch.float64) + 0.5) * L / 32
    curl = -(0.08 / 1025) * 2 * torch.pi / L * torch.sin(2 * torch.pi * yc / L)
    ref.set_wind_forcing(curl.tile((32, 1)).reshape(1, 1, 32, 32))
    for _ in range(3):
        qg.step()
        ref.step()
    assert torch.equal(qg.psi, ref.psi)


def test_resume_after_a_kill_matches_a_continuous_run(tmp_path, monkeypatch):
    a = config(tmp_path / "a")
    R.run(a, False, print)
    continuous = np.load(tmp_path / "a" / "out" / "state.npz")["psi"]

    b = config(tmp_path / "b")
    real_step, calls = QGFV.step, {"n": 0}

    def dying_step(self):
        calls["n"] += 1
        if calls["n"] > 23:
            raise KeyboardInterrupt("preempted")
        real_step(self)

    monkeypatch.setattr(QGFV, "step", dying_step)
    with pytest.raises(KeyboardInterrupt):
        R.run(b, False, print)
    monkeypatch.setattr(QGFV, "step", real_step)
    out = tmp_path / "b" / "out"
    assert (out / "checkpoint.pt").exists() and not (out / "run.done").exists()
    R.run(b, True, print)
    resumed = np.load(out / "state.npz")["psi"]
    assert np.array_equal(resumed, continuous)
    rows = [json.loads(ln) for ln in (out / "diagnostics.ndjson").read_text().splitlines()]
    steps = [r["step"] for r in rows]
    assert steps == sorted(set(steps)), "no diagnostics row twice after the resume"
    snaps = json.loads((out / "fields" / "index.json").read_text())["snapshots"]
    assert [s["k"] for s in snaps] == [0, 1, 2, 3, 4]


def test_resume_refuses_another_configs_checkpoint(tmp_path):
    cfg = config(tmp_path)
    mask, _ = R.basin_mask(cfg)
    out = tmp_path / "out"
    out.mkdir()
    R.save_checkpoint(out / "checkpoint.pt", cfg, R.build_model(cfg, mask, "cpu", False), 3, 15000.0, 1)
    other = dict(cfg, physics=dict(cfg["physics"], f0=1e-4))
    assert R.main(["--config", str(write(tmp_path, other)), "--resume"]) == 1
    assert "different config" in (out / "run.failed").read_text()


def test_blow_up_fails_with_a_reason(tmp_path):
    cfg = config(tmp_path)
    cfg["wind"]["tau0_Pa"] = 50.0
    cfg["time"].update(dt_s=40000.0, t_end_s=40 * 40000.0, frame_every_s=400000.0)
    assert R.main(["--config", str(write(tmp_path, cfg))]) == 1
    reason = (tmp_path / "out" / "run.failed").read_text()
    assert "CFL" in reason or "blew up" in reason


def test_compile_auto_falls_back(tmp_path, monkeypatch):
    cfg = config(tmp_path, compile="auto")
    mask, _ = R.basin_mask(cfg)

    def broken(*a, **k):
        raise RuntimeError("no Triton for sm70")

    monkeypatch.setattr(torch, "compile", broken)
    msgs = []
    qg, compiled = R.make_model(cfg, mask, "cpu", msgs.append)
    assert compiled is False and "running eagerly" in msgs[0]
    with pytest.raises(R.RunError, match="torch.compile failed"):
        R.make_model(dict(cfg, compile="on"), mask, "cpu", msgs.append)
    assert math.isfinite(float(qg.psi.sum()))
