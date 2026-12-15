# MQGeometry

Multi-layer QG model on arbitrary geometries implemented in Pytorch, [paper](https://doi.org/10.5194/gmd-17-1749-2024) accepted at Geoscientific Model Development.

DOI: 10.5194/gmd-17-1749-2024

## Implementation details

This solver solves layered Quasi-geostrophic equations, using the following ingredients:
  - Staggered grid for potential vorticity (PV) and streamfunction (SF)
  - Finite volume PV advection using upwinded WENO reconstructions
  - Elliptic solver using fast discrete sine transform diagonalization for PV inversion
  - Non-rectangular geometries handled with masks and Capacitance matrix method.

Please have a look at the [paper](https://doi.org/10.5194/gmd-17-1749-2024) for more details.

## Requirements

Tested on Intel CPUs and CUDA GPUs.

Python 3.7

```
torch >= 2.0
numpy
matplotlib
```

Also works with ROCm 5.7 and AMD MI210 GPU. When installing torch, simply point to the rocm index
```pip3 install torch --index-url https://download.pytorch.org/whl/rocm5.6```

## Examples

Scripts `double_gyre.py`, `vortex_shear.py`, and `vortex_wall.py` run resp. double gyre, Rankine vortex shear instabiltiy, and vortex-wall interaction numerical experiments.

## Install and the `mqgeometry-run` driver (FluidNumerics fork)

This fork is a Python package (`pip install .`, or `pip install -e .[test]`) with one driver program,
`mqgeometry-run`, that runs a wind-driven multi-layer QG model on a flat-bottomed basin drawn as one polygon,
from a JSON config (`MQGeometry/schema/mqgeometry-run-1.schema.json`). It is what the AR sandbox's
`solver.mqgeometry@1` worker runs (FluidNumerics/interactive-ar-sim).

```
mqgeometry-run --check --config config.json --report check.json --max-wall-s 3600   # everything short of the run
mqgeometry-run --config config.json            # progress.json, diagnostics.ndjson, fields/*.vti, state.npz
mqgeometry-run --config config.json --resume   # continue from output_dir/checkpoint.pt after a kill
```

The basin is rasterised onto the cells (the largest connected ocean is kept; islands are refused, since the
capacitance-matrix mass constraint here handles one coastline). Reduced gravities come from the layer densities
(g'1 = g, g'k = g (rho_k - rho_k-1) / rho0). Wind is an analytic zonal stress (`double_gyre`, `single_gyre`).
`compile: auto` uses `torch.compile` when it works on the device and runs eagerly otherwise. See the module
docstring of `MQGeometry/run.py` for the outputs. Tests: `pytest tests` (CPU).

## Citation

If you use this work please cite

```
@Article{gmd-17-1749-2024,
  AUTHOR = {Thiry, L. and Li, L. and Roullet, G. and M\'emin, E.},
  TITLE = {MQGeometry-1.0: a multi-layer quasi-geostrophic solver on non-rectangular geometries},
  JOURNAL = {Geoscientific Model Development},
  VOLUME = {17},
  YEAR = {2024},
  NUMBER = {4},
  PAGES = {1749--1764},
  URL = {https://gmd.copernicus.org/articles/17/1749/2024/},
  DOI = {10.5194/gmd-17-1749-2024}
}
```
## Acknowledgments

Louity acknowledges the support of the ERC EU project 856408-STUOD for the development of this package.
