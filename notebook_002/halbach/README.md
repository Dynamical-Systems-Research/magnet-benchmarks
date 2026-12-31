# Lab Notebook 002, Visual 5

These sources generate the [Halbach rotor study](https://dynamicalsystems.ai/lab-notebook/002/data/visual5_halbach_fem.json). The solver compares segmented magnets with radial magnets at matched grade, temperature and torque. It models aligned magnetic material in two dimensions. The public isotropic coupon measurements do not validate the assumed properties of finished rotor segments.

## Reproduce with public dependencies

From the repository root on Linux with Docker and GNU coreutils, build the [solver image](Dockerfile) from standard Debian and Python packages. The build downloads dependencies. Both subsequent runs are offline and start with fresh destinations. Only the source files in `sources.sha256` enter the solver. The image contains no Gibbs code.

```bash
docker build -t halbach-reproduction:local - < notebook_002/halbach/Dockerfile
parent=$(mktemp -d)
export SOLVE_CPUS=0-1 VISUAL5_WORKERS=2
notebook_002/halbach/reproduce.sh "$parent/check" halbach-reproduction:local check
notebook_002/halbach/reproduce.sh "$parent/original" halbach-reproduction:local solve
```

Choose available CPU IDs on your host. The check runs constitutive, analytical bore-field, virtual-work and reference-trace tests. Inspect `solve/checks.json`, `solve/annulus.txt` and `image-id` in its destination.

The solve uses no saved fields, compiled objects or checkpoints. It builds the C law, regenerates the 48 calibration cards, then solves 23 rotor cases. It checks the compiled library, five CSV files, calibration JSON and final JSON against `results.sha256`. Inspect `solve/data/visual5_halbach_fem.json` in the destination. `run_halbach_wave2b.py` supplies two helper functions. Its older standalone sweep is outside this reproduction. The calibration export contributes a provenance hash to the bundle. It does not determine the fields in the 23 cases.

A separate FreeFEM calculation in `scripts/ideal_annulus.edp` solves the ideal continuous magnet on a full annulus. It integrates the reaction to a sinusoidal winding current directly. The first row in `solve/annulus.txt` gives the finite-boundary solution for field in T and signed torque in Nm. Each subsequent row gives angular subdivisions, triangle count, field, torque and both relative errors. An independent physical comparison would need matched material and component records.

To verify the source chain without Docker, run `python -m pytest -q notebook_002/halbach/test_reproduction.py`. The bundle's `code_signature` covers both source hashes and the solved reference currents. The calibration helper instead hashes its inputs alone.

## Environment

The historical run uses Debian 13 on ARM64, GCC 14.2, Python 3.13.5, real DOLFINx 0.9.0, Debian python3-dolfinx-mpc 0.9.1-2, Gmsh 4.13.1, PETSc 3.22.5, petsc4py 3.22.4, mpi4py 4.0.3, NumPy 2.5.3 and SciPy 1.18.1. The default when no image is supplied is the historical local image. Pass the public build tag explicitly. The base image and numerical Python wheels are versioned. Debian updates and compiler targets can still change output bytes. The native build and byte checks depend on the processor and toolchain. Set `SOLVE_CPUS` to available CPU IDs and `VISUAL5_WORKERS` to the process count for the main solve. The historical calibration helper launches eight processes within that CPU set.

Mesh checks constrain the open-circuit fundamental and equal-current torque. Local corner fields remain mesh-sensitive. The retention calculation is a plane-stress screen. The 150 °C N49M cases exceed the assumed catalog limit by 45 °C.
