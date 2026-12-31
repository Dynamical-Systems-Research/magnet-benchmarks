#!/usr/bin/env bash
# Run from a complete magnet-benchmarks checkout. The output directory must be new.
set -euo pipefail
: "${1:?Usage: reproduce.sh NEW_DIRECTORY [LOCAL_IMAGE] [solve|check]}"
image=${2:-sha256:d15b17fa2015771465c5ae310ff47eadee4f516adaaba8dc9f81b7764d67cdf8}
mode=${3:-solve}
case "$mode" in solve|check) ;; *) echo "Choose solve or check" >&2; exit 2 ;; esac
dest=$(realpath -m -- "${1}")
cd "$(dirname "${0}")/../.."
image=$(docker image inspect --format '{{.Id}}' "$image")
manifest=notebook_002/halbach/sources.sha256
sha256sum --check "$manifest"
mkdir -- "$dest"
printf '%s\n' "$image" > "$dest/image-id"
mkdir "$dest"/{src,solve,visual-bundles}
# Stage only the inputs, including the public steel reference.
cut -c 67- "$manifest" | xargs cp --parents --target-directory="$dest/src"
docker run --rm --pull never --network none --user "$(id -u):$(id -g)" \
    --cpuset-cpus "${SOLVE_CPUS:-2-4,10-12}" \
    -v "$dest/src:/src:ro" -v "$dest/solve:/solve" -w /solve \
    -v "$dest/visual-bundles:/visual-bundles" -e MODE="$mode" \
    -e HOME=/tmp -e MPLCONFIGDIR=/tmp/mplconfig-wave2b -e PYTHONPATH=/src:/solve/scripts \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 \
    -e VISUAL5_WORKERS="${VISUAL5_WORKERS:-6}" "$image" bash -euc '
        cp -r /src/notebook_002/halbach/scripts .
        cd scripts
        gcc --version | head -1
        gcc -O3 -march=native -shared -fPIC wave2b_constitutive.c -o wave2b_constitutive.so -lm
        sha256sum wave2b_constitutive.so
        python -c "import gmsh, dolfinx; print(gmsh.__version__, dolfinx.__version__)"
        if [ "$MODE" = check ]; then
            python halbach_fem_core.py > ../checks.json
            FreeFem++ -nw -v 0 ideal_annulus.edp > ../annulus.txt
        else
            python export_wave2c_overrides.py
            python run_halbach_visual5.py
        fi
    ' 2>&1 | tee "$dest/solve.log"
if [ "$mode" = solve ]; then
    (cd "$dest/solve" && sha256sum --check /dev/stdin) < notebook_002/halbach/results.sha256
fi
