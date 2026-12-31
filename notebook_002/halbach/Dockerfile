FROM debian:trixie-slim@sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
    ca-certificates gcc libc6-dev python-is-python3 python3-pip python3-gmsh \
    python3-dolfinx-real python3-dolfinx-mpc python3-scipy freefem++ \
    && rm -rf /var/lib/apt/lists/*
RUN python -m pip install --no-cache-dir --ignore-installed --no-deps --break-system-packages --only-binary=:all: numpy==2.5.3 scipy==1.18.1
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
RUN python -c 'import dolfinx, dolfinx_mpc, gmsh, scipy, numpy; print(dolfinx.__version__, gmsh.__version__, numpy.__version__, scipy.__version__)'
