FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "numpy>=1.26,<3" \
    "scipy>=1.11,<2" \
    "opencv-python-headless>=4.9,<5" \
    "scikit-image>=0.23,<1" \
    "tifffile>=2024.2" \
    "pillow>=10.2,<13" \
    "matplotlib>=3.8,<4"

WORKDIR /work
