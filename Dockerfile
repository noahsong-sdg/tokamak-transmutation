# Native linux/arm64 (and linux/amd64) fusion neutronics stack:
# OpenMC (with DAGMC) + Paramak + cad-to-dagmc + openmc-plasma-source + Gmsh/MOAB
FROM mambaorg/micromamba:2.0.5

USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglu1-mesa \
        libxrender1 \
        libxcursor1 \
        libxft2 \
        libxinerama1 \
        libxi6 \
        ca-certificates \
        curl \
        xz-utils \
    && rm -rf /var/lib/apt/lists/*
USER $MAMBA_USER

RUN micromamba install -y -n base -c conda-forge \
        python=3.12 \
        "openmc=0.16.*=*dagmc*" \
        moab \
        gmsh \
        h5py \
        numpy \
        scipy \
        matplotlib \
        pandas \
        pytest \
        pip \
    && micromamba clean --all --yes

ARG MAMBA_DOCKERFILE_ACTIVATE=1

RUN pip install --no-cache-dir \
        "cadquery>=2.6.0" \
        paramak \
        cad-to-dagmc \
        openmc-plasma-source \
        openmc-data-downloader

RUN micromamba install -y -n base -c conda-forge "openmc=0.16.*=dagmc_nompi_*" python-gmsh \
    && micromamba clean --all --yes \
    && pip install --no-cache-dir --upgrade "cad-to-dagmc>=0.10.0,<0.15.0"

WORKDIR /workspace
ENV LD_LIBRARY_PATH=/opt/conda/lib


