# Electromagnetic Benchmarks

[![Paper on alphaXiv](https://img.shields.io/badge/Paper-alphaXiv-146B73?style=flat-square)](https://www.alphaxiv.org/abs/2612.closed-loop-materials-qualification)
[![Reasoning Under Variation](https://img.shields.io/badge/Article-Reasoning_Under_Variation-146B73?style=flat-square)](https://dynamicalsystems.ai/research/reasoning-under-variation)
[![Characterization Skills](https://img.shields.io/badge/Blog-Characterization_Skills-146B73?style=flat-square)](https://dynamicalsystems.ai/blog/scientist-steered-characterization-skills)
[![Teaching AI to Explore the Physical World](https://img.shields.io/badge/Blog-SDL--2-146B73?style=flat-square)](https://dynamicalsystems.ai/blog/sdl-2)

At [Dynamical Systems](https://dynamicalsystems.ai/), we design materials and manufacturing processes together, starting with what a machine needs to do.

Use our data, models and virtual lab to test how well AI agents design experiments, interpret measurements and predict the effects of manufacturing changes.

| Research task | Start here |
|---|---|
| Set up the code | [Installation and tests](magnet_benchmarks/README.md#installation-and-tests) · [Agent sandbox](rollout_core/) |
| Explore experimental data | [NdFeB specimen records](data/README.md) · [Raw magnetometry](data/raw/mpms3/) · [Forecasts vs. measurements](validation/README.md#blind-magnetometry-mpms3) |
| Characterize microstructure | [SEM dataset](releases/sem/README.md) · [Grain mapping](skills/sem-grain-mapping/SKILL.md) · [28 microscopy tasks](sem_env/README.md) |
| Model magnets and motors | [Curve model](magnet_benchmarks/README.md#example-calculation) · [3D viewer](viewer/README.md) · [Finite elements](viewer_pipeline/) · [Halbach solver](notebook_002/halbach/README.md) |
| Evaluate scientific reasoning | [3 simulations and 3 historical replays](investigation_env/README.md#tasks) · [Task results](investigation_env/README.md#baselines) |
| Run Factory Zero locally | [Virtual lab API](factory_lab/factory_zero/) · [6 separate studies](investigation_env/factory/README.md) · [Material qualification](investigation_env/factory/QUALIFICATION.md) · [Transfer to new lots](investigation_env/factory/LOTS.md) |
| Verify predictions | [Testing on withheld data](investigation_env/REAL_DATA_BOUNDARY.md#external-sealed-campaigns) · [Protocol for new measurements](investigation_env/REAL_DATA_BOUNDARY.md#independent-prediction-and-release) |
| Read the lab notebooks | [001 Magnet thickness](https://dynamicalsystems.ai/lab-notebook/001) · [002 Motor torque](https://dynamicalsystems.ai/lab-notebook/002) |
| Cite the work | [Attribution](data/README.md#attribution) · [Citation and licenses](data/README.md#citation-and-licenses) |
