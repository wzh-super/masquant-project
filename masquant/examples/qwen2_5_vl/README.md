# Qwen2.5-VL-3B-Instruct examples

The numbered scripts submit jobs through the shared launcher. Configure `hpc.env` in the repository root. Step 1 collects scales. Step 2 collects scales, fits MAS, and evaluates it. Step 3 evaluates CMC with the trained W4A8 parameters and builds adapters on first use. The scripts share `RUN_ID=example`. Set a different run ID for an independent experiment.

[Environment, downloads, commands and metric definitions](../../../README.md)
