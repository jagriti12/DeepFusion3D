# DeepFusion3D

**A noise-aware multimodal deep learning framework for detecting transitions between dynamical states in 3D single-particle tracking.**

This repository accompanies the paper:

> Chatterjee J., Chatterjee S., Alaeen S., Berwick R., Gruebele M., Landes C.F. "DeepFusion3D: A Noise-Aware Multimodal Deep Learning Framework for Detection of Transitions between States in 3D Single-Particle Tracking." *Journal of Chemical Physics* (2027, in revision).
> Preprint: bioRxiv 2026, [doi:10.64898/2026.12.12.773559](https://doi.org/10.64898/2026.12.12.773559)
**Data deposit (model weights, training arrays, experimental data):** [10.5281/zenodo.25644999](https://doi.org/10.5281/zenodo.25644999)


---

## Overview

DeepFusion3D is a multi-branch neural network that reads a 3D single-particle trajectory in three complementary representations (time-binned voxel grid, three orthogonal KDE heatmaps, kinetic summary features) and returns per-time-bin predictions of two latent states and the transitions between them. Two paper cases are supported:

- **ADS (adsorption / desorption)** — a free diffuser (ND) switching to a confined bound state (CD).
- **FOLD (compact / extended)** — a polymer or RNA switching between unfolded and folded diffusivities.

The model is trained in two stages:

1. **Clean simulation training** — Brownian / Ornstein-Uhlenbeck trajectories with no localization noise, over a wide range of diffusion coefficients, viscosities, and rates.
2. **Noise-aware generalist retraining** — the same architecture retrained on trajectories with simulated localization noise (σ_loc 1-50 nm) matched to experimental conditions, with fixed physically motivated diffusivities (ADS: D₀=8.0, D₁=0.5 µm²/s; FOLD: D₀=8.0, D₁=2.0 µm²/s).

---

## Repository layout

```
DeepFusion3D/
├── README.md                     This file
├── LICENSE                       MIT license
├── CITATION.cff                  How to cite
├── requirements.txt              Python dependencies (pinned)
├── configs/
│   └── CHICKENBONE_GENERALIST_meta.json   Noise-aware training metadata
├── src/
│   ├── simulation/
│   │   ├── clean_simulation.py            Clean (noise-free) CTMC simulator
│   │   └── noise_aware_simulation.py      Noise-aware generalist simulator
│   ├── training/
│   │   ├── train_clean.py                 Stage 1: clean training
│   │   └── train_noise_aware.py           Stage 2: noise-aware retraining
│   ├── inference/
│   │   └── infer.py                       Load a checkpoint, predict on a trajectory
│   └── plotting/
│       └── plot_stair_multitransition.py  Figure 2-style stair plots
├── notebooks/
│   └── example_inference.ipynb            One trajectory, start to finish
├── data/
│   ├── test_sample.npz                    One small window for the example notebook
│   └── README.md                          Points to Zenodo for the full datasets
└── docs/
    └── architecture.md                    Model diagram and description
```

---

## Installation

```bash
git clone https://github.com/jagriti12/DeepFusion3D.git
cd DeepFusion3D
pip install -r requirements.txt
```

Requirements: Python 3.10+, PyTorch 2.1+, NumPy, SciPy, Matplotlib. GPU recommended for training; inference on one trajectory runs on CPU.

---

## Quickstart

### Run the example notebook (no setup beyond `pip install`)

```bash
jupyter notebook notebooks/example_inference.ipynb
```

This loads a trained checkpoint (downloaded on first run from the Zenodo deposit), feeds one 512-frame window from `data/test_sample.npz` through the pipeline, and plots the predicted state trace against the ground-truth state trace.

### Train from scratch

Stage 1 (clean):

```bash
python src/simulation/clean_simulation.py --out_dir sim_clean --n_traj 4000
python src/training/train_clean.py --parts_dir sim_clean --out_dir runs/clean_v1 \
  --bins 16 --t_bins 32 --epochs 20 --batch 32
```

Stage 2 (noise-aware retraining from a clean checkpoint):

```bash
python src/simulation/noise_aware_simulation.py --out_dir sim_noise --n_traj 4000
python src/training/train_noise_aware.py --parts_dir sim_noise --out_dir runs/generalist_v1 \
  --resume runs/clean_v1/best.pt
```

### Run inference on your own 3D trajectory

```bash
python src/inference/infer.py \
  --checkpoint runs/generalist_v1/best.pt \
  --trajectory your_trajectory.csv \
  --out predictions.npz
```

Input format: a CSV or .npz with columns `x, y, z, t` (positions in µm, time in s).

---

## Data

Code is in this repository. Large files live on Zenodo:

- Trained model checkpoints (clean, noise-aware generalist)
- Full training arrays (clean and noise-aware)
- Experimental polymer brush and RNA trajectories used in Figures 3-5

The Zenodo DOI is listed at the top of this README once the deposit is published.

---

## Citation

If you use DeepFusion3D in your work, please cite the paper (see `CITATION.cff` for machine-readable form):

```
Chatterjee J., Chatterjee S., Alaeen S., Berwick R., Gruebele M., Landes C.F.
DeepFusion3D: A Noise-Aware Multimodal Deep Learning Framework for Detection of
Transitions between States in 3D Single-Particle Tracking.
J. Chem. Phys. (in revision 2027).
```

## License

MIT (see `LICENSE`).

## Contact

Jagriti Chatterjee — jagritichatterjee1208@gmail.com
