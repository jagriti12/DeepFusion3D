# data/

This folder holds **one small example window** (`test_sample.npz`, ~5 MB) that lets the notebook `../notebooks/example_inference.ipynb` run end-to-end without downloading anything.

The **full training arrays** (~20 GB) and **experimental trajectories** (~1 GB) are too large for GitHub. They live on Zenodo:

**DOI:** [10.5281/zenodo.25644999](https://doi.org/10.5281/zenodo.25644999)

### What's on Zenodo

| Folder | What it is | Size |
|--------|-----------|------|
| `checkpoints/` | Trained model weights: `best_clean.pt`, `best_generalist.pt`, plus calibration JSONs | ~2 GB |
| `training_clean/` | Clean-simulation training arrays (`TRAINSET_3D_CLEAN_arrays_partNNN.npz`) + metadata | ~10 GB |
| `training_generalist/` | Noise-aware generalist training arrays (`CHICKENBONE_GENERALIST_arrays_partNNN.npz`) + metadata | ~10 GB |
| `experimental_brush/` | Polymer brush trajectories used in Fig. 5 (3D positions, metadata) | ~0.5 GB |
| `experimental_rna/` | RNA trajectories used in Fig. 5 | ~0.5 GB |

### How to use

```python
import numpy as np
d = np.load("test_sample.npz")
print(list(d.keys()))   # ['vox', 'kde_xy', 'kde_xz', 'kde_yz', 'state_bins', 'trans_bins', 'dt_bin', 'mode']
```

### Full dataset download

```bash
# via zenodo_get
pip install zenodo-get
zenodo_get 10.5281/zenodo.25644999
```

See `../ZENODO_MANIFEST.md` (in the repo root) for the complete file list.
