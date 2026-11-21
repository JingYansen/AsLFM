# AsLFM

Official implementation of **Asynchronous scanning light-field microscopy via sampling-aware neural mapping**.

AsLFM reconstructs time-resolved light fields from asynchronously scanned measurements. A neural field maps each spatial and temporal coordinate `(x, y, t)` to a grid of angular intensities.

## Installation

The supplied Conda environment uses Python 3.11, PyTorch 2.5.1, and CUDA 12.4.

```bash
git clone https://github.com/JingYansen/AsLFM.git
cd AsLFM

conda env create -f environment.yml
conda activate aslfm
```

## Pretrained checkpoints

Download the pretrained checkpoints from [Zenodo](https://doi.org/10.5281/zenodo.24394983).

After downloading the pretrained weights, place the `.pth` files in a local `checkpoint/` directory at the repository root. Use each checkpoint with its matching configuration.

| Figure | Configuration | Checkpoint |
| --- | --- | --- |
| 3 | [fig3_config.py](config/fig3_config.py) | `fig3_beads.pth` |
| 4 | [fig4_config.py](config/fig4_config.py) | `fig4_naomi.pth` |
| 5 | [fig5_config.py](config/fig5_config.py) | `fig5_neutrophil.pth` |
| 6 | [fig6_config.py](config/fig6_config.py) | `fig6_neuron.pth` |

### Render a single view

Rendering from a checkpoint does not require the raw training data. Run the following from the repository root in a Python session with the environment activated.

```python
import tifffile
import torch

from render import LightFieldRenderer

renderer = LightFieldRenderer(
    model_path="checkpoint/fig3_beads.pth",
    config_path="config/fig3_config.py",
    device="cuda:0" if torch.cuda.is_available() else "cpu",
)
frame = renderer.render_full_frame(u=4, v=4, t=0)
tifffile.imwrite("fig3_center_view_t0.tif", frame)
```

The indices `u` and `v` select a zero-based angular view, and `t` selects a zero-based time point. `render_sequence` writes a time series for one view, and `render_all_views_at_time` writes the angular views for a single time point.

## Data

Download the AsLFM datasets from [Zenodo](https://doi.org/10.5281/zenodo.24394983).

The training scripts look for TIFF stacks named `test_No*.tif` directly under `data_path` and sort them by their numeric identifiers. Keep the acquisition and angular-view settings from the matching figure configuration.

## Train on your data

1. Copy the desired figure configuration to `config.py` at the repository root. For example, on Bash:

   ```bash
   cp config/fig3_config.py config.py
   ```

2. In `config.py`, set `data_path` to the directory containing the input TIFF stacks and set `exp_name` to a name for the run. Adjust `gpu_ids` and `use_multi_gpu` for your machine.
3. If `use_preprocessed_data` is enabled, run preprocessing once. Then start training.

   ```bash
   python preprocess_data.py
   python train.py
   ```

Preprocessed tensors are saved under `data_path/preprocessed_data/` by default. Training logs, checkpoints, and validation outputs are written under `experiments/<exp_name>/`.

## License

See the [MIT License](LICENSE).
