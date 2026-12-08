# AsLFM

Official implementation of **Asynchronous scanning light-field microscopy via sampling-aware neural mapping**.

AsLFM reconstructs time-resolved light fields from asynchronously scanned measurements. A neural field maps each spatial and temporal coordinate `(x, y, t)` to a grid of angular intensities.

## System requirements

The manuscript experiments ran on **Ubuntu 20.04.6 LTS** (Linux kernel `5.4.0-144-generic`) with **Python 3.11**, **PyTorch 2.5.1** and the **CUDA 12.4** runtime. The server had an Intel Xeon Platinum 8358 CPU, 503 GiB of RAM and eight NVIDIA A100-SXM4 GPUs with 40 GB of memory each. The figure configurations use one to four GPUs per run.

CUDA execution requires an NVIDIA GPU and a driver compatible with CUDA 12.4. Multi-GPU training uses PyTorch DistributedDataParallel with NCCL on Linux. The small demonstration below can run on a CPU and uses archived simulated measurements, so a microscope is unnecessary. [NVIDIA driver compatibility](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-toolkit-release-notes/index.html#cuda-driver).

The [Conda environment](environment.yml) specifies Python `3.11`, PyTorch `2.5.1`, `pytorch-cuda=12.4`, NumPy `>=1.26,<3`, tifffile `>=2024.8`, imagecodecs `>=2024.6`, tqdm `>=4.66`, TensorBoard `>=2.18`, setuptools and wheel. The environment leaves setuptools and wheel unpinned.

## Installation

With Git and Conda available, clone the repository and create the CUDA environment.

```bash
git clone https://github.com/JingYansen/AsLFM.git
cd AsLFM

conda env create -f environment.yml
conda activate aslfm
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

For the CPU demo on Windows, the following PowerShell commands create a virtual environment using Python 3.11. Run them from the repository root and keep the environment activated for the demo.

```powershell
python -m venv .venv
. .\.venv\Scripts\Activate.ps1
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu "torch==2.5.1+cpu" "numpy>=1.26,<3" "tifffile>=2024.8" "imagecodecs>=2024.6" "tqdm>=4.66" "tensorboard>=2.18" setuptools wheel
```

Downloading and installing the CPU packages in a fresh virtual environment took about **5 minutes** on a Windows 11 (build 26300) laptop with an Intel Core i9-13905H. Network speed and package caches affect this time. The CPU demo was tested with Python `3.11.4`, PyTorch `2.5.1+cpu`, NumPy `2.4.6`, tifffile `2026.3.3`, imagecodecs `2026.3.6`, tqdm `4.70.1` and TensorBoard `2.22.0`.

## Demo on simulated data

Download `fig3_beads_data.rar` (2.7 MB) and extract it into the repository root with a RAR-capable archive tool. It contains 19 TIFF stacks in `UNTIL_dataset/`. The demo fits one 48 × 48 crop from the first stack for one epoch. It uses all 81 angular views and all nine scan phases in the crop. [Download the Fig. 3 dataset](https://zenodo.org/records/24394983/files/fig3_beads_data.rar?download=1).

1. From the repository root, create the demo input.

   ```bash
   python -c "from pathlib import Path; import tifffile; out = Path('demo_input'); out.mkdir(exist_ok=True); scan = tifffile.imread('UNTIL_dataset/test_No0.tif'); tifffile.imwrite(out / 'test_No0.tif', scan[:, 72:120, 72:120], photometric='minisblack')"
   ```

2. Copy `config/fig3_config.py` to `config.py` at the repository root. Set these attributes inside `class Config`, keeping the other Fig. 3 settings. Use `gpu_ids = [0]` in place of `[]` when running the demo on one CUDA GPU.

   ```python
   exp_name = "fig3_demo"
   data_path = "demo_input"
   num_t_stacks = 1
   image_size = (48, 48)
   gpu_ids = []
   use_multi_gpu = False
   use_importance_sampling = False
   batch_size_per_gpu = 64
   render_batch_size = 64
   num_epochs = 1
   enable_epoch_timing = False
   ```

3. Preprocess the TIFF and fit the neural field.

   ```bash
   python preprocess_data.py
   python train.py
   ```

The demo saves 2,304 coordinate samples in `demo_input/preprocessed_data/complete_dataset.pt`, writes `best_model.pth` and `checkpoint_epoch_0.pth` under `experiments/fig3_demo/checkpoints/`, and renders a 48 × 48, unsigned 16-bit TIFF in `experiments/fig3_demo/outputs/`. The TIFF contains the central angular view `(u=4, v=4)` at the middle sampling time (`t=4`, zero-based). It can appear black after a single epoch. Use the released checkpoint below to view the trained Fig. 3 result.

On the Windows laptop described above, preparing the crop, preprocessing it, fitting one epoch and writing the outputs took about **30 seconds** on the CPU after installation and data extraction.

## Pretrained checkpoints

Download `checkpoint.rar` from Zenodo and extract the `.pth` files into `checkpoint/` at the repository root. Use each checkpoint with its matching configuration. [AsLFM datasets and checkpoints](https://doi.org/10.5281/zenodo.24394983).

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

This example writes `fig3_center_view_t0.tif`, a 192 × 192, unsigned 16-bit image. The indices `u` and `v` select a zero-based angular view, and `t` selects a zero-based sampling time. `render_sequence` writes a time series for one view, and `render_all_views_at_time` writes the angular views for a single sampling time.

## Data

Extract the archive for the figure you want to run. Each archive contains the assembled scanning light-field TIFF stacks used as input to AsLFM. [AsLFM datasets and checkpoints](https://doi.org/10.5281/zenodo.24394983).

| Figure | Data archive | Scan cycles | Spatial size | Angular grid |
| --- | --- | ---: | --- | --- |
| 3 | `fig3_beads_data.rar` | 19 | 192 × 192 | 9 × 9 |
| 4 | `fig4_naomi_data.rar` | 9 | 192 × 192 | 9 × 9 |
| 5 | `fig5_neutrophil_data.rar` | 30 | 300 × 300 | 15 × 15 |
| 6 | `fig6_neuron_data.rar` | 200 | 447 × 447 | 13 × 13 |

## Train on your data

1. Prepare one 16-bit TIFF stack per complete 3 × 3 scan cycle. Name the stacks `test_No0.tif`, `test_No1.tif`, and so on, in acquisition order. Each TIFF has shape `(angular views, height, width)` and stores one spatially interleaved image per view. With all views, page `u * num_views + v` contains angular view `(u, v)`.
2. Copy the most relevant figure configuration to `config.py` at the repository root.

   ```bash
   cp config/fig3_config.py config.py
   ```

3. Inside `class Config`, set `data_path` to the directory that directly contains the stacks, `exp_name` to a new run name, `num_t_stacks` to the number of stacks, and `image_size` to `(width, height)`. Set `num_views` to the number of angular views per axis. If you use a subset, set `view_list` to the angular indices in TIFF page order. Set `scan_X` and `scan_Y` to the nine zero-based offsets in acquisition order. The spatial samples at phase `q` occupy `x = scan_X[q] + 3i` and `y = scan_Y[q] + 3j`.
4. Set `gpu_ids = [0]` for a run on one visible GPU. For multi-GPU training on Linux, list the GPU IDs to use. With a CPU-only PyTorch build, set `gpu_ids = []` and `use_multi_gpu = False`. Adjust `batch_size_per_gpu` to fit available memory. Add `enable_epoch_timing = False` inside `class Config`. The training script requires this setting. Set it to `True` to log per-epoch training times.
5. With `use_preprocessed_data = True`, run preprocessing before training. Regenerate the preprocessed tensors when the TIFFs or the scan, image or view settings change.

   ```bash
   python preprocess_data.py
   python train.py
   ```

Preprocessed tensors are saved under `data_path/preprocessed_data/` by default. Training logs, checkpoints and validation images are written under `experiments/<exp_name>/`. To render the newly fitted field, use the single-view example above with `experiments/<exp_name>/checkpoints/best_model.pth` and `experiments/<exp_name>/config.py`.

## Reproducing manuscript light fields

Pair each figure's data archive with the corresponding configuration listed above. Keep the figure's image size, angular grid, scan order and model settings when refitting. Use the matching Zenodo checkpoint to render the released field directly. AsLFM produces completed light fields. The manuscript's volumetric reconstruction used SeReNet as a downstream step, and the results also include separate comparisons and quantitative analyses.

## License

See the [MIT License](LICENSE).
