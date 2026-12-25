# CARE-INR

**CArrier REsidual Implicit Neural Representations**

Namhoon Kim, Daqian Bao, Sungwon Jeong, and Sara Fridovich-Keil · Georgia Institute of Technology

CARE-INR gives each hidden layer of a coordinate network direct access to the input coordinates. A frozen copy of the initial first-layer weights projects the coordinates once. Each layer adds this projection before its activation, and each layer after the first combines its output with the incoming features through a residual connection. Both paths reuse the backbone's trainable parameter budget.

[Project page](https://voilalab.github.io/CARE-INR/) · [Compare reconstructions](https://voilalab.github.io/CARE-INR/#care-comparisons)

## Reproduce the DIV2K 0847 wheel-spoke comparison

The demo fits the original 1,356 × 2,040 RGB image. The PSNR values below are measured on the entire image before PNG export. The 128 × 128 wheel crop on the project page starts at pixel `(1092, 1386)`, measured from the top left.

| Model | Full-image PSNR from the paper run | Output directory |
| --- | ---: | --- |
| FINER | 25.93 dB | `results/finer/` |
| CARE-INR (FINER) | 26.61 dB | `results/care-inr-finer/` |

Download the [validation HR archive](https://data.vision.ee.ethz.ch/cvl/DIV2K/DIV2K_valid_HR.zip) from the [DIV2K dataset](https://data.vision.ee.ethz.ch/cvl/DIV2K/). Place the archive in the repository root and run

```sh
unzip DIV2K_valid_HR.zip DIV2K_valid_HR/0847.png
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

# FINER
python demo.py --plain --device cuda
# CARE-INR (FINER)
python demo.py --device cuda
```

Both commands use seed 0, the same initial trainable weights, seven hidden layers of width 128, and all pixels at every iteration. Training uses the first 4,000 iterations of a 20,000-iteration Adam cosine learning rate schedule from `1e-4` to `1e-5`. The `--plain` flag disables both carrier and residual paths. Each model saves `target.png`, `reconstruction.png`, and `wheel.png` in its own output directory.

For this image, the paper runs used an NVIDIA RTX A6000 for FINER and an RTX 6000 Ada for CARE-INR. Results can vary slightly with hardware and PyTorch version.

To fit another image with the SIREN backbone, run

```sh
python demo.py --image photo.png --backbone siren
```

Omit `--device cuda` to run on CPU. Use `python demo.py --help` to override the image size, iteration count, seed, or output directory.

## Use the model

For image fitting, each pixel has a fixed `(x, y)` coordinate on an evenly spaced grid in `[-1, 1)` along both axes. The target RGB values are scaled to `[0, 1]`.

```python
import torch
from care_inr import CAREINR

model = CAREINR(backbone="finer")
height, width = 32, 48
y = 2 * torch.arange(height, dtype=torch.float32) / height - 1
x = 2 * torch.arange(width, dtype=torch.float32) / width - 1
yy, xx = torch.meshgrid(y, x, indexing="ij")
coords = torch.stack((xx, yy), dim=-1)
rgb = model(coords)  # (height, width, 3)
```

The model defaults to seven hidden layers of width 128, a carrier coefficient of `19/64`, and 99,843 trainable parameters for RGB. The `carrier` and `residual` flags independently enable the two paths.

## FINER comparison in the paper

Both FINER and CARE-INR (FINER) initialize the weights of the first layer uniformly in `[-0.5, 0.5]`, the default range for FINER and SIREN. In Table 1, mean PSNR on CT with 25 views is **28.97 dB for FINER** and **31.56 dB for CARE-INR** across ten slices with three seeds per slice.

```python
plain = CAREINR(backbone="finer", seed=0, carrier=False, residual=False)
care = CAREINR(backbone="finer", seed=0)
```

With the same seed and bound, the two models start with identical trainable weights and biases.
