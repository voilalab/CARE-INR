# CARE-INR

**CArrier REsidual Implicit Neural Representations**

Namhoon Kim, Daqian Bao, Sungwon Jeong, and Sara Fridovich-Keil · Georgia Institute of Technology

CARE-INR gives each hidden layer of a coordinate network direct access to the input coordinates. A frozen copy of the initial first-layer weights projects the coordinates once. Each layer adds this projection before its activation, and each layer after the first combines its output with the incoming features through a residual connection. Both paths reuse the backbone's trainable parameter budget.

## Fit an image

From the repository root, run

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python demo.py
```

The demo fits a 96 × 96 contour map on CPU for 500 iterations, prints the full-image PSNR, and writes `results/target.png` and `results/reconstruction.png`. To fit your own image with the SIREN backbone, run

```sh
python demo.py --image photo.png --backbone siren
```

Use `python demo.py --help` for image size, iteration count, seed, and output settings. The demo uses four hidden layers of width 64 for a quick fit.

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

The model defaults to seven hidden layers of width 128, a carrier coefficient of `19/64`, and 99,843 trainable parameters for RGB. The `carrier` and `residual` flags independently enable the two paths. For matched ablations, keep the backbone, seed, and initialization bound fixed across variants. The FINER backbone defaults to a first-layer weight bound of 0.3125. To reproduce the plain FINER comparison with a bound of 0.5, use `CAREINR(backbone="finer", carrier=False, residual=False, first_weight_bound=0.5)`.
