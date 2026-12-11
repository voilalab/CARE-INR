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

The demo fits a 96 × 96 contour map on CPU using the paper's CARE-INR (FINER) model with seven hidden layers of width 128. As in the image compression experiments, each Adam iteration uses all pixels. Training uses the first 4,000 iterations of a 20,000-iteration cosine learning rate schedule from `1e-4` to `1e-5`. The demo prints full-image PSNR and writes `results/target.png` and `results/reconstruction.png`. To fit your own image with the SIREN backbone, run

```sh
python demo.py --image photo.png --backbone siren
```

Use `python demo.py --help` for image size, iteration count, device, seed, and output settings.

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

Table 1 uses the same first-layer weight initialization for plain FINER and CARE-INR (FINER). We tuned the uniform bound for this network configuration and used `first_weight_bound=0.3125` for both models. On 25-view CT, mean PSNR was **29.43 dB for FINER** and **32.28 dB for CARE-INR** across ten slices, with three seeds per slice.

```python
plain = CAREINR(backbone="finer", seed=0, carrier=False, residual=False)
care = CAREINR(backbone="finer", seed=0)
```

With the same seed and bound, the two models start with identical trainable weights and biases.
