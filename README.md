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

```python
import torch
from care_inr import CAREINR

model = CAREINR(backbone="finer")
coords = torch.rand(1024, 2) * 2 - 1
rgb = model(coords)  # (1024, 3)
```

The model defaults to seven hidden layers of width 128, a carrier coefficient of `19/64`, and 99,843 trainable parameters for RGB. The `carrier` and `residual` flags independently enable the two paths. For matched ablations, keep the backbone, seed, and initialization bound fixed across variants. The FINER backbone defaults to a first-layer weight bound of 0.3125. To reproduce the plain FINER comparison with a bound of 0.5, use `CAREINR(backbone="finer", carrier=False, residual=False, first_weight_bound=0.5)`.

## Project page

Open [docs/index.html](docs/index.html) locally to explore reconstructions across five imaging tasks. To view the page via a local web server, run

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Then open [localhost:8000](http://localhost:8000).
