"""Fit one RGB image with CARE-INR and save its reconstruction."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.nn.functional import mse_loss

from care_inr import CAREINR


def coordinate_grid(height, width):
    y = 2 * torch.arange(height, dtype=torch.float32) / height - 1
    x = 2 * torch.arange(width, dtype=torch.float32) / width - 1
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), dim=-1)


def load_target(path, size):
    if path is not None:
        with Image.open(path) as image:
            target = ImageOps.exif_transpose(image).convert("RGB")
        target.thumbnail((size, size), Image.Resampling.LANCZOS)
        return target

    # A contour map with broad color gradients and thin boundaries.
    x, y = coordinate_grid(size, size).unbind(-1)
    elevation = (torch.sin(3 * x + 1.8 * y) + 0.6 * torch.cos(5 * y - x)
                 + 0.3 * torch.sin(6 * x - 4 * y) + 1.9) / 3.8
    teal = torch.tensor([0.07, 0.36, 0.42])
    sand = torch.tensor([1.0, 0.78, 0.45])
    color = torch.lerp(teal, sand, elevation.unsqueeze(-1))
    contours = (0.5 + 0.5 * torch.cos(12 * math.pi * elevation)).pow(12)
    color *= 1 - 0.55 * contours.unsqueeze(-1)
    return Image.fromarray((255 * color).round().to(torch.uint8).numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="input image (default: built-in contour map)")
    parser.add_argument("--size", type=int, default=96, help="maximum image side in pixels")
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--backbone", choices=("finer", "siren"), default="finer")
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu, cuda, or mps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("results"), help="output directory")
    args = parser.parse_args()
    if args.size < 1 or args.iterations < 1:
        parser.error("--size and --iterations must be positive")
    target_path = args.output / "target.png"
    reconstruction_path = args.output / "reconstruction.png"
    if args.image is not None and args.image.resolve() in (target_path.resolve(), reconstruction_path.resolve()):
        parser.error("choose an output directory that does not contain the input as target.png or reconstruction.png")

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    target = load_target(args.image, args.size)
    width, height = target.size
    coords = coordinate_grid(height, width).reshape(-1, 2).to(device)
    pixels = torch.from_numpy(np.array(target)).reshape(-1, 3).to(device, torch.float32) / 255

    model = CAREINR(hidden_layers=4, hidden_dim=64, backbone=args.backbone, seed=args.seed).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    sampler = torch.Generator().manual_seed(args.seed)
    for iteration in range(1, args.iterations + 1):
        if len(pixels) > 1024:
            indices = torch.randint(len(pixels), (1024,), generator=sampler).to(device)
            x, y = coords[indices], pixels[indices]
        else:
            x, y = coords, pixels
        optimizer.zero_grad(set_to_none=True)
        loss = mse_loss(model(x), y)
        loss.backward()
        optimizer.step()
        if iteration == 1 or iteration % max(1, args.iterations // 5) == 0 or iteration == args.iterations:
            print(f"Iteration {iteration:>4} | training MSE {loss.item():.6f}")

    with torch.inference_mode():
        prediction = torch.cat([model(chunk) for chunk in coords.split(8192)])
        mse = mse_loss(prediction, pixels).item()
        psnr = -10 * math.log10(mse) if mse > 0 else math.inf
        reconstruction = prediction.reshape(height, width, 3).mul(255).round().to(torch.uint8).cpu().numpy()
    args.output.mkdir(parents=True, exist_ok=True)
    target.save(target_path)
    Image.fromarray(reconstruction).save(reconstruction_path)
    print(f"Full-image PSNR: {psnr:.2f} dB ({width} x {height})")
    print(f"Saved target.png and reconstruction.png in {args.output}")


if __name__ == "__main__":
    main()
