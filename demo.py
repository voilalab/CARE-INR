"""Fit DIV2K 0847 or a supplied RGB image with CARE-INR or its plain backbone."""

import argparse
import math
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from care_inr import CAREINR


DIV2K_IMAGE = Path("DIV2K_valid_HR/0847.png")
WHEEL_BOX = (1092, 1386, 1220, 1514)


def coordinate_grid(height, width):
    # Use the same half-open grid and float32 rounding as the DIV2K runs.
    y = torch.from_numpy(np.linspace(-1, 1, height, endpoint=False, dtype=np.float32))
    x = torch.from_numpy(np.linspace(-1, 1, width, endpoint=False, dtype=np.float32))
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), dim=-1)


def backward_image_mse(model, coords, pixels, chunk_size=65_536):
    total = pixels.new_zeros(())
    for start in range(0, len(pixels), chunk_size):
        stop = start + chunk_size
        squared_error = (model(coords[start:stop]) - pixels[start:stop]).square().sum()
        loss = squared_error / pixels.numel()
        loss.backward()
        total += loss.detach()
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=DIV2K_IMAGE, help=f"input image (default: {DIV2K_IMAGE})")
    parser.add_argument("--size", type=int, help="optional maximum image side in pixels (default: native resolution)")
    parser.add_argument("--iterations", type=int, default=4_000, help="training iterations (default: 4000)")
    parser.add_argument("--backbone", choices=("finer", "siren"), default="finer")
    parser.add_argument("--plain", action="store_true", help="fit the backbone with both carrier and residual paths disabled")
    parser.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu, cuda, or mps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, help="output directory (default: results/<model>)")
    args = parser.parse_args()
    if (args.size is not None and args.size < 1) or args.iterations < 1:
        parser.error("--size and --iterations must be positive")
    if not args.image.is_file():
        parser.error(f"missing {args.image}. Extract {DIV2K_IMAGE} from the DIV2K validation HR archive or pass --image PATH.")
    model_name = args.backbone if args.plain else f"care-inr-{args.backbone}"
    output = args.output or Path("results") / model_name
    target_path = output / "target.png"
    reconstruction_path = output / "reconstruction.png"
    if args.image.resolve() in (target_path.resolve(), reconstruction_path.resolve()):
        parser.error("choose an output directory that does not contain the input as target.png or reconstruction.png")

    device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    elif device.type == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    with Image.open(args.image) as image:
        target = ImageOps.exif_transpose(image).convert("RGB")
    if args.size:
        target.thumbnail((args.size, args.size), Image.Resampling.LANCZOS)
    width, height = target.size
    coords = coordinate_grid(height, width).reshape(-1, 2).to(device)
    pixels = torch.from_numpy(np.asarray(target).astype(np.float32) / 255).reshape(-1, 3).to(device)

    model = CAREINR(backbone=args.backbone, seed=args.seed, carrier=not args.plain, residual=not args.plain).to(device)
    print(f"{model_name}, {width} x {height}, seed {args.seed}, {model.hidden_layers} hidden layers, "
          f"width {model.hidden_dim}, first weight bound {model.first_weight_bound:g}, "
          f"{args.iterations:,} iterations")
    start_lr, end_lr = 1e-4, 1e-5
    schedule_iterations = 20_000
    optimizer = torch.optim.Adam(model.parameters(), lr=start_lr)
    for iteration in range(1, args.iterations + 1):
        phase = math.pi * min(iteration - 1, schedule_iterations - 1) / (schedule_iterations - 1)
        optimizer.param_groups[0]["lr"] = end_lr + 0.5 * (start_lr - end_lr) * (1 + math.cos(phase))
        optimizer.zero_grad(set_to_none=True)
        loss = backward_image_mse(model, coords, pixels)
        optimizer.step()
        if iteration == 1 or iteration % max(1, args.iterations // 5) == 0 or iteration == args.iterations:
            print(f"Iteration {iteration:>4} | training MSE {loss.item():.6f}")

    with torch.inference_mode():
        prediction = torch.cat([model(chunk).cpu() for chunk in coords.split(65_536)])
        mse = (prediction.double() - pixels.cpu().double()).square().mean().item()
        psnr = -10 * math.log10(mse) if mse > 0 else math.inf
        reconstruction = prediction.reshape(height, width, 3).mul(255).round().to(torch.uint8).cpu().numpy()
    output.mkdir(parents=True, exist_ok=True)
    target.save(target_path)
    result = Image.fromarray(reconstruction)
    result.save(reconstruction_path)
    if args.image.name == DIV2K_IMAGE.name and target.size == (1356, 2040):
        result.crop(WHEEL_BOX).save(output / "wheel.png")
    print(f"Full-image PSNR: {psnr:.2f} dB ({width} x {height})")
    print(f"Saved results in {output}")


if __name__ == "__main__":
    main()
