"""CARE-INR coordinate networks with FINER or SIREN activations."""

import hashlib
import math

import torch
from torch import nn


FIRST_WEIGHT_BOUND = 0.5


def _paired_uniform(tensor, family, seed, width, name):
    # The released experiments key each tensor independently. The constant 7
    # identifies the reference depth, so common layers match in depth ablations.
    key = f"paired_uniform::{family}::{seed}::{width}::7::{name}"
    tensor_seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
    generator = torch.Generator(device="cpu").manual_seed(tensor_seed)
    return torch.rand(tensor.shape, dtype=torch.float32, device="cpu", generator=generator) * 2 - 1


class CAREINR(nn.Module):
    """Coordinate MLP with optional fixed coordinate carriers and residual connections.

    Inputs have shape (..., input_dim). hidden_layers counts sine activations.
    first_weight_bound is the positive half-width of the first weight's uniform
    initialization. Both backbones default to 0.5.
    """

    def __init__(
        self,
        input_dim=2,
        output_dim=3,
        hidden_dim=128,
        hidden_layers=7,
        backbone="finer",
        omega=30.0,
        alpha=19 / 64,
        carrier=True,
        residual=True,
        output_activation="sigmoid",
        seed=0,
        first_weight_bound=FIRST_WEIGHT_BOUND,
    ):
        super().__init__()
        dimensions = (input_dim, output_dim, hidden_dim, hidden_layers)
        if any(not isinstance(size, int) or isinstance(size, bool) or size < 1 for size in dimensions):
            raise ValueError("Network dimensions must be positive integers.")
        backbone = backbone.lower()
        if backbone not in ("finer", "siren"):
            raise ValueError("backbone must be 'finer' or 'siren'.")
        if output_activation not in ("sigmoid", "identity"):
            raise ValueError("output_activation must be 'sigmoid' or 'identity'.")
        if not math.isfinite(omega) or omega <= 0 or not math.isfinite(alpha):
            raise ValueError("omega must be positive and alpha must be finite.")
        if first_weight_bound is None:
            first_weight_bound = FIRST_WEIGHT_BOUND
        if not math.isfinite(first_weight_bound) or first_weight_bound <= 0:
            raise ValueError("first_weight_bound must be positive and finite.")

        self.input_dim, self.output_dim = input_dim, output_dim
        self.hidden_dim, self.hidden_layers = hidden_dim, hidden_layers
        self.backbone, self.omega, self.alpha = backbone, float(omega), float(alpha)
        self.carrier, self.residual = bool(carrier), bool(residual)
        self.output_activation, self.seed = output_activation, int(seed)
        self.first_weight_bound = float(first_weight_bound)
        # Linear constructors also initialize weights. Preserve the caller's CPU RNG.
        with torch.random.fork_rng(devices=[]):
            widths = [input_dim] + [hidden_dim] * (hidden_layers - 1)
            self.layers = nn.ModuleList(nn.Linear(width, hidden_dim) for width in widths)
            self.final_head = nn.Linear(hidden_dim, output_dim)
            self._initialize()
        self.register_buffer("carrier_projection", self.layers[0].weight.detach().clone())

    @torch.no_grad()
    def _initialize(self):
        family = "sine" if self.backbone == "siren" else "finer"
        hidden_bound = math.sqrt(6 / self.hidden_dim) / self.omega
        root_width = math.sqrt(self.hidden_dim)

        def sample(tensor, name):
            return _paired_uniform(tensor, family, self.seed, self.hidden_dim, name)

        first = self.layers[0]
        first.weight.copy_(sample(first.weight, "first.weight") * self.first_weight_bound)
        first.bias.copy_(sample(first.bias, "first.bias") / math.sqrt(2))
        bias_bound = 1 / root_width
        for index, layer in enumerate(self.layers[1:], 1):
            layer.weight.copy_(sample(layer.weight, f"layer{index}.weight") * hidden_bound)
            layer.bias.copy_(sample(layer.bias, f"layer{index}.bias") * bias_bound)
        head = self.final_head
        head.weight.copy_(sample(head.weight, "head.weight") * hidden_bound)
        head.bias.copy_(sample(head.bias, "head.bias") / root_width)

    def _carrier_term(self, coords):
        if not self.carrier:
            return None
        # Keep the paper runs' order of operations for alpha * (coords @ W0.T).
        frequencies = self.omega * self.carrier_projection / math.tau
        phase = (math.tau * self.alpha) * (coords @ frequencies.T)
        return phase / self.omega

    def _phase(self, z, derivative="training"):
        if derivative not in ("training", "forward"):
            raise ValueError("derivative must be 'training' or 'forward'.")
        if self.backbone == "siren":
            return self.omega * z
        # FINER holds the frequency factor constant during backpropagation.
        magnitude = z.detach().abs() if derivative == "training" else z.abs()
        return self.omega * (1 + magnitude) * z

    def features(self, coords, return_all=False, *, derivative="training"):
        """Return the final hidden features or a list of features at every layer."""
        if coords.ndim == 0 or coords.shape[-1] != self.input_dim:
            raise ValueError("The final coordinate dimension does not match input_dim.")
        carrier = self._carrier_term(coords)
        states = [] if return_all else None
        h = coords
        for index, layer in enumerate(self.layers):
            z = layer(h)
            if carrier is not None:
                z = z + carrier
            branch = self._phase(z, derivative).sin()
            h = (h + branch) / math.sqrt(2) if self.residual and index > 0 else branch
            if states is not None:
                states.append(h)
        return states if states is not None else h

    def _output(self, features):
        output = self.final_head(features)
        return output.sigmoid() if self.output_activation == "sigmoid" else output

    def forward(self, coords):
        return self._output(self.features(coords))

    def mathematical_forward(self, coords):
        """Compute the same predictions with the mathematical derivative of FINER."""
        return self._output(self.features(coords, derivative="forward"))

    def config(self):
        """Return constructor arguments for saving alongside the state dictionary."""
        return {key: getattr(self, key) for key in (
            "input_dim", "output_dim", "hidden_dim", "hidden_layers", "backbone",
            "omega", "alpha", "carrier", "residual", "output_activation", "seed",
            "first_weight_bound",
        )}
