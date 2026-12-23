#!/usr/bin/env python3
"""Convert Real-ESRGAN official .pth weights into a fixed-tile Core ML package.

Only the RRDB architecture used by RealESRGAN_x4plus and
RealESRGAN_x4plus_anime_6B is implemented here. The state-dict key layout
matches BasicSR's RRDBNet exactly, so official weights load with strict=True.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

LOG = logging.getLogger("convert")

VARIANTS = {
    "realesrgan-x4plus": {"num_block": 23, "scale": 4},
    "realesrgan-x4plus-anime": {"num_block": 6, "scale": 4},
}


def build_rrdb_classes():
    import torch
    from torch import nn
    from torch.nn import functional as F

    class ResidualDenseBlock(nn.Module):
        def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
            super().__init__()
            self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
            self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
            self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
            self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
            self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        def forward(self, x):
            x1 = self.lrelu(self.conv1(x))
            x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
            x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
            x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
            x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
            return x5 * 0.2 + x

    class RRDB(nn.Module):
        def __init__(self, num_feat: int, num_grow_ch: int = 32):
            super().__init__()
            self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
            self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
            self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

        def forward(self, x):
            out = self.rdb1(x)
            out = self.rdb2(out)
            out = self.rdb3(out)
            return out * 0.2 + x

    class RRDBNet(nn.Module):
        def __init__(self, num_block: int):
            super().__init__()
            self.conv_first = nn.Conv2d(3, 64, 3, 1, 1)
            self.body = nn.Sequential(*[RRDB(64, 32) for _ in range(num_block)])
            self.conv_body = nn.Conv2d(64, 64, 3, 1, 1)
            self.conv_up1 = nn.Conv2d(64, 64, 3, 1, 1)
            self.conv_up2 = nn.Conv2d(64, 64, 3, 1, 1)
            self.conv_hr = nn.Conv2d(64, 64, 3, 1, 1)
            self.conv_last = nn.Conv2d(64, 3, 3, 1, 1)
            self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        def forward(self, x):
            feat = self.conv_first(x)
            body_feat = self.conv_body(self.body(feat))
            feat = feat + body_feat
            feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
            feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
            return self.conv_last(self.lrelu(self.conv_hr(feat)))

    class Denormalized(nn.Module):
        """Clamp to [0, 1] and scale to [0, 255] inside the graph.

        Core ML's ImageType output writes 8-bit pixels; doing the scale in
        the graph avoids relying on output pre-processing behavior.
        """

        def __init__(self, net: nn.Module):
            super().__init__()
            self.net = net

        def forward(self, x):
            return torch.clamp(self.net(x), 0.0, 1.0) * 255.0

    return RRDBNet, Denormalized


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    parser.add_argument("--tile", type=int, default=256)
    parser.add_argument("--precision", choices=["float16", "float32"], default="float16")
    parser.add_argument("--deployment", default="iOS16", choices=["iOS16", "iOS17", "iOS18"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def load_weights(net, weights: Path) -> None:
    import torch

    blob = torch.load(weights, map_location="cpu", weights_only=True)
    if isinstance(blob, dict):
        state = blob.get("params_ema") or blob.get("params") or blob
    else:
        state = blob

    if not isinstance(state, dict):
        raise TypeError(f"unexpected checkpoint type: {type(state)!r}")

    # Some exports wrap the network in DataParallel.
    cleaned = {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in state.items()
    }
    net.load_state_dict(cleaned, strict=True)


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    if not args.weights.is_file():
        LOG.error("weights not found: %s", args.weights)
        return 1
    if args.tile < 64 or args.tile > 512:
        LOG.error("--tile must be between 64 and 512")
        return 1

    import torch
    import coremltools as ct

    config = VARIANTS[args.variant]
    RRDBNet, Denormalized = build_rrdb_classes()
    net = RRDBNet(num_block=config["num_block"])

    LOG.info("loading %s", args.weights)
    load_weights(net, args.weights)
    net.eval()
    for parameter in net.parameters():
        parameter.requires_grad_(False)

    wrapped = Denormalized(net).eval()
    example = torch.rand(1, 3, args.tile, args.tile)

    LOG.info("tracing with fixed input %s", tuple(example.shape))
    try:
        with torch.no_grad():
            traced = torch.jit.trace(wrapped, example, strict=False)
        traced.eval()
    except Exception:
        LOG.exception("tracing failed")
        return 2

    target = getattr(ct.target, args.deployment)
    precision = (
        ct.precision.FLOAT16 if args.precision == "float16" else ct.precision.FLOAT32
    )

    LOG.info("converting to Core ML (%s, %s)", args.deployment, args.precision)
    try:
        model = ct.convert(
            traced,
            convert_to="mlprogram",
            minimum_deployment_target=target,
            compute_precision=precision,
            compute_units=ct.ComputeUnit.ALL,
            inputs=[
                ct.ImageType(
                    name="input",
                    shape=(1, 3, args.tile, args.tile),
                    scale=1 / 255.0,
                    color_layout=ct.colorlayout.RGB,
                )
            ],
            outputs=[ct.ImageType(name="output", color_layout=ct.colorlayout.RGB)],
        )
    except Exception:
        LOG.exception("Core ML conversion failed")
        return 3

    model.short_description = (
        f"Real-ESRGAN {args.variant}, {config['scale']}x super resolution"
    )
    model.author = "Converted from Real-ESRGAN (BSD-3-Clause)"
    model.version = "1.0"
    model.input_description["input"] = f"RGB image, {args.tile}x{args.tile}"
    model.output_description["output"] = (
        f"Upscaled RGB image, {args.tile * config['scale']}x{args.tile * config['scale']}"
    )
    model.user_defined_metadata["scale"] = str(config["scale"])
    model.user_defined_metadata["tile"] = str(args.tile)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(args.out))
    size = sum(path.stat().st_size for path in args.out.rglob("*") if path.is_file())
    LOG.info("wrote %s (%.1f MB)", args.out, size / 1e6)
    print(args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
