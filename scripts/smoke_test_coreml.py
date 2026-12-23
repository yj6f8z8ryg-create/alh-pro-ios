#!/usr/bin/env python3
"""Load a converted Core ML package on macOS and run one inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--tile", type=int, default=256)
    args = parser.parse_args()

    if not args.model.exists():
        print(f"model not found: {args.model}", file=sys.stderr)
        return 1

    import coremltools as ct

    model = ct.models.MLModel(str(args.model), compute_units=ct.ComputeUnit.CPU_ONLY)
    spec = model.get_spec()
    print("inputs:", [(x.name, x.type) for x in spec.description.input])
    print("outputs:", [(x.name, x.type) for x in spec.description.output])

    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, size=(args.tile, args.tile, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    result = model.predict({"input": image})

    output = result.get("output")
    if output is None:
        print("missing output feature", file=sys.stderr)
        return 2

    if isinstance(output, Image.Image):
        width, height = output.size
        print("PIL output:", width, "x", height, "mode", output.mode)
    else:
        array = np.asarray(output)
        if array.ndim == 4:
            array = array[0]
        height, width = array.shape[-2], array.shape[-1]
        print("array output:", width, "x", height, "shape", array.shape)

    expected = args.tile * 4
    if width != expected or height != expected:
        print(f"unexpected output size {width}x{height}, expected {expected}x{expected}", file=sys.stderr)
        return 3

    print("smoke test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
