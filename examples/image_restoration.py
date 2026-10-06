"""Composite Haar/TV restoration of a generated phantom or a supplied image."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from sapgm_benchmark.algorithms.validated import solve
from sapgm_benchmark.algorithms.fista import solve as scalar_fista
from sapgm_benchmark.problems.image_tv import build, unhaar


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path)
    parser.add_argument("--size", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("runs/image_restoration"))
    args = parser.parse_args()
    with TemporaryDirectory() as temporary:
        image_path = args.image
        if image_path is None:
            y, x = np.mgrid[-1 : 1 : complex(args.size), -1 : 1 : complex(args.size)]
            phantom = (x * x + 1.5 * y * y < 0.6) * 0.6 + ((x + 0.2) ** 2 + (y - 0.1) ** 2 < 0.1) * 0.3
            image_path = Path(temporary) / "phantom.png"
            Image.fromarray((255 * phantom).astype("uint8")).save(image_path)
        x0, p, target, observed, _ = build(image_path, noise=0.03, size=args.size)
        args.output.mkdir(parents=True, exist_ok=True)
        for label, method, rho in [
            ("SAPGM_50", "SAPGM_Back", 0.5),
            ("SAPGM_20", "SAPGM_Back", 0.8),
            ("APGMO", "APGMO", None),
        ]:
            result, info = solve(
                x0,
                p,
                method,
                fixed_mu=1.0,
                L_init=2.0,
                max_iter=12,
                max_total_steps=40,
                time_limit=20,
                shrink_factor=rho,
            )
            decoded = np.clip(unhaar(result.reshape(target.shape)), 0, 1)
            Image.fromarray((255 * decoded).astype("uint8")).save(args.output / f"{label}.png")
            print(label, info["termination"], [p["f11"](result), p["f22"](result)])
        result, info = scalar_fista(x0, p, [0.5, 0.5], max_iter=12, max_total_steps=40, time_limit=20)
        decoded = np.clip(unhaar(result.reshape(target.shape)), 0, 1)
        Image.fromarray((255 * decoded).astype("uint8")).save(args.output / "FISTA.png")
        print("FISTA (equal scalar weights)", info["termination"])
        for name, values in [("target", target), ("observed", observed)]:
            Image.fromarray((255 * np.clip(values, 0, 1)).astype("uint8")).save(args.output / f"{name}.png")


if __name__ == "__main__":
    main()
