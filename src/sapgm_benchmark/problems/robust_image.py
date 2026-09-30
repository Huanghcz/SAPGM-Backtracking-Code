"""Robust multi-observation image restoration with smoothed L1 fidelity.

F_i(c) = mean |H_i W^{-1} c - b_i| + lambda_i ||c||_1.
The default image is generated locally; an explicit image path is optional.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from pywt import dwt2, idwt2
from scipy.fftpack import dctn
from scipy.signal import correlate2d
from skimage.filters import window
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from sapgm_benchmark.problems import grad_smooth_abs, smooth_abs


def clip01(image: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(image, dtype=float), 0.0, 1.0)


def image_to_uint8(image: np.ndarray) -> np.ndarray:
    return (clip01(image) * 255.0 + 0.5).astype(np.uint8)


def read_gray_image(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as img:
        img = img.convert("L")
        if img.size != (size, size):
            resample = getattr(Image, "Resampling", Image).BICUBIC
            img = img.resize((size, size), resample=resample)
        return np.asarray(img, dtype=float) / 255.0


def make_fallback_target(size: int) -> np.ndarray:
    yy, xx = np.mgrid[0:size, 0:size]
    x = (xx + 0.5) / size
    y = (yy + 0.5) / size
    image = np.zeros((size, size), dtype=float)
    image[((x - 0.50) / 0.28) ** 2 + ((y - 0.52) / 0.35) ** 2 <= 1.0] = 0.52
    image[((x - 0.44) / 0.15) ** 2 + ((y - 0.48) / 0.22) ** 2 <= 1.0] = 0.84
    image[(x > 0.55) & (x < 0.80) & (y > 0.23) & (y < 0.36)] = 0.68
    image[np.abs((y - 0.62) - 0.50 * (x - 0.22)) < 0.03] = 0.95
    return clip01(image)


def load_target(size: int, image_path: Path | None = None) -> tuple[np.ndarray, str]:
    if image_path is not None:
        return read_gray_image(Path(image_path), size), "user-supplied image"
    return make_fallback_target(size), "synthetic phantom"


def dwt_array(image: np.ndarray) -> np.ndarray:
    c_a, (c_h, c_v, c_d) = dwt2(np.asarray(image, dtype=float), "haar")
    return np.array([c_a, c_h, c_v, c_d], dtype=float).ravel()


def idwt_array(vector: np.ndarray, size: int) -> np.ndarray:
    half = size // 2
    c_a, c_h, c_v, c_d = np.asarray(vector, dtype=float).reshape(4, half, half)
    return idwt2((c_a, (c_h, c_v, c_d)), "haar")[:size, :size]


def gaussian_kernel(kernel_size: int, sigma: float, normalize: bool = False) -> np.ndarray:
    kernel = window(("gaussian", sigma), shape=(kernel_size, kernel_size))
    if normalize:
        kernel = kernel / max(float(np.sum(kernel)), 1e-12)
    return np.asarray(kernel, dtype=float)


def blur_image(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    return correlate2d(np.asarray(image, dtype=float), kernel, mode="same", boundary="symm")


def add_impulse_noise(
    image: np.ndarray, rng: np.random.Generator, fraction: float, scale: float
) -> np.ndarray:
    out = np.asarray(image, dtype=float).copy()
    count = int(round(fraction * out.size))
    if count <= 0:
        return out
    idx = rng.choice(out.size, size=count, replace=False)
    flat = out.ravel()
    signs = rng.choice([-1.0, 1.0], size=count)
    flat[idx] += signs * scale
    return out


def soft_threshold(vector: np.ndarray, threshold: float) -> np.ndarray:
    threshold = max(float(threshold), 0.0)
    return np.sign(vector) * np.maximum(np.abs(vector) - threshold, 0.0)


def estimate_lipschitz(kernels: tuple[np.ndarray, ...], weights: np.ndarray) -> float:
    values = []
    for kernel in kernels:
        unit = np.zeros(kernel.shape)
        unit[0, 0] = 1.0
        spectrum = dctn(kernel) / dctn(unit)
        values.append(float(np.max(np.abs(spectrum)) ** 2))
    return float(2.0 * np.dot(weights, np.asarray(values, dtype=float)))


def quality_metrics(reference: np.ndarray, restored: np.ndarray) -> tuple[float, float]:
    restored = clip01(restored)
    return (
        float(peak_signal_noise_ratio(reference, restored, data_range=1.0)),
        float(structural_similarity(reference, restored, data_range=1.0)),
    )


def image_metrics(reference: np.ndarray, restored: np.ndarray) -> dict[str, float]:
    restored = clip01(restored)
    psnr, ssim = quality_metrics(reference, restored)
    return {
        "MAE": float(np.mean(np.abs(reference - restored))),
        "RMSE": float(np.sqrt(np.mean((reference - restored) ** 2))),
        "PSNR": psnr,
        "SSIM": ssim,
        "SSIM_global": ssim,
    }


@dataclass(frozen=True)
class RobustImageData:
    target: np.ndarray
    observation_1: np.ndarray
    observation_2: np.ndarray
    display_1: np.ndarray
    display_2: np.ndarray
    fused_display: np.ndarray
    source: str
    kernel_1: np.ndarray
    kernel_2: np.ndarray


def build_problem(
    size: int = 128,
    seed: int = 2026,
    image_path: Path | None = None,
    max_iter: int = 500,
    epsilon: float = 0.0,
    lambda1: float = 2e-5,
    lambda2: float = 2e-5,
    observation_weights: tuple[float, float] = (0.50, 0.50),
    learning_rate_scale: float = 500.0,
    blur_size_1: int = 9,
    blur_sigma_1: float = 4.0,
    blur_size_2: int = 7,
    blur_sigma_2: float = 2.4,
    noise_std_1: float = 1e-3,
    noise_std_2: float = 2e-3,
    impulse_fraction_2: float = 0.015,
    impulse_scale_2: float = 0.45,
) -> tuple[dict[str, object], RobustImageData]:
    if size < 8 or size % 2 != 0:
        raise ValueError("size must be even for one-level Haar wavelet variables.")
    target, source = load_target(size=size, image_path=image_path)
    rng = np.random.default_rng(seed)
    kernel_1 = gaussian_kernel(blur_size_1, blur_sigma_1, normalize=False)
    kernel_2 = gaussian_kernel(blur_size_2, blur_sigma_2, normalize=False)

    observation_1 = blur_image(target, kernel_1) + rng.normal(0.0, noise_std_1, size=target.shape)
    observation_2 = blur_image(target, kernel_2) + rng.normal(0.0, noise_std_2, size=target.shape)
    observation_2 = add_impulse_noise(
        observation_2, rng, impulse_fraction_2, impulse_scale_2 * max(np.sum(kernel_2), 1.0)
    )

    scale_1 = max(float(np.sum(kernel_1)), 1.0)
    scale_2 = max(float(np.sum(kernel_2)), 1.0)
    display_1 = clip01(observation_1 / scale_1)
    display_2 = clip01(observation_2 / scale_2)
    fused_display = clip01(0.5 * (display_1 + display_2))

    obs_weights = np.asarray(observation_weights, dtype=float)
    obs_weights = obs_weights / max(float(np.sum(obs_weights)), 1e-12)
    kernels = (kernel_1, kernel_2)
    observations = (observation_1, observation_2)
    obs_counts = tuple(float(observation.size) for observation in observations)
    lipschitz = estimate_lipschitz(kernels, obs_weights)
    learning_rate = float(learning_rate_scale) / max(lipschitz, 1e-12)
    lambdas = np.asarray([lambda1, lambda2], dtype=float)

    def decode(x: np.ndarray) -> np.ndarray:
        return clip01(idwt_array(x, size))

    def residual(x: np.ndarray, idx: int) -> np.ndarray:
        return blur_image(idwt_array(x, size), kernels[idx]) - observations[idx]

    def f_component(x: np.ndarray, idx: int) -> float:
        return float(np.sum(np.abs(residual(x, idx))) / obs_counts[idx])

    def smoothed_component(x: np.ndarray, idx: int, mu: float) -> float:
        return float(np.sum(smooth_abs(residual(x, idx), mu)) / obs_counts[idx])

    def grad_component(x: np.ndarray, idx: int, mu: float) -> np.ndarray:
        smooth_residual_gradient = grad_smooth_abs(residual(x, idx), mu)
        return dwt_array(blur_image(smooth_residual_gradient, kernels[idx])) / obs_counts[idx]

    def subgrad_component(x: np.ndarray, idx: int) -> np.ndarray:
        return dwt_array(blur_image(np.sign(residual(x, idx)), kernels[idx])) / obs_counts[idx]

    def grad_f(x: np.ndarray, weights: np.ndarray) -> np.ndarray:
        weights = np.asarray(weights, dtype=float)
        weights = weights / max(float(np.sum(weights)), 1e-12)
        return weights[0] * grad_component(x, 0, 1e-12) + weights[1] * grad_component(x, 1, 1e-12)

    def reg_component(x: np.ndarray, idx: int) -> float:
        return float(lambdas[idx] * np.linalg.norm(x, ord=1))

    def prox_g(x: np.ndarray, step: float, weights: np.ndarray | None = None) -> np.ndarray:
        if weights is None:
            coeff = float(np.dot(obs_weights, lambdas))
        else:
            weights = np.asarray(weights, dtype=float)
            weights = weights / max(float(np.sum(weights)), 1e-12)
            coeff = float(np.dot(weights, lambdas))
        return soft_threshold(np.asarray(x, dtype=float), step * coeff)

    def f_value(x: np.ndarray, weights: np.ndarray) -> float:
        weights = np.asarray(weights, dtype=float)
        weights = weights / max(float(np.sum(weights)), 1e-12)
        return float(weights[0] * f_component(x, 0) + weights[1] * f_component(x, 1))

    def g_value(x: np.ndarray, weights: np.ndarray | None = None) -> float:
        if weights is None:
            weights = obs_weights
        weights = np.asarray(weights, dtype=float)
        weights = weights / max(float(np.sum(weights)), 1e-12)
        return float(np.dot(weights, g_vec(x)))

    def f_vec(x: np.ndarray, mu: float) -> np.ndarray:
        return np.array(
            [smoothed_component(x, 0, mu), smoothed_component(x, 1, mu)],
            dtype=float,
        )

    def g_vec(x: np.ndarray) -> np.ndarray:
        norm_x = np.linalg.norm(x, ord=1)
        return lambdas * norm_x

    def quality(x: np.ndarray) -> tuple[float, float]:
        return quality_metrics(target, decode(x))

    def subgrad_F(x: np.ndarray, idx: int) -> np.ndarray:
        return subgrad_component(x, idx) + lambdas[idx] * np.sign(x)

    x0 = dwt_array(fused_display)
    problem = {
        "name": "RobustImageWaveletL1L1",
        "size": size,
        "max_iter": int(max_iter),
        "epsilon": float(epsilon),
        "tol": float(epsilon),
        "learning_rate": learning_rate,
        "lipschitz": lipschitz,
        "objective_weights": obs_weights,
        "regularizer_weights": lambdas,
        "lambda1": float(lambda1),
        "lambda2": float(lambda2),
        "f_norm": "l1",
        "f_value": f_value,
        "grad_f": grad_f,
        "g_value": g_value,
        "prox_g": prox_g,
        "quality": quality,
        "decode": decode,
        "f_vec": f_vec,
        "jac_f": lambda x, mu: np.stack([grad_component(x, 0, mu), grad_component(x, 1, mu)]),
        "g_vec": g_vec,
        "grad_f1": lambda x, mu: grad_component(x, 0, mu),
        "grad_f2": lambda x, mu: grad_component(x, 1, mu),
        "prox_wsum_g": lambda x, weight: soft_threshold(
            np.asarray(x, dtype=float), float(np.asarray(weight).sum())
        ),
        "prox_weighted_g": lambda x, step, aggregate_weights: soft_threshold(
            np.asarray(x, dtype=float),
            step * float(np.dot(np.asarray(aggregate_weights, dtype=float), lambdas)),
        ),
        "f11": lambda x: f_component(x, 0) + reg_component(x, 0),
        "f22": lambda x: f_component(x, 1) + reg_component(x, 1),
        "subgrad_F1": lambda x: subgrad_F(x, 0),
        "subgrad_F2": lambda x: subgrad_F(x, 1),
        "objective_functions": [lambda x, i=i: f_component(x, i) + reg_component(x, i) for i in range(2)],
        "subgradient_functions": [lambda x, i=i: subgrad_F(x, i) for i in range(2)],
        "convex_components": [True, True],
        "g_coeffs": lambdas,
        "regularizer_structure": "shared_l1",
        "initial_x": x0,
        "initial_image": fused_display,
        "target": target,
        "use_best_iterate": True,
        "metadata": {
            "model": ("F_i(c)=mean |H_i W^{-1}c-b_i| + lambda_i ||c||_1, i=1,2"),
            "target_source": source,
            "size": size,
            "seed": seed,
            "f_norm": "l1",
            "lambda1": lambda1,
            "lambda2": lambda2,
            "observation_weights": tuple(float(v) for v in obs_weights),
            "learning_rate_scale": learning_rate_scale,
            "learning_rate": learning_rate,
            "lipschitz": lipschitz,
            "kernel_1_sum": float(np.sum(kernel_1)),
            "kernel_2_sum": float(np.sum(kernel_2)),
        },
    }
    data = RobustImageData(
        target=target,
        observation_1=observation_1,
        observation_2=observation_2,
        display_1=display_1,
        display_2=display_2,
        fused_display=fused_display,
        source=source,
        kernel_1=kernel_1,
        kernel_2=kernel_2,
    )
    return problem, data


def make_initial_points(
    problem: dict[str, object], data: RobustImageData, count: int, seed: int = 2026
) -> np.ndarray:
    rng = np.random.default_rng(seed + 99)
    base = np.asarray(problem["initial_x"], dtype=float)
    candidates = [
        base,
        dwt_array(data.display_1),
        dwt_array(data.display_2),
        dwt_array(data.fused_display),
    ]
    while len(candidates) < count:
        candidates.append(base + rng.normal(scale=1e-3, size=base.shape))
    return np.asarray(candidates[: max(1, count)], dtype=float)
