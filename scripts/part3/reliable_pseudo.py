"""Pure geometry and masked-loss primitives for reliable pseudo supervision."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def robust_upper_bound(
    values: torch.Tensor, valid: torch.Tensor | None = None
) -> torch.Tensor:
    """Median + 2.5 scaled MAD; finite values only and no learned weights."""
    selected = values.reshape(-1)
    if valid is not None:
        selected = selected[valid.reshape(-1)]
    selected = selected[torch.isfinite(selected)]
    if selected.numel() == 0:
        raise ValueError("no finite values for robust upper bound")
    median = selected.median()
    mad = (selected - median).abs().median()
    return median + 2.5 * 1.4826 * mad + torch.finfo(selected.dtype).eps


def reproject_neighbor(
    depth_ref: torch.Tensor,
    k_ref: torch.Tensor,
    w2c_ref: torch.Tensor,
    image_neighbor: torch.Tensor,
    depth_neighbor: torch.Tensor,
    k_neighbor: torch.Tensor,
    w2c_neighbor: torch.Tensor,
    depth_rtol: float = 0.05,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Warp a neighbouring RGB view into the reference using frozen R0 geometry."""
    if depth_ref.ndim != 3 or depth_ref.shape[0] != 1:
        raise ValueError("depth_ref must be [1,H,W]")
    _, height, width = depth_ref.shape
    device, dtype = depth_ref.device, depth_ref.dtype
    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing="ij",
    )
    pixels = torch.stack((xs, ys, torch.ones_like(xs)), dim=-1).reshape(-1, 3)
    rays = pixels @ torch.linalg.inv(k_ref).T
    points_ref = rays * depth_ref.reshape(-1, 1)
    points_ref_h = torch.cat(
        (points_ref, torch.ones(len(points_ref), 1, device=device, dtype=dtype)), dim=1
    )
    c2w_ref = torch.linalg.inv(w2c_ref)
    points_world = points_ref_h @ c2w_ref.T
    points_neighbor = points_world @ w2c_neighbor.T
    xyz = points_neighbor[:, :3]
    z = xyz[:, 2]
    projected = xyz @ k_neighbor.T
    u = projected[:, 0] / z.clamp_min(torch.finfo(dtype).eps)
    v = projected[:, 1] / z.clamp_min(torch.finfo(dtype).eps)
    if width == 1 or height == 1:
        raise ValueError("reprojection requires width and height greater than one")
    grid = torch.stack(
        (2 * u / (width - 1) - 1, 2 * v / (height - 1) - 1), dim=-1
    ).reshape(1, height, width, 2)
    warped = F.grid_sample(
        image_neighbor[None],
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )[0]
    sampled_depth = F.grid_sample(
        depth_neighbor[None],
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=True,
    )[0, 0]
    in_bounds = (u >= 0) & (u <= width - 1) & (v >= 0) & (v <= height - 1)
    positive = (depth_ref.reshape(-1) > 0) & (z > 0) & (sampled_depth.reshape(-1) > 0)
    scale = torch.maximum(z.abs(), sampled_depth.reshape(-1).abs()).clamp_min(
        torch.finfo(dtype).eps
    )
    depth_consistent = (z - sampled_depth.reshape(-1)).abs() <= depth_rtol * scale
    valid = (in_bounds & positive & depth_consistent & torch.isfinite(z)).reshape(
        height, width
    )
    return warped, valid


def reliability_mask(
    preservation_error: torch.Tensor,
    multiview_error: torch.Tensor,
    geometry_valid: torch.Tensor,
    *,
    preservation_bound: torch.Tensor | None = None,
    multiview_bound: torch.Tensor | None = None,
    erode: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Intersect geometry, preservation, and adjacent-view robust inliers."""
    p_bound = (
        robust_upper_bound(preservation_error, geometry_valid)
        if preservation_bound is None
        else preservation_bound
    )
    m_bound = (
        robust_upper_bound(multiview_error, geometry_valid)
        if multiview_bound is None
        else multiview_bound
    )
    mask = (
        geometry_valid
        & torch.isfinite(preservation_error)
        & torch.isfinite(multiview_error)
    )
    mask &= preservation_error <= p_bound
    mask &= multiview_error <= m_bound
    if erode:
        keep = mask.float()[None, None]
        mask = (1 - F.max_pool2d(1 - keep, kernel_size=3, stride=1, padding=1))[
            0, 0
        ].bool()
    return mask, {
        "preservation_bound": float(p_bound),
        "multiview_bound": float(m_bound),
        "geometry_fraction": float(geometry_valid.float().mean()),
        "reliable_fraction": float(mask.float().mean()),
    }


def _ssim_map(
    image1: torch.Tensor, image2: torch.Tensor, window_size: int = 11
) -> torch.Tensor:
    dtype, device = image1.dtype, image1.device
    coords = torch.arange(window_size, dtype=dtype, device=device) - window_size // 2
    gaussian = torch.exp(-(coords * coords) / (2 * 1.5**2))
    gaussian /= gaussian.sum()
    window = (gaussian[:, None] @ gaussian[None, :])[None, None]
    window = window.expand(image1.shape[0], 1, window_size, window_size).contiguous()
    a, b = image1[None], image2[None]
    mu1 = F.conv2d(a, window, padding=window_size // 2, groups=image1.shape[0])
    mu2 = F.conv2d(b, window, padding=window_size // 2, groups=image1.shape[0])
    mu1_sq, mu2_sq, mu12 = mu1.square(), mu2.square(), mu1 * mu2
    sigma1 = (
        F.conv2d(a * a, window, padding=window_size // 2, groups=image1.shape[0])
        - mu1_sq
    )
    sigma2 = (
        F.conv2d(b * b, window, padding=window_size // 2, groups=image1.shape[0])
        - mu2_sq
    )
    sigma12 = (
        F.conv2d(a * b, window, padding=window_size // 2, groups=image1.shape[0]) - mu12
    )
    result = ((2 * mu12 + 0.01**2) * (2 * sigma12 + 0.03**2)) / (
        (mu1_sq + mu2_sq + 0.01**2) * (sigma1 + sigma2 + 0.03**2)
    )
    return result[0].mean(0)


def masked_l1_ssim(
    prediction: torch.Tensor,
    target: torch.Tensor,
    mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return .85 L1 + .15 (1-SSIM), with zero residual/gradient outside mask."""
    if mask is None:
        mask = torch.ones(
            1, *prediction.shape[-2:], dtype=prediction.dtype, device=prediction.device
        )
    else:
        mask = mask.to(device=prediction.device, dtype=prediction.dtype)
    safe_prediction = prediction * mask + target * (1 - mask)
    l1 = ((safe_prediction - target).abs().mean(0) * mask[0]).mean()
    ssim_map = _ssim_map(safe_prediction, target)
    ssim = 1 - ((1 - ssim_map) * mask[0]).mean()
    return 0.85 * l1 + 0.15 * (1 - ssim), l1, ssim
