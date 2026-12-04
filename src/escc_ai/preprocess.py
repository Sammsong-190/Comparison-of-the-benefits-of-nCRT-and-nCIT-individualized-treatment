from __future__ import annotations

import hashlib
import math

import numpy as np
import torch
import torch.nn.functional as F


TARGET_SPACING_XY_MM = 1.0
CACHE_PROTOCOL = 'box_ct_patient_square_v3'


def resample_in_plane(
    image_zyx: np.ndarray,
    mask_zyx: np.ndarray,
    spacing_xyz: tuple[float, float, float],
    target_spacing_xy_mm: float = TARGET_SPACING_XY_MM,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    """Normalize only X/Y spacing while preserving the native Z sampling."""
    if image_zyx.shape != mask_zyx.shape:
        raise ValueError(f"Image and mask shapes differ: {image_zyx.shape} != {mask_zyx.shape}")
    if target_spacing_xy_mm <= 0:
        raise ValueError("target_spacing_xy_mm must be positive")

    spacing_x, spacing_y, spacing_z = (float(value) for value in spacing_xyz)
    height, width = image_zyx.shape[1:]
    target_height = max(1, int(round(height * spacing_y / target_spacing_xy_mm)))
    target_width = max(1, int(round(width * spacing_x / target_spacing_xy_mm)))
    if target_height == height and target_width == width:
        return image_zyx.astype(np.float32, copy=False), mask_zyx, (
            target_spacing_xy_mm,
            target_spacing_xy_mm,
            spacing_z,
        )

    image_tensor = torch.from_numpy(image_zyx.astype(np.float32, copy=False)).unsqueeze(1)
    mask_tensor = torch.from_numpy(mask_zyx.astype(np.float32, copy=False)).unsqueeze(1)
    image_resampled = F.interpolate(
        image_tensor,
        size=(target_height, target_width),
        mode="bilinear",
        align_corners=False,
    ).squeeze(1).numpy()
    mask_resampled = F.interpolate(
        mask_tensor,
        size=(target_height, target_width),
        mode="nearest",
    ).squeeze(1).numpy()
    return image_resampled, mask_resampled, (
        target_spacing_xy_mm,
        target_spacing_xy_mm,
        spacing_z,
    )


def dilate_in_plane(mask: np.ndarray, spacing_xy: tuple[float, float], radius_mm: float) -> np.ndarray:
    if mask.ndim != 2:
        raise ValueError("The in-plane mask must be two-dimensional")
    dy, dx = spacing_xy[1], spacing_xy[0]
    radius_x = int(math.ceil(radius_mm / dx))
    radius_y = int(math.ceil(radius_mm / dy))
    offsets = []
    for oy in range(-radius_y, radius_y + 1):
        for ox in range(-radius_x, radius_x + 1):
            if (ox * dx) ** 2 + (oy * dy) ** 2 <= radius_mm**2:
                offsets.append((oy, ox))
    expanded = np.zeros_like(mask, dtype=bool)
    source = mask.astype(bool)
    height, width = source.shape
    for oy, ox in offsets:
        y0 = max(0, oy)
        y1 = min(height, height + oy)
        x0 = max(0, ox)
        x1 = min(width, width + ox)
        sy0 = max(0, -oy)
        sy1 = min(height, height - oy)
        sx0 = max(0, -ox)
        sx1 = min(width, width - ox)
        expanded[y0:y1, x0:x1] |= source[sy0:sy1, sx0:sx1]
    return expanded


def _square_crop_bounds(mask: np.ndarray, spacing_xy: tuple[float, float], min_side_mm: float) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        raise ValueError("The slice mask is empty")
    dy, dx = spacing_xy[1], spacing_xy[0]
    min_height = max(1, int(math.ceil(min_side_mm / dy)))
    min_width = max(1, int(math.ceil(min_side_mm / dx)))
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    side_mm = max((y1 - y0) * dy, (x1 - x0) * dx, min_side_mm)
    height = max(min_height, int(math.ceil(side_mm / dy)))
    width = max(min_width, int(math.ceil(side_mm / dx)))
    cy = 0.5 * (y0 + y1)
    cx = 0.5 * (x0 + x1)
    y0 = int(round(cy - height / 2))
    x0 = int(round(cx - width / 2))
    return y0, y0 + height, x0, x0 + width


def _crop_with_edge_pad(image: np.ndarray, bounds: tuple[int, int, int, int], mode: str = "edge") -> np.ndarray:
    y0, y1, x0, x1 = bounds
    pad_top, pad_bottom = max(0, -y0), max(0, y1 - image.shape[0])
    pad_left, pad_right = max(0, -x0), max(0, x1 - image.shape[1])
    if pad_top or pad_bottom or pad_left or pad_right:
        image = np.pad(image, ((pad_top, pad_bottom), (pad_left, pad_right)), mode=mode)
        y0, y1 = y0 + pad_top, y1 + pad_top
        x0, x1 = x0 + pad_left, x1 + pad_left
    return image[y0:y1, x0:x1]


def make_patient_cache(
    image_zyx: np.ndarray,
    mask_zyx: np.ndarray,
    spacing_xyz: tuple[float, float, float],
    radius_mm: float = 3.0,
    min_crop_mm: float = 64.0,
    output_size: int = 224,
    max_slices: int = 16,
    target_spacing_xy_mm: float = TARGET_SPACING_XY_MM,
    excluded_anatomy: np.ndarray | None = None,
    window: str = 'wide',
) -> dict:
    if window not in ('wide', 'soft'):
        raise ValueError('Expected wide or soft CT window')
    if not np.isfinite(spacing_xyz).all() or min(spacing_xyz) <= 0 or abs(spacing_xyz[2] - 5) > 0.5:
        raise ValueError("Expected an approved axial 5 mm grid; aggregate thin slices upstream")
    if excluded_anatomy is not None and (excluded_anatomy.shape != image_zyx.shape or
                                          not np.isin(excluded_anatomy, (0, 1)).all()):
        raise ValueError("Anatomy exclusions must be an aligned binary mask (1=exclude)")
    image_zyx, mask_zyx, normalized_spacing_xyz = resample_in_plane(
        image_zyx,
        mask_zyx,
        spacing_xyz,
        target_spacing_xy_mm=target_spacing_xy_mm,
    )
    spacing_xy = (normalized_spacing_xyz[0], normalized_spacing_xyz[1])
    mask_zyx = mask_zyx > 0
    ring = None
    raw_voxels = 0
    if excluded_anatomy is not None:
        exclusion = torch.from_numpy(excluded_anatomy.astype(np.float32)).unsqueeze(1)
        excluded = F.interpolate(exclusion, size=mask_zyx.shape[1:], mode="nearest").squeeze(1).bool().numpy()
        ring = np.zeros_like(mask_zyx)
        for index in np.flatnonzero(mask_zyx.any(axis=(1, 2))):
            annulus = dilate_in_plane(mask_zyx[index], spacing_xy, radius_mm) & ~mask_zyx[index]
            raw_voxels += int(annulus.sum())
            ring[index] = annulus & ~excluded[index]
    slice_indices = np.flatnonzero(mask_zyx.reshape(mask_zyx.shape[0], -1).any(axis=1))
    if len(slice_indices) == 0:
        raise ValueError("The segmentation is empty")
    lesion_slice_count = len(slice_indices)
    if max_slices < 1:
        raise ValueError('max_slices must be positive')
    expanded_footprint = dilate_in_plane(mask_zyx.any(axis=0), spacing_xy, radius_mm)
    bounds = _square_crop_bounds(expanded_footprint, spacing_xy, min_crop_mm)
    if len(slice_indices) > max_slices:
        positions = np.linspace(0, len(slice_indices) - 1, max_slices).round().astype(int)
        slice_indices = slice_indices[positions]

    tensors = []
    boxes = []
    neighbors_per_slice = []
    qc_masks = {"core": mask_zyx}
    if ring is not None:
        qc_masks["ring"] = ring
    projected = {key: [] for key in qc_masks}
    for z in slice_indices:
        channels = []
        neighbors = [int(max(0, z - 1)), int(z), int(min(image_zyx.shape[0] - 1, z + 1))]
        neighbors_per_slice.append(neighbors)
        boxes.append(list(bounds))
        for neighbor in neighbors:
            cropped = _crop_with_edge_pad(image_zyx[neighbor].astype(np.float32), bounds)
            if window == 'wide':
                cropped = np.clip(cropped, -1000.0, 1000.0) / 1000.0
            else:
                cropped = (np.clip(cropped, -160.0, 240.0) - 40.0) / 200.0
            channels.append(cropped)
        tensor = torch.from_numpy(np.stack(channels, axis=0)).unsqueeze(0)
        tensor = F.interpolate(tensor, size=(output_size, output_size), mode="bilinear", align_corners=False)
        tensors.append(tensor.squeeze(0).to(torch.float16))
        for key, volume in qc_masks.items():
            crops = np.stack([_crop_with_edge_pad(volume[index], bounds, mode="constant") for index in neighbors])
            projected[key].append(F.interpolate(torch.from_numpy(crops).float()[None],
                                  size=(output_size, output_size), mode="nearest-exact")[0].bool())
    tensor = torch.stack(tensors)
    return {
        "x": tensor,
        "qc_input_masks": {key: torch.stack(values) for key, values in projected.items()},
        "qc_grid_masks_packbits": {key: torch.from_numpy(np.packbits(value, axis=-1)) for key, value in qc_masks.items()},
        "audit": {"cache_protocol": CACHE_PROTOCOL, "lesion_slice_count": lesion_slice_count,
                  "settings": {"window": window, "max_slices": max_slices, "output_size": output_size,
                               "xy_spacing_mm": target_spacing_xy_mm, "radius_mm": radius_mm, "min_crop_mm": min_crop_mm},
                  "max_slices": max_slices, "selected_z": slice_indices.tolist(), "channel_z": neighbors_per_slice, "boxes_y0_y1_x0_x1": boxes,
                  "grid_shape_zyx": list(mask_zyx.shape), "grid_spacing_xyz": list(normalized_spacing_xyz),
                  "input_shape": list(tensor.shape), "input_dtype": str(tensor.dtype),
                  "input_sha256": hashlib.sha256(tensor.numpy().tobytes(order="C")).hexdigest(),
                  "ring_status": "evaluated" if ring is not None else "missing_anatomy",
                  "ring_retained_fraction": float(ring.sum()) / raw_voxels if raw_voxels else None},
    }


def make_patient_tensor(*args, **kwargs) -> torch.Tensor:
    return make_patient_cache(*args, **kwargs)["x"]
