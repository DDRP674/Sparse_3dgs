"""Reference-camera rendering, including OpenCV distortion without altering GT RGB.

Render a centered virtual pinhole canvas large enough to contain every sensor ray,
then resample only the prediction back to the original reference sensor pixels.
No test-image-dependent fitting, cropping, masking, or GT resampling.
"""

import numpy as np


def _undistort_points_fallback(distorted, distortion, iterations=15):
    """Invert OpenCV's 4/5-coefficient distortion when Iter bindings are absent."""
    coefficients = np.asarray(distortion, dtype=np.float64).reshape(-1)
    if coefficients.size not in (4, 5):
        raise ValueError(
            f"fallback supports 4/5 distortion coefficients, got {coefficients.size}"
        )
    k1, k2, p1, p2 = coefficients[:4]
    k3 = coefficients[4] if coefficients.size == 5 else 0.0
    original_shape = np.asarray(distorted).shape
    x0 = np.asarray(distorted, dtype=np.float64).reshape(-1, 2)
    x = x0.copy()
    for _ in range(iterations):
        xx, yy = x[:, 0], x[:, 1]
        r2 = xx * xx + yy * yy
        inverse_radial = 1.0 / (1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2)
        delta_x = 2.0 * p1 * xx * yy + p2 * (r2 + 2.0 * xx * xx)
        delta_y = p1 * (r2 + 2.0 * yy * yy) + 2.0 * p2 * xx * yy
        x[:, 0] = (x0[:, 0] - delta_x) * inverse_radial
        x[:, 1] = (x0[:, 1] - delta_y) * inverse_radial
    return x.reshape(original_shape)


def sensor_grid(K, distortion, width, height):
    import cv2

    yy, xx = np.mgrid[:height, :width]
    pixels = np.stack([xx, yy], -1).astype(np.float64)
    if hasattr(cv2, "undistortPointsIter"):
        rays = cv2.undistortPointsIter(
            pixels.reshape(-1, 1, 2),
            np.array(K, dtype=np.float64),
            np.array(distortion, dtype=np.float64),
            None,
            None,
            (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 50, 1e-12),
        ).reshape(height, width, 2)
    else:
        homogeneous = np.concatenate([pixels, np.ones((*pixels.shape[:2], 1))], -1)
        normalized = homogeneous @ np.linalg.inv(np.asarray(K, dtype=np.float64)).T
        rays = _undistort_points_fallback(
            normalized[..., :2] / normalized[..., 2:3], distortion
        )
    offsets = rays * np.array([K[0][0], K[1][1]])
    vw, vh = (2 * np.ceil(np.max(np.abs(offsets), axis=(0, 1)) + 2)).astype(int)
    # The official CUDA rasterizer maps NDC zero to (size-1)/2 pixel centers.
    xy = offsets + [(vw - 1) / 2, (vh - 1) / 2]
    grid = xy / [(vw - 1) / 2, (vh - 1) / 2] - 1
    assert np.isfinite(grid).all() and np.max(np.abs(grid)) < 1
    projected = cv2.projectPoints(
        np.concatenate([rays, np.ones((*rays.shape[:2], 1))], -1).reshape(-1, 3),
        np.zeros(3),
        np.zeros(3),
        np.array(K, dtype=np.float64),
        np.array(distortion, dtype=np.float64),
    )[0]
    max_error = float(np.max(np.abs(projected.reshape(height, width, 2) - pixels)))
    assert max_error < 1e-5, max_error
    return grid.astype(np.float32), int(vw), int(vh), max_error


def make_camera(c, image, uid, data_device="cuda"):
    import torch
    from scene.cameras import Camera
    from utils.graphics_utils import focal2fov, getProjectionMatrix

    k, c2w, w2c = map(np.array, [c["K"], c["camera_to_world"], c["world_to_camera"]])
    camera = Camera(
        image.size,
        uid,
        c2w[:3, :3],
        w2c[:3, 3],
        focal2fov(k[0, 0], c["width"]),
        focal2fov(k[1, 1], c["height"]),
        None,
        image,
        None,
        c["image_name"],
        uid,
        data_device=data_device,
    )
    if "distortion_opencv" in c:
        grid, vw, vh, error = sensor_grid(
            k, c["distortion_opencv"], c["width"], c["height"]
        )
        camera.sensor_grid_cpu = torch.from_numpy(grid)[None]
        camera.sensor_roundtrip_error_px = error
        camera.image_width, camera.image_height = vw, vh
        camera.FoVx, camera.FoVy = focal2fov(k[0, 0], vw), focal2fov(k[1, 1], vh)
        camera.projection_matrix = getProjectionMatrix(
            camera.znear, camera.zfar, camera.FoVx, camera.FoVy
        ).T.cuda()
        camera.full_proj_transform = (
            camera.world_view_transform @ camera.projection_matrix
        )
    else:
        assert np.allclose(
            k[:2, 2], [c["width"] / 2, c["height"] / 2]
        ), "Off-center camera needs explicit sensor mapping"
    return camera


def sensor_prediction(camera, prediction):
    if hasattr(camera, "sensor_grid_cpu"):
        import torch.nn.functional as F

        return F.grid_sample(
            prediction[None],
            camera.sensor_grid_cpu.to(prediction.device),
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )[0]
    return prediction
