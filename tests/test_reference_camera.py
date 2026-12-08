import unittest

import numpy as np

from scripts.reference_camera import _undistort_points_fallback


class ReferenceCameraTests(unittest.TestCase):
    def test_fallback_inverts_opencv_five_coefficient_distortion(self):
        distortion = np.array(
            [0.0362602265, -0.3532330077, 0.0003256378, 0.0002175589, 0.0]
        )
        undistorted = np.array(
            [[-0.45, -0.30], [0.42, -0.29], [-0.44, 0.31], [0.43, 0.30], [0.0, 0.0]],
            dtype=np.float64,
        )
        x, y = undistorted.T
        k1, k2, p1, p2, k3 = distortion
        r2 = x * x + y * y
        radial = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
        distorted = np.column_stack(
            [
                x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y,
            ]
        )
        recovered = _undistort_points_fallback(distorted, distortion)
        np.testing.assert_allclose(recovered, undistorted, atol=1e-10, rtol=0)


if __name__ == "__main__":
    unittest.main()
