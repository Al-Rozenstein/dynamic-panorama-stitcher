from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

# Multi-scale Harris-Laplace parameters
SIGMAS: Tuple[float, ...] = (1.2, 1.7, 2.4, 3.4, 4.8)
HARRIS_K: float = 0.04
HARRIS_BORDER_SIZE: int = 16
HARRIS_CORNER_RADIUS: int = 4
HARRIS_THRESHOLD_PERCENT: float = 0.01
MAX_CORNERS: int = 300
DEFAULT_Y_FILTER: float = 0.5

# Video frame sampling
FRAME_STRIDE: int = 3

# Lucas-Kanade optical flow parameters
LK_WIN_SIZE: Tuple[int, int] = (21, 21)
LK_MAX_LEVEL: int = 3
LK_FB_CHECK: bool = True
LK_FB_THRESH: float = 1.5

# RANSAC rigid transformation parameters
RANSAC_EPS: float = 5.0
RANSAC_MAX_ITERS: int = 1000
RANSAC_CONFIDENCE: float = 0.99


@dataclass
class FrameFeatures:
    keypoints: np.ndarray  # (N, 4): x, y, sigma, level
    scores: np.ndarray     # (N,)
    sigmas: np.ndarray     # (S,)
    orientations: Optional[np.ndarray] = None
    descriptors: Optional[np.ndarray] = None