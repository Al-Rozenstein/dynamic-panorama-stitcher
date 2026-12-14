from typing import Dict, Tuple
import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_laplace, maximum_filter
from skimage.color import rgb2gray
from src.config import (
    DEFAULT_Y_FILTER,
    FrameFeatures,
    HARRIS_BORDER_SIZE,
    HARRIS_CORNER_RADIUS,
    HARRIS_K,
    HARRIS_THRESHOLD_PERCENT,
    LK_FB_CHECK,
    LK_FB_THRESH,
    LK_MAX_LEVEL,
    LK_WIN_SIZE,
    MAX_CORNERS,
    SIGMAS,
)


def apply_harris_corner_detector(
    frame: np.ndarray,
    k: float = HARRIS_K,
    sigma: float = 1.5,
    border_size: int = HARRIS_BORDER_SIZE,
    corner_radius: int = HARRIS_CORNER_RADIUS,
    threshold_percent: float = HARRIS_THRESHOLD_PERCENT,
    max_corners: int = MAX_CORNERS,
    y_filter: float = DEFAULT_Y_FILTER,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detects single-scale corners in a 2D image using the Harris response and NMS."""
    h, _ = frame.shape
    y0 = int(h * (1 - y_filter) / 2)
    y1 = int(h * (1 + y_filter) / 2)

    filtered_frame = frame[y0:y1, :]

    Ix = gaussian_filter(filtered_frame, sigma=sigma, order=(0, 1), mode="reflect")
    Iy = gaussian_filter(filtered_frame, sigma=sigma, order=(1, 0), mode="reflect")

    Ixx = Ix ** 2
    Ixy = Ix * Iy
    Iyy = Iy ** 2

    Sxx = gaussian_filter(Ixx, sigma=sigma, mode="reflect")
    Syy = gaussian_filter(Iyy, sigma=sigma, mode="reflect")
    Sxy = gaussian_filter(Ixy, sigma=sigma, mode="reflect")

    M_det = Sxx * Syy - Sxy ** 2
    M_trace = Sxx + Syy
    R = M_det - k * (M_trace ** 2)

    H, W = R.shape
    R[:border_size, :] = 0
    R[H - border_size :, :] = 0
    R[:, :border_size] = 0
    R[:, W - border_size :] = 0

    max_r = R.max()
    if max_r <= 0:
        return np.zeros((0, 2), dtype=np.int32), np.zeros((0,), dtype=np.float32)

    R[R < threshold_percent * max_r] = 0

    window_size = 2 * corner_radius + 1
    max_window = maximum_filter(R, size=window_size, mode="reflect")
    corner_mask = (R == max_window) & (R > 0)

    y_indices, x_indices = np.where(corner_mask)
    harris_scores = R[y_indices, x_indices]

    idx = np.argsort(harris_scores)[::-1][:max_corners]
    x_indices = x_indices[idx].astype(np.int32)
    y_indices = y_indices[idx].astype(np.int32)
    scores = harris_scores[idx]

    points = np.stack([x_indices, y_indices + y0], axis=1)
    return points, scores


def apply_harris_laplace(
    frame: np.ndarray,
    sigmas: Tuple[float, ...] = SIGMAS,
    k: float = HARRIS_K,
    max_total: int = MAX_CORNERS,
    y_filter: float = DEFAULT_Y_FILTER,
) -> Tuple[np.ndarray, np.ndarray]:
    """Detects scale-invariant keypoints via multi-scale Harris + Laplacian scale selection."""
    if frame.ndim == 3:
        I = rgb2gray(frame).astype(np.float32)
    else:
        I = frame.astype(np.float32)

    S = len(sigmas)
    log_abs = np.zeros((S, *I.shape), dtype=np.float32)
    for i, s in enumerate(sigmas):
        log_abs[i] = np.abs((s * s) * gaussian_laplace(I, sigma=s, mode="reflect"))

    candidates = []
    for i, s in enumerate(sigmas):
        pts, scores = apply_harris_corner_detector(
            I, sigma=s, k=k, max_corners=max_total, y_filter=y_filter
        )

        if 0 < i < S - 1 and len(pts) > 0:
            xs = pts[:, 0].astype(np.int32)
            ys = pts[:, 1].astype(np.int32)

            v0 = log_abs[i, ys, xs]
            vprev = log_abs[i - 1, ys, xs]
            vnext = log_abs[i + 1, ys, xs]

            keep = (v0 > vprev) & (v0 > vnext)
            if np.any(keep):
                for (x, y), h in zip(pts[keep], scores[keep]):
                    candidates.append((int(x), int(y), float(s), int(i), float(h)))

    candidates.sort(key=lambda t: t[4], reverse=True)
    candidates = candidates[:max_total]

    if not candidates:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    keypoints = np.array([[c[0], c[1], c[2], c[3]] for c in candidates], dtype=np.float32)
    scores = np.array([c[4] for c in candidates], dtype=np.float32)
    return keypoints, scores


def extract_feature_points(
    frames: np.ndarray,
    sigmas: Tuple[float, ...] = SIGMAS,
    max_total: int = MAX_CORNERS,
    y_filter: float = DEFAULT_Y_FILTER,
) -> Dict[int, FrameFeatures]:
    """Extracts Harris-Laplace keypoints for every frame in a sequence."""
    feature_points: Dict[int, FrameFeatures] = {}
    sigmas_arr = np.array(sigmas, dtype=np.float32)

    for i, frame in enumerate(frames):
        pts, scores = apply_harris_laplace(
            frame, sigmas=sigmas, max_total=max_total, y_filter=y_filter
        )
        feature_points[i] = FrameFeatures(keypoints=pts, scores=scores, sigmas=sigmas_arr)

    return feature_points


def lk_feature_match(
    frames: np.ndarray,
    feature_points: Dict[int, FrameFeatures],
    win_size: Tuple[int, int] = LK_WIN_SIZE,
    max_level: int = LK_MAX_LEVEL,
    fb_check: bool = LK_FB_CHECK,
    fb_thresh: float = LK_FB_THRESH,
) -> Dict[int, np.ndarray]:
    """Tracks keypoints across consecutive frames using pyramidal Lucas-Kanade optical flow."""
    matched: Dict[int, np.ndarray] = {}
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)

    for i in range(len(frames) - 1):
        I0 = (frames[i] * 255.0).astype(np.uint8)
        I1 = (frames[i + 1] * 255.0).astype(np.uint8)

        kp = feature_points[i].keypoints
        if kp is None or len(kp) == 0:
            matched[i] = np.zeros((0, 4), dtype=np.float32)
            continue

        p0 = kp[:, 0:2].astype(np.float32).reshape(-1, 1, 2)
        p1, st, _ = cv2.calcOpticalFlowPyrLK(
            I0, I1, p0, None, winSize=win_size, maxLevel=max_level, criteria=criteria
        )

        if p1 is None or st is None:
            matched[i] = np.zeros((0, 4), dtype=np.float32)
            continue

        st = st.reshape(-1).astype(bool)
        src = p0.reshape(-1, 2)[st]
        dst = p1.reshape(-1, 2)[st]

        if fb_check and len(src) > 0:
            p0b, stb, _ = cv2.calcOpticalFlowPyrLK(
                I1, I0, dst.reshape(-1, 1, 2), None,
                winSize=win_size, maxLevel=max_level, criteria=criteria,
            )
            if p0b is not None and stb is not None:
                stb = stb.reshape(-1).astype(bool)
                back = p0b.reshape(-1, 2)[stb]
                src2 = src[stb]
                dst2 = dst[stb]
                keep = np.linalg.norm(back - src2, axis=1) < fb_thresh
                src, dst = src2[keep], dst2[keep]

        matched[i] = np.concatenate([src, dst], axis=1).astype(np.float32)

    return matched