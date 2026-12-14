from typing import Dict, List, Optional, Tuple
import numpy as np
from src.config import RANSAC_CONFIDENCE, RANSAC_EPS, RANSAC_MAX_ITERS
from src.features import extract_feature_points, lk_feature_match


def rigid_transform_2d(
    p1: np.ndarray, p2: np.ndarray
) -> Optional[Tuple[float, float, float]]:
    """Computes (tx, ty, theta) aligning two 2D point correspondences."""
    sx1, sy1, tx1, ty1 = p1
    sx2, sy2, tx2, ty2 = p2

    v1 = np.array([sx2 - sx1, sy2 - sy1], dtype=np.float64)
    v2 = np.array([tx2 - tx1, ty2 - ty1], dtype=np.float64)

    if np.linalg.norm(v1) < 1e-6 or np.linalg.norm(v2) < 1e-6:
        return None

    cross = v1[0] * v2[1] - v1[1] * v2[0]
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    theta = float(np.arctan2(cross, dot))

    tx = float(tx1 - (sx1 * np.cos(theta) - sy1 * np.sin(theta)))
    ty = float(ty1 - (sx1 * np.sin(theta) + sy1 * np.cos(theta)))

    return tx, ty, theta


def compute_inliers(
    pairs: np.ndarray, T: Tuple[float, float, float], eps: float = RANSAC_EPS
) -> Tuple[int, np.ndarray]:
    """Evaluates Euclidean reprojection error for a rigid 2D model."""
    tx, ty, theta = T
    c, s = np.cos(theta), np.sin(theta)

    x, y = pairs[:, 0], pairs[:, 1]
    x_hat, y_hat = pairs[:, 2], pairs[:, 3]

    x_pred = x * c - y * s + tx
    y_pred = x * s + y * c + ty

    error = np.sqrt((x_hat - x_pred) ** 2 + (y_hat - y_pred) ** 2)
    inliers_mask = error < eps

    return int(np.sum(inliers_mask)), inliers_mask


def least_squares_rigid(pairs: np.ndarray) -> Tuple[float, float, float]:
    """Refines rigid 2D transformation parameters over all inliers via SVD."""
    src = pairs[:, 0:2].astype(np.float64)
    dst = pairs[:, 2:4].astype(np.float64)

    mu_src = src.mean(axis=0)
    mu_dst = dst.mean(axis=0)

    X = src - mu_src
    Y = dst - mu_dst

    H = X.T @ Y
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[1, :] *= -1
        R = Vt.T @ U.T

    t = mu_dst - R @ mu_src
    theta = float(np.arctan2(R[1, 0], R[0, 0]))
    tx, ty = float(t[0]), float(t[1])

    return tx, ty, theta


def run_ransac(
    pairs: np.ndarray,
    eps: float = RANSAC_EPS,
    max_iters: int = RANSAC_MAX_ITERS,
    confidence: float = RANSAC_CONFIDENCE,
) -> Optional[np.ndarray]:
    """Estimates a 3x3 rigid transformation matrix using adaptive 2-point RANSAC."""
    if pairs is None or len(pairs) < 2:
        return None

    best_model = None
    best_inliers_mask = None

    w = 0.5
    N = max_iters
    sample_count = 0

    while N > sample_count and sample_count < max_iters:
        sample_idx = np.random.choice(len(pairs), size=2, replace=False)
        T = rigid_transform_2d(pairs[sample_idx[0]], pairs[sample_idx[1]])

        if T is None:
            sample_count += 1
            continue

        num_inliers, inliers_mask = compute_inliers(pairs, T, eps=eps)
        w1 = num_inliers / len(pairs)

        if w1 > w:
            w1 = min(w1, 0.999999)
            w = w1
            N = int(np.ceil(np.log(1.0 - confidence) / np.log(1.0 - (w1 ** 2))))
            best_model = T
            best_inliers_mask = inliers_mask

        sample_count += 1

    if best_model is None or best_inliers_mask is None:
        return None

    inlier_pairs = pairs[best_inliers_mask]
    if len(inlier_pairs) >= 2:
        tx, ty, theta = least_squares_rigid(inlier_pairs)
    else:
        tx, ty, theta = best_model

    return np.array(
        [
            [np.cos(theta), -np.sin(theta), tx],
            [np.sin(theta), np.cos(theta), ty],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def compute_rigid_transforms(
    matched_points: Dict[int, np.ndarray]
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Computes pairwise and accumulated global rigid transformations across frames."""
    pairwise_transforms: List[np.ndarray] = []
    global_transforms: List[np.ndarray] = [np.eye(3, dtype=np.float64)]

    for frame_idx in sorted(matched_points.keys()):
        T = run_ransac(matched_points[frame_idx])
        if T is None:
            T = np.eye(3, dtype=np.float64)
        pairwise_transforms.append(T)

    for T in pairwise_transforms:
        global_transforms.append(T @ global_transforms[-1])

    return pairwise_transforms, global_transforms


def compute_correction_matrices(
    global_rigid: List[np.ndarray], ref_idx: int
) -> List[np.ndarray]:
    """Aligns frames to a reference coordinate system while preserving horizontal motion."""
    G_ref = global_rigid[ref_idx]
    corr_full = [G_ref @ np.linalg.inv(G_i) for G_i in global_rigid]

    corr_x = []
    for C in corr_full:
        tx = C[0, 2]
        corr_x.append(
            np.array(
                [
                    [1.0, 0.0, tx],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
        )
    return corr_x


def align_frames(
    frames: np.ndarray, y_filter: float = 0.5
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """Full alignment pipeline: feature extraction -> Lucas-Kanade tracking -> RANSAC."""
    feature_points = extract_feature_points(frames, y_filter=y_filter)
    matched_points = lk_feature_match(frames, feature_points)
    return compute_rigid_transforms(matched_points)