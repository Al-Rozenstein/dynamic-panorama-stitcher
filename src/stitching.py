import gc
from typing import List, Tuple
import cv2
import numpy as np


def transform_corners(
    T_i_to_ref: np.ndarray, frame_height: int, frame_width: int
) -> np.ndarray:
    """Projects the active 80% horizontal frame bounds into reference coordinates."""
    top_left_x, top_left_y = 0.1 * frame_width, 0.0
    top_right_x, top_right_y = 0.9 * (frame_width - 1), 0.0
    bottom_left_x, bottom_left_y = 0.1 * frame_width, float(frame_height - 1)
    bottom_right_x, bottom_right_y = 0.9 * (frame_width - 1), float(frame_height - 1)

    corner_matrix = np.array(
        [
            [top_left_x, top_right_x, bottom_left_x, bottom_right_x],
            [top_left_y, top_right_y, bottom_left_y, bottom_right_y],
            [1.0, 1.0, 1.0, 1.0],
        ],
        dtype=np.float32,
    )

    Tc = T_i_to_ref @ corner_matrix
    return Tc[:2].T


def transform_slits(
    warp_matrices: List[np.ndarray], slits_points: np.ndarray
) -> np.ndarray:
    """Projects vertical slit x-coordinates from every frame into canvas coordinates."""
    M_stack = np.stack(warp_matrices)
    projections = M_stack @ slits_points
    return projections[:, 0, :].T


def compute_canvas_dims(
    frames: np.ndarray, corr_x: List[np.ndarray]
) -> Tuple[int, int, List[np.ndarray]]:
    """Computes global mosaic canvas dimensions and shifts origin to (0, 0)."""
    frame_height, frame_width = frames[0].shape[:2]
    all_corners = [
        transform_corners(corr_x[i], frame_height, frame_width)
        for i in range(len(frames))
    ]

    stacked_corners = np.vstack(all_corners)
    min_x, min_y = stacked_corners.min(axis=0)
    max_x, max_y = stacked_corners.max(axis=0)

    canvas_height = int(np.ceil(max_y - min_y + 1))
    canvas_width = int(np.ceil(max_x - min_x + 1))

    canvas_offset_matrix = np.array(
        [
            [1.0, 0.0, -min_x],
            [0.0, 1.0, -min_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )

    warp_matrices = [canvas_offset_matrix @ corr_x[i] for i in range(len(corr_x))]
    return canvas_height, canvas_width, warp_matrices


def stitch_vertical_strips_to_canvas(
    rgb_frames: np.ndarray,
    warp_matrices: List[np.ndarray],
    x_k_slit: np.ndarray,
    canvas_height: int,
    canvas_width: int,
    pano: np.ndarray,
    eps: float = 1e-6,
) -> np.ndarray:
    """Warps and stitches vertical strips from all frames onto a single panorama canvas."""
    num_frames = len(rgb_frames)
    order = np.argsort(x_k_slit)

    for i in range(num_frames):
        frame_i = int(order[i])
        slit_x = x_k_slit[frame_i]

        if i == 0:
            next_slit = x_k_slit[int(order[1])]
            strip_l, strip_r = int(slit_x), int((slit_x + next_slit) // 2)
        elif i == num_frames - 1:
            prev_slit = x_k_slit[int(order[i - 1])]
            strip_l, strip_r = int((prev_slit + slit_x) // 2), int(slit_x)
        else:
            prev_slit = x_k_slit[int(order[i - 1])]
            next_slit = x_k_slit[int(order[i + 1])]
            strip_l = int((prev_slit + slit_x) // 2)
            strip_r = int((slit_x + next_slit) // 2)

        strip_l = max(0, min(canvas_width, strip_l))
        strip_r = max(0, min(canvas_width, strip_r))
        strip_width = strip_r - strip_l

        if strip_width <= 0:
            continue

        M_offset = warp_matrices[frame_i].copy()
        M_offset[0, 2] -= strip_l

        frame_u8 = (rgb_frames[frame_i] * 255.0).astype(np.uint8)
        strip_warped = cv2.warpAffine(
            frame_u8,
            M_offset[:2],
            (strip_width, canvas_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        strip_warped = strip_warped.astype(np.float32) / 255.0

        valid = np.sum(strip_warped, axis=2) > eps
        dest = pano[:, strip_l:strip_r, :]
        pano[:, strip_l:strip_r, :] = np.where(valid[..., None], strip_warped, dest)

    return np.clip(pano, 0.0, 1.0)


def build_dynamic_strip_panoramas(
    rgb_frames: np.ndarray,
    warp_matrices: List[np.ndarray],
    canvas_height: int,
    canvas_width: int,
    n_out_frames: int,
) -> List[np.ndarray]:
    """Generates a sequence of moving-viewpoint panoramas across n vertical slit positions."""
    panoramas: List[np.ndarray] = []
    _, frame_height, frame_width, _ = rgb_frames.shape

    xslits = np.linspace(0.15 * frame_width, 0.85 * (frame_width - 1), n_out_frames)
    y_center = (frame_height - 1) / 2.0

    slits_points = np.ones((3, len(xslits)), dtype=np.float32)
    slits_points[0, :] = xslits
    slits_points[1, :] = y_center

    c_xslits = transform_slits(warp_matrices, slits_points)
    pano = np.zeros((canvas_height, canvas_width, 3), dtype=np.float32)

    for slit_k in c_xslits:
        pano.fill(0)
        p_k = stitch_vertical_strips_to_canvas(
            rgb_frames, warp_matrices, slit_k, canvas_height, canvas_width, pano
        )
        panoramas.append(p_k.copy())
        del p_k
        gc.collect()

    return panoramas