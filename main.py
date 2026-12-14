import argparse
import gc
from typing import List
import numpy as np
from PIL import Image
from src.alignment import align_frames, compute_correction_matrices
from src.config import DEFAULT_Y_FILTER, FRAME_STRIDE
from src.io_utils import load_frames_grey, load_frames_rgb, save_panorama_video
from src.stitching import build_dynamic_strip_panoramas, compute_canvas_dims


def generate_mosaic(
    input_frames_path: str,
    n_out_frames: int = 30,
    stride: int = FRAME_STRIDE,
    crop: bool = True,
    y_filter: float = DEFAULT_Y_FILTER,
) -> List[Image.Image]:
    """
    Constructs a moving-viewpoint panoramic mosaic sequence from a directory of video frames.

    Args:
        input_frames_path: Directory containing sorted frame images (.jpg/.png).
        n_out_frames: Number of viewpoint panorama frames to generate.
        stride: Temporal sampling step between input frames.
        crop: Whether to crop top/bottom 1/6 vertical margins to reduce border distortion.
        y_filter: Central vertical fraction of frame used for keypoint detection.

    Returns:
        List of PIL RGB images representing the dynamic panorama sequence.
    """
    print(input_frames_path)
    greyscale_frames = load_frames_grey(input_frames_path, every=stride)
    _, frame_h, _ = greyscale_frames.shape

    if crop:
        greyscale_frames = greyscale_frames[:, frame_h // 6 : 5 * frame_h // 6, :]

    _, global_transformations = align_frames(greyscale_frames, y_filter=y_filter)
    ref_idx = len(global_transformations) // 2

    del greyscale_frames
    gc.collect()

    rgb_frames = load_frames_rgb(input_frames_path, every=stride)
    if crop:
        frame_h = rgb_frames.shape[1]
        rgb_frames = rgb_frames[:, frame_h // 6 : 5 * frame_h // 6, :]

    corr_matrices = compute_correction_matrices(global_transformations, ref_idx)
    canvas_height, canvas_width, canvas_warp_matrices = compute_canvas_dims(
        rgb_frames, corr_matrices
    )

    panoramas = build_dynamic_strip_panoramas(
        rgb_frames, canvas_warp_matrices, canvas_height, canvas_width, n_out_frames
    )

    out_u8 = (np.clip(panoramas, 0.0, 1.0) * 255.0).astype(np.uint8)
    out_pil = [Image.fromarray(frame) for frame in out_u8]

    del rgb_frames, panoramas
    gc.collect()

    return out_pil


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dynamic Video Viewpoint Mosaicing Pipeline"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to directory containing sequential input video frames",
    )
    parser.add_argument(
        "--output",
        default="output/dynamic_panorama.mp4",
        help="Output file path (.mp4 or .gif)",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=30,
        help="Number of viewpoint frames to render across the panorama (default: 30)",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=FRAME_STRIDE,
        help=f"Frame sampling stride (default: {FRAME_STRIDE})",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=24,
        help="Output video framerate (default: 24)",
    )
    parser.add_argument(
        "--no-crop",
        action="store_true",
        help="Disable top/bottom 1/6 vertical frame cropping",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    print(f"Processing frames from '{args.input}' (stride={args.stride})...")
    mosaic_frames = generate_mosaic(
        input_frames_path=args.input,
        n_out_frames=args.frames,
        stride=args.stride,
        crop=not args.no_crop,
    )
    save_panorama_video(mosaic_frames, args.output, fps=args.fps)
    print(f"Saved {len(mosaic_frames)} panorama frames to '{args.output}'.")