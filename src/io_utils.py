import os
from typing import List
import cv2
import numpy as np
from PIL import Image
from src.config import FRAME_STRIDE

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png")


def _list_sorted_frames(input_frames_path: str) -> List[str]:
    if not os.path.isdir(input_frames_path):
        raise FileNotFoundError(f"Input directory not found: {input_frames_path}")

    files = [
        f for f in sorted(os.listdir(input_frames_path))
        if f.lower().endswith(SUPPORTED_EXTENSIONS)
    ]
    if not files:
        raise ValueError(f"No image frames found in: {input_frames_path}")
    return files


def load_frames_grey(input_frames_path: str, every: int = FRAME_STRIDE) -> np.ndarray:
    """Loads video frames as normalized float32 grayscale array of shape (T, H, W)."""
    files = _list_sorted_frames(input_frames_path)
    frames_u8 = []

    for idx in range(0, len(files), every):
        path = os.path.join(input_frames_path, files[idx])
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise IOError(f"Failed to read image: {path}")
        frames_u8.append(img)

    return np.stack(frames_u8, axis=0).astype(np.float32) / 255.0


def load_frames_rgb(input_frames_path: str, every: int = FRAME_STRIDE) -> np.ndarray:
    """Loads video frames as normalized float32 RGB array of shape (T, H, W, 3)."""
    files = _list_sorted_frames(input_frames_path)
    frames_u8 = []

    for idx in range(0, len(files), every):
        path = os.path.join(input_frames_path, files[idx])
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise IOError(f"Failed to read image: {path}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        frames_u8.append(img)

    return np.stack(frames_u8, axis=0).astype(np.float32) / 255.0


def save_panorama_video(pil_frames: List[Image.Image], output_path: str, fps: int = 24) -> None:
    """Exports a list of PIL RGB panorama frames to an MP4 video or looping GIF."""
    if not pil_frames:
        raise ValueError("No panorama frames provided to save.")

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    ext = os.path.splitext(output_path)[1].lower()

    if ext == ".gif":
        duration_ms = int(1000 / fps)
        pil_frames[0].save(
            output_path,
            save_all=True,
            append_images=pil_frames[1:],
            duration=duration_ms,
            loop=0,
        )
        return

    width, height = pil_frames[0].size
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, float(fps), (width, height))

    try:
        for frame in pil_frames:
            bgr = cv2.cvtColor(np.array(frame), cv2.COLOR_RGB2BGR)
            writer.write(bgr)
    finally:
        writer.release()