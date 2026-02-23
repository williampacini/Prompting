from pathlib import Path

import imageio
import numpy as np


def write_video(frames: list[np.ndarray], output_dir: str | None, *, suffix: str) -> None:
    parent = Path(output_dir)
    out_path = parent / f"video_{suffix}.mp4"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(out_path, fps=30, format="FFMPEG", codec="libx264") as writer:
        for frame in frames:
            writer.append_data(np.ascontiguousarray(frame))
    print(f"Saved interaction video to {out_path} ({len(frames)} frames)")
