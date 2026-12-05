"""Render a recorded evaluation without loading JAX or running the policy."""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mediapy as media
import mujoco
import numpy as np
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay_dir", type=Path)
    parser.add_argument("--camera", default="track")
    args = parser.parse_args()
    folder = args.replay_dir.resolve()
    for filename in ("replay_model.mjb", "replay.npz"):
        if not (folder / filename).exists():
            parser.error(f"Missing {filename}; run check_forward.py once to save the replay.")
    model = mujoco.MjModel.from_binary_path(str(folder / "replay_model.mjb"))
    model.vis.global_.offwidth = 640
    model.vis.global_.offheight = 480
    model.vis.quality.shadowsize = 1024
    data = mujoco.MjData(model)
    target = folder / "forward.mp4"
    # Keep the final file intact if encoding fails partway through a retry.
    temporary = folder / "forward.partial.mp4"
    with np.load(folder / "replay.npz", allow_pickle=False) as replay:
        with mujoco.Renderer(model, height=480, width=640) as renderer:
            with media.VideoWriter(str(temporary), shape=(480, 640),
                                   fps=float(replay["fps"])) as writer:
                fields = {k: replay[k] for k in
                          ("qpos", "qvel", "mocap_pos", "mocap_quat", "xfrc_applied")}
                for i in tqdm(range(len(fields["qpos"])), desc="Rendering"):
                    for name, values in fields.items():
                        getattr(data, name)[:] = values[i]
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera=args.camera)
                    writer.add_image(renderer.render())
    temporary.replace(target)
    print(f"Video saved: {target}")


if __name__ == "__main__":
    main()
