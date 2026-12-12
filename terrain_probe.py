"""Measure ground ahead of the Go1 during a rollout or from a saved replay."""

import argparse
from pathlib import Path

import mujoco
import numpy as np


LOOKAHEAD_METRES = (0.25, 0.50, 0.75)
DOWN = np.array([0.0, 0.0, -1.0])
SLOW_ON_RISE_M = 0.01
RESUME_BELOW_RISE_M = 0.005
UPHILL_SPEED_MPS = 0.30


def ground_height(model, data, x, y, origin_z, terrain_groups):
    """Cast a downward ray and return the height of the first terrain hit."""
    origin = np.array([x, y, origin_z], dtype=np.float64)
    distance = mujoco.mj_ray(model, data, origin, DOWN, terrain_groups, True, -1, None)
    return origin_z - distance if distance >= 0 else np.nan


class TerrainProbe:
    """Measure terrain using a CPU model owned by the probe."""

    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        self.trunk = model.body("trunk").id
        # Ground and obstacles in this scene are collidable world-body geoms.
        terrain = (model.geom_bodyid == 0) & (
            (model.geom_contype != 0) | (model.geom_conaffinity != 0)
        )
        model.geom_group[:] = np.where(terrain, 0, 1)
        self.terrain_groups = np.zeros(mujoco.mjNGROUP, dtype=np.uint8)
        self.terrain_groups[0] = 1

    def sample(self, qpos):
        """Return ground height under the trunk and the rises ahead, in metres."""
        self.data.qpos[:] = qpos
        mujoco.mj_fwdPosition(self.model, self.data)
        x, y, z = self.data.xpos[self.trunk]
        # Project the trunk's forward axis onto the horizontal plane.
        forward_xy = self.data.xmat[self.trunk].reshape(3, 3)[:2, 0]
        heading_norm = np.linalg.norm(forward_xy)
        origin_z = z + 1.0
        under = ground_height(self.model, self.data, x, y, origin_z, self.terrain_groups)
        if heading_norm <= 1e-8:
            return under, (np.nan,) * len(LOOKAHEAD_METRES)

        heading = forward_xy / heading_norm
        rises = []
        for distance in LOOKAHEAD_METRES:
            ahead_x, ahead_y = np.array([x, y]) + distance * heading
            height = ground_height(
                self.model, self.data, ahead_x, ahead_y, origin_z, self.terrain_groups
            )
            rises.append(height - under)
        return under, tuple(rises)


def uphill_speed_active(rise_m, was_active):
    """Use separate thresholds so noisy readings don't flip the command repeatedly."""
    if not np.isfinite(rise_m):
        return was_active
    if was_active:
        return rise_m >= RESUME_BELOW_RISE_M
    return rise_m >= SLOW_ON_RISE_M


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay_dir", type=Path, help="Folder with replay.npz and replay_model.mjb")
    args = parser.parse_args()
    folder = args.replay_dir
    for filename in ("replay_model.mjb", "replay.npz"):
        if not (folder / filename).is_file():
            parser.error(f"Missing {folder / filename}. Use a saved check_forward.py replay.")

    model = mujoco.MjModel.from_binary_path(str(folder / "replay_model.mjb"))
    probe = TerrainProbe(model)
    data = probe.data
    ramp = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "practice_ramp")
    front_feet = {model.geom("FR").id, model.geom("FL").id}

    with np.load(folder / "replay.npz", allow_pickle=False) as replay:
        poses = replay["qpos"]
        fps = float(replay["fps"])
    if poses.ndim != 2 or poses.shape[1] != model.nq or len(poses) == 0:
        parser.error("Replay contains no usable poses for this model.")
    if not np.isfinite(fps) or fps <= 0:
        parser.error("Replay frame rate must be positive.")

    rows = []
    first_rise = None
    first_contact = None
    for frame, pose in enumerate(poses):
        under, rises = probe.sample(pose)
        x, y, z = data.xpos[probe.trunk]

        feet_on_ramp = ramp >= 0 and any(
            (a == ramp and b in front_feet) or (b == ramp and a in front_feet)
            for a, b in data.contact.geom[:data.ncon]
        )
        replay_time = frame / fps
        if first_rise is None and rises[-1] >= SLOW_ON_RISE_M:
            first_rise = replay_time
        if first_contact is None and feet_on_ramp:
            first_contact = replay_time
        rows.append([replay_time, x, y, z, under, *rises, int(feet_on_ramp)])

    output = folder / "terrain_probe.csv"
    np.savetxt(
        output, rows, fmt="%.6f", delimiter=",", comments="",
        header="replay_time_s,x_m,y_m,body_z_m,ground_under_m,"
               "rise_25cm_m,rise_50cm_m,rise_75cm_m,front_foot_on_ramp",
    )
    print(f"Terrain readings saved to {output}")
    if first_rise is not None:
        print(f"First rise of at least 1 cm at 75 cm ahead: {first_rise:.2f} s")
    if first_contact is not None:
        print(f"First sampled front-foot ramp contact: {first_contact:.2f} s")
    if first_rise is not None and first_contact is not None and first_rise < first_contact:
        print(f"The probe detected rising terrain {first_contact - first_rise:.2f} s before contact.")


if __name__ == "__main__":
    main()
