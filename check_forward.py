"""Evaluate a saved Go1 policy on flat ground or a custom course.

Run from the Playground virtual environment. This performs no training.
"""

import argparse
from copy import copy
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("JAX_DEFAULT_MATMUL_PRECISION", "highest")

from brax.training.agents.ppo import checkpoint
from brax.training.agents.ppo import networks as ppo_networks
from brax.training import networks as brax_networks
from brax.training.acme import running_statistics
import jax
import jax.numpy as jp
import numpy as np
from mujoco_playground import locomotion
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.go1 import base as go1_base
from mujoco_playground._src.locomotion.go1 import joystick
import mujoco
from mujoco import mjx
from terrain_probe import TerrainProbe, UPHILL_SPEED_MPS, uphill_speed_active


def crossed_platform_marker(probe, marker_site, platform_geom, feet):
    """Check the robot pose and contacts from the probe's latest sample."""
    data = probe.data
    if data.xpos[probe.trunk, 0] < data.site_xpos[marker_site, 0]:
        return False
    # All four feet must be over the box footprint. At least one must touch it.
    rotation = data.geom_xmat[platform_geom].reshape(3, 3)
    foot_offsets = (data.geom_xpos[feet] - data.geom_xpos[platform_geom]) @ rotation
    if not np.all(np.abs(foot_offsets[:, :2]) <= probe.model.geom_size[platform_geom, :2]):
        return False
    return any(
        (a == platform_geom and b in feet) or (b == platform_geom and a in feet)
        for a, b in data.contact.geom[:data.ncon]
    )


def load_saved_policy(saved, observation_size, action_size):
    """Rebuild the network without Brax's null-initializer config loader bug."""
    with (saved / "ppo_network_config.json").open() as handle:
        network_config = json.load(handle)
    if action_size != network_config["action_size"]:
        raise ValueError("Checkpoint action size does not match the environment")
    kwargs = network_config["network_factory_kwargs"]
    if isinstance(kwargs.get("activation"), str):
        kwargs["activation"] = brax_networks.ACTIVATION[kwargs["activation"]]
    for name in ("policy_network_kernel_init_fn", "value_network_kernel_init_fn",
                 "q_network_kernel_init_fn", "mean_kernel_init_fn"):
        # None is a valid default: it must not be looked up as a registry key.
        if isinstance(kwargs.get(name), str):
            kwargs[name] = brax_networks.KERNEL_INITIALIZER[kwargs[name]]
    normalize = (running_statistics.normalize if network_config["normalize_observations"]
                 else lambda observation, unused: observation)
    network = ppo_networks.make_ppo_networks(
        observation_size, action_size, preprocess_observations_fn=normalize, **kwargs
    )
    params = checkpoint.load(str(saved))
    return jax.jit(ppo_networks.make_inference_fn(network)(params, deterministic=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_dir", type=Path)
    parser.add_argument("--camera", default="track", help="Model camera name (default: track)")
    parser.add_argument("--scene", type=Path, help="Custom scene XML; starts facing +X and walks straight")
    parser.add_argument("--native", action="store_true",
                        help="Evaluate a custom scene with native MuJoCo and CPU inference")
    parser.add_argument("--terrain-aware", action="store_true",
                        help="Slow down when the probe detects uphill terrain")
    parser.add_argument("--finish-line", action="store_true",
                        help="Cross the course finish line and request a stop")
    parser.add_argument("--duration", type=float, help="Simulated seconds allowed for the rollout")
    parser.add_argument("--output-dir", type=Path, help="Override the run output folder")
    parser.add_argument("--no-video", action="store_true",
                        help="Save measurements and replay without rendering a video")
    args = parser.parse_args()
    if (args.terrain_aware or args.finish_line) and not args.scene:
        parser.error("--terrain-aware and --finish-line require --scene")
    if args.native and not args.scene:
        parser.error("--native requires --scene")
    duration = args.duration if args.duration is not None else (20.0 if args.finish_line else 10.0)
    if not math.isfinite(duration) or duration <= 0.0:
        parser.error("--duration must be finite and positive")
    root = args.checkpoint_dir.resolve()
    candidates = [p for p in root.iterdir() if p.is_dir() and p.name.isdigit()]
    if not candidates:
        parser.error(f"No numbered checkpoints in {root}")
    saved = max(candidates, key=lambda p: int(p.name))
    print(f"Loading policy: {saved}", flush=True)

    config = locomotion.get_default_config("Go1JoystickFlatTerrain")
    with (root / "config.json").open() as handle:
        config.update(json.load(handle))
    if args.native:
        if config.pert_config.enable:
            parser.error("--native requires a checkpoint with simulated perturbations disabled")
        jax.config.update("jax_platforms", "cpu")
    # Command components: forward speed, sideways speed, turning speed.
    command = jp.array([0.5, 0.0, 0.0 if args.scene else 0.3])
    if args.scene:
        mjx_env.ensure_menagerie_exists()
        if args.native:
            from native_rollout import NativeJoystick
            env = NativeJoystick(args.scene.resolve(), config)
        else:
            class SceneJoystick(joystick.Joystick):
                def __init__(self):
                    go1_base.Go1Env.__init__(self, str(args.scene.resolve()), config)
                    self._post_init()
            env = SceneJoystick()
    else:
        env = locomotion.load("Go1JoystickFlatTerrain", config=config)
    probe = TerrainProbe(copy(env.mj_model)) if args.terrain_aware or args.finish_line else None
    checkpoints = []
    if args.finish_line:
        try:
            finish_site = env.mj_model.site("course_finish").id
            landing_geom = env.mj_model.geom("landing").id
            feet = [env.mj_model.geom(name).id for name in ("FR", "FL", "RR", "RL")]
        except KeyError as error:
            parser.error(f"--finish-line needs the ramp scene's marker, landing, and feet: {error}")
        if env.mj_model.geom_type[landing_geom] != mujoco.mjtGeom.mjGEOM_BOX:
            parser.error("--finish-line requires a box named landing")
        for name, platform in (("ramp", "ramp_landing"), ("stair", "stair_landing"), ("island", "island_1")):
            site = mujoco.mj_name2id(env.mj_model, mujoco.mjtObj.mjOBJ_SITE, f"{name}_checkpoint")
            if site < 0:
                continue
            geom = mujoco.mj_name2id(env.mj_model, mujoco.mjtObj.mjOBJ_GEOM, platform)
            if geom < 0 or env.mj_model.geom_type[geom] != mujoco.mjtGeom.mjGEOM_BOX:
                parser.error(f"The {name} checkpoint needs a box named {platform}")
            checkpoints.append((name, site, geom))
    num_steps = round(duration / env.dt)
    if num_steps == 0:
        parser.error(f"--duration is shorter than one simulation command step ({env.dt:g} s)")
    if args.native:
        state = env.reset(jax.random.PRNGKey(1), command)
        sizes = {name: observation.shape for name, observation in state.obs.items()}
        policy = load_saved_policy(saved, sizes, env.mj_model.nu)
        update_command = env.set_speed

        def advance(current, key):
            action, _ = policy(current.obs, key)
            following = env.step_actor(current, action)
            return following, env.get_local_linvel(following.data), env.get_gyro(following.data)[2]
    else:
        policy = load_saved_policy(saved, env.observation_size, env.action_size)
        state = jax.jit(env.reset)(jax.random.PRNGKey(1))
        if args.scene:
            # The usual reset randomizes heading. Face the obstacle along world +X.
            qpos = jp.array(env.mj_model.keyframe("home").qpos)
            qpos = qpos.at[:7].set(jp.array([0, 0, float(qpos[2]), 1, 0, 0, 0]))
            data = mjx_env.make_data(
                env.mj_model, qpos=qpos, qvel=jp.zeros(env.mjx_model.nv),
                ctrl=qpos[7:], impl=config.impl,
                naconmax=config.naconmax, njmax=config.njmax,
            )
            state = state.replace(data=mjx.forward(env.mjx_model, data))

        state.info["command"] = command
        # Keep the environment from sampling a new command during this test.
        state.info["steps_until_next_cmd"] = jp.array(1_000_000, dtype=jp.int32)
        state = state.replace(obs=env._get_obs(state.data, state.info))

        @jax.jit
        def update_command(current, forward_speed):
            current.info["command"] = current.info["command"].at[0].set(forward_speed)
            return current.replace(obs=env._get_obs(current.data, current.info))

        @jax.jit
        def advance(current, key):
            action, _ = policy(current.obs, key)
            following = env.step(current, action)
            return following, env.get_local_linvel(following.data), env.get_gyro(following.data)[2]

    speeds, turn_rates, records, frames = [], [], [], []
    start = np.asarray(state.data.qpos[:2]).copy()
    rng = jax.random.PRNGKey(2)
    requested = np.asarray(command)
    uphill = False
    forward_speed = float(requested[0])
    qpos = np.asarray(state.data.qpos)
    sample_time = 0.0
    slow_steps = 0
    reached = 0
    finish_time = None
    stop_hold_s = 1.0
    terminated = False
    if args.terrain_aware:
        print("Terrain probe enabled: 75 cm lookahead, uphill command 0.30 m/s.", flush=True)
    print(f"Testing up to {duration:g} seconds: forward={requested[0]:+.3f} m/s, "
          f"sideways={requested[1]:+.3f} m/s, turn={requested[2]:+.3f} rad/s. Compiling...",
          flush=True)
    for i in range(num_steps):
        rng, key = jax.random.split(rng)
        if probe is not None:
            under, rises = probe.sample(qpos)
            if reached < len(checkpoints):
                name, site, geom = checkpoints[reached]
                if crossed_platform_marker(probe, site, geom, feet):
                    reached += 1
                    print(f"{sample_time:.2f} s: {name} checkpoint reached.", flush=True)
            if (
                args.finish_line and finish_time is None
                and reached == len(checkpoints)
                and crossed_platform_marker(probe, finish_site, landing_geom, feet)
            ):
                finish_time = sample_time
                print(f"{finish_time:.2f} s: finish line crossed on the landing. Requesting a stop.",
                      flush=True)
            if args.terrain_aware and finish_time is None:
                uphill = uphill_speed_active(rises[-1], uphill)
            target_speed = float(requested[0])
            if finish_time is not None:
                target_speed = 0.0
            elif uphill:
                target_speed = UPHILL_SPEED_MPS
                slow_steps += 1
            if target_speed != forward_speed:
                forward_speed = target_speed
                state = update_command(state, forward_speed)
                if finish_time is None:
                    print(f"{sample_time:.2f} s: ground rise {rises[-1]:.3f} m, "
                          f"requesting {forward_speed:.2f} m/s.", flush=True)
        state, velocity, turn_rate = advance(state, key)
        velocity, qpos, turn_rate = jax.device_get((velocity, state.data.qpos, turn_rate))
        speeds.append(float(velocity[0]))
        turn_rates.append(float(turn_rate))
        step_end = float(state.data.time)
        row = [step_end, *velocity.tolist(), *qpos[:3].tolist(), float(turn_rate)]
        if probe is not None:
            row.extend([sample_time, forward_speed, under, *rises])
        if args.finish_line:
            row.append(int(finish_time is not None))
        row.extend(int(index < reached) for index in range(len(checkpoints)))
        records.append(row)
        sample_time = step_end
        if i % 2 == 0:
            # Store only fields required by the renderer, not all contact arrays.
            fields = ("qpos", "qvel", "ctrl", "time", "mocap_pos", "mocap_quat", "xfrc_applied")
            data = SimpleNamespace(**{k: np.array(jax.device_get(getattr(state.data, k)), copy=True)
                                      for k in fields})
            frames.append(SimpleNamespace(data=data))
        if bool(state.done):
            terminated = True
            print(f"Task termination at {float(state.data.time):.2f} seconds.", flush=True)
            break
        if finish_time is not None and step_end - finish_time >= stop_hold_s:
            break

    output = root.parent / ("ramp_check" if args.scene else "forward_check")
    header = "time,forward_mps,sideways_mps,vertical_mps,x,y,z,gyro_z_radps"
    if probe is not None:
        output = root.parent / "terrain_aware_check"
        header += ",probe_time_s,requested_forward_mps,ground_under_m"
        header += ",rise_25cm_m,rise_50cm_m,rise_75cm_m"
    if args.terrain_aware:
        print(f"Uphill speed requested for {slow_steps * env.dt:.2f} simulated seconds.", flush=True)
    if args.finish_line:
        output = root.parent / "ramp_course"
        header += ",finish_crossed"
        if finish_time is not None:
            print(f"Course result: crossed at {finish_time:.2f} s. "
                  f"Final horizontal speed: {np.linalg.norm(velocity[:2]):.3f} m/s.", flush=True)
        else:
            reason = "simulation terminated" if terminated else "time limit reached"
            print(f"Course result: {reason} before crossing the finish line.", flush=True)
    for name, _, _ in checkpoints:
        header += f",{name}_checkpoint_crossed"
    if args.output_dir:
        output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    np.savetxt(output / "motion.csv", records, delimiter=",", comments="", header=header)
    label = "Nominal forward speed" if probe is not None else "Requested forward speed"
    print(f"{label}: {requested[0]:.3f} m/s", flush=True)
    print(f"Mean actual forward speed: {np.mean(speeds):.3f} m/s", flush=True)
    if len(speeds) > round(2.0 / env.dt):
        print(f"Mean after first 2 seconds: {np.mean(speeds[round(2.0 / env.dt):]):.3f} m/s", flush=True)
    print(f"Requested turn rate: {requested[2]:.3f} rad/s", flush=True)
    print(f"Mean actual turn rate: {np.mean(turn_rates):.3f} rad/s", flush=True)
    if len(turn_rates) > round(2.0 / env.dt):
        print(f"Mean turn rate after first 2 seconds: {np.mean(turn_rates[round(2.0 / env.dt):]):.3f} rad/s", flush=True)
    print(f"Net horizontal displacement: {np.linalg.norm(qpos[:2] - start):.3f} m", flush=True)
    # Persist the replay before rendering so graphics failures don't lose it.
    # Use video-sized buffers instead of the environment's 4K/8K defaults.
    env.mj_model.vis.global_.offwidth = 640
    env.mj_model.vis.global_.offheight = 480
    env.mj_model.vis.quality.shadowsize = 1024
    mujoco.mj_saveModel(env.mj_model, str(output / "replay_model.mjb"))
    fields = ("qpos", "qvel", "mocap_pos", "mocap_quat", "xfrc_applied")
    np.savez_compressed(
        output / "replay.npz",
        **{k: np.stack([getattr(frame.data, k) for frame in frames]) for k in fields},
        fps=1.0 / env.dt / 2,
    )
    print(f"Measurements and replay saved in: {output}", flush=True)
    if args.no_video:
        return
    print("Releasing JAX; starting video rendering in a fresh process.", flush=True)
    renderer = Path(__file__).with_name("render_replay.py")
    # exec replaces this process, releasing its JAX/CUDA allocations before GL.
    os.execv(sys.executable, [sys.executable, str(renderer), str(output),
                             "--camera", args.camera])


if __name__ == "__main__":
    main()
