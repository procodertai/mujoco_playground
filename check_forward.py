"""Evaluate a saved Go1 policy at the fixed command specified below.

Run from the Playground virtual environment. This performs no training.
"""

import argparse
import json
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
    args = parser.parse_args()
    root = args.checkpoint_dir.resolve()
    candidates = [p for p in root.iterdir() if p.is_dir() and p.name.isdigit()]
    if not candidates:
        parser.error(f"No numbered checkpoints in {root}")
    saved = max(candidates, key=lambda p: int(p.name))
    print(f"Loading policy: {saved}", flush=True)

    config = locomotion.get_default_config("Go1JoystickFlatTerrain")
    with (root / "config.json").open() as handle:
        config.update(json.load(handle))
    if args.scene:
        class SceneJoystick(joystick.Joystick):
            def __init__(self):
                go1_base.Go1Env.__init__(self, str(args.scene.resolve()), config)
                self._post_init()
        env = SceneJoystick()
    else:
        env = locomotion.load("Go1JoystickFlatTerrain", config=config)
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

    # Command components: forward speed, sideways speed, turning speed.
    command = jp.array([0.5, 0.0, 0.3])
    if args.scene:
        command = jp.array([0.5, 0.0, 0.0])
    state.info["command"] = command
    # Keep the environment from sampling a new command during this test.
    state.info["steps_until_next_cmd"] = jp.array(1_000_000, dtype=jp.int32)
    # The policy must observe the new command before choosing its first action.
    state = state.replace(obs=env._get_obs(state.data, state.info))

    @jax.jit
    def advance(current, key):
        action, _ = policy(current.obs, key)
        following = env.step(current, action)
        # Match the task's turning reward: gyro z is body yaw angular speed.
        return following, env.get_local_linvel(following.data), env.get_gyro(following.data)[2]

    speeds, turn_rates, records, frames = [], [], [], []
    start = np.asarray(state.data.qpos[:2]).copy()
    rng = jax.random.PRNGKey(2)
    requested = np.asarray(command)
    print(f"Testing 10 seconds: forward={requested[0]:+.3f} m/s, "
          f"sideways={requested[1]:+.3f} m/s, turn={requested[2]:+.3f} rad/s. Compiling...",
          flush=True)
    for i in range(round(10.0 / env.dt)):
        rng, key = jax.random.split(rng)
        state, velocity, turn_rate = advance(state, key)
        velocity, qpos, turn_rate = jax.device_get((velocity, state.data.qpos, turn_rate))
        speeds.append(float(velocity[0]))
        turn_rates.append(float(turn_rate))
        records.append([float(state.data.time), *velocity.tolist(), *qpos[:3].tolist(), float(turn_rate)])
        if i % 2 == 0:
            # Store only fields required by the renderer, not all contact arrays.
            fields = ("qpos", "qvel", "ctrl", "time", "mocap_pos", "mocap_quat", "xfrc_applied")
            data = SimpleNamespace(**{k: jax.device_get(getattr(state.data, k)) for k in fields})
            frames.append(SimpleNamespace(data=data))
        if bool(state.done):
            print(f"Task termination at {float(state.data.time):.2f} seconds.", flush=True)
            break

    output = root.parent / ("ramp_check" if args.scene else "forward_check")
    output.mkdir(exist_ok=True)
    np.savetxt(output / "motion.csv", records, delimiter=",", comments="",
               header="time,forward_mps,sideways_mps,vertical_mps,x,y,z,gyro_z_radps")
    print(f"Requested forward speed: {requested[0]:.3f} m/s", flush=True)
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
    print("Releasing JAX; starting video rendering in a fresh process.", flush=True)
    renderer = Path(__file__).with_name("render_replay.py")
    # exec replaces this process, releasing its JAX/CUDA allocations before GL.
    os.execv(sys.executable, [sys.executable, str(renderer), str(output),
                             "--camera", args.camera])


if __name__ == "__main__":
    main()
