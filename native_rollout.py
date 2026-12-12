"""Evaluate the Go1 actor using native MuJoCo physics and CPU inference."""

from types import SimpleNamespace
from typing import NamedTuple

import jax
import jax.numpy as jp
import mujoco
import numpy as np
from mujoco_playground._src import mjx_env
from mujoco_playground._src.locomotion.go1 import base, joystick


class Observations(NamedTuple):
    sensordata: np.ndarray
    site_xmat: np.ndarray
    qpos: np.ndarray
    qvel: np.ndarray
    actuator_force: np.ndarray
    xfrc_applied: np.ndarray


class NativeJoystick(joystick.Joystick):
    def __init__(self, scene, config):
        mjx_env.MjxEnv.__init__(self, config)
        self._mj_model = base.load_model(scene, config, base.get_assets())
        self._xml_path = scene
        self._imu_site_id = self.mj_model.site("imu").id
        self._post_init()
        self._observe = jax.jit(self._observe)

    def _observe(self, data, rng, last_act, command):
        # The deployed actor reads only the `state` observation.
        info = {"rng": rng, "last_act": last_act, "command": command,
                "last_contact": jp.zeros(4, dtype=bool), "feet_air_time": jp.zeros(4),
                "steps_since_last_pert": 0, "steps_until_next_pert": 1}
        observation = self._get_obs(data, info)
        return observation, info["rng"]

    def observe(self, state):
        values = [np.asarray(getattr(state.data, key), dtype=np.float32) for key in Observations._fields]
        values[1] = values[1].reshape(-1, 3, 3)
        state.obs, state.rng = self._observe(Observations(*values), state.rng, state.last_act, state.command)

    def reset(self, rng, command):
        data = mujoco.MjData(self.mj_model)
        mujoco.mj_resetDataKeyframe(self.mj_model, data, self.mj_model.key("home").id)
        data.qpos[:2] = 0
        data.qpos[3:7] = (1, 0, 0, 0)
        mujoco.mj_forward(self.mj_model, data)
        # Keep the observation-noise sequence aligned with the MJX reset.
        for count in (2, 2, 2, 4, 3):
            rng = jax.random.split(rng, count)[0]
        state = SimpleNamespace(data=data, rng=rng, last_act=jp.zeros(self.mj_model.nu),
                                command=command, done=False)
        self.observe(state)
        self.observe(state)
        return state

    def set_speed(self, state, forward_speed):
        state.command = state.command.at[0].set(forward_speed)
        self.observe(state)
        return state

    def step_actor(self, state, action):
        targets = np.asarray(self._default_pose) + np.asarray(action) * self._config.action_scale
        state.data.ctrl[:] = targets
        mujoco.mj_step(self.mj_model, state.data, nstep=self.n_substeps)
        mujoco.mj_forward(self.mj_model, state.data)
        self.observe(state)
        state.last_act = action
        state.rng = jax.random.split(state.rng, 3)[0]
        state.done = bool(self._get_termination(state.data))
        return state
