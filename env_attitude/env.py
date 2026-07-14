"""AttitudeEnv: the RL-facing continuous 6-DOF flight-tracking environment.

Wraps ``env_attitude.dynamics`` (pure physics) and
``env_attitude.reference_trajectory`` (the pre-baked path) into a
``step()``/``reset()`` API shaped like ``env.gridworld.GridWorld``, but
continuous. The agent's observation contains only errors relative to the
reference -- never the raw ``(x, y, z)`` position or the tree map (INVARIANT
2's spirit; see ``tests/test_invariants_attitude.py``'s ``AttitudeBlindEnv``).
"""

from __future__ import annotations

import math

import numpy as np

from env_attitude import dynamics
from env_attitude.constants import (
    ACTIONS_ATTITUDE,
    ARRIVE_TOL,
    DT,
    MAX_DEVIATION,
    N_ACTIONS_ATTITUDE,
    N_TREES_ATTITUDE,
    PHI_MAX,
    R_COLLISION,
    R_DEPARTED,
    R_GOAL,
    R_STEP,
    TAU_WIND_MAX,
    TIME_MARGIN,
)
from env_attitude.lidar3d import LIDAR_RANGE_3D, N_RAYS_3D, scan3d
from env_attitude.occupancy import collides
from env_attitude.reference_trajectory import build_reference

OBS_DIM = 10


def _wrap(angle: float) -> float:
    return ((angle + math.pi) % (2.0 * math.pi)) - math.pi


class AttitudeEnv:
    """6-DOF attitude-tracking env over a fixed, pre-baked reference trajectory.

    Deterministic by default (``wind_prob=0.0``) -- mirrors ``env.GridWorld``
    being deterministic while ``env_wind.GridWorldWind`` is the explicit,
    opt-in harder variant. Pass ``wind_prob=env_attitude.constants.WIND_PROB``
    (or any nonzero value) to add stochastic gust torques back in once the
    deterministic case trains reliably.
    """

    n_actions = N_ACTIONS_ATTITUDE
    obs_dim = OBS_DIM

    def __init__(self, n_trees: int = N_TREES_ATTITUDE, seed: int = 0,
                 dt: float = DT, wind_prob: float = 0.0,
                 max_time: float | None = None,
                 custom_trees: np.ndarray | None = None,
                 custom_reference=None, v0: float = 0.0) -> None:
        self.seed = seed
        self.n_trees = n_trees
        self.dt = dt
        self.wind_prob = wind_prob
        self.v0 = v0

        if custom_reference is not None:
            ref = custom_reference
        else:
            ref = build_reference(n_trees, seed, trees=custom_trees)
        if ref is None:
            raise ValueError(
                f"seed {seed} with {n_trees} trees is infeasible -- filter with "
                "oracle.astar.is_feasible before constructing AttitudeEnv"
            )
        self._ref = ref
        self.max_time = max_time if max_time is not None else TIME_MARGIN * ref.T_total

        self._rng = np.random.default_rng(seed)
        self._state = dynamics.make_initial_state(tuple(ref.xy[0]), ref.z_ref,
                                                    psi0=float(ref.psi_ref[0]), v0=v0)
        self._t = 0.0

    # -- read-only physical accessors: viz/tests only, never the agent's obs --
    @property
    def xyz(self) -> np.ndarray:
        return self._state[0:3].copy()

    @property
    def attitude(self) -> tuple[float, float, float]:
        return float(self._state[6]), float(self._state[7]), float(self._state[8])

    @property
    def trees(self) -> np.ndarray:
        return self._ref.trees

    @property
    def reference(self):
        return self._ref

    def lidar_scan(self, n_rays: int = N_RAYS_3D, max_range: float = LIDAR_RANGE_3D) -> np.ndarray:
        """Body-frame-rotating 3D LIDAR reading at the current true state.

        This is a *sensor* read, not map access: it costs the caller a scan
        and returns only range, the same trust boundary the base kit already
        grants Tier 3's 2D LIDAR (``env/lidar.py``). Used by
        ``agent.qtable_attitude``'s discretized state; the continuous DQN
        variant (``agent/qnet_attitude.py``) never calls this.
        """
        phi, theta, psi = self.attitude
        return scan3d(self.xyz, phi, theta, psi, self._ref.trees, n_rays=n_rays, max_range=max_range)

    # -- observation --------------------------------------------------------
    def _obs(self) -> np.ndarray:
        x, y, z = self._state[0:3]
        vz = self._state[5]
        phi, theta, psi = self._state[6:9]
        p, q, r = self._state[9:12]

        ref_now = self._ref.at(self._t)
        _, e_lat, _ = self._ref.nearest((x, y))
        e_alt = z - self._ref.z_ref
        e_vz = vz  # reference vertical speed is 0 at constant altitude

        return np.array([
            e_lat, e_alt, e_vz,
            _wrap(phi - ref_now["phi"]), _wrap(theta - ref_now["theta"]), _wrap(psi - ref_now["psi"]),
            p, q, r,
            ref_now["kappa"],
        ])

    def reset(self) -> np.ndarray:
        self._state = dynamics.make_initial_state(tuple(self._ref.xy[0]), self._ref.z_ref,
                                                    psi0=float(self._ref.psi_ref[0]), v0=self.v0)
        self._t = 0.0
        return self._obs()

    def step(self, a: int) -> tuple[np.ndarray, float, bool, dict]:
        """Advance one control tick. Returns (obs, reward, done, info).

        ``done`` covers real terminals (collision/departed/loss_of_control/goal);
        ``info["truncated"]`` marks the timeout, which bootstraps rather than
        zeroing the potential -- do not conflate the two (see CLAUDE.md).
        """
        tau = np.array(ACTIONS_ATTITUDE[a], dtype=float)
        wind = bool(self._rng.random() < self.wind_prob)
        if wind:
            tau = tau + self._rng.uniform(-TAU_WIND_MAX, TAU_WIND_MAX, size=3)

        self._state = dynamics.step(self._state, tuple(tau), self.dt)
        self._t += self.dt

        x, y, z = self._state[0:3]
        phi, theta, _ = self._state[6:9]
        _, e_lat, _ = self._ref.nearest((x, y))
        e_alt = float(z - self._ref.z_ref)

        collision = collides((x, y), z, self._ref.trees)
        departed = abs(e_lat) > MAX_DEVIATION or abs(e_alt) > MAX_DEVIATION
        loss_of_control = abs(phi) > PHI_MAX or abs(theta) > PHI_MAX
        dist_to_final = float(np.hypot(
            x - self._ref.waypoints_xy[-1, 0], y - self._ref.waypoints_xy[-1, 1]
        ))
        goal = (not (collision or departed or loss_of_control)) and dist_to_final < ARRIVE_TOL

        info = {
            "collision": collision, "departed": departed, "loss_of_control": loss_of_control,
            "goal": goal, "truncated": False, "wind": wind, "e_lat": e_lat, "e_alt": e_alt,
        }

        if collision:
            return self._obs(), R_COLLISION, True, info
        if loss_of_control or departed:
            return self._obs(), R_DEPARTED, True, info
        if goal:
            return self._obs(), R_GOAL, True, info

        info["truncated"] = self._t >= self.max_time
        return self._obs(), R_STEP, info["truncated"], info
