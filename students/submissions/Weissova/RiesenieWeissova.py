from __future__ import annotations

# AI Cart agent v2: physics-based speed control + weighted-ray steering.
# All thresholds live in one parameter vector "p" that is tuned by evolution.
# Copy this file to students/agents/RiesenieWeissova.py (file name == class name).

import copy
import math
import random
import string
from typing import Any, Sequence

import numpy as np
from numpy import random as np_random

TILE = 80.0          # px per tile
DECEL = 100.0        # px/s^2 when not accelerating (brake and friction are equal in the game)

# Sensor indices: 0 = -90 deg (right) ... 4 = ahead ... 8 = +90 deg (left)
# Output order: [accelerate, brake, left, right]; an action is on when value > 0.5
PARAM_SPEC = [
    # name          default  low    high
    ("v_corner",      80.0,  30.0,  250.0),  # speed we want when the wall ahead is at d_buf
    ("d_buf",          0.9,   0.0,    3.0),  # tiles of wall distance reserved for turning
    ("decel_k",        1.0,   0.3,    2.0),  # how aggressive the braking-distance model is
    ("v_max",        400.0, 100.0,  500.0),  # hard cap on speed
    ("w5",             0.0,  -2.0,    4.0),  # steering weights of ray pairs (left minus right)
    ("w20",            0.5,  -2.0,    4.0),
    ("w45",            1.0,  -2.0,    4.0),
    ("w90",            0.3,  -2.0,    4.0),
    ("tol",            0.15,  0.0,    1.5),  # steering dead zone (tiles)
    ("tol_v",          0.0,  -1.0,    2.0),  # extra dead zone per (speed / 500)
    ("f_turn",         1.0,   0.0,    4.0),  # if wall ahead closer than this, always turn
    ("v_min",         40.0,   0.0,  150.0),  # always accelerate below this speed
    ("side_k",         0.0,  -2.0,    2.0),  # lowers target speed when one side is tight
]
N_PARAMS = len(PARAM_SPEC)
DEFAULTS = np.array([s[1] for s in PARAM_SPEC], dtype=float)
LOWER = np.array([s[2] for s in PARAM_SPEC], dtype=float)
UPPER = np.array([s[3] for s in PARAM_SPEC], dtype=float)
IDX = {s[0]: i for i, s in enumerate(PARAM_SPEC)}


class RiesenieWeissova:
    def __init__(self) -> None:
        self.score = 0.0
        self.chars = string.ascii_letters + string.digits
        self.x = 0.0
        self.y = 0.0
        self.speed = 0.0
        self.decider = 0
        self.init_param()

    # ---------- parameters ----------
    def init_param(self) -> None:
        noise = np_random.normal(0.0, 0.03, N_PARAMS) * (UPPER - LOWER)
        self.p = np.clip(DEFAULTS + noise, LOWER, UPPER)
        self.sigma = 0.05
        self.NAME = "Weissova_" + "".join(random.choices(self.chars, k=4))
        self._unpack()
        self.store()

    def _unpack(self) -> None:
        # Cache parameters as plain floats (fast access inside decide).
        for name, i in IDX.items():
            setattr(self, "_" + name, float(self.p[i]))

    # ---------- driving ----------
    def passcardata(self, x: float, y: float, speed: float) -> None:
        self.x, self.y, self.speed = x, y, speed

    def decide(self, data: Sequence[float]) -> list[float]:
        self.decider += 1
        d = [float(v) for v in data]
        if len(d) < 9 or not any(d):
            return [1.0, 0.0, 0.0, 0.0]   # first call gets zeros: just go
        v = float(self.speed)

        # Speed: highest speed from which we can still slow down to v_corner
        # before reaching the buffer zone in front of the wall.
        front = min(d[3], d[4], d[5])
        free_px = max(0.0, front - self._d_buf) * TILE
        target = math.sqrt(self._v_corner ** 2 + 2.0 * DECEL * self._decel_k * free_px)
        target -= self._side_k * 40.0 * max(0.0, 1.0 - min(d[1], d[7]))
        target = min(target, self._v_max)
        gas = v < target or v < self._v_min
        brake = not gas

        # Steering towards open space.
        s = (self._w5 * (d[5] - d[3]) + self._w20 * (d[6] - d[2])
             + self._w45 * (d[7] - d[1]) + self._w90 * (d[8] - d[0]))
        tol = max(0.0, self._tol + self._tol_v * v / 500.0)
        if front < self._f_turn:
            tol = 0.0
        left = s > tol
        right = s < -tol
        return [float(gas), float(brake), float(left), float(right)]

    # ---------- fitness for in-game training ----------
    def calculate_score(self, distance: float, time: float, no: int) -> None:
        self.score = float(distance) + (0.2 * distance / time if time > 0 else 0.0)

    def getscore(self) -> float:
        return self.score

    # ---------- evolution ----------
    def mutate(self) -> None:
        self.sigma = float(np.clip(self.sigma * np.exp(0.3 * np_random.normal()), 0.005, 0.3))
        step = np_random.normal(0.0, self.sigma, N_PARAMS) * (UPPER - LOWER)
        self.p = np.clip(self.p + step, LOWER, UPPER)
        self.NAME = self.NAME[:40] + "_m" + "".join(random.choices(self.chars, k=2))
        self._unpack()
        self.store()

    def store(self) -> None:
        self.parameters = copy.deepcopy({
            "p": self.p,
            "sigma": np.float64(self.sigma),
            "NAME": self.NAME,
        })

    def get_parameters(self) -> dict[str, Any]:
        self.store()
        return copy.deepcopy(self.parameters)

    def set_parameters(self, parameters: Any) -> None:
        p = np.array(parameters["p"], dtype=float, copy=True)
        if p.shape != (N_PARAMS,):
            raise ValueError(f"'p' must have shape ({N_PARAMS},), got {p.shape}.")
        if not np.isfinite(p).all():
            raise ValueError("'p' must contain finite numbers.")
        sigma = float(np.asarray(parameters["sigma"]).item())
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("'sigma' must be a positive finite number.")
        self.p = np.clip(p, LOWER, UPPER)
        self.sigma = sigma
        self.NAME = str(parameters["NAME"]) if "NAME" in parameters else self.NAME
        self._unpack()
        self.store()
