
from __future__ import annotations

from numpy import random as np_random
import random
import numpy as np
import copy
import string
from typing import Any, Sequence


# ==========================================
# NASTAVENÍ AGENTA
# ==========================================

N_INPUTS = 9
N_ACTIONS = 4  # [up, down, left, right]

# Inicializace
INITIAL_WEIGHT_RANGE = 0.5 / N_INPUTS
INITIAL_BIAS_RANGE = 0.5

# Evoluce a mutace
MUTATION_RATE = 1.00
MUTATION_STRENGTH = 0.05

# Zákaz protichůdných povelů
PREVENT_CONFLICTS = True

# Regulace rychlosti:
# "off"     = bez omezení
# "fixed"   = pevný rychlostní limit
# "dynamic" = rychlost podle senzorů
SPEED_MODE = "dynamic"

# Pevný rychlostní limit
FIXED_SPEED_LIMIT = 120.0

# Dynamická regulace rychlosti
MIN_TARGET_SPEED = 60.0
MAX_TARGET_SPEED = 300.0
SPEED_PER_TILE = 80.0

# Tolerance rychlosti před aktivním brzděním
BRAKE_MARGIN = 5.0

# Aktivační hranice jednotlivých povelů
ACTION_THRESHOLD = 0.5

# ==========================================
# NOVÉ: ASISTENCE ŘÍZENÍ
# ==========================================

STEERING_ASSIST_ENABLED = True

# Síla korekce řízení
STEERING_ASSIST = 0.20

# Vzdálenost od stěny v dlaždicích
WALL_CLEARANCE = 0.35


# ==========================================
# AI AGENT
# ==========================================

class AIbrain_linear:

    def __init__(self) -> None:
        super().__init__()

        self.score = 0
        self.chars = string.ascii_letters + string.digits
        self.decider = 0

        self.x = 0
        self.y = 0
        self.speed = 0

        self.init_param()

    # ======================================
    # INICIALIZACE PARAMETRŮ
    # ======================================

    def init_param(self) -> None:

        self.W = np_random.uniform(
            -INITIAL_WEIGHT_RANGE,
            INITIAL_WEIGHT_RANGE,
            (N_ACTIONS, N_INPUTS)
        )

        self.b = np_random.uniform(
            -INITIAL_BIAS_RANGE,
            INITIAL_BIAS_RANGE,
            N_ACTIONS
        )

        self.NAME = "SAFR_linear_v3"

        self.store()

    # ======================================
    # ROZHODOVÁNÍ AGENTA
    # ======================================

    def decide(self, data: Sequence[float]) -> np.ndarray:

        self.decider += 1

        # Převod senzorových dat na pole
        x = np.asarray(data, dtype=float).ravel()

        n_w = self.W.shape[1]

        if x.size < n_w:
            x = np.concatenate([
                x,
                np.zeros(n_w - x.size)
            ])

        elif x.size > n_w:
            x = x[:n_w]

        # Lineární model
        z = self.W.dot(x) + self.b

        # ----------------------------------
        # NOVÉ: ASISTENCE ŘÍZENÍ
        # ----------------------------------

        if STEERING_ASSIST_ENABLED:

            if x.size >= 9 and np.any(x > 0):

                # Vzdálenosti od pravé strany
                right = min(
                    x[0],
                    x[1],
                    x[2]
                )

                # Vzdálenosti od levé strany
                left = min(
                    x[6],
                    x[7],
                    x[8]
                )

                # Stěna příliš blízko vpravo
                # Posílíme zatáčení doleva
                if (
                    right < WALL_CLEARANCE
                    and left > right
                ):
                    z[2] += STEERING_ASSIST
                    z[3] -= STEERING_ASSIST

                # Stěna příliš blízko vlevo
                # Posílíme zatáčení doprava
                elif (
                    left < WALL_CLEARANCE
                    and right > left
                ):
                    z[3] += STEERING_ASSIST
                    z[2] -= STEERING_ASSIST

        # ----------------------------------
        # ZÁKAZ PROTICHŮDNÝCH POVELŮ
        # ----------------------------------

        if PREVENT_CONFLICTS:

            # Plyn a brzda
            if (
                z[0] > ACTION_THRESHOLD
                and z[1] > ACTION_THRESHOLD
            ):
                if z[0] > z[1]:
                    z[1] = 0.0
                else:
                    z[0] = 0.0

            # Zatáčení doleva a doprava
            if (
                z[2] > ACTION_THRESHOLD
                and z[3] > ACTION_THRESHOLD
            ):
                if z[2] > z[3]:
                    z[3] = 0.0
                else:
                    z[2] = 0.0

        # ----------------------------------
        # REGULACE RYCHLOSTI
        # ----------------------------------

        target_speed = None

        # Pevné omezení rychlosti
        if SPEED_MODE == "fixed":

            target_speed = FIXED_SPEED_LIMIT

        # Dynamické omezení podle senzorů
        elif SPEED_MODE == "dynamic":

            if x.size >= 9 and np.any(x > 0):

                front = x[4]
                front_right = x[3]
                front_left = x[5]

                clearance = min(
                    front,
                    front_right,
                    front_left
                )

                target_speed = np.clip(
                    clearance * SPEED_PER_TILE,
                    MIN_TARGET_SPEED,
                    MAX_TARGET_SPEED
                )

            else:
                target_speed = MIN_TARGET_SPEED

        # Aplikace rychlostního limitu
        if target_speed is not None:

            # Auto už nemá dále zrychlovat
            if self.speed >= target_speed:
                z[0] = 0.0

            # Při překročení limitu brzdit
            if self.speed > target_speed + BRAKE_MARGIN:
                z[0] = 0.0
                z[1] = 1.0

        return z

    # ======================================
    # EVOLUCE A MUTACE
    # ======================================

    def mutate(self) -> None:

        # Vybereme parametry, které se změní
        mask_W = (
            np_random.rand(*self.W.shape)
            < MUTATION_RATE
        )

        mask_b = (
            np_random.rand(*self.b.shape)
            < MUTATION_RATE
        )

        # Vytvoříme náhodné změny vah
        delta_W = np_random.uniform(
            -MUTATION_STRENGTH,
            MUTATION_STRENGTH,
            self.W.shape
        )

        # Vytvoříme náhodné změny biasů
        delta_b = np_random.uniform(
            -MUTATION_STRENGTH,
            MUTATION_STRENGTH,
            self.b.shape
        )

        # Mutujeme pouze vybrané parametry
        self.W += delta_W * mask_W
        self.b += delta_b * mask_b

        # Identifikace potomka
        self.NAME += "_MUT_" + ''.join(
            random.choices(self.chars, k=3)
        )

        self.store()

    # ======================================
    # UKLÁDÁNÍ PARAMETRŮ
    # ======================================

    def store(self) -> None:

        self.parameters = copy.deepcopy({
            "W": self.W,
            "b": self.b,
            "NAME": self.NAME,
        })

    # ======================================
    # NAČÍTÁNÍ PARAMETRŮ
    # ======================================

    def set_parameters(self, parameters: Any) -> None:

        W = np.array(
            parameters["W"],
            dtype=float,
            copy=True
        )

        b = np.array(
            parameters["b"],
            dtype=float,
            copy=True
        )

        if W.shape != (N_ACTIONS, N_INPUTS):
            raise ValueError(
                f"W musí mít rozměry "
                f"({N_ACTIONS}, {N_INPUTS})."
            )

        if b.shape != (N_ACTIONS,):
            raise ValueError(
                f"b musí obsahovat {N_ACTIONS} posuny."
            )

        if not np.isfinite(W).all():
            raise ValueError(
                "Váhy musí být konečná čísla."
            )

        if not np.isfinite(b).all():
            raise ValueError(
                "Posuny musí být konečná čísla."
            )

        self.NAME = str(parameters["NAME"])

        self.W = W
        self.b = b

        self.store()

    # ======================================
    # HODNOTICÍ FUNKCE
    # ======================================

    def calculate_score(
        self,
        distance: float,
        time: float,
        no: int
    ) -> None:

        self.score = distance

    # ======================================
    # INFORMACE O AUTĚ
    # ======================================

    def passcardata(
        self,
        x: float,
        y: float,
        speed: float
    ) -> None:

        self.x = x
        self.y = y
        self.speed = speed

    # ======================================
    # VRÁCENÍ SKÓRE
    # ======================================

    def getscore(self) -> float:

        return self.score

    # ======================================
    # VRÁCENÍ PARAMETRŮ
    # ======================================

    def get_parameters(self) -> dict[str, Any]:

        self.store()

        return copy.deepcopy(self.parameters)
