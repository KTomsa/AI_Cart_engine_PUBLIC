from __future__ import annotations

"""
MujMozek – malá neuronová síť pro AI Cart.

Co je jinak než u AIbrain_linear:
1. Auto vždy vyjede: posun pro plyn začíná na 1.0 (plyn se zapne nad 0,5).
2. Zná svou rychlost: k devíti paprskům přidáváme rychlost jako 10. vstup.
3. Skrytá vrstva (10 -> 8 -> 4, tanh) zvládne i pravidla typu
   „zatáčka je blízko A ZÁROVEŇ jedu rychle -> brzdi“.
4. Přímé spojení vstup -> výstup je od začátku nastavené rozumně:
   když je vlevo víc místa než vpravo, zatoč doleva (a naopak).
   Evoluce tak nezačíná od nuly.
5. Mutace se sama přizpůsobuje: velikost kroku `sigma` se dědí a mutuje.
6. Skóre = ujetá vzdálenost + malý bonus za rychlost.
7. Penalizace otočení a jízdy v protisměru: mozek si pamatuje posledních
   20 dlaždic, kterými projel. Když vjede do dlaždice, kde už nedávno byl,
   otočil se. Za každé otočení dostane -5 a vzdálenost ujetá
   v protisměru se místo přičtení odečítá.

Pořadí výstupů: plyn, brzda, doleva, doprava.
Úhly paprsků: [-90, -45, -20, -5, 0, 5, 20, 45, 90]
data[0] míří doprava, data[4] dopředu, data[8] doleva.
"""

from numpy import random as np_random
from collections import deque
import copy
from typing import Any, Sequence

import numpy as np

N_SENSORS = 9
N_INPUTS = N_SENSORS + 1   # 9 paprsků + rychlost
N_HIDDEN = 8
N_ACTIONS = 4              # plyn, brzda, doleva, doprava

MAX_SPEED = 500.0          # stejné jako MAX_SPEED v constants.py (px/s)
SENSOR_CLIP = 6.0          # vzdálenosti nad 6 dlaždic bereme jako „daleko“

try:
    from constants import TILESIZE   # velikost dlaždice v pixelech
except Exception:                    # pragma: no cover – záloha mimo hru
    TILESIZE = 80

TILE_MEMORY = 20           # kolik posledních dlaždic si pamatujeme
TURN_PENALTY = 5.0         # trest za každé otočení (v dlaždicích)
BACKWARD_FACTOR = 2.0      # vzdálenost v protisměru: -1x místo +1x

SIGMA_START = 0.15
SIGMA_MIN = 0.01
SIGMA_MAX = 0.4

PARAM_SHAPES = {
    "W1": (N_HIDDEN, N_INPUTS),
    "b1": (N_HIDDEN,),
    "W2": (N_ACTIONS, N_HIDDEN),
    "b2": (N_ACTIONS,),
    "Wskip": (N_ACTIONS, N_INPUTS),
}


class MujMozek:
    def __init__(self) -> None:
        self.score = 0.0
        self.x = 0.0
        self.y = 0.0
        self.speed = 0.0
        self._reset_progress()
        self.init_param()

    def _reset_progress(self) -> None:
        # Stav jedné jízdy. Nové auto (nová instance) začíná vždy od nuly.
        self.tile = None              # aktuální dlaždice (řádek, sloupec)
        self.recent_tiles = deque(maxlen=TILE_MEMORY)
        self.going_back = False       # jede právě v protisměru?
        self.turnarounds = 0          # kolikrát se otočilo
        self.backward_distance = 0.0  # kolik ujelo v protisměru
        self.last_distance = 0.0

    # ------------------------------------------------------------------ #
    # Počáteční parametry
    # ------------------------------------------------------------------ #
    def init_param(self) -> None:
        # Skrytá vrstva začíná s malými náhodnými vahami.
        self.W1 = np_random.normal(0.0, 0.5, PARAM_SHAPES["W1"])
        self.b1 = np_random.normal(0.0, 0.1, PARAM_SHAPES["b1"])
        self.W2 = np_random.normal(0.0, 0.1, PARAM_SHAPES["W2"])

        # Posuny výstupů: plyn zapnutý, zatáčení vypnuté.
        # Brzda má posun 0.3, ale vypne ji volná cesta vpředu (viz níže).
        self.b2 = np.array([1.0, 0.3, 0.0, 0.0])

        # Přímé spojení vstup -> výstup s rozumnou výchozí logikou.
        # Vstupy jsou paprsky dělené 3 (0 = zeď hned u auta, 2 = daleko).
        W = np.zeros(PARAM_SHAPES["Wskip"])
        right_side = [0, 1, 2]   # -90, -45, -20 stupňů
        left_side = [6, 7, 8]    # 20, 45, 90 stupňů
        # doleva: víc místa vlevo než vpravo
        W[2, left_side] = 1.0
        W[2, right_side] = -1.0
        # doprava: víc místa vpravo než vlevo
        W[3, right_side] = 1.0
        W[3, left_side] = -1.0
        front = [3, 4, 5]        # -5, 0, 5 stupňů
        # brzda: čím rychleji jedu a čím blíž je zeď vpředu, tím spíš brzdím.
        # Příklad: zeď 1,5 dlaždice vpředu a rychlost 150 px/s -> brzdí.
        #          volno vpředu (6 dlaždic) -> nebrzdí ani při plné rychlosti.
        W[1, 9] = 3.5
        W[1, front] = -0.5
        # plyn: při vysoké rychlosti ubrat, při volné cestě vpředu přidat.
        W[0, 9] = -0.8
        W[0, front] = 0.1
        # Trochu náhody, aby se auta v první generaci lišila.
        self.Wskip = W + np_random.normal(0.0, 0.1, W.shape)

        self.sigma = SIGMA_START
        self.generation = 0
        self.NAME = "MujMozek_g0"
        self.store()

    # ------------------------------------------------------------------ #
    # Rozhodování v každém kroku
    # ------------------------------------------------------------------ #
    def _inputs(self, data: Sequence[float]) -> np.ndarray:
        sensors = np.zeros(N_SENSORS)
        raw = np.asarray(data, dtype=float).ravel()[:N_SENSORS]
        sensors[: raw.size] = raw
        sensors = np.nan_to_num(sensors, nan=0.0, posinf=SENSOR_CLIP, neginf=0.0)
        sensors = np.clip(sensors, 0.0, SENSOR_CLIP) / 3.0
        speed = float(np.clip(self.speed / MAX_SPEED, -1.0, 1.0))
        return np.append(sensors, speed)

    def decide(self, data: Sequence[float]) -> np.ndarray:
        x = self._inputs(data)
        hidden = np.tanh(self.W1 @ x + self.b1)
        out = self.W2 @ hidden + self.b2 + self.Wskip @ x
        # Hra zapne každý povel s hodnotou nad 0,5.
        return np.nan_to_num(out, nan=0.0, posinf=1.0, neginf=0.0)

    def passcardata(self, x: float, y: float, speed: float) -> None:
        self.x = x
        self.y = y
        self.speed = speed
        self._track_tiles(x, y)

    def _track_tiles(self, x: float, y: float) -> None:
        if not (np.isfinite(x) and np.isfinite(y)):
            return
        tile = (int(y // TILESIZE), int(x // TILESIZE))
        if tile == self.tile:
            return
        if self.tile is not None:
            if tile in self.recent_tiles:
                # Vjel do dlaždice, kde už nedávno byl -> jede pozpátku.
                if not self.going_back:
                    self.turnarounds += 1
                self.going_back = True
            else:
                # Nová dlaždice -> zase jede správným směrem.
                self.going_back = False
            self.recent_tiles.append(self.tile)
        self.tile = tile

    # ------------------------------------------------------------------ #
    # Skóre
    # ------------------------------------------------------------------ #
    def calculate_score(self, distance: float, time: float, no: int) -> None:
        # Hlavně vzdálenost. Bonus za rychlost je jen malý, aby se evoluce
        # nebála přibrzdit před vlásenkou.
        step = distance - self.last_distance
        self.last_distance = distance
        if self.going_back and step > 0:
            self.backward_distance += step
        avg_speed = distance / time if time > 0 else 0.0
        self.score = float(distance
                           - BACKWARD_FACTOR * self.backward_distance
                           - TURN_PENALTY * self.turnarounds
                           + 0.1 * avg_speed)

    def getscore(self) -> float:
        return self.score

    # ------------------------------------------------------------------ #
    # Evoluce
    # ------------------------------------------------------------------ #
    def mutate(self) -> None:
        # Nejdřív zmutujeme samotnou velikost kroku (samo-adaptivní mutace).
        self.sigma = float(np.clip(self.sigma * np.exp(0.2 * np_random.normal()),
                                   SIGMA_MIN, SIGMA_MAX))
        for key in PARAM_SHAPES:
            value = getattr(self, key)
            setattr(self, key, value + np_random.normal(0.0, self.sigma, value.shape))
        self.generation += 1
        self.NAME = f"MujMozek_g{self.generation}"
        self.store()

    # ------------------------------------------------------------------ #
    # Ukládání a načítání (NPZ)
    # ------------------------------------------------------------------ #
    def store(self) -> None:
        params = {key: getattr(self, key) for key in PARAM_SHAPES}
        params["sigma"] = np.array(self.sigma)
        params["generation"] = np.array(self.generation)
        params["NAME"] = self.NAME
        self.parameters = copy.deepcopy(params)

    def get_parameters(self) -> dict[str, Any]:
        self.store()
        return copy.deepcopy(self.parameters)

    def set_parameters(self, parameters: Any) -> None:
        loaded = {}
        for key, shape in PARAM_SHAPES.items():
            if key not in parameters:
                raise ValueError(f"V NPZ chybí '{key}'. Patří tento soubor k MujMozek?")
            value = np.array(parameters[key], dtype=float, copy=True)
            if value.shape != shape:
                raise ValueError(f"'{key}' má tvar {value.shape}, očekávám {shape}.")
            if not np.isfinite(value).all():
                raise ValueError(f"'{key}' obsahuje neplatná čísla.")
            loaded[key] = value

        sigma = SIGMA_START
        if "sigma" in parameters:
            sigma = float(np.array(parameters["sigma"], dtype=float).item())
            if not np.isfinite(sigma):
                raise ValueError("'sigma' musí být konečné číslo.")
        generation = 0
        if "generation" in parameters:
            generation = int(np.array(parameters["generation"]).item())

        for key, value in loaded.items():
            setattr(self, key, value)
        self.sigma = float(np.clip(sigma, SIGMA_MIN, SIGMA_MAX))
        self.generation = generation
        name = parameters["NAME"] if "NAME" in parameters else f"MujMozek_g{generation}"
        self.NAME = str(np.array(name).item()) if not isinstance(name, str) else name
        self.store()


if __name__ == "__main__":
    brain = MujMozek()
    brain.passcardata(0, 0, 0)
    print("start (nuly):", brain.decide(np.zeros(9)))
    brain.passcardata(0, 0, 200)
    print("vlevo volno: ", brain.decide([0.5, 0.5, 1, 3, 3, 3, 4, 5, 5]))
