"""Mirrored NumPy driving network with a close-range braking override."""

import numpy as np


class k_apex:
    """Use a 20-neuron hidden layer to choose a target speed and steering."""

    def __init__(self):
        """Start with basic driving skills that evolution can refine."""
        self.NAME = "k_apex"
        self.score = 0.0
        self.x = self.y = self.speed = 0.0

        # The first nine neurons each watch one ray. tanh makes nearby walls
        # matter more than differences between two already long distances.
        hidden_size = 20
        self.w1 = np.random.normal(0, 0.3, (hidden_size, 9))
        self.w1[:9] = 1.5 * np.eye(9)
        self.w1[4, 4] = 0.65
        self.b1 = np.zeros(hidden_size)

        # The other 11 neurons learn combinations of rays. They start disconnected
        # from the outputs so random weights don't overwhelm the initial policy.
        self.w2 = np.zeros((2, hidden_size))
        # Multiply the first output by 100 to get a target of 58 pixels/s
        # in a tight bend, rising towards 123 pixels/s on a straight.
        self.b2 = np.array([0.58, 0.0])
        self.w2[0, 4] = 0.65

        # Rays run from right to left. Mirrored weights steer towards open
        # space, with the strongest response to the two 45-degree rays.
        self.w2[1, :9] = [0.2, 1, 0.4, 0, 0, 0, -0.4, -1, -0.2]
        self.store()

    def decide(self, data):
        """Return four buttons in game order: accelerate, brake, left, right."""
        inputs = np.array(data, dtype=float)
        # Reserve one tile of the forward ray as room to turn.
        inputs[4] = max(0.0, inputs[4] - 1.0)

        # Run the same 20 neurons twice: once for the real road, once for its
        # reflection. This works without knowing the map or the car's position.
        views = np.stack((inputs, inputs[::-1]))
        hidden = np.tanh(views @ self.w1.T + self.b1)
        real, mirror = hidden @ self.w2.T + self.b2

        # A reflected bend needs the same speed but the opposite steering.
        # Average after flipping that steering sign back to our viewpoint.
        target_speed = 100 * (real[0] + mirror[0]) / 2
        # The network sees all forward distances below one tile as zero.
        # Use the raw ray to brake in tight hairpins, but keep enough speed
        # to steer. Ignore the all-zero sensor frame at the starting line.
        if 0 < data[4] < 0.56 and self.speed > 35:
            target_speed = 35

        steering = (real[1] - mirror[1]) / 2
        dead_zone = 0.03  # Ignore tiny steering imbalances on straights.
        return np.array(
            [self.speed < target_speed, self.speed > target_speed,
             steering < -dead_zone, steering > dead_zone],
            dtype=float,
        )

    def mutate(self):
        """Mostly fine-tune the parent, occasionally try a larger change."""
        strength = np.random.choice([0.005, 0.02, 0.05], p=[0.6, 0.3, 0.1])
        for array in (self.w1, self.b1, self.w2, self.b2):
            # Leave most connections intact so a useful turn isn't easily lost.
            mask = np.random.random(array.shape) < 0.2
            array += mask * np.random.normal(0, strength, array.shape)
        self.store()

    def store(self):
        """Snapshot the network for inheritance or saving, excluding car state."""
        self.parameters = {
            "w1": self.w1.copy(),
            "b1": self.b1.copy(),
            "w2": self.w2.copy(),
            "b2": self.b2.copy(),
            "NAME": self.NAME,
            "speed_control": True,
        }

    def get_parameters(self):
        """Return a fresh snapshot so later mutations cannot change saved values."""
        self.store()
        return self.parameters.copy()

    def set_parameters(self, parameters):
        """Copy and validate the entire network before the game closes the NPZ."""
        loaded = {}
        # A direct-throttle model has different output units, even if its
        # weight shapes match. Only accept speed-control networks.
        mode = np.asarray(parameters.get("speed_control", False))
        if mode.shape != () or mode.dtype != np.bool_ or not mode:
            raise ValueError("Expected a speed-control model.")
        for key in ("w1", "b1", "w2", "b2"):
            values = np.array(parameters[key], dtype=float, copy=True)
            shape = getattr(self, key).shape
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError(f"{key} must contain finite numbers with shape {shape}.")
            loaded[key] = values

        self.w1, self.b1 = loaded["w1"], loaded["b1"]
        self.w2, self.b2 = loaded["w2"], loaded["b2"]
        self.store()

    def calculate_score(self, distance, time, no):
        """Reward tiles travelled, regardless of time or car number."""
        self.score = distance

    def passcardata(self, x, y, speed):
        """Record the current speed for feedback before each decision."""
        self.x, self.y, self.speed = x, y, speed

    def getscore(self):
        """Return the latest training score."""
        return self.score


if __name__ == "__main__":
    print(k_apex().decide(np.zeros(9)))
