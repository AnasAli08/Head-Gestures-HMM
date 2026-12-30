"""Two categorical Hidden Markov Models for time-varying head motion.

Pure Python, using only the standard library. The browser estimates angles.
This file turns each time series into observations, trains the models and
performs open-set classification. All times are in seconds, angles in degrees.
"""
from bisect import bisect_left
from math import cos, isfinite, log, pi, sin
from random import Random

LABELS = ("nod", "shake")
SYMBOLS = ("quiet", "pitch+", "pitch-", "yaw+", "yaw-", "mixed")
HZ = 15
STATES = range(3)   # positive motion, brief pause/turn, negative motion


class Guidance(ValueError):
    """A short instruction to show in the interface."""


def normalized(values):
    total = sum(values)
    return [x / total for x in values]


class HMM:
    """Scaled forward/backward probabilities and regularized Baum-Welch."""
    def __init__(self, label):
        # The two models have the same topology but different emission priors.
        self.start = [0.43, 0.14, 0.43]
        self.trans = [[0.72, 0.20, 0.08], [0.35, 0.30, 0.35], [0.08, 0.20, 0.72]]
        self.emit = [[0.06, 0.80, 0.02, 0.02, 0.02, 0.08],
                     [0.70, 0.06, 0.06, 0.04, 0.04, 0.10],
                     [0.06, 0.02, 0.80, 0.02, 0.02, 0.08]]
        if label == "shake":
            self.emit = [[r[0], r[3], r[4], r[1], r[2], r[5]] for r in self.emit]
        elif label != "nod":
            raise ValueError("Expected nod or shake")

    def forward(self, obs):
        """P(observations) by summing across every possible hidden-state path."""
        alpha, scales = [], []
        for t, symbol in enumerate(obs):
            prior = self.start if t == 0 else [
                sum(alpha[-1][i] * self.trans[i][j] for i in STATES) for j in STATES
            ]
            row = [prior[i] * self.emit[i][symbol] for i in STATES]
            scales.append(sum(row))
            alpha.append(normalized(row))
        return alpha, scales

    def log_likelihood(self, obs):
        return sum(log(c) for c in self.forward(obs)[1])

    def backward(self, obs, scales):
        beta = [[1.0] * 3 for _ in obs]
        for t in range(len(obs) - 2, -1, -1):
            for i in STATES:
                beta[t][i] = sum(
                    self.trans[i][j] * self.emit[j][obs[t + 1]] * beta[t + 1][j]
                    for j in STATES
                ) / scales[t + 1]
        return beta

    def fit(self, sequences, iterations=6):
        """Learn from separate trials, with pseudocounts for small datasets."""
        prior_start, prior_a, prior_b = self.start, self.trans, self.emit
        for _ in range(iterations):
            initial = [2.0 * x for x in prior_start]
            moves = [[4.0 * x for x in row] for row in prior_a]
            # Extra smoothing leaves some probability for off-axis camera noise.
            outputs = [[8.0 * x + 0.40 for x in row] for row in prior_b]
            for obs in sequences:
                alpha, scales = self.forward(obs)
                beta = self.backward(obs, scales)
                for t, symbol in enumerate(obs):
                    gamma = normalized([alpha[t][i] * beta[t][i] for i in STATES])
                    for i in STATES:
                        if t == 0:
                            initial[i] += gamma[i]
                        outputs[i][symbol] += gamma[i]
                        if t + 1 == len(obs):
                            continue
                        for j in STATES:
                            xi = (alpha[t][i] * self.trans[i][j] * self.emit[j][obs[t+1]]
                                  * beta[t+1][j] / scales[t+1])
                            moves[i][j] += xi
            self.start = normalized(initial)
            self.trans = list(map(normalized, moves))
            self.emit = list(map(normalized, outputs))
        return self


def check_trace(rows):
    if not isinstance(rows, list) or not 2 <= len(rows) <= 200:
        raise Guidance("Keep your face visible for the full trial.")
    for i, row in enumerate(rows):
        if (not isinstance(row, (list, tuple)) or len(row) != 3 or
                not all(type(x) in (float, int) and abs(x) <= 1000 and isfinite(x) for x in row)):
            raise Guidance("Invalid angle measurement. Try again.")
        if i and not 0 < row[0] - rows[i-1][0] <= 0.40:
            raise Guidance("Tracking was interrupted. Face the camera and try again.")
    if rows[-1][0] - rows[0][0] > 4.0:
        raise Guidance("Trial too long. Try again.")


def resample(rows):
    """Interpolate onto a regular grid so frame rate does not set the speed."""
    check_trace(rows)
    times = [r[0] for r in rows]
    n = int((times[-1] - times[0]) * HZ + 1e-6)
    points = []
    for k in range(n + 1):
        t = times[-1] - (n - k) / HZ
        j = max(1, min(len(rows)-1, bisect_left(times, t)))
        f = (t - times[j-1]) / (times[j] - times[j-1])
        points.append(tuple(rows[j-1][i] * (1-f) + rows[j][i] * f for i in (1, 2)))
    return points


def observe(rows):
    """Smooth small jitters, then quantize angular changes, not absolute pose."""
    points = resample(rows)
    smoothed = [tuple((a[j]+2*b[j]+c[j])/4 for j in (0, 1))
                for a, b, c in zip([points[0]] + points, points, points[1:] + [points[-1]])]
    symbols = []
    for prev, current in zip(smoothed, smoothed[1:]):
        p, y = current[0] - prev[0], current[1] - prev[1]
        peak = max(abs(p), abs(y))
        if peak < 0.72:
            symbol = 0
        elif min(abs(p), abs(y)) > 0.73 * peak:
            symbol = 5
        elif abs(p) > abs(y):
            symbol = 1 if p > 0 else 2
        else:
            symbol = 3 if y > 0 else 4
        symbols.append(symbol)
    active = [i for i, x in enumerate(symbols) if x != 0]
    if not active:
        return [], smoothed
    return symbols[active[0]:active[-1]+1], smoothed


def reverses(points, axis):
    """Reject still poses and one-way turns even when an HMM has a best score."""
    values = [p[axis] for p in points]
    if max(values) - min(values) < 7.0:
        return False
    for k in range(1, len(values) - 1):
        before, after = values[:k], values[k+1:]
        peak = values[k] - max(min(before), min(after))
        valley = min(max(before), max(after)) - values[k]
        if max(peak, valley) >= 5.0:
            return True
    return False


def training_observations(label, rows):
    if label not in LABELS:
        raise Guidance("Choose a nod or a shake.")
    obs, points = observe(rows)
    if rows[-1][0] - rows[0][0] < 1.6:
        raise Guidance("Keep your face visible until the trial ends.")
    axis = LABELS.index(label)
    pos = 1 + 2 * axis
    if (not reverses(points, axis) or min(obs.count(pos), obs.count(pos+1)) < 2 or
            obs.count(pos) + obs.count(pos+1) < 0.55 * max(1, len(obs) - obs.count(0))):
        raise Guidance("Try two clear chin dips and return to centre." if axis == 0
                       else "Turn gently left, right, then back to centre.")
    return obs


def synthetic(label, index=0):
    """Documented starter trajectories, independent of any person's image."""
    rng = Random(index + 200 * LABELS.index(label))
    cycles = (1.1, 1.45, 1.8, 2.15, 2.5)[index % 5]
    peak = (8, 12, 16, 10)[index % 4]
    sign = (-1) ** index
    rows = []
    for i in range(49):
        phase = 2*pi * cycles * i / 48
        motion = sign * peak * sin(phase) + rng.gauss(0, 0.48)
        cross = 0.11 * peak * cos(phase) + rng.gauss(0, 0.42)
        p, y = (motion, cross) if label == "nod" else (cross, motion)
        rows.append([i / 20, p, y])
    return rows


def train(personal=None):
    models = {}
    for label in LABELS:
        sequences = [observe(synthetic(label, i))[0] for i in range(10)]
        if personal is not None:
            if (not isinstance(personal, dict) or set(personal) != set(LABELS) or
                    not isinstance(personal[label], list) or len(personal[label]) != 3):
                raise Guidance("Collect three nods and three shakes.")
            # Repeat each personal example to give the six trials meaningful weight.
            sequences += [training_observations(label, rows) for rows in personal[label]] * 4
        models[label] = HMM(label).fit(sequences)
    return models


def classify(models, rows):
    obs, points = observe(rows)
    scores = {label: round(m.log_likelihood(obs)/len(obs), 4)
              for label, m in models.items()} if obs else {}
    result = {"scores": scores, "label": "still", "symbols": obs}
    if len(obs) < 4:
        return result
    winner = max(scores, key=scores.get)
    axis = LABELS.index(winner)
    if not reverses(points, axis):
        result["label"] = "pending"
    elif (scores[winner] < -2.0 or abs(scores["nod"] - scores["shake"]) < 0.32 or
          min(obs.count(1 + 2*axis), obs.count(2 + 2*axis)) < 2):
        result["label"] = "uncertain"
    else:
        result["label"] = winner
    return result
