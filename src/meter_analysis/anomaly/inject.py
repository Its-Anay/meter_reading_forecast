"""Synthetic anomaly injection (no real labels exist, so we plant known faults)."""

import numpy as np

from meter_analysis.config import RANDOM_SEED, SLOTS_PER_DAY

KINDS = ["spike", "theft_drop", "flatline", "zero_gap"]


def inject(readings: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Return a modified copy of one 48-slot day.

    spike: 1-3 consecutive slots multiplied by 5-10x (floor of 0.05 kWh so zeros also spike);
    theft_drop: whole day scaled by 0.15-0.4 (meter bypass / under-reporting);
    flatline: from a random slot (>= 12 slots left) the reading is stuck at that slot's value;
    zero_gap: a run of 8-24 consecutive slots set to 0 (power / comms failure).
    """
    x = np.array(readings, dtype=float, copy=True)
    if kind == "spike":
        n = int(rng.integers(1, 4))
        start = int(rng.integers(0, SLOTS_PER_DAY - n + 1))
        x[start : start + n] = np.maximum(x[start : start + n], 0.05) * rng.uniform(5, 10)
    elif kind == "theft_drop":
        x *= rng.uniform(0.15, 0.4)
    elif kind == "flatline":
        start = int(rng.integers(0, SLOTS_PER_DAY - 12 + 1))
        x[start:] = x[start]
    elif kind == "zero_gap":
        n = int(rng.integers(8, 25))
        start = int(rng.integers(0, SLOTS_PER_DAY - n + 1))
        x[start : start + n] = 0.0
    else:
        raise ValueError(f"unknown anomaly kind: {kind}")
    return x


def inject_dataset(
    readings: np.ndarray, seed: int = RANDOM_SEED, frac_per_kind: float = 0.02
) -> tuple[np.ndarray, np.ndarray]:
    """Inject each kind into a disjoint random `frac_per_kind` of days.

    Returns (modified readings copy, labels) with labels in {"normal", *KINDS}.
    """
    rng = np.random.default_rng(seed)
    x = np.array(readings, dtype=float, copy=True)
    labels = np.full(len(x), "normal", dtype=object)
    k = int(round(frac_per_kind * len(x)))
    idx = rng.permutation(len(x))
    for i, kind in enumerate(KINDS):
        for j in idx[i * k : (i + 1) * k]:
            x[j] = inject(x[j], kind, rng)
            labels[j] = kind
    return x, labels
