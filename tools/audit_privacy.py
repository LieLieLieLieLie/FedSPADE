"""Audit of the stream-level privacy accounting.

Replays every event schedule of the test seed 2026 and counts how often each
training record enters a released window. The guarantee of Theorem 1 requires
that every record appears in at most R = max_record_uses windows and at most
once per window; the script reports the observed maxima and the resulting
end-to-end epsilon at delta = 1e-5.

Usage (from the ``code`` directory):
    python tools/audit_privacy.py
"""
import collections
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fedspade import stream_engine as se  # noqa: E402
from fedspade.config import ExperimentConfig  # noqa: E402
from fedspade.privacy_math import calibrate_gdp_mu, gdp_delta, per_release_mu  # noqa: E402

EPS, DELTA = 4.0, 1e-5


class _RecordingRng:
    """Wraps a numpy Generator and records the index arrays drawn by ``choice``."""

    def __init__(self, rng):
        self.rng = rng
        self.log = None

    def __getattr__(self, name):
        return getattr(self.rng, name)

    def choice(self, a, *args, **kwargs):
        out = self.rng.choice(a, *args, **kwargs)
        if self.log is not None and isinstance(a, np.ndarray):
            self.log.append(np.asarray(out))
        return out


def eps_from_mu(mu, delta=DELTA):
    lo, hi = 0.0, 500.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if gdp_delta(mu, mid) > delta else (lo, mid)
    return hi


def audit(dataset, mode, seed=2026):
    cfg = ExperimentConfig(dataset=dataset, seed=seed, stream_mode=mode)
    stream = se.EventDrivenFederatedStream(cfg)
    rng = _RecordingRng(stream.rng)
    stream.rng = rng
    windows = []
    original = stream._sample_client_window

    def wrapped(cid, p):
        rng.log = []
        out = original(cid, p)
        windows.append(np.concatenate(rng.log) if rng.log else np.array([], int))
        rng.log = None
        return out

    stream._sample_client_window = wrapped
    stream.generate_event_schedule()

    uses = collections.Counter()
    sq = collections.Counter()
    max_in_window = 0
    for w in windows:
        c = collections.Counter(w.tolist())
        if c:
            max_in_window = max(max_in_window, max(c.values()))
        for i, m in c.items():
            uses[i] += 1
            sq[i] += m * m
    mu_e = per_release_mu(EPS, DELTA, cfg.max_record_uses)
    worst = math.sqrt(max(sq.values())) if sq else 0.0
    print(f"{mode:15s} {dataset:10s} windows={len(windows):4d} max_windows_per_record={max(uses.values())} "
          f"(cap R={cfg.max_record_uses}) max_copies_in_one_window={max_in_window} "
          f"eps_end_to_end={eps_from_mu(mu_e * worst):.2f}", flush=True)


if __name__ == "__main__":
    print(f"mu_tot(eps={EPS}, delta={DELTA}) = {calibrate_gdp_mu(EPS, DELTA):.4f}")
    for mode in ["staggered_wave", "natural_drift"]:
        for ds in ["edgeiiot", "ciciot", "nslkdd", "sensorless"]:
            audit(ds, mode)
