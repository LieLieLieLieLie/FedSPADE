"""Development-seed hyperparameter selection for FedSPADE.

All searches use the development seeds 2016-2018, which are disjoint from the
test seeds 2026-2035 reported in the paper. The selected values are the defaults
in ``fedspade/config.py``, ``fedspade/models.py`` (RFF_SCALES, CHANNEL_WEIGHTS)
and ``fedspade/methods.py`` (LOGIT_COEF, LOGIT_MAX).

Usage (from the ``code`` directory):
    python tools/tune_dev.py core         # coordinate descent over server-side constants
    python tools/tune_dev.py cap          # participation cap R x spectral width d_r
    python tools/tune_dev.py spectral     # MR-TSB RFF bandwidths and channel weights
    python tools/tune_dev.py temperature  # Stage-4 logit temperature (argmax unchanged)
"""
import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fedspade import methods, models  # noqa: E402
from fedspade.config import ExperimentConfig  # noqa: E402
from fedspade.methods import build_runner  # noqa: E402
from fedspade.stream_engine import EventDrivenFederatedStream  # noqa: E402

DATASETS = ["edgeiiot", "ciciot", "nslkdd", "sensorless"]
DEV_SEEDS = [2016, 2017, 2018]
METRICS = ("macro_f1", "ece", "ps_ece", "shifted_f1")


def build_streams(**overrides):
    """Generate one event schedule per (dataset, dev seed)."""
    streams = []
    for ds in DATASETS:
        for seed in DEV_SEEDS:
            cfg = replace(ExperimentConfig(dataset=ds, seed=seed), **overrides)
            stream = EventDrivenFederatedStream(cfg)
            steps, diag = stream.generate_event_schedule()
            streams.append((cfg, stream, steps, diag))
    return streams


def evaluate(streams, method="FedSPADE", **overrides):
    """Mean metrics over all dev streams; Macro-F1 is averaged per dataset first."""
    per_ds = {d: [] for d in DATASETS}
    agg = {k: [] for k in METRICS}
    for cfg, stream, steps, diag in streams:
        cfg = replace(cfg, **overrides)
        stream.cfg = cfg
        summary = build_runner(method, cfg, stream).run(steps, diag)["summary"]
        per_ds[cfg.dataset].append(summary["macro_f1"])
        for k in METRICS:
            agg[k].append(summary[k])
    per = {d: float(np.mean(v)) for d, v in per_ds.items()}
    out = {k: float(np.mean(v)) for k, v in agg.items()}
    out["macro_f1"] = float(np.mean(list(per.values())))
    out["per_dataset"] = {d: round(v, 3) for d, v in per.items()}
    return out


def show(tag, r):
    print(f"{tag}: F1 {r['macro_f1']:.4f} {r['per_dataset']} ECE {r['ece']:.3f} "
          f"psECE {r['ps_ece']:.3f} shF1 {r['shifted_f1']:.3f}", flush=True)


def tune_core():
    grid = {
        "alpha_split": [(0.02, 0.78, 0.20), (0.02, 0.68, 0.30), (0.02, 0.58, 0.40), (0.02, 0.86, 0.12)],
        "weyl_shrink_coeff": [0.15, 0.30, 0.50, 0.80],
        "gamma_weyl_coeff": [0.025, 0.050, 0.100, 0.200],
        "wiener_kappa": [0.30, 0.60, 0.90, 1.20],
        "js_shrink_coeff": [0.35, 0.70, 1.00],
        "beta_cb": [0.80, 0.90, 0.98, 1.00],
        "z_act": [2.0, 2.5, 3.0],
    }
    streams = build_streams()
    cur = {}
    best = evaluate(streams)
    show("BASE", best)
    for rnd in range(2):
        for name, values in grid.items():
            for v in values:
                trial = dict(cur)
                if name == "alpha_split":
                    trial.update(alpha_n=v[0], alpha_s=v[1], alpha_g=v[2])
                else:
                    trial[name] = v
                if trial == cur:
                    continue
                r = evaluate(streams, **trial)
                improved = r["macro_f1"] > best["macro_f1"] + 1e-4
                show(f"r{rnd} {name}={v}" + ("  <== new best" if improved else ""), r)
                if improved:
                    best, cur = r, trial
    print("FINAL", cur)
    show("FINAL", best)


def tune_cap():
    for R in [3, 4, 6]:
        for dr in [224, 288, 352]:
            streams = build_streams(max_record_uses=R, rff_dim=dr)
            show(f"R={R} d_r={dr}", evaluate(streams))


def tune_spectral():
    streams = build_streams()
    best = None
    for scales in [(0.65, 1.05, 1.45), (1.0, 2.0, 3.5), (1.5, 3.0, 4.5),
                   (2.0, 3.5, 5.0), (1.0, 2.5, 4.5), (3.0, 4.5, 6.0)]:
        for weights in [(1.05, 1.75, 0.95), (1.05, 1.75, 1.25), (1.05, 1.50, 1.25), (1.05, 1.75, 0.70)]:
            models.RFF_SCALES, models.CHANNEL_WEIGHTS = scales, weights
            r = evaluate(streams)
            show(f"scales={scales} weights={weights}", r)
            if best is None or r["macro_f1"] > best[0]["macro_f1"]:
                best = (r, scales, weights)
    print("BEST", best[1], best[2])
    show("BEST", best[0])


def tune_temperature():
    streams = build_streams()
    for coef in [2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0]:
        for mx in [12.0, 16.0, 20.0, 24.0, 30.0]:
            methods.LOGIT_COEF, methods.LOGIT_MAX = coef, mx
            show(f"coef={coef} max={mx}", evaluate(streams))


if __name__ == "__main__":
    tasks = {"core": tune_core, "cap": tune_cap, "spectral": tune_spectral, "temperature": tune_temperature}
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=tasks)
    tasks[ap.parse_args().task]()
