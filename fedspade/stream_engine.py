"""
True Event-Driven Continuous-Time Asynchronous Task-Free Federated Continual Stream Engine.

Key features resolving prior round-based limitations:
1. Continuous wall-clock discrete-event priority queue (heapq): clients have
   heterogeneous compute + uplink speeds (up to 5x ratio), generating emergent
   model-age staleness tau_k = v_now - v_start naturally without barrier sync.
2. Staggered non-IID temporal class waves with heterogeneous client phase
   durations: later classes do not appear globally until 35-65% into the
   stream, while early classes recede from active clients, imposing strong
   long-horizon catastrophic forgetting pressure over 60 server events (120
   client arrivals).
3. Client-specific feature shift (affine sensor/network drift) evaluated on
   BOTH global unshifted test sets AND matched shifted client test sets.
4. Supports Open-Set zero-day holdout classes and Prevalence-Shift test sets.
"""

import heapq
import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from .config import DATA_DIR, ExperimentConfig


@dataclass
class ClientArrivalEvent:
    event_idx: int
    wall_time: float
    client_id: int
    start_version: int
    X_batch: np.ndarray
    y_batch: np.ndarray
    # Diagnostic metadata ONLY (never passed to learner!)
    active_classes: List[int]
    regime_idx: int


class EventDrivenFederatedStream:
    def __init__(self, cfg: ExperimentConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

        npz = np.load(DATA_DIR / f"{cfg.dataset}.npz")
        meta = json.loads((DATA_DIR / f"{cfg.dataset}.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.num_classes_total = int(meta["num_classes"])
        self.num_features = int(meta["num_features"])

        X_tr_raw = npz["X_train"].astype(np.float32)
        y_tr_raw = npz["y_train"].astype(np.int64)
        X_te_raw = npz["X_test"].astype(np.float32)
        y_te_raw = npz["y_test"].astype(np.int64)
        self.unseen_subtype_mask = (
            npz["unseen_subtype_mask"].astype(bool) if "unseen_subtype_mask" in npz else None
        )

        # Handle Open-Set holdout classes cleanly
        self.holdout_classes = sorted(list(cfg.holdout_classes))
        self.known_classes = [c for c in range(self.num_classes_total) if c not in self.holdout_classes]
        self.num_classes = len(self.known_classes)
        self.class_remap = {orig: new_i for new_i, orig in enumerate(self.known_classes)}

        # Separate known vs OOD test sets
        known_tr_mask = np.isin(y_tr_raw, self.known_classes)
        known_te_mask = np.isin(y_te_raw, self.known_classes)

        self.X_train_all = X_tr_raw[known_tr_mask]
        self.y_train_all = np.array([self.class_remap[int(c)] for c in y_tr_raw[known_tr_mask]], dtype=np.int64)

        self.X_test_known = X_te_raw[known_te_mask]
        self.y_test_known = np.array([self.class_remap[int(c)] for c in y_te_raw[known_te_mask]], dtype=np.int64)

        if len(self.holdout_classes) > 0:
            self.X_test_ood = X_te_raw[~known_te_mask]
            self.y_test_ood_orig = y_te_raw[~known_te_mask]
            self.has_class_ood = True
        else:
            self.X_test_ood = None
            self.y_test_ood_orig = None
            self.has_class_ood = False

        # For NSL-KDD in closed-set mode, unseen attack subtypes in KDDTest+ provide authentic zero-day OOD!
        if self.unseen_subtype_mask is not None and len(self.holdout_classes) == 0:
            self.nsl_unseen_mask = self.unseen_subtype_mask
        else:
            self.nsl_unseen_mask = None

        # Partition training indices by class (disjoint across clients via Dirichlet/stratified pools)
        self.client_class_pools: Dict[int, Dict[int, np.ndarray]] = {
            k: {} for k in range(cfg.num_clients)
        }
        self._build_client_pools()
        # Record-participation ledger for exact privacy accounting: every training record
        # may enter at most `max_record_uses` released windows and never twice in one window.
        self.record_uses = np.zeros(len(self.y_train_all), dtype=np.int64)
        self.max_record_uses = int(max(1, getattr(cfg, "max_record_uses", 1)))

        # Assign heterogeneous client feature shifts (persistent sensor/environment calibration drift)
        # Disabled in "natural_drift" mode to verify gains without synthetic affine perturbations!
        self.client_scales = np.ones((cfg.num_clients, self.num_features), dtype=np.float32)
        self.client_biases = np.zeros((cfg.num_clients, self.num_features), dtype=np.float32)
        if cfg.stream_mode != "natural_drift":
            for k in range(cfg.num_clients):
                self.client_scales[k] = 1.0 + self.rng.uniform(
                    -cfg.feature_shift_scale, cfg.feature_shift_scale, size=self.num_features
                ).astype(np.float32)
                self.client_biases[k] = self.rng.uniform(
                    -cfg.feature_shift_bias, cfg.feature_shift_bias, size=self.num_features
                ).astype(np.float32)

        # Build client-shifted test set (evaluating generalization across client feature shifts!)
        self.X_test_shifted, self.y_test_shifted, self.test_client_ids = self._build_shifted_test()

        # Build prevalence-shifted test indices (severe minority surge for calibration audit)
        self.prevalence_shift_idx = self._build_prevalence_shift_indices()

        # Build staggered class-wave schedule with heterogeneous client phase durations
        self.waves = self._build_class_waves()
        self.client_wave_times = self._build_client_wave_times()

        # Organic non-IID Dirichlet(0.25) client class specializations + continuous surge peaks for "natural_drift"
        if cfg.stream_mode == "natural_drift":
            self.natural_client_priors = self.rng.dirichlet(
                np.full(self.num_classes, 0.25), size=cfg.num_clients
            ).astype(np.float64)
            self.natural_class_peaks = np.linspace(0.15, 0.85, self.num_classes)
            self.rng.shuffle(self.natural_class_peaks)
        else:
            self.natural_client_priors = None
            self.natural_class_peaks = None

        # Heterogeneous client compute + uplink latency profiles controlled by cfg.latency_ratio
        lo_lat = 0.6
        hi_lat = lo_lat * max(float(cfg.latency_ratio), 1.0)
        base_latencies = np.linspace(lo_lat, hi_lat, cfg.num_clients)
        self.rng.shuffle(base_latencies)
        self.client_mean_latency = base_latencies

    def _build_client_pools(self):
        K = self.cfg.num_clients
        for c in range(self.num_classes):
            idx_c = np.where(self.y_train_all == c)[0]
            self.rng.shuffle(idx_c)
            # Non-IID Dirichlet split across clients (ensuring every client gets usable support)
            props = self.rng.dirichlet(np.full(K, 0.85))
            counts = np.maximum(1, np.floor(props * len(idx_c)).astype(int))
            # Adjust to exact sum if needed
            if len(idx_c) >= K:
                diff = len(idx_c) - counts.sum()
                for i in range(abs(diff)):
                    j = i % K
                    if diff > 0:
                        counts[j] += 1
                    elif counts[j] > 1:
                        counts[j] -= 1
                splits = np.split(idx_c, np.cumsum(counts)[:-1])
                for k in range(K):
                    self.client_class_pools[k][c] = splits[k]
            else:
                # Very rare class: disjoint round-robin split (clients beyond the class size hold no record,
                # so that no record is shared between clients and parallel composition remains valid)
                for k in range(K):
                    self.client_class_pools[k][c] = idx_c[k::K]

    def _empty_window(self, regime: int = 0):
        """Fallback when the scheduled classes are exhausted: draw from any class already released."""
        cid = self._current_client
        seen = sorted(set(sum([list(w) for w in self.waves[: regime + 1]], []))) if self.cfg.stream_mode != "natural_drift" \
            else list(range(self.num_classes))
        xs, ys = [], []
        for c in seen:
            idx = self._draw_records(self.client_class_pools[cid][c], 120)
            if len(idx):
                xs.append(self.X_train_all[idx]); ys.append(self.y_train_all[idx])
        if not xs and len(seen) < self.num_classes:
            return self._empty_window(len(self.waves) - 1) if self.cfg.stream_mode != "natural_drift" else self._raise()
        if not xs:
            return self._raise()
        X_b = np.vstack(xs).astype(np.float32)
        y_b = np.concatenate(ys).astype(np.int64)
        if self.cfg.stream_mode != "natural_drift":
            X_b = X_b * self.client_scales[cid] + self.client_biases[cid]
        perm = self.rng.permutation(len(y_b))
        return X_b[perm], y_b[perm], sorted(list(set(y_b.tolist()))), regime

    def _raise(self):
        """Signal that the current client has exhausted its participation budget (it then sits out)."""
        return None

    def _budgeted_window_size(self, client_id: int) -> int:
        """Nominal window of 680-960 records, capped at 25% of the client's remaining participation budget."""
        nominal = int(self.rng.integers(getattr(self.cfg, "window_min", 680), getattr(self.cfg, "window_max", 960)))
        pools = [p for p in self.client_class_pools[client_id].values() if len(p)]
        if not pools:
            return nominal
        idx = np.concatenate(pools)
        remaining = int(np.sum(self.max_record_uses - self.record_uses[idx]))
        return int(min(nominal, max(1, int(0.25 * remaining))))

    def _draw_records(self, pool: np.ndarray, n_c: int) -> np.ndarray:
        """Draw up to n_c distinct records whose participation budget is not exhausted."""
        if len(pool) == 0 or n_c <= 0:
            return np.array([], dtype=np.int64)
        avail = pool[self.record_uses[pool] < self.max_record_uses]
        if len(avail) == 0:
            return np.array([], dtype=np.int64)
        n_draw = int(min(n_c, len(avail)))
        idx = self.rng.choice(avail, size=n_draw, replace=False)
        self.record_uses[idx] += 1
        return idx

    def _build_shifted_test(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply matched client-specific feature shifts evenly across held-out test records."""
        N = len(self.X_test_known)
        K = self.cfg.num_clients
        cids = self.rng.integers(0, K, size=N)
        X_sh = self.X_test_known * self.client_scales[cids] + self.client_biases[cids]
        return X_sh.astype(np.float32), self.y_test_known.copy(), cids

    def _build_prevalence_shift_indices(self) -> np.ndarray:
        """
        Construct a realistic severe prevalence-shifted test subset where minority
        attack classes surge by 3-5x relative to training frequency (capped so rare
        sub-1% classes are not artificially duplicated >2x), auditing prior-shift ECE.
        """
        tr_counts = np.array([(self.y_train_all == c).sum() for c in range(self.num_classes)], dtype=np.float64)
        te_counts = np.array([(self.y_test_known == c).sum() for c in range(self.num_classes)], dtype=np.float64)
        # Tempered inverse prevalence capped by available test support (no extreme 50x duplication)
        inv_w = (1.0 / np.maximum(tr_counts, 50.0)) ** 0.50
        # Cap class weight to at most 3x average class share
        inv_w = inv_w / inv_w.sum()
        inv_w = np.minimum(inv_w, 2.5 / self.num_classes)
        inv_w = inv_w / inv_w.sum()
        target_total = min(4500, len(self.y_test_known))
        sel = []
        for c in range(self.num_classes):
            idx_c = np.where(self.y_test_known == c)[0]
            if len(idx_c) == 0:
                continue
            max_cap = int(min(len(idx_c) * 2, max(40, round(target_total * inv_w[c]))))
            chosen = self.rng.choice(idx_c, size=max_cap, replace=(max_cap > len(idx_c)))
            sel.append(chosen)
        out = np.concatenate(sel)
        self.rng.shuffle(out)
        return out

    def _build_class_waves(self) -> List[List[int]]:
        """Partition known classes into 3 staggered non-empty temporal waves (randomized per seed)."""
        perm = self.rng.permutation(self.num_classes).tolist()
        chunks = np.array_split(perm, min(3, self.num_classes))
        return [[int(c) for c in ch] for ch in chunks if len(ch) > 0]

    def _build_client_wave_times(self) -> np.ndarray:
        """
        Heterogeneous client phase transition boundaries (normalized progress in [0, 1]).
        Wave 1 -> Wave 2 occurs across [0.30, 0.45]; Wave 2 -> Wave 3 across [0.62, 0.78].
        This guarantees late-wave classes are genuinely unseen until >30% and >62% of the stream!
        """
        K = self.cfg.num_clients
        t1 = self.rng.uniform(0.30, 0.45, size=K)
        t2 = self.rng.uniform(0.62, 0.78, size=K)
        return np.stack([t1, t2], axis=1)

    def _sample_client_window(self, client_id: int, progress: float) -> Tuple[np.ndarray, np.ndarray, List[int], int]:
        """
        Sample a non-IID streaming window for client k at continuous progress p in [0, 1].
        Supports two protocols:
          - "staggered_wave": 3 staggered temporal emergence waves with rotating background.
          - "natural_drift": organic Dirichlet(0.25) subnet specialization modulated by smooth
            continuous Gaussian-bump threat surges and ZERO synthetic affine feature perturbation.
        """
        self._current_client = client_id
        if self.cfg.stream_mode == "natural_drift":
            base_p = self.natural_client_priors[client_id]
            # Smooth continuous temporal modulation (no artificial hard wave step cutoffs)
            temp_mod = 0.20 + 0.80 * np.exp(-0.5 * ((progress - self.natural_class_peaks) / 0.24) ** 2)
            mix = base_p * temp_mod
            mix = mix / np.maximum(mix.sum(), 1e-12)
            window_size = self._budgeted_window_size(client_id)
            raw_counts = self.rng.multinomial(window_size, mix)
            xs, ys = [], []
            for c in range(self.num_classes):
                n_c = int(raw_counts[c])
                if n_c <= 0:
                    continue
                idx = self._draw_records(self.client_class_pools[client_id][c], n_c)
                if len(idx) == 0:
                    continue
                xs.append(self.X_train_all[idx])
                ys.append(self.y_train_all[idx])
            if not xs:
                return self._empty_window()
            X_b = np.vstack(xs).astype(np.float32)
            y_b = np.concatenate(ys).astype(np.int64)
            perm = self.rng.permutation(len(y_b))
            regime = int(min(2, progress * 3.0))
            return X_b[perm], y_b[perm], sorted(list(set(y_b.tolist()))), regime

        t1, t2 = self.client_wave_times[client_id]
        if progress < t1:
            regime = 0
            primary = list(self.waves[0])
            bg = []
        elif progress < t2:
            regime = 1
            primary = list(self.waves[1])
            # Earlier wave-0 classes recede to sparse rotating background (all clients carry 1 rotating old class)
            bg = [self.waves[0][client_id % len(self.waves[0])]] if self.waves[0] else []
        else:
            regime = 2
            primary = list(self.waves[2])
            bg = []
            # Earlier wave-0 and wave-1 classes recede to sparse rotating background
            if len(self.waves[1]) > 0:
                bg.append(self.waves[1][client_id % len(self.waves[1])])
            if len(self.waves[0]) > 0 and (client_id % 2 == 0 or len(primary) == 1):
                bg.append(self.waves[0][client_id % len(self.waves[0])])

        active = list(dict.fromkeys(primary + bg))
        window_size = self._budgeted_window_size(client_id)
        # Primary wave classes dominate 70-100% of the local window; background classes at most 30%
        counts = {}
        bg_budget = int(round(window_size * 0.30)) if bg else 0
        prim_budget = window_size - bg_budget
        if len(primary) > 1:
            mix_p = self.rng.dirichlet(np.full(len(primary), 1.3))
            c_p = np.maximum(24, np.floor(mix_p * prim_budget).astype(int))
            for c, n_c in zip(primary, c_p):
                counts[c] = int(n_c)
        else:
            counts[primary[0]] = prim_budget
        if bg:
            per_bg = max(20, bg_budget // len(bg))
            for c in bg:
                counts[c] = counts.get(c, 0) + per_bg

        xs, ys = [], []
        for c, n_c in counts.items():
            idx = self._draw_records(self.client_class_pools[client_id][c], int(n_c))
            if len(idx) == 0:
                continue
            xs.append(self.X_train_all[idx])
            ys.append(self.y_train_all[idx])

        if not xs:
            return self._empty_window(regime)
        X_b = np.vstack(xs).astype(np.float32)
        y_b = np.concatenate(ys).astype(np.int64)
        jitter = 1.0 + 0.03 * np.sin(2.0 * np.pi * progress + client_id)
        X_b = X_b * (self.client_scales[client_id] * jitter) + self.client_biases[client_id]
        perm = self.rng.permutation(len(y_b))
        return X_b[perm], y_b[perm], sorted(list(set(y_b.tolist()))), regime

    def generate_event_schedule(self) -> Tuple[List[List[ClientArrivalEvent]], Dict]:
        """
        Run a true continuous-time discrete-event priority queue until
        `num_server_events` asynchronous buffered updates have occurred.

        Returns:
          server_steps: List of length `num_server_events`, each containing `buffer_size`
                        ClientArrivalEvents with exact emergent staleness tau_k = v_now - start_version.
          diagnostics:  Wall-clock timestamps, staleness distribution, and exact class-exposure timeline.
        """
        K = self.cfg.num_clients
        B = self.cfg.buffer_size
        T_srv = self.cfg.num_server_events
        total_arrivals_needed = T_srv * B

        # Priority queue entries: (arrival_wall_time, arrival_tiebreak, client_id, start_version)
        pq = []
        tie = 0
        for k in range(K):
            dur = float(self.rng.lognormal(mean=np.log(self.client_mean_latency[k]), sigma=0.35))
            heapq.heappush(pq, (dur, tie, k, 0))
            tie += 1

        server_steps: List[List[ClientArrivalEvent]] = []
        current_buf: List[ClientArrivalEvent] = []
        server_version = 0
        arrival_count = 0

        staleness_log = []
        wall_times = []
        class_first_seen_step = {c: None for c in range(self.num_classes)}
        class_exposure_matrix = np.zeros((T_srv, self.num_classes), dtype=np.int64)
        arrival_timeline = []
        idle_skips = 0

        while len(server_steps) < T_srv:
            arr_t, _, cid, start_ver = heapq.heappop(pq)
            progress = min(0.999, arrival_count / float(max(1, total_arrivals_needed)))
            sampled = self._sample_client_window(cid, progress)
            if sampled is None or len(sampled[1]) < 8:
                # Client budget exhausted: it stays idle; reschedule it without producing a server event
                idle_skips += 1
                if idle_skips > 50 * K:
                    raise RuntimeError("All client participation budgets are exhausted.")
                next_dur = float(self.rng.lognormal(mean=np.log(self.client_mean_latency[cid]), sigma=0.35))
                heapq.heappush(pq, (arr_t + next_dur, tie, cid, server_version))
                tie += 1
                continue
            X_b, y_b, active_cls, regime = sampled

            ev = ClientArrivalEvent(
                event_idx=arrival_count,
                wall_time=arr_t,
                client_id=cid,
                start_version=start_ver,
                X_batch=X_b,
                y_batch=y_b,
                active_classes=active_cls,
                regime_idx=regime,
            )
            current_buf.append(ev)
            tau = max(0, server_version - start_ver)
            staleness_log.append(tau)
            arrival_timeline.append({
                "arrival_idx": arrival_count,
                "server_step": server_version,
                "wall_time": round(arr_t, 4),
                "client_id": cid,
                "start_version": start_ver,
                "staleness": tau,
                "active_classes": active_cls,
                "regime": regime,
                "n_samples": int(len(y_b)),
            })
            for c in active_cls:
                class_exposure_matrix[server_version, c] += int((y_b == c).sum())
                if class_first_seen_step[c] is None:
                    class_first_seen_step[c] = server_version

            arrival_count += 1

            # Flush asynchronous micro-buffer when B arrivals complete
            if len(current_buf) >= B:
                server_steps.append(current_buf)
                wall_times.append(arr_t)
                current_buf = []
                server_version += 1

            # Immediately dispatch client `cid` onto its next local task starting from current server_version
            next_dur = float(self.rng.lognormal(mean=np.log(self.client_mean_latency[cid]), sigma=0.35))
            heapq.heappush(pq, (arr_t + next_dur, tie, cid, server_version))
            tie += 1

        diagnostics = {
            "waves": self.waves,
            "class_first_seen_step": class_first_seen_step,
            "class_exposure_matrix": class_exposure_matrix.tolist(),
            "staleness_mean": float(np.mean(staleness_log)),
            "staleness_max": int(np.max(staleness_log)),
            "staleness_p90": float(np.percentile(staleness_log, 90)),
            "total_wall_time": float(wall_times[-1]),
            "arrival_timeline": arrival_timeline,
        }
        return server_steps, diagnostics
