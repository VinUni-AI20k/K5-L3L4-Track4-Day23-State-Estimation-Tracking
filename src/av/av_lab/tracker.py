"""Tracker của nhánh AV (given code): ghép các TODO trong ``solution.py`` thành vòng lặp tracking.

Một scan LiDAR (10 Hz):

1. đổi detection từ hệ ego sang hệ world (tư thế ego biết trước, Day 21);
   ``R_j = (r_scale * sigma_nominal(range_j))^2 I``;
2. **predict** mọi track (TODO 1);
3. **ghép**: cost Mahalanobis có gate χ² (TODO 3) hoặc khoảng cách Euclid cố định (baseline),
   gán Hungarian/greedy (TODO 4), hai tầng điểm cao/thấp nếu bật ``byte`` (TODO 6);
   track "tentative" chỉ ghép với detection điểm cao còn lại;
4. **update** (TODO 2); nếu bật ``oru`` và track vừa trở lại sau ít nhất 1 bước thiếu phép đo (``gap`` ≥ 2 bước kể từ lần update cuối) thì chạy lại
   quãng mất dấu bằng phép đo ảo (TODO 7);
5. **vòng đời** (TODO 5), **sinh track** từ detection điểm cao chưa ghép (``score >= new_thresh``);
6. **xuất** track "confirmed" vừa được ghép (hoặc còn dự đoán tối đa ``output_coast`` bước).

Tracker chỉ đọc ``measurements()``; ``score`` mới dùng ``ground_truth()``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from avsim.sensors import LIDAR, to_world
from day23_common.assign import linear_sum_assignment
from day23_common.metrics import Sequence, dist_similarity, evaluate, keep_not_ignored

from . import solution as S
from .rush_hour import sigma_nominal


@dataclass
class Config:
    """Mọi núm chỉnh. Thí nghiệm A-D chỉ đổi các trường này."""

    sigma_a: float = 1.0      # m/s^2, process noise (gia tốc trắng)
    r_scale: float = 1.0      # nhân ĐỘ LỆCH CHUẨN: R = (r_scale * sigma_nominal(r))^2, nên r_scale 2 = phương sai ×4
    cost: str = "mahalanobis"  # "mahalanobis" (TODO 3) | "euclid" (baseline, gate euclid_gate m)
    euclid_gate: float = 2.0
    gate: float = 9.21        # χ² 99 %, 2 dof
    assoc: str = "hungarian"  # "hungarian" | "greedy"
    byte: bool = True
    high: float = 0.5
    low: float = 0.1
    new_thresh: float = 0.6
    oru: bool = False
    n_init: int = 3
    max_age: int = 10         # bước (1 s ở 10 Hz)
    output_coast: int = 0

    def as_dict(self) -> dict:
        return asdict(self)


def euclid_cost(xs, zs, gate_m=2.0):
    """Baseline (given): khoảng cách Euclid giữa vị trí dự đoán và detection, gate cố định."""
    xs = np.asarray(xs, float).reshape(-1, 4)
    zs = np.asarray(zs, float).reshape(-1, 2)
    if len(xs) == 0 or len(zs) == 0:
        return np.zeros((len(xs), len(zs)))
    d = np.linalg.norm(xs[:, None, :2] - zs[None, :, :], axis=2)
    return np.where(d <= gate_m, d, S.INF_COST)


def scans(env):
    """Detection theo bước: list ``(z_world (M,2), scores (M,), ranges (M,))``."""
    m = env.measurements()
    zw = to_world(m["ego_pose"], LIDAR, m["z"]) if len(m["z"]) else np.zeros((0, 2))
    rng = np.hypot(m["z"][:, 0], m["z"][:, 1]) if len(m["z"]) else np.zeros(0)
    out = []
    for k in range(env.n):
        sel = m["k"] == k
        out.append((zw[sel], m["score"][sel], rng[sel]))
    return out


class Tracker:
    def __init__(self, cfg: Config | None = None, dt: float = 0.1):
        self.cfg = cfg or Config()
        self.dt = dt
        self.tracks: list[dict] = []
        self.next_id = 1
        self.nis: list[float] = []

    def _new(self, z, R):
        P = np.zeros((4, 4))
        P[:2, :2] = R
        P[2:, 2:] = np.eye(2) * 10.0 ** 2   # unseen velocity: up to ~20 m/s (2 sigma) either way
        tr = {"id": self.next_id, "x": np.r_[z, 0.0, 0.0], "P": P, "state": "tentative", "hits": 1,
              "time_since_update": 0, "snap": (np.r_[z, 0.0, 0.0], P.copy(), np.array(z, float)), "nis": np.nan}
        if self.cfg.n_init <= 1:
            tr["state"] = "confirmed"
        self.next_id += 1
        self.tracks.append(tr)

    def step(self, z, scores, ranges):
        cfg, dt = self.cfg, self.dt
        R = np.array([np.eye(2) * (cfg.r_scale * sigma_nominal(r)) ** 2 for r in ranges]).reshape(-1, 2, 2)
        for tr in self.tracks:
            tr["x"], tr["P"] = S.kf_predict(tr["x"], tr["P"], dt, cfg.sigma_a)
            tr["nis"] = np.nan
        active = [i for i, tr in enumerate(self.tracks) if tr["state"] == "confirmed"]
        tentative = [i for i, tr in enumerate(self.tracks) if tr["state"] == "tentative"]

        def cost_fn(tids, dids):
            if not tids or not dids:
                return np.zeros((len(tids), len(dids)))
            xs = np.array([self.tracks[i]["x"] for i in tids])
            if cfg.cost == "euclid":
                return euclid_cost(xs, z[dids], cfg.euclid_gate)
            Ps = np.array([self.tracks[i]["P"] for i in tids])
            return S.mahalanobis_cost(xs, Ps, z[dids], R[dids], cfg.gate)

        g1 = cfg.euclid_gate if cfg.cost == "euclid" else cfg.gate
        g2 = cfg.euclid_gate * 0.8 if cfg.cost == "euclid" else 5.99
        if cfg.byte:
            matches, _, free_high = S.two_stage_associate(cost_fn, active, scores, cfg.high, cfg.low, cfg.assoc, g1, g2)
        else:
            hi = [int(j) for j in np.nonzero(scores >= cfg.high)[0]]
            m, _, uc = S.associate(cost_fn(active, hi), cfg.assoc, g1) if active and hi else ([], [], list(range(len(hi))))
            matches = [(active[i], hi[j]) for i, j in m]
            free_high = [hi[j] for j in uc]
        m3, _, uc3 = S.associate(cost_fn(tentative, free_high), cfg.assoc, g1) if tentative and free_high \
            else ([], [], list(range(len(free_high))))
        matches += [(tentative[i], free_high[j]) for i, j in m3]
        unmatched = [free_high[j] for j in uc3]

        matched = set()
        for ti, dj in matches:
            tr = self.tracks[ti]
            gap = tr["time_since_update"] + 1          # steps since the last real update
            x_u, P_u, nis = S.kf_update(tr["x"], tr["P"], z[dj], R[dj])   # NIS vs the (coasted) prediction
            self.nis.append(nis)
            tr["nis"] = nis
            if cfg.oru and gap >= 2:
                xl, Pl, zl = tr["snap"]
                x_u, P_u = S.oru_reupdate(xl, Pl, zl, z[dj], gap, dt, cfg.sigma_a, R[dj])
            tr["x"], tr["P"] = x_u, P_u
            tr["snap"] = (tr["x"].copy(), tr["P"].copy(), np.array(z[dj], float))
            matched.add(ti)
        for i, tr in enumerate(self.tracks):
            S.lifecycle_step(tr, i in matched, cfg.n_init, cfg.max_age)
        self.tracks = [tr for tr in self.tracks if tr["state"] != "deleted"]
        for dj in unmatched:
            if scores[dj] >= cfg.new_thresh:
                self._new(z[dj], R[dj])
        return [(tr["id"], tr["x"].copy(), tr["P"].copy(), tr["nis"]) for tr in self.tracks
                if tr["state"] == "confirmed" and tr["time_since_update"] <= cfg.output_coast]


def run(env, cfg: Config | None = None):
    """Chạy cả kịch bản. Trả ``(outputs, nis)``; ``outputs[k]`` = list ``(id, x4, P4, nis)``."""
    trk = Tracker(cfg, env.dt)
    outs = [trk.step(*sc) for sc in scans(env)]
    return outs, np.array(trk.nis)


def score(env, outputs, nis=None) -> dict:
    """HOTA / IDF1 / MOTA (TrackEval, similarity = max(0, 1 - d/4 m)) + RMSE + NIS."""
    tr = env.ground_truth()
    seq = Sequence()
    pe, ve = [], []
    for k, out in enumerate(outputs):
        g = np.nonzero(tr["scorable"][k])[0]
        ign = np.nonzero(~tr["scorable"][k] & tr["visible_any"][k])[0]
        gid = tr["ids"][g]
        ids = np.array([o[0] for o in out], int)
        xs = np.array([o[1] for o in out]).reshape(-1, 4)
        keep = keep_not_ignored(dist_similarity(tr["pos"][k, g], xs[:, :2]),
                                dist_similarity(tr["pos"][k, ign], xs[:, :2]))   # vehicles outside the scored region
        ids, xs = ids[keep], xs[keep]
        sim = dist_similarity(tr["pos"][k, g], xs[:, :2])
        seq.add(gid, ids, sim)
        if len(g) and len(xs):
            r, c = linear_sum_assignment(-sim)
            for i, j in zip(r, c):
                if sim[i, j] >= 0.5:
                    pe.append(np.sum((xs[j, :2] - tr["pos"][k, g[i]]) ** 2))
                    ve.append(np.sum((xs[j, 2:] - tr["vel"][k, g[i]]) ** 2))
    m = evaluate(seq)
    m["RMSE_pos"] = round(float(np.sqrt(np.mean(pe))), 3) if pe else float("nan")
    m["RMSE_vel"] = round(float(np.sqrt(np.mean(ve))), 3) if ve else float("nan")
    if nis is not None and len(nis):
        m["NIS_mean"] = round(float(np.mean(nis)), 3)
        m["NIS_in95"] = round(float(np.mean((nis >= 0.0506) & (nis <= 7.378))), 3)  # chi2 dof 2, 2.5 % .. 97.5 %
    m["n_tracks"] = len({o[0] for out in outputs for o in out})
    return m


def viewer_log(env, outputs, label="day23"):
    """Log cho trình xem AV-SIM (track của bạn, sự thật, detection). Mở bằng ``avsim.show.viewer_html``."""
    from avsim.replay import estimates_to_log, pack_tracks
    per = [[(o[0], o[1], o[2], (o[3] if np.isfinite(o[3]) else None), 2) for o in out] for out in outputs]
    est = pack_tracks(env.n, per, max_tracks=32)
    log = estimates_to_log(env, est, label=label, nis_dof=2)
    log.setdefault("meta", {})["title"] = "Giờ cao điểm · Day 23"
    return log
