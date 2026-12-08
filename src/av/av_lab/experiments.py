"""Thí nghiệm A-C, chẩn đoán và trình xem của nhánh AV (given code)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from day23_common.diagnose import id_changes
from day23_common.metrics import dist_similarity

from . import solution as S
from .rush_hour import RushHour
from .tracker import Config, run, score, viewer_log

BRANCH = "av"
HERE = Path(__file__).resolve().parents[1]
SOLUTION = "av_lab/solution.py"
DENSITIES = ("normal", "dense")
CHOICES = {"assoc": ("hungarian", "greedy"), "cost": ("mahalanobis", "euclid")}
SUMMARY_KEYS = ["HOTA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "RMSE_pos", "NIS_mean"]

# A · process noise sigma_a (m/s^2) × R scale. Default first.
_A = [(1.0, 1.0)] + [(sa, rs) for rs in (1.0, 2.0, 3.0) for sa in (1.0, 2.0, 4.0, 8.0) if (sa, rs) != (1.0, 1.0)]
# B · association ladder (selection on "normal"; "dense" rows are for the report)
_B = [("Euclid 2 m · greedy · 1 tầng", {"cost": "euclid", "assoc": "greedy", "byte": False}),
      ("Mahalanobis · greedy · 1 tầng", {"assoc": "greedy", "byte": False}),
      ("Mahalanobis · Hungarian · 1 tầng", {"byte": False}),
      ("+ ByteTrack 2 tầng", {}),
      ("Euclid 2 m · Hungarian · 2 tầng", {"cost": "euclid"})]
# C · lifecycle: n_init × max_age (steps, 10 Hz). Default first.
_C = [(3, 10)] + [(n, a) for n in (1, 3, 5) for a in (3, 10, 40) if (n, a) != (3, 10)]

EXPERIMENTS = {
    "A": {"grid": [(f"σa {sa:g} · σR×{rs:g}", {"sigma_a": sa, "r_scale": rs}, "normal") for sa, rs in _A], "base_from": None},
    "B": {"grid": [(lab, ov, "normal") for lab, ov in _B] + [(lab + " (dense)", ov, "dense") for lab, ov in _B],
          "base_from": "A", "eval_all": True, "select_density": "normal"},
    "C": {"grid": [(f"n_init {n} · max_age {a}", {"n_init": n, "max_age": a}, "normal") for n, a in _C],
          "base_from": "B"},
}


def make_env(seed, density="normal"):
    return RushHour(int(seed), density=density)


def extra_columns(env, outs, nis, cfg):
    """Kết luận của TODO 7 về NIS (bộ lọc có trung thực không)."""
    try:
        v = S.nis_check(nis, 2)
        return {"NIS_verdict": v["verdict"]}
    except NotImplementedError:
        return {"NIS_verdict": "TODO 7"}


def todo_smoke() -> dict:
    x = np.array([10.0, 2.0, 8.0, 0.0])
    P = np.eye(4)
    calls = {
        "TODO 1 kf_predict": lambda: S.kf_predict(x, P, 0.1, 1.0),
        "TODO 2 kf_update": lambda: S.kf_update(x, P, x[:2], np.eye(2) * 0.1),
        "TODO 3 mahalanobis_cost": lambda: S.mahalanobis_cost(x[None], P[None], x[None, :2], np.eye(2)[None]),
        "TODO 4 associate": lambda: S.associate(np.array([[0.1, 0.9], [0.8, 0.2]]), "greedy"),
        "TODO 5 lifecycle_step": lambda: S.lifecycle_step({"state": "tentative", "hits": 1, "time_since_update": 0}, True),
        "TODO 6 two_stage_associate": lambda: S.two_stage_associate(lambda a, b: np.zeros((len(a), len(b))), [0], np.array([0.9])),
        "TODO 7 nis_check": lambda: S.nis_check(np.array([1.0, 2.0, 3.0]), 2),
    }
    out = {}
    for k, f in calls.items():
        try:
            f()
            out[k] = "ok"
        except NotImplementedError:
            out[k] = "chưa làm"
        except Exception as e:  # noqa: BLE001
            out[k] = f"lỗi: {type(e).__name__}: {e}"
    return out


def diagnose(env, outs) -> dict:
    """Phân loại các lần một vật đổi ID: loại vật, khoảng mất dấu, cặp xe máy song song, sau xe buýt."""
    tr = env.ground_truth()
    sims, tids, gids = [], [], []
    for k, out in enumerate(outs):
        g = np.nonzero(tr["scorable"][k])[0]
        gids.append(tr["ids"][g])
        tids.append([o[0] for o in out])
        sims.append(dist_similarity(tr["pos"][k, g], np.array([o[1][:2] for o in out]).reshape(-1, 2)))
    ev, n_frag = id_changes(gids, tids, sims)
    kind = dict(zip(tr["ids"].tolist(), tr["kind"]))
    idx = {int(a): j for j, a in enumerate(tr["ids"])}
    d = {"id_changes": len(ev), "swap_0gap": 0, "gap_2_10": 0, "gap_11plus": 0, "bike": 0, "car_bus": 0,
         "pair_bikes": 0, "after_occlusion": 0, "lost_tracks": n_frag}
    for k, gid, _, _, gap in ev:
        d["swap_0gap" if gap <= 1 else "gap_2_10" if gap <= 10 else "gap_11plus"] += 1
        d["bike" if kind[gid] == "bike" else "car_bus"] += 1
        if gid in tr["pair"]:
            d["pair_bikes"] += 1
        if tr["occluded"][max(0, k - gap):k, idx[gid]].max(initial=0) >= 0.5:
            d["after_occlusion"] += 1
    d["_events"] = [{"t_s": round(k * 0.1, 1), "actor": gid, "kind": kind[gid], "old_id": a, "new_id": b,
                     "gap_steps": gap, "pair_bike": gid in tr["pair"],
                     "after_occlusion": bool(tr["occluded"][max(0, k - gap):k, idx[gid]].max(initial=0) >= 0.5)}
                    for k, gid, a, b, gap in ev]
    return d


def view(env, outs, path, title="Day 23 · AV"):
    """Trình xem AV-SIM (3D, offline): track của bạn, sự thật, detection LiDAR."""
    from avsim.show import viewer_html
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    viewer_html(viewer_log(env, outs, label=title), str(path), theme="light")
