"""Tracker của nhánh Robot (given code): ghép các TODO trong ``solution.py`` thành một vòng lặp.

Một khung (10 Hz):

1. **predict** mọi track (TODO 1), rồi **bù chuyển động camera** từ yaw odometry (TODO 8, nếu bật).
2. **ghép**: tầng 1 với detection điểm cao, tầng 2 với detection điểm thấp (TODO 6, nếu bật
   ``byte``), cost ``1 - IoU`` (TODO 3) có thể trộn ngoại hình (TODO 7); thuật toán gán là
   Hungarian hoặc greedy (TODO 4). Track "tentative" chỉ được ghép với detection điểm cao còn lại.
3. **update** các cặp đã ghép (TODO 2), **vòng đời** của mọi track (TODO 5).
4. **sinh track** từ detection điểm cao chưa ghép có ``score >= new_thresh``.
5. **xuất** các track "confirmed" vừa được ghép ở khung này (``output_coast = 0``), hoặc còn
   đang dự đoán tối đa ``output_coast`` khung.

Không có id thật, vị trí thật hay danh tính thật trong tracker: chỉ ``scene.frames`` và
``scene.odom``. ``evaluate`` mới dùng ground truth.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from day23_common.metrics import Sequence, evaluate, iou_matrix, keep_not_ignored

from . import solution as S
from .world import DT, rotation_homography

H_BOX = np.hstack([np.eye(4), np.zeros((4, 4))])


@dataclass
class Config:
    """Mọi núm chỉnh của tracker. Thí nghiệm A-D chỉ đổi các trường này."""

    q: float = 0.6            # sigma_a = q * h (px/s^2): process noise theo chiều cao box
    r: float = 0.06           # sigma đo = r * h (px)
    assoc: str = "hungarian"  # "hungarian" | "greedy"
    min_iou: float = 0.2      # gate IoU tầng 1 (TODO 3)
    byte: bool = True         # ghép tầng 2 với detection điểm thấp (TODO 6)
    high: float = 0.6         # ngưỡng điểm cao
    low: float = 0.1          # ngưỡng điểm thấp (byte)
    new_thresh: float = 0.7   # điểm tối thiểu để sinh track mới
    appearance: bool = False  # trộn ngoại hình (TODO 7)
    cmc: bool = False         # bù chuyển động camera (TODO 8)
    n_init: int = 3
    max_age: int = 30         # khung (3 s ở 10 Hz)
    output_coast: int = 0     # xuất track đang dự đoán tối đa bao nhiêu khung
    reid_memory: int = 0      # BONUS: nhớ đặc trưng track đã xoá bao nhiêu khung (0 = tắt; cần appearance)
    reid_dist: float = 0.15   # BONUS: ngưỡng 1 - cos để lấy lại ID cũ

    def as_dict(self) -> dict:
        return asdict(self)


def _box_to_z(b):
    b = np.asarray(b, float)
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]])


def _x_to_box(x):
    cx, cy, w, h = x[:4]
    w, h = max(w, 1.0), max(h, 1.0)
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class Tracker:
    """Tracking-by-detection cho box ảnh."""

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.tracks: list[dict] = []
        self.next_id = 1
        self.nis: list[float] = []
        self.frame = 0
        self.gallery: list[tuple] = []   # BONUS re-ID: (id, emb, frame deleted)

    # -- helpers -------------------------------------------------------------------
    def _R(self, h):
        return np.diag((self.cfg.r * max(h, 8.0)) ** 2 * np.ones(4))

    def _new(self, box, emb):
        z = _box_to_z(box)
        reuse = None
        if self.cfg.reid_memory > 0 and self.cfg.appearance and self.gallery:
            reuse = S.reid_lookup([(g[0], g[1]) for g in self.gallery], emb, self.cfg.reid_dist)
        P = np.zeros((8, 8))
        P[:4, :4] = self._R(z[3])
        P[4:, 4:] = np.diag((1.0 * z[3]) ** 2 * np.array([1.0, 1.0, 0.25, 0.25]))
        tid = reuse if reuse is not None else self.next_id
        tr = {"id": tid, "x": np.r_[z, np.zeros(4)], "P": P, "state": "tentative", "hits": 1,
              "time_since_update": 0, "emb": S.ema_update(None, emb) if self.cfg.appearance else None}
        if self.cfg.n_init <= 1 or reuse is not None:
            tr["state"] = "confirmed"      # a recovered identity does not wait n_init frames again
        if reuse is not None:
            self.gallery = [g for g in self.gallery if g[0] != reuse]
        else:
            self.next_id += 1
        self.tracks.append(tr)

    def _cost(self, frame, track_ids, det_ids, min_iou):
        if not track_ids or not det_ids:
            return np.zeros((len(track_ids), len(det_ids)))
        tb = np.array([_x_to_box(self.tracks[i]["x"]) for i in track_ids])
        db = frame["boxes"][det_ids]
        c = S.iou_cost(tb, db, min_iou)
        # appearance only for high-score detections (BoT-SORT): a half-hidden person's feature is unreliable,
        # so the low-score second stage of ByteTrack uses IoU alone
        if self.cfg.appearance and np.all(frame["scores"][det_ids] >= self.cfg.high):
            te = np.array([self.tracks[i]["emb"] for i in track_ids])
            c = S.fuse_appearance(c, te, frame["emb"][det_ids])
        return c

    # -- one frame -----------------------------------------------------------------
    def step(self, frame, yaw_rate=0.0):
        cfg = self.cfg
        for tr in self.tracks:
            h = max(tr["x"][3], 8.0)
            # acceleration noise: centre q*h, size q*h/4 (a person's box changes size slower than it moves)
            tr["x"], tr["P"] = S.kf_predict(tr["x"], tr["P"], DT, np.array([1.0, 1.0, 0.25, 0.25]) * cfg.q * h)
        if cfg.cmc:
            Hm = rotation_homography(yaw_rate * DT)
            for tr in self.tracks:
                tr["x"] = S.cmc_warp(tr["x"], Hm)
        scores = frame["scores"]
        active = [i for i, tr in enumerate(self.tracks) if tr["state"] == "confirmed"]
        tentative = [i for i, tr in enumerate(self.tracks) if tr["state"] == "tentative"]

        def cost_fn(tids, dids):
            return self._cost(frame, tids, dids, cfg.min_iou)

        if cfg.byte:
            matches, _, free_high = S.two_stage_associate(cost_fn, active, scores, cfg.high, cfg.low, cfg.assoc,
                                                          max_cost_1=1.0 - cfg.min_iou, max_cost_2=0.5)
        else:
            hi = [int(j) for j in np.nonzero(scores >= cfg.high)[0]]
            m, _, uc = S.associate(cost_fn(active, hi), cfg.assoc, 1.0 - cfg.min_iou) if active and hi \
                else ([], [], list(range(len(hi))))
            matches = [(active[i], hi[j]) for i, j in m]
            free_high = [hi[j] for j in uc]
        # tentative tracks: only high-score detections that are still free (ByteTrack "unconfirmed")
        m3, _, uc3 = S.associate(cost_fn(tentative, free_high), cfg.assoc, 0.7) if tentative and free_high \
            else ([], [], list(range(len(free_high))))
        matches += [(tentative[i], free_high[j]) for i, j in m3]
        unmatched_dets = [free_high[j] for j in uc3]

        matched_tracks = set()
        for ti, dj in matches:
            tr = self.tracks[ti]
            z = _box_to_z(frame["boxes"][dj])
            tr["x"], tr["P"], nis = S.kf_update(tr["x"], tr["P"], z, self._R(z[3]), H_BOX)
            self.nis.append(nis)
            if cfg.appearance and scores[dj] >= cfg.high:      # update the look only from clear views
                tr["emb"] = S.ema_update(tr["emb"], frame["emb"][dj])
            matched_tracks.add(ti)
        for i, tr in enumerate(self.tracks):
            was_confirmed = tr["state"] == "confirmed"
            S.lifecycle_step(tr, i in matched_tracks, cfg.n_init, cfg.max_age)
            if was_confirmed and tr["state"] == "deleted" and cfg.reid_memory > 0 and tr["emb"] is not None:
                self.gallery.append((tr["id"], tr["emb"], self.frame))
        self.tracks = [tr for tr in self.tracks if tr["state"] != "deleted"]
        self.gallery = [g for g in self.gallery if self.frame - g[2] <= cfg.reid_memory]
        self.frame += 1
        for dj in unmatched_dets:
            if scores[dj] >= cfg.new_thresh:
                self._new(frame["boxes"][dj], frame["emb"][dj])
        out = [(tr["id"], _x_to_box(tr["x"])) for tr in self.tracks
               if tr["state"] == "confirmed" and tr["time_since_update"] <= cfg.output_coast]
        return out


def run(scene, cfg: Config | None = None):
    """Chạy tracker trên cả scene. Trả ``(outputs, nis)``; ``outputs[k]`` = list ``(id, box)``."""
    trk = Tracker(cfg)
    outs = []
    for k, frame in enumerate(scene.frames):
        yaw_rate = float(scene.odom[k - 1, 1]) if k > 0 else 0.0   # odometry of the last interval
        outs.append(trk.step(frame, yaw_rate))
    return outs, np.array(trk.nis)


def score(scene, outputs, nis=None) -> dict:
    """HOTA / IDF1 / MOTA (TrackEval) + NIS trung bình (kỳ vọng 4 cho z 4 chiều)."""
    seq = Sequence()
    for k, out in enumerate(outputs):
        ids = np.array([i for i, _ in out], int)
        boxes = np.array([b for _, b in out]).reshape(-1, 4)
        sim = iou_matrix(scene.gt_boxes[k], boxes)
        keep = keep_not_ignored(sim, iou_matrix(scene.ign_boxes[k], boxes))   # people outside the scored region
        seq.add(scene.gt_ids[k], ids[keep], sim[:, keep])
    m = evaluate(seq)
    if nis is not None and len(nis):
        m["NIS_mean"] = round(float(np.mean(nis)), 3)
        m["NIS_in95"] = round(float(np.mean((nis >= 0.484) & (nis <= 11.143))), 3)  # chi2 dof 4, 2.5 % .. 97.5 %
    m["n_tracks"] = len({i for out in outputs for i, _ in out})
    return m
