"""Sảnh có người đi bộ: AMR với camera phía trước (given code, không phải TODO).

The world is a NumPy simulation written for this lab. Same seed -> same run on every machine.

* Robot: differential-drive AMR, camera at 1.0 m height looking forward, pinhole
  ``fx = fy = 600 px``, image 1280 x 720 (horizontal field of view about 94 degrees).
  It drives, turns and pans: a pure rotation of the robot moves every box in the image
  sideways by about ``fx * dpsi`` pixels (0.5 rad/s at 10 Hz is about 30 px per frame).
* People: walk between random waypoints at 0.8-1.5 m/s, sometimes stop; scripted pairs
  cross in front of the robot (one pair wears nearly the same clothes).
* Pillars: hide people behind them.
* Detector (what the tracker sees, 10 Hz): boxes ``[x1, y1, x2, y2]`` in pixels, a score in
  [0, 1] that drops when the person is occluded, a 16-D appearance vector, and false
  positives (random low-score boxes and one mannequin near a wall).
* Odometry: forward speed and yaw rate of the robot (small noise), 10 Hz.

Ground truth (only for scoring): amodal boxes of every person whose centre is inside the
image and 1-15 m in front of the camera, occluded or not (as in MOT17).
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ["DT", "IMG_W", "IMG_H", "FX", "FY", "CX", "CY", "K", "EMB_DIM", "Scene", "make_scene",
           "rotation_homography", "DENSITY"]

DT = 0.1
DURATION = 60.0
IMG_W, IMG_H = 1280, 720
FX = FY = 600.0
CX, CY = 640.0, 360.0
K = np.array([[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]])
CAM_H = 1.0
EMB_DIM = 16
AREA = (-2.0, 30.0, -2.0, 22.0)          # x0, x1, y0, y1 of the walking area (m)
PERSON_R = 0.25
PILLAR_R = 0.40
PILLAR_H = 3.0
Z_MIN, Z_MAX = 1.0, 15.0                  # scored depth range (m)
DENSITY = {"normal": 22, "dense": 34}


def _rng(seed: int, *stream) -> np.random.Generator:
    """Independent stream per purpose, so adding draws in one place keeps the rest."""
    h = hashlib.sha256(("|".join(str(s) for s in (seed, *stream))).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def rotation_homography(dpsi: float) -> np.ndarray:
    """Image homography of a pure robot yaw change ``dpsi`` (rad, left turn positive).

    A world point at bearing ``beta`` (left positive) appears at ``u = cx - fx * tan(beta)``.
    After the robot turns left by ``dpsi`` the bearing is ``beta - dpsi``, so points move
    right. ``H = K R K^-1`` with ``R`` the rotation of the camera frame about its y axis.
    """
    c, s = math.cos(dpsi), math.sin(dpsi)
    # camera frame: x right, y down, z forward. Turning left = rotating the camera about -y.
    R = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return K @ R @ np.linalg.inv(K)


@dataclass
class Scene:
    """One generated run. Everything a tracker may read is in ``frames`` and ``odom``."""

    seed: int
    density: str
    t: np.ndarray                     # (N,)
    robot: np.ndarray                 # (N, 3) true pose x, y, psi (hidden from the tracker)
    odom: np.ndarray                  # (N, 2) measured v (m/s), yaw rate (rad/s)
    frames: list                      # per frame: dict boxes (M,4), scores (M,), emb (M,16)
    gt_ids: list                      # per frame: (G,) person ids (scoring only)
    gt_boxes: list                    # per frame: (G, 4) amodal boxes (scoring only)
    gt_vis: list                      # per frame: (G,) visible fraction (scoring only)
    ign_boxes: list                   # per frame: (I, 4) people the detector may see but who are not scored
    det_src: list                     # per frame: (M,) person id of each detection, -1 = false positive
    people_xy: np.ndarray             # (N, P, 2) world positions (viewer only)
    pillars: np.ndarray               # (Q, 2)
    twins: list = field(default_factory=list)
    events: list = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.t)


# ----------------------------------------------------------------------------- robot path
def _robot_path(seed: int, n: int):
    r = _rng(seed, "robot")
    # (duration s, v m/s, yaw rate rad/s): drive, turn, pan left/right, drive ...
    plan = [(8, 0.4, 0.0), (3, 0.1, 0.5), (9, 0.5, 0.0), (3, 0.1, -0.5), (6, 0.4, 0.0),
            (2, 0.0, 0.6), (2, 0.0, -0.6), (8, 0.5, 0.0), (3, 0.1, -0.5), (6, 0.4, 0.0),
            (4, 0.4, 0.0), (3, 0.1, 0.5), (3, 0.4, 0.0)]
    v = np.zeros(n)
    w = np.zeros(n)
    k = 0
    for dur, vv, ww in plan:
        m = int(round(dur / DT))
        v[k:k + m] = vv * r.uniform(0.9, 1.1)
        w[k:k + m] = ww * r.uniform(0.9, 1.1)
        k += m
    v[k:] = 0.3
    # smooth commands (a real base cannot jump)
    ker = np.ones(5) / 5
    v = np.convolve(np.pad(v, 2, mode="edge"), ker, "valid")
    w = np.convolve(np.pad(w, 2, mode="edge"), ker, "valid")
    pose = np.zeros((n, 3))
    pose[0] = [3.0 + r.uniform(-0.5, 0.5), 10.0 + r.uniform(-0.5, 0.5), r.uniform(-0.2, 0.2)]
    for i in range(1, n):
        x, y, p = pose[i - 1]
        pose[i] = [x + v[i - 1] * math.cos(p) * DT, y + v[i - 1] * math.sin(p) * DT, p + w[i - 1] * DT]
    odom = np.stack([v + r.normal(0, 0.02, n), w + r.normal(0, 0.01, n)], axis=1)
    return pose, odom, w


# ----------------------------------------------------------------------------- people
def _walkers(seed: int, n: int, n_people: int):
    r = _rng(seed, "people")
    xy = np.zeros((n, n_people, 2))
    x0, x1, y0, y1 = AREA
    for p in range(n_people):
        pos = np.array([r.uniform(x0, x1), r.uniform(y0, y1)])
        speed = r.uniform(0.8, 1.5)
        goal = np.array([r.uniform(x0, x1), r.uniform(y0, y1)])
        head = math.atan2(*(goal - pos)[::-1])
        pause = 0.0
        for k in range(n):
            xy[k, p] = pos
            if pause > 0:
                pause -= DT
                continue
            d = goal - pos
            if np.hypot(*d) < 0.5:
                goal = np.array([r.uniform(x0, x1), r.uniform(y0, y1)])
                if r.random() < 0.25:
                    pause = r.uniform(1.0, 4.0)  # stop-and-go
                continue
            want = math.atan2(d[1], d[0])
            err = (want - head + math.pi) % (2 * math.pi) - math.pi
            head += float(np.clip(err, -1.5 * DT, 1.5 * DT))  # turn rate limit 1.5 rad/s
            pos = pos + speed * DT * np.array([math.cos(head), math.sin(head)])
    return xy


def _crossers(seed: int, pose: np.ndarray, n: int, n_pairs: int = 4):
    """Pairs that walk towards each other and cross 3-7 m in front of the robot."""
    r = _rng(seed, "cross")
    out = []
    times = np.sort(r.uniform(6.0, DURATION - 8.0, n_pairs))
    for t_c in times:
        k_c = int(t_c / DT)
        x, y, psi = pose[k_c]
        dist = r.uniform(3.0, 7.0)
        cx, cy = x + dist * math.cos(psi), y + dist * math.sin(psi)
        lat = np.array([-math.sin(psi), math.cos(psi)])          # left of the robot
        fwd = np.array([math.cos(psi), math.sin(psi)])
        sp = r.uniform(1.0, 1.4, 2)
        depth_gap = r.uniform(0.5, 0.9)                           # one walks slightly behind the other
        tracks = []
        for j, sgn in enumerate((+1, -1)):
            centre = np.array([cx, cy]) + fwd * (depth_gap / 2 if j else -depth_gap / 2)
            kk = np.arange(n)
            s = (kk - k_c) * DT * sp[j]
            pts = centre[None, :] + (-sgn) * s[:, None] * lat[None, :]
            tracks.append(pts)
        out.append((t_c, tracks))
    return out


def _project(px, py, h, r_obj, pose):
    """Amodal box and depth of a vertical cylinder at (px, py), radius r_obj, height h."""
    x, y, psi = pose
    dx, dy = px - x, py - y
    f = math.cos(psi) * dx + math.sin(psi) * dy
    left = -math.sin(psi) * dx + math.cos(psi) * dy
    if f <= 0.3:
        return None, f
    u = CX + FX * (-left) / f
    hw = FX * r_obj / f
    v_top = CY + FY * (CAM_H - h) / f
    v_bot = CY + FY * CAM_H / f
    return np.array([u - hw, v_top, u + hw, v_bot]), f


def _visibility(box, depth, occluders, gx=6, gy=12):
    """Fraction of the amodal box that is inside the image and not hidden by nearer objects."""
    us = np.linspace(box[0], box[2], gx + 2)[1:-1]
    vs = np.linspace(box[1], box[3], gy + 2)[1:-1]
    U, V = np.meshgrid(us, vs)
    ok = (U >= 0) & (U < IMG_W) & (V >= 0) & (V < IMG_H)
    for ob, od in occluders:
        if od >= depth:
            continue
        ok &= ~((U >= ob[0]) & (U <= ob[2]) & (V >= ob[1]) & (V <= ob[3]))
    return float(ok.mean())


def make_scene(seed: int, density: str = "normal") -> Scene:
    """Generate one run (about 0.3 s)."""
    if density not in DENSITY:
        raise ValueError(f"density must be one of {sorted(DENSITY)}")
    n = int(round(DURATION / DT))
    t = np.arange(n) * DT
    pose, odom, _ = _robot_path(seed, n)
    walkers = _walkers(seed, n, DENSITY[density])
    cross = _crossers(seed, pose, n)
    people = [walkers[:, p] for p in range(walkers.shape[1])]
    events = []
    twins = []
    for i, (t_c, tr) in enumerate(cross):
        a, b = len(people), len(people) + 1
        people += tr
        events.append({"t": round(float(t_c), 1), "label": f"cắt ngang trước robot: người {a} và {b}"})
        if i == 1:
            twins.append((a, b))   # this pair wears nearly the same clothes
    xy = np.stack(people, axis=1)
    P = xy.shape[1]
    rp = _rng(seed, "looks")
    heights = rp.uniform(1.55, 1.85, P)
    proto = rp.normal(size=(P, EMB_DIM))
    proto /= np.linalg.norm(proto, axis=1, keepdims=True)
    for a, b in twins:
        u = rp.normal(size=EMB_DIM)
        u /= np.linalg.norm(u)
        proto[b] = proto[a] + 0.45 * u
        proto[b] /= np.linalg.norm(proto[b])
    # one more look-alike pair among the walkers (same jacket colour)
    a, b = 0, 1
    u = rp.normal(size=EMB_DIM)
    u /= np.linalg.norm(u)
    proto[b] = proto[a] + 0.45 * u
    proto[b] /= np.linalg.norm(proto[b])
    twins.append((a, b))
    rq = _rng(seed, "pillars")
    gx, gy = np.meshgrid([6.0, 14.0, 22.0], [6.0, 14.0])
    pillars = np.stack([gx.ravel(), gy.ravel()], 1) + rq.uniform(-1.0, 1.0, (6, 2))
    mannequin = np.array([rq.uniform(8, 20), rq.uniform(17, 20)])

    rd = _rng(seed, "detector")
    mq = _rng(seed, "mannequin").normal(size=EMB_DIM)
    mann_proto = mq / np.linalg.norm(mq)        # the mannequin always looks (roughly) the same
    frames, gt_ids, gt_boxes, gt_vis, det_src, ign_boxes = [], [], [], [], [], []
    for k in range(n):
        objs = []   # (kind, id, box, depth)
        for q, (qx, qy) in enumerate(pillars):
            b, f = _project(qx, qy, PILLAR_H, PILLAR_R, pose[k])
            if b is not None and b[2] > 0 and b[0] < IMG_W:
                objs.append(("pillar", q, b, f))
        for p in range(P):
            b, f = _project(xy[k, p, 0], xy[k, p, 1], heights[p], PERSON_R, pose[k])
            if b is not None and b[2] > 0 and b[0] < IMG_W:
                objs.append(("person", p, b, f))
        occ = [(o[2], o[3]) for o in objs]
        g_ids, g_box, g_vis, g_ign = [], [], [], []
        boxes, scores, embs, src = [], [], [], []
        for kind, pid, b, f in objs:
            if kind != "person":
                continue
            vis = _visibility(b, f, occ)
            uc = (b[0] + b[2]) / 2
            if Z_MIN <= f <= Z_MAX and 0 <= uc < IMG_W:
                g_ids.append(pid)
                g_box.append(b)
                g_vis.append(vis)
            elif 0.8 <= f <= 16.0:
                g_ign.append(b)                  # seen by the detector, outside the scored region
            if f < 0.8 or f > 16.0 or vis < 0.12:
                continue
            p_det = 0.98 if vis >= 0.52 else 0.98 * ((vis - 0.12) / 0.40) ** 0.7
            if rd.random() > p_det:
                continue
            h = b[3] - b[1]
            extra = 1.0 + 2.0 * max(0.0, 0.6 - vis)
            c_sig = (0.015 * h + 1.0) * extra
            s_sig = 0.03 * h * extra
            cxb, cyb = (b[0] + b[2]) / 2 + rd.normal(0, c_sig), (b[1] + b[3]) / 2 + rd.normal(0, c_sig)
            wb, hb = max(4.0, (b[2] - b[0]) + rd.normal(0, s_sig * 0.4)), max(8.0, h + rd.normal(0, s_sig))
            boxes.append([cxb - wb / 2, cyb - hb / 2, cxb + wb / 2, cyb + hb / 2])
            scores.append(float(np.clip(0.20 + 0.75 * vis - 0.03 * max(0.0, f - 7.0) + rd.normal(0, 0.07), 0.05, 0.99)))
            noise = rd.normal(size=EMB_DIM) / math.sqrt(EMB_DIM)
            e = proto[pid] + (0.25 + 0.6 * (1.0 - vis)) * noise
            embs.append(e / np.linalg.norm(e))
            src.append(pid)
        # false positives: random low-score boxes ...
        for _ in range(rd.poisson(0.35)):
            f = rd.uniform(3.0, 12.0)
            u = rd.uniform(50, IMG_W - 50)
            hb = FY * rd.uniform(1.5, 1.8) / f
            v_bot = CY + FY * CAM_H / f
            wb = 2 * FX * PERSON_R / f
            boxes.append([u - wb / 2, v_bot - hb, u + wb / 2, v_bot])
            scores.append(float(rd.uniform(0.10, 0.50)))
            e = rd.normal(size=EMB_DIM)
            embs.append(e / np.linalg.norm(e))
            src.append(-1)
        # ... and a mannequin that looks like a person (a persistent false positive)
        b, f = _project(mannequin[0], mannequin[1], 1.75, PERSON_R, pose[k])
        if b is not None and 0 < (b[0] + b[2]) / 2 < IMG_W and f < 14 and rd.random() < 0.6:
            boxes.append(list(b + rd.normal(0, 0.03 * (b[3] - b[1]), 4)))
            scores.append(float(np.clip(rd.normal(0.48, 0.08), 0.1, 0.9)))
            e = mann_proto + 0.25 * rd.normal(size=EMB_DIM) / math.sqrt(EMB_DIM)
            embs.append(e / np.linalg.norm(e))
            src.append(-1)
        order = rd.permutation(len(boxes))   # detector output order carries no identity
        frames.append({"boxes": np.array(boxes, float).reshape(-1, 4)[order],
                       "scores": np.array(scores, float)[order],
                       "emb": np.array(embs, float).reshape(-1, EMB_DIM)[order]})
        det_src.append(np.array(src, int)[order])
        gt_ids.append(np.array(g_ids, int))
        gt_boxes.append(np.array(g_box, float).reshape(-1, 4))
        gt_vis.append(np.array(g_vis, float))
        ign_boxes.append(np.array(g_ign, float).reshape(-1, 4))
    return Scene(seed=seed, density=density, t=t, robot=pose, odom=odom, frames=frames, gt_ids=gt_ids,
                 gt_boxes=gt_boxes, gt_vis=gt_vis, ign_boxes=ign_boxes, det_src=det_src, people_xy=xy, pillars=pillars,
                 twins=twins, events=events)
