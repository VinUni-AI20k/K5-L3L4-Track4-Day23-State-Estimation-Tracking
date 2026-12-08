"""Thí nghiệm A-C, chẩn đoán và trình xem của nhánh Robot (given code)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from day23_common.diagnose import id_changes
from day23_common.metrics import iou_matrix

from . import solution as S
from .tracker import Config, run, score
from .world import DENSITY, IMG_H, IMG_W, make_scene

BRANCH = "robot"
HERE = Path(__file__).resolve().parents[1]
SOLUTION = "robot_lab/solution.py"
DENSITIES = ("normal", "dense")
CHOICES = {"assoc": ("hungarian", "greedy")}
SUMMARY_KEYS = ["HOTA", "DetA", "AssA", "IDF1", "MOTA", "IDSW", "FP", "NIS_mean"]

# A · process noise q (sigma_a = q * h) × measurement noise r (sigma = r * h). Default first.
_A = [(0.6, 0.06)] + [(q, r) for r in (0.015, 0.03, 0.06) for q in (0.3, 0.6, 1.2, 2.4) if (q, r) != (0.6, 0.06)]
# B · association ladder, each rung adds one idea (selection on "normal"; "dense" rows are for the report)
_B = [("IoU · greedy · 1 tầng", {"assoc": "greedy", "byte": False}),
      ("IoU · Hungarian · 1 tầng", {"byte": False}),
      ("+ ByteTrack 2 tầng", {}),
      ("+ ngoại hình (ReID)", {"appearance": True}),
      ("+ bù chuyển động camera", {"cmc": True}),
      ("+ ReID + CMC", {"appearance": True, "cmc": True})]
# C · lifecycle: n_init × max_age (frames, 10 Hz). Default first.
_C = [(3, 30)] + [(n, a) for n in (1, 3, 5) for a in (5, 30, 60) if (n, a) != (3, 30)]

EXPERIMENTS = {
    "A": {"grid": [(f"q {q:g} · r {r:g}", {"q": q, "r": r}, "normal") for q, r in _A], "base_from": None},
    "B": {"grid": [(lab, ov, "normal") for lab, ov in _B] + [(lab + " (dense)", ov, "dense") for lab, ov in _B],
          "base_from": "A", "eval_all": True, "select_density": "normal"},
    "C": {"grid": [(f"n_init {n} · max_age {a}", {"n_init": n, "max_age": a}, "normal") for n, a in _C],
          "base_from": "B"},
}


def make_env(seed, density="normal"):
    return make_scene(int(seed), density)


def extra_columns(env, outs, nis, cfg):
    return {}


def todo_smoke() -> dict:
    """Gọi mỗi TODO với đầu vào nhỏ: "ok", "chưa làm" hoặc "lỗi: ..." (không thay cho pytest)."""
    x = np.array([100.0, 200, 40, 120, 0, 0, 0, 0])
    P = np.eye(8)
    box = np.array([[80.0, 140, 120, 260]])
    calls = {
        "TODO 1 kf_predict": lambda: S.kf_predict(x, P, 0.1, 5.0),
        "TODO 2 kf_update": lambda: S.kf_update(x, P, x[:4], np.eye(4), np.hstack([np.eye(4), np.zeros((4, 4))])),
        "TODO 3 iou_cost": lambda: S.iou_cost(box, box),
        "TODO 4 associate": lambda: S.associate(np.array([[0.1, 0.9], [0.8, 0.2]]), "greedy"),
        "TODO 5 lifecycle_step": lambda: S.lifecycle_step({"state": "tentative", "hits": 1, "time_since_update": 0}, True),
        "TODO 6 two_stage_associate": lambda: S.two_stage_associate(lambda a, b: np.zeros((len(a), len(b))), [0], np.array([0.9])),
        "TODO 7 fuse_appearance": lambda: (S.fuse_appearance(np.zeros((1, 1)), np.ones((1, 2)) / 2 ** .5, np.ones((1, 2)) / 2 ** .5),
                                           S.ema_update(None, np.ones(2))),
        "TODO 8 cmc_warp": lambda: S.cmc_warp(x, np.eye(3)),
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
    """Phân loại các lần một người đổi ID: theo khoảng mất dấu, robot đang quay, người mặc giống nhau."""
    sims, tids = [], []
    for k, out in enumerate(outs):
        tids.append([i for i, _ in out])
        sims.append(iou_matrix(env.gt_boxes[k], np.array([b for _, b in out]).reshape(-1, 4)))
    ev, n_frag = id_changes(env.gt_ids, tids, sims)
    turning = np.abs(env.odom[:, 1]) > 0.2
    twins = {p for pair in env.twins for p in pair}
    d = {"id_changes": len(ev), "swap_0gap": 0, "gap_2_29": 0, "reentry_30plus": 0, "while_turning": 0,
         "lookalike": 0, "lost_tracks": n_frag}
    for k, gid, _, _, gap in ev:
        if gap <= 1:
            d["swap_0gap"] += 1
        elif gap < 30:
            d["gap_2_29"] += 1
        else:
            d["reentry_30plus"] += 1
        if turning[max(0, k - gap):k + 1].any():
            d["while_turning"] += 1
        if gid in twins:
            d["lookalike"] += 1
    d["_events"] = [{"t_s": round(k * 0.1, 1), "person": gid, "old_id": a, "new_id": b, "gap_frames": gap,
                     "turning": bool(turning[max(0, k - gap):k + 1].any()), "lookalike": gid in twins}
                    for k, gid, a, b, gap in ev]
    return d


def view(env, outs, path, title="Day 23 · Robot"):
    """Trình xem HTML: ảnh camera (gt nét đứt, detection, track theo màu ID) và bản đồ từ trên xuống."""
    frames = []
    for k, out in enumerate(outs):
        f = env.frames[k]
        frames.append({
            "g": [[int(round(v)) for v in b] for b in env.gt_boxes[k]],
            "d": [[int(round(v)) for v in b] + [round(float(s), 2)] for b, s in zip(f["boxes"], f["scores"])],
            "t": [[int(i)] + [int(round(v)) for v in b] for i, b in out],
            "r": [round(float(v), 2) for v in env.robot[k]],
            "p": [[round(float(v), 2) for v in xy] for xy in env.people_xy[k]],
            "w": round(float(env.odom[k, 1]), 2),
        })
    data = {"W": IMG_W, "H": IMG_H, "frames": frames, "pillars": env.pillars.round(2).tolist(),
            "events": env.events, "title": title}
    html = _VIEW.replace("__DATA__", json.dumps(data, separators=(",", ":"))).replace("__TITLE__", title)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(html, encoding="utf-8")


_VIEW = r"""<!doctype html><html lang="vi"><head><meta charset="utf-8"><title>__TITLE__</title>
<style>body{margin:0;font:14px system-ui,sans-serif;background:#0f1729;color:#e8eefc}
#bar{display:flex;gap:12px;align-items:center;padding:8px 12px}#bar input[type=range]{flex:1}
.wrap{display:flex;gap:10px;padding:0 12px}canvas{background:#1b2540;border-radius:8px}
.legend span{margin-right:14px}.k{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:4px;vertical-align:-1px}</style></head>
<body><div id="bar"><button id="play">▶</button><input id="t" type="range" min="0" value="0"><span id="lab"></span></div>
<div class="wrap"><canvas id="cam" width="960" height="540"></canvas><canvas id="map" width="420" height="540"></canvas></div>
<p class="legend" style="padding:0 12px"><span><i class="k" style="border:2px dashed #9aa7c7"></i>sự thật</span>
<span><i class="k" style="background:#ffb86b"></i>detection (đậm = score cao)</span><span><i class="k" style="background:#4cc38a"></i>track (màu theo ID)</span>
<span>phím ← → từng khung, Space chạy/dừng</span></p>
<script>const D=__DATA__;const cam=document.getElementById('cam').getContext('2d'),mp=document.getElementById('map').getContext('2d');
const T=document.getElementById('t'),L=document.getElementById('lab');T.max=D.frames.length-1;const S=960/D.W;
function col(i){return `hsl(${(i*137.5)%360} 70% 60%)`}
function draw(k){const f=D.frames[k];cam.clearRect(0,0,960,540);cam.lineWidth=2;
cam.setLineDash([6,4]);cam.strokeStyle='#9aa7c7';for(const b of f.g)cam.strokeRect(b[0]*S,b[1]*S,(b[2]-b[0])*S,(b[3]-b[1])*S);
cam.setLineDash([]);for(const b of f.d){cam.strokeStyle=`rgba(255,184,107,${0.25+0.75*b[4]})`;cam.lineWidth=1;cam.strokeRect(b[0]*S,b[1]*S,(b[2]-b[0])*S,(b[3]-b[1])*S)}
cam.lineWidth=3;for(const t of f.t){cam.strokeStyle=col(t[0]);cam.strokeRect(t[1]*S,t[2]*S,(t[3]-t[1])*S,(t[4]-t[2])*S);cam.fillStyle=col(t[0]);cam.font='bold 15px system-ui';cam.fillText('#'+t[0],t[1]*S+3,t[2]*S+16)}
mp.clearRect(0,0,420,540);const sc=13,ox=20,oy=520;const X=x=>ox+x*sc,Y=y=>oy-y*sc;
mp.fillStyle='#55607e';for(const p of D.pillars){mp.beginPath();mp.arc(X(p[0]),Y(p[1]),5,0,7);mp.fill()}
mp.fillStyle='#c9d3ee';for(const p of f.p){mp.beginPath();mp.arc(X(p[0]),Y(p[1]),3,0,7);mp.fill()}
const r=f.r;mp.strokeStyle='#4cc38a';mp.fillStyle='rgba(76,195,138,.12)';mp.beginPath();mp.moveTo(X(r[0]),Y(r[1]));
for(const a of [r[2]+0.82,r[2]-0.82]){mp.lineTo(X(r[0]+15*Math.cos(a)),Y(r[1]+15*Math.sin(a)))}mp.closePath();mp.fill();
mp.fillStyle='#4cc38a';mp.beginPath();mp.arc(X(r[0]),Y(r[1]),6,0,7);mp.fill();
L.textContent=`t = ${(k/10).toFixed(1)} s · khung ${k} · yaw rate ${f.w} rad/s · ${f.t.length} track · ${f.g.length} người trong khung hình`}
let play=false,timer=null;T.oninput=()=>draw(+T.value);document.getElementById('play').onclick=()=>{play=!play;if(play){timer=setInterval(()=>{T.value=(+T.value+1)%D.frames.length;draw(+T.value)},100)}else clearInterval(timer)};
addEventListener('keydown',e=>{if(e.key==='ArrowRight'){T.value=Math.min(+T.value+1,T.max);draw(+T.value)}if(e.key==='ArrowLeft'){T.value=Math.max(+T.value-1,0);draw(+T.value)}if(e.key===' '){e.preventDefault();document.getElementById('play').click()}});draw(0);</script></body></html>"""
