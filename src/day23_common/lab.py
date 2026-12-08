"""Lệnh chạy lab dùng chung cho hai nhánh (given code).

Luật mà runner giữ giúp bạn:

* **Seed theo MSSV.** 4 seed *tuning* và 4 seed *eval* sinh từ MSSV, nên mỗi người một bộ.
* **Dự đoán trước khi chạy.** ``predict A --text "..."`` phải có trước ``A`` (tương tự B, C, D).
  Thứ tự được ghi trong ``results/runs.csv``.
* **Chọn trên tuning, báo trên eval.** A–C: runner tự chọn cấu hình có HOTA trung bình cao nhất trên
  tuning; seed eval chỉ chạy cấu hình đã chọn và cấu hình mặc định (với B: mọi bậc). D: chạy bao nhiêu
  lần tuỳ ý, **chỉ trên tuning**; khi đã chọn xong, ``D --final`` chạy eval **một lần duy nhất**.
* ``view`` và ``diagnose`` chỉ dùng seed tuning.
* Kết quả nằm trong ``results.json`` và ``results/*.csv``; ``verify.py --rerun`` chạy lại và so khớp.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import platform
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np

# Apple Accelerate (numpy ≥ 2 on macOS arm64) raises spurious "divide by zero / overflow encountered in matmul"
# RuntimeWarnings on finite inputs. A real numerical bug still shows up as NaN in the metrics.
warnings.filterwarnings("ignore", message=r".*encountered in matmul", category=RuntimeWarning)

MIN_PRED_CHARS = 40
N_TUNE, N_EVAL = 4, 4
RUNS_COLS = ["time", "command", "solution_sha", "outcome"]
PICK_METRIC = "HOTA"


# ----------------------------------------------------------------------------- small helpers
def now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def sha12(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def check_mssv(m: str) -> str:
    if not m or not m.isalnum() or not 4 <= len(m) <= 20:
        raise SystemExit("MSSV cần 4–20 ký tự chữ hoặc số (ví dụ 20241234).")
    return m


def seeds_for(mssv: str, branch: str) -> dict:
    """Seed tuning/eval của một học viên (ổn định trên mọi máy, 8 seed khác nhau đôi một)."""
    used, out = set(), {"tuning": [], "eval": []}
    for split, tag, n in (("tuning", "T", N_TUNE), ("eval", "E", N_EVAL)):
        i = 0
        while len(out[split]) < n:
            h = hashlib.sha256(f"ai20k|day23|{branch}|{mssv}|{tag}{i}".encode()).digest()
            v = int.from_bytes(h[:4], "little") % 1_000_000
            if v not in used:
                used.add(v)
                out[split].append(v)
            i += 1
    return out


def atomic_write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=path.suffix)
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def clean(v):
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float):
        return None if not math.isfinite(v) else round(v, 6)
    return v


def mean_metrics(ms: list[dict]) -> dict:
    keys = [k for k in ms[0] if isinstance(ms[0][k], (int, float))]
    out = {}
    for k in keys:
        vals = [m[k] for m in ms if m.get(k) is not None and not (isinstance(m[k], float) and math.isnan(m[k]))]
        out[k] = round(float(np.mean(vals)), 4) if vals else None
    return out


# ----------------------------------------------------------------------------- the lab
class Lab:
    """One branch. ``adapter`` gives the branch-specific pieces:

    * ``BRANCH`` ("av" | "robot"), ``HERE`` (branch folder), ``SOLUTION`` (relative path),
    * ``Config`` (dataclass), ``make_env(seed, density)``, ``run(env, cfg)``, ``score(env, outs, nis)``,
    * ``EXPERIMENTS``: dict name -> {"grid": [(label, overrides, density)], "base_from": prev name or None,
      "eval_all": bool, "keys": [fields copied forward to the next experiment]},
    * optional ``extra_columns(env, outs, nis, cfg) -> dict``, ``diagnose(env, outs) -> dict``,
      ``view(env, outs, path)``, ``todo_smoke()``.
    """

    def __init__(self, adapter):
        self.a = adapter
        self.here = Path(adapter.HERE)
        self.res_path = self.here / "results.json"
        self.res_dir = self.here / "results"
        self._envs = {}

    # -- persistence --------------------------------------------------------------
    def solution_sha(self) -> str:
        return sha12((self.here / self.a.SOLUTION).read_text(encoding="utf-8"))

    def load(self, mssv: str) -> dict:
        seeds = seeds_for(mssv, self.a.BRANCH)
        if self.res_path.exists():
            res = json.loads(self.res_path.read_text(encoding="utf-8-sig"))
            if res.get("mssv") != mssv or res.get("seeds") != seeds:
                raise SystemExit("results.json thuộc MSSV khác. Dùng đúng MSSV, hoặc xoá results.json và results/ để làm lại.")
            return res
        return {"lab": f"day23-{self.a.BRANCH}", "mssv": mssv, "seeds": seeds, "predictions": {}}

    def save(self, res: dict):
        atomic_write(self.res_path, json.dumps(clean(res), ensure_ascii=False, indent=2))

    def log(self, command: str, outcome: str):
        p = self.res_dir / "runs.csv"
        rows = []
        if p.exists() and p.stat().st_size:
            with p.open(encoding="utf-8", newline="") as f:
                rd = csv.DictReader(f)
                if rd.fieldnames != RUNS_COLS:
                    raise SystemExit("results/runs.csv sai tiêu đề. Đừng sửa tay tệp này.")
                rows = list(rd)
        rows.append(dict(zip(RUNS_COLS, [now(), command, self.solution_sha(), outcome])))
        import io
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=RUNS_COLS)
        w.writeheader()
        w.writerows(rows)
        atomic_write(p, buf.getvalue())

    def runs(self) -> list[dict]:
        p = self.res_dir / "runs.csv"
        if not p.exists():
            return []
        with p.open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def write_csv(self, name: str, rows: list[dict]):
        cols = []
        for r in rows:
            for k in r:
                if k not in cols:
                    cols.append(k)
        import io
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in clean(r).items()})
        atomic_write(self.res_dir / f"{name}.csv", buf.getvalue())

    # -- running ------------------------------------------------------------------
    def env(self, seed: int, density: str):
        key = (seed, density)
        if key not in self._envs:
            self._envs[key] = self.a.make_env(seed, density)
        return self._envs[key]

    def evaluate(self, cfg, seed, density):
        e = self.env(seed, density)
        outs, nis = self.a.run(e, cfg)
        m = self.a.score(e, outs, nis)
        if hasattr(self.a, "extra_columns"):
            m.update(self.a.extra_columns(e, outs, nis, cfg))
        return m

    def base_config(self, res: dict, name: str) -> dict:
        spec = self.a.EXPERIMENTS[name]
        prev = spec.get("base_from")
        if prev is None:
            return {}
        if prev not in res or "chosen_config" not in res[prev]:
            raise SystemExit(f"Thí nghiệm {name} dùng cấu hình đã chọn ở {prev}. Chạy {prev} trước.")
        return dict(res[prev]["chosen_config"])

    def run_experiment(self, res: dict, name: str, overrides_extra=None, quiet=False) -> dict:
        spec = self.a.EXPERIMENTS[name]
        base = self.base_config(res, name)
        if overrides_extra:
            base = {**base, **overrides_extra}
        seeds = res["seeds"]
        rows, summary = [], []
        grid = spec["grid"]
        for label, ov, density in grid:
            cfg = self.a.Config(**{**base, **ov})
            ms = []
            for s in seeds["tuning"]:
                m = self.evaluate(cfg, s, density)
                rows.append({"config": label, "split": "tuning", "seed": s, "density": density, **m})
                ms.append(m)
                if not quiet:
                    print(".", end="", flush=True)
            summary.append((label, ov, density, mean_metrics(ms)))
        sel = spec.get("select_density")
        pool = [t for t in summary if sel is None or t[2] == sel]
        best = max(pool, key=lambda t: (t[3].get(PICK_METRIC) or -1))
        default = summary[0]
        chosen_cfg = {**base, **best[1]}
        eval_labels = [t[0] for t in summary] if spec.get("eval_all") else list(dict.fromkeys([default[0], best[0]]))
        eval_means = {}
        for label, ov, density, _ in summary:
            if label not in eval_labels:
                continue
            cfg = self.a.Config(**{**base, **ov})
            ms = []
            for s in seeds["eval"]:
                m = self.evaluate(cfg, s, density)
                rows.append({"config": label, "split": "eval", "seed": s, "density": density, **m})
                ms.append(m)
                if not quiet:
                    print(".", end="", flush=True)
            eval_means[label] = mean_metrics(ms)
        if not quiet:
            print()
        out = {"rows": rows, "tuning_means": {t[0]: t[3] for t in summary}, "eval_means": eval_means,
               "chosen": best[0], "default": default[0], "chosen_config": chosen_cfg,
               "base_config": base, "time": now(), "solution_sha": self.solution_sha(),
               "platform": f"python {platform.python_version()} · numpy {np.__version__} · {platform.system()} {platform.machine()}"}
        return out

    # -- commands -----------------------------------------------------------------
    def need_prediction(self, res, name):
        p = res["predictions"].get(name)
        if not p or len(p.get("text", "").strip()) < MIN_PRED_CHARS or p.get("sha") != sha12(p["text"]):
            raise SystemExit(f"Cần ghi dự đoán trước: python run_lab.py predict {name} --mssv MSSV --text \"...\" "
                             f"(ít nhất {MIN_PRED_CHARS} ký tự, nêu cả cơ chế: vì sao bạn nghĩ vậy).")
        logged = [r for r in self.runs() if r["command"] == f"predict {name}" and r["outcome"].startswith("ok")]
        if not logged:
            raise SystemExit(f"Dự đoán {name} chưa có trong results/runs.csv. Chạy lại lệnh predict {name}.")

    def cmd_check(self, mssv):
        print(f"Python {platform.python_version()} · NumPy {np.__version__} · {platform.system()} {platform.machine()} · nhánh {self.a.BRANCH}")
        res = self.load(mssv)
        print(f"Seed tuning {res['seeds']['tuning']} · seed eval {res['seeds']['eval']}")
        todo = self.a.todo_smoke()
        ok = all(v == "ok" for v in todo.values())
        for k, v in todo.items():
            print(f"  {k}: {v}")
        print("Cài đặt OK." + (" Mọi TODO gọi được: sẵn sàng chạy thí nghiệm." if ok else
              " TODO 'chưa làm' là bình thường lúc mới bắt đầu: viết từng TODO rồi chạy test của nó."))
        return 0

    def cmd_predict(self, mssv, name, text):
        res = self.load(mssv)
        if name not in self.a.EXPERIMENTS and name != "D":
            raise SystemExit(f"Không có thí nghiệm {name}.")
        text = (text or "").strip()
        if len(text) < MIN_PRED_CHARS:
            raise SystemExit(f"Dự đoán cần ít nhất {MIN_PRED_CHARS} ký tự và nêu cơ chế.")
        res["predictions"].setdefault("_history", []).append({"name": name, "text": text, "time": now()})
        if name in res["predictions"]:
            print(f"Đã có dự đoán {name} từ {res['predictions'][name]['time']}. Dự đoán đầu tiên được giữ làm chuẩn; "
                  "bản mới chỉ được lưu thêm trong predictions._history.")
            self.save(res)
            self.log(f"predict {name}", "ok; bổ sung")
            return 0
        res["predictions"][name] = {"text": text, "time": now(), "sha": sha12(text)}
        self.save(res)
        self.log(f"predict {name}", "ok")
        print(f"Đã ghi dự đoán {name} ({len(text)} ký tự).")

    def cmd_experiment(self, mssv, name):
        res = self.load(mssv)
        self.need_prediction(res, name)
        print(f"Thí nghiệm {name}: {len(self.a.EXPERIMENTS[name]['grid'])} cấu hình × {N_TUNE} seed tuning, rồi seed eval")
        out = self.run_experiment(res, name)
        attempt = 1 + sum(1 for r in self.runs() if r["command"] == name and r["outcome"].startswith("ok"))
        out["attempt"] = attempt
        res[name] = {k: v for k, v in out.items() if k != "rows"}
        self.write_csv(name, out["rows"])
        self.save(res)
        self.log(name, f"ok; lần {attempt}; chọn {out['chosen']}")
        self.print_summary(name, res[name])

    def print_summary(self, name, r):
        keys = self.a.SUMMARY_KEYS
        print(f"\n{name} · trung bình trên {N_TUNE} seed tuning (chọn theo {PICK_METRIC}):")
        print("  " + "config".ljust(40) + "".join(k.rjust(10) for k in keys))
        for label, m in r["tuning_means"].items():
            mark = " ←" if label == r["chosen"] else ""
            print("  " + label[:40].ljust(40) + "".join(_fmt(m.get(k)).rjust(10) for k in keys) + mark)
        print(f"{name} · trung bình trên {N_EVAL} seed eval:")
        for label, m in r["eval_means"].items():
            print("  " + label[:40].ljust(40) + "".join(_fmt(m.get(k)).rjust(10) for k in keys))
        print(f"Cấu hình chọn: {r['chosen']} → {r['chosen_config']}")

    def read_overrides(self, cfg_path):
        if not cfg_path:
            raise SystemExit("D cần --config tệp.json, ví dụ: python run_lab.py D --mssv MSSV --config configs/D-example.json --label thu-1")
        p = Path(cfg_path)
        if not p.exists():
            raise SystemExit(f"Không thấy tệp {p}. Đường dẫn tính từ thư mục đang đứng ({Path.cwd()}).")
        try:
            ov = json.loads(p.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as e:
            raise SystemExit(f"{p} không phải JSON hợp lệ: {e}") from None
        if not isinstance(ov, dict) or not ov:
            raise SystemExit(f"{p} phải là một object JSON khác rỗng, ví dụ {{\"max_age\": 20}}")
        fields = self.a.Config.__dataclass_fields__
        default = self.a.Config()
        for k, v in ov.items():
            if k not in fields:
                raise SystemExit(f"Khoá {k!r} không có trong Config. Các khoá hợp lệ: {', '.join(fields)}")
            d = getattr(default, k)
            okt = (isinstance(v, bool) if isinstance(d, bool) else
                   isinstance(v, int) and not isinstance(v, bool) if isinstance(d, int) else
                   isinstance(v, (int, float)) and not isinstance(v, bool) if isinstance(d, float) else
                   isinstance(v, str))
            if not okt:
                raise SystemExit(f"{k} phải cùng kiểu với mặc định ({type(d).__name__}, ví dụ {d!r}), nhận {v!r}")
            if isinstance(v, (int, float)) and not isinstance(v, bool) and (not math.isfinite(v) or v < 0):
                raise SystemExit(f"{k} phải là số hữu hạn ≥ 0, nhận {v!r}")
            choices = getattr(self.a, "CHOICES", {}).get(k)
            if choices and v not in choices:
                raise SystemExit(f"{k} chỉ nhận {choices}, nhận {v!r}")
        return ov

    def _d_means(self, res, label, conf, splits, rows):
        cfg = self.a.Config(**conf)
        means = {}
        for split in splits:
            for density in self.a.DENSITIES:
                ms = []
                for s in res["seeds"][split]:
                    m = self.evaluate(cfg, s, density)
                    rows.append({"config": label, "split": split, "seed": s, "density": density, **m})
                    ms.append(m)
                    print(".", end="", flush=True)
                means[f"{label}|{split}|{density}"] = mean_metrics(ms)
        return means

    def cmd_open(self, mssv, cfg_path, label, final=False):
        """Thí nghiệm D (mở). Không có --final: thử cấu hình của bạn trên **tuning** (bao nhiêu lần cũng được).
        Có --final: chạy eval **một lần** cho nhãn đã thử trên tuning, so với cấu hình chọn ở C."""
        res = self.load(mssv)
        self.need_prediction(res, "D")
        if "C" not in res:
            raise SystemExit("Chạy C trước: D so với cấu hình đã chọn ở C.")
        if not label or not all(ch.isalnum() or ch in "-_" for ch in label) or len(label) > 32 or label == "C-chosen":
            raise SystemExit("--label cần 1–32 ký tự chữ, số, '-' hoặc '_' (khác 'C-chosen'), ví dụ --label q-thap")
        D = res.setdefault("D", {"tuning_runs": []})
        base = dict(res["C"]["chosen_config"])
        keys = self.a.SUMMARY_KEYS
        if not final:
            ov = self.read_overrides(cfg_path)
            rows = []
            means = self._d_means(res, "C-chosen", base, ["tuning"], rows)
            means.update(self._d_means(res, label, {**base, **ov}, ["tuning"], rows))
            print()
            D["tuning_runs"].append({"label": label, "overrides": ov, "means": means, "time": now(),
                                     "solution_sha": self.solution_sha()})
            old = []
            p = self.res_dir / "D_tuning.csv"
            if p.exists():
                with p.open(encoding="utf-8", newline="") as f:
                    old = list(csv.DictReader(f))
            self.write_csv("D_tuning", old + rows)
            self.save(res)
            self.log("D", f"ok; tuning; {label}")
            print("  " + "config|split|density".ljust(34) + "".join(k.rjust(10) for k in keys))
            for k, m in means.items():
                print("  " + k[:34].ljust(34) + "".join(_fmt(m.get(x)).rjust(10) for x in keys))
            print(f"Chỉ là số tuning. Khi đã chọn xong một nhãn: python run_lab.py D --final --mssv {mssv} --label <nhãn>"
                  " (eval chạy đúng một lần).")
            return 0
        if D.get("final"):
            raise SystemExit(f"D --final đã chạy (nhãn {D['final']['label']}, {D['final']['time']}). Eval chỉ chạy một lần.")
        tried = [r for r in D["tuning_runs"] if r["label"] == label]
        if not tried:
            raise SystemExit(f"Chưa có lần thử tuning nào tên {label!r}. Các nhãn đã thử: {sorted({r['label'] for r in D['tuning_runs']})}")
        run = tried[-1]
        rows = []
        means = dict(run["means"])
        means.update(self._d_means(res, "C-chosen", base, ["eval"], rows))
        means.update(self._d_means(res, label, {**base, **run["overrides"]}, ["eval"], rows))
        print()
        D["final"] = {"label": label, "overrides": run["overrides"], "means": means, "time": now(),
                      "solution_sha": self.solution_sha()}
        self.write_csv("D", rows)
        self.save(res)
        self.log("D --final", f"ok; {label}")
        print("  " + "config|split|density".ljust(34) + "".join(k.rjust(10) for k in keys))
        for k, m in means.items():
            print("  " + k[:34].ljust(34) + "".join(_fmt(m.get(x)).rjust(10) for x in keys))
        print("Ghi trong báo cáo: giả thuyết, thay đổi, số tuning, rồi số eval, và kết luận trung thực (kể cả khi không cải thiện).")
        return 0

    def chosen_for_tools(self, res):
        D = res.get("D") or {}
        if D.get("final"):
            return {**res["C"]["chosen_config"], **D["final"]["overrides"]}, f"D {D['final']['label']}"
        if D.get("tuning_runs"):
            last = D["tuning_runs"][-1]
            return {**res["C"]["chosen_config"], **last["overrides"]}, f"D {last['label']} (tuning)"
        for name in ("C", "B", "A"):
            if name in res:
                return res[name]["chosen_config"], name
        return {}, "mặc định"

    def cmd_diagnose(self, mssv, split="tuning", density=None):
        res = self.load(mssv)
        conf, src = self.chosen_for_tools(res)
        cfg = self.a.Config(**conf)
        density = density or self.a.DENSITIES[0]
        rows, events = [], []
        for s in res["seeds"][split]:
            e = self.env(s, density)
            outs, nis = self.a.run(e, cfg)
            d = self.a.diagnose(e, outs)
            events += [{"seed": s, **ev} for ev in d.pop("_events", [])]
            rows.append({"seed": s, "split": split, "density": density, **d})
        self.write_csv(f"diagnose_{split}", rows)
        if events:
            self.write_csv(f"diagnose_{split}_events", events)
        self.log(f"diagnose {split}", f"ok; cấu hình {src}")
        print(f"Nguyên nhân mất ID (cấu hình {src}, {split}, {density}):")
        keys = [k for k in rows[0] if k not in ("seed", "split", "density")]
        print("  seed".ljust(10) + "".join(k.rjust(14) for k in keys))
        for r in rows:
            print(f"  {r['seed']}".ljust(10) + "".join(str(r[k]).rjust(14) for k in keys))
        print(f"Từng lần đổi ID (seed, giây, ID cũ → ID mới): results/diagnose_{split}_events.csv. "
              f"Mở một ví dụ: python run_lab.py view --mssv {mssv} --index <vị trí seed 0-3>")

    def cmd_view(self, mssv, which="tuning", index=0, density=None):
        res = self.load(mssv)
        conf, src = self.chosen_for_tools(res)
        if not 0 <= index < len(res["seeds"][which]):
            raise SystemExit(f"--index phải từ 0 tới {len(res['seeds'][which]) - 1}")
        s = res["seeds"][which][index]
        density = density or self.a.DENSITIES[0]
        e = self.env(s, density)
        outs, _ = self.a.run(e, self.a.Config(**conf))
        path = self.res_dir / f"view_{which}{index}_{density}.html"
        self.a.view(e, outs, path, title=f"Day 23 · {self.a.BRANCH} · seed {s} · cấu hình {src}")
        self.log(f"view {which}{index}", "ok")
        print(f"Mở trong trình duyệt: {path}")

    # -- CLI ------------------------------------------------------------------------
    def main(self, argv=None):
        ap = argparse.ArgumentParser(description=f"Day 23 · nhánh {self.a.BRANCH} · lệnh chạy lab")
        ap.add_argument("command", help="check | predict | A | B | C | D | all | diagnose | view | status")
        ap.add_argument("name", nargs="?", help="với predict: A, B, C hoặc D")
        ap.add_argument("--mssv", required=True)
        ap.add_argument("--text", help="nội dung dự đoán (predict)")
        ap.add_argument("--config", help="D: tệp JSON các khoá Config muốn đổi")
        ap.add_argument("--label", help="D: tên ngắn cho cấu hình của bạn")
        ap.add_argument("--final", action="store_true", help="D: chạy eval một lần cho nhãn đã chọn")
        ap.add_argument("--index", type=int, default=0)
        ap.add_argument("--density", choices=list(self.a.DENSITIES))
        a = ap.parse_args(argv)
        mssv = check_mssv(a.mssv)
        try:
            return self._dispatch(ap, a, mssv)
        except (SystemExit, KeyboardInterrupt):
            raise
        except Exception as e:  # noqa: BLE001  log the failed run (RULES: keep every trace), then show it
            try:
                self.log(a.command if a.command != "predict" else f"predict {a.name}", f"error: {type(e).__name__}: {e}"[:200])
            finally:
                raise

    def _dispatch(self, ap, a, mssv):
        c = a.command
        if c == "check":
            return self.cmd_check(mssv)
        if c == "predict":
            return self.cmd_predict(mssv, (a.name or "").upper(), a.text)
        if c in self.a.EXPERIMENTS:
            return self.cmd_experiment(mssv, c)
        if c == "D":
            return self.cmd_open(mssv, a.config, a.label, a.final)
        if c == "all":
            for n in self.a.EXPERIMENTS:
                self.cmd_experiment(mssv, n)
            return 0
        if c == "diagnose":
            return self.cmd_diagnose(mssv, "tuning", a.density)
        if c == "view":
            return self.cmd_view(mssv, "tuning", a.index, a.density)
        if c == "status":
            res = self.load(mssv)
            for n in list(self.a.EXPERIMENTS) + ["D"]:
                st = res.get(n)
                p = "có" if n in res["predictions"] else "chưa"
                if n == "D" and st:
                    fin = st.get("final")
                    print(f"D: dự đoán {p} · {len(st.get('tuning_runs', []))} lần thử tuning · "
                          + (f"final: {fin['label']}" if fin else "chưa chạy --final"))
                    continue
                print(f"{n}: dự đoán {p} · " + (f"đã chạy, chọn {st.get('chosen')}" if st else "chưa chạy"))
            return 0
        ap.error(f"lệnh không rõ: {c}")


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.3f}" if abs(v) < 100 else f"{v:.0f}"
    return str(v)
