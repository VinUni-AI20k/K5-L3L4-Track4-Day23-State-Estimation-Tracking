"""Day 23 · av · bộ kiểm bài nộp (given). Chạy từ src/av/:  python verify.py --mssv MSSV [--rerun]"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

from day23_common.verify import main  # noqa: E402
from av_lab import experiments  # noqa: E402

THRESHOLDS = {"HOTA": (">=", 0.45), "IDSW": ("<=", 40)}

if __name__ == "__main__":
    sys.exit(main(experiments, THRESHOLDS))
