"""Day 23 · robot · bộ kiểm bài nộp (given). Chạy từ src/robot/:  python verify.py --mssv MSSV [--rerun]"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

from day23_common.verify import main  # noqa: E402
from robot_lab import experiments  # noqa: E402

THRESHOLDS = {"HOTA": (">=", 0.38), "IDF1": (">=", 0.42)}

if __name__ == "__main__":
    sys.exit(main(experiments, THRESHOLDS))
