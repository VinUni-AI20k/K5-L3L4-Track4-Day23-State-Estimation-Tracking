"""Day 23 · Robot · lệnh chạy lab. Chạy từ thư mục src/robot/.

    python run_lab.py check --mssv MSSV
    python run_lab.py predict A --mssv MSSV --text "Tôi đoán ... vì ..."
    python run_lab.py A --mssv MSSV          (rồi B, C; mỗi thí nghiệm cần predict trước)
    python run_lab.py D --mssv MSSV --config my.json --label "ten-ngan"
    python run_lab.py diagnose --mssv MSSV   (nguyên nhân mất ID)
    python run_lab.py view --mssv MSSV       (trình xem HTML trong results/)
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from day23_common.lab import Lab  # noqa: E402
from robot_lab import experiments  # noqa: E402

if __name__ == "__main__":
    sys.exit(Lab(experiments).main())
