import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent)]

import warnings
warnings.filterwarnings("ignore", message=r".*encountered in matmul", category=RuntimeWarning)
