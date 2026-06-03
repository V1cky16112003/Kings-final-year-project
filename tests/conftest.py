import os
import sys

# Ensure the repo root is importable so `src.*` and `train_maet` resolve under pytest.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
