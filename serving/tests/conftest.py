import sys
from pathlib import Path

# make ``serving`` importable when pytest is started from anywhere
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
