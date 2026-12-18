import sys
from pathlib import Path

# The tests import the teammate's bigfive_pilot modules (prompts, calib) the same way splits.py does.
sys.path.append(str(Path(__file__).resolve().parent.parent / "bigfive_pilot"))
