"""
Start the simulator's graphical interface. Press Run in VS Code.
Your browser opens at http://localhost:8501. Stop it with the stop button in VS Code.
"""

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

for pkg in ("numpy", "scipy", "pandas", "matplotlib", "streamlit", "reportlab"):
    try:
        __import__(pkg)
    except ImportError:
        print(f"Installing {pkg} ...", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", pkg])

subprocess.run([sys.executable, "-m", "streamlit", "run", str(HERE / "app_gui.py"),
                "--browser.gatherUsageStats", "false"], cwd=str(HERE))
