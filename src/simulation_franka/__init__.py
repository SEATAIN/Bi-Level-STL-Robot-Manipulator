"""Frozen numerical implementation; use franka_sim for public commands."""
import os
from pathlib import Path
if os.environ.get("FRANKA_SIM_PROFILE") == "maze_pick_place":
    __path__.insert(0, str(Path(__file__).parent / "_maze_pick_place"))
