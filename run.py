"""Repository-local entry point for simulation, evaluation and training."""
import sys
from pathlib import Path
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent / 'src'))
from franka_sim.cli import main
if __name__ == '__main__':
    main()
