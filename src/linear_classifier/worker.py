from pathlib import Path
from .classifier import main

DATA_DIR = Path(__file__).parent / "data"

def run(args):
    import shutil, os
    acc, gamma, run_id = main(*args)
    os.makedirs("/volume/output", exist_ok=True)
    shutil.copy(DATA_DIR / f"output_{run_id}.npy", f"/volume/output/output_{run_id}.npy")
    return {"run_id": run_id, "acc": acc, "gamma": gamma}