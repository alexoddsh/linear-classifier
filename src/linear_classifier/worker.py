from pathlib import Path
from .classifier import main

DATA_DIR = Path(__file__).parent / "data"
VOLUME_OUT = Path("/volume/output")

def run(args):
    import shutil, os
    model, gamma, warm_start = args
    os.makedirs(VOLUME_OUT, exist_ok=True)
    if warm_start is not None:
        # seed tableau/basis live on the volume (too big to bake into the image)
        for prefix in ("output", "basis"):
            src = VOLUME_OUT / f"{prefix}_{warm_start}.npy"
            dst = DATA_DIR / src.name
            if not dst.exists():
                shutil.copy(src, dst)

    acc, gamma, run_id, status = main(model, gamma, warm_start)
    if status == 1:
        # warm runs don't write output_/basis_, and centroid runs write none of these
        for prefix, ext in (("output", "npy"), ("basis", "npy"), ("parameters", "npy"), ("logs", "json")):
            src = DATA_DIR / f"{prefix}_{run_id}.{ext}"
            if src.exists():
                shutil.copy(src, VOLUME_OUT / src.name)
    return {"run_id": run_id, "acc": acc, "gamma": float(gamma), "warm_start": warm_start, "status": status}
