import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import modal

DATA_DIR = Path(__file__).parent / "data"
RESULTS = Path("results.json")

app = modal.App("linear-class", include_source=False)
image = (
        modal.Image.debian_slim()
        .env({"USE_GPU": "1", "PYTHONUNBUFFERED": "1"})
        .pip_install("numpy", "cupy-cuda12x[ctk]")
        .add_local_python_source("linear_classifier")
        .add_local_dir("src/linear_classifier/data", remote_path="/root/linear_classifier/data",
                       ignore=["output_*", "basis_*", "parameters_*", "logs_*", "X_data.npy", "Y_data.npy"])
    )

volume = modal.Volume.from_name("linear-class")

def gamma_max() -> float:
    # smallest gamma for which w = 0 is optimal
    data = np.load(DATA_DIR / "data_arrays.npz")
    return float(np.linalg.norm(data["xt"].T @ data["yt"][:, None], ord=np.inf))

def build_configs(phase: str, seed_gamma: float, seed_run_id: str | None, n: int,
                  g_lo: float, g_hi: float) -> list:
    if phase == "seed":
        # cold run at a large gamma: sparse w, cheap to solve, warm start for the sweep
        return [("lp", seed_gamma, None)]
    if phase == "sweep":
        assert seed_run_id, "sweep needs --seed-run-id (run_id of the seed phase)"
        gammas = np.logspace(np.log10(g_hi), np.log10(g_lo), num=n)
        return [("lp", float(g), seed_run_id) for g in gammas]
    raise ValueError(phase)

@app.cls(image=image, volumes={"/volume": volume}, cpu=3.0, gpu=["L4", "A10"], timeout=60 * 60 * 24)
class RemoteRun:
    @modal.method()
    def class_runner(self, configs: list):
        import multiprocessing as mp
        from .worker import run
        volume.reload()  # see seed files committed by earlier runs
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=len(configs)) as pool:
            results = pool.map(run, configs)
        volume.commit()
        return results

def append_results(new: list) -> None:
    # results.json is a flat list of run records; older runs are kept, never overwritten
    old = json.loads(RESULTS.read_text()) if RESULTS.exists() else []
    flat = []
    for r in old:  # older format was a list of per-container lists
        flat.extend(r if isinstance(r, list) else [r])
    RESULTS.write_text(json.dumps(flat + new, indent=1))

@app.local_entrypoint()
def spawn(phase: str = "seed", seed_gamma: float = 0.0, seed_run_id: str = "", n: int = 8,
          g_lo: float = 0.0, g_hi: float = 0.0, k: int = 1):
    gmax = gamma_max()
    seed_gamma = seed_gamma or gmax * 1e-2
    configs = build_configs(phase, seed_gamma, seed_run_id or None, n,
                            g_lo or gmax * 1e-5, g_hi or gmax * 1e-2)
    print(f"phase={phase} configs={configs}")
    chunks = [configs[i: i+k] for i in range(0, len(configs), k)]
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for r in RemoteRun().class_runner.map(chunks, return_exceptions=True, order_outputs=False):
        recs = [{"error": repr(r)}] if isinstance(r, BaseException) else r
        for rec in recs:
            rec.update(phase=phase, launched=stamp)
        print(recs)
        append_results(recs)  # append when container finishes, so nothing is lost on Ctrl-C, happened too many times already :(
