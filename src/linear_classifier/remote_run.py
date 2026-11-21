import json
from pathlib import Path

import numpy as np
import modal

DATA_DIR = Path(__file__).parent / "data"

app = modal.App("linear-class", include_source=False)
image = (
        modal.Image.debian_slim()
        .env({"USE_GPU": "1", "PYTHONUNBUFFERED": "1"})
        .pip_install("numpy", "cupy-cuda12x[ctk]")
        .add_local_python_source("linear_classifier")
        .add_local_dir("src/linear_classifier/data", remote_path="/root/linear_classifier/data")
    )

volume = modal.Volume.from_name("linear-class")

def build_configs():
    data = np.load(DATA_DIR / "data_arrays.npz")
    xt = data["xt"]
    yt = data["yt"]
    gamma_max = np.linalg.norm(xt.T @ yt[:, None], ord=np.inf)*0.1 #inf norm
    gammas = np.logspace(np.log10(gamma_max),
                         np.log10(1e-4 * gamma_max),
                         num=3)
    return [("lp", gamma) for gamma in gammas]

@app.cls(image=image, volumes={"/volume": volume}, cpu=3.0, gpu=["L4", "A10"], timeout=60 * 60 * 4)
class RemoteRun:
    @modal.method()
    def class_runner(self, configs: list):
        import multiprocessing as mp
        from .worker import run
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=len(configs)) as pool:
            results = pool.map(run, configs)
        volume.commit()
        return results

@app.local_entrypoint()
def spawn(k: int = 3):
    results = []
    configs = build_configs()
    chunks = [configs[i: i+k] for i in range(0, len(configs), k)]
    for r in RemoteRun().class_runner.map(chunks, return_exceptions=True, order_outputs=False):
        print(r)
        results.append(r)

    with open("results.json", "w") as f:
        json.dump(results, f)