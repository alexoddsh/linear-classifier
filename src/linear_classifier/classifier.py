import logging
import uuid
import os
import json
from dataclasses import dataclass
from abc import ABC, abstractmethod
from typing import Literal
from numpy.typing import NDArray
from pathlib import Path

import numpy as np
from .backend import xp

NPFLOAT64 = NDArray[xp.float64]
NPINT32 = NDArray[xp.int32]
DATA_DIR = Path(__file__).resolve().parent / "data"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

logger = logging.getLogger(__name__)

"""
Grupp 2 LP
Karl Alexander Oddshammar
Victor Colton Oddshammar
Jakob Bergström
Carl Kjellberg
Rasums Willén
Axel Ahldin
"""

@dataclass
class Classifier(ABC):
    xt: NPFLOAT64
    yt: NPFLOAT64
    xv: NPFLOAT64
    yv: NPFLOAT64

    def train(self):
        self.w, self.b = self.run()

    def test_model(self):
        predictions = self.predict()
        acc = xp.mean(predictions == self.yv)
        return acc

    def predict(self) -> NPFLOAT64:
        return np.sign((self.xv @ self.w) + self.b)

    def write_output(self):


    @abstractmethod
    def run(self) -> tuple[NPFLOAT64, float]:
        pass

@dataclass
class LPClassifier(Classifier):
    gamma: float
    run_id: str
    warm_start: str | None = None # run id for premade A/basis
    pricing: Literal["steepest", "dantzig"] = "steepest"
    perturb: float = 1e-4  #+- noise on the rhs to break degeneracy

    def run(self) -> tuple[NPFLOAT64, float]:
        if self.warm_start is None:
            A = self.prepare_data()
            basis = self.build_basis(A)
            logger.info(f"Started non warm run with id: {self.run_id}")
        else:
            A = xp.load(DATA_DIR / f"output_{self.warm_start}.npy")
            basis = {r: int(v) for r, v in enumerate(np.load(DATA_DIR / f"basis_{self.warm_start}.npy"))}
            self.warm_cost(A, basis)
            logger.info(f"Started warm run with seed: {self.warm_start}")
        return self.simplex(A, basis)

    def simplex(self, A: NPFLOAT64, basis: dict[int, int]) -> tuple[NPFLOAT64, np.float64]:
        if os.environ.get("USE_GPU") == "1":
            A = xp.asarray(A)

        if not self.warm_start:
            self.initial_reduction(A)

        it = 0
        while True:
            it += 1
            # int/float conversions force a GPU->CPU sync, CPU will need to stop and wait for the GPU to finish
            best_derivative_col = self.entering_col(A)

            if best_derivative_col is None: # optimal, no reduced cost < -tol
                w, b = self.exit(A, basis)
                break

            # ignore last row (obj row)
            col = A[:-1, best_derivative_col]
            mask = col > 1e-9 # need coefficient > 0
            ratios = xp.full(col.shape, xp.inf)
            ratios[mask] = A[:-1, -1][mask] / col[mask]

            smallest_ratio = float(xp.min(ratios))
            smallest_ratio_row = int(xp.argmin(ratios))
            basis[smallest_ratio_row] = best_derivative_col #winning col is the entering var
            self.reduce_matrix(A, smallest_ratio_row, best_derivative_col)

            if it % 100 == 0:
                self.debug(A, it, smallest_ratio, basis)
        return w, b

    def entering_col(self, A: NPFLOAT64, tol: float = 1e-9) -> int | None:
        d = A[-1, :-1]  # reduced costs, exclude rhs col
        if self.pricing == "dantzig":
            col = int(xp.argmin(d))
            return col if float(d[col]) < -tol else None

        # steepest edge: reduced cost per unit length of the edge direction, ||(1, -tableau col)||.
        # recomputed every pivot (one read of A, same order of cost as the pivot itself)
        T = A[:-1, :-1]
        norms2 = xp.einsum("ij,ij->j", T, T)
        score = xp.where(d < -tol, d / xp.sqrt(1.0 + norms2), 0.0)
        col = int(xp.argmin(score))
        return col if float(score[col]) < 0 else None

    @staticmethod
    def build_basis(A: NPFLOAT64) -> dict[int, int]:
        n_rows = A.shape[0] - 1  # exclude objective row
        start_var = 784 * 2 + 2  # 1570 xi terms are the starting solution
        basis = {r: start_var + r for r in range(n_rows)}  # row -> var
        return basis

    @staticmethod
    def reduce_matrix(A, row, col):
        A[row, :] /= A[row, col]  # normalize pivot row
        factors = A[:, col].copy()
        factors[row] = 0.0 # dont include the row itself
        A -= factors[:, None] * A[row, :]

    @staticmethod
    def objective(A: NPFLOAT64) -> float:
        return float(-1*A[-1, -1]) # forces a sync

    @staticmethod
    def construct_solution(A: NPFLOAT64, basis: dict[int, int]) -> tuple[NPFLOAT64, float]:
        z = np.zeros(A.shape[1]-1, dtype=np.float64) # dont include augmented col
        rows = np.fromiter(basis.keys(), dtype=np.int32)
        vars_ = np.fromiter(basis.values(), dtype=np.int32)
        vals = A[rows, -1]
        z[vars_] = vals.get() if hasattr(vals, "get") else vals  # cupy -> numpy, no-op on CPU

        w = z[:784] - z[784:1568]
        b = z[1568] - z[1569]
        return w.astype(np.float64), float(b)

    @staticmethod
    def initial_reduction(A) -> None:
        A[-1, :] -= A[:-1, :].sum(axis=0)

    def exit(self, A: NPFLOAT64, basis: dict[int, int]) -> tuple[NPFLOAT64, float]:
        logger.info(f"Finished {'warm' if self.warm_start else 'non warm'} run {self.run_id}, objective: {self.objective(A)}")
        w, b = self.construct_solution(A, basis)
        params = xp.append(w, b)
        xp.save(DATA_DIR / f"parameters_{self.run_id}.npy", params)
        logger.info(f"Files saved at: {DATA_DIR}")
        if self.warm_start is None:
            xp.save(DATA_DIR / f"output_{self.run_id}.npy", A)
            np.save(DATA_DIR / f"basis_{self.run_id}.npy",
                    np.array([basis[r] for r in range(len(basis))], dtype=np.int64))  # var per row, row order
        return w, b

    def warm_cost(self, A: NPFLOAT64, basis: dict[int, int]):
        c = xp.asarray(self.build_cost(A.shape[0]-1))  # build_cost takes n_samples
        c_B = c[xp.asarray([basis[r] for r in range(len(basis))])]  # cost of basic var in each row
        A[-1, :] = c - c_B @ A[:-1, :]

    def debug(self, A: NPFLOAT64, it: int, min_ratio: float, basis: dict[int, int]) -> None:
        obj = self.objective(A)
        self.w, self.b = self.construct_solution(A, basis)
        acc = self.test_model()
        with open(DATA_DIR / f"logs_{self.run_id}.json", "a") as f:
            json.dump({"it": it, "objective": obj, "acc": float(acc), "min_ratio": min_ratio}, f)
            f.write("\n")  #one JSON object per line

        logging.info(f"Objective {self.run_id}: {obj}")
        logging.info(f"Iteration {self.run_id}: {it}")

    def build_cost(self, n: int) -> NPFLOAT64:
        c = np.concatenate((
            np.ones(shape=(784 * 2,)) * self.gamma, np.ones(shape=(2,)),
            np.ones(shape=(n,)), np.zeros(shape=(n,)), np.zeros(shape=(1,))
        )).astype(np.float64, copy=False)
        return c

    def prepare_data(self) -> tuple[NPFLOAT64, NPFLOAT64]:
        n = len(self.yt)
        r = np.ones(shape=(len(self.yt), ))
        r = r + np.random.uniform(low=-self.perturb, high=self.perturb, size=r.shape)
        #random perturbation of the rhs to break degeneracy (stalling / cycling at 0 step)

        yx = (self.xt * self.yt[:, None]).astype(np.float64, copy=False)
        identity = np.eye(n)
        c = self.build_cost(n)

        A = np.concatenate((
            yx,
            -1*yx,
            self.yt[:, None],
            -1*self.yt[:, None],
            identity,
            -1*identity,
            r[:, None]), #r
            axis=1
        ).astype(np.float64, copy=False)

        A = np.concatenate(
            (A, c[None, :]),
            axis=0
        ).astype(np.float64, copy=False)

        return A


@dataclass
class CentroidClassifier(Classifier):
    def run(self) -> tuple[NPFLOAT64, float]:
        self.find_mean_vector()
        w, b = self.find_hyperplane()
        OUTPUT_DIR.mkdir(exist_ok=True)
        np.save(f"{OUTPUT_DIR}/w_centroid", w)
        np.save(f"{OUTPUT_DIR}/b_centroid", b)
        return w, b

    def find_mean_vector(self) -> None:
        self.mean_vector_zeroes = np.mean(self.xt[(self.yt == -1), :], axis=0)
        self.mean_vector_ones = np.mean(self.xt[(self.yt == 1), :], axis=0)

    def find_hyperplane(self) -> tuple[NPFLOAT64, int]:
        weights = self.mean_vector_ones - self.mean_vector_zeroes
        middle_point = (1/2) * (self.mean_vector_zeroes + self.mean_vector_ones)
        bias = -weights @ middle_point
        return weights.astype(np.float64), float(bias)


def main(
        model: Literal["lp", "centroid"],
        gamma: float= None,
        warm_start: str | None = None, #LP only
    ):
    assert model in ("lp", "centroid")
    data = np.load(DATA_DIR / "data_arrays.npz")
    data_dict = {k: data[k] for k in data.files}
    run_id = str(uuid.uuid4())

    try:
        if model == "centroid":
            model = CentroidClassifier(**data_dict)
            model.train()
            acc = model.test_model()
            return acc, gamma, run_id, 1

        elif model == "lp":
            model = LPClassifier(**data_dict, gamma=gamma, run_id=run_id, warm_start=warm_start)
            model.train()
            acc = model.test_model()
            return acc, gamma, run_id, 1
    except Exception:
        logging.exception("An exception occurred")
        return "N/A", gamma, run_id, 0

if __name__ == "__main__":
    main()
