import uuid
import os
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


@dataclass
class Classifier(ABC):
    xt: NPFLOAT64
    yt: NPFLOAT64
    xv: NPFLOAT64
    yv: NPFLOAT64

    def __post_init__(self):
        self.w, self.b = self.run()

    def test_model(self):
        predictions = self.predict()
        acc = xp.mean(predictions == self.yv)
        return acc

    def predict(self) -> NPFLOAT64:
        return np.sign((self.xv @ self.w) + self.b)

    @abstractmethod
    def run(self) -> tuple[NPFLOAT64, float]:
        pass

@dataclass
class LPClassifier(Classifier):
    gamma: float
    run_id: str

    def run(self) -> tuple[NPFLOAT64, float]:
        self.A = self.prepare_data()
        return self.simplex(self.A)

    def simplex(self, A: NPFLOAT64) -> tuple[NPFLOAT64, np.float64]:
        n_rows, n_cols = A.shape[0], A.shape[1] - 1
        start = 784 * 2 + 2  # 1570
        basis_row_to_var = {r: start + r for r in range(n_rows)}
        var_to_row = {start + r: r for r in range(n_rows)}

        if os.environ.get("USE_GPU") == "1":
            A = xp.asarray(A)

        self.initial_reduction(A)
        it = 0

        while True:
            it += 1
            if it % 2000 == 0:
                self.debug(A, it)
                if self.objective(A) <= 1:
                    xp.save(DATA_DIR / f"output_{self.run_id}.npy", A)
                    break

            #note conversions force a GPU->CPU sync
            best_derivative_col = int(xp.argmin(A[-1, :-1])) #exlude last col
            best_derivative = float(A[-1, best_derivative_col])

            if best_derivative >= 0:
                xp.save(DATA_DIR / f"output_{self.run_id}.npy", A)
                break

            # ignore last row (obj row)
            col = A[:-1, best_derivative_col]
            mask = col > 1e-9 #we need coefficient > 0
            ratios = xp.full(col.shape, xp.inf)
            ratios[mask] = A[:-1, -1][mask] / col[mask] #ratio test

            smallest_ratio_row = int(xp.argmin(ratios)) #forces sync
            leaving_var = basis_row_to_var[smallest_ratio_row]
            del var_to_row[leaving_var]
            basis_row_to_var[smallest_ratio_row] = best_derivative_col
            var_to_row[best_derivative_col] = smallest_ratio_row

            self.reduce_matrix(A, smallest_ratio_row, best_derivative_col)
        return self.construct_solution(A, basis_row_to_var, n_cols)

    @staticmethod
    def reduce_matrix(A, row, col):
        A[row, :] /= A[row, col]  # normalize pivot row
        factors = A[:, col].copy()
        factors[row] = 0.0
        A -= factors[:, None] * A[row, :]

    @staticmethod
    def objective(A: NPFLOAT64) -> float:
        return float(-1*A[-1, -1]) #forces a sync

    @staticmethod
    def construct_solution(A: NPFLOAT64, basis_row_to_var: dict[int, int], n_cols: int
                           ) -> tuple[NPFLOAT64, float]:
        z = np.zeros(n_cols, dtype=np.float64)
        rows = np.fromiter(basis_row_to_var.keys(), dtype=np.int32)
        vars_ = np.fromiter(basis_row_to_var.values(), dtype=np.int32)
        z[vars_] = A[rows, -1].get()

        w = z[:784] - z[784:1568]
        b = z[1568] - z[1569]
        return w.astype(np.float64), float(b)

    @staticmethod
    def initial_reduction(A) -> None:
        A[-1, :] -= A[:-1, :].sum(axis=0)

    def debug(self, A: NPFLOAT64, it: int) -> None:
        print(f"Objective {self.run_id}: {self.objective(A)}")
        print(f"Iteration {self.run_id}: {it}")

    def build_cost(self, n: int) -> NPFLOAT64:
        c = np.concatenate((
            np.ones(shape=(784 * 2,)) * self.gamma, np.ones(shape=(2,)),
            np.ones(shape=(n,)), np.zeros(shape=(n,)), np.zeros(shape=(1,))
        )).astype(np.float64, copy=False)
        return c

    def prepare_data(self) -> tuple[NPFLOAT64, NPFLOAT64]:
        n = len(self.yt)
        r = np.ones(shape=(len(self.yt), ))
        r = r + np.random.uniform(low=-10**-7, high=10**-7, size=r.shape)
        #random perbutation because we were stuck at 0 cycling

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
        np.save(f"{OUTPUT_DIR}/w_centroid", w)
        np.save(f"{OUTPUT_DIR}/b_centroid", w)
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
    ):
    assert model in ("lp", "centroid")
    data = np.load(DATA_DIR / "data_arrays.npz")
    data_dict = {k: data[k] for k in data.files}
    run_id = str(uuid.uuid4())

    try:
        if model == "centroid":
            model = CentroidClassifier(**data_dict)
            acc = model.test_model()
            return acc, run_id

        elif model == "lp":
            model = LPClassifier(**data_dict, gamma=gamma, run_id=run_id)
            acc = model.test_model()
            return acc, gamma, run_id
    except Exception as e:
        return "N/A", gamma, run_id

if __name__ == "__main__":
    main()
