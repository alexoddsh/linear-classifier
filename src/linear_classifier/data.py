import numpy as np
from sklearn.datasets import fetch_openml

def load_mnist():
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")
    x = mnist.data.astype(np.float32) / 255 # cast to float32 to save mem and normalize X values to 0-1
    y = mnist.target.astype(np.float32)

    np.save("data/X_data.npy", x)
    np.save("data/Y_data.npy", y)

def setup():
    x = np.load("data/X_data.npy")  # (70_000, 784)
    y = np.load("data/Y_data.npy")  # (70_000, )

    mask = (y == 0) | (y == 1)
    x = x[mask].astype(np.float64)
    y = np.where(y[mask] == 0, -1, 1).astype(np.float64)
    perm = np.random.default_rng(0).permutation(len(y))
    x, y = x[perm], y[perm]
    xt, yt = x[:11_000], y[:11_000]
    xv, yv = x[11_000:], y[11_000:]
    np.savez("data/data_arrays", xt=xt, yt=yt, xv=xv, yv=yv)

def main():
    load_mnist()
    setup()

if __name__ == "__main__":
    main()

