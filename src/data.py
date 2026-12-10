"""Load the official MNIST splits via torchvision or a Keras-format offline NPZ."""

import numpy as np


def load_mnist(archive=None):
    if archive is not None:
        with np.load(archive, allow_pickle=False) as data:
            return (data["x_train"], data["y_train"]), (data["x_test"], data["y_test"])
    from torchvision.datasets import MNIST

    training = MNIST(root="data", train=True, download=True)
    testing = MNIST(root="data", train=False, download=True)
    return ((training.data.numpy(), training.targets.numpy()),
            (testing.data.numpy(), testing.targets.numpy()))


def features(images):
    if images.ndim != 3 or images.shape[1:] != (28, 28) or images.dtype != np.uint8:
        raise ValueError("Expected MNIST uint8 images of shape (n, 28, 28)")
    result = np.empty((len(images), 785), dtype=np.float64)
    np.divide(images.reshape(len(images), 784), 255., out=result[:, :-1])
    result[:, -1] = 1  # Penalised intercept feature, shared by all solvers.
    return result
