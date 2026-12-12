"""deep-learning-fa — a neural network from scratch, by AtillAI.

An MLP with hand-written backpropagation, ReLU/tanh/sigmoid activations,
Adam, mini-batch training, gradient checking and training curves — pure
standard-library Python on clearly-labelled synthetic data.  This is an
educational implementation; AtillAI's production systems use PyTorch
(https://atillai.ir).
"""

from .activations import ACTIVATIONS, get_activation, relu, sigmoid, tanh
from .chart import loss_curve_svg, loss_curve_text
from .data import (
    DATASETS,
    PERSIAN_DIGIT_GLYPHS,
    load_dataset,
    make_moons,
    make_persian_digits,
    make_xor,
    train_test_split,
)
from .gradcheck import GradientCheckResult, gradient_check
from .nn import MLP, EpochRecord, History, softmax
from .optimizer import Adam, SGD
from .train import TrainResult, train_dataset

__version__ = "0.1.0"

__all__ = [
    "ACTIVATIONS",
    "DATASETS",
    "MLP",
    "PERSIAN_DIGIT_GLYPHS",
    "SGD",
    "Adam",
    "EpochRecord",
    "GradientCheckResult",
    "History",
    "TrainResult",
    "__version__",
    "get_activation",
    "gradient_check",
    "load_dataset",
    "loss_curve_svg",
    "loss_curve_text",
    "make_moons",
    "make_persian_digits",
    "make_xor",
    "relu",
    "sigmoid",
    "softmax",
    "tanh",
    "train_dataset",
    "train_test_split",
]
