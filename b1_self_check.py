"""Numerical gradient checks for B1; run with `python b1_self_check.py`."""

import numpy as np

from b1_numpy import (
    BatchNorm1d, Conv2d, Dropout, FullyConnected, MaxPool2d, ReLU, TrafficSignMLP,
    softmax_with_cross_entropy, zero_grad,
)


def numerical_gradient(loss, value, step=1e-6):
    result = np.zeros_like(value)
    for index in np.ndindex(value.shape):
        original = value[index]
        value[index] = original + step
        plus = loss()
        value[index] = original - step
        minus = loss()
        value[index] = original
        result[index] = (plus - minus) / (2.0 * step)
    return result


def relative_error(actual, expected):
    # The brief asks for relative error only where the gradient is not near zero.
    relevant = np.maximum(np.abs(actual), np.abs(expected)) > 1e-5
    if not np.any(relevant):
        return 0.0
    return np.max(
        np.abs(actual[relevant] - expected[relevant])
        / (np.abs(actual[relevant]) + np.abs(expected[relevant]))
    )


def check_layer(layer, x, rng, fixed_mask=None):
    upstream = rng.normal(size=layer.forward(x, True).shape) if isinstance(layer, (BatchNorm1d, Dropout)) else rng.normal(size=layer.forward(x).shape)

    def forward():
        output = layer.forward(x, True, fixed_mask) if isinstance(layer, Dropout) else (layer.forward(x, True) if isinstance(layer, BatchNorm1d) else layer.forward(x))
        return np.sum(output * upstream)

    zero_grad(layer.parameters())
    forward()
    actual_x = layer.backward(upstream).copy()
    checks = {"input": relative_error(actual_x, numerical_gradient(forward, x))}
    for number, param in enumerate(layer.parameters()):
        checks[f"parameter_{number}"] = relative_error(param.grad, numerical_gradient(forward, param.value))
    return checks


def main():
    rng = np.random.default_rng(7)
    x = rng.normal(size=(4, 3))
    checks = {}
    checks.update({f"fc_{k}": v for k, v in check_layer(FullyConnected(3, 2, rng), x, rng).items()})
    checks.update({f"relu_{k}": v for k, v in check_layer(ReLU(), x + 0.1, rng).items()})
    mask = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 0], [1, 0, 1]], dtype=bool)
    checks.update({f"dropout_{k}": v for k, v in check_layer(Dropout(0.25, rng), x, rng, mask).items()})
    checks.update({f"batchnorm_{k}": v for k, v in check_layer(BatchNorm1d(3), x, rng).items()})
    image = rng.normal(size=(2, 2, 4, 4))
    checks.update({
        f"conv_{k}": v for k, v in check_layer(Conv2d(2, 3, 3, rng, padding=1), image, rng).items()
    })
    checks.update({
        f"maxpool_{k}": v for k, v in check_layer(MaxPool2d(2), image, rng).items()
    })

    model = TrafficSignMLP(3, 2, 3, rng, dropout=0.25)
    target = np.array([0, 1, 2, 1])
    full_mask = np.array([[1, 0], [1, 1], [0, 1], [1, 0]], dtype=bool)
    params = model.parameters()

    def full_loss():
        logits = model.forward(x, True, full_mask)
        return softmax_with_cross_entropy(logits, target)[0]

    zero_grad(params)
    logits = model.forward(x, True, full_mask)
    _, grad = softmax_with_cross_entropy(logits, target)
    model.backward(grad)
    for number, param in enumerate(params):
        checks[f"model_parameter_{number}"] = relative_error(param.grad, numerical_gradient(full_loss, param.value))

    for name, error in checks.items():
        print(f"{name}: {error:.3e}")
    assert all(error < 1e-5 for error in checks.values()), checks
    print("All gradient checks passed.")


if __name__ == "__main__":
    main()
