"""Small NumPy-only neural-network library used by B1.

The code is intentionally explicit: each layer owns the values needed by its
backward pass and parameters hold their accumulated gradients.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Param:
    value: np.ndarray
    grad: np.ndarray | None = None

    def __post_init__(self):
        self.value = np.asarray(self.value, dtype=np.float64)
        self.grad = np.zeros_like(self.value)


def _add_grad(param: Param, grad: np.ndarray) -> None:
    param.grad += grad


class FullyConnected:
    def __init__(self, in_features: int, out_features: int, rng: np.random.Generator):
        scale = np.sqrt(2.0 / in_features)
        self.weights = Param(rng.normal(0.0, scale, (in_features, out_features)))
        self.bias = Param(np.zeros(out_features))
        self._x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        return x @ self.weights.value + self.bias.value

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        _add_grad(self.weights, self._x.T @ grad_output)
        _add_grad(self.bias, grad_output.sum(axis=0))
        return grad_output @ self.weights.value.T

    def parameters(self) -> list[Param]:
        return [self.weights, self.bias]


class ReLU:
    def __init__(self):
        self._x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x = x
        return np.maximum(x, 0.0)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return grad_output * (self._x > 0.0)

    def parameters(self) -> list[Param]:
        return []


class Dropout:
    """Inverted dropout: evaluation outputs are unchanged."""

    def __init__(self, drop_probability: float, rng: np.random.Generator):
        if not 0.0 <= drop_probability < 1.0:
            raise ValueError("drop_probability must be in [0, 1)")
        self.drop_probability = drop_probability
        self.rng = rng
        self._mask: np.ndarray | None = None

    def forward(
        self, x: np.ndarray, training: bool, fixed_mask: np.ndarray | None = None
    ) -> np.ndarray:
        if not training:
            self._mask = None
            return x
        if fixed_mask is None:
            fixed_mask = self.rng.random(x.shape) >= self.drop_probability
        self._mask = np.asarray(fixed_mask, dtype=np.float64) / (1.0 - self.drop_probability)
        return x * self._mask

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return grad_output if self._mask is None else grad_output * self._mask

    def parameters(self) -> list[Param]:
        return []


class BatchNorm1d:
    def __init__(self, features: int, momentum: float = 0.9, eps: float = 1e-5):
        self.gamma = Param(np.ones(features))
        self.beta = Param(np.zeros(features))
        self.momentum = momentum
        self.eps = eps
        self.running_mean = np.zeros(features)
        self.running_var = np.ones(features)
        self._cache: tuple[np.ndarray, np.ndarray, bool] | None = None

    def forward(self, x: np.ndarray, training: bool) -> np.ndarray:
        if training:
            mean = x.mean(axis=0)
            var = x.var(axis=0)
            inv_std = 1.0 / np.sqrt(var + self.eps)
            x_hat = (x - mean) * inv_std
            self.running_mean = self.momentum * self.running_mean + (1.0 - self.momentum) * mean
            self.running_var = self.momentum * self.running_var + (1.0 - self.momentum) * var
            self._cache = (x_hat, inv_std, True)
        else:
            inv_std = 1.0 / np.sqrt(self.running_var + self.eps)
            x_hat = (x - self.running_mean) * inv_std
            self._cache = (x_hat, inv_std, False)
        return self.gamma.value * x_hat + self.beta.value

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        x_hat, inv_std, training = self._cache
        _add_grad(self.gamma, np.sum(grad_output * x_hat, axis=0))
        _add_grad(self.beta, grad_output.sum(axis=0))
        grad_x_hat = grad_output * self.gamma.value
        if not training:
            return grad_x_hat * inv_std
        n = grad_output.shape[0]
        return inv_std / n * (
            n * grad_x_hat
            - grad_x_hat.sum(axis=0)
            - x_hat * np.sum(grad_x_hat * x_hat, axis=0)
        )

    def parameters(self) -> list[Param]:
        return [self.gamma, self.beta]


def _image_indices(channels: int, height: int, width: int, kernel_size: int,
                   stride: int, padding: int):
    """Return the row/column indices that turn image patches into columns."""
    out_height = (height + 2 * padding - kernel_size) // stride + 1
    out_width = (width + 2 * padding - kernel_size) // stride + 1
    if out_height < 1 or out_width < 1:
        raise ValueError("kernel is larger than the padded input")

    channel = np.repeat(np.arange(channels), kernel_size * kernel_size)
    row_in_patch = np.tile(np.repeat(np.arange(kernel_size), kernel_size), channels)
    col_in_patch = np.tile(np.arange(kernel_size), channels * kernel_size)
    row_in_output = stride * np.repeat(np.arange(out_height), out_width)
    col_in_output = stride * np.tile(np.arange(out_width), out_height)
    rows = row_in_patch[:, None] + row_in_output[None, :]
    cols = col_in_patch[:, None] + col_in_output[None, :]
    return channel, rows, cols, out_height, out_width


def _im2col(x: np.ndarray, kernel_size: int, stride: int, padding: int):
    """Vectorised image patches. There are no Python loops over pixels."""
    n, channels, height, width = x.shape
    padded = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    channel, rows, cols, out_height, out_width = _image_indices(
        channels, height, width, kernel_size, stride, padding
    )
    patches = padded[:, channel[:, None], rows, cols]
    columns = patches.transpose(1, 0, 2).reshape(channels * kernel_size**2, -1)
    return columns, (channel, rows, cols, out_height, out_width)


def _col2im(columns: np.ndarray, x_shape: tuple[int, int, int, int], kernel_size: int,
            stride: int, padding: int, indices) -> np.ndarray:
    n, channels, height, width = x_shape
    channel, rows, cols, out_height, out_width = indices
    padded_grad = np.zeros((n, channels, height + 2 * padding, width + 2 * padding))
    patches = columns.reshape(channels * kernel_size**2, n, out_height * out_width)
    patches = patches.transpose(1, 0, 2)
    np.add.at(
        padded_grad,
        (np.arange(n)[:, None, None], channel[None, :, None], rows[None, :, :], cols[None, :, :]),
        patches,
    )
    if padding == 0:
        return padded_grad
    return padded_grad[:, :, padding:-padding, padding:-padding]


class Conv2d:
    """NCHW convolution implemented as matrix multiplication after im2col."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int,
                 rng: np.random.Generator, stride: int = 1, padding: int = 0):
        if kernel_size < 1 or stride < 1 or padding < 0:
            raise ValueError("kernel_size and stride must be positive; padding cannot be negative")
        scale = np.sqrt(2.0 / (in_channels * kernel_size * kernel_size))
        self.weights = Param(rng.normal(0.0, scale, (out_channels, in_channels, kernel_size, kernel_size)))
        self.bias = Param(np.zeros(out_channels))
        self.kernel_size, self.stride, self.padding = kernel_size, stride, padding
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        columns, indices = _im2col(x, self.kernel_size, self.stride, self.padding)
        _, _, _, out_height, out_width = indices
        filters = self.weights.value.reshape(self.weights.value.shape[0], -1)
        output = filters @ columns + self.bias.value[:, None]
        self._cache = (x.shape, columns, indices)
        return output.reshape(self.weights.value.shape[0], x.shape[0], out_height, out_width).transpose(1, 0, 2, 3)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        x_shape, columns, indices = self._cache
        grad_columns_output = grad_output.transpose(1, 0, 2, 3).reshape(self.weights.value.shape[0], -1)
        filters = self.weights.value.reshape(self.weights.value.shape[0], -1)
        _add_grad(self.weights, (grad_columns_output @ columns.T).reshape(self.weights.value.shape))
        _add_grad(self.bias, grad_columns_output.sum(axis=1))
        grad_columns = filters.T @ grad_columns_output
        return _col2im(grad_columns, x_shape, self.kernel_size, self.stride, self.padding, indices)

    def parameters(self) -> list[Param]:
        return [self.weights, self.bias]


class MaxPool2d:
    def __init__(self, kernel_size: int = 2, stride: int | None = None):
        self.kernel_size = kernel_size
        self.stride = kernel_size if stride is None else stride
        if self.kernel_size < 1 or self.stride < 1:
            raise ValueError("kernel_size and stride must be positive")
        self._cache = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        n, channels, height, width = x.shape
        columns, indices = _im2col(x.reshape(n * channels, 1, height, width), self.kernel_size, self.stride, 0)
        _, _, _, out_height, out_width = indices
        winners = columns.argmax(axis=0)
        output = columns[winners, np.arange(columns.shape[1])]
        self._cache = (x.shape, indices, winners)
        return output.reshape(n, channels, out_height, out_width)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        x_shape, indices, winners = self._cache
        n, channels, height, width = x_shape
        columns_grad = np.zeros((self.kernel_size**2, grad_output.size))
        columns_grad[winners, np.arange(grad_output.size)] = grad_output.ravel()
        return _col2im(
            columns_grad, (n * channels, 1, height, width), self.kernel_size,
            self.stride, 0, indices,
        ).reshape(x_shape)

    def parameters(self) -> list[Param]:
        return []


class Flatten:
    def __init__(self):
        self._shape = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        return grad_output.reshape(self._shape)

    def parameters(self) -> list[Param]:
        return []


def softmax_with_cross_entropy(logits: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean cross-entropy and d(loss)/d(logits), stable for large logits."""
    target = np.asarray(target, dtype=np.int64)
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    loss = -log_probs[np.arange(logits.shape[0]), target].mean()
    grad = np.exp(log_probs)
    grad[np.arange(logits.shape[0]), target] -= 1.0
    return loss, grad / logits.shape[0]


def l2_regularization(params: list[Param], strength: float) -> float:
    """Add the L2 gradient and return its loss contribution."""
    if strength < 0:
        raise ValueError("strength must be non-negative")
    for param in params:
        _add_grad(param, strength * param.value)
    return 0.5 * strength * sum(np.sum(param.value**2) for param in params)


def zero_grad(params: list[Param]) -> None:
    for param in params:
        param.grad.fill(0.0)


class SGDMomentum:
    def __init__(self, learning_rate: float, momentum: float = 0.9):
        self.learning_rate = learning_rate
        self.momentum = momentum
        self.velocity: dict[int, np.ndarray] = {}

    def step(self, params: list[Param]) -> None:
        for param in params:
            key = id(param)
            velocity = self.velocity.setdefault(key, np.zeros_like(param.value))
            velocity *= self.momentum
            velocity -= self.learning_rate * param.grad
            param.value += velocity


class Adam:
    def __init__(
        self, learning_rate: float = 1e-3, beta1: float = 0.9,
        beta2: float = 0.999, eps: float = 1e-8,
    ):
        self.learning_rate = learning_rate
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.step_number = 0
        self.first_moment: dict[int, np.ndarray] = {}
        self.second_moment: dict[int, np.ndarray] = {}

    def step(self, params: list[Param]) -> None:
        self.step_number += 1
        for param in params:
            key = id(param)
            m = self.first_moment.setdefault(key, np.zeros_like(param.value))
            v = self.second_moment.setdefault(key, np.zeros_like(param.value))
            m *= self.beta1
            m += (1.0 - self.beta1) * param.grad
            v *= self.beta2
            v += (1.0 - self.beta2) * param.grad**2
            m_hat = m / (1.0 - self.beta1**self.step_number)
            v_hat = v / (1.0 - self.beta2**self.step_number)
            param.value -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.eps)


class StepLRSchedule:
    def __init__(self, initial_lr: float, decay: float, every: int):
        if every < 1:
            raise ValueError("every must be positive")
        self.initial_lr, self.decay, self.every = initial_lr, decay, every

    def __call__(self, epoch: int) -> float:
        return self.initial_lr * self.decay ** (epoch // self.every)


class TrafficSignMLP:
    """The exact B1 architecture: FC(H)-BN-ReLU-Dropout-FC(H)-BN-ReLU-FC(43)."""

    def __init__(self, input_features: int, hidden_features: int, classes: int, rng: np.random.Generator,
                 dropout: float = 0.2):
        self.layers = [
            FullyConnected(input_features, hidden_features, rng),
            BatchNorm1d(hidden_features), ReLU(), Dropout(dropout, rng),
            FullyConnected(hidden_features, hidden_features, rng),
            BatchNorm1d(hidden_features), ReLU(), FullyConnected(hidden_features, classes, rng),
        ]

    def forward(self, x: np.ndarray, training: bool, fixed_dropout_mask: np.ndarray | None = None) -> np.ndarray:
        for layer in self.layers:
            if isinstance(layer, BatchNorm1d):
                x = layer.forward(x, training)
            elif isinstance(layer, Dropout):
                x = layer.forward(x, training, fixed_dropout_mask)
            else:
                x = layer.forward(x)
        return x

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            grad_output = layer.backward(grad_output)
        return grad_output

    def parameters(self) -> list[Param]:
        return [param for layer in self.layers for param in layer.parameters()]

    def weight_parameters(self) -> list[Param]:
        return [layer.weights for layer in self.layers if isinstance(layer, FullyConnected)]


class TrafficSignCNN:
    """A small image classifier for B2, using only the layers above."""

    def __init__(self, hidden_features: int, classes: int, rng: np.random.Generator):
        self.layers = [
            Conv2d(3, 16, 5, rng, stride=2, padding=2), ReLU(), MaxPool2d(2),
            Conv2d(16, 32, 3, rng, padding=1), ReLU(), MaxPool2d(2),
            Conv2d(32, 64, 3, rng, padding=1), ReLU(), MaxPool2d(2),
            Flatten(), FullyConnected(64 * 2 * 2, hidden_features, rng), ReLU(),
            FullyConnected(hidden_features, classes, rng),
        ]

    def forward(self, x: np.ndarray) -> np.ndarray:
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, grad_output: np.ndarray) -> np.ndarray:
        for layer in reversed(self.layers):
            grad_output = layer.backward(grad_output)
        return grad_output

    def parameters(self) -> list[Param]:
        return [param for layer in self.layers for param in layer.parameters()]

    def weight_parameters(self) -> list[Param]:
        return [
            layer.weights for layer in self.layers
            if isinstance(layer, (Conv2d, FullyConnected))
        ]


def accuracy(logits: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(logits.argmax(axis=1) == target))


def train_epoch(
    model: TrafficSignMLP, x: np.ndarray, y: np.ndarray, optimizer: SGDMomentum | Adam,
    rng: np.random.Generator, batch_size: int, l2: float = 0.0,
) -> tuple[float, float]:
    order = rng.permutation(len(x))
    total_loss = total_correct = total_examples = 0
    params = model.parameters()
    for start in range(0, len(x), batch_size):
        batch = order[start:start + batch_size]
        logits = model.forward(x[batch], training=True)
        loss, grad = softmax_with_cross_entropy(logits, y[batch])
        zero_grad(params)
        model.backward(grad)
        loss += l2_regularization(model.weight_parameters(), l2)
        optimizer.step(params)
        total_loss += loss * len(batch)
        total_correct += (logits.argmax(axis=1) == y[batch]).sum()
        total_examples += len(batch)
    return total_loss / total_examples, total_correct / total_examples


def evaluate(model: TrafficSignMLP, x: np.ndarray, y: np.ndarray, batch_size: int = 512) -> tuple[float, float]:
    losses, correct = 0.0, 0
    for start in range(0, len(x), batch_size):
        xb, yb = x[start:start + batch_size], y[start:start + batch_size]
        logits = model.forward(xb, training=False)
        loss, _ = softmax_with_cross_entropy(logits, yb)
        losses += loss * len(xb)
        correct += (logits.argmax(axis=1) == yb).sum()
    return losses / len(x), correct / len(x)


def augment_images(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Label-preserving brightness and two-pixel translations for NCHW images."""
    n, _, height, width = x.shape
    row_shift = rng.integers(-2, 3, size=n)
    col_shift = rng.integers(-2, 3, size=n)
    rows = np.clip(np.arange(height)[None, :, None] - row_shift[:, None, None], 0, height - 1)
    cols = np.clip(np.arange(width)[None, None, :] - col_shift[:, None, None], 0, width - 1)
    moved = x[np.arange(n)[:, None, None], :, rows, cols].transpose(0, 3, 1, 2)
    brightness = rng.uniform(0.85, 1.15, size=(n, 1, 1, 1))
    return np.clip(moved * brightness, -5.0, 5.0)


def train_cnn_epoch(
    model: TrafficSignCNN, x: np.ndarray, y: np.ndarray, optimizer: SGDMomentum | Adam,
    rng: np.random.Generator, batch_size: int, l2: float = 0.0,
) -> tuple[float, float]:
    order = rng.permutation(len(x))
    total_loss = total_correct = total_examples = 0
    params = model.parameters()
    for start in range(0, len(x), batch_size):
        batch = order[start:start + batch_size]
        xb = augment_images(x[batch], rng)
        logits = model.forward(xb)
        loss, grad = softmax_with_cross_entropy(logits, y[batch])
        zero_grad(params)
        model.backward(grad)
        loss += l2_regularization(model.weight_parameters(), l2)
        optimizer.step(params)
        total_loss += loss * len(batch)
        total_correct += (logits.argmax(axis=1) == y[batch]).sum()
        total_examples += len(batch)
    return total_loss / total_examples, total_correct / total_examples


def evaluate_cnn(model: TrafficSignCNN, x: np.ndarray, y: np.ndarray,
                 batch_size: int = 128) -> tuple[float, float]:
    losses, correct = 0.0, 0
    for start in range(0, len(x), batch_size):
        xb, yb = x[start:start + batch_size], y[start:start + batch_size]
        logits = model.forward(xb)
        loss, _ = softmax_with_cross_entropy(logits, yb)
        losses += loss * len(xb)
        correct += (logits.argmax(axis=1) == yb).sum()
    return losses / len(x), correct / len(x)
