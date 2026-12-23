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
