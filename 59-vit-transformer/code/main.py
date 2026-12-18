"""Vision transformer encoder implemented from scratch with NumPy.

The model follows the ViT-Base/16 recipe: split a 224x224 RGB image into
16x16 patches, project each patch to 768 dimensions, prepend a learned CLS
token, and add a fixed 2D sinusoidal position signal. Twelve pre-LayerNorm
transformer blocks with twelve attention heads then contextualize the token
sequence. A final LayerNorm produces the contextual tokens, and the CLS row is
the pooled image feature.

The implementation is forward-first and float32-only. A manual backward pass is
included so the gradient-flow tests can prove that the pooled CLS depends on
the patch projection; it is not a general autograd engine or a trainer.
"""

from __future__ import annotations

from functools import lru_cache
from time import perf_counter
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

__all__ = [
    "Module",
    "Conv2d",
    "PatchEmbed",
    "VisionFrontEnd",
    "Linear",
    "LayerNorm",
    "gelu",
    "gelu_grad",
    "MultiHeadSelfAttention",
    "FeedForward",
    "Block",
    "ViT",
    "VisionEncoder",
    "sinusoidal_2d",
    "synthesize_image",
    "demo",
]

_CLS_TOKEN_INDEX = 0
_FIRST_PATCH_INDEX = 1


def _as_float32_nchw(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 4:
        raise ValueError(f"expected a 4-D NCHW input, got shape {x.shape}")
    return x


def _require_input_channels(channels: int, expected: int) -> None:
    if channels != expected:
        raise ValueError(f"expected {expected} input channels, got {channels}")


def _as_float32_token_sequence(x: np.ndarray, hidden: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 3 or x.shape[-1] != hidden or x.shape[1] == 0:
        raise ValueError(
            f"expected (batch, seq, {hidden}) with seq > 0, got {x.shape}"
        )
    return x


def _require_gradient_shape(
    actual: tuple[int, ...], expected: tuple[int, ...]
) -> None:
    if actual != expected:
        raise ValueError(f"expected gradient shape {expected}, got {actual}")


class Module:
    """Minimal callable module with a parameter/gradient surface."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.forward(*args, **kwargs)

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError(f"{type(self).__name__} does not implement forward()")

    def parameters(self) -> list[np.ndarray]:
        return []

    def num_parameters(self) -> int:
        return sum(int(parameter.size) for parameter in self.parameters())

    def zero_grad(self) -> None:
        return None


class Conv2d(Module):
    """Valid 2D convolution with no padding, stored as NCHW.

    Weight layout is ``(out_channels, in_channels, kernel, kernel)``, matching
    the PyTorch convention. Setting ``stride`` equal to ``kernel_size`` makes
    non-overlapping patches, which is the ViT patch projection.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int | None = None,
        seed: int = 0,
    ) -> None:
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("in_channels and out_channels must be positive")
        if kernel_size <= 0:
            raise ValueError("kernel_size must be positive")
        if stride is not None and stride <= 0:
            raise ValueError("stride must be positive")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = kernel_size if stride is None else stride

        rng = np.random.default_rng(seed)
        self.weight = rng.normal(
            0.0,
            0.02,
            size=(out_channels, in_channels, kernel_size, kernel_size),
        ).astype(np.float32)
        self.bias = np.zeros(out_channels, dtype=np.float32)
        self.weight_grad = np.zeros_like(self.weight)
        self.bias_grad = np.zeros_like(self.bias)
        self._columns: np.ndarray | None = None
        self._input_shape: tuple[int, int, int, int] | None = None
        self._out_shape: tuple[int, int, int, int] | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = _as_float32_nchw(x)
        batch, channels, height, width = x.shape
        _require_input_channels(channels, self.in_channels)
        kernel = self.kernel_size
        if height < kernel or width < kernel:
            raise ValueError(
                f"input {height}x{width} is smaller than kernel {kernel}x{kernel}"
            )

        out_h = (height - kernel) // self.stride + 1
        out_w = (width - kernel) // self.stride + 1
        columns = self._im2col(x, out_h, out_w)
        projected = columns @ self.weight.reshape(self.out_channels, -1).T
        projected += self.bias

        self._columns = columns
        self._input_shape = x.shape
        self._out_shape = (batch, self.out_channels, out_h, out_w)
        return projected.reshape(
            batch, out_h, out_w, self.out_channels
        ).transpose(0, 3, 1, 2)

    def _im2col(
        self, x: np.ndarray, out_h: int, out_w: int
    ) -> np.ndarray:
        batch, channels, _, _ = x.shape
        kernel = self.kernel_size
        windows = sliding_window_view(x, (kernel, kernel), axis=(2, 3))
        windows = windows[:, :, :: self.stride, :: self.stride]
        return windows.transpose(0, 2, 3, 1, 4, 5).reshape(
            batch, out_h * out_w, channels * kernel * kernel
        )

    def _col2im(
        self,
        dcolumns: np.ndarray,
        input_shape: tuple[int, int, int, int],
        out_h: int,
        out_w: int,
    ) -> np.ndarray:
        batch = input_shape[0]
        kernel = self.kernel_size
        if self.stride == kernel:
            dx = np.zeros(input_shape, dtype=np.float32)
            patched = dcolumns.reshape(
                batch, out_h, out_w, self.in_channels, kernel, kernel
            ).transpose(0, 3, 1, 4, 2, 5).reshape(
                batch,
                self.in_channels,
                out_h * kernel,
                out_w * kernel,
            )
            dx[:, :, : out_h * kernel, : out_w * kernel] = patched
            return dx
        dcolumns = dcolumns.reshape(
            batch, out_h, out_w, self.in_channels, kernel, kernel
        ).transpose(0, 3, 1, 2, 4, 5)
        dx = np.zeros(input_shape, dtype=np.float32)
        for kh in range(kernel):
            for kw in range(kernel):
                dx[
                    :,
                    :,
                    kh : kh + out_h * self.stride : self.stride,
                    kw : kw + out_w * self.stride : self.stride,
                ] += dcolumns[:, :, :, :, kh, kw]
        return dx

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if self._columns is None or self._input_shape is None or self._out_shape is None:
            raise RuntimeError("forward() must run before backward()")
        input_shape = self._input_shape
        out_shape = self._out_shape
        dout = np.asarray(dout, dtype=np.float32)
        _require_gradient_shape(dout.shape, out_shape)

        batch, _, out_h, out_w = out_shape
        flat = dout.transpose(0, 2, 3, 1).reshape(
            batch * out_h * out_w, self.out_channels
        )
        columns = self._columns.reshape(batch * out_h * out_w, -1)
        self.weight_grad += (flat.T @ columns).reshape(self.weight.shape)
        self.bias_grad += flat.sum(axis=0)

        raw_dcolumns = flat @ self.weight.reshape(self.out_channels, -1)
        return self._col2im(raw_dcolumns, input_shape, out_h, out_w)

    def parameters(self) -> list[np.ndarray]:
        return [self.weight, self.bias]

    def zero_grad(self) -> None:
        self.weight_grad.fill(0.0)
        self.bias_grad.fill(0.0)


class PatchEmbed(Module):
    """Project an NCHW image into ``(batch, num_patches, hidden)`` tokens."""

    def __init__(
        self,
        in_channels: int = 3,
        hidden: int = 768,
        patch_size: int = 16,
        seed: int = 0,
    ) -> None:
        if in_channels <= 0 or hidden <= 0:
            raise ValueError("in_channels and hidden must be positive")
        if patch_size <= 0:
            raise ValueError("patch_size must be positive")

        self.in_channels = in_channels
        self.hidden = hidden
        self.patch_size = patch_size
        self.proj = Conv2d(
            in_channels,
            hidden,
            kernel_size=patch_size,
            stride=patch_size,
            seed=seed,
        )
        self._grid: tuple[int, int] | None = None

    def grid_shape(self, height: int, width: int) -> tuple[int, int]:
        if height <= 0 or width <= 0:
            raise ValueError("height and width must be positive")
        if height % self.patch_size != 0:
            raise ValueError(
                f"input height {height} is not divisible by patch size {self.patch_size}"
            )
        if width % self.patch_size != 0:
            raise ValueError(
                f"input width {width} is not divisible by patch size {self.patch_size}"
            )
        return height // self.patch_size, width // self.patch_size

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = _as_float32_nchw(x)
        batch, _, height, width = x.shape
        grid_h, grid_w = self.grid_shape(height, width)
        projected = self.proj(x)
        self._grid = (grid_h, grid_w)
        return projected.transpose(0, 2, 3, 1).reshape(
            batch, grid_h * grid_w, self.hidden
        )

    def backward(self, dtokens: np.ndarray) -> np.ndarray:
        if self._grid is None:
            raise RuntimeError("forward() must run before backward()")
        grid_h, grid_w = self._grid
        dtokens = np.asarray(dtokens, dtype=np.float32)
        if dtokens.ndim != 3 or dtokens.shape[1:] != (grid_h * grid_w, self.hidden):
            raise ValueError(
                f"expected gradient shape (batch, {grid_h * grid_w}, {self.hidden}), "
                f"got {dtokens.shape}"
            )
        dpatches = dtokens.reshape(
            dtokens.shape[0], grid_h, grid_w, self.hidden
        ).transpose(0, 3, 1, 2)
        return self.proj.backward(dpatches)

    def parameters(self) -> list[np.ndarray]:
        return self.proj.parameters()

    def zero_grad(self) -> None:
        self.proj.zero_grad()


def _positive_int(value: int, name: str) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, (int, np.integer))
        or int(value) <= 0
    ):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _sinusoidal_1d(positions: np.ndarray, dim: int, base: float) -> np.ndarray:
    """Standard 1D sin/cos table with a sin/cos pair per frequency."""
    if dim <= 0 or dim % 2 != 0:
        raise ValueError("dim must be a positive even number")
    frequencies = np.exp(-np.log(base) * np.arange(0, dim, 2) / dim)
    angles = positions.astype(np.float64)[:, None] * frequencies[None, :]
    table = np.empty((positions.shape[0], dim), dtype=np.float64)
    table[:, 0::2] = np.sin(angles)
    table[:, 1::2] = np.cos(angles)
    return table


def sinusoidal_2d(
    grid_h: int,
    grid_w: int,
    dim: int,
    base: float = 10_000.0,
) -> np.ndarray:
    """Build a fixed row-major 2D sinusoidal table of shape ``(h*w, dim)``.

    The first ``dim // 2`` channels encode the row with a 1D sin/cos table; the
    remaining channels encode the column. Each frequency contributes one
    adjacent sin/cos pair, so every token has the same L2 norm,
    ``sqrt(dim / 2)``.
    """
    grid_h = _positive_int(grid_h, "grid_h")
    grid_w = _positive_int(grid_w, "grid_w")
    dim = _positive_int(dim, "dim")
    if dim % 4 != 0:
        raise ValueError("dim must be a positive multiple of 4")
    if not np.isfinite(base) or base <= 0.0:
        raise ValueError("base must be finite and positive")

    row_dim = dim // 2
    col_dim = dim - row_dim
    rows = _sinusoidal_1d(np.arange(grid_h), row_dim, base)
    cols = _sinusoidal_1d(np.arange(grid_w), col_dim, base)
    row_part = np.repeat(rows, grid_w, axis=0)
    col_part = np.tile(cols, (grid_h, 1))
    return np.concatenate((row_part, col_part), axis=1).astype(np.float32)


class VisionFrontEnd(Module):
    """Patch projection, 2D position addition, and CLS prepend."""

    def __init__(
        self,
        patch_size: int = 16,
        hidden: int = 768,
        in_channels: int = 3,
        seed: int = 0,
    ) -> None:
        if hidden <= 0 or hidden % 4 != 0:
            raise ValueError("hidden must be a positive multiple of 4")
        if patch_size <= 0:
            raise ValueError("patch_size must be positive")
        if in_channels <= 0:
            raise ValueError("in_channels must be positive")

        self.patch_size = patch_size
        self.hidden = hidden
        self.in_channels = in_channels
        self.patch_embed = PatchEmbed(
            in_channels=in_channels,
            hidden=hidden,
            patch_size=patch_size,
            seed=seed,
        )
        cls_rng = np.random.default_rng(seed + 1)
        self.cls_token = cls_rng.normal(
            0.0, 0.02, size=(1, 1, hidden)
        ).astype(np.float32)
        self.cls_token_grad = np.zeros_like(self.cls_token)
        self._token_shape: tuple[int, int, int] | None = None

    @lru_cache(maxsize=8)
    def _position_table(self, grid_h: int, grid_w: int) -> np.ndarray:
        table = sinusoidal_2d(grid_h, grid_w, self.hidden)
        table.setflags(write=False)
        return table

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = _as_float32_nchw(x)
        batch, channels, height, width = x.shape
        _require_input_channels(channels, self.in_channels)

        grid_h, grid_w = self.patch_embed.grid_shape(height, width)
        patch_tokens = self.patch_embed(x)
        positions = self._position_table(grid_h, grid_w)
        patch_tokens = patch_tokens + positions[None, :, :]
        cls = np.broadcast_to(self.cls_token, (batch, 1, self.hidden))
        tokens = np.concatenate((cls, patch_tokens), axis=1)
        self._token_shape = (batch, 1 + grid_h * grid_w, self.hidden)
        return tokens

    def backward(self, dtokens: np.ndarray) -> np.ndarray:
        if self._token_shape is None:
            raise RuntimeError("forward() must run before backward()")
        dtokens = np.asarray(dtokens, dtype=np.float32)
        _require_gradient_shape(dtokens.shape, self._token_shape)
        dpatches = dtokens[:, _FIRST_PATCH_INDEX:, :]
        self.cls_token_grad += dtokens[
            :, _CLS_TOKEN_INDEX, :
        ].sum(axis=0).reshape(1, 1, self.hidden)
        return self.patch_embed.backward(dpatches)

    def parameters(self) -> list[np.ndarray]:
        return self.patch_embed.parameters() + [self.cls_token]

    def zero_grad(self) -> None:
        self.patch_embed.zero_grad()
        self.cls_token_grad.fill(0.0)


_GELU_SQRT_2_OVER_PI = np.float32(np.sqrt(2.0 / np.pi))
_GELU_CUBIC_COEFFICIENT = np.float32(0.044715)


def _gelu_tanh_inner(values: np.ndarray) -> np.ndarray:
    inner = np.asarray(np.multiply(values, values), dtype=np.float32)
    inner *= values
    inner *= _GELU_CUBIC_COEFFICIENT
    inner += values
    inner *= _GELU_SQRT_2_OVER_PI
    np.tanh(inner, out=inner)
    return inner


def _gelu_with_tanh(
    x: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(x, dtype=np.float32)
    tanh_inner = _gelu_tanh_inner(values)
    output = np.asarray(tanh_inner + np.float32(1.0), dtype=np.float32)
    output *= values
    output *= np.float32(0.5)
    return output.astype(np.float32, copy=False), tanh_inner


def _gelu_grad_from_tanh(
    x: np.ndarray, tanh_inner: np.ndarray
) -> np.ndarray:
    values = np.asarray(x, dtype=np.float32)
    tanh_values = np.asarray(tanh_inner, dtype=np.float32)
    result = np.asarray(
        np.float32(1.0) - tanh_values * tanh_values, dtype=np.float32
    )
    result *= values
    result *= np.float32(0.5)
    result *= _GELU_SQRT_2_OVER_PI
    factor = np.asarray(np.multiply(values, values), dtype=np.float32)
    factor *= np.float32(3.0 * 0.044715)
    factor += np.float32(1.0)
    result *= factor
    result += np.float32(0.5) * (np.float32(1.0) + tanh_values)
    return result.astype(np.float32, copy=False)


def gelu(x: np.ndarray) -> np.ndarray:
    """Tanh approximation of GELU, differentiable without SciPy."""
    return _gelu_with_tanh(x)[0]


def gelu_grad(x: np.ndarray) -> np.ndarray:
    """Derivative of :func:`gelu` with respect to its input."""
    values = np.asarray(x, dtype=np.float32)
    return _gelu_grad_from_tanh(values, _gelu_tanh_inner(values))


class Linear(Module):
    """Affine projection ``y = x @ weight.T + bias`` with manual gradients."""

    def __init__(self, in_features: int, out_features: int, seed: int = 0) -> None:
        if in_features <= 0 or out_features <= 0:
            raise ValueError("in_features and out_features must be positive")
        self.in_features = in_features
        self.out_features = out_features
        rng = np.random.default_rng(seed)
        self.weight = rng.normal(
            0.0, 0.02, size=(out_features, in_features)
        ).astype(np.float32)
        self.bias = np.zeros(out_features, dtype=np.float32)
        self.weight_grad = np.zeros_like(self.weight)
        self.bias_grad = np.zeros_like(self.bias)
        self._x: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError(
                f"expected last dimension {self.in_features}, got {x.shape}"
            )
        self._x = x
        return x @ self.weight.T + self.bias

    def backward(self, dy: np.ndarray) -> np.ndarray:
        if self._x is None:
            raise RuntimeError("forward() must run before backward()")
        dy = np.asarray(dy, dtype=np.float32)
        expected = (*self._x.shape[:-1], self.out_features)
        _require_gradient_shape(dy.shape, expected)
        x_flat = self._x.reshape(-1, self.in_features)
        dy_flat = dy.reshape(-1, self.out_features)
        self.weight_grad += dy_flat.T @ x_flat
        self.bias_grad += dy_flat.sum(axis=0)
        return (dy @ self.weight).reshape(self._x.shape)

    def parameters(self) -> list[np.ndarray]:
        return [self.weight, self.bias]

    def zero_grad(self) -> None:
        self.weight_grad.fill(0.0)
        self.bias_grad.fill(0.0)


class LayerNorm(Module):
    """Layer normalization over the last axis with affine parameters."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        if eps <= 0.0:
            raise ValueError("eps must be positive")
        self.dim = dim
        self.eps = eps
        self.gamma = np.ones(dim, dtype=np.float32)
        self.beta = np.zeros(dim, dtype=np.float32)
        self.gamma_grad = np.zeros_like(self.gamma)
        self.beta_grad = np.zeros_like(self.beta)
        self._xhat: np.ndarray | None = None
        self._inv_std: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.ndim < 1 or x.shape[-1] != self.dim:
            raise ValueError(f"expected last dimension {self.dim}, got {x.shape}")
        mean = x.mean(axis=-1, keepdims=True)
        centered = x - mean
        variance = (centered**2).mean(axis=-1, keepdims=True)
        inv_std = 1.0 / np.sqrt(variance + self.eps)
        xhat = centered * inv_std
        self._xhat = xhat
        self._inv_std = inv_std
        return self.gamma * xhat + self.beta

    def backward(self, dy: np.ndarray) -> np.ndarray:
        if self._xhat is None or self._inv_std is None:
            raise RuntimeError("forward() must run before backward()")
        dy = np.asarray(dy, dtype=np.float32)
        _require_gradient_shape(dy.shape, self._xhat.shape)
        axes = tuple(range(dy.ndim - 1))
        self.gamma_grad += (dy * self._xhat).sum(axis=axes)
        self.beta_grad += dy.sum(axis=axes)
        dxhat = dy * self.gamma
        dx = (self._inv_std / self.dim) * (
            self.dim * dxhat
            - dxhat.sum(axis=-1, keepdims=True)
            - self._xhat * (dxhat * self._xhat).sum(axis=-1, keepdims=True)
        )
        return dx

    def parameters(self) -> list[np.ndarray]:
        return [self.gamma, self.beta]

    def zero_grad(self) -> None:
        self.gamma_grad.fill(0.0)
        self.beta_grad.fill(0.0)


class MultiHeadSelfAttention(Module):
    """Bidirectional multi-head self-attention with a fused QKV projection."""

    def __init__(self, hidden: int, heads: int, seed: int = 0) -> None:
        if hidden <= 0 or heads <= 0:
            raise ValueError("hidden and heads must be positive")
        if hidden % heads != 0:
            raise ValueError(
                f"hidden={hidden} must be divisible by heads={heads}"
            )
        self.hidden = hidden
        self.heads = heads
        self.head_dim = hidden // heads
        self.scale = float(self.head_dim) ** -0.5
        self.qkv = Linear(hidden, 3 * hidden, seed=seed)
        self.proj = Linear(hidden, hidden, seed=seed + 1)
        self._q: np.ndarray | None = None
        self._k: np.ndarray | None = None
        self._v: np.ndarray | None = None
        self._probs: np.ndarray | None = None

    def forward_with_weights(
        self, x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        x = _as_float32_token_sequence(x, self.hidden)
        batch, seq, _ = x.shape
        qkv = self.qkv.forward(x)
        qkv = qkv.reshape(batch, seq, 3, self.heads, self.head_dim).transpose(
            2, 0, 3, 1, 4
        )
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = (q @ k.transpose(0, 1, 3, 2)) * self.scale
        scores -= scores.max(axis=-1, keepdims=True)
        np.exp(scores, out=scores)
        scores /= scores.sum(axis=-1, keepdims=True)
        probs = scores
        context = (probs @ v).transpose(0, 2, 1, 3).reshape(batch, seq, self.hidden)
        out = self.proj.forward(context)

        self._q, self._k, self._v, self._probs = q, k, v, probs
        return out, probs

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self.forward_with_weights(x)[0]

    def backward(self, dy: np.ndarray) -> np.ndarray:
        if (
            self._q is None
            or self._k is None
            or self._v is None
            or self._probs is None
        ):
            raise RuntimeError("forward() must run before backward()")
        d_context = self.proj.backward(dy)
        batch, seq, _ = d_context.shape
        d_context = d_context.reshape(
            batch, seq, self.heads, self.head_dim
        ).transpose(0, 2, 1, 3)

        d_probs = d_context @ self._v.transpose(0, 1, 3, 2)
        d_v = self._probs.transpose(0, 1, 3, 2) @ d_context
        d_scores = self._probs * (
            d_probs - (d_probs * self._probs).sum(axis=-1, keepdims=True)
        )
        d_q = (d_scores @ self._k) * self.scale
        d_k = (d_scores.transpose(0, 1, 3, 2) @ self._q) * self.scale

        def flatten_heads(value: np.ndarray) -> np.ndarray:
            return value.transpose(0, 2, 1, 3).reshape(batch, seq, self.hidden)

        d_qkv = np.concatenate(
            (flatten_heads(d_q), flatten_heads(d_k), flatten_heads(d_v)), axis=-1
        )
        return self.qkv.backward(d_qkv)

    def parameters(self) -> list[np.ndarray]:
        return self.qkv.parameters() + self.proj.parameters()

    def zero_grad(self) -> None:
        self.qkv.zero_grad()
        self.proj.zero_grad()


class FeedForward(Module):
    """4x-expansion GELU MLP used inside each transformer block."""

    def __init__(
        self, hidden: int, expansion: int = 4, seed: int = 0
    ) -> None:
        if hidden <= 0 or expansion <= 0:
            raise ValueError("hidden and expansion must be positive")
        self.hidden = hidden
        self.expansion = expansion
        self.fc1 = Linear(hidden, expansion * hidden, seed=seed)
        self.fc2 = Linear(expansion * hidden, hidden, seed=seed + 1)
        self._pre_activation: np.ndarray | None = None
        self._gelu_tanh: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._pre_activation = self.fc1.forward(x)
        activated, self._gelu_tanh = _gelu_with_tanh(self._pre_activation)
        return self.fc2.forward(activated)

    def backward(self, dy: np.ndarray) -> np.ndarray:
        if self._pre_activation is None or self._gelu_tanh is None:
            raise RuntimeError("forward() must run before backward()")
        d_activated = self.fc2.backward(dy)
        d_pre = d_activated * _gelu_grad_from_tanh(
            self._pre_activation, self._gelu_tanh
        )
        return self.fc1.backward(d_pre)

    def parameters(self) -> list[np.ndarray]:
        return self.fc1.parameters() + self.fc2.parameters()

    def zero_grad(self) -> None:
        self.fc1.zero_grad()
        self.fc2.zero_grad()


class Block(Module):
    """Pre-LN transformer block: attention residual, then FFN residual."""

    def __init__(
        self,
        hidden: int,
        heads: int,
        expansion: int = 4,
        seed: int = 0,
    ) -> None:
        self.hidden = hidden
        self.norm1 = LayerNorm(hidden)
        self.attn = MultiHeadSelfAttention(hidden, heads, seed=seed)
        self.norm2 = LayerNorm(hidden)
        self.ffn = FeedForward(hidden, expansion=expansion, seed=seed + 1)

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 3 or x.shape[-1] != self.hidden:
            raise ValueError(
                f"expected (batch, seq, {self.hidden}), got {x.shape}"
            )
        attn_out = self.attn.forward(self.norm1.forward(x))
        after_attn = x + attn_out
        ffn_out = self.ffn.forward(self.norm2.forward(after_attn))
        return after_attn + ffn_out

    def backward(self, dy: np.ndarray) -> np.ndarray:
        d_ffn = self.ffn.backward(dy)
        d_after_attn = dy + self.norm2.backward(d_ffn)
        d_attn = self.attn.backward(d_after_attn)
        return d_after_attn + self.norm1.backward(d_attn)

    def parameters(self) -> list[np.ndarray]:
        return (
            self.norm1.parameters()
            + self.attn.parameters()
            + self.norm2.parameters()
            + self.ffn.parameters()
        )

    def zero_grad(self) -> None:
        self.norm1.zero_grad()
        self.attn.zero_grad()
        self.norm2.zero_grad()
        self.ffn.zero_grad()


class ViT(Module):
    """Stack of pre-LN blocks followed by a final LayerNorm."""

    def __init__(
        self,
        hidden: int = 768,
        depth: int = 12,
        heads: int = 12,
        expansion: int = 4,
        seed: int = 0,
    ) -> None:
        if hidden <= 0:
            raise ValueError("hidden must be positive")
        if depth <= 0:
            raise ValueError("depth must be positive")
        self.hidden = hidden
        self.depth = depth
        self.blocks = [
            Block(hidden, heads, expansion=expansion, seed=seed + 1000 + index)
            for index in range(depth)
        ]
        self.norm = LayerNorm(hidden)
        self.cls_history: list[np.ndarray] = []

    def forward(self, tokens: np.ndarray) -> np.ndarray:
        x = _as_float32_token_sequence(tokens, self.hidden)
        history: list[np.ndarray] = []
        for block in self.blocks:
            x = block.forward(x)
            history.append(x[:, _CLS_TOKEN_INDEX, :].copy())
        out = self.norm.forward(x)
        history.append(out[:, _CLS_TOKEN_INDEX, :].copy())
        self.cls_history = history
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        d_tokens = self.norm.backward(dout)
        for block in reversed(self.blocks):
            d_tokens = block.backward(d_tokens)
        return d_tokens

    def parameters(self) -> list[np.ndarray]:
        parameters: list[np.ndarray] = []
        for block in self.blocks:
            parameters.extend(block.parameters())
        parameters.extend(self.norm.parameters())
        return parameters

    def zero_grad(self) -> None:
        for block in self.blocks:
            block.zero_grad()
        self.norm.zero_grad()


class VisionEncoder(Module):
    """Patch front end wired to the ViT stack, returning tokens and CLS."""

    def __init__(
        self,
        patch_size: int = 16,
        hidden: int = 768,
        depth: int = 12,
        heads: int = 12,
        expansion: int = 4,
        in_channels: int = 3,
        seed: int = 0,
    ) -> None:
        self.hidden = hidden
        self.front_end = VisionFrontEnd(
            patch_size=patch_size,
            hidden=hidden,
            in_channels=in_channels,
            seed=seed,
        )
        self.vit = ViT(
            hidden=hidden,
            depth=depth,
            heads=heads,
            expansion=expansion,
            seed=seed,
        )
        self._tokens: np.ndarray | None = None

    def forward(
        self, image: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        embedded = self.front_end.forward(image)
        tokens = self.vit.forward(embedded)
        self._tokens = tokens
        return tokens, tokens[:, _CLS_TOKEN_INDEX, :]

    def backward(self, d_pooled: np.ndarray) -> np.ndarray:
        if self._tokens is None:
            raise RuntimeError("forward() must run before backward()")
        d_pooled = np.asarray(d_pooled, dtype=np.float32)
        if d_pooled.shape != (self._tokens.shape[0], self.hidden):
            raise ValueError(
                f"expected pooled gradient shape "
                f"{(self._tokens.shape[0], self.hidden)}, got {d_pooled.shape}"
            )
        d_tokens = np.zeros_like(self._tokens)
        d_tokens[:, _CLS_TOKEN_INDEX, :] = d_pooled
        d_embedded = self.vit.backward(d_tokens)
        return self.front_end.backward(d_embedded)

    def parameters(self) -> list[np.ndarray]:
        return self.front_end.parameters() + self.vit.parameters()

    def zero_grad(self) -> None:
        self.front_end.zero_grad()
        self.vit.zero_grad()


def demo() -> None:
    """Run one fixture through the default ViT-Base/16 encoder."""
    _run_demo(synthesize_image(seed=7), VisionEncoder())


def _run_demo(image: np.ndarray, model: VisionEncoder) -> None:
    started = perf_counter()
    tokens, pooled = model(image)
    elapsed = perf_counter() - started

    print(f"input shape: {image.shape}")
    print(f"output shape: {tokens.shape}")
    print(f"parameters: {model.num_parameters():,}")
    print(f"single forward: {elapsed:.3f} s")
    print("CLS norm by depth:")
    for index in range(0, model.vit.depth, 2):
        norm = float(np.linalg.norm(model.vit.cls_history[index]))
        print(f"  after block {index + 1}: {norm:.6f}")
    final_norm = float(np.linalg.norm(model.vit.cls_history[-1]))
    print(f"  after final LayerNorm: {final_norm:.6f}")
    print(f"pooled CLS shape: {pooled.shape}")


def synthesize_image(
    seed: int = 0,
    size: int = 224,
    in_channels: int = 3,
) -> np.ndarray:
    """Return a deterministic ``(1, C, size, size)`` float32 fixture in [0, 1)."""
    if size <= 0 or in_channels <= 0:
        raise ValueError("size and in_channels must be positive")
    rng = np.random.default_rng(seed)
    image = rng.random((size, size, in_channels), dtype=np.float32)
    return image.transpose(2, 0, 1)[None, :, :, :]


if __name__ == "__main__":
    demo()
