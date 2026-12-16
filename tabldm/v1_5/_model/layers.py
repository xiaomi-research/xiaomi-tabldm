# Copyright (C) 2026 Xiaomi Corporation
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Basic neural-network layers: MLP, GLU, softplus, sinusoidal features, RevIN, scaling,
rotary embeddings and RMSNorm."""


from __future__ import annotations


import abc
import math
import torch
import torch.nn.functional as F
from collections.abc import Iterable, Iterator
from typing import Any, cast, Generic, TypeVar, Literal
from torch import Tensor
from torch.nn import Linear, Sequential, GELU, Parameter


from tabldm.v1_5._model.kernels import rms_norm_cast


class ResidualMLP(torch.nn.Module):
    r"""Two-layer MLP with a learned linear residual projection.

    .. math::

        \operatorname{MLP}_2(x) + \operatorname{Linear}(x)

    Args:
        in_channels: The number of input channels.
        hidden_channels: The number of hidden channels in the MLP.
        out_channels: The number of output channels.
        activation: The activation in the MLP.
        bias: Whether to learn additive biases.
    """

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        activation: torch.nn.Module,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {
            "bias": bias,
            "device": device,
            "dtype": dtype,
        }
        self.mlp = Sequential(
            Linear(in_channels, hidden_channels, **factory_kwargs),
            activation,
            Linear(hidden_channels, out_channels, **factory_kwargs),
        )
        self.res = Linear(in_channels, out_channels, **factory_kwargs)

    def forward(self, x: Tensor) -> Tensor:
        r"""The forward pass.

        Args:
            x: The tensor.
        """
        return self.mlp(x) + self.res(x)


class SwiGLU(torch.nn.Module):
    r""":math:`\mathrm{FFN}_{\mathrm{SwiGLU}}` block from the `"GLU Variants
    Improve Transformer" <https://arxiv.org/abs/2002.05202>`_ paper.

    .. math::

        W_{\mathrm{down}}(
            \operatorname{Swish}_1(W_{\mathrm{gate}} x + b_{\mathrm{gate}})
            \otimes
            (W_{\mathrm{up}} x + b_{\mathrm{up}})
        ) + b_{\mathrm{down}}

    Args:
        channels: The number of input and output channels.
        hidden_channels: The hidden channels of the gate and up projections.
        bias: If set to ``False``, the module will not learn an additive bias.
    """

    def __init__(
        self,
        channels: int,
        hidden_channels: int,
        bias: bool = True,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.up_lin = Linear(
            channels, hidden_channels, bias=bias, **factory_kwargs
        )
        self.gate_lin = Linear(
            channels, hidden_channels, bias=bias, **factory_kwargs
        )
        self.down_lin = Linear(
            hidden_channels, channels, bias=bias, **factory_kwargs
        )

    def forward(self, x: Tensor) -> Tensor:
        r"""The forward pass.

        Args:
            x: The tensor.
        """
        value = self.up_lin(x)
        gate = F.silu(self.gate_lin(x))
        return self.down_lin(gate * value)


class SoftplusScale(torch.nn.Module):
    r"""Apply a learned positive scale to the final input dimension.

    Each channel is multiplied by a positive factor parametrized as
    ``multiplier * softplus(weight)``.

    Args:
        channels: The number of input and output channels.
        multiplier: The fixed multiplier applied to every learned factor.
        weight_init: The initial values of ``weight``.
        dtype: The parameter dtype.
    """

    def __init__(
        self,
        channels: int,
        multiplier: float = 1.0,
        weight_init: float = 0.0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()

        self.multiplier = multiplier
        self.weight = torch.nn.Parameter(
            data=torch.full(
                size=(channels,),
                fill_value=weight_init,
                device=device,
                dtype=dtype,
            )
        )

    def forward(self, tensor: Tensor) -> Tensor:
        r"""The forward pass.

        Args:
            tensor: The input tensor.
        """
        scale = self.multiplier * F.softplus(self.weight.float())
        return tensor * scale.to(tensor.dtype)


class SinusoidalEmbedding(torch.nn.Module):
    r"""Sinusoidal positional embedding from the
    `"Attention Is All You Need" <https://arxiv.org/abs/1706.03762>`_ paper.

    Args:
        theta: The base used to compute positional frequencies.
    """  # noqa: D205

    def __init__(self, theta: float = 10_000) -> None:
        super().__init__()
        self.theta = theta

    def forward(self, x: Tensor, pos: Tensor | None = None) -> Tensor:
        """The forward pass.

        Args:
            x: Tensor with shape ``[..., S, C]``, where ``S`` is the sequence
                length and ``C`` is the number of channels.
            pos: Optional position indices with shape ``[..., S]``.
        """
        *_, S, C = x.size()
        if pos is None:
            pos = torch.arange(S, device=x.device, dtype=torch.float32)
        pos = pos.float().unsqueeze(-1)
        freq = torch.arange(0, C, 2, device=x.device, dtype=torch.float32)
        freq = (freq * (-math.log(self.theta) / C)).exp()
        angle = pos * freq  # [..., S, C // 2]
        embedding = torch.stack([angle.sin(), angle.cos()], dim=-1)
        embedding = embedding.flatten(-2)[..., :C]  # [..., S, C]
        return x + embedding.to(x.dtype)


class RevIN(torch.nn.Module):
    r"""Reversible instance normalization from the
    `"Reversible Instance Normalization for Accurate Time-Series Forecasting
    against Distribution Shift" <https://openreview.net/forum?id=cGDAkQo1C0p>`_
    paper.

    Args:
        affine_channels: The number of channels for learned affine parameters.
            If ``None``, no affine transformation is applied.
        eps: The value added to the supplied scale for numerical stability.
    """  # noqa: D205

    def __init__(
        self,
        affine_channels: int | None = None,
        eps: float = 1e-5,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        self.eps = eps

        self.weight = self.bias = None
        if affine_channels is not None:
            self.weight = torch.nn.Parameter(
                torch.ones(affine_channels, 1, **factory_kwargs)
            )
            self.bias = torch.nn.Parameter(
                torch.zeros(affine_channels, 1, **factory_kwargs)
            )

    @staticmethod
    def stats(
        x: Tensor,  # [..., R, D]
        mask: Tensor | None = None,  # [..., R, D]
        correction: int = 1,
    ) -> tuple[Tensor, Tensor]:  # [..., R, 1]
        """Compute mean and standard deviation over the final dimension.

        NaNs and masked values are excluded. Mean and standard deviation
        are computed and returned in
        :external+torch:ref:`torch.float64 <dtype-doc>`.

        Args:
            x: Tensor with shape ``[..., R, D]``.
            mask: Boolean mask with shape ``[..., R, D]``. Values marked
                ``True`` are excluded.
            correction: Difference between the sample size and sample degrees
                of freedom.

        Returns:
            Mean and standard deviation with shape ``[..., R, 1]``.
        """
        if mask is not None:
            x = x.masked_fill(mask, torch.nan)

        x = x.double()
        mean = x.nanmean(dim=-1, keepdim=True)
        var = (x - mean).square().nanmean(dim=-1, keepdim=True)
        if correction != 0:
            count = (~x.isnan()).sum(dim=-1, keepdim=True)
            var = var * (count.double() / (count - correction).clamp(min=1))
        std = var.sqrt()

        mask = mean.isnan()
        return mean.masked_fill(mask, 0.0), std.masked_fill(mask, 1.0)

    @staticmethod
    @torch.no_grad()
    def running_stats(
        x: Tensor,  # [..., R, D]
        mask: Tensor | None = None,  # [..., R, D]
        state: tuple[Tensor, Tensor, Tensor] | None = None,
        correction: int = 1,
    ) -> tuple[Tensor, Tensor, Tensor]:  # [..., R, 1]
        """Compute cumulative statistics over patched sequences.

        NaNs and masked values are excluded. Mean and standard deviation
        are computed and returned in
        :external+torch:ref:`torch.float64 <dtype-doc>`.

        Args:
            x: Tensor with shape ``[..., R, D]``.
            mask: Boolean mask with shape ``[..., R, D]``. Values marked
                ``True`` are excluded.
            state: Previous mean, standard deviation, and count for streaming
                statistics.
            correction: Degrees of freedom subtracted from the observed count.

        Returns:
            Cumulative mean, standard deviation, and observed count for the
            supplied sequence, each with shape ``[..., R, 1]``.
        """
        D = x.size(-1)
        mask = x.isnan() if mask is None else x.isnan() | mask
        x = x.masked_fill(mask, 0).double()

        if x.size(-2) == 1:
            count = (~mask).sum(dim=-1, keepdim=True)
            mean = x.sum(dim=-1, keepdim=True) / count.clamp(min=1)
            m2 = (x - mean).square()
            m2 = m2.masked_fill(mask, 0).sum(dim=-1, keepdim=True)
        else:
            mask = mask.flatten(-2)  # [..., R * D]
            x = x.flatten(-2)  # [..., R * D]
            count = (~mask).cumsum(dim=-1)
            mean = x.cumsum(dim=-1) / count.clamp(min=1)

            # Welford increments accumulate squared deviations over time.
            prev = torch.nn.functional.pad(mean[..., :-1], (1, 0))
            inc = ((x - prev) * (x - mean)).masked_fill(mask, 0)
            m2 = inc.cumsum(dim=-1)

            # Keep statistics at the final value of each patch.
            count = count[..., D - 1 :: D].unsqueeze(-1).clone()
            mean = mean[..., D - 1 :: D].unsqueeze(-1).clone()
            m2 = m2[..., D - 1 :: D].unsqueeze(-1)

        if state is not None:
            state_mean, state_std, state_count = state
            state_mean = state_mean[..., -1:, :]
            state_std = state_std[..., -1:, :]
            state_count = state_count[..., -1:, :]

            total_count = state_count + count
            weight = count.double() / total_count.clamp(min=1)
            delta = mean - state_mean
            m2 += state_std.square() * (state_count - correction).clamp(min=1)
            m2 += delta.square() * state_count * weight
            mean = state_mean + delta * weight
            count = total_count

        std = (m2 / (count - correction).clamp(min=1)).clamp(min=0).sqrt()
        return mean, std, count

    def forward(self, x: Tensor, mean: Tensor, scale: Tensor) -> Tensor:
        """The forward pass.

        Args:
            x: Tensor with shape ``[..., R, D]``.
            mean: The mean with shape ``[..., R, 1]``.
            scale: The scale with shape ``[..., R, 1]``.
        """
        mean, scale = mean.to(x.dtype), scale.to(x.dtype)
        out = (x - mean) / (scale + self.eps)
        if self.weight is not None and self.bias is not None:
            out = out * self.weight + self.bias
        return out

    def inverse(self, x: Tensor, mean: Tensor, scale: Tensor) -> Tensor:
        """Invert the forward pass.

        Args:
            x: Tensor with shape ``[..., R, D]``.
            mean: The mean with shape ``[..., R, 1]``.
            scale: The scale with shape ``[..., R, 1]``.
        """
        mean, scale = mean.to(x.dtype), scale.to(x.dtype)
        if self.weight is not None and self.bias is not None:
            x = (x - self.bias) / (self.weight + self.eps * self.eps)
        return x * (scale + self.eps) + mean


class QueryScaling(torch.nn.Module, abc.ABC):
    r"""Base class for query scaling modules in :class:`SDPA`.

    Query scaling modules transform projected query heads before scaled
    dot-product attention. They may use the effective key length to implement
    length-aware temperature scaling while preserving compatibility with
    :func:`torch.nn.functional.scaled_dot_product_attention`.
    """

    def __init__(self) -> None:
        super().__init__()

    @abc.abstractmethod
    def forward(
        self,
        query: Tensor,  # [..., S, H, C]
        *,
        key_len: Tensor | int,  # [..., 1] or [..., S] or scalar
    ) -> Tensor:  # [..., S, H, C]
        r"""The forward pass.

        Args:
            query: The query tensor to scale, with shape ``[..., S, H, C]``.
                ``S`` is the query sequence length, ``H`` is the number of
                attention heads, and ``C`` is the channels per head.
            key_len: The number of valid keys used to scale each query.
                An ``int`` denotes one shared key length for every query.
                A tensor shaped ``[..., 1]`` denotes one key length per batch
                item, shared across all query positions in ``S``.
                A tensor shaped ``[..., S]`` denotes one individual key length
                per query position.

        Returns:
            Tensor with shape ``[..., S, H, C]``.
        """


class QASSMax(QueryScaling):
    r"""Query-Aware Scalable SoftMax (QASSMax).

    This scaling method was introduced in the `"TabICLv2: A better, faster,
    scalable, and open tabular foundation model"
    <https://arxiv.org/abs/2602.11139>`_ paper as a temperature-scaling method
    for attention.

    For a query tensor :math:`q` and key length :math:`n`, this module returns
    a scaled query

    .. math::

        \tilde{q}_{hi} = q_{hi} \cdot
          \mathrm{MLP}_{\mathrm{base}}(\log(\max(n, 1)))_{hi} \cdot
          \left(1 + \tanh(\mathrm{MLP}_{\mathrm{gate}}(q_h)_i)\right),

    where :math:`h` indexes attention heads, :math:`i` indexes head channels,
    :math:`\mathrm{MLP}_{\mathrm{base}}` maps the log key length to per-head,
    per-channel scale factors, and :math:`\mathrm{MLP}_{\mathrm{gate}}` maps
    each per-head query vector to a bounded query-dependent gate.

    Multiplying the query scales the subsequent attention logits while keeping
    the attention computation compatible with standard softmax kernels.
    The length-dependent factor counteracts attention fading as the number of
    keys grows, while the query-dependent gate lets the scale vary across
    queries.

    Args:
        channels: The number of channels per attention head.
        num_heads: The number of query attention heads.
        hidden_channels: The hidden width of the scale and gate MLPs.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int,
        hidden_channels: int = 64,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.scale = Sequential(
            Linear(1, hidden_channels, **factory_kwargs),
            GELU(),
            Linear(hidden_channels, num_heads * channels, **factory_kwargs),
        )
        self.gate = Sequential(
            Linear(channels, hidden_channels, **factory_kwargs),
            GELU(),
            Linear(hidden_channels, channels, **factory_kwargs),
        )

        torch.nn.init.zeros_(cast(Linear, self.gate[-1]).weight)
        torch.nn.init.zeros_(cast(Linear, self.gate[-1]).bias)

    def forward(
        self,
        query: Tensor,  # [..., S, H, C]
        *,
        key_len: Tensor | int,  # [..., 1] or [..., S] or scalar
    ) -> Tensor:  # [..., S, H, C]
        r""":meta private:"""  # noqa: D415
        if isinstance(key_len, Tensor):
            log_key_len = key_len.float().clamp(min=1.0).log().to(query.dtype)
        else:
            one = query.new_ones((), dtype=torch.float32)
            log_key_len = (one * key_len).clamp(min=1.0).log().to(query.dtype)
            log_key_len = log_key_len.view([1] * (query.dim() - 2))
        scale = self.scale(log_key_len.unsqueeze(-1))  # [..., S or 1, H * C]
        scale = scale.unflatten(-1, (query.size(-2), query.size(-1)))
        gate = 1 + self.gate(query).tanh()
        return query * scale * gate


class LogScale(QueryScaling):
    r"""Logarithmic query scaling.

    For a query tensor :math:`q`, effective key length :math:`n`, and learned
    per-head coefficient :math:`a_h`, this module returns a scaled query

    .. math::

        \tilde{q}_{hi} = q_{hi} \cdot a_h \cdot \log(\max(n, 1)),

    where :math:`h` indexes attention heads and :math:`i` indexes head
    channels.

    Each attention head receives an unconstrained coefficient initialized
    independently and uniformly in ``[0, 1)``.

    Args:
        num_heads: The number of query attention heads.
    """

    def __init__(
        self,
        num_heads: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}
        self.head_scale = Parameter(torch.rand((num_heads,), **factory_kwargs))

    def forward(
        self,
        query: Tensor,  # [..., S, H, C]
        *,
        key_len: Tensor | int,  # [..., 1] or [..., S] or scalar
    ) -> Tensor:  # [..., S, H, C]
        r""":meta private:"""  # noqa: D415
        # Avoid a silently wrong result from broadcasting the head dimension.
        if query.size(-2) != self.head_scale.numel():
            raise ValueError(
                "`query.size(-2)` must equal the number of per-head scales "
                f"(got {query.size(-2)} and {self.head_scale.numel()})"
            )
        if isinstance(key_len, Tensor):
            key_len_tensor = key_len.float()
        else:
            key_len_tensor = query.new_full((), key_len, dtype=torch.float32)
        log_key_len = key_len_tensor.clamp(min=1.0).log().to(query.dtype)
        head_scale = self.head_scale.to(query.dtype).reshape(
            *((1,) * (query.dim() - 2)), -1, 1
        )
        return query * log_key_len[..., None, None] * head_scale


class GatedLogScale(LogScale):
    r"""Gated logarithmic query scaling.

    For a query tensor :math:`q`, effective key length :math:`n`, learned
    per-head coefficient :math:`a_h`, and learned gate :math:`g`, this module
    returns

    .. math::

        \tilde{q}_{hi} = q_{hi} \cdot a_h \cdot \log(\max(n, 1))
        \cdot \left(1 + \tanh(g(q_h)_i)\right).

    The multiplicative gate is initialized to one and bounded between zero and
    two. Per-head coefficients are initialized independently and uniformly in
    ``[0, 1)``.

    Args:
        channels: The number of channels per attention head.
        num_heads: The number of query attention heads.
        hidden_channels: The hidden width of the gate MLP.
    """

    def __init__(
        self,
        channels: int,
        num_heads: int,
        hidden_channels: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__(num_heads=num_heads, device=device, dtype=dtype)
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.gate = Sequential(
            Linear(channels, hidden_channels, **factory_kwargs),
            GELU(),
            Linear(hidden_channels, channels, **factory_kwargs),
        )
        torch.nn.init.zeros_(cast(Linear, self.gate[-1]).weight)
        torch.nn.init.zeros_(cast(Linear, self.gate[-1]).bias)

    def forward(
        self,
        query: Tensor,  # [..., S, H, C]
        *,
        key_len: Tensor | int,  # [..., 1] or [..., S] or scalar
    ) -> Tensor:  # [..., S, H, C]
        r""":meta private:"""  # noqa: D415
        query_scaled = super().forward(query=query, key_len=key_len)
        return query_scaled * (1 + self.gate(query).tanh())


# ---- _buffer ----

T = TypeVar("T", bound="Tensor | BufferList[Any]")


class BufferList(torch.nn.Module, Generic[T]):
    """Ordered list of tensors registered as PyTorch module state.

    Args:
        buffers: Tensors and buffer lists to register in order.
    """

    def __init__(
        self,
        buffers: Iterable[T] = (),
    ) -> None:
        super().__init__()
        for index, item in enumerate(buffers):
            if isinstance(item, BufferList):
                self.add_module(str(index), item)
            else:
                self.register_buffer(str(index), item)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        layout = state_dict[f"{prefix}_extra_state"]
        materialized_keys = []
        for index, is_nested in enumerate(layout):
            if is_nested:
                continue
            name = str(index)
            key = f"{prefix}{index}"
            if name not in self._buffers:
                # Some tensor subclasses cannot use empty_like or copy_.
                self.register_buffer(name, state_dict.pop(key).clone())
                materialized_keys.append(key)

        super()._load_from_state_dict(
            state_dict,
            prefix,
            local_metadata,
            strict,
            missing_keys,
            unexpected_keys,
            error_msgs,
        )
        for key in materialized_keys:
            if key in missing_keys:
                missing_keys.remove(key)

    def __getitem__(self, index: int) -> T:
        name = str(index)
        if name in self._modules:
            return cast(T, self.get_submodule(name))
        return cast(T, self.get_buffer(name))

    def __iter__(self) -> Iterator[T]:
        return (self[index] for index in range(len(self)))

    def __len__(self) -> int:
        return len(self._buffers) + len(self._modules)

    def get_extra_state(self) -> tuple[bool, ...]:
        r""":meta private:"""  # noqa: D415
        # Layout of the buffer list in a tuple of booleans.
        # True at positions that hold a nested BufferList rather than a tensor.
        return tuple(str(index) in self._modules for index in range(len(self)))

    def set_extra_state(self, state: object) -> None:
        r""":meta private:"""  # noqa: D415
        for index, is_nested in enumerate(cast(tuple[bool, ...], state)):
            name = str(index)
            if is_nested and name not in self._modules:
                self.add_module(name, BufferList())


# ---- rope ----


class RotaryEmbedding(torch.nn.Module):
    r"""Rotary Positional Embedding (RoPE) from the `"RoFormer: Enhanced
    Transformer with Rotary Position Embedding"
    <https://arxiv.org/abs/2104.09864>`_ paper.

    Args:
        channels: The number of channels per attention head.
        layout: The channel pairing layout. ``"split_half"`` pairs the first
            half of the channels with the second half. ``"interleaved"`` pairs
            adjacent even and odd channels.
        theta: The base frequency used to initialize inverse frequencies.
        requires_grad: Whether inverse frequencies are learnable.
        partial_rotary_factor: The fraction of leading channels to which RoPE
            is applied.
    """

    def __init__(
        self,
        channels: int,
        layout: Literal["split_half", "interleaved"],
        theta: float = 100_000,
        requires_grad: bool = True,
        partial_rotary_factor: float = 1.0,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        factory_kwargs: dict[str, Any] = {"device": device, "dtype": dtype}

        self.layout = layout
        self.channels = channels
        self.rotary_channels = int(channels * partial_rotary_factor)

        if self.channels % 2 != 0:
            raise ValueError(f"'channels' must be even (got {self.channels})")
        if (
            self.rotary_channels < 2
            or self.rotary_channels > channels
            or self.rotary_channels % 2 != 0
        ):
            raise ValueError(
                f"'partial_rotary_factor' must produce an even number between "
                f"2 and {self.channels} (got {self.rotary_channels})"
            )

        arange = torch.arange(0, self.rotary_channels, 2, **factory_kwargs)
        inv_freq = 1.0 / (theta ** (arange / self.rotary_channels))
        self.inv_freq = torch.nn.Parameter(
            inv_freq,
            requires_grad=requires_grad,
        )

    def forward(
        self,
        x: Tensor,  # [..., S, H, C]
        pos: Tensor | None = None,  # [..., S]
    ) -> Tensor:  # [..., S, H, C]
        """The forward pass.

        Args:
            x: Tensor with shape ``[..., S, H, C]``.
                ``S`` is the query sequence length, ``H`` is the number of
                attention heads, and ``C`` is the channels per head.
            pos: Optional position indices with shape ``[..., S]``.

        Returns:
            Tensor with shape ``[..., S, H, C]``.
        """
        if x.size(-1) != self.channels:
            raise ValueError(
                f"Expected {self.channels} channels (got {x.size(-1)})"
            )
        if pos is None:
            pos = torch.arange(
                x.size(-3),
                device=x.device,
                dtype=torch.float32,
            )
        freq = pos.float().unsqueeze(-1) * self.inv_freq  # [..., S, C // 2]
        sin = freq.sin().unsqueeze(-2).to(x.dtype)  # [..., S, 1, C // 2]
        cos = freq.cos().unsqueeze(-2).to(x.dtype)  # [..., S, 1, C // 2]

        rotary = x[..., : self.rotary_channels]
        if self.layout == "interleaved":
            x1, x2 = rotary[..., 0::2], rotary[..., 1::2]
        else:
            assert self.layout == "split_half"
            x1, x2 = rotary.split(sin.size(-1), dim=-1)

        out1 = x1 * cos - x2 * sin
        out2 = x2 * cos + x1 * sin

        if self.layout == "interleaved":
            rotary = torch.stack((out1, out2), dim=-1).flatten(-2)
        else:
            assert self.layout == "split_half"
            rotary = torch.cat((out1, out2), dim=-1)

        if self.rotary_channels == self.channels:
            return rotary
        return torch.cat((rotary, x[..., self.rotary_channels :]), dim=-1)


class RMSNorm(torch.nn.RMSNorm):
    """A :class:`torch.nn.RMSNorm` that dispatches to an efficient kernel."""

    def forward(
        self,
        x: Tensor,
        rope: RotaryEmbedding | None = None,
    ) -> Tensor:
        """Apply optional rotary embeddings before normalization.

        Args:
            x: Input with shape ``[..., C]``, or ``[..., S, H, C]`` with
                rotary embeddings, where ``S`` is the sequence length,
                ``H`` is the number of heads, and ``C`` is channels per head.
            rope: Optional rotary embedding applied to the input.
        """
        if (
            x.is_cuda
            and torch.is_autocast_enabled("cuda")
            and not torch.is_grad_enabled()
            and x.dtype in {torch.float16, torch.bfloat16, torch.float32}
            and x.shape[-1:] == self.normalized_shape
            and (
                self.weight is None
                or self.weight.dtype
                in {torch.float16, torch.bfloat16, torch.float32}
            )
        ):
            cos_sin: tuple[Tensor, Tensor] | None = None
            if rope is not None:
                if (
                    not torch.compiler.is_compiling()
                    and rope.layout == "split_half"
                    and rope.rotary_channels == rope.channels == x.size(-1)
                ):
                    seq = torch.arange(
                        x.size(-3), device=x.device, dtype=torch.float32
                    )
                    freq = seq.view(-1, 1) * rope.inv_freq.view(1, -1)
                    cos_sin = (freq.cos().to(x.dtype), freq.sin().to(x.dtype))
                else:
                    x = rope(x)
            eps = (
                self.eps
                if self.eps is not None
                else torch.finfo(torch.float32).eps
            )
            return rms_norm_cast(x, self.weight, eps, rope=cos_sin)
        return super().forward(x if rope is None else rope(x))
