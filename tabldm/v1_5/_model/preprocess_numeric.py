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

"""Numerical column processors (scaling, clipping, power / quantile transforms, ...)."""


import math
import torch
from collections.abc import Iterator, Mapping
from typing import Literal, cast
from torch import Tensor


from tabldm.v1_5._model._utils import _split_tensor, split_size, Self
from tabldm.v1_5._model.ensemble import EnsembleTable
from tabldm.v1_5._model.layers import BufferList
from tabldm.v1_5._model.preprocess_core import (
    Processor,
    InvertibleMixin,
    EnsembleProcessor,
    EnsembleInvertibleMixin,
)
from tabldm.v1_5._model.stype import Stype
from tabldm.v1_5._model.tensor_table import TableTensor


# ---- _stats ----

def _ndtri(x: Tensor) -> Tensor:
    # MPS does not implement 'torch.special.ndtri', so use 'erfinv' instead.
    if x.device.type == "mps":
        return x.mul(2.0).sub_(1.0).erfinv_().mul_(math.sqrt(2.0))
    return torch.special.ndtri(x)


def _isfinite(x: Tensor) -> Tensor:
    # Equal to 'x.isfinite()', which allocates 'x.abs()' on the way.
    return x.gt(-math.inf).logical_and_(x.lt(math.inf))


def _constant_feature_mask(
    var: Tensor,
    mean: Tensor,
    num_samples: int | Tensor,
) -> Tensor:
    eps = torch.finfo(var.dtype).eps
    upper_bound = num_samples * eps * var + (num_samples * mean * eps) ** 2
    return var <= upper_bound


class Cast(Processor):
    """Cast numerical columns to a floating-point dtype.

    Args:
        dtype: The floating-point dtype of the numerical columns.
    """

    handles_stypes = (Stype.numerical,)
    requires_fit = False

    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        if not dtype.is_floating_point:
            raise ValueError(f"Expected a floating-point dtype (got {dtype})")
        self.dtype = dtype

    def _transform(self, table: TableTensor) -> TableTensor:
        dtype = self.dtype
        if table.device.type == "mps" and dtype == torch.float64:
            dtype = torch.float32  # MPS does not support float64.
        return table.replace_blocks(numerical=table.numerical.to(dtype))

    def __repr__(self, *, indent: int = 0) -> str:
        return f"{' ' * indent}{self.__class__.__name__}({self.dtype})"


class Clip(Processor, InvertibleMixin):
    r"""Clip numerical values to a fixed interval.

    With ``method="hard"``, values are clamped to the interval. With
    ``method="saturate"``, values are mapped smoothly into the interval:

    .. math::

        y = \frac{x}{\sqrt{1 + (x / b)^2}}

    where :math:`b` is ``max_value`` and ``min_value`` must equal
    ``-max_value``. NaN is preserved and infinities map to the endpoints.
    Inverse transformation leaves values unchanged.

    Args:
        min_value: Inclusive lower bound for every numerical value.
        max_value: Inclusive upper bound for every numerical value.
        method: ``"hard"`` clamps to the bounds; ``"saturate"`` approaches
            finite, nonzero symmetric bounds smoothly and also changes
            interior values.
    """

    handles_stypes = (Stype.numerical,)
    requires_fit = False

    def __init__(
        self,
        min_value: float,
        max_value: float,
        *,
        method: Literal["saturate", "hard"] = "hard",
    ) -> None:
        super().__init__()
        if min_value > max_value:
            raise ValueError(
                f"Expected 'min_value' to be less than or equal to "
                f"'max_value' (got {min_value} and {max_value})"
            )
        if method == "saturate" and (
            min_value != -max_value
            or not math.isfinite(max_value)
            or max_value == 0
        ):
            raise ValueError(
                f"Expected finite, nonzero, symmetric bounds for "
                f"method='saturate' (got min_value={min_value}, "
                f"max_value={max_value})"
            )
        self.min_value = min_value
        self.max_value = max_value
        self.method = method

    def _transform(self, table: TableTensor) -> TableTensor:
        numerical = table.numerical
        if self.method == "hard":
            return table.replace_blocks(
                numerical=numerical.clamp(self.min_value, self.max_value)
            )
        assert self.method == "saturate"
        assert not numerical.requires_grad
        bound = self.max_value
        unit = numerical.div(bound).abs_()
        root = unit.square().add_(1).sqrt_()
        unit.div_(root).masked_fill_(~_isfinite(root), 1.0)
        del root
        clipped = unit.mul_(bound).mul_(numerical.sign())
        torch.where(numerical.isnan(), numerical, clipped, out=clipped)
        return table.replace_blocks(numerical=clipped)

    def _inverse_transform(self, table: TableTensor) -> TableTensor:
        return table

    def __repr__(self, *, indent: int = 0) -> str:
        extra = "" if self.method == "hard" else f", method={self.method!r}"
        return (
            f"{' ' * indent}{self.__class__.__name__}("
            f"{self.min_value}, {self.max_value}{extra})"
        )


class DropConstantColumns(EnsembleProcessor):
    """Remove non-informative numerical columns learned during fit.

    Columns are retained when they have more than ``threshold`` distinct
    values. When the number of samples is less than or equal to ``threshold``,
    all columns are preserved. NaN is counted once as a distinct value.

    Only numerical columns are supported. Convert other stypes before
    this step, for example with ``ToNumerical``.
    Fitting expects data with shape ``[N, C]``, where ``N`` is the number of
    rows and ``C`` is the number of numerical columns. The learned selection
    can transform later tables with shape ``[..., C]``.

    Args:
        threshold: Columns with at most this many unique values are removed.
            Must be positive.
    """

    handles_stypes = (Stype.numerical,)
    requires_fit = True

    def __init__(
        self,
        *,
        threshold: int = 1,
    ) -> None:
        super().__init__()
        if threshold <= 0:
            raise ValueError("threshold must be positive")

        self.threshold = threshold
        # TODO: Consider recording the fitted column names if transforms should
        # verify that the numerical schema and order match fit.
        self._kept_indices: tuple[tuple[int, ...], ...] = ()

    def get_extra_state(self) -> tuple[tuple[int, ...], ...]:
        r""":meta private:"""  # noqa: D415
        return self._kept_indices

    def set_extra_state(self, state: object) -> None:
        r""":meta private:"""  # noqa: D415
        self._kept_indices = cast(tuple[tuple[int, ...], ...], state)

    def _keep_mask(self, data: torch.Tensor) -> torch.Tensor:
        # [N, C] or [..., N, C] -> [C] or [..., C].
        # Preserve the schema when too few rows can exceed the threshold.
        if data.size(-2) <= self.threshold:
            return data.new_ones(
                (*data.shape[:-2], data.size(-1)),
                dtype=torch.bool,
            )
        if self.threshold == 1:
            # Any mismatch with the first row proves a second unique value.
            different = (data != data[..., :1, :]).any(dim=-2)
            return different & ~data.isnan().all(dim=-2)

        # A sorted column with k unique values has k - 1 transitions.
        values = data.sort(dim=-2).values
        left, right = values[..., :-1, :], values[..., 1:, :]
        changed = (right != left) & ~(right.isnan() & left.isnan())
        return changed.sum(dim=-2) >= self.threshold

    @staticmethod
    def _select_columns(
        table: TableTensor,
        kept_indices: tuple[int, ...],
    ) -> TableTensor:
        numerical_columns = table.numerical_columns
        if len(kept_indices) == len(numerical_columns):
            return table
        kept_numerical_columns = tuple(
            numerical_columns[index] for index in kept_indices
        )
        columns = [
            column
            for stype, stype_columns in table.column_groups
            for column in (
                kept_numerical_columns
                if stype == Stype.numerical
                else stype_columns
            )
        ]
        return table.select_columns(columns)

    def _fit(
        self,
        table: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        keep = self._keep_mask(table.numerical).tolist()
        self._kept_indices = (
            tuple(index for index, kept in enumerate(keep) if kept),
        )

    def _transform(self, table: TableTensor) -> TableTensor:
        return self._select_columns(table, self._kept_indices[0])

    def _fit_transform(
        self,
        table: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> TableTensor:
        self._fit(table, generator=generator)
        return self._transform(table)

    def _fit_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        groups = tuple(ensemble_table._iter_groups())
        if sum(group.size(0) for group in groups) == 1:
            group = groups[0]
            keep = self._keep_mask(group.numerical)[0].tolist()
            kept_indices = tuple(
                index for index, kept in enumerate(keep) if kept
            )
            self._kept_indices = (kept_indices,) * len(ensemble_table)
            return

        masks = ensemble_table.replace_groups(
            [
                TableTensor.from_tensor(
                    tensor=self._keep_mask(group.numerical)
                    .to(dtype=group.numerical.dtype)
                    .unsqueeze(-2),
                    columns=group.numerical_columns,
                )
                for group in groups
            ]
        )
        masks_by_size_and_device: dict[
            tuple[int, torch.device],
            list[tuple[int, torch.Tensor]],
        ] = {}
        for member_id in range(len(masks)):
            table = masks[member_id]
            key = (table.numerical.size(-1), table.device)
            masks_by_size_and_device.setdefault(key, []).append(
                (member_id, table.numerical[0].bool())
            )

        kept_indices_by_member: list[tuple[int, ...]]
        kept_indices_by_member = [()] * len(masks)
        for member_masks in masks_by_size_and_device.values():
            keep_by_member = torch.stack(
                [keep for _, keep in member_masks]
            ).tolist()
            for (member_id, _), keep in zip(
                member_masks,
                keep_by_member,
                strict=True,
            ):
                kept_indices_by_member[member_id] = tuple(
                    index for index, kept in enumerate(keep) if kept
                )
        self._kept_indices = tuple(kept_indices_by_member)

    def _transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        if len(self._kept_indices) != len(ensemble_table):
            raise RuntimeError(
                "DropConstantColumns must be fitted with the same number of "
                "ensemble members before transform."
            )

        member_ids_by_kept_indices: dict[tuple[int, ...], list[int]] = {}
        for member_id, kept_indices in enumerate(self._kept_indices):
            member_ids_by_kept_indices.setdefault(kept_indices, []).append(
                member_id
            )

        if len(member_ids_by_kept_indices) == 1:
            kept_indices = next(iter(member_ids_by_kept_indices))
            return ensemble_table.replace_groups(
                [
                    self._select_columns(group, kept_indices)
                    for group in ensemble_table._iter_groups()
                ]
            )

        if sum(
            group.size(0) for group in ensemble_table._iter_groups()
        ) == len(ensemble_table):
            tables = [
                self._select_columns(
                    ensemble_table[member_id],
                    kept_indices,
                )
                for member_id, kept_indices in enumerate(self._kept_indices)
            ]
            return ensemble_table.replace_tables(
                tables=tables,
                member_table_ids=range(len(ensemble_table)),
            )

        outputs: dict[tuple[int, ...], EnsembleTable] = {}
        for kept_indices, member_ids in member_ids_by_kept_indices.items():
            selected = ensemble_table[member_ids]
            outputs[kept_indices] = selected.replace_groups(
                [
                    self._select_columns(group, kept_indices)
                    for group in selected._iter_groups()
                ]
            )

        tables = []
        member_ids = []
        next_member_id_by_kept_indices: dict[tuple[int, ...], int] = {}
        for kept_indices in self._kept_indices:
            tables.append(outputs[kept_indices])
            member_id = next_member_id_by_kept_indices.get(kept_indices, 0)
            member_ids.append(member_id)
            next_member_id_by_kept_indices[kept_indices] = member_id + 1

        return ensemble_table.gather_members(
            tables=tables,
            member_ids=member_ids,
        )

    def __repr__(self, *, indent: int = 0) -> str:
        if self.threshold == 1:
            return super().__repr__(indent=indent)
        return (
            f"{' ' * indent}{self.__class__.__name__}("
            f"threshold={self.threshold!r})"
        )


class FlipSign(EnsembleProcessor, EnsembleInvertibleMixin):
    """Randomly negate numerical columns.

    Args:
        probability: Probability of negating each numerical column.
    """

    handles_stypes = (Stype.numerical,)
    requires_fit = True

    def __init__(
        self,
        probability: float = 0.5,
    ) -> None:
        super().__init__()
        self.probability = probability
        self._signs: BufferList[Tensor] = BufferList()

    def _fit_ensemble(
        self,
        ensemble_table: EnsembleTable,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        signs = []
        for member_id in range(len(ensemble_table)):
            numerical = ensemble_table[member_id].numerical
            sign = numerical.new_empty(
                (*numerical.size()[:-2], 1, numerical.size(-1))
            )
            sign.bernoulli_(self.probability, generator=generator)
            sign.mul_(-2).add_(1)
            signs.append(sign)
        self._signs = BufferList(signs)

    def _transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:

        member_ids_by_group = [[] for _ in range(ensemble_table.num_groups)]
        for member_id, (group_id, _) in enumerate(ensemble_table._locations):
            member_ids_by_group[group_id].append(member_id)

        groups = []
        locations = [(-1, -1)] * len(ensemble_table)
        for group_id, member_ids in enumerate(member_ids_by_group):
            group = ensemble_table.expanded_group(group_id)
            sign = torch.stack([self._signs[i] for i in member_ids], dim=0)
            # Predictions can hold multiple outputs per column (quantiles):
            x = group.numerical.unflatten(-1, (sign.size(-1), -1))
            x = (x * sign.unsqueeze(-1)).flatten(-2)
            group = group.replace_blocks(numerical=x)
            groups.append(group)
            for position, member_id in enumerate(member_ids):
                locations[member_id] = (group_id, position)

        return EnsembleTable(groups, locations)

    def _inverse_transform_ensemble(
        self,
        ensemble_table: EnsembleTable,
    ) -> EnsembleTable:
        return self._transform_ensemble(ensemble_table)

    def __repr__(self, *, indent: int = 0) -> str:
        return (
            f"{' ' * indent}{self.__class__.__name__}"
            f"(probability={self.probability})"
        )


# ---- power ----

# Keep GPU execution batched; adaptive per-column stopping would resynchronize.
# For float32 overflow-safe bounds, 44 golden steps reaches ~1.48e-8.
_YEOJOHNSON_OPTIMIZATION_STEPS = 44


def _yeojohnson_transform(
    inp: Tensor,
    lambdas: Tensor,
    *,
    magnitude_log: Tensor | None = None,
    positive: Tensor | None = None,
    exponents: Tensor | None = None,
    out: Tensor | None = None,
) -> Tensor:
    eps = torch.finfo(inp.dtype).eps
    two_minus_lambda = 2 - lambdas
    if magnitude_log is None:
        magnitude_log = inp.abs().log1p_()
    if positive is None:
        positive = inp >= 0
    exponents = torch.where(positive, lambdas, two_minus_lambda, out=exponents)
    out = torch.mul(exponents, magnitude_log, out=out)
    out.expm1_().div_(exponents)
    zero_exponent = torch.where(
        positive, lambdas.abs() < eps, two_minus_lambda.abs() < eps
    )
    torch.where(zero_exponent, magnitude_log, out, out=out)
    return out.copysign_(inp)


def _yeojohnson_inverse_transform(inp: Tensor, lambdas: Tensor) -> Tensor:
    positive = inp >= 0
    eps = torch.finfo(inp.dtype).eps

    positive_power = ((inp * lambdas).log1p() / lambdas).expm1()
    positive_log = inp.expm1()
    positive_out = torch.where(
        lambdas.abs() < eps,
        positive_log,
        positive_power,
    )

    two_minus_lambda = 2 - lambdas
    negative_power = -(
        (-two_minus_lambda * inp).log1p() / two_minus_lambda
    ).expm1()
    negative_log = -(-inp).expm1()
    negative_out = torch.where(
        two_minus_lambda.abs() < eps,
        negative_log,
        negative_power,
    )

    return torch.where(positive, positive_out, negative_out)


def _yeojohnson_bounds(inp: Tensor) -> tuple[Tensor, Tensor]:
    missing = inp.isnan()
    max_abs = inp.abs().nan_to_num_(nan=0.0).amax(dim=-2, keepdim=True)
    log1p_max_x = (20 * max_abs).log1p()
    log1p_max_x = torch.where(
        max_abs == 0,
        torch.ones_like(log1p_max_x),
        log1p_max_x,
    )
    finfo = torch.finfo(inp.dtype)
    log_eps = math.log(finfo.eps)
    log_tiny_float = (math.log(finfo.tiny) - log_eps) / 2
    log_max_float = (math.log(finfo.max) + log_eps) / 2

    lower_bound = log_tiny_float / log1p_max_x
    upper_bound = log_max_float / log1p_max_x
    positive_lower = lower_bound
    positive_upper = upper_bound

    negative = inp < 0
    all_negative = (negative | missing).all(dim=-2, keepdim=True)
    any_negative = negative.any(dim=-2, keepdim=True)

    mixed_lower = torch.maximum(2 - positive_upper, positive_lower)
    mixed_upper = torch.minimum(2 - mixed_lower, positive_upper)
    lower_bound = torch.where(any_negative, mixed_lower, positive_lower)
    upper_bound = torch.where(any_negative, mixed_upper, positive_upper)

    negative_lower = 2 - positive_upper
    negative_upper = 2 - positive_lower
    lower_bound = torch.where(all_negative, negative_lower, lower_bound)
    upper_bound = torch.where(all_negative, negative_upper, upper_bound)

    zero = max_abs == 0
    return (
        torch.where(zero, torch.ones_like(lower_bound), lower_bound),
        torch.where(zero, torch.ones_like(upper_bound), upper_bound),
    )


def _yeojohnson_log_likelihood(
    inp: Tensor,
    lambdas: Tensor,
    magnitude_log: Tensor,
    positive: Tensor,
    log_jacobian: Tensor,
    count: Tensor,
    exponents: Tensor,
    transformed: Tensor,
) -> Tensor:
    transformed = _yeojohnson_transform(
        inp=inp,
        lambdas=lambdas,
        magnitude_log=magnitude_log,
        positive=positive,
        exponents=exponents,
        out=transformed,
    )
    mean = transformed.nansum(dim=-2, keepdim=True).div_(count)
    variance = transformed.sub_(mean).square_().nansum(dim=-2, keepdim=True)
    variance /= count
    tiny = torch.finfo(inp.dtype).tiny
    valid = variance.isfinite() & (variance >= tiny)
    loglike = variance.log_().mul_(-count / 2)
    loglike.add_((lambdas - 1) * log_jacobian)
    return loglike.masked_fill_(~valid, -math.inf)


def _optimize_lambdas(
    inp: Tensor,
    constant_features: Tensor,
    *,
    count: Tensor,
) -> Tensor:
    left, right = _yeojohnson_bounds(inp)
    left = left.masked_fill(constant_features, 1.0)
    right = right.masked_fill(constant_features, 1.0)

    # Reuse full-table workspaces throughout the golden-section search.
    magnitude_log = inp.abs().log1p_()
    positive = inp >= 0
    log_jacobian = magnitude_log.copysign(inp).nansum(dim=-2, keepdim=True)
    exponents = torch.empty_like(inp)
    transformed = torch.empty_like(inp)

    invphi = (math.sqrt(5) - 1) / 2
    span = (right - left).mul_(invphi)
    c = right - span
    d = left + span
    fc = _yeojohnson_log_likelihood(
        inp=inp,
        lambdas=c,
        magnitude_log=magnitude_log,
        positive=positive,
        log_jacobian=log_jacobian,
        count=count,
        exponents=exponents,
        transformed=transformed,
    )
    fd = _yeojohnson_log_likelihood(
        inp=inp,
        lambdas=d,
        magnitude_log=magnitude_log,
        positive=positive,
        log_jacobian=log_jacobian,
        count=count,
        exponents=exponents,
        transformed=transformed,
    )
    c_next = torch.empty_like(c)
    d_next = torch.empty_like(d)
    new_point = torch.empty_like(c)
    choose_right = torch.empty_like(c, dtype=torch.bool)

    for _ in range(_YEOJOHNSON_OPTIMIZATION_STEPS):
        choose_right = torch.lt(fc, fd, out=choose_right)
        # Keep the search fully vectorized: each feature independently
        # chooses its next interval without per-column Python branching.
        left = torch.where(choose_right, c, left, out=left)
        right = torch.where(choose_right, right, d, out=right)
        span = torch.sub(right, left, out=span).mul_(invphi)
        c_next = torch.sub(right, span, out=c_next)
        c_next = torch.where(choose_right, d, c_next, out=c_next)
        d_next = torch.add(left, span, out=d_next)
        d_next = torch.where(choose_right, d_next, c, out=d_next)
        new_point = torch.where(choose_right, d_next, c_next, out=new_point)
        new_score = _yeojohnson_log_likelihood(
            inp=inp,
            lambdas=new_point,
            magnitude_log=magnitude_log,
            positive=positive,
            log_jacobian=log_jacobian,
            count=count,
            exponents=exponents,
            transformed=transformed,
        )
        fc = torch.where(choose_right, new_score, fc, out=fc)
        fd = torch.where(choose_right, fd, new_score, out=fd)
        fc, fd = fd, fc
        c, c_next = c_next, c
        d, d_next = d_next, d

    lambdas = (left + right).div_(2)
    return lambdas.masked_fill_(constant_features, 1.0)


class PowerTransform(Processor, InvertibleMixin):
    """Apply a Yeo-Johnson power transform to each numerical column.

    NaN and infinite values are left out of the fitted statistics. NaN values
    are preserved during the transform.

    Args:
        standardize: If ``True``, standardize each transformed numerical
            column using statistics fitted after the power transform.
    """

    handles_stypes = (Stype.numerical,)
    requires_fit = True

    lambdas: Tensor
    max: Tensor
    mean: Tensor
    scale: Tensor

    def __init__(
        self,
        *,
        standardize: bool = True,
    ) -> None:
        super().__init__()
        self.standardize = standardize
        self.register_buffer("lambdas", torch.empty(0))
        self.register_buffer("max", torch.empty(0))
        self.register_buffer("mean", torch.empty(0))
        self.register_buffer("scale", torch.empty(0))

    def _optimize_lambdas(
        self,
        inp: Tensor,
        constant_features: Tensor,
        *,
        count: Tensor,
    ) -> Tensor:
        return _optimize_lambdas(inp, constant_features, count=count)

    def _fit(
        self,
        table: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        finite = _isfinite(table.numerical)
        finite_or_nan = table.numerical.masked_fill(~finite, torch.nan)
        count = finite.sum(dim=-2, keepdim=True).clamp_(min=1)

        mean = finite_or_nan.nansum(-2, keepdim=True).div_(count)
        var = finite_or_nan.sub(mean).square_().nansum(-2, keepdim=True)
        var /= count
        constant_features = _constant_feature_mask(
            var,
            mean,
            num_samples=count,
        )
        del var

        # ``mean`` never exceeds the column maximum, and is zero for an
        # entirely missing column, whose max must be zero.
        self._set_buffer(
            name="max",
            value=torch.where(finite, table.numerical, mean).amax(
                dim=-2,
                keepdim=True,
            ),
        )
        del finite

        self._set_buffer(
            name="lambdas",
            value=self._optimize_lambdas(
                inp=finite_or_nan,
                constant_features=constant_features,
                count=count,
            ),
        )

        if self.standardize:
            transformed = _yeojohnson_transform(finite_or_nan, self.lambdas)
            del finite_or_nan
            mean = transformed.nansum(dim=-2, keepdim=True).div_(count)
            var = transformed.sub_(mean).square_().nansum(-2, keepdim=True)
            var /= count
            scale = var.sqrt()
            scale[_constant_feature_mask(var, mean, count)] = 1.0
            self._set_buffer("mean", mean)
            self._set_buffer("scale", scale)
        else:
            self._set_buffer("mean", torch.zeros_like(self.lambdas))
            self._set_buffer("scale", torch.ones_like(self.lambdas))

    def _transform(self, table: TableTensor) -> TableTensor:
        """Transform ``table`` with fitted Yeo-Johnson parameters."""
        transformed = _yeojohnson_transform(table.numerical, self.lambdas)
        numerical = transformed.sub_(self.mean).div_(self.scale)
        # The fitted lambdas only keep the fitted range representable, so a
        # query far outside it can overflow.
        bound = torch.finfo(numerical.dtype).max
        return table.replace_blocks(
            numerical=numerical.clamp_(min=-bound, max=bound)
        )

    def _inverse_transform(self, table: TableTensor) -> TableTensor:
        unscaled = table.numerical * self.scale + self.mean
        inverse = _yeojohnson_inverse_transform(unscaled, self.lambdas)

        # Above the fitted upper bound the inverse diverges, either to
        # infinity or, past the asymptote, to NaN.
        diverged = ~_isfinite(inverse) & ~unscaled.isnan()
        return table.replace_blocks(
            numerical=torch.where(
                diverged,
                torch.fmin(inverse, self.max),
                inverse,
            )
        )

    def __repr__(self, *, indent: int = 0) -> str:
        if self.standardize:
            return super().__repr__(indent=indent)
        return (
            f"{' ' * indent}{self.__class__.__name__}("
            f"standardize={self.standardize!r})"
        )


# ---- quantile ----

BOUNDS_THRESH = 1e-7
_MAX_NUM_COLS = 32


def _torch_interp(x: Tensor, xp: Tensor, fp: Tensor) -> Tensor:
    n = xp.numel()
    if n == 1:
        return fp[0].expand_as(x)

    idx = torch.searchsorted(xp, x, right=True).clamp(1, n - 1)

    x0, x1 = xp[idx - 1], xp[idx]
    y0, y1 = fp[idx - 1], fp[idx]

    denom = x1 - x0
    weight = torch.where(denom != 0, (x - x0) / denom, 0.0)
    result = torch.lerp(y0, y1, weight)

    result = torch.where(x <= xp[0], fp[0], result)
    return torch.where(x >= xp[-1], fp[-1], result)


def _batched_interp(
    values: Tensor,
    boundaries: Tensor,
    references: Tensor,
) -> Tensor:
    # Batched 1D linear interpolation over independent feature grids:
    # values ``[F, N]`` with boundaries/references as ``[Q]`` or ``[F, Q]``.
    n = boundaries.shape[-1]
    if n == 1:
        if references.dim() == 1:
            return references[0].expand_as(values)
        return references[:, :1].expand_as(values)

    idx = torch.searchsorted(boundaries, values, right=True).clamp(1, n - 1)

    if boundaries.dim() == 1:
        x0 = boundaries[idx - 1]
        x1 = boundaries[idx]
        lower_boundary = boundaries[0]
        upper_boundary = boundaries[-1]
    else:
        x0 = boundaries.gather(1, idx - 1)
        x1 = boundaries.gather(1, idx)
        lower_boundary = boundaries[:, :1]
        upper_boundary = boundaries[:, -1:]

    if references.dim() == 1:
        y0 = references[idx - 1]
        y1 = references[idx]
        lower = references[0]
        upper = references[-1]
    else:
        y0 = references.gather(1, idx - 1)
        y1 = references.gather(1, idx)
        lower = references[:, :1]
        upper = references[:, -1:]

    denom = x1 - x0
    weight = torch.where(denom != 0, (values - x0) / denom, 0.0)
    result = torch.lerp(y0, y1, weight)

    result = torch.where(values <= lower_boundary, lower, result)
    return torch.where(values >= upper_boundary, upper, result)


class QuantileTransform(Processor, InvertibleMixin):
    """Map numerical columns through their empirical quantiles.

    QuantileTransform grids are capped by the number of fitted rows and, when
    ``subsample`` is set, by ``20%`` of the subsample size to keep dense grids
    tractable.

    The subsample rows are drawn from the ``generator`` passed to ``fit()``;
    without one, they are drawn from the data device's global generator.

    Args:
        n_quantiles: Maximum number of quantiles to compute.
        subsample: Maximum number of rows to use for quantile computation.
        output_distribution: Distribution to map the empirical quantiles to.
    """

    handles_stypes = (Stype.numerical,)
    requires_fit = True

    _quantiles: Tensor
    _references: Tensor

    def __init__(
        self,
        *,
        n_quantiles: int = 1000,
        subsample: int | None = 10_000,
        output_distribution: Literal["uniform", "normal"] = "uniform",
    ) -> None:
        super().__init__()
        if n_quantiles <= 0:
            raise ValueError("n_quantiles must be positive.")
        if subsample is not None and subsample <= 0:
            raise ValueError("subsample must be positive or None.")
        self._n_quantiles = n_quantiles
        self.subsample = subsample
        self.output_distribution = output_distribution
        self.register_buffer(
            "_quantiles",
            torch.empty(0),
        )
        self.register_buffer(
            "_references",
            torch.empty(0),
        )

    def _subsample_indices(
        self,
        inp: Tensor,
        generator: torch.Generator | None,
    ) -> Tensor:
        return torch.randperm(
            inp.size(-2),
            generator=generator,
            device=inp.device,
        )[: self.subsample]

    def _fit(
        self,
        table: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        numerical = table.numerical
        n_samples = numerical.size(-2)
        quantile_limit = n_samples
        if self.subsample is not None:
            # Keep quantiles well below the subsample size; very dense
            # percentile grids are slow to fit and add little resolution.
            quantile_limit = min(
                quantile_limit,
                int(self.subsample * 0.2),
            )
        n_quantiles = max(
            1,
            min(self._n_quantiles, quantile_limit),
        )
        references = torch.linspace(
            0,
            1,
            n_quantiles,
            device=numerical.device,
            dtype=numerical.dtype,
        )

        if self.subsample is not None and self.subsample < n_samples:
            indices = self._subsample_indices(numerical, generator)
            input_sample = numerical.index_select(-2, indices)
        else:
            input_sample = numerical

        sample_size = input_sample.size(-2)
        sample_columns = (
            input_sample.movedim(-1, -2).reshape(-1, sample_size).contiguous()
        )
        quantiles = torch.quantile(
            sample_columns,
            references,
            dim=-1,
        )
        quantiles = (
            quantiles.movedim(0, -1)
            .reshape(
                *numerical.shape[:-2],
                numerical.size(-1),
                n_quantiles,
            )
            .movedim(-1, -2)
        )
        self._set_buffer("_quantiles", quantiles)
        self._set_buffer("_references", references)

    def _transform(self, table: TableTensor) -> TableTensor:
        numerical = table.numerical
        n_samples = numerical.size(-2)
        n_features = numerical.size(-1)
        input_columns = (
            numerical.movedim(-1, -2).reshape(-1, n_samples).contiguous()
        )
        quantile_columns = (
            self._quantiles.movedim(-1, -2)
            .reshape(-1, self._references.numel())
            .contiguous()
        )
        transformed_columns = torch.empty_like(input_columns)

        for start in range(0, input_columns.size(0), _MAX_NUM_COLS):
            end = min(start + _MAX_NUM_COLS, input_columns.size(0))
            input_chunk = input_columns[start:end]
            quantile_chunk = quantile_columns[start:end]
            lower_bound_x = quantile_chunk[:, :1]
            upper_bound_x = quantile_chunk[:, -1:]
            if self.output_distribution == "normal":
                bounds_thresh = input_chunk.new_tensor(BOUNDS_THRESH)
                lower_bounds_idx = input_chunk - bounds_thresh < lower_bound_x
                upper_bounds_idx = input_chunk + bounds_thresh > upper_bound_x
            elif self.output_distribution == "uniform":
                lower_bounds_idx = input_chunk == lower_bound_x
                upper_bounds_idx = input_chunk == upper_bound_x
            else:
                raise ValueError(
                    "output_distribution must be 'uniform' or 'normal'."
                )

            forward = _batched_interp(
                input_chunk,
                quantile_chunk,
                self._references,
            )
            backward = _batched_interp(
                -input_chunk,
                -quantile_chunk.flip(1),
                -self._references.flip(0),
            )
            output = 0.5 * (forward - backward)

            output = torch.where(upper_bounds_idx, 1.0, output)
            output = torch.where(lower_bounds_idx, 0.0, output)

            if self.output_distribution == "normal":
                eps = input_chunk.new_tensor(
                    BOUNDS_THRESH - torch.finfo(torch.float64).eps
                )
                output = _ndtri(output)
                clip_min = _ndtri(eps)
                clip_max = _ndtri(1.0 - eps)
                output = output.clamp(clip_min, clip_max)

            transformed_columns[start:end] = output

        transformed = transformed_columns.reshape(
            *numerical.shape[:-2],
            n_features,
            n_samples,
        ).movedim(-1, -2)
        return table.replace_blocks(numerical=transformed)

    def _inverse_transform(self, table: TableTensor) -> TableTensor:
        numerical = table.numerical
        n_samples = numerical.size(-2)
        n_features = numerical.size(-1)
        input_columns = (
            numerical.movedim(-1, -2).reshape(-1, n_samples).contiguous()
        )
        quantile_columns = (
            self._quantiles.movedim(-1, -2)
            .reshape(-1, self._references.numel())
            .contiguous()
        )
        inverse_columns = torch.empty_like(input_columns)

        for start in range(0, input_columns.size(0), _MAX_NUM_COLS):
            end = min(start + _MAX_NUM_COLS, input_columns.size(0))
            input_chunk = input_columns[start:end]
            quantile_chunk = quantile_columns[start:end]
            lower_bound_y = quantile_chunk[:, :1]
            upper_bound_y = quantile_chunk[:, -1:]
            if self.output_distribution == "normal":
                input_chunk = torch.special.ndtr(input_chunk)

            if self.output_distribution == "normal":
                bounds_thresh = input_chunk.new_tensor(BOUNDS_THRESH)
                lower_bounds_idx = input_chunk - bounds_thresh < 0.0
                upper_bounds_idx = input_chunk + bounds_thresh > 1.0
            elif self.output_distribution == "uniform":
                lower_bounds_idx = input_chunk == 0.0
                upper_bounds_idx = input_chunk == 1.0
            else:
                raise ValueError(
                    "output_distribution must be 'uniform' or 'normal'."
                )

            output = _batched_interp(
                input_chunk,
                self._references,
                quantile_chunk,
            )
            output = torch.where(upper_bounds_idx, upper_bound_y, output)
            output = torch.where(lower_bounds_idx, lower_bound_y, output)
            inverse_columns[start:end] = output

        inverse = inverse_columns.reshape(
            *numerical.shape[:-2],
            n_features,
            n_samples,
        ).movedim(-1, -2)
        return table.replace_blocks(numerical=inverse)

    def __repr__(self, *, indent: int = 0) -> str:
        arguments = []
        if self._n_quantiles != 1000:
            arguments.append(f"n_quantiles={self._n_quantiles!r}")
        if self.subsample != 10_000:
            arguments.append(f"subsample={self.subsample!r}")
        if self.output_distribution != "uniform":
            arguments.append(
                f"output_distribution={self.output_distribution!r}"
            )
        if not arguments:
            return super().__repr__(indent=indent)
        return (
            f"{' ' * indent}{self.__class__.__name__}({', '.join(arguments)})"
        )


class RankGaussian(Processor):
    """Map interpolated empirical mid-ranks to standard normal quantiles.

    Each fitted value receives probability ``(L + R) / (2 * N)``, where
    ``L`` and ``R`` count finite fitted values strictly below and at or below
    it, and ``N`` is the number of finite fitted values. Ties share a rank.
    Query probabilities interpolate between retained fitted value-rank pairs
    and clamp to the endpoint probabilities.

    When ``max_knots`` is set, each column retains at most that many pairs,
    selected at evenly spaced normal quantiles between the fitted extremes.

    NaN and infinite values are ignored during fitting. NaNs are preserved
    during transformation. Constant columns map to zero; columns without
    finite fitted values produce NaNs.

    Args:
        max_knots: Maximum number of knots per column, at least ``2``. If
            ``None``, retain all fitted values.
    """

    handles_stypes = (Stype.numerical,)
    requires_fit = True

    _values: Tensor
    _probabilities: Tensor

    def __init__(self, *, max_knots: int | None = None) -> None:
        super().__init__()
        if max_knots is not None and max_knots < 2:
            raise ValueError("max_knots must be at least 2.")
        self.max_knots = max_knots
        self.register_buffer("_values", torch.empty(0))
        self.register_buffer("_probabilities", torch.empty(0))

    def _dynamic_dims(
        self,
    ) -> Iterator[tuple[Tensor, Mapping[int | None, int]]]:
        # Up to `max_knots` knots per column follow the fitted rows: the rows
        # of the table (-2) are the last dimension (-1) of `[..., C, K]`.
        yield self._values, {-2: -1}
        yield self._probabilities, {-2: -1}

    def _fit(
        self,
        table: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        numerical = table.numerical
        dtype = torch.promote_types(numerical.dtype, torch.float32)
        # Columns are fitted on their own, so chunks of columns bound the
        # sorting and ranking temporaries of about ten values per cell.
        size = split_size(
            num_items=numerical.size(-1),
            item_bytes=numerical[..., :1].numel() * 10 * dtype.itemsize,
            device=numerical.device,
        )
        knots = []
        for chunk in _split_tensor(numerical, size, dim=-1):
            num_rows = chunk.size(-2)
            max_knots = num_rows if self.max_knots is None else self.max_knots
            columns = chunk.to(dtype).movedim(-1, -2)  # [..., C, N]
            finite = _isfinite(columns)
            count = finite.sum(dim=-1, keepdim=True)  # [..., C, 1]
            values = columns.masked_fill(~finite, torch.inf)
            values = values.sort(dim=-1).values.contiguous()
            left = torch.searchsorted(values, values, right=False)
            right = torch.searchsorted(values, values, right=True)
            probabilities = (left + right).to(values.dtype) / (
                2 * count.clamp_min(1)
            )
            # Rounding to one would give an infinite normal quantile.
            probabilities.clamp_(max=1 - torch.finfo(dtype).eps)
            last = (count - 1).clamp_min(0)
            rows = torch.arange(num_rows, device=values.device)

            if num_rows <= max_knots:
                positions = rows.minimum(last)
            else:
                # Index among distinct column values; a value starts a new
                # one at its first occurrence.
                distinct = (left == rows).cumsum(dim=-1).sub_(1)
                num_distinct = distinct.gather(-1, last) + 1
                # Knots at the first occurrence of each distinct value, padded
                # with the largest one.
                steps = torch.arange(max_knots, device=values.device)
                positions = torch.searchsorted(
                    distinct,
                    steps.minimum(num_distinct - 1),
                )
                # With more distinct values than knots, select rows whose
                # mid-ranks are closest to normal quantiles spaced evenly
                # between the extremes. Mid-ranks never decrease along rows.
                lower = _ndtri(probabilities[..., :1])
                upper = _ndtri(probabilities.gather(-1, last))
                quantiles = torch.special.ndtr(
                    lower.lerp(
                        upper,
                        steps.to(probabilities.dtype) / (max_knots - 1),
                    )
                )
                above = torch.searchsorted(probabilities, quantiles).minimum(
                    last
                )
                below = (above - 1).clamp_(min=0)
                closer = (quantiles - probabilities.gather(-1, below)) < (
                    probabilities.gather(-1, above) - quantiles
                )
                spaced = torch.where(closer, below, above)
                spaced[..., :1] = 0
                spaced[..., -1:] = last
                positions = torch.where(
                    num_distinct <= max_knots,
                    positions,
                    spaced,
                )

            missing = count == 0
            knots.append(
                (
                    values.gather(-1, positions).masked_fill_(
                        missing, torch.nan
                    ),
                    probabilities.gather(-1, positions).masked_fill_(
                        missing,
                        torch.nan,
                    ),
                )
            )

        values, probabilities = zip(*knots, strict=True)
        self._set_buffer("_values", torch.cat(values, dim=-2))
        self._set_buffer("_probabilities", torch.cat(probabilities, dim=-2))

    def _transform(self, table: TableTensor) -> TableTensor:
        numerical = table.numerical
        columns = numerical.movedim(-1, -2)  # [..., C, R]
        values = self._values.flatten(end_dim=-2)
        probabilities = self._probabilities.flatten(end_dim=-2)
        output = torch.empty_like(numerical)
        # Rows transform on their own, so chunks of rows bound the
        # interpolation temporaries of about a dozen values per cell.
        size = split_size(
            num_items=columns.size(-1),
            item_bytes=columns[..., :1].numel() * 12 * values.itemsize,
            device=numerical.device,
        )
        for rows, out in zip(
            _split_tensor(columns, size, dim=-1),
            _split_tensor(output, size, dim=-2),
            strict=True,
        ):
            quantiles = _batched_interp(
                rows.flatten(end_dim=-2).to(values.dtype).contiguous(),
                values,
                probabilities,
            )
            normal = _ndtri(quantiles).reshape(rows.shape)
            out.copy_(normal.masked_fill_(rows.isnan(), torch.nan).mT)
        return table.replace_blocks(numerical=output)

    def __repr__(self, *, indent: int = 0) -> str:
        return (
            f"{' ' * indent}{self.__class__.__name__}("
            f"max_knots={self.max_knots})"
        )


class RobustScale(Processor, InvertibleMixin):
    """Center and scale each numerical column with median and quantile range.

    Columns whose lower and upper quantile coincide use a unit scale to keep
    the transform finite and invertible. NaN and infinite values are ignored
    when fitting statistics and preserved during the transform.

    Args:
        quantile_range: Percentile pair ``(low, high)`` in ``[0, 100]``
            used as the scale.
    """

    handles_stypes = (Stype.numerical,)
    requires_fit = True

    median: Tensor
    scale: Tensor

    def __init__(
        self,
        *,
        quantile_range: tuple[float, float] = (25.0, 75.0),
    ) -> None:
        super().__init__()
        low, high = quantile_range
        if not 0 <= low <= high <= 100:
            raise ValueError(
                "quantile_range must satisfy 0 <= low <= high <= 100."
            )
        self.quantile_range = (low, high)
        self.register_buffer("median", torch.empty(0))
        self.register_buffer("scale", torch.empty(0))

    def _fit(
        self,
        table: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        numerical = table.numerical
        finite_or_nan = numerical.masked_fill(~_isfinite(numerical), torch.nan)
        q_low, q_high = (value / 100.0 for value in self.quantile_range)
        # 'nanquantile' requires single or double precision input.
        quantile_input = finite_or_nan.to(
            dtype=torch.promote_types(numerical.dtype, torch.float32),
        )
        q = quantile_input.new_tensor([q_low, 0.5, q_high])
        # 'nanquantile' allocates several copies of its input, including
        # int64 sort indices, which chunks of the independent columns bound.
        size = split_size(
            num_items=quantile_input.size(-1),
            item_bytes=quantile_input[..., :1].numel()
            * 4
            * torch.int64.itemsize,
            device=quantile_input.device,
        )
        lower, median, upper = torch.cat(
            [
                chunk.nanquantile(q, dim=-2, keepdim=True)
                for chunk in _split_tensor(quantile_input, size, dim=-1)
            ],
            dim=-1,
        )
        self._set_buffer("median", median.to(dtype=numerical.dtype))
        scale = torch.where(lower == upper, 1.0, upper - lower)
        self._set_buffer("scale", scale.to(dtype=numerical.dtype))

    def _transform(self, table: TableTensor) -> TableTensor:
        numerical = (table.numerical - self.median).div_(self.scale)
        return table.replace_blocks(numerical=numerical)

    def _inverse_transform(self, table: TableTensor) -> TableTensor:
        numerical = (table.numerical * self.scale).add_(self.median)
        return table.replace_blocks(numerical=numerical)

    def __repr__(self, *, indent: int = 0) -> str:
        return (
            f"{' ' * indent}{self.__class__.__name__}("
            f"quantile_range={self.quantile_range})"
        )


# ---- sigma_clip ----

class ClipSigma(Processor):
    """Two-stage z-score outlier clipping.

    The first pass masks values outside the initial z-score bounds, then the
    second pass refits bounds on the remaining values. NaN and infinite
    values are ignored when fitting statistics, and NaN values are preserved.

    Args:
        threshold: Positive z-score multiplier setting how many standard
            deviations from the mean mark the clipping bounds.
        method: ``"hard"`` clamps to the fitted bounds; ``"log"`` expands
            them outward by ``log1p(abs(x))`` before clamping each value.
    """

    handles_stypes = (Stype.numerical,)
    requires_fit = True

    lower_bound: Tensor
    upper_bound: Tensor

    def __init__(
        self,
        *,
        threshold: float = 4.0,
        method: Literal["hard", "log"] = "hard",
    ) -> None:
        super().__init__()
        if threshold <= 0:
            raise ValueError("threshold must be positive.")
        self.threshold = threshold
        self.method = method
        self.register_buffer("lower_bound", torch.empty(0))
        self.register_buffer("upper_bound", torch.empty(0))

    def _fit(
        self,
        table: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> None:

        numerical = table.numerical
        assert not numerical.requires_grad
        finite = _isfinite(numerical)
        count_finite = finite.sum(dim=-2, keepdim=True)
        finite_or_nan = numerical.masked_fill(~finite, torch.nan)

        # Compute finite mean and standard deviation:
        mean = finite_or_nan.nansum(-2, keepdim=True).div_(count_finite)
        mean.masked_fill_(mean.isnan(), 0.0)

        var = finite_or_nan.sub_(mean).square_().nansum(-2, keepdim=True)
        del finite_or_nan
        var /= (count_finite - 1).clamp_(min=1)
        std = var.sqrt().clamp(min=1e-6)

        # Find values within range (non-finite values are never kept):
        lower = mean - self.threshold * std
        upper = mean + self.threshold * std
        keep = (numerical >= lower).logical_and_(numerical <= upper)
        keep &= finite
        del finite
        count = keep.sum(dim=-2, keepdim=True)

        # Compute mean and standard deviation of kept values:
        kept_mean = torch.where(keep, numerical, 0.0).sum(-2, keepdim=True)
        kept_mean /= count.clamp(min=1)

        centered = numerical.sub(kept_mean).masked_fill_(~keep, 0.0)
        denominator = (count - 1).clamp(min=1)
        kept_var = centered.square_().sum(-2, keepdim=True) / denominator
        del centered
        kept_std = kept_var.sqrt().clamp(min=1e-6)

        has_kept = count > 0
        mean = torch.where(has_kept, kept_mean, mean)
        std = torch.where(has_kept, kept_std, std)

        self._set_buffer("lower_bound", mean - self.threshold * std)
        self._set_buffer("upper_bound", mean + self.threshold * std)

    def _transform(self, table: TableTensor) -> TableTensor:
        numerical = table.numerical
        if self.method == "hard":
            return table.replace_blocks(
                numerical=numerical.clamp(self.lower_bound, self.upper_bound)
            )
        assert self.method == "log"
        dtype = torch.promote_types(numerical.dtype, self.lower_bound.dtype)
        if torch.is_grad_enabled():
            log_abs = numerical.abs().log1p().to(dtype)
            clipped = torch.maximum(self.lower_bound - log_abs, numerical)
            clipped = torch.minimum(log_abs + self.upper_bound, clipped)
            return table.replace_blocks(numerical=clipped)

        out = torch.empty_like(numerical, dtype=dtype)
        # Chunks of rows bound the temporary besides the output.
        size = split_size(
            num_items=numerical.size(-2),
            item_bytes=math.prod(out.size()[:-2])
            * out.size(-1)
            * out.element_size(),
            device=out.device,
        )
        for inp, clipped in zip(
            _split_tensor(numerical, size, dim=-2),
            _split_tensor(out, size, dim=-2),
            strict=True,
        ):
            log_abs = inp.abs().log1p_().to(dtype)
            torch.sub(self.lower_bound, log_abs, out=clipped)
            torch.maximum(clipped, inp, out=clipped)
            torch.minimum(log_abs.add_(self.upper_bound), clipped, out=clipped)
        return table.replace_blocks(numerical=out)

    def __repr__(self, *, indent: int = 0) -> str:
        extra = "" if self.method == "hard" else f", method={self.method!r}"
        return (
            f"{' ' * indent}{self.__class__.__name__}("
            f"threshold={self.threshold}{extra})"
        )


class Standardize(Processor, InvertibleMixin):
    """Center and scale each numerical column.

    Constant columns use a unit scale to keep the transform finite and
    invertible. NaN and infinite values are ignored when fitting statistics
    and preserved during the transform.

    Args:
        eps: Value added to each fitted standard deviation.
    """

    handles_stypes = (Stype.numerical,)
    requires_fit = True

    mean: Tensor
    scale: Tensor

    def __init__(self, *, eps: float = 0.0) -> None:
        super().__init__()
        if eps < 0:
            raise ValueError("epsilon must be non-negative.")
        self.eps = eps
        self.register_buffer("mean", torch.empty(0))
        self.register_buffer("scale", torch.empty(0))

    def with_state(self, mean: Tensor | float, scale: Tensor | float) -> Self:
        """Set fixed statistics in place and disable refitting.

        Args:
            mean: The mean to subtract.
            scale: The scale to divide by.
        """
        mean = torch.atleast_1d(torch.as_tensor(mean))
        scale = torch.atleast_1d(torch.as_tensor(scale))
        self._set_buffer("mean", mean)
        self._set_buffer("scale", scale)
        self.requires_fit = False
        return self

    def _fit(
        self,
        table: TableTensor,
        *,
        generator: torch.Generator | None = None,
    ) -> None:

        finite = _isfinite(table.numerical)
        count = finite.sum(dim=-2, keepdim=True)
        finite_or_nan = table.numerical.masked_fill(~finite, torch.nan)

        self._set_buffer(
            "mean", finite_or_nan.nansum(-2, keepdim=True).div_(count)
        )
        self.mean.masked_fill_(self.mean.isnan(), 0.0)

        var = finite_or_nan.sub_(self.mean).square_().nansum(-2, keepdim=True)
        var /= count
        var.masked_fill_(var.isnan(), 0.0)

        self._set_buffer("scale", var.sqrt())
        if self.eps == 0:
            mask = _constant_feature_mask(var, self.mean, num_samples=count)
            self.scale[mask] = 1.0
        else:
            self.scale.add_(self.eps)

    def _transform(self, table: TableTensor) -> TableTensor:
        mean = self.mean.to(table.device)
        scale = self.scale.to(table.device)
        numerical = (table.numerical - mean).div_(scale)
        return table.replace_blocks(numerical=numerical)

    def _inverse_transform(self, table: TableTensor) -> TableTensor:
        numerical = table.numerical.unflatten(-1, (self.scale.size(-1), -1))
        numerical = numerical * self.scale.to(table.device).unsqueeze(-1)
        numerical.add_(self.mean.to(table.device).unsqueeze(-1))
        return table.replace_blocks(numerical=numerical.flatten(-2))

    def __repr__(self, *, indent: int = 0) -> str:
        if self.eps == 0:
            return super().__repr__(indent=indent)
        return f"{' ' * indent}{self.__class__.__name__}(eps={self.eps})"
