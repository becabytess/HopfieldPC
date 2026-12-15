"""
Spatial upsampling node for predictive coding graphs.

Provides ``Upsample``, the weightless spatial counterpart to ``MaxPool`` and
``AvgPool``. Supports 1D, 2D, and 3D spatial upsampling in channels-last
layout ``(Batch, Spatial..., Channels)`` using ``"nearest"`` or
``"bilinear"`` interpolation via ``jax.image.resize``.

Paired with a subsequent ``ConvNode``, ``Upsample`` enables spatial decoder
architectures (autoencoders, U-Nets, generative decoders) without transposed
convolution checkerboard artifacts.

muPC scaling note
-----------------
Like pooling, ``Upsample`` is a weightless spatial transformation rather than an
identity skip-connection merge, so its ``"in"`` slot stays variance-scalable
(``is_variance_scalable=True``, ``is_skip_connection=False``). Nearest-neighbor
interpolation replicates input values directly and preserves per-element
variance exactly (``v = 1.0``). Bilinear interpolation computes a convex
combination of adjacent cells; on spatially correlated feature maps produced by
convolutions, variance approaches ``1.0`` (whereas an uncorrelated-pixel
estimate ``sum(w^2) ~ 0.39`` in 2D would over-amplify across multi-stage
decoders). ``get_variance_factor`` returns ``1.0`` for both methods.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Dict, Optional, Tuple, TYPE_CHECKING

import jax
import jax.numpy as jnp

from fabricpc.core.activations import IdentityActivation
from fabricpc.core.energy import GaussianEnergy
from fabricpc.core.initializers import NormalInitializer
from fabricpc.core.types import NodeInfo, NodeParams, NodeState
from fabricpc.nodes.base import NodeBase, SlotSpec

if TYPE_CHECKING:
    from fabricpc.core.activations import ActivationBase
    from fabricpc.core.energy import EnergyFunctional
    from fabricpc.core.initializers import InitializerBase

_VALID_METHODS = ("nearest", "bilinear")


class Upsample(NodeBase):
    """
    Spatial upsampling node (1D, 2D, 3D) with no learnable parameters.

    Resizes incoming feature maps along spatial axes to match the declared
    output ``shape`` in channels-last format ``(Batch, Spatial..., Channels)``.

    Args:
        shape:        Output shape excluding batch dimension: ``(spatial..., C)``.
        name:         Node name.
        scale_factor: Optional integer upsampling factor per spatial axis
                      (e.g. ``(2, 2)``). When set, ``initialize_params``
                      verifies ``in_spatial * scale_factor == out_spatial``.
                      When ``None``, resizes directly to ``shape[:-1]``
                      provided each spatial axis is non-shrinking.
        method:       Interpolation method: ``"nearest"`` (default) or
                      ``"bilinear"``.
        activation:   Activation function. Default: ``IdentityActivation()``.
        energy:       Energy functional. Default: ``GaussianEnergy()``.
        latent_init:  Latent state initializer. Default: ``NormalInitializer()``.
    """

    def __init__(
        self,
        shape: Tuple[int, ...],
        name: str,
        scale_factor: Optional[Tuple[int, ...]] = None,
        method: str = "nearest",
        activation: "ActivationBase" = IdentityActivation(),
        energy: "EnergyFunctional" = GaussianEnergy(),
        latent_init: "InitializerBase" = NormalInitializer(),
    ):
        if not isinstance(method, str) or method.lower() not in _VALID_METHODS:
            raise ValueError(
                f"Upsample method must be one of {_VALID_METHODS}, got {method!r}."
            )
        normalized_method = method.lower()

        if scale_factor is not None:
            if isinstance(scale_factor, (str, bytes)) or not isinstance(
                scale_factor, Sequence
            ):
                raise TypeError(
                    f"Upsample scale_factor must be a sequence of positive integers "
                    f"or None, got {scale_factor!r}."
                )
            scale_factor = tuple(scale_factor)

        super().__init__(
            shape=shape,
            name=name,
            activation=activation,
            energy=energy,
            latent_init=latent_init,
            scale_factor=scale_factor,
            method=normalized_method,
        )

    @staticmethod
    def get_slots() -> Dict[str, SlotSpec]:
        return {"in": SlotSpec(name="in", is_multi_input=True)}

    @staticmethod
    def get_variance_factor(
        source_shape: Tuple[int, ...],
        config: Dict[str, Any],
        weight_init: Optional["InitializerBase"],
    ) -> float:
        """Spatial upsampling preserves feature variance on correlated maps."""
        return 1.0

    @staticmethod
    def initialize_params(
        key: jax.Array,
        node_shape: Tuple[int, ...],
        input_shapes: Dict[str, Tuple[int, ...]],
        weight_init: Optional["InitializerBase"] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> NodeParams:
        """Validate spatial rank, channels, and upsampling geometry fail-fast."""
        config = config or {}
        spatial_rank = len(node_shape) - 1
        if spatial_rank not in (1, 2, 3):
            raise ValueError(
                f"Upsample shape must have 2-4 elements (spatial_rank 1/2/3). "
                f"Got shape={node_shape}."
            )
        for axis, dim in enumerate(node_shape):
            if not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0:
                raise ValueError(
                    f"Upsample shape dimensions must be positive integers, "
                    f"got shape={node_shape} (invalid entry at axis {axis})."
                )

        scale_factor = config.get("scale_factor")
        if scale_factor is not None:
            if len(scale_factor) != spatial_rank:
                raise ValueError(
                    f"Upsample: scale_factor length {len(scale_factor)} must equal "
                    f"spatial_rank {spatial_rank} inferred from shape={node_shape}."
                )
            for axis, factor in enumerate(scale_factor):
                if (
                    not isinstance(factor, int)
                    or isinstance(factor, bool)
                    or factor <= 0
                ):
                    raise ValueError(
                        f"Upsample: scale_factor entries must be positive integers, "
                        f"got {scale_factor!r} (invalid entry at axis {axis})."
                    )

        declared_spatial = tuple(node_shape[:-1])
        declared_channels = node_shape[-1]

        for edge_key, in_shape in input_shapes.items():
            if len(in_shape) != len(node_shape):
                raise ValueError(
                    f"Upsample expected rank-{len(node_shape)} input matching "
                    f"shape={node_shape}, but edge '{edge_key}' supplies {tuple(in_shape)}."
                )
            if in_shape[-1] != declared_channels:
                raise ValueError(
                    f"Upsample preserves channels but declares {declared_channels} "
                    f"while edge '{edge_key}' supplies {in_shape[-1]} (input shape "
                    f"{tuple(in_shape)})."
                )
            in_spatial = tuple(in_shape[:-1])
            if scale_factor is not None:
                expected_spatial = tuple(
                    n * f for n, f in zip(in_spatial, scale_factor)
                )
                if expected_spatial != declared_spatial:
                    raise ValueError(
                        f"Upsample declared output spatial shape {declared_spatial} "
                        f"but edge '{edge_key}' (input spatial {in_spatial}, "
                        f"scale_factor={scale_factor}) produces {expected_spatial}."
                    )
            else:
                for axis, (n_in, n_out) in enumerate(zip(in_spatial, declared_spatial)):
                    if n_out < n_in:
                        raise ValueError(
                            f"Upsample requires output spatial dims >= input spatial "
                            f"dims on axis {axis}, got input {in_spatial} -> "
                            f"declared {declared_spatial} on edge '{edge_key}'."
                        )

        return NodeParams(weights={}, biases={})

    @staticmethod
    def predict(
        params: NodeParams,
        inputs: Dict[str, jnp.ndarray],
        state: NodeState,
        node_info: NodeInfo,
    ) -> Tuple[jnp.ndarray, None]:
        """Sum incoming edges, spatially resize, and apply activation."""
        if not inputs:
            raise ValueError(
                f"Upsample node '{node_info.name}' received no input edges."
            )
        input_iter = iter(inputs.values())
        x_sum = next(input_iter)
        for x in input_iter:
            x_sum = x_sum + x

        target_shape = (x_sum.shape[0], *node_info.shape)
        method = node_info.node_config["method"]

        pre_activation = jax.image.resize(
            x_sum,
            shape=target_shape,
            method=method,
            antialias=False,
        )

        activation = node_info.activation
        z_mu = type(activation).forward(pre_activation, activation.config)
        return z_mu, None
