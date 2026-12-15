"""
Generative Convolutional Autoencoder — ImageNette Experiment
============================================================

Evaluates spatial convolutional generative predictive coding on ImageNette
(64x64 RGB) using ``Upsample`` + ``ConvNode`` in the decoder, comparing:

  - ``epc``      Error-parameterized PC (``EPCInference``)
  - ``spc``      State-based PC (``InferenceSGDNormClip``)
  - ``backprop`` End-to-end backpropagation on the identical graph
  - ``ema``      Bottleneck ``HopfieldLinear`` with EMA bank adaptation
  - ``kalman``   Bottleneck ``HopfieldLinear`` with Kalman uncertainty adaptation
  - ``momentum`` Bottleneck ``HopfieldLinear`` with momentum bank adaptation
  - ``hybrid``   Bottleneck ``HopfieldLinear`` with Kalman + momentum adaptation
  - ``jku``      Bottleneck ``JKUHopfieldLinear`` with trainable lookup patterns

Architecture (64x64x3)::

    input_img (64,64,3)
      -> ConvNode(64,64,32)  -> AvgPool(32,32,32)
      -> ConvNode(32,32,64)  -> AvgPool(16,16,64)
      -> ConvNode(16,16,128) -> AvgPool(8,8,128)
      -> ConvNode(8,8,128)   -> AvgPool(4,4,128)
      -> Linear(128, flatten_input=True, tanh)          [bottleneck]
      -> Linear((4,4,128), flatten_input=True, gelu)    [dec_proj]
      -> Upsample(8,8,128)   -> ConvNode(8,8,128)
      -> Upsample(16,16,128) -> ConvNode(16,16,64)
      -> Upsample(32,32,64)  -> ConvNode(32,32,32)
      -> Upsample(64,64,32)  -> ConvNode(64,64,3, tanh + GaussianEnergy)

Experimental protocol:
1. Measures the init error-Hessian spectrum and ``EPCInference.regime`` verdict
   (optionally tracking ``RegimeProbe`` over training via ``--track_regime N``)
   to distinguish backprop-like ePC runs from true PC-equilibrium relaxation.
2. Logs held-out validation MSE, PSNR (dB), and target energy every
   ``--eval_every`` epochs.
3. Supports ``--n_trials N`` paired multi-seed runs (reporting mean +/- SE and
   paired t-tests against ``backprop`` and the baseline PC solver when available).
4. Encodes held-out validation pairs into the learned bottleneck and linearly
   interpolates between them through the decoder, saving reconstruction
   comparison grids and latent-interpolation grids as PNG files.

Usage:
    # Fast CPU smoke test (tiny slice, 1 epoch):
    python examples/imagenette_generative_demo.py --smoke

    # Full Colab GPU comparison across baselines + Hopfield variants:
    python examples/imagenette_generative_demo.py --n_trials 3 --num_epochs 20 --eval_every 5
    python examples/imagenette_generative_demo.py --solvers ema,kalman,momentum,hybrid,jku --n_trials 3 --merge
    python examples/imagenette_generative_demo.py --solvers epc --epc_eta 3e-5 --num_epochs 20 --eval_every 5 --track_regime 100


Results (Colab T4 GPU, ImageNette 64x64, upsample=bilinear, 20 epochs, n_trials=3, seeds 42/1042/2042)
-----------------------------------------------------------------------------------------------------
Multi-seed comparison across solvers (19 nodes; 1,006,083 params, jku=1,011,203; Mean +/- SE).
Hopfield arms use ``--hopfield_solver epc`` (40 prototypes, beta=2.0, strength=0.25):

    solver    infer_eta  infer_steps  PSNR (dB)        MSE                 train time
    backprop  —          —            16.30 +/- 0.01   0.02345 +/- 0.00007  117.6 +/- 5.1s
    epc       3e-5       5            15.20 +/- 0.02   0.03020 +/- 0.00017  433.2 +/- 5.1s
    jku       3e-5       5            15.20 +/- 0.01   0.03021 +/- 0.00005  442.9 +/- 12.5s
    momentum  3e-5       5            15.19 +/- 0.03   0.03028 +/- 0.00019  454.1 +/- 11.4s
    kalman    3e-5       5            15.19 +/- 0.03   0.03029 +/- 0.00018  440.0 +/- 7.8s
    ema       3e-5       5            15.19 +/- 0.02   0.03029 +/- 0.00015  438.7 +/- 3.8s
    hybrid    3e-5       5            15.19 +/- 0.03   0.03029 +/- 0.00018  445.5 +/- 8.6s
    spc       0.1        20           11.29 +/- 0.21   0.07439 +/- 0.00351 1205.2 +/- 9.2s

Paired t-tests (n=3):
- vs backprop: epc -1.098 dB (t=-38.32, p=0.0007); jku -1.100 dB (p=0.0001);
  momentum -1.109 dB (p=0.0009); kalman -1.111 dB (p=0.0008); hybrid -1.112 dB (p=0.0008);
  ema -1.112 dB (p=0.0006); spc -5.004 dB (t=-25.19, p=0.0016).
- vs plain epc: jku -0.002 dB (t=-0.11, p=0.9204, ns); momentum -0.011 dB (t=-2.68, p=0.1158, ns);
  kalman -0.013 dB (t=-4.11, p=0.0545, ns); hybrid -0.014 dB (t=-4.22, p=0.0519, ns);
  ema -0.014 dB (t=-5.69, p=0.0295).

Hopfield comparison findings:
- All 4 adaptive-bank methods (EMA, Kalman, Momentum, Hybrid) completed 2,960 updates cleanly
  with <5% runtime overhead over plain ePC, clustering within -0.011 to -0.014 dB of plain ePC
  under epc's stable backprop-like regime (f_bar=0.00 at epc_eta=3e-5, T=5).
- JKU (trainable lookup table, 1 retrieval step) matched plain ePC (15.20 dB, p=0.9204) with the
  lowest cross-seed SE (0.007 dB) among all PC solvers.

Single-seed RegimeProbe comparison (seed=42, epc_eta=3e-4 vs 3e-5):
- At epc_eta=3e-4 (the ResNet-18 CIFAR-10 default), init is stable (lambda_max=153.5,
  eta*lambda_max=0.046), but lambda_max jumps to 10,451 by epoch 2 (eta*lambda_max=3.14 > 2,
  output-gradient reversal flagged) and reaches 65,786 by epoch 19, collapsing reconstructions
  (9.37 dB vs 13.74 dB peak at epoch 10).
- Under the backprop control, lambda_max grows smoothly from 271 to 7,253 (10x smaller),
  confirming the 65,786 spike is driven by ePC's unstable relaxation.
- Setting epc_eta=3e-5 (the demo default) keeps eta*lambda_max < 2 through all 20 epochs
  (lambda_max climbs 155.9 -> 29,920; reversal and instability never flagged), recovering
  monotonic convergence across all 3 seeds (backprop-like regime at init: f_bar=0.00).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from fabricpc import setup_jax
from fabricpc.core import (
    EPCInference,
    GaussianEnergy,
    GeluActivation,
    InferenceSGDNormClip,
    MuPCInitializer,
    TanhActivation,
    epsilon_spectrum,
)
from fabricpc.core.inference import InferenceBase, run_inference
from fabricpc.core.mupc import MuPCConfig
from fabricpc.core.topology import Edge
from fabricpc.core.types import (
    GraphParams,
    GraphStructure,
    NodeBuffers,
    NodeParams,
)
from fabricpc.experiments.statistics import descriptive_stats, paired_ttest
from fabricpc.graph_assembly import TaskMap, graph
from fabricpc.graph_initialization import initialize_params
from fabricpc.graph_initialization.state_initializer import initialize_graph_state
from fabricpc.hopfield import (
    HopfieldEMAConfig,
    HopfieldHybridConfig,
    HopfieldKalmanConfig,
    HopfieldMomentumConfig,
    initialize_hopfield_ema,
    initialize_hopfield_hybrid,
    initialize_hopfield_kalman,
    initialize_hopfield_momentum,
)
from fabricpc.nodes import (
    AvgPool,
    ConvNode,
    HopfieldLinear,
    IdentityNode,
    JKUHopfieldLinear,
    Linear,
    NodeBase,
    Upsample,
)
from fabricpc.training import EvalMetric, RegimeProbe, build_clamps, evaluate, train
from fabricpc.training.trainer import Algorithm, convert_batch
from fabricpc.utils.data import ImageNetteLoader

setup_jax()
jax.config.update("jax_default_prng_impl", "threefry2x32")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generative Convolutional PC Autoencoder on ImageNette"
    )
    parser.add_argument(
        "--solvers",
        type=str,
        default="epc,spc,backprop,ema,kalman,momentum,hybrid,jku",
        help=(
            "Comma-separated arms from "
            "{epc,spc,backprop,ema,kalman,momentum,hybrid,jku}"
        ),
    )
    parser.add_argument(
        "--hopfield_solver",
        type=str,
        default="epc",
        choices=["epc", "spc"],
        help="PC solver used for the Hopfield arms (default: epc)",
    )
    parser.add_argument("--hopfield_prototypes", type=int, default=40)
    parser.add_argument("--hopfield_strength", type=float, default=0.25)
    parser.add_argument("--hopfield_beta", type=float, default=2.0)
    parser.add_argument("--hopfield_alpha", type=float, default=0.25)
    parser.add_argument("--hopfield_gamma", type=float, default=0.5)
    parser.add_argument("--hopfield_process_noise", type=float, default=0.25)
    parser.add_argument("--hopfield_noise_floor", type=float, default=1.0)
    parser.add_argument("--hopfield_initial_uncertainty", type=float, default=1.0)
    parser.add_argument("--jku_retrieval_steps", type=int, default=1)
    parser.add_argument("--num_epochs", type=int, default=20)
    parser.add_argument(
        "--eval_every",
        type=int,
        default=5,
        help="Evaluate validation MSE/PSNR every N epochs (0 disables intermediate eval)",
    )
    parser.add_argument(
        "--n_trials",
        type=int,
        default=1,
        help="Number of paired random-seed trials per solver (default: 1)",
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--image_size", type=int, default=64)
    parser.add_argument("--latent_dim", type=int, default=128)
    parser.add_argument(
        "--upsample",
        type=str,
        default="bilinear",
        choices=["nearest", "bilinear"],
        help="Spatial upsampling interpolation method (default: bilinear)",
    )
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--epc_eta", type=float, default=3e-5)
    parser.add_argument("--epc_steps", type=int, default=5)
    parser.add_argument("--spc_eta", type=float, default=0.1)
    parser.add_argument("--spc_steps", type=int, default=20)
    parser.add_argument(
        "--track_regime",
        type=int,
        default=0,
        help="Run RegimeProbe every N updates when > 0 (ePC/backprop)",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="Merge solver results into existing summary.json / reconstructions in --output_dir",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train_split", type=str, default="train")
    parser.add_argument("--val_split", type=str, default="validation")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="outputs/imagenette_generative",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Fast CPU smoke test on a tiny slice (train[:32], validation[:16], 1 epoch)",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Graph Construction (Shared Autoencoder + Encoder/Decoder Views)
# ---------------------------------------------------------------------------


def _make_bottleneck_node(
    latent_dim: int,
    hopfield_variant: Optional[str],
    args=None,
) -> NodeBase:
    w_init = MuPCInitializer()
    act = TanhActivation()
    if hopfield_variant is None:
        return Linear(
            shape=(latent_dim,),
            flatten_input=True,
            activation=act,
            weight_init=w_init,
            name="bottleneck",
        )
    if hopfield_variant in ("ema", "kalman", "momentum", "hybrid"):
        return HopfieldLinear(
            shape=(latent_dim,),
            name="bottleneck",
            hopfield_strength=args.hopfield_strength,
            beta=args.hopfield_beta,
            flatten_input=True,
            activation=act,
            weight_init=w_init,
        )
    if hopfield_variant == "jku":
        return JKUHopfieldLinear(
            shape=(latent_dim,),
            name="bottleneck",
            num_patterns=args.hopfield_prototypes,
            retrieval_steps=args.jku_retrieval_steps,
            beta=args.hopfield_beta,
            hopfield_strength=args.hopfield_strength,
            flatten_input=True,
            activation=act,
            weight_init=w_init,
        )
    raise ValueError(f"Unsupported hopfield_variant={hopfield_variant!r}")


def _encoder_nodes_and_edges(
    image_size: int,
    latent_dim: int,
    hopfield_variant: Optional[str] = None,
    args=None,
):
    if image_size <= 0 or image_size % 16 != 0:
        raise ValueError(
            f"image_size must be a positive multiple of 16, got {image_size}"
        )

    act = GeluActivation()
    w_init = MuPCInitializer()

    input_img = IdentityNode(shape=(image_size, image_size, 3), name="input_img")
    nodes: List[NodeBase] = [input_img]
    edges: List[Edge] = []
    prev: NodeBase = input_img
    spatial = image_size

    for idx, ch in enumerate((32, 64, 128, 128), start=1):
        conv = ConvNode(
            shape=(spatial, spatial, ch),
            kernel_size=(3, 3),
            padding="SAME",
            activation=act,
            weight_init=w_init,
            name=f"enc_conv{idx}",
        )
        spatial //= 2
        pool = AvgPool(
            shape=(spatial, spatial, ch),
            window_shape=(2, 2),
            name=f"enc_pool{idx}",
        )
        nodes.extend([conv, pool])
        edges.extend(
            [
                Edge(source=prev, target=conv.slot("in")),
                Edge(source=conv, target=pool.slot("in")),
            ]
        )
        prev = pool

    bottleneck = _make_bottleneck_node(latent_dim, hopfield_variant, args)
    nodes.append(bottleneck)
    edges.append(Edge(source=prev, target=bottleneck.slot("in")))
    return nodes, edges, input_img, bottleneck


def _decoder_nodes_and_edges(
    image_size: int,
    upsample_method: str,
    bottleneck_node: NodeBase,
):
    s1, s2, s3, s4 = image_size // 2, image_size // 4, image_size // 8, image_size // 16
    act = GeluActivation()
    w_init = MuPCInitializer()

    dec_proj = Linear(
        shape=(s4, s4, 128),
        flatten_input=True,
        activation=act,
        weight_init=w_init,
        name="dec_proj",
    )
    nodes: List[NodeBase] = [dec_proj]
    edges: List[Edge] = [Edge(source=bottleneck_node, target=dec_proj.slot("in"))]
    prev: NodeBase = dec_proj

    stage_specs = (
        (s3, 128, 128),
        (s2, 128, 64),
        (s1, 64, 32),
        (image_size, 32, 3),
    )
    for idx, (spatial, up_ch, out_ch) in enumerate(stage_specs, start=1):
        is_last = idx == len(stage_specs)
        up = Upsample(
            shape=(spatial, spatial, up_ch),
            scale_factor=(2, 2),
            method=upsample_method,
            name=f"up{idx}",
        )
        conv = ConvNode(
            shape=(spatial, spatial, out_ch),
            kernel_size=(3, 3),
            padding="SAME",
            activation=TanhActivation() if is_last else act,
            energy=GaussianEnergy(),
            weight_init=w_init,
            name="output_img" if is_last else f"dec_conv{idx}",
        )
        nodes.extend([up, conv])
        edges.extend(
            [
                Edge(source=prev, target=up.slot("in")),
                Edge(source=up, target=conv.slot("in")),
            ]
        )
        prev = conv

    return nodes, edges, prev


def build_autoencoder_graph(
    image_size: int,
    latent_dim: int,
    upsample_method: str,
    inference: InferenceBase,
    hopfield_variant: Optional[str] = None,
    args=None,
) -> GraphStructure:
    enc_nodes, enc_edges, input_img, bottleneck = _encoder_nodes_and_edges(
        image_size, latent_dim, hopfield_variant=hopfield_variant, args=args
    )
    dec_nodes, dec_edges, output_img = _decoder_nodes_and_edges(
        image_size, upsample_method, bottleneck
    )
    return graph(
        nodes=enc_nodes + dec_nodes,
        edges=enc_edges + dec_edges,
        task_map=TaskMap(x=input_img, y=output_img),
        inference=inference,
        scaling=MuPCConfig(include_output=True),
    )


def build_encoder_graph(
    image_size: int,
    latent_dim: int,
    inference: InferenceBase,
) -> GraphStructure:
    enc_nodes, enc_edges, input_img, bottleneck = _encoder_nodes_and_edges(
        image_size, latent_dim
    )
    return graph(
        nodes=enc_nodes,
        edges=enc_edges,
        task_map=TaskMap(x=input_img, y=bottleneck),
        inference=inference,
        scaling=MuPCConfig(include_output=False),
    )


def build_decoder_graph(
    image_size: int,
    latent_dim: int,
    upsample_method: str,
    inference: InferenceBase,
) -> GraphStructure:
    bottleneck_src = IdentityNode(shape=(latent_dim,), name="bottleneck")
    dec_nodes, dec_edges, output_img = _decoder_nodes_and_edges(
        image_size, upsample_method, bottleneck_src
    )
    return graph(
        nodes=[bottleneck_src] + dec_nodes,
        edges=dec_edges,
        task_map=TaskMap(x=bottleneck_src, y=output_img),
        inference=inference,
        scaling=MuPCConfig(include_output=True),
    )


def slice_params(full_params: GraphParams, subgraph: GraphStructure) -> GraphParams:
    """Extract parameter slice for an encoder or decoder subgraph."""
    sliced = {}
    for name, node in subgraph.nodes.items():
        if node.node_info.in_degree == 0:
            sliced[name] = NodeParams(weights={}, biases={})
        else:
            src_p = full_params.nodes[name]
            valid_edges = set(node.node_info.in_edges)
            sliced[name] = NodeParams(
                weights={k: v for k, v in src_p.weights.items() if k in valid_edges},
                biases=src_p.biases,
            )
    return GraphParams(nodes=sliced)


# ---------------------------------------------------------------------------
# Metrics, Generation & Pure-Python PNG Grid Writer
# ---------------------------------------------------------------------------


def _mse_01_fn(state, batch, structure):
    y_01 = 0.5 * jnp.asarray(batch["y"]) + 0.5
    pred_01 = 0.5 * state.nodes[structure.task_map["y"]].z_mu + 0.5
    mse = jnp.mean((pred_01 - y_01) ** 2, axis=(1, 2, 3))
    return mse, jnp.ones(mse.shape)


def _target_energy_fn(state, batch, structure):
    y = jnp.asarray(batch["y"])
    out_name = structure.task_map["y"]
    node_info = structure.nodes[out_name].node_info
    e = type(node_info.energy).energy(
        y, state.nodes[out_name].z_mu, node_info.energy.config
    )
    # GaussianEnergy sums over (H, W, C=3); normalizing by H*W yields 6 * mse_01.
    n_positions = float(y.shape[1] * y.shape[2])
    return e, jnp.full(e.shape, n_positions)


GENERATIVE_METRICS = {
    "target_energy": EvalMetric(fn=_target_energy_fn),
    "mse": EvalMetric(fn=_mse_01_fn),
    "psnr": EvalMetric(
        fn=_mse_01_fn,
        finalize=lambda mean_mse: -10.0 * math.log10(max(float(mean_mse), 1e-12)),
    ),
}


def reconstruct_batch(
    params: GraphParams,
    structure: GraphStructure,
    images: np.ndarray,
    algorithm: str,
    rng_key: jax.Array,
    node_buffers: Optional[Dict[str, NodeBuffers]] = None,
) -> np.ndarray:
    """Reconstruct a batch of normalized images in [-1, 1], returning [0, 1] float32."""
    clamps = build_clamps({"x": jnp.asarray(images)}, structure, clamp_target=False)
    state = initialize_graph_state(
        structure,
        images.shape[0],
        rng_key,
        clamps=clamps,
        params=params,
        node_buffers=node_buffers,
    )
    if algorithm == "pc":
        state = run_inference(params, state, clamps, structure)
    pred = np.asarray(state.nodes[structure.task_map["y"]].z_mu)
    return np.clip(0.5 * pred + 0.5, 0.0, 1.0)


def interpolate_latents(
    trained_params: GraphParams,
    image_size: int,
    latent_dim: int,
    upsample_method: str,
    inference: InferenceBase,
    images: np.ndarray,
    n_steps: int = 8,
    rng_key: Optional[jax.Array] = None,
) -> np.ndarray:
    """Encode pairs of validation images and linearly interpolate through the decoder."""
    if rng_key is None:
        rng_key = jax.random.PRNGKey(0)
    n_pairs = images.shape[0] // 2
    if n_pairs < 1:
        raise ValueError(
            f"Need at least 2 images to interpolate latents, got {images.shape[0]}."
        )
    enc_struct = build_encoder_graph(image_size, latent_dim, inference)
    dec_struct = build_decoder_graph(image_size, latent_dim, upsample_method, inference)
    enc_params = slice_params(trained_params, enc_struct)
    dec_params = slice_params(trained_params, dec_struct)

    pair_imgs = jnp.asarray(images[: n_pairs * 2])

    clamps_enc = build_clamps({"x": pair_imgs}, enc_struct, clamp_target=False)
    enc_state = initialize_graph_state(
        enc_struct, pair_imgs.shape[0], rng_key, clamps=clamps_enc, params=enc_params
    )
    latents = np.asarray(enc_state.nodes["bottleneck"].z_mu).reshape(
        n_pairs, 2, latent_dim
    )

    alphas = np.linspace(0.0, 1.0, n_steps, dtype=np.float32)[None, :, None]
    interp_z = (1.0 - alphas) * latents[:, 0:1, :] + alphas * latents[:, 1:2, :]
    flat_z = jnp.asarray(interp_z.reshape(n_pairs * n_steps, latent_dim))

    clamps_dec = build_clamps({"x": flat_z}, dec_struct, clamp_target=False)
    dec_state = initialize_graph_state(
        dec_struct, flat_z.shape[0], rng_key, clamps=clamps_dec, params=dec_params
    )
    decoded = np.asarray(dec_state.nodes["output_img"].z_mu)
    decoded_01 = np.clip(0.5 * decoded + 0.5, 0.0, 1.0)
    return decoded_01.reshape(n_pairs, n_steps, image_size, image_size, 3)


def save_rgb_png(rgb_uint8: np.ndarray, path: Path) -> None:
    """Write an (H, W, 3) uint8 array as an RGB PNG using stdlib zlib only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w, c = rgb_uint8.shape
    assert c == 3
    raw_rows = b"".join(b"\x00" + rgb_uint8[y].tobytes() for y in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", w, h, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_rows, level=6)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", idat)
        + _chunk(b"IEND", b"")
    )
    path.write_bytes(png_bytes)


def make_grid(tiles: np.ndarray, pad: int = 2) -> np.ndarray:
    """Arrange (rows, cols, H, W, 3) float [0, 1] tiles into one uint8 canvas."""
    rows, cols, h, w, _ = tiles.shape
    canvas_h = rows * h + (rows + 1) * pad
    canvas_w = cols * w + (cols + 1) * pad
    canvas = np.full((canvas_h, canvas_w, 3), 240, dtype=np.uint8)
    uint8_tiles = np.clip(tiles * 255.0, 0, 255).astype(np.uint8)
    for r in range(rows):
        for c in range(cols):
            y0 = pad + r * (h + pad)
            x0 = pad + c * (w + pad)
            canvas[y0 : y0 + h, x0 : x0 + w] = uint8_tiles[r, c]
    return canvas


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


ADAPTIVE_HOPFIELD_SOLVERS = ("ema", "kalman", "momentum", "hybrid")
HOPFIELD_SOLVERS = (*ADAPTIVE_HOPFIELD_SOLVERS, "jku")
ALL_SOLVERS = ("epc", "spc", "backprop", *HOPFIELD_SOLVERS)


def make_solver_spec(
    solver_name: str, args
) -> Tuple[Algorithm, InferenceBase, Optional[str]]:
    if solver_name == "epc":
        return (
            "pc",
            EPCInference(eta_infer=args.epc_eta, infer_steps=args.epc_steps),
            None,
        )
    if solver_name == "spc":
        return (
            "pc",
            InferenceSGDNormClip(eta_infer=args.spc_eta, infer_steps=args.spc_steps),
            None,
        )
    if solver_name == "backprop":
        return (
            "backprop",
            InferenceSGDNormClip(eta_infer=args.spc_eta, infer_steps=args.spc_steps),
            None,
        )
    if solver_name in HOPFIELD_SOLVERS:
        base_alg, base_inf, _ = make_solver_spec(args.hopfield_solver, args)
        return base_alg, base_inf, solver_name
    raise ValueError(f"Unknown solver {solver_name!r}; expected one of {ALL_SOLVERS}.")


def seed_hopfield_prototypes(
    params: GraphParams,
    train_loader: ImageNetteLoader,
    args,
    inference: InferenceBase,
    rng_key: jax.Array,
) -> jax.Array:
    """Encode initial training images to seed Hopfield bottleneck prototypes."""
    seed_imgs_list: List[np.ndarray] = []
    total = 0
    for bx, _ in train_loader:
        seed_imgs_list.append(bx)
        total += bx.shape[0]
        if total >= args.hopfield_prototypes:
            break
    if not seed_imgs_list:
        raise ValueError(
            f"Training split {args.train_split!r} yielded no images for prototype seeding."
        )
    seed_imgs = np.concatenate(seed_imgs_list, axis=0)
    if seed_imgs.shape[0] < args.hopfield_prototypes:
        reps = math.ceil(args.hopfield_prototypes / seed_imgs.shape[0])
        seed_imgs = np.tile(seed_imgs, (reps, 1, 1, 1))
    seed_imgs = seed_imgs[: args.hopfield_prototypes]

    enc_struct = build_encoder_graph(args.image_size, args.latent_dim, inference)
    enc_params = slice_params(params, enc_struct)
    clamps = build_clamps({"x": jnp.asarray(seed_imgs)}, enc_struct, clamp_target=False)
    enc_state = initialize_graph_state(
        enc_struct, seed_imgs.shape[0], rng_key, clamps=clamps, params=enc_params
    )
    return jax.lax.stop_gradient(enc_state.nodes["bottleneck"].z_mu)


def build_hopfield_train_options(
    hopfield_variant: Optional[str],
    init_prototypes: Optional[jax.Array],
    args,
) -> Tuple[Dict[str, Any], Optional[str]]:
    if hopfield_variant not in ADAPTIVE_HOPFIELD_SOLVERS or init_prototypes is None:
        return {}, None
    if hopfield_variant == "ema":
        return (
            {
                "hopfield_ema": HopfieldEMAConfig(
                    node_name="bottleneck", alpha=args.hopfield_alpha
                ),
                "hopfield_ema_state": initialize_hopfield_ema(init_prototypes),
            },
            "hopfield_ema_state",
        )
    if hopfield_variant == "momentum":
        return (
            {
                "hopfield_momentum": HopfieldMomentumConfig(
                    node_name="bottleneck", gamma=args.hopfield_gamma
                ),
                "hopfield_momentum_state": initialize_hopfield_momentum(
                    init_prototypes
                ),
            },
            "hopfield_momentum_state",
        )
    if hopfield_variant == "kalman":
        return (
            {
                "hopfield_kalman": HopfieldKalmanConfig(
                    node_name="bottleneck",
                    process_noise=args.hopfield_process_noise,
                    noise_floor=args.hopfield_noise_floor,
                ),
                "hopfield_kalman_state": initialize_hopfield_kalman(
                    init_prototypes,
                    initial_uncertainty=args.hopfield_initial_uncertainty,
                ),
            },
            "hopfield_kalman_state",
        )
    return (
        {
            "hopfield_hybrid": HopfieldHybridConfig(
                node_name="bottleneck",
                gamma=args.hopfield_gamma,
                process_noise=args.hopfield_process_noise,
                noise_floor=args.hopfield_noise_floor,
            ),
            "hopfield_hybrid_state": initialize_hopfield_hybrid(
                init_prototypes,
                initial_uncertainty=args.hopfield_initial_uncertainty,
            ),
        },
        "hopfield_hybrid_state",
    )


def run_single_trial(
    solver_name: str,
    trial_idx: int,
    args,
    val_loader: ImageNetteLoader,
    sample_val_x: np.ndarray,
    out_dir: Path,
    save_visuals: bool,
) -> Tuple[Dict, Optional[np.ndarray]]:
    algorithm, inference, hopfield_variant = make_solver_spec(solver_name, args)
    trial_seed = args.seed + trial_idx * 1000
    master_key = jax.random.PRNGKey(trial_seed)
    init_key, train_key, eval_key, probe_key, sample_key = jax.random.split(
        master_key, 5
    )

    structure = build_autoencoder_graph(
        image_size=args.image_size,
        latent_dim=args.latent_dim,
        upsample_method=args.upsample,
        inference=inference,
        hopfield_variant=hopfield_variant,
        args=args,
    )
    params = initialize_params(structure, init_key)

    init_prototypes = None
    if hopfield_variant is not None:
        seed_loader = ImageNetteLoader(
            split=args.train_split,
            batch_size=min(args.batch_size, args.hopfield_prototypes),
            image_size=args.image_size,
            task="generative",
            shuffle=False,
            normalize_mean=0.5,
            normalize_std=0.5,
        )
        init_prototypes = seed_hopfield_prototypes(
            params, seed_loader, args, inference, sample_key
        )
        if hopfield_variant == "jku":
            params = GraphParams(
                nodes={
                    **params.nodes,
                    "bottleneck": JKUHopfieldLinear.with_patterns(
                        params.nodes["bottleneck"], init_prototypes
                    ),
                }
            )
    hopfield_kwargs, bank_state_attr = build_hopfield_train_options(
        hopfield_variant, init_prototypes, args
    )
    init_node_buffers: Optional[Dict[str, NodeBuffers]] = None
    if bank_state_attr is not None:
        init_bank = hopfield_kwargs[bank_state_attr]
        init_node_buffers = {"bottleneck": init_bank.node_buffers()}

    n_params = sum(p.size for p in jax.tree_util.tree_leaves(params))
    n_vis = min(8, sample_val_x.shape[0])

    if trial_idx == 0:
        print(f"Nodes: {len(structure.nodes)}, Parameters: {n_params:,}")
        if isinstance(inference, EPCInference):
            probe_clamps = build_clamps(
                convert_batch((sample_val_x[:n_vis], sample_val_x[:n_vis])),
                structure,
                clamp_target=True,
            )
            probe_state = initialize_graph_state(
                structure,
                n_vis,
                probe_key,
                clamps=probe_clamps,
                params=params,
                node_buffers=init_node_buffers,
            )
            spec = epsilon_spectrum(params, probe_state, probe_clamps, structure)
            print(f"Init ePC spectrum/regime: {inference.regime(spec)}")

    probe = None
    if args.track_regime > 0 and trial_idx == 0 and solver_name in ("epc", "backprop"):
        probe_clamps = build_clamps(
            convert_batch((sample_val_x[:n_vis], sample_val_x[:n_vis])),
            structure,
            clamp_target=True,
        )
        epc_inference = (
            inference
            if isinstance(inference, EPCInference)
            else EPCInference(eta_infer=args.epc_eta, infer_steps=args.epc_steps)
        )
        probe = RegimeProbe(
            structure,
            probe_clamps=probe_clamps,
            every=args.track_regime,
            inference=epc_inference,
            key=probe_key,
            csv_path=out_dir / f"regime_{solver_name}.csv",
        )

    history: List[Dict] = []

    def epoch_cb(ctx):
        epoch_num = ctx.epoch_idx + 1
        val_psnr = None
        if args.eval_every > 0 and (
            epoch_num % args.eval_every == 0 or epoch_num == args.num_epochs
        ):
            eval_buffers = None
            if bank_state_attr is not None:
                eval_buffers = {
                    "bottleneck": getattr(ctx, bank_state_attr).node_buffers()
                }
            m = evaluate(
                ctx.params,
                structure,
                val_loader,
                {},
                jax.random.fold_in(eval_key, epoch_num),
                algorithm=algorithm,
                metrics=GENERATIVE_METRICS,
                node_buffers=eval_buffers,
            )
            val_psnr = m["psnr"]
            history.append(
                {
                    "epoch": epoch_num,
                    "val_mse": m["mse"],
                    "val_psnr_db": val_psnr,
                    "val_target_energy": m["target_energy"],
                }
            )
            print(
                f"  [Trial {trial_idx + 1} Ep {epoch_num}/{args.num_epochs}] "
                f"val MSE={m['mse']:.5f}, PSNR={val_psnr:.2f} dB"
            )
        if probe is not None:
            probe.on_epoch(ctx, val_psnr)

    train_loader = ImageNetteLoader(
        split=args.train_split,
        batch_size=args.batch_size,
        image_size=args.image_size,
        task="generative",
        shuffle=True,
        seed=trial_seed,
        normalize_mean=0.5,
        normalize_std=0.5,
    )
    optimizer = optax.adamw(args.lr, weight_decay=args.weight_decay)

    t0 = time.time()
    result = train(
        params,
        structure,
        train_loader,
        optimizer,
        {"num_epochs": args.num_epochs},
        train_key,
        algorithm=algorithm,
        verbose=(trial_idx == 0),
        iter_callback=probe.on_iter if probe is not None else None,
        epoch_callback=epoch_cb,
        **hopfield_kwargs,
    )
    train_time = time.time() - t0
    if probe is not None:
        print(probe.summary())

    final_buffers: Optional[Dict[str, NodeBuffers]] = None
    if bank_state_attr is not None:
        final_buffers = {"bottleneck": getattr(result, bank_state_attr).node_buffers()}

    eval_metrics = evaluate(
        result.params,
        structure,
        val_loader,
        {},
        eval_key,
        algorithm=algorithm,
        metrics=GENERATIVE_METRICS,
        node_buffers=final_buffers,
    )
    print(
        f"Trial {trial_idx + 1} ({solver_name}): "
        f"MSE={eval_metrics['mse']:.5f}, "
        f"PSNR={eval_metrics['psnr']:.2f} dB, "
        f"target_energy={eval_metrics['target_energy']:.4f}, "
        f"time={train_time:.1f}s"
    )

    recon_01 = None
    if save_visuals:
        recon_01 = reconstruct_batch(
            result.params,
            structure,
            sample_val_x[:n_vis],
            algorithm,
            eval_key,
            node_buffers=final_buffers,
        )
        np.save(out_dir / f"recon_{solver_name}.npy", recon_01)
        if n_vis >= 2:
            interp_tiles = interpolate_latents(
                result.params,
                image_size=args.image_size,
                latent_dim=args.latent_dim,
                upsample_method=args.upsample,
                inference=inference,
                images=sample_val_x[:n_vis],
                n_steps=8,
                rng_key=sample_key,
            )
            interp_path = out_dir / f"interpolations_{solver_name}.png"
            save_rgb_png(make_grid(interp_tiles), interp_path)
            print(f"Saved latent interpolation grid: {interp_path}")

    trial_record: Dict[str, object] = {
        "trial": trial_idx,
        "seed": trial_seed,
        "algorithm": algorithm,
        "train_time_sec": round(train_time, 2),
        "val_mse": eval_metrics["mse"],
        "val_psnr_db": eval_metrics["psnr"],
        "val_target_energy": eval_metrics["target_energy"],
        "n_params": n_params,
        "history": history,
    }
    if hopfield_variant is not None:
        trial_record["hopfield_solver"] = args.hopfield_solver
        if bank_state_attr is not None:
            trial_record["bank_version"] = int(getattr(result, bank_state_attr).version)
    return trial_record, recon_01


def main():
    args = parse_args()
    if args.smoke:
        args.num_epochs = 1
        args.n_trials = 1
        args.eval_every = 1
        args.batch_size = 16
        args.hopfield_prototypes = min(args.hopfield_prototypes, 16)
        args.train_split = "train[:32]"
        args.val_split = "validation[:16]"

    solvers = list(
        dict.fromkeys(s.strip().lower() for s in args.solvers.split(",") if s.strip())
    )
    if not solvers:
        raise ValueError(f"--solvers must select at least one of {ALL_SOLVERS}.")
    for s in solvers:
        make_solver_spec(s, args)
    if args.image_size <= 0 or args.image_size % 16 != 0:
        raise ValueError(
            f"--image_size must be a positive multiple of 16, got {args.image_size}"
        )
    if args.eval_every < 0:
        raise ValueError(f"--eval_every must be >= 0, got {args.eval_every}")
    for flag, val in (
        ("--num_epochs", args.num_epochs),
        ("--n_trials", args.n_trials),
        ("--batch_size", args.batch_size),
        ("--latent_dim", args.latent_dim),
        ("--epc_eta", args.epc_eta),
        ("--epc_steps", args.epc_steps),
        ("--spc_eta", args.spc_eta),
        ("--spc_steps", args.spc_steps),
        ("--hopfield_prototypes", args.hopfield_prototypes),
        ("--hopfield_beta", args.hopfield_beta),
        ("--hopfield_noise_floor", args.hopfield_noise_floor),
        ("--jku_retrieval_steps", args.jku_retrieval_steps),
    ):
        if val <= 0:
            raise ValueError(f"{flag} must be positive, got {val}")
    if args.hopfield_strength < 0:
        raise ValueError(
            f"--hopfield_strength must be >= 0, got {args.hopfield_strength}"
        )
    if not 0 < args.hopfield_alpha <= 1:
        raise ValueError(
            f"--hopfield_alpha must be in (0, 1], got {args.hopfield_alpha}"
        )
    if not 0 <= args.hopfield_gamma < 1:
        raise ValueError(
            f"--hopfield_gamma must be in [0, 1), got {args.hopfield_gamma}"
        )
    if args.hopfield_process_noise < 0:
        raise ValueError(
            f"--hopfield_process_noise must be >= 0, got {args.hopfield_process_noise}"
        )
    if args.hopfield_initial_uncertainty < 0:
        raise ValueError(
            "--hopfield_initial_uncertainty must be >= 0, got "
            f"{args.hopfield_initial_uncertainty}"
        )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"ImageNette Generative Autoencoder ({args.image_size}x{args.image_size}, "
        f"latent={args.latent_dim}, upsample={args.upsample}, "
        f"epochs={args.num_epochs}, trials={args.n_trials})"
    )

    val_loader = ImageNetteLoader(
        split=args.val_split,
        batch_size=args.batch_size,
        image_size=args.image_size,
        task="generative",
        shuffle=False,
        normalize_mean=0.5,
        normalize_std=0.5,
    )
    first_val_batch = next(iter(val_loader), None)
    if first_val_batch is None:
        raise ValueError(f"Validation split {args.val_split!r} yielded no batches.")
    sample_val_x, _ = first_val_batch
    n_vis = min(8, sample_val_x.shape[0])
    vis_orig_01 = np.clip(0.5 * sample_val_x[:n_vis] + 0.5, 0.0, 1.0)

    summary_path = out_dir / "summary.json"
    summary: Dict[str, Dict] = {}
    if args.merge and summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))

    for solver_name in solvers:
        print(f"\n=== Solver: {solver_name.upper()} ===")
        trials = []
        for t in range(args.n_trials):
            record, _ = run_single_trial(
                solver_name=solver_name,
                trial_idx=t,
                args=args,
                val_loader=val_loader,
                sample_val_x=sample_val_x,
                out_dir=out_dir,
                save_visuals=(t == 0),
            )
            trials.append(record)

        psnr_vals = np.array([r["val_psnr_db"] for r in trials])
        mse_vals = np.array([r["val_mse"] for r in trials])
        time_vals = np.array([r["train_time_sec"] for r in trials])
        psnr_stats = descriptive_stats(psnr_vals)
        mse_stats = descriptive_stats(mse_vals)
        time_stats = descriptive_stats(time_vals)

        summary[solver_name] = {
            "n_trials": args.n_trials,
            "val_psnr_mean": psnr_stats.mean,
            "val_psnr_se": psnr_stats.se,
            "val_mse_mean": mse_stats.mean,
            "val_mse_se": mse_stats.se,
            "train_time_mean": time_stats.mean,
            "train_time_se": time_stats.se,
            "trials": trials,
        }

    print("\n=== Summary (Mean +/- SE) ===")
    for name, entry in summary.items():
        if "train_time_mean" in entry:
            time_str = (
                f", time={entry['train_time_mean']:.1f} +/- "
                f"{entry['train_time_se']:.1f}s"
            )
        else:
            t_arr = np.array([r["train_time_sec"] for r in entry["trials"]])
            t_s = descriptive_stats(t_arr)
            time_str = f", time={t_s.mean:.1f} +/- {t_s.se:.1f}s"
        print(
            f"  {name:8s} (n={entry['n_trials']}): "
            f"PSNR={entry['val_psnr_mean']:.2f} +/- {entry['val_psnr_se']:.2f} dB, "
            f"MSE={entry['val_mse_mean']:.5f} +/- {entry['val_mse_se']:.5f}"
            f"{time_str}"
        )

    for ref_name in ("backprop", args.hopfield_solver):
        if ref_name not in summary or summary[ref_name]["n_trials"] < 2:
            continue
        print(f"\n=== Paired Comparisons vs {ref_name} (PSNR dB) ===")
        ref_psnr = np.array([r["val_psnr_db"] for r in summary[ref_name]["trials"]])
        for solver_name, entry in summary.items():
            if solver_name == ref_name or entry["n_trials"] != len(ref_psnr):
                continue
            s_psnr = np.array([r["val_psnr_db"] for r in entry["trials"]])
            ttest = paired_ttest(s_psnr, ref_psnr)
            print(
                f"  {solver_name} - {ref_name}: delta={ttest.mean_difference:+.3f} dB, "
                f"t={ttest.t_statistic:.3f}, p={ttest.p_value:.4f} "
                f"({'*' if ttest.significant_at_05 else 'ns'})"
            )

    recon_rows: List[np.ndarray] = [vis_orig_01]
    recon_labels = ["original"]
    for name in summary:
        recon_file = out_dir / f"recon_{name}.npy"
        if recon_file.exists():
            arr = np.load(recon_file)
            if arr.shape != vis_orig_01.shape:
                print(
                    f"Skipping {recon_file.name}: shape {arr.shape} != "
                    f"{vis_orig_01.shape}"
                )
                continue
            recon_rows.append(arr)
            recon_labels.append(name)

    recon_path = out_dir / "reconstructions_compare.png"
    save_rgb_png(make_grid(np.stack(recon_rows, axis=0)), recon_path)
    print(
        f"\nSaved reconstruction comparison grid ({', '.join(recon_labels)}): {recon_path}"
    )

    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary metrics: {summary_path}")


if __name__ == "__main__":
    main()
