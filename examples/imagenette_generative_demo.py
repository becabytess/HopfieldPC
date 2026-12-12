"""
Generative Convolutional Autoencoder — ImageNette Experiment
============================================================

Evaluates spatial convolutional generative predictive coding on ImageNette
(64x64 RGB) using ``Upsample`` + ``ConvNode`` in the decoder, comparing:

  - ``epc``      Error-parameterized PC (``EPCInference``)
  - ``spc``      State-based PC (``InferenceSGDNormClip``)
  - ``backprop`` End-to-end backpropagation on the identical graph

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
   paired t-tests against ``backprop`` when available).
4. Fits per-class Gaussian statistics in the learned bottleneck on the training
   split and samples novel class-conditional images through the decoder, saving
   reconstruction comparison grids and generated grids as PNG files.

Usage:
    # Fast CPU smoke test (tiny slice, 1 epoch):
    python examples/imagenette_generative_demo.py --smoke

    # Full Colab GPU comparison across ePC, sPC, and backprop:
    python examples/imagenette_generative_demo.py --num_epochs 20 --eval_every 5 --track_regime 100
    python examples/imagenette_generative_demo.py --n_trials 3 --num_epochs 20 --eval_every 5
    python examples/imagenette_generative_demo.py --solvers epc --epc_eta 3e-5 --num_epochs 20 --eval_every 5 --track_regime 100


Results (Colab T4 GPU, CUDA 12, JAX 0.11.1, image_size=64, upsample=bilinear, 20 epochs, seed=42)
--------------------------------------------------------------------------------------------------
Comparison across solvers (1,006,083 parameters, 19 nodes):

    solver    epc_eta  infer_steps  Ep 5 PSNR  Ep 10 PSNR  Ep 15 PSNR  Ep 20 PSNR  Ep 20 MSE  time
    epc       3e-5     5            13.96 dB   14.68 dB    15.02 dB    15.22 dB    0.03010    500.9s
    epc       3e-4     5            12.81 dB   13.74 dB    12.95 dB     9.37 dB    0.11549    510.5s  (unstable)
    spc       0.1      20           12.38 dB   12.73 dB    11.69 dB    11.68 dB    0.06785   1220.2s
    backprop  —        —            15.29 dB   15.85 dB    16.15 dB    16.32 dB    0.02332    179.8s

RegimeProbe findings:
- At epc_eta=3e-4 (the ResNet-18 CIFAR-10 default), init is stable (lambda_max=153.5,
  eta*lambda_max=0.046), but lambda_max jumps to 10,451 by epoch 2 (eta*lambda_max=3.14 > 2,
  output-gradient reversal flagged) and reaches 65,786 by epoch 19, collapsing reconstructions.
- Under the backprop control, lambda_max grows smoothly from 271 to 7,253 (10x smaller),
  confirming the 65,786 spike is driven by ePC's unstable relaxation.
- Setting epc_eta=3e-5 (the demo default) keeps eta*lambda_max < 2 through all 20 epochs
  (lambda_max climbs 155.9 -> 29,920; reversal and instability never flagged), recovering
  monotonic convergence to 15.22 dB PSNR (backprop-like regime at init: f_bar=0.00).
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import time
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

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
from fabricpc.core.inference import run_inference
from fabricpc.core.mupc import MuPCConfig
from fabricpc.core.topology import Edge
from fabricpc.core.types import GraphParams, GraphStructure, NodeParams
from fabricpc.experiments.statistics import descriptive_stats, paired_ttest
from fabricpc.graph_assembly import TaskMap, graph
from fabricpc.graph_initialization import initialize_params
from fabricpc.graph_initialization.state_initializer import initialize_graph_state
from fabricpc.nodes import (
    AvgPool,
    ConvNode,
    IdentityNode,
    Linear,
    Upsample,
)
from fabricpc.training import EvalMetric, RegimeProbe, build_clamps, evaluate, train
from fabricpc.training.trainer import convert_batch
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
        default="epc,spc,backprop",
        help="Comma-separated solvers to run from {epc,spc,backprop}",
    )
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
    parser.add_argument("--sample_temp", type=float, default=0.7)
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


def _encoder_nodes_and_edges(image_size: int, latent_dim: int):
    if image_size % 16 != 0:
        raise ValueError(f"image_size must be divisible by 16, got {image_size}")
    s1, s2, s3, s4 = image_size // 2, image_size // 4, image_size // 8, image_size // 16

    act = GeluActivation()
    w_init = MuPCInitializer()

    input_img = IdentityNode(shape=(image_size, image_size, 3), name="input_img")
    enc_conv1 = ConvNode(
        shape=(image_size, image_size, 32),
        kernel_size=(3, 3),
        padding="SAME",
        activation=act,
        weight_init=w_init,
        name="enc_conv1",
    )
    enc_pool1 = AvgPool(shape=(s1, s1, 32), window_shape=(2, 2), name="enc_pool1")
    enc_conv2 = ConvNode(
        shape=(s1, s1, 64),
        kernel_size=(3, 3),
        padding="SAME",
        activation=act,
        weight_init=w_init,
        name="enc_conv2",
    )
    enc_pool2 = AvgPool(shape=(s2, s2, 64), window_shape=(2, 2), name="enc_pool2")
    enc_conv3 = ConvNode(
        shape=(s2, s2, 128),
        kernel_size=(3, 3),
        padding="SAME",
        activation=act,
        weight_init=w_init,
        name="enc_conv3",
    )
    enc_pool3 = AvgPool(shape=(s3, s3, 128), window_shape=(2, 2), name="enc_pool3")
    enc_conv4 = ConvNode(
        shape=(s3, s3, 128),
        kernel_size=(3, 3),
        padding="SAME",
        activation=act,
        weight_init=w_init,
        name="enc_conv4",
    )
    enc_pool4 = AvgPool(shape=(s4, s4, 128), window_shape=(2, 2), name="enc_pool4")
    bottleneck = Linear(
        shape=(latent_dim,),
        flatten_input=True,
        activation=TanhActivation(),
        weight_init=w_init,
        name="bottleneck",
    )

    nodes = [
        input_img,
        enc_conv1,
        enc_pool1,
        enc_conv2,
        enc_pool2,
        enc_conv3,
        enc_pool3,
        enc_conv4,
        enc_pool4,
        bottleneck,
    ]
    edges = [
        Edge(source=input_img, target=enc_conv1.slot("in")),
        Edge(source=enc_conv1, target=enc_pool1.slot("in")),
        Edge(source=enc_pool1, target=enc_conv2.slot("in")),
        Edge(source=enc_conv2, target=enc_pool2.slot("in")),
        Edge(source=enc_pool2, target=enc_conv3.slot("in")),
        Edge(source=enc_conv3, target=enc_pool3.slot("in")),
        Edge(source=enc_pool3, target=enc_conv4.slot("in")),
        Edge(source=enc_conv4, target=enc_pool4.slot("in")),
        Edge(source=enc_pool4, target=bottleneck.slot("in")),
    ]
    return nodes, edges, input_img, bottleneck


def _decoder_nodes_and_edges(
    image_size: int,
    upsample_method: str,
    bottleneck_node,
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
    up1 = Upsample(
        shape=(s3, s3, 128), scale_factor=(2, 2), method=upsample_method, name="up1"
    )
    dec_conv1 = ConvNode(
        shape=(s3, s3, 128),
        kernel_size=(3, 3),
        padding="SAME",
        activation=act,
        weight_init=w_init,
        name="dec_conv1",
    )
    up2 = Upsample(
        shape=(s2, s2, 128), scale_factor=(2, 2), method=upsample_method, name="up2"
    )
    dec_conv2 = ConvNode(
        shape=(s2, s2, 64),
        kernel_size=(3, 3),
        padding="SAME",
        activation=act,
        weight_init=w_init,
        name="dec_conv2",
    )
    up3 = Upsample(
        shape=(s1, s1, 64), scale_factor=(2, 2), method=upsample_method, name="up3"
    )
    dec_conv3 = ConvNode(
        shape=(s1, s1, 32),
        kernel_size=(3, 3),
        padding="SAME",
        activation=act,
        weight_init=w_init,
        name="dec_conv3",
    )
    up4 = Upsample(
        shape=(image_size, image_size, 32),
        scale_factor=(2, 2),
        method=upsample_method,
        name="up4",
    )
    output_img = ConvNode(
        shape=(image_size, image_size, 3),
        kernel_size=(3, 3),
        padding="SAME",
        activation=TanhActivation(),
        energy=GaussianEnergy(),
        weight_init=w_init,
        name="output_img",
    )

    nodes = [
        dec_proj,
        up1,
        dec_conv1,
        up2,
        dec_conv2,
        up3,
        dec_conv3,
        up4,
        output_img,
    ]
    edges = [
        Edge(source=bottleneck_node, target=dec_proj.slot("in")),
        Edge(source=dec_proj, target=up1.slot("in")),
        Edge(source=up1, target=dec_conv1.slot("in")),
        Edge(source=dec_conv1, target=up2.slot("in")),
        Edge(source=up2, target=dec_conv2.slot("in")),
        Edge(source=dec_conv2, target=up3.slot("in")),
        Edge(source=up3, target=dec_conv3.slot("in")),
        Edge(source=dec_conv3, target=up4.slot("in")),
        Edge(source=up4, target=output_img.slot("in")),
    ]
    return nodes, edges, output_img


def build_autoencoder_graph(
    image_size: int,
    latent_dim: int,
    upsample_method: str,
    inference,
) -> GraphStructure:
    enc_nodes, enc_edges, input_img, bottleneck = _encoder_nodes_and_edges(
        image_size, latent_dim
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
    inference,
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
    inference,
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
    for name in subgraph.nodes:
        if subgraph.nodes[name].node_info.in_degree == 0:
            sliced[name] = NodeParams(weights={}, biases={})
        else:
            sliced[name] = full_params.nodes[name]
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
) -> np.ndarray:
    """Reconstruct a batch of normalized images in [-1, 1], returning [0, 1] float32."""
    clamps = build_clamps({"x": jnp.asarray(images)}, structure, clamp_target=False)
    state = initialize_graph_state(
        structure, images.shape[0], rng_key, clamps=clamps, params=params
    )
    if algorithm == "pc":
        state = run_inference(params, state, clamps, structure)
    pred = np.asarray(state.nodes[structure.task_map["y"]].z_mu)
    return np.clip(0.5 * pred + 0.5, 0.0, 1.0)


def generate_class_samples(
    trained_params: GraphParams,
    image_size: int,
    latent_dim: int,
    upsample_method: str,
    inference,
    train_cls_loader: ImageNetteLoader,
    samples_per_class: int,
    sample_temp: float,
    rng_key: jax.Array,
) -> Tuple[np.ndarray, Tuple[str, ...]]:
    """Encode training images to fit per-class latent Gaussians, then decode samples."""
    enc_struct = build_encoder_graph(image_size, latent_dim, inference)
    dec_struct = build_decoder_graph(image_size, latent_dim, upsample_method, inference)
    enc_params = slice_params(trained_params, enc_struct)
    dec_params = slice_params(trained_params, dec_struct)

    @jax.jit
    def encode_batch(images, key):
        clamps = build_clamps({"x": images}, enc_struct, clamp_target=False)
        state = initialize_graph_state(
            enc_struct, images.shape[0], key, clamps=clamps, params=enc_params
        )
        return state.nodes["bottleneck"].z_mu

    @jax.jit
    def decode_batch(latents, key):
        clamps = build_clamps({"x": latents}, dec_struct, clamp_target=False)
        state = initialize_graph_state(
            dec_struct, latents.shape[0], key, clamps=clamps, params=dec_params
        )
        return state.nodes["output_img"].z_mu

    latents_all = []
    labels_all = []
    enc_key, dec_key = jax.random.split(rng_key)
    for idx, (imgs, one_hot_lbls) in enumerate(train_cls_loader):
        z = encode_batch(jnp.asarray(imgs), jax.random.fold_in(enc_key, idx))
        latents_all.append(np.asarray(z))
        labels_all.append(np.argmax(one_hot_lbls, axis=-1))

    latents_np = np.concatenate(latents_all, axis=0)
    labels_np = np.concatenate(labels_all, axis=0)

    rng_np = np.random.default_rng(int(jax.random.randint(dec_key, (), 0, 2**30)))
    sampled_latents = []
    for c in range(10):
        mask = labels_np == c
        if np.any(mask):
            cls_z = latents_np[mask]
            mu = cls_z.mean(axis=0)
            std = cls_z.std(axis=0) + 1e-4
        else:
            mu = np.zeros(latent_dim, dtype=np.float32)
            std = np.ones(latent_dim, dtype=np.float32) * 0.5
        eps = rng_np.normal(size=(samples_per_class, latent_dim)).astype(np.float32)
        sampled_latents.append(np.clip(mu + sample_temp * std * eps, -0.99, 0.99))

    z_grid = jnp.asarray(np.concatenate(sampled_latents, axis=0))
    decoded = np.asarray(decode_batch(z_grid, dec_key))
    decoded_01 = np.clip(0.5 * decoded + 0.5, 0.0, 1.0)
    return (
        decoded_01.reshape(10, samples_per_class, image_size, image_size, 3),
        train_cls_loader.class_names,
    )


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


def make_solver_spec(solver_name: str, args) -> Tuple[str, object]:
    if solver_name == "epc":
        return "pc", EPCInference(eta_infer=args.epc_eta, infer_steps=args.epc_steps)
    if solver_name == "spc":
        return "pc", InferenceSGDNormClip(
            eta_infer=args.spc_eta, infer_steps=args.spc_steps
        )
    if solver_name == "backprop":
        return "backprop", InferenceSGDNormClip(
            eta_infer=args.spc_eta, infer_steps=args.spc_steps
        )
    raise ValueError(f"Unknown solver {solver_name!r}; expected epc, spc, or backprop.")


def run_single_trial(
    solver_name: str,
    trial_idx: int,
    args,
    val_loader: ImageNetteLoader,
    sample_val_x: np.ndarray,
    train_cls_loader: ImageNetteLoader,
    out_dir: Path,
    save_visuals: bool,
) -> Tuple[Dict, np.ndarray | None, Tuple[str, ...]]:
    algorithm, inference = make_solver_spec(solver_name, args)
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
    )
    params = initialize_params(structure, init_key)
    n_params = sum(p.size for p in jax.tree_util.tree_leaves(params))
    n_vis = min(8, sample_val_x.shape[0])

    if trial_idx == 0:
        print(f"Nodes: {len(structure.nodes)}, Parameters: {n_params:,}")
        if solver_name == "epc":
            probe_clamps = build_clamps(
                convert_batch((sample_val_x[:n_vis], sample_val_x[:n_vis])),
                structure,
                clamp_target=True,
            )
            probe_state = initialize_graph_state(
                structure, n_vis, probe_key, clamps=probe_clamps, params=params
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
        probe = RegimeProbe(
            structure,
            probe_clamps=probe_clamps,
            every=args.track_regime,
            inference=(
                inference
                if solver_name == "epc"
                else EPCInference(eta_infer=args.epc_eta, infer_steps=args.epc_steps)
            ),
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
            m = evaluate(
                ctx.params,
                structure,
                val_loader,
                {},
                jax.random.fold_in(eval_key, epoch_num),
                algorithm=algorithm,
                metrics=GENERATIVE_METRICS,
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
    )
    train_time = time.time() - t0
    if probe is not None:
        print(probe.summary())

    eval_metrics = evaluate(
        result.params,
        structure,
        val_loader,
        {},
        eval_key,
        algorithm=algorithm,
        metrics=GENERATIVE_METRICS,
    )
    print(
        f"Trial {trial_idx + 1} ({solver_name}): "
        f"MSE={eval_metrics['mse']:.5f}, "
        f"PSNR={eval_metrics['psnr']:.2f} dB, "
        f"target_energy={eval_metrics['target_energy']:.4f}, "
        f"time={train_time:.1f}s"
    )

    recon_01 = None
    class_names = train_cls_loader.class_names
    if save_visuals:
        recon_01 = reconstruct_batch(
            result.params, structure, sample_val_x[:n_vis], algorithm, eval_key
        )
        gen_tiles, class_names = generate_class_samples(
            result.params,
            image_size=args.image_size,
            latent_dim=args.latent_dim,
            upsample_method=args.upsample,
            inference=inference,
            train_cls_loader=train_cls_loader,
            samples_per_class=4,
            sample_temp=args.sample_temp,
            rng_key=sample_key,
        )
        gen_path = out_dir / f"generated_{solver_name}.png"
        save_rgb_png(make_grid(gen_tiles), gen_path)
        print(f"Saved generated class grid: {gen_path}")

    trial_record = {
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
    return trial_record, recon_01, class_names


def main():
    args = parse_args()
    if args.smoke:
        args.num_epochs = 1
        args.n_trials = 1
        args.eval_every = 1
        args.batch_size = 16
        args.train_split = "train[:32]"
        args.val_split = "validation[:16]"

    solvers = [s.strip().lower() for s in args.solvers.split(",") if s.strip()]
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
    sample_val_x, _ = next(iter(val_loader))
    n_vis = min(8, sample_val_x.shape[0])
    vis_orig_01 = np.clip(0.5 * sample_val_x[:n_vis] + 0.5, 0.0, 1.0)

    train_cls_loader = ImageNetteLoader(
        split=args.train_split,
        batch_size=args.batch_size,
        image_size=args.image_size,
        task="classification",
        shuffle=False,
        normalize_mean=0.5,
        normalize_std=0.5,
    )

    summary: Dict[str, Dict] = {}
    recon_rows: List[np.ndarray] = [vis_orig_01]
    recon_labels = ["original"]

    for solver_name in solvers:
        print(f"\n=== Solver: {solver_name.upper()} ===")
        trials = []
        class_names = train_cls_loader.class_names
        for t in range(args.n_trials):
            record, recon_01, class_names = run_single_trial(
                solver_name=solver_name,
                trial_idx=t,
                args=args,
                val_loader=val_loader,
                sample_val_x=sample_val_x,
                train_cls_loader=train_cls_loader,
                out_dir=out_dir,
                save_visuals=(t == 0),
            )
            trials.append(record)
            if recon_01 is not None:
                recon_rows.append(recon_01)
                recon_labels.append(solver_name)

        psnr_vals = np.array([r["val_psnr_db"] for r in trials])
        mse_vals = np.array([r["val_mse"] for r in trials])
        psnr_stats = descriptive_stats(psnr_vals)
        mse_stats = descriptive_stats(mse_vals)

        summary[solver_name] = {
            "n_trials": args.n_trials,
            "val_psnr_mean": psnr_stats.mean,
            "val_psnr_se": psnr_stats.se,
            "val_mse_mean": mse_stats.mean,
            "val_mse_se": mse_stats.se,
            "class_names": list(class_names),
            "trials": trials,
        }

    if args.n_trials >= 2 and "backprop" in summary:
        print("\n=== Paired Comparisons vs Backprop (PSNR dB) ===")
        bp_psnr = np.array([r["val_psnr_db"] for r in summary["backprop"]["trials"]])
        for solver_name in solvers:
            if solver_name == "backprop":
                continue
            s_psnr = np.array(
                [r["val_psnr_db"] for r in summary[solver_name]["trials"]]
            )
            ttest = paired_ttest(s_psnr, bp_psnr)
            print(
                f"  {solver_name} - backprop: delta={ttest.mean_difference:+.3f} dB, "
                f"t={ttest.t_statistic:.3f}, p={ttest.p_value:.4f} "
                f"({'*' if ttest.significant_at_05 else 'ns'})"
            )

    recon_path = out_dir / "reconstructions_compare.png"
    save_rgb_png(make_grid(np.stack(recon_rows, axis=0)), recon_path)
    print(
        f"\nSaved reconstruction comparison grid ({', '.join(recon_labels)}): {recon_path}"
    )

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary metrics: {summary_path}")


if __name__ == "__main__":
    main()
