# Upsample Node, ImageNetteLoader, and Generative ImageNette Experiment

## 1. Problem and Intended Outcome

FabricPC provides spatial downsampling and feature-extraction primitives (`ConvNode` in `fabricpc/nodes/convolutional.py`, `MaxPool` and `AvgPool` in `fabricpc/nodes/pooling.py`), image loaders for MNIST, Fashion-MNIST, CIFAR-10, and CIFAR-100 (`fabricpc/utils/data/dataloader.py`), and generative autoregressive text support (`fabricpc/training/generation.py`, `examples/transformer_v2_demo.py`). However, the library currently lacks:

1. **Spatial upsampling nodes**: graphs can contract spatial grids (`ConvNode`, `MaxPool`, `AvgPool`), but cannot expand coarse spatial feature maps back to full image resolution (e.g., `4x4 -> 8x8 -> 16x16 -> 32x32 -> 64x64`). Without a spatial decoder primitive, image generation is restricted to large dense projections that discard 2D spatial inductive bias.
2. **A natural-image generative dataset loader and experiment**: `dataloader.py` covers `28x28` and `32x32` classification benchmarks only; there is no loader for variable-resolution natural-image datasets such as ImageNette (`imagenette/160px-v2`), and no generative image experiment comparing `sPC`, `ePC` (with `RegimeProbe`), and `backprop` on a shared spatial architecture.

**Intended outcome:**
1. Add `Upsample` (`fabricpc/nodes/upsample.py`, exported from `fabricpc/nodes/__init__.py`) — a weightless 1D/2D/3D spatial upsampling node implementing the `NodeBase` `predict()` contract (`fabricpc/nodes/base.py:331-392`), supporting `"nearest"` and `"bilinear"` interpolation.
2. Add `ImageNetteLoader` (`fabricpc/utils/data/dataloader.py`, exported from `fabricpc/utils/data/__init__.py`) — resizing ImageNette photos to a fixed `(image_size, image_size, 3)` tensor and supporting both `"generative"` (`(images, images)`) and `"classification"` (`(images, one_hot_labels)`) tasks.
3. Add `examples/imagenette_generative_demo.py` — a convolutional encoder-decoder on `64x64` ImageNette comparing `sPC`, `ePC`, and `backprop` on the identical `GraphStructure`, reporting reconstruction MSE/PSNR, `RegimeProbe` regime diagnostics, and class-conditional latent sampling grids.
4. Update `docs/user_guides/04_building_models.md`, `docs/user_guides/10_api_nodes.md`, and `docs/user_guides/14_api_data.md` so documentation snippet and default-signature contract tests (`tests/test_doc_snippets.py`, `tests/test_doc_defaults.py`) stay accurate.

---

## 2. Alternatives Considered

### 2.1 Spatial Decoder Primitive: `Upsample` + `ConvNode` vs. `ConvTransposeNode` vs. `PixelShuffle`

| Approach | Pros | Cons | Decision |
|---|---|---|---|
| **`Upsample` (weightless `"nearest"` / `"bilinear"`) paired with `ConvNode`** | Exact spatial mirror of `MaxPool`/`AvgPool`; avoids checkerboard artifacts common with strided transposed convs; trivial `1.0` `muPC` variance factor for nearest-neighbor; zero extra kernel/padding edge cases; cleanly separates geometric resize from learned `ConvNode` filtering. | Requires two nodes (`Upsample` -> `ConvNode`) per decoder stage instead of one fused node. | **Chosen** |
| **`ConvTransposeNode` (learned transposed convolution)** | Single node per upsampling stage. | Prone to checkerboard overlap artifacts; padding/output-shape edge cases across 1D/2D/3D; strided `muPC` fan-in depends on fractional filter overlap per output pixel. | Rejected for initial decoder primitive |
| **`PixelShuffle` (sub-pixel convolution)** | Learned upsampling without zero-insertion checkerboards. | Couples upstream channel count to `prod(scale_factor)` (e.g., `4x` channels for 2D `2x` upsampling), constraining graph topology; less familiar as a standalone PC node. | Rejected |

### 2.2 `Upsample` Shape Specification: Explicit `shape` + optional `scale_factor`

Following `ConvNode` (`fabricpc/nodes/convolutional.py:82-95`) and `MaxPool`/`AvgPool` (`fabricpc/nodes/pooling.py:205-250`), every node in FabricPC declares its output `shape` at construction so `GraphState` buffers can be pre-allocated. `Upsample` accepts:
- `shape`: required `(spatial..., C)` excluding batch, inferring spatial rank `1/2/3` from `len(shape) - 1`.
- `scale_factor`: optional `Tuple[int, ...]` (or `None`). When provided, `initialize_params()` validates `in_spatial[i] * scale_factor[i] == out_spatial[i]` and `len(scale_factor) == spatial_rank` fail-fast; when `None`, `jax.image.resize` resizes directly from the incoming spatial shape to `shape[:-1]` (requiring `out_spatial[i] >= in_spatial[i]` and matching channel count).
- `method`: `"nearest"` (default) or `"bilinear"`.

### 2.3 `muPC` Variance Factor (`get_variance_factor`)

- `"nearest"` copies each input cell directly to a block of output cells, so per-element variance is preserved exactly (`v = 1.0`).
- `"bilinear"` computes a convex combination of adjacent cells (`sum w_k = 1`). For spatially correlated feature maps produced by convolutions, variance approaches `1.0` (whereas an i.i.d. pixel assumption of `sum w_k^2 ~ 0.39` would over-amplify across multi-stage decoders). `Upsample.get_variance_factor()` therefore returns `1.0` for both methods, matching the `MaxPool` precedent (`fabricpc/nodes/pooling.py:42-65`).

### 2.4 ImageNette Dataset Loading: `ImageNetteLoader` Design

Unlike MNIST/CIFAR (`_TfdsImageLoader` in `fabricpc/utils/data/dataloader.py:20-124`), ImageNette images vary in resolution and aspect ratio, so batching before resizing fails. Furthermore, TFDS `imagenette/160px-v2` exposes `"train"` and `"validation"` splits (not `"test"`).
- `ImageNetteLoader` decodes and resizes each sample inside `tf.data` via `tf.image.resize(..., [image_size, image_size])` before batching.
- Supports `task="generative"` (yields `(images, images)`) and `task="classification"` (yields `(images, one_hot_labels)`), plus `split="test"` mapped cleanly or validated with an actionable message (`"validation"` is TFDS's held-out split; supporting `"test"` as an optional alias or documented split keeps callers ergonomic — we accept `"train"`, `"validation"`, and map `"test"` -> `"validation"` cleanly or document `"validation"` explicitly). Wait: let's check whether `"test"` alias or explicit `"validation"` is clearer: mapping `"test"` -> `"validation"` (or supporting TFDS slice syntax like `"validation[:50%]"`) makes `ImageNetteLoader` drop-in compatible with `train`/`test` demo scripts while still honoring `"validation"`.
- Exposes `class_names` (the 10 ImageNette synset/human labels) and integer `raw_labels` helper or `return_labels`? Wait: keeping `__iter__` strictly yielding `(x, y)` tuples preserves 100% compatibility with `fabricpc.training.train()` and `evaluate()`. For class-conditional latent sampling in the demo, the demo can load a `task="classification"` evaluation loader over the same deterministic `seed` or read labels cleanly!

---

## 3. Migration & Touchpoint Inventory

| File | Change | Reason |
|---|---|---|
| `fabricpc/nodes/upsample.py` | **New** | Implement `Upsample(NodeBase)` for 1D/2D/3D `"nearest"` and `"bilinear"` spatial upsampling. |
| `fabricpc/nodes/__init__.py` | Edit (`lines 33, 49`) | Export `Upsample` in `__all__`. |
| `fabricpc/utils/data/dataloader.py` | Edit (append class) | Implement `ImageNetteLoader` with TFDS resize pipeline and `task` (`"classification"` / `"generative"`). |
| `fabricpc/utils/data/__init__.py` | Edit (`lines 11, 24`) | Export `ImageNetteLoader` in `__all__`. |
| `tests/test_upsample.py` | **New** | Validate shapes, rank errors, channel preservation, `nearest`/`bilinear` numerics, `NodeBase` contract, `sPC`/`ePC`/`backprop` gradients, and `muPC` scaling. |
| `tests/test_imagenette_loader.py` | **New** | Unit tests for `ImageNetteLoader` pipeline/formatting/task modes (mocked TFDS builder for offline CI + optional live test). |
| `docs/user_guides/04_building_models.md` | Edit | Document `Upsample` alongside `MaxPool` / `AvgPool`. |
| `docs/user_guides/10_api_nodes.md` | Edit | Add `Upsample` API section and parameter table (verified by `tests/test_doc_defaults.py`). |
| `docs/user_guides/14_api_data.md` | Edit | Add `ImageNetteLoader` summary row, example, and parameter table. |
| `examples/imagenette_generative_demo.py` | **New** | Convolutional PC autoencoder + class-latent sampling demo comparing `sPC`, `ePC`, and `backprop` on ImageNette. |

Existing `NodeBase` contract tests (`tests/test_node_contract.py`), doc snippet tests (`tests/test_doc_snippets.py`), and doc default tests (`tests/test_doc_defaults.py`) will automatically audit the new exports and documentation.
