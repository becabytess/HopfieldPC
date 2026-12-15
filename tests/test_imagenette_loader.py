"""Unit tests for ImageNetteLoader (offline mocked TFDS pipeline)."""

from types import SimpleNamespace

import numpy as np
import pytest

from fabricpc.utils.data import ImageNetteLoader


def test_validation_errors_before_tfds():
    with pytest.raises(ValueError, match="split"):
        ImageNetteLoader("", batch_size=4)
    with pytest.raises(ValueError, match="task"):
        ImageNetteLoader("train", batch_size=4, task="invalid")
    with pytest.raises(ValueError, match="tensor_format"):
        ImageNetteLoader("train", batch_size=4, tensor_format="NCHW")
    with pytest.raises(ValueError, match="image_size"):
        ImageNetteLoader("train", batch_size=4, image_size=0)
    with pytest.raises(ValueError, match="batch_size"):
        ImageNetteLoader("train", batch_size=-1)


def test_split_normalization():
    assert ImageNetteLoader._normalize_split("train") == "train"
    assert ImageNetteLoader._normalize_split("validation") == "validation"
    assert ImageNetteLoader._normalize_split("test") == "validation"
    assert ImageNetteLoader._normalize_split("test[:20%]") == "validation[:20%]"


def test_mocked_variable_size_resizing_and_modes(monkeypatch):
    tf = pytest.importorskip("tensorflow")
    tfds = pytest.importorskip("tensorflow_datasets")

    # Variable-resolution images (160x213 and 180x160) mimic real ImageNette JPEGs.
    raw_images = [
        np.full((160, 213, 3), 255, dtype=np.uint8),
        np.full((180, 160, 3), 128, dtype=np.uint8),
        np.zeros((160, 160, 3), dtype=np.uint8),
        np.full((200, 160, 3), 64, dtype=np.uint8),
        np.full((160, 240, 3), 192, dtype=np.uint8),
    ]
    raw_labels = [0, 3, 7, 1, 9]
    class_names = [f"class_{i}" for i in range(10)]

    def fake_load(name, split, with_info, as_supervised, read_config, shuffle_files):
        assert name == "imagenette/160px-v2"
        assert split == "validation"

        def gen():
            for img, lbl in zip(raw_images, raw_labels):
                yield img, np.int64(lbl)

        ds = tf.data.Dataset.from_generator(
            gen,
            output_signature=(
                tf.TensorSpec(shape=(None, None, 3), dtype=tf.uint8),
                tf.TensorSpec(shape=(), dtype=tf.int64),
            ),
        )
        info = SimpleNamespace(
            splits={"validation": SimpleNamespace(num_examples=len(raw_images))},
            features={"label": SimpleNamespace(names=class_names)},
        )
        return ds, info

    monkeypatch.setattr(tfds, "load", fake_load)

    cls_loader = ImageNetteLoader(
        split="test",
        batch_size=2,
        image_size=32,
        task="classification",
        shuffle=False,
    )
    assert len(cls_loader) == 3
    assert cls_loader.num_examples == 5
    assert cls_loader.class_names == tuple(class_names)

    batches = list(cls_loader)
    assert len(batches) == 3
    x0, y0 = batches[0]
    assert x0.shape == (2, 32, 32, 3)
    assert x0.dtype == np.float32
    assert y0.shape == (2, 10)
    assert np.allclose(y0.sum(axis=-1), 1.0)
    assert np.allclose(x0[0], 1.0)
    assert batches[-1][0].shape == (1, 32, 32, 3)

    gen_loader = ImageNetteLoader(
        split="test",
        batch_size=3,
        image_size=16,
        task="generative",
        shuffle=False,
        tensor_format="flat",
        normalize_mean=0.5,
        normalize_std=0.5,
    )
    gx, gy = next(iter(gen_loader))
    assert gx.shape == (3, 16 * 16 * 3)
    assert np.allclose(gx, gy)
    assert np.allclose(gx[0], 1.0)  # (1.0 - 0.5) / 0.5 == 1.0
    assert np.allclose(gx[2], -1.0)  # (0.0 - 0.5) / 0.5 == -1.0

    # Per-channel normalization broadcasts across (B, H, W, 3) and supports multi-epoch iter.
    per_ch_loader = ImageNetteLoader(
        split="test",
        batch_size=5,
        image_size=16,
        task="generative",
        shuffle=False,
        normalize_mean=(1.0, 0.5, 0.0),
        normalize_std=(0.5, 0.5, 0.5),
    )
    px1, py1 = next(iter(per_ch_loader))
    px2, _ = next(iter(per_ch_loader))
    assert np.allclose(px1, px2)
    assert np.allclose(px1, py1)
    assert np.allclose(px1[0, ..., 0], 0.0)  # (1.0 - 1.0) / 0.5
    assert np.allclose(px1[0, ..., 1], 1.0)  # (1.0 - 0.5) / 0.5
    assert np.allclose(px1[0, ..., 2], 2.0)  # (1.0 - 0.0) / 0.5
