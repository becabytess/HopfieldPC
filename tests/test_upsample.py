"""
Tests for Upsample spatial upsampling node.
"""

import jax
import jax.numpy as jnp
import optax
import pytest

import fabricpc.nodes as nodes
from fabricpc.core.activations import IdentityActivation, ReLUActivation
from fabricpc.core.energy import GaussianEnergy
from fabricpc.core.inference import InferenceSGD
from fabricpc.core.inference_epc import EPCInference
from fabricpc.core.initializers import KaimingInitializer, NormalInitializer
from fabricpc.core.mupc import MuPCConfig
from fabricpc.core.topology import Edge
from fabricpc.core.types import NodeInfo, NodeParams, NodeState
from fabricpc.graph_assembly import TaskMap, graph
from fabricpc.graph_initialization import initialize_params
from fabricpc.nodes import ConvNode, IdentityNode, Upsample
from fabricpc.training import train

jax.config.update("jax_default_prng_impl", "threefry2x32")


def _make_state(z_latent):
    b = z_latent.shape[0]
    return NodeState(
        z_latent=z_latent,
        z_mu=jnp.zeros_like(z_latent),
        error=jnp.zeros_like(z_latent),
        energy=jnp.zeros((b,)),
        latent_grad=jnp.zeros_like(z_latent),
    )


def _make_node_info(node, shape, config, in_edges=("src->up:in",)):
    return NodeInfo(
        name=node.name,
        shape=shape,
        node_type="upsample",
        node_class=Upsample,
        node_config=config,
        activation=node._activation,
        energy=node._energy,
        latent_init=node._latent_init,
        weight_init=None,
        slots={},
        in_degree=len(in_edges),
        out_degree=0,
        in_edges=in_edges,
        out_edges=(),
    )


class TestUpsampleValidation:
    @staticmethod
    def _init(node, in_shape):
        return Upsample.initialize_params(
            jax.random.PRNGKey(0),
            node._shape,
            {"e:in": in_shape},
            None,
            node._extra_config,
        )

    def test_invalid_method_raises(self):
        with pytest.raises(ValueError, match="method"):
            Upsample(shape=(8, 8, 4), name="bad", method="cubic")

    def test_method_normalized_to_lowercase(self):
        node = Upsample(shape=(8, 8, 4), name="up", method="BILINEAR")
        assert node._extra_config["method"] == "bilinear"

    def test_non_sequence_scale_factor_raises(self):
        with pytest.raises(TypeError, match="scale_factor"):
            Upsample(shape=(8, 8, 4), name="bad", scale_factor=2)
        with pytest.raises(TypeError, match="scale_factor"):
            Upsample(shape=(8, 8, 4), name="bad", scale_factor="22")

    def test_bad_spatial_rank_raises(self):
        node = Upsample(shape=(10,), name="bad")
        with pytest.raises(ValueError, match="spatial_rank"):
            self._init(node, (5,))

    def test_non_positive_shape_dim_raises(self):
        node = Upsample(shape=(0, 8, 4), name="bad")
        with pytest.raises(ValueError, match="positive integers"):
            self._init(node, (0, 4, 4))

    def test_scale_factor_length_mismatch_raises(self):
        node = Upsample(shape=(8, 8, 4), name="bad", scale_factor=(2,))
        with pytest.raises(ValueError, match="scale_factor length"):
            self._init(node, (4, 4, 4))

    def test_non_positive_scale_factor_raises(self):
        node = Upsample(shape=(8, 8, 4), name="bad", scale_factor=(2, 0))
        with pytest.raises(ValueError, match="positive integers"):
            self._init(node, (4, 4, 4))

    def test_bool_scale_factor_raises(self):
        node = Upsample(shape=(8, 8, 4), name="bad", scale_factor=(True, 2))
        with pytest.raises(ValueError, match="positive integers"):
            self._init(node, (4, 4, 4))

    def test_channel_mismatch_raises(self):
        node = Upsample(shape=(8, 8, 8), name="bad", scale_factor=(2, 2))
        with pytest.raises(ValueError, match="preserves channels"):
            self._init(node, (4, 4, 4))

    def test_declared_shape_mismatch_with_scale_factor_raises(self):
        node = Upsample(shape=(9, 9, 4), name="bad", scale_factor=(2, 2))
        with pytest.raises(ValueError, match="declared output spatial shape"):
            self._init(node, (4, 4, 4))

    def test_shrinking_without_scale_factor_raises(self):
        node = Upsample(shape=(2, 2, 4), name="bad")
        with pytest.raises(ValueError, match=">="):
            self._init(node, (4, 4, 4))

    def test_valid_explicit_target_without_scale_factor(self):
        node = Upsample(shape=(6, 10, 4), name="up", method="bilinear")
        params = self._init(node, (4, 4, 4))
        assert params.weights == {}
        assert params.biases == {}


class TestUpsampleSlotsAndMuPC:
    def test_slots(self):
        slots = Upsample.get_slots()
        assert "in" in slots
        assert slots["in"].is_multi_input is True
        assert slots["in"].is_variance_scalable is True
        assert slots["in"].is_skip_connection is False

    def test_variance_factor_is_one(self):
        for method in ("nearest", "bilinear"):
            assert (
                Upsample.get_variance_factor((4, 4, 32), {"method": method}, None)
                == 1.0
            )

    def test_mupc_scaling_builds_cleanly(self):
        src = IdentityNode(shape=(4, 4, 16), name="src")
        up = Upsample(
            shape=(8, 8, 16), name="up", scale_factor=(2, 2), method="nearest"
        )
        conv = ConvNode(
            shape=(8, 8, 8),
            name="conv",
            kernel_size=(3, 3),
            padding="SAME",
            activation=ReLUActivation(),
            weight_init=KaimingInitializer(),
        )
        structure = graph(
            nodes=[src, up, conv],
            edges=[
                Edge(source=src, target=up.slot("in")),
                Edge(source=up, target=conv.slot("in")),
            ],
            task_map=TaskMap(x=src, y=conv),
            inference=InferenceSGD(eta_infer=0.05, infer_steps=5),
            scaling=MuPCConfig(),
        )
        assert (
            structure.nodes["up"].node_info.scaling_config.forward_scale["src->up:in"]
            == 1.0
        )


class TestUpsampleForward:
    @pytest.mark.parametrize("method", ["nearest", "bilinear"])
    def test_1d_2d_3d_shapes(self, method):
        cases = [
            ((2, 4, 3), (2, 8, 3), (2,)),
            ((2, 4, 4, 3), (2, 8, 8, 3), (2, 2)),
            ((2, 2, 4, 4, 3), (2, 4, 8, 8, 3), (2, 2, 2)),
        ]
        for in_shape, out_shape, sf in cases:
            x = jax.random.normal(jax.random.PRNGKey(0), in_shape)
            node = Upsample(
                shape=out_shape[1:], name="up", scale_factor=sf, method=method
            )
            state = _make_state(jnp.zeros(out_shape))
            node_info = _make_node_info(
                node, out_shape[1:], {"scale_factor": sf, "method": method}
            )
            new_state = Upsample.forward(
                NodeParams(weights={}, biases={}), {"src->up:in": x}, state, node_info
            )
            assert new_state.z_mu.shape == out_shape
            assert jnp.all(jnp.isfinite(new_state.z_mu))

    def test_nearest_exact_replication(self):
        x = jnp.array([[[[1.0], [2.0]], [[3.0], [4.0]]]])  # (1, 2, 2, 1)
        node = Upsample(
            shape=(4, 4, 1), name="up", scale_factor=(2, 2), method="nearest"
        )
        state = _make_state(jnp.zeros((1, 4, 4, 1)))
        node_info = _make_node_info(
            node, (4, 4, 1), {"scale_factor": (2, 2), "method": "nearest"}
        )
        new_state = Upsample.forward(
            NodeParams(weights={}, biases={}), {"src->up:in": x}, state, node_info
        )
        expected = jnp.array(
            [
                [
                    [[1.0], [1.0], [2.0], [2.0]],
                    [[1.0], [1.0], [2.0], [2.0]],
                    [[3.0], [3.0], [4.0], [4.0]],
                    [[3.0], [3.0], [4.0], [4.0]],
                ]
            ]
        )
        assert jnp.allclose(new_state.z_mu, expected)

    def test_bilinear_matches_jax_resize_and_multi_input_sums(self):
        x1 = jax.random.normal(jax.random.PRNGKey(1), (2, 4, 4, 3))
        x2 = jax.random.normal(jax.random.PRNGKey(2), (2, 4, 4, 3))
        node = Upsample(
            shape=(8, 8, 3),
            name="up",
            scale_factor=(2, 2),
            method="bilinear",
            activation=ReLUActivation(),
        )
        state = _make_state(jnp.zeros((2, 8, 8, 3)))
        node_info = _make_node_info(
            node,
            (8, 8, 3),
            {"scale_factor": (2, 2), "method": "bilinear"},
            in_edges=("a->up:in", "b->up:in"),
        )
        new_state = Upsample.forward(
            NodeParams(weights={}, biases={}),
            {"a->up:in": x1, "b->up:in": x2},
            state,
            node_info,
        )
        expected = jax.nn.relu(
            jax.image.resize(x1 + x2, (2, 8, 8, 3), method="bilinear", antialias=False)
        )
        assert jnp.allclose(new_state.z_mu, expected)

    def test_empty_inputs_raises(self):
        node = Upsample(shape=(8, 8, 3), name="up", scale_factor=(2, 2))
        state = _make_state(jnp.zeros((2, 8, 8, 3)))
        node_info = _make_node_info(
            node, (8, 8, 3), {"scale_factor": (2, 2), "method": "nearest"}, in_edges=()
        )
        with pytest.raises(ValueError, match="no input edges"):
            Upsample.predict(NodeParams(weights={}, biases={}), {}, state, node_info)

    def test_predict_ignores_z_latent_values(self):
        x = jax.random.normal(jax.random.PRNGKey(3), (2, 4, 4, 3))
        node = Upsample(
            shape=(8, 8, 3), name="up", scale_factor=(2, 2), method="bilinear"
        )
        state_a = _make_state(jnp.zeros((2, 8, 8, 3)))
        state_b = state_a._replace(z_latent=jnp.ones_like(state_a.z_latent) * 9.5)
        node_info = _make_node_info(
            node, (8, 8, 3), {"scale_factor": (2, 2), "method": "bilinear"}
        )
        mu_a, aux_a = Upsample.predict(
            NodeParams(weights={}, biases={}), {"src->up:in": x}, state_a, node_info
        )
        mu_b, aux_b = Upsample.predict(
            NodeParams(weights={}, biases={}), {"src->up:in": x}, state_b, node_info
        )
        assert aux_a is None and aux_b is None
        assert jnp.array_equal(mu_a, mu_b)


class TestUpsamplePCIntegration:
    @staticmethod
    def _build_decoder(inference):
        z = IdentityNode(shape=(4, 4, 4), name="z")
        up = Upsample(
            shape=(8, 8, 4), name="up", scale_factor=(2, 2), method="bilinear"
        )
        out = ConvNode(
            shape=(8, 8, 3),
            name="out",
            kernel_size=(3, 3),
            padding="SAME",
            activation=IdentityActivation(),
            energy=GaussianEnergy(),
            weight_init=NormalInitializer(std=0.05),
        )
        return graph(
            nodes=[z, up, out],
            edges=[
                Edge(source=z, target=up.slot("in")),
                Edge(source=up, target=out.slot("in")),
            ],
            task_map=TaskMap(x=z, y=out),
            inference=inference,
        )

    @pytest.mark.parametrize(
        "algorithm,inference",
        [
            ("pc", InferenceSGD(eta_infer=0.1, infer_steps=10)),
            ("pc", EPCInference(eta_infer=0.05, infer_steps=5)),
            ("backprop", InferenceSGD(eta_infer=0.1, infer_steps=10)),
        ],
    )
    def test_train_reduces_energy_across_solvers(self, algorithm, inference):
        structure = self._build_decoder(inference)
        key = jax.random.PRNGKey(42)
        k_init, k_data, k_train = jax.random.split(key, 3)
        params = initialize_params(structure, k_init)

        x = jax.random.normal(k_data, (8, 4, 4, 4))
        y = jax.image.resize(x[..., :3], (8, 8, 8, 3), method="bilinear")

        loader = [(x, y)] * 5
        result = train(
            params,
            structure,
            loader,
            optax.adam(1e-2),
            {"num_epochs": 4},
            k_train,
            algorithm=algorithm,
            verbose=False,
        )
        e_start = result.epoch_results[0]["target_energy"]
        e_end = result.epoch_results[-1]["target_energy"]
        assert jnp.isfinite(e_end)
        assert e_end < e_start


class TestUpsampleExports:
    def test_exported_in_nodes_all(self):
        assert "Upsample" in nodes.__all__
        assert hasattr(nodes, "Upsample")
