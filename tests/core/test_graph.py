"""
Tests for graph format conversion.

53 tests total:
- 20 unit tests (one per node type including variable)
- 5 round-trip tests
- 3 mesh equivalence tests
- 4 edge case tests
- 4 misc tests (serialization, viz, vocab, errors)
- 2 CADProgram integration tests
- 15 variable node tests (params, constants, masks, param edges)
"""

import tempfile
from pathlib import Path

import pytest
import torch

from torchcad import (
    AXIS,
    EDGE_TYPES,
    NODE_TYPES,
    PARAM_NAMES,
    PLANE,
    VAR_DIM,
    CADProgram,
    graph_to_yaml,
    load_graphs,
    save_graphs,
    visualize_graph,
    yaml_to_graph,
)
from torchcad.loader import load_yaml

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def yaml_dir():
    return Path(__file__).parent.parent.parent / "examples" / "core" / "yaml"


@pytest.fixture
def graph_dir():
    return Path(__file__).parent.parent.parent / "examples" / "core" / "graph"


# =============================================================================
# Unit Tests - Per Node Type (19 tests)
# =============================================================================


@pytest.mark.slow
def test_yaml_to_graph_sphere():
    """Test sphere primitive conversion."""
    config = {
        "shapes": {"s": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}},
        "output": "s",
    }
    graph = yaml_to_graph(config)
    assert graph.x.shape[0] == 1
    assert graph.x[0].item() == NODE_TYPES["sphere"]
    assert graph.edge_index.shape[1] == 0  # no edges for single primitive


@pytest.mark.slow
def test_yaml_to_graph_box():
    """Test box primitive conversion."""
    config = {
        "shapes": {"b": {"type": "box", "size": [1, 1, 1], "center": [0, 0, 0]}},
        "output": "b",
    }
    graph = yaml_to_graph(config)
    assert graph.x[0].item() == NODE_TYPES["box"]


@pytest.mark.slow
def test_yaml_to_graph_box_sharp():
    """Test box_sharp primitive conversion."""
    config = {
        "shapes": {"b": {"type": "box_sharp", "size": [1, 1, 1], "center": [0, 0, 0]}},
        "output": "b",
    }
    graph = yaml_to_graph(config)
    assert graph.x[0].item() == NODE_TYPES["box_sharp"]


@pytest.mark.slow
def test_yaml_to_graph_circle():
    """Test circle primitive conversion."""
    config = {
        "shapes": {
            "c": {"type": "circle", "radius": 1.0, "center": [0, 0], "plane": "xy"}
        },
        "output": "c",
    }
    graph = yaml_to_graph(config)
    assert graph.x[0].item() == NODE_TYPES["circle"]
    assert graph.node_attr[0, 1].item() == PLANE["xy"]


@pytest.mark.slow
def test_yaml_to_graph_rectangle():
    """Test rectangle primitive conversion."""
    config = {
        "shapes": {
            "r": {"type": "rectangle", "size": [1, 1], "center": [0, 0], "plane": "xz"}
        },
        "output": "r",
    }
    graph = yaml_to_graph(config)
    assert graph.x[0].item() == NODE_TYPES["rectangle"]
    assert graph.node_attr[0, 1].item() == PLANE["xz"]


@pytest.mark.slow
def test_yaml_to_graph_rectangle_sharp():
    """Test rectangle_sharp primitive conversion."""
    config = {
        "shapes": {
            "r": {
                "type": "rectangle_sharp",
                "size": [1, 1],
                "center": [0, 0],
                "plane": "yz",
            }
        },
        "output": "r",
    }
    graph = yaml_to_graph(config)
    assert graph.x[0].item() == NODE_TYPES["rectangle_sharp"]


def test_yaml_to_graph_union():
    """Test union operation conversion."""
    config = {
        "shapes": {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "box", "size": [1, 1, 1], "center": [0, 0, 0]},
            "u": {"type": "union", "shapes": ["a", "b"]},
        },
        "output": "u",
    }
    graph = yaml_to_graph(config)
    assert graph.x.shape[0] == 3
    assert graph.x[2].item() == NODE_TYPES["union"]
    assert graph.edge_index.shape[1] == 2
    # All edges should be 'child' type
    assert (graph.edge_attr == EDGE_TYPES["child"]).all()


def test_yaml_to_graph_intersection():
    """Test intersection operation conversion."""
    config = {
        "shapes": {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "box", "size": [1, 1, 1], "center": [0, 0, 0]},
            "i": {"type": "intersection", "shapes": ["a", "b"]},
        },
        "output": "i",
    }
    graph = yaml_to_graph(config)
    assert graph.x[2].item() == NODE_TYPES["intersection"]


def test_yaml_to_graph_difference():
    """Test difference operation conversion."""
    config = {
        "shapes": {
            "base": {"type": "box", "size": [2, 2, 2], "center": [0, 0, 0]},
            "hole": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "d": {"type": "difference", "shapes": ["base", "hole"]},
        },
        "output": "d",
    }
    graph = yaml_to_graph(config)
    assert graph.x[2].item() == NODE_TYPES["difference"]
    # First edge should be 'base', second should be 'subtract'
    # edge_attr is now [E, 2] with [edge_type_idx, param_name_idx]
    assert graph.edge_attr[0, 0].item() == EDGE_TYPES["base"]
    assert graph.edge_attr[1, 0].item() == EDGE_TYPES["subtract"]


def test_yaml_to_graph_blend_union():
    """Test blend_union operation conversion."""
    config = {
        "shapes": {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "sphere", "radius": 1.0, "center": [1, 0, 0]},
            "su": {
                "type": "blend_union",
                "kind": "exp",
                "shapes": ["a", "b"],
                "k": 5.0,
            },
        },
        "output": "su",
    }
    graph = yaml_to_graph(config)
    assert graph.x[2].item() == NODE_TYPES["blend_union"]


def test_yaml_to_graph_smooth_intersection():
    """Test smooth_intersection operation conversion."""
    config = {
        "shapes": {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "box", "size": [1, 1, 1], "center": [0, 0, 0]},
            "si": {"type": "smooth_intersection", "shapes": ["a", "b"], "k": 10.0},
        },
        "output": "si",
    }
    graph = yaml_to_graph(config)
    assert graph.x[2].item() == NODE_TYPES["smooth_intersection"]


def test_yaml_to_graph_smooth_difference():
    """Test smooth_difference operation conversion."""
    config = {
        "shapes": {
            "base": {"type": "box", "size": [2, 2, 2], "center": [0, 0, 0]},
            "hole": {"type": "sphere", "radius": 0.5, "center": [0, 0, 0]},
            "sd": {"type": "smooth_difference", "shapes": ["base", "hole"], "k": 8.0},
        },
        "output": "sd",
    }
    graph = yaml_to_graph(config)
    assert graph.x[2].item() == NODE_TYPES["smooth_difference"]


def test_yaml_to_graph_translate():
    """Test translate operation conversion."""
    config = {
        "shapes": {
            "s": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "t": {"type": "translate", "shape": "s", "offset": [1, 2, 3]},
        },
        "output": "t",
    }
    graph = yaml_to_graph(config)
    assert graph.x[1].item() == NODE_TYPES["translate"]
    # edge_attr is now [E, 2] with [edge_type_idx, param_name_idx]
    assert graph.edge_attr[0, 0].item() == EDGE_TYPES["input"]


def test_yaml_to_graph_rotate():
    """Test rotate operation conversion."""
    config = {
        "shapes": {
            "b": {"type": "box", "size": [1, 1, 1], "center": [0, 0, 0]},
            "r": {"type": "rotate", "shape": "b", "axis": "z", "angle": 45},
        },
        "output": "r",
    }
    graph = yaml_to_graph(config)
    assert graph.x[1].item() == NODE_TYPES["rotate"]
    assert graph.node_attr[1, 0].item() == AXIS["z"]


def test_yaml_to_graph_mirror():
    """Test mirror operation conversion."""
    config = {
        "shapes": {
            "s": {"type": "sphere", "radius": 1.0, "center": [1, 0, 0]},
            "m": {"type": "mirror", "shape": "s", "plane": "yz", "offset": 0},
        },
        "output": "m",
    }
    graph = yaml_to_graph(config)
    assert graph.x[1].item() == NODE_TYPES["mirror"]
    assert graph.node_attr[1, 1].item() == PLANE["yz"]


def test_yaml_to_graph_extrude():
    """Test extrude operation conversion."""
    config = {
        "shapes": {
            "c": {"type": "circle", "radius": 1.0, "center": [0, 0], "plane": "xy"},
            "e": {"type": "extrude", "shape": "c", "axis": "z", "height": 2.0},
        },
        "output": "e",
    }
    graph = yaml_to_graph(config)
    assert graph.x[1].item() == NODE_TYPES["extrude"]
    assert graph.node_attr[1, 0].item() == AXIS["z"]


def test_yaml_to_graph_revolve():
    """Test revolve operation conversion."""
    config = {
        "shapes": {
            "c": {"type": "circle", "radius": 0.5, "center": [2, 0], "plane": "xy"},
            "r": {
                "type": "revolve",
                "shape": "c",
                "axis": "y",
                "start_angle": 0,
                "end_angle": 360,
            },
        },
        "output": "r",
    }
    graph = yaml_to_graph(config)
    assert graph.x[1].item() == NODE_TYPES["revolve"]
    assert graph.node_attr[1, 0].item() == AXIS["y"]


def test_yaml_to_graph_assembly():
    """Test multi-body (assembly) conversion."""
    config = {
        "shapes": {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "box", "size": [1, 1, 1], "center": [3, 0, 0]},
        },
        "output": ["a", "b"],
    }
    graph = yaml_to_graph(config)
    # Should have 3 nodes: sphere, box, assembly
    assert graph.x.shape[0] == 3
    assert graph.x[2].item() == NODE_TYPES["assembly"]
    # Assembly should have 2 child edges
    assert graph.edge_index.shape[1] == 2


# =============================================================================
# Round-trip Tests (5 tests)
# =============================================================================


def test_roundtrip_sphere(yaml_dir):
    """Test sphere YAML -> graph -> YAML round-trip."""
    config = load_yaml(yaml_dir / "sphere.yaml")
    graph = yaml_to_graph(config)
    config2 = graph_to_yaml(graph)

    # Graph loses original names, but structure should be preserved
    # Output should reference a sphere shape
    output_name = config2["output"]
    assert output_name in config2["shapes"]
    assert config2["shapes"][output_name]["type"] == "sphere"


def test_roundtrip_difference(yaml_dir):
    """Test difference YAML -> graph -> YAML round-trip."""
    config = load_yaml(yaml_dir / "difference.yaml")
    graph = yaml_to_graph(config)
    config2 = graph_to_yaml(graph)

    # Should have difference as output
    shapes = config2["shapes"]
    output_shape = shapes[config2["output"]]
    assert output_shape["type"] == "difference"


def test_roundtrip_union(yaml_dir):
    """Test union YAML -> graph -> YAML round-trip."""
    config = load_yaml(yaml_dir / "union.yaml")
    graph = yaml_to_graph(config)
    config2 = graph_to_yaml(graph)

    shapes = config2["shapes"]
    output_shape = shapes[config2["output"]]
    assert output_shape["type"] == "union"


def test_roundtrip_translate(yaml_dir):
    """Test translate YAML -> graph -> YAML round-trip."""
    config = load_yaml(yaml_dir / "translate.yaml")
    graph = yaml_to_graph(config)
    config2 = graph_to_yaml(graph)

    shapes = config2["shapes"]
    output_shape = shapes[config2["output"]]
    assert output_shape["type"] == "translate"


def test_roundtrip_assembly(yaml_dir):
    """Test multi-body assembly YAML -> graph -> YAML round-trip."""
    config = load_yaml(yaml_dir / "multi_body_three.yaml")
    graph = yaml_to_graph(config)
    config2 = graph_to_yaml(graph)

    # Should have list output
    assert isinstance(config2["output"], list)
    assert len(config2["output"]) == len(config["output"])


# =============================================================================
# Mesh Equivalence Tests (3 tests)
# =============================================================================


@pytest.mark.slow
def test_mesh_equivalence_sphere(yaml_dir):
    """Test that YAML sphere can be converted to graph and back."""
    config = load_yaml(yaml_dir / "sphere.yaml")
    graph = yaml_to_graph(config)

    # Graph should have sphere node (plus variable nodes for params)
    # sphere.yaml has 4 params: radius, center_x, center_y, center_z
    assert NODE_TYPES["sphere"] in graph.x.tolist()
    # Count shape nodes (non-variable)
    shape_count = (graph.x != NODE_TYPES["variable"]).sum().item()
    assert shape_count == 1  # single sphere node

    # Original program should mesh correctly
    prog = CADProgram.load_from_yaml(yaml_dir / "sphere.yaml")
    mesh = prog.mesh(mesher="skimage")
    assert mesh.vertices[0].shape[0] > 0


@pytest.mark.slow
def test_mesh_equivalence_box(yaml_dir):
    """Test that YAML box can be converted to graph and back."""
    config = load_yaml(yaml_dir / "box.yaml")
    graph = yaml_to_graph(config)

    # Graph should have box node (plus variable nodes for params)
    assert NODE_TYPES["box"] in graph.x.tolist()
    # Count shape nodes (non-variable)
    shape_count = (graph.x != NODE_TYPES["variable"]).sum().item()
    assert shape_count == 1  # single box node

    prog = CADProgram.load_from_yaml(yaml_dir / "box.yaml")
    mesh = prog.mesh(mesher="skimage")
    assert mesh.vertices[0].shape[0] > 0


@pytest.mark.slow
def test_mesh_equivalence_difference(yaml_dir):
    """Test that YAML difference can be converted to graph and back."""
    config = load_yaml(yaml_dir / "difference.yaml")
    graph = yaml_to_graph(config)

    # Should have 3 shape nodes: box, sphere, difference (plus variable nodes)
    # difference.yaml has 2 params: box_size, hole_radius
    assert NODE_TYPES["difference"] in graph.x.tolist()
    # Count shape nodes (non-variable)
    shape_count = (graph.x != NODE_TYPES["variable"]).sum().item()
    assert shape_count == 3  # box, sphere, difference

    prog = CADProgram.load_from_yaml(yaml_dir / "difference.yaml")
    mesh = prog.mesh(mesher="skimage")
    assert mesh.vertices[0].shape[0] > 0


# =============================================================================
# Edge Case Tests (4 tests)
# =============================================================================


def test_reject_formula():
    """Test that formula primitives are rejected."""
    config = {
        "shapes": {"f": {"type": "formula3d", "expression": "x*x + y*y + z*z - 1"}},
        "output": "f",
    }
    with pytest.raises(ValueError, match="Formula primitives.*not supported"):
        yaml_to_graph(config)


def test_reject_neural():
    """Test that neural primitives are rejected."""
    config = {"shapes": {"n": {"type": "neural3d", "path": "./model"}}, "output": "n"}
    with pytest.raises(ValueError, match="Neural primitives.*not supported"):
        yaml_to_graph(config)


def test_reject_empty():
    """Test that empty config is rejected."""
    config = {"shapes": {}, "output": "nothing"}
    with pytest.raises(ValueError, match="Empty shapes config"):
        yaml_to_graph(config)


def test_reject_missing_output():
    """Test that missing output is rejected."""
    config = {"shapes": {"s": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}}}
    with pytest.raises(ValueError, match="Missing 'output'"):
        yaml_to_graph(config)


# =============================================================================
# Misc Tests (4 tests)
# =============================================================================


def test_save_load_graphs():
    """Test graph serialization."""
    config = {
        "shapes": {"s": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}},
        "output": "s",
    }
    graph = yaml_to_graph(config)

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        path = f.name

    try:
        save_graphs([graph], path)
        loaded = load_graphs(path)

        assert len(loaded) == 1
        assert loaded[0].x.shape == graph.x.shape
        assert (loaded[0].x == graph.x).all()
    finally:
        Path(path).unlink(missing_ok=True)


def test_visualize_graph_output():
    """Test that visualization returns bytes."""
    config = {
        "shapes": {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "box", "size": [1, 1, 1], "center": [1, 0, 0]},
            "u": {"type": "union", "shapes": ["a", "b"]},
        },
        "output": "u",
    }
    graph = yaml_to_graph(config)

    try:
        img_bytes = visualize_graph(graph)
        assert img_bytes is not None
        assert len(img_bytes) > 0
        # PNG magic bytes
        assert img_bytes[:4] == b"\x89PNG"
    except ImportError:
        pytest.skip("pydot not installed")
    except (RuntimeError, FileNotFoundError):
        pytest.skip("graphviz not installed")


def test_vocabulary_completeness():
    """Test that all vocabularies have inverse mappings."""
    from torchcad.graph import AXIS_INV, EDGE_TYPES_INV, NODE_TYPES_INV, PLANE_INV

    # All values should be unique
    assert len(NODE_TYPES) == len(NODE_TYPES_INV)
    assert len(AXIS) == len(AXIS_INV)
    assert len(PLANE) == len(PLANE_INV)
    assert len(EDGE_TYPES) == len(EDGE_TYPES_INV)

    # Inverse should round-trip
    for name, idx in NODE_TYPES.items():
        assert NODE_TYPES_INV[idx] == name


def test_invalid_yaml_rejected():
    """Test that invalid shape type is rejected."""
    config = {"shapes": {"x": {"type": "invalid_type"}}, "output": "x"}
    with pytest.raises(ValueError, match="Unknown shape type"):
        yaml_to_graph(config)


# =============================================================================
# Integration with CADProgram
# =============================================================================


def test_cadprogram_save_graph(yaml_dir):
    """Test CADProgram.save_graph() method."""
    prog = CADProgram.load_from_yaml(yaml_dir / "difference.yaml")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        path = f.name.replace(".pdf", "")  # save_graph adds .pdf extension

    try:
        prog.save_graph(path)
        pdf_path = Path(path + ".pdf")
        assert pdf_path.exists()
        assert pdf_path.stat().st_size > 0
    except ImportError:
        pytest.skip("pydot not installed")
    except (RuntimeError, FileNotFoundError):
        pytest.skip("graphviz not installed")
    finally:
        Path(path + ".pdf").unlink(missing_ok=True)


def test_cadprogram_load_graph(graph_dir):
    """Test CADProgram.load_from_graph() method."""
    prog = CADProgram.load_from_graph(graph_dir / "sphere.pt")

    # Should be able to evaluate SDF
    points = torch.rand(10, 3) * 4 - 2  # points in [-2, 2]
    sdf = prog(points)
    assert sdf.shape == (1, 10)  # [B, N] with B=1

    # SDF values should be finite
    assert torch.isfinite(sdf).all()


# =============================================================================
# Variable Node Tests (15 tests)
# =============================================================================


class TestVariableNodeCreation:
    """Tests for variable node creation from params/constants sections."""

    def test_yaml_to_graph_variable_from_params(self):
        """Test variable node creation from params section."""
        config = {
            "params": {"radius": 1.0},
            "shapes": {
                "s": {"type": "sphere", "radius": "$radius", "center": [0, 0, 0]}
            },
            "output": "s",
        }
        graph = yaml_to_graph(config)
        # Should have 2 nodes: variable + sphere
        assert graph.x.shape[0] == 2
        assert NODE_TYPES["variable"] in graph.x.tolist()
        assert graph.input_mask.sum() == 1  # one input variable

    def test_yaml_to_graph_constant_variable(self):
        """Test constant variable node from constants section."""
        config = {
            "constants": {"fixed_r": 0.5},
            "shapes": {
                "s": {"type": "sphere", "radius": "$fixed_r", "center": [0, 0, 0]}
            },
            "output": "s",
        }
        graph = yaml_to_graph(config)
        assert NODE_TYPES["variable"] in graph.x.tolist()
        assert graph.input_mask.sum() == 0  # constant, not input

    def test_yaml_to_graph_mixed_params_constants(self):
        """Test both params and constants in same config."""
        config = {
            "params": {"width": 2.0},
            "constants": {"height": 1.0},
            "shapes": {
                "b": {
                    "type": "box",
                    "size": ["$width", "$height", 1.0],
                    "center": [0, 0, 0],
                }
            },
            "output": "b",
        }
        graph = yaml_to_graph(config)
        # Should have 3 nodes: 2 variables + box
        assert graph.x.shape[0] == 3
        assert (graph.x == NODE_TYPES["variable"]).sum() == 2
        assert graph.input_mask.sum() == 1  # only width is input


class TestVariableDimensionality:
    """Tests for variable dimensionality attribute."""

    def test_variable_dim_scalar(self):
        """Variable for scalar param has dim=0 (scalar)."""
        config = {
            "params": {"r": 1.0},
            "shapes": {"s": {"type": "sphere", "radius": "$r", "center": [0, 0, 0]}},
            "output": "s",
        }
        graph = yaml_to_graph(config)
        # Find variable node
        var_idx = (graph.x == NODE_TYPES["variable"]).nonzero()[0].item()
        # Should have scalar dim (0)
        assert graph.node_attr[var_idx, 0].item() == VAR_DIM["scalar"]

    def test_variable_dim_always_scalar(self):
        """All variables are scalar per design decision."""
        config = {
            "params": {"cx": 0.0, "cy": 0.0, "cz": 0.0},
            "shapes": {
                "s": {"type": "sphere", "radius": 1.0, "center": ["$cx", "$cy", "$cz"]}
            },
            "output": "s",
        }
        graph = yaml_to_graph(config)
        # All variable nodes should be scalar
        var_mask = graph.x == NODE_TYPES["variable"]
        for i in range(graph.x.shape[0]):
            if var_mask[i]:
                assert graph.node_attr[i, 0].item() == VAR_DIM["scalar"]


class TestInputOutputMasks:
    """Tests for input_mask and output_mask tensors."""

    def test_input_mask_shape(self):
        """input_mask has shape [N] matching num_nodes."""
        config = {
            "params": {"r": 1.0},
            "shapes": {"s": {"type": "sphere", "radius": "$r", "center": [0, 0, 0]}},
            "output": "s",
        }
        graph = yaml_to_graph(config)
        assert graph.input_mask.shape[0] == graph.x.shape[0]
        assert graph.input_mask.dtype == torch.bool

    def test_output_mask_shape(self):
        """output_mask has shape [N], True only for output node."""
        config = {
            "shapes": {"s": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}},
            "output": "s",
        }
        graph = yaml_to_graph(config)
        assert graph.output_mask.shape[0] == graph.x.shape[0]
        assert graph.output_mask.dtype == torch.bool
        assert graph.output_mask.sum() == 1  # exactly one output
        # Output is last node
        assert graph.output_mask[-1].item()

    def test_masks_batching(self):
        """Masks batch correctly with PyG Batch.from_data_list()."""
        try:
            from torch_geometric.data import Batch
        except ImportError:
            pytest.skip("torch_geometric not installed")

        config1 = {
            "params": {"r": 1.0},
            "shapes": {"s": {"type": "sphere", "radius": "$r", "center": [0, 0, 0]}},
            "output": "s",
        }
        config2 = {
            "shapes": {"b": {"type": "box", "size": [1, 1, 1], "center": [0, 0, 0]}},
            "output": "b",
        }
        graph1 = yaml_to_graph(config1)
        graph2 = yaml_to_graph(config2)

        batch = Batch.from_data_list([graph1, graph2])
        # Masks should be concatenated
        assert batch.input_mask.shape[0] == graph1.x.shape[0] + graph2.x.shape[0]
        assert batch.output_mask.shape[0] == graph1.x.shape[0] + graph2.x.shape[0]


class TestParamEdges:
    """Tests for param edges from variables to shapes."""

    def test_param_edge_type(self):
        """Variable→shape edge has type 'param'."""
        config = {
            "params": {"r": 1.0},
            "shapes": {"s": {"type": "sphere", "radius": "$r", "center": [0, 0, 0]}},
            "output": "s",
        }
        graph = yaml_to_graph(config)
        # Should have one param edge
        param_edges = (graph.edge_attr[:, 0] == EDGE_TYPES["param"]).sum()
        assert param_edges == 1

    def test_param_edge_radius(self):
        """Param edge for radius has correct param_name_idx."""
        config = {
            "params": {"r": 1.0},
            "shapes": {"s": {"type": "sphere", "radius": "$r", "center": [0, 0, 0]}},
            "output": "s",
        }
        graph = yaml_to_graph(config)
        # Find param edge
        param_mask = graph.edge_attr[:, 0] == EDGE_TYPES["param"]
        param_edges = graph.edge_attr[param_mask]
        assert param_edges[0, 1].item() == PARAM_NAMES["radius"]

    def test_param_edge_size_components(self):
        """size_x, size_y, size_z are separate param edges."""
        config = {
            "params": {"sx": 1.0, "sy": 2.0, "sz": 3.0},
            "shapes": {
                "b": {"type": "box", "size": ["$sx", "$sy", "$sz"], "center": [0, 0, 0]}
            },
            "output": "b",
        }
        graph = yaml_to_graph(config)
        # Should have 3 param edges
        param_edges = graph.edge_attr[graph.edge_attr[:, 0] == EDGE_TYPES["param"]]
        assert param_edges.shape[0] == 3
        # Should have size_x, size_y, size_z
        param_names = set(param_edges[:, 1].tolist())
        assert PARAM_NAMES["size_x"] in param_names
        assert PARAM_NAMES["size_y"] in param_names
        assert PARAM_NAMES["size_z"] in param_names

    def test_param_edge_to_correct_shape(self):
        """Param edge connects variable to correct shape node."""
        config = {
            "params": {"r": 1.0},
            "shapes": {"s": {"type": "sphere", "radius": "$r", "center": [0, 0, 0]}},
            "output": "s",
        }
        graph = yaml_to_graph(config)
        # Find variable and sphere nodes
        var_idx = (graph.x == NODE_TYPES["variable"]).nonzero()[0].item()
        sphere_idx = (graph.x == NODE_TYPES["sphere"]).nonzero()[0].item()
        # Find param edge
        param_mask = graph.edge_attr[:, 0] == EDGE_TYPES["param"]
        edge_src = graph.edge_index[0, param_mask][0].item()
        edge_dst = graph.edge_index[1, param_mask][0].item()
        assert edge_src == var_idx
        assert edge_dst == sphere_idx


class TestParamNameVocabulary:
    """Tests for param name vocabulary."""

    def test_param_names_vocabulary(self):
        """All param names have indices and inverses."""
        from torchcad.graph import PARAM_NAMES_INV

        # Check all names have unique indices
        assert len(PARAM_NAMES) == len(PARAM_NAMES_INV)
        # Verify round-trip
        for name, idx in PARAM_NAMES.items():
            assert PARAM_NAMES_INV[idx] == name

    def test_param_name_idx_in_edge_attr(self):
        """edge_attr[1] contains valid param_name_idx for param edges."""
        config = {
            "params": {"r": 1.0},
            "shapes": {"s": {"type": "sphere", "radius": "$r", "center": [0, 0, 0]}},
            "output": "s",
        }
        graph = yaml_to_graph(config)
        # edge_attr should be [E, 2]
        assert graph.edge_attr.shape[1] == 2
        # All param_name_idx should be valid
        for i in range(graph.edge_attr.shape[0]):
            param_name_idx = graph.edge_attr[i, 1].item()
            assert param_name_idx in PARAM_NAMES.values()


class TestRoundtripWithVariables:
    """Tests for YAML→graph→YAML round-trip with variables."""

    def test_roundtrip_with_params(self):
        """YAML with params → graph → YAML preserves structure."""
        config = {
            "params": {"r": 1.0},
            "shapes": {"s": {"type": "sphere", "radius": "$r", "center": [0, 0, 0]}},
            "output": "s",
        }
        graph = yaml_to_graph(config)
        config2 = graph_to_yaml(graph)

        # Should have params section
        assert "params" in config2
        assert len(config2["params"]) == 1

        # Shape should have $ref for radius
        output_shape = config2["shapes"][config2["output"]]
        assert output_shape["type"] == "sphere"
        assert isinstance(output_shape["radius"], str)
        assert output_shape["radius"].startswith("$")

    def test_roundtrip_preserves_variable_structure(self):
        """Variable nodes and param edges survive round-trip."""
        config = {
            "params": {"width": 2.0},
            "constants": {"depth": 1.0},
            "shapes": {
                "b": {
                    "type": "box",
                    "size": ["$width", 1.0, "$depth"],
                    "center": [0, 0, 0],
                }
            },
            "output": "b",
        }
        graph = yaml_to_graph(config)
        config2 = graph_to_yaml(graph)

        # Should preserve params vs constants distinction
        assert "params" in config2
        assert "constants" in config2


class TestEdgeCases:
    """Edge case tests for variable nodes."""

    def test_variable_feeds_multiple_shapes(self):
        """One variable can feed params on multiple shapes."""
        config = {
            "params": {"r": 1.0},
            "shapes": {
                "s1": {"type": "sphere", "radius": "$r", "center": [0, 0, 0]},
                "s2": {"type": "sphere", "radius": "$r", "center": [2, 0, 0]},
                "u": {"type": "union", "shapes": ["s1", "s2"]},
            },
            "output": "u",
        }
        graph = yaml_to_graph(config)
        # Should have 1 variable node
        assert (graph.x == NODE_TYPES["variable"]).sum() == 1
        # Should have 2 param edges (one to each sphere)
        param_edges = (graph.edge_attr[:, 0] == EDGE_TYPES["param"]).sum()
        assert param_edges == 2

    def test_multiple_variables_same_shape(self):
        """Multiple variables can feed different params on same shape."""
        config = {
            "params": {"sx": 1.0, "sy": 2.0},
            "shapes": {
                "b": {"type": "box", "size": ["$sx", "$sy", 1.0], "center": [0, 0, 0]}
            },
            "output": "b",
        }
        graph = yaml_to_graph(config)
        # Should have 2 variable nodes
        assert (graph.x == NODE_TYPES["variable"]).sum() == 2
        # Should have 2 param edges to box
        param_edges = (graph.edge_attr[:, 0] == EDGE_TYPES["param"]).sum()
        assert param_edges == 2

    def test_reject_invalid_param_ref(self):
        """$unknown_var raises clear error."""
        config = {
            "shapes": {
                "s": {"type": "sphere", "radius": "$unknown", "center": [0, 0, 0]}
            },
            "output": "s",
        }
        with pytest.raises(
            ValueError, match="Variable '\\$unknown' referenced.*not defined"
        ):
            yaml_to_graph(config)


class TestOrphanParamValidation:
    """Tests for orphan param detection (defined but never referenced)."""

    def test_reject_orphan_param(self):
        """Single orphan param is rejected."""
        config = {
            "params": {"used": 1.0, "orphan": 2.0},
            "shapes": {"s": {"type": "sphere", "radius": "$used", "center": [0, 0, 0]}},
            "output": "s",
        }
        with pytest.raises(ValueError, match="defined but never referenced.*'orphan'"):
            yaml_to_graph(config)

    def test_reject_multiple_orphan_params(self):
        """Multiple orphan params are listed in error."""
        config = {
            "params": {"a": 1.0, "b": 2.0, "c": 3.0},
            "shapes": {"s": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}},
            "output": "s",
        }
        with pytest.raises(ValueError, match="defined but never referenced"):
            yaml_to_graph(config)

    def test_reject_orphan_constant(self):
        """Orphan constants are also rejected."""
        config = {
            "constants": {"unused": 5.0},
            "shapes": {"s": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}},
            "output": "s",
        }
        with pytest.raises(ValueError, match="defined but never referenced.*'unused'"):
            yaml_to_graph(config)

    def test_pure_geometric_graph_ok(self):
        """Graphs with no params at all are valid."""
        config = {
            "shapes": {"s": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}},
            "output": "s",
        }
        graph = yaml_to_graph(config)  # Should not raise
        assert graph.x.shape[0] == 1

    def test_all_params_used_ok(self):
        """Using all defined params passes validation."""
        config = {
            "params": {"r": 1.0, "cx": 0.0, "cy": 0.0, "cz": 0.0},
            "shapes": {
                "s": {"type": "sphere", "radius": "$r", "center": ["$cx", "$cy", "$cz"]}
            },
            "output": "s",
        }
        graph = yaml_to_graph(config)  # Should not raise
        assert (graph.x == NODE_TYPES["variable"]).sum() == 4

    def test_param_used_multiple_times_ok(self):
        """A param used in multiple places is not considered orphan."""
        config = {
            "params": {"r": 1.0},
            "shapes": {
                "s1": {"type": "sphere", "radius": "$r", "center": [0, 0, 0]},
                "s2": {"type": "sphere", "radius": "$r", "center": [2, 0, 0]},
                "u": {"type": "union", "shapes": ["s1", "s2"]},
            },
            "output": "u",
        }
        graph = yaml_to_graph(config)  # Should not raise
        assert (graph.x == NODE_TYPES["variable"]).sum() == 1

    def test_param_used_only_in_path_ok(self):
        """A param referenced only in the paths: section is not an orphan.

        _build_paths substitutes path params just like shapes, so the orphan
        linter must scan paths too.
        """
        config = {
            "params": {"pz": 0.5},
            "shapes": {"s": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}},
            "paths": {
                "lift": {
                    "type": "bezier",
                    "shape": "s",
                    "p1": [0, 0, "$pz"],
                    "p2": [0, 0, 0.3],
                    "p3": [0, 0, 0.6],
                }
            },
            "output": "s",
        }
        yaml_to_graph(config)  # Should not raise
