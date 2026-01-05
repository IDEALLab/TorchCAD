"""Round-trip + validation tests for the sparse-brick SDF asset format."""

import json

import pytest
import torch

from torchcad.io.asset import (
    SCHEMA_VERSION,
    AssetHeader,
    MeshImportError,
    read_asset,
    write_asset,
)


def _make_asset(G=4, B=8, M=3):
    """Build a synthetic, internally-consistent asset (random fields)."""
    S = B + 1
    torch.manual_seed(0)
    coarse = torch.randn(G + 1, G + 1, G + 1)
    brick_data = torch.randn(M, S, S, S)
    page = torch.full((G, G, G), -1, dtype=torch.int32)
    # Mark M cells as occupied with brick ids 0..M-1.
    flat = page.view(-1)
    flat[:M] = torch.arange(M, dtype=torch.int32)
    lo = torch.tensor([-1.0, -2.0, -3.0])
    hi = torch.tensor([1.0, 2.0, 3.0])
    header = AssetHeader(
        G=G,
        B=B,
        S=S,
        M=M,
        eff_res=G * B,
        units="mm",
        source_sha256="deadbeef",
        source_name="part.stp",
        quality="normal",
        bake_params={"band": 1.0, "pad": 1.1, "msf": 0.6},
        torchcad_version="0.1.0",
    )
    return coarse, brick_data, page, lo, hi, header


def test_round_trip_identity(tmp_path):
    coarse, brick_data, page, lo, hi, header = _make_asset()
    out = write_asset(
        tmp_path / "asset.safetensors",
        coarse=coarse,
        brick_data=brick_data,
        page=page,
        lo=lo,
        hi=hi,
        header=header,
    )
    assert out.exists()

    tensors, h2 = read_asset(out)

    # Header survives verbatim.
    assert h2 == header
    assert h2.schema_version == SCHEMA_VERSION

    # fp16 storage → fp32 read: identical within fp16 rounding.
    torch.testing.assert_close(tensors["coarse"], coarse.half().float())
    torch.testing.assert_close(tensors["brick_data"], brick_data.half().float())
    # page (int) and bounds (fp32) are exact.
    assert torch.equal(tensors["page"], page.to(torch.long))
    assert torch.equal(tensors["lo"], lo)
    assert torch.equal(tensors["hi"], hi)

    # Read dtypes are as documented.
    assert tensors["coarse"].dtype == torch.float32
    assert tensors["page"].dtype == torch.long
    assert tensors["lo"].dtype == torch.float32


def test_empty_asset_round_trips(tmp_path):
    """M=0 (no surface bricks) must still write/read — degenerate but valid shape."""
    coarse, _, _, lo, hi, _ = _make_asset()
    G, B = 4, 8
    S = B + 1
    brick_data = torch.zeros(0, S, S, S)
    page = torch.full((G, G, G), -1, dtype=torch.int32)
    header = AssetHeader(G=G, B=B, S=S, M=0, eff_res=G * B)
    out = write_asset(
        tmp_path / "empty.safetensors",
        coarse=coarse,
        brick_data=brick_data,
        page=page,
        lo=lo,
        hi=hi,
        header=header,
    )
    tensors, h2 = read_asset(out)
    assert h2.M == 0
    assert tensors["brick_data"].shape == (0, S, S, S)


def test_field_dtype_override(tmp_path):
    coarse, brick_data, page, lo, hi, header = _make_asset()
    out = write_asset(
        tmp_path / "asset.safetensors",
        coarse=coarse,
        brick_data=brick_data,
        page=page,
        lo=lo,
        hi=hi,
        header=header,
    )
    tensors, _ = read_asset(out, field_dtype=torch.float16)
    assert tensors["coarse"].dtype == torch.float16


def test_shape_mismatch_rejected(tmp_path):
    coarse, brick_data, page, lo, hi, _header = _make_asset()
    bad = AssetHeader(G=5, B=8, S=9, M=3, eff_res=40)  # G=5 contradicts coarse [5,5,5]
    with pytest.raises(ValueError, match="coarse"):
        write_asset(
            tmp_path / "bad.safetensors",
            coarse=coarse,
            brick_data=brick_data,
            page=page,
            lo=lo,
            hi=hi,
            header=bad,
        )


def test_inconsistent_header_rejected(tmp_path):
    coarse, brick_data, page, lo, hi, _ = _make_asset()
    with pytest.raises(ValueError, match="eff_res"):
        write_asset(
            tmp_path / "bad.safetensors",
            coarse=coarse,
            brick_data=brick_data,
            page=page,
            lo=lo,
            hi=hi,
            header=AssetHeader(G=4, B=8, S=9, M=3, eff_res=999),
        )


def test_missing_header_rejected(tmp_path):
    """A safetensors file without our metadata block is a clear error."""
    from safetensors.torch import save_file

    p = tmp_path / "headerless.safetensors"
    save_file({"coarse": torch.zeros(5, 5, 5)}, str(p))  # no metadata
    with pytest.raises(MeshImportError, match="header"):
        read_asset(p)


def test_missing_file_rejected(tmp_path):
    with pytest.raises(MeshImportError, match="not found"):
        read_asset(tmp_path / "nope.safetensors")


def test_unknown_future_keys_tolerated():
    """Forward-compat: extra metadata keys are ignored, not fatal."""
    raw = {"G": 4, "B": 8, "S": 9, "M": 3, "eff_res": 32, "future_field": "xyz"}
    h = AssetHeader.from_metadata({"torchcad_asset": json.dumps(raw)})
    assert h.G == 4 and h.eff_res == 32
