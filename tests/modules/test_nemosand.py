import base64
import json
import struct
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models

from exllamav3.modules.arch_specific.nemosand import NemoSandEngram
from exllamav3.modules.arch_specific.nemosand_io import (
    IQ4_NL, Q8_0, SuffixBridge, decode_rows, read_donor_table,
)


pytestmark = pytest.mark.nogpu


@pytest.mark.parametrize("quant, block_bytes", [(IQ4_NL, 18), (Q8_0, 34)])
def test_gguf_table_offset_and_truncation(tmp_path, quant, block_bytes):
    def gguf_string(value):
        return struct.pack("<Q", len(value)) + value

    header = b"GGUF" + struct.pack("<IQQ", 3, 1, 1)
    header += gguf_string(b"general.alignment") + struct.pack("<II", 4, 128)
    header += gguf_string(b"per_layer_token_embd.weight") + struct.pack("<IQQIQ", 2, 256, 2, quant, 128)
    offset = 256
    row = bytes(range(8 * block_bytes)) if quant == IQ4_NL else bytes([123]) * 272
    path = tmp_path / "donor.gguf_file"
    path.write_bytes(header.ljust(offset, b"\x00") + bytes(len(row)) + row)
    table = read_donor_table(path)
    assert tuple(table) == (quant, offset, 2, 8 * block_bytes)
    with path.open("rb") as donor:
        donor.seek(table.offset + table.row_bytes)
        assert donor.read(table.row_bytes) == row
    with path.open("r+b") as donor:
        donor.truncate(path.stat().st_size - 1)
    with pytest.raises(ValueError, match = "incomplete"):
        read_donor_table(path)


def test_q8_rows_use_signed_codes_and_individual_scales():
    codes = list(range(-16, 16))
    packed = b"".join(struct.pack("<e32b", 0.125 * (i + 1), *codes) for i in range(8))
    expected = [code * 0.125 * (i + 1) for i in range(8) for code in codes]
    decoded = decode_rows(torch.tensor([list(packed)], dtype = torch.uint8), Q8_0)
    torch.testing.assert_close(decoded, torch.tensor([expected]), rtol = 0, atol = 0)


def test_iq4_rows_use_nonlinear_levels_and_low_nibbles_first():
    levels = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
    codes = bytes(i | ((15 - i) << 4) for i in range(16))
    packed = b"".join(struct.pack("<e", 0.25 * (i + 1)) + codes for i in range(8))
    expected = [level * 0.25 * (i + 1) for i in range(8) for level in levels + levels[::-1]]
    decoded = decode_rows(torch.tensor([list(packed)], dtype = torch.uint8), IQ4_NL)
    torch.testing.assert_close(decoded, torch.tensor([expected]), rtol = 0, atol = 0)


@pytest.fixture
def bridge(tmp_path):
    donor = tmp_path / "tokenizer.json"
    Tokenizer(models.BPE(vocab = {"?": 0, "a": 1, "b": 2, "€": 3}, merges = [], unk_token = "?")).save(str(donor))
    tekken = tmp_path / "tekken.json"
    tekken.write_text(json.dumps({
        "config": {"default_num_special_tokens": 2},
        "vocab": [
            {"rank": rank, "token_bytes": base64.b64encode(piece).decode()}
            for rank, piece in enumerate([b"a", b"b", b"\xe2", b"\x82\xac"])
        ],
    }), encoding = "utf-8")
    token_map = tmp_path / "token_map.bin"
    token_map.write_bytes(struct.pack("<4q", -1, 3, 5, 7))
    meta = {
        "token_map_size": 4, "engram_pad_mapped_id": 2, "engram_ne1": 2400,
        "ple_head_dim": 256, "n_cols_per_layer": 24, "ngram_size": 4, "heads_per_ngram": 8,
        "ple_layers": [1, 14], "layer_multipliers": [str(2 ** 63 + 1), "103", "107", "109"],
        "head_offsets": list(range(0, 2400, 100)), "head_vocab_sizes": [97] * 24,
    }
    return SuffixBridge(tekken, donor, meta, token_map, 2400)


def test_signed_wrap_and_dead_donor_tokens(bridge):
    assert bridge.hash_ids([2, 0]) is None
    hash2 = ((7 * (2 ** 63 + 1)) ^ (3 * 103)) & (2 ** 64 - 1)
    hash3 = hash2 ^ (2 * 107)
    hash4 = hash3 ^ (2 * 109)
    assert bridge.hash_ids([2, 0, 1, 3]) == [
        100 * head + (hash2, hash3, hash4)[head // 8] % 97 for head in range(24)
    ]


def test_utf8_boundary_and_chunked_history(bridge):
    # The first two pieces of the Euro sign must be combined as raw bytes across calls.
    ids = torch.tensor([[2, 4, 5, 3, 1, 2]])
    active, all_rows = bridge.rows_for_input(ids, None)
    assert active.tolist() == [0, 2, 3, 5]
    assert all_rows.tolist() == sum([bridge.hash_ids(n) for n in [[1], [1, 3], [1, 3, 2], [1]]], [])
    _, before = bridge.rows_for_input(ids[:, :2], None)
    _, after = bridge.rows_for_input(ids[:, 2:], ids[:, :2])
    torch.testing.assert_close(torch.cat((before, after)), all_rows)


def test_history_keeps_at_most_eight_recipient_tokens(bridge):
    # Reusing a complete prompt as prev_ids must agree with a fresh one-token call at its tail.
    ids = torch.tensor([[4, 5, 2, 3, 2, 3, 2, 3, 2, 3, 5]])
    active, all_rows = bridge.rows_for_input(ids, None)
    assert active[-1] == 9  # The final continuation byte has no leading byte in its window.
    active, rows = bridge.rows_for_input(ids[:, 9:10], ids[:, :9])
    assert active.tolist() == [0]
    torch.testing.assert_close(rows, all_rows[-24:])


def test_zero_alpha_does_not_open_donor(monkeypatch):
    monkeypatch.setenv("NEMOSAND_ENGRAM_AUTO", "1")
    monkeypatch.setenv("NEMOSAND_ALPHA0", "0")
    monkeypatch.setenv("NEMOSAND_TAU0", "0.05")
    monkeypatch.setenv("NEMOSAND_ENGRAM_FILE", "missing.gguf_file")
    assert NemoSandEngram.from_env(None) is None


def test_graft_updates_only_active_positions_in_stream_two():
    graft = object.__new__(NemoSandEngram)
    graft.dim = graft.width = 2
    graft.device = torch.device("cpu")
    graft.eps = 1e-5
    graft.alpha = 0.8
    graft.tau = 0.05
    graft.kv = torch.eye(2, dtype = torch.float16).repeat(2, 1)
    graft.gate = torch.zeros(2)
    graft.table = SimpleNamespace(lookup = lambda *_: torch.ones((1, 2), dtype = torch.float16))
    params = {"_nemosand_rows": (torch.tensor([1]), torch.arange(24))}
    output = graft.forward(torch.zeros((1, 2, 3, 2)), params)
    expected = torch.zeros_like(output)
    expected[0, 1, 2] = (torch.sigmoid(torch.tensor(0.001)) - graft.tau) * graft.alpha
    torch.testing.assert_close(output, expected)
    assert "_nemosand_rows" not in params
