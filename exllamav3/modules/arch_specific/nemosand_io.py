# Copyright (c) 2026 R_N_A (Original developer: RNA4219)
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Hash and bridge behavior adapted from NemoSand's llama.cpp runtime. See LICENSE.nemosand.

import base64
import json
from pathlib import Path
import struct
from typing import NamedTuple

import torch
from tokenizers import Tokenizer


HEAD_DIM = 256
HEADS = 24
WINDOW = 8
Q8_0 = 8
IQ4_NL = 20
BLOCK_BYTES = {Q8_0: 34, IQ4_NL: 18}
IQ4_LEVELS = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


class DonorTable(NamedTuple):
    quant: int
    offset: int
    rows: int
    row_bytes: int


def read_donor_table(path: Path) -> DonorTable:
    # A donor sidecar holds one tensor and split metadata. Read only its bounded header.
    with path.open("rb") as file:
        header = memoryview(file.read(64 * 1024))
    pos = 0

    def take(n):
        nonlocal pos
        if n > len(header) - pos:
            raise ValueError(f"NemoSand: truncated or oversized GGUF header in {path}")
        pos += n
        return header[pos - n:pos]

    def unpack(fmt):
        return struct.unpack(fmt, take(struct.calcsize(fmt)))

    def string():
        return bytes(take(unpack("<Q")[0]))

    if take(4) != b"GGUF" or unpack("<I")[0] != 3:
        raise ValueError(f"NemoSand: expected a GGUF v3 donor sidecar in {path}")
    tensors, fields = unpack("<QQ")
    if tensors != 1:
        raise ValueError("NemoSand: the donor must be the standalone one-tensor Engram sidecar")

    scalar_sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    alignment = 32
    for _ in range(fields):
        key, (kind,) = string(), unpack("<I")
        if key == b"general.alignment":
            if kind != 4:
                raise ValueError("NemoSand: invalid GGUF alignment field")
            alignment = unpack("<I")[0]
        elif kind == 8:
            string()
        elif kind == 9:
            element, count = unpack("<IQ")
            if element == 8:
                for _ in range(count):
                    string()
            elif element in scalar_sizes:
                take(scalar_sizes[element] * count)
            else:
                raise ValueError(f"NemoSand: unsupported GGUF array type {element}")
        elif kind in scalar_sizes:
            take(scalar_sizes[kind])
        else:
            raise ValueError(f"NemoSand: unsupported GGUF metadata type {kind}")

    name, (dimensions,) = string(), unpack("<I")
    if name != b"per_layer_token_embd.weight" or dimensions != 2:
        raise ValueError("NemoSand: expected the donor's per_layer_token_embd.weight tensor")
    width, rows, quant, tensor_offset = unpack("<QQIQ")
    if width != HEAD_DIM or rows == 0 or quant not in BLOCK_BYTES:
        raise ValueError("NemoSand: expected 256-wide IQ4_NL or Q8_0 donor rows")
    if alignment < 8 or alignment & (alignment - 1) or tensor_offset % alignment:
        raise ValueError("NemoSand: invalid GGUF alignment or tensor offset")
    offset = ((pos + alignment - 1) & -alignment) + tensor_offset
    row_bytes = (HEAD_DIM // 32) * BLOCK_BYTES[quant]
    if path.stat().st_size < offset + rows * row_bytes:
        raise ValueError(f"NemoSand: {path} is incomplete. Finish downloading the donor file before loading it.")
    return DonorTable(quant, offset, rows, row_bytes)


def decode_rows(packed: torch.Tensor, quant: int, levels: torch.Tensor | None = None) -> torch.Tensor:
    block_bytes = BLOCK_BYTES[quant]
    blocks = packed.reshape(-1, HEAD_DIM // 32, block_bytes)
    scale = blocks[..., :2].contiguous().view(torch.float16)
    codes = blocks[..., 2:]
    if quant == Q8_0:
        values = codes.view(torch.int8)
    else:
        if levels is None:
            levels = torch.tensor(IQ4_LEVELS, dtype = torch.int8, device = packed.device)
        indices = torch.cat((codes & 15, codes >> 4), dim = -1)
        values = levels[indices.long()]
    return (scale.float() * values).reshape(-1, HEAD_DIM)


class SuffixBridge:
    def __init__(self, tekken_path: Path, donor_tokenizer: Path, meta: dict, token_map_path: Path, rows: int):
        self.donor = Tokenizer.from_file(str(donor_tokenizer))
        # Like llama_tokenize(..., add_special=false, parse_special=false), treat literal
        # spellings of special tokens in user text as ordinary input.
        self.donor.encode_special_tokens = True
        tekken = json.loads(tekken_path.read_text(encoding = "utf-8"))
        self.special = tekken["config"]["default_num_special_tokens"]
        vocab = tekken["vocab"]
        self.pieces = [b""] * len(vocab)
        for piece in vocab:
            self.pieces[piece["rank"]] = base64.b64decode(piece["token_bytes"])

        token_map = token_map_path.read_bytes()
        if len(token_map) != 8 * meta["token_map_size"]:
            raise ValueError("NemoSand: donor token map does not match its metadata")
        self.token_map = [value for (value,) in struct.iter_unpack("<q", token_map)]
        self.pad = meta["engram_pad_mapped_id"]
        if self.pad < 0 or self.donor.get_vocab_size() != len(self.token_map):
            raise ValueError("NemoSand: donor tokenizer vocabulary does not match the token map")
        if (meta["engram_ne1"] != rows or meta["ple_head_dim"] != HEAD_DIM or
                meta["n_cols_per_layer"] != HEADS or meta["ngram_size"] != 4 or
                meta["heads_per_ngram"] != 8 or meta["ple_layers"][0] != 1):
            raise ValueError("NemoSand: incompatible layer-1 Engram metadata")
        self.multipliers = [int(value) for value in meta["layer_multipliers"][:4]]
        offsets = meta["head_offsets"][:HEADS]
        primes = meta["head_vocab_sizes"][:HEADS]
        if len(self.multipliers) != 4 or len(offsets) != HEADS or len(primes) != HEADS or any(
            prime <= 0 or offset < 0 or offset + prime > rows for offset, prime in zip(offsets, primes)
        ):
            raise ValueError("NemoSand: invalid layer-1 Engram hash layout")
        self.heads = tuple(zip(offsets, primes))

    def hash_ids(self, ids: list[int]) -> list[int] | None:
        mapped = [self.token_map[t] if 0 <= t < len(self.token_map) else -1 for t in ids[-4:][::-1]]
        if not mapped or mapped[0] < 0:
            return None
        rolling = mapped[0] * self.multipliers[0]
        result = []
        blocked = False
        for i in range(1, 4):
            blocked = blocked or i >= len(mapped) or mapped[i] < 0
            token = self.pad if blocked else mapped[i]
            rolling ^= token * self.multipliers[i]
            hash64 = rolling & ((1 << 64) - 1)
            result.extend(offset + hash64 % prime for offset, prime in self.heads[(i - 1) * 8:i * 8])
        return result

    def rows_for_input(self, ids: torch.Tensor, prev: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        if prev is not None and (prev.dim() != 2 or prev.shape[0] != ids.shape[0]):
            raise ValueError("NemoSand: prev_ids must contain one history per input sequence")
        history = [[] for _ in range(ids.shape[0])] if prev is None else prev[:, -(WINDOW - 1):].tolist()
        indices, rows = [], []
        vocab_end = self.special + len(self.pieces)
        for batch, (prefix, tokens) in enumerate(zip(history, ids.tolist())):
            suffix = []
            for pos, token in enumerate(prefix + tokens):
                if not self.special <= token < vocab_end:
                    suffix.clear()
                    continue
                suffix.append(self.pieces[token - self.special])
                if len(suffix) > WINDOW:
                    del suffix[0]
                if pos < len(prefix):
                    continue
                raw = b"".join(suffix)
                try:
                    text = raw.decode("utf-8")
                except UnicodeDecodeError:
                    # The byte window may start or end inside a code point. Leave that
                    # token inactive until the window consists of complete UTF-8 again.
                    continue
                ids_donor = self.donor.encode(text, add_special_tokens = False).ids
                hashed = self.hash_ids(ids_donor)
                if hashed is not None:
                    rows.extend(hashed)
                    indices.append(batch * ids.shape[1] + pos - len(prefix))
        return torch.tensor(indices, dtype = torch.long), torch.tensor(rows, dtype = torch.long)
