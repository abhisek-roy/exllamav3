# Copyright (c) 2026 R_N_A (Original developer: RNA4219)
# SPDX-License-Identifier: LicenseRef-MITNC-1.0
# Residual injection adapted from NemoSand's llama.cpp runtime. See LICENSE.nemosand.

import json
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from ..hyperconnections import hc_flush
from ..module import Module
from ..row_table import PREFETCH_MIN_TOKENS, RowTable
from .nemosand_io import HEAD_DIM, HEADS, IQ4_LEVELS, IQ4_NL, WINDOW, SuffixBridge, decode_rows, read_donor_table


class NemoSandEngram(Module):
    context_len = WINDOW - 1

    @classmethod
    def from_env(cls, config):
        if os.environ.get("NEMOSAND_ENGRAM_AUTO", "0") != "1":
            return None
        alpha = float(os.environ.get("NEMOSAND_ALPHA0", "0.80"))
        tau = float(os.environ.get("NEMOSAND_TAU0", "0.05"))
        if not math.isfinite(alpha) or not 0 <= tau <= 1:
            raise ValueError("NemoSand: expected a finite alpha and a gate threshold between 0 and 1")
        if alpha == 0:
            return None
        return cls(config, alpha, tau)

    def __init__(self, config, alpha: float, tau: float):
        super().__init__(config, "nemosand.engram", qmap = None)
        if config.hidden_size != 3072 or config.wide_residual_num_streams != 3 or config.vocab_size != 262144:
            raise ValueError("NemoSand: the M4-Sparse adapter requires NemoChonk-Nano-95B-A7B-Preview")
        if config.layer_map is not None or config.layer_map_str is not None:
            raise ValueError("NemoSand: custom layer maps are unsupported")
        self.caps["prefetch_ids"] = True
        self.alpha = alpha
        self.tau = tau
        self.eps = config.rms_norm_eps
        self.dim = config.hidden_size
        self.width = HEADS * HEAD_DIM
        self.table = None
        self.bridge = None
        self.kv = self.gate = self.levels = None

        adapter_dir = os.environ.get("NEMOSAND_ADAPTER_DIR")

        def path(env: str, filename: str | None = None):
            value = os.environ.get(env)
            if value:
                return Path(value).expanduser()
            if filename and adapter_dir:
                return Path(adapter_dir).expanduser() / filename
            raise ValueError(f"NemoSand: set {env}" + (" or NEMOSAND_ADAPTER_DIR" if filename else ""))

        self.donor_path = path("NEMOSAND_ENGRAM_FILE")
        self.layout = read_donor_table(self.donor_path)
        self.meta_path = path("NEMOSAND_META_JSON", "ds41_engram_meta.json")
        self.token_map_path = path("NEMOSAND_TOKEN_MAP", "ds41_token_map.bin")
        self.kv_path = path("NEMOSAND_KV_BIN", "adapter_m4mx_slot0_kv_f16.bin")
        self.gate_path = path("NEMOSAND_GATE_BIN", "adapter_m4mx_slot0_gate_f32.bin")
        self.donor_tokenizer_path = path("NEMOSAND_DONOR_TOKENIZER")
        self.tekken_path = Path(config.directory) / "tekken.json"
        self.cache_mb = int(os.environ.get("NEMOSAND_CACHE_MB", "64"))
        if self.cache_mb < 0:
            raise ValueError("NemoSand: NEMOSAND_CACHE_MB cannot be negative")

    def optimizer_targets(self):
        return []

    def load(self, device: torch.device, **kwargs):
        kv_shape = (4 * self.dim, self.width)
        if self.kv_path.stat().st_size != math.prod(kv_shape) * 2 or self.gate_path.stat().st_size != 3 * self.dim * 4:
            raise ValueError("NemoSand: invalid FP16 projection or FP32 gate file size")

        if self.bridge is None:
            self.bridge = SuffixBridge(
                self.tekken_path, self.donor_tokenizer_path,
                json.loads(self.meta_path.read_text(encoding = "utf-8")), self.token_map_path, self.layout.rows,
            )
        kv = torch.from_file(str(self.kv_path), size = math.prod(kv_shape), dtype = torch.float16)
        gate = torch.from_file(str(self.gate_path), size = 3 * self.dim, dtype = torch.float32)
        # The release stores [key stream 0, key stream 1, key stream 2, value].
        # M4-Sparse only updates stream 2, so load just its key and the shared value.
        self.kv = kv.reshape(kv_shape)[2 * self.dim:].to(device)
        self.gate = gate.reshape(3, self.dim)[2].contiguous().to(device)
        if self.layout.quant == IQ4_NL:
            self.levels = torch.tensor(IQ4_LEVELS, dtype = torch.int8, device = device)
        self.table = RowTable.from_export({
            "key": self.key,
            "keys": [self.key],
            "handles": [(self.key, str(self.donor_path), self.layout.offset,
                         [self.layout.rows, self.layout.row_bytes], "torch.uint8")],
        }, cache_mb = self.cache_mb)
        self.device = device

    def unload(self):
        if self.table is not None:
            stores = self.table.stores
            self.table.close()
            for store in stores:
                store.close()
            self.table = None
        self.kv = self.gate = self.levels = None
        super().unload()

    @staticmethod
    def _resolve(ids, pin):
        if ids.numel() == HEADS:
            return ids, True
        unique, inverse = torch.unique(ids, sorted = True, return_inverse = True)
        pin.inverse[:ids.numel()].copy_(inverse)
        return unique, False

    def _decode(self, packed, *_):
        return decode_rows(packed, self.layout.quant, self.levels).half()

    def prepare_for_device(self, x: torch.Tensor, params: dict) -> torch.Tensor:
        if x.device != self.device:
            hc_flush(params)
        return super().prepare_for_device(x, params)

    def prefetch(self, input_ids: torch.Tensor, params: dict):
        prev = params.get("prev_ids")
        if prev is None:
            for name in ("position", "positions", "past_len", "cache_seqlens"):
                position = params.get(name)
                if position is not None and bool(torch.as_tensor(position).any()):
                    raise ValueError("NemoSand: forwards that continue a sequence require prev_ids")
        else:
            prev = prev.to("cpu", torch.long)
        active, rows = self.bridge.rows_for_input(input_ids.to("cpu", torch.long), prev)
        params["_nemosand_rows"] = (active, rows)
        if rows.numel():
            if active.numel() < PREFETCH_MIN_TOKENS:
                self.table.prefetch_decode(rows, rows.numel(), self._resolve)
            else:
                self.table.prefetch(rows, rows.numel(), self._resolve)

    def forward(self, x: torch.Tensor, params: dict, out_dtype: torch.dtype | None = None):
        staged = params.pop("_nemosand_rows", None)
        hc_flush(params)
        streams = x.reshape(-1, 3, self.dim)
        if params.get("autosplit_measure"):
            # Measure the working set without reading donor rows during model placement.
            active = torch.arange(streams.size(0), device = x.device)
            packed = torch.zeros((active.numel() * HEADS, self.layout.row_bytes), dtype = torch.uint8, device = x.device)
            emb = self._decode(packed)
        elif staged is not None and staged[0].numel():
            active, rows = staged
            active = active.to(x.device, non_blocking = True)
            emb = self.table.lookup(rows, rows.numel(), self._resolve, self._decode, self.device)
        else:
            return x

        target = streams[:, 2, :]
        current = target.index_select(0, active)
        query = current.float()
        key, value = F.linear(emb.view(-1, self.width), self.kv).float().chunk(2, dim = -1)
        query = F.rms_norm(query, (self.dim,), eps = self.eps)
        key = F.rms_norm(key, (self.dim,), eps = self.eps)
        dot = (query * key * self.gate).sum(dim = -1) * (self.dim ** -0.5)
        magnitude = dot.abs().clamp_min(1e-6).sqrt()
        gate = torch.sigmoid(torch.where(dot < 0, -magnitude, magnitude))
        delta = value * ((gate - self.tau).clamp_min(0) * self.alpha).unsqueeze(-1)
        target.index_copy_(0, active, (current + delta).to(x.dtype))
        return streams.reshape_as(x)
