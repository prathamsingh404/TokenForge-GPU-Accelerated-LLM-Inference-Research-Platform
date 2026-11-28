"""Standalone age-tiered KV storage for full per-layer snapshots."""

from dataclasses import dataclass

import torch


@dataclass
class CompressionStats:
    total_entries: int
    fp16_entries: int
    int8_entries: int
    int4_entries: int
    total_bytes_uncompressed: int
    total_bytes_compressed: int
    compression_ratio: float
    memory_saved_mb: float


def _encode(x, bits):
    """Symmetric per-token/head absmax quantization, with signed nibbles for INT4."""
    limit = 2 ** (bits - 1) - 1
    scale = x.abs().amax(dim=-1, keepdim=True)
    divisor = torch.where(scale > 0, scale, 1).float()
    q = (x.float() / divisor * limit).round().clamp(-limit, limit).to(torch.int8)
    if bits == 4:
        if q.shape[-1] % 2:
            q = torch.nn.functional.pad(q, (0, 1))
        q = ((q[..., ::2] & 15) | ((q[..., 1::2] & 15) << 4)).to(torch.uint8)
    return q, scale


def _decode(q, scale, bits, width):
    if bits == 4:
        nibbles = torch.stack((q & 15, q >> 4), dim=-1).flatten(-2)[..., :width].to(torch.int8)
        q = (nibbles ^ 8) - 8
    return (q.float() / (2 ** (bits - 1) - 1) * scale.float()).half()


class CompressedKVCache:
    """Replace one layer with a [batch, heads, sequence, width] K/V snapshot.

    Stats count stored tensor payload including FP16 scales and padding. Restoring
    the full FP16 tensors requires additional temporary memory.
    """

    def __init__(self, num_layers, num_heads, head_dim, max_seq_len=8192, max_batch_size=1,
                 recent_window=512, medium_window=2048, device="cuda"):
        if min(num_layers, num_heads, head_dim, max_seq_len, max_batch_size) <= 0:
            raise ValueError("Layer and tensor dimensions must be positive")
        if min(recent_window, medium_window) < 0:
            raise ValueError("Window lengths must be nonnegative")
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.max_batch_size = max_batch_size
        self.recent_window = recent_window
        self.medium_window = medium_window
        self.device = device
        self._layers = None

    def allocate(self):
        self._layers = [None] * self.num_layers

    @torch.no_grad()
    def update(self, layer_idx, new_k, new_v):
        if self._layers is None:
            raise RuntimeError("Call allocate() first")
        if not 0 <= layer_idx < self.num_layers:
            raise IndexError("layer index outside cache")
        if new_k.ndim != 4 or new_k.shape != new_v.shape:
            raise ValueError("Expected matching four-dimensional K and V")
        batch, heads, length, width = new_k.shape
        if (not 0 < batch <= self.max_batch_size or length > self.max_seq_len
                or heads != self.num_heads or width != self.head_dim):
            raise ValueError("Snapshot shape exceeds configured dimensions")
        recent_start = max(0, length - self.recent_window)
        medium_start = max(0, recent_start - self.medium_window)
        tiers = []
        for bits, start, stop in ((4, 0, medium_start), (8, medium_start, recent_start),
                                  (16, recent_start, length)):
            if start == stop:
                continue
            payload = []
            for tensor in (new_k, new_v):
                part = tensor[:, :, start:stop, :].to(self.device, torch.float16)
                if not torch.isfinite(part).all():
                    raise ValueError("KV values must be finite and representable in FP16")
                if bits == 16:
                    payload.append(part.clone(memory_format=torch.contiguous_format))
                else:
                    payload.extend(_encode(part, bits))
            tiers.append((bits, tuple(payload)))
        self._layers[layer_idx] = tiers

    def get_cache(self, layer_idx):
        if self._layers is None or not self._layers[layer_idx]:
            return None
        keys, values = [], []
        for bits, payload in self._layers[layer_idx]:
            if bits == 16:
                k, v = payload
            else:
                qk, sk, qv, sv = payload
                k = _decode(qk, sk, bits, self.head_dim)
                v = _decode(qv, sv, bits, self.head_dim)
            keys.append(k)
            values.append(v)
        return torch.cat(keys, dim=2), torch.cat(values, dim=2)

    def get_compression_stats(self):
        entries = {4: 0, 8: 0, 16: 0}
        original = stored = 0
        for layer in self._layers or []:
            for bits, payload in layer or []:
                batch, heads, length, _ = payload[0].shape
                entries[bits] += 2 * length
                original += 2 * batch * heads * length * self.head_dim * 2
                stored += sum(t.numel() * t.element_size() for t in payload)
        return CompressionStats(sum(entries.values()), entries[16], entries[8], entries[4],
                                original, stored, original / stored if stored else 0.0,
                                (original - stored) / 2**20)

    def free(self):
        self._layers = None

    def __enter__(self):
        self.allocate()
        return self

    def __exit__(self, *exc):
        self.free()
