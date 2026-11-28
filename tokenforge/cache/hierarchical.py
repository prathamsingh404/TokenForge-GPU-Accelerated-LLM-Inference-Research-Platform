"""
Hierarchical KV cache with device → CPU tiering.

Implements automatic offloading of less-frequently-accessed KV states
to lower-cost memory tiers. Enables serving models with context
lengths exceeding GPU VRAM capacity.

Tier hierarchy:
    Tier 0: GPU HBM (fastest, most expensive, limited capacity)
    Tier 1: CPU DRAM (10-50x slower, much larger capacity)

Prefetching: Predictive prefetch of layers likely needed in the
next decode step, overlapping data transfer with computation.
"""

import math
import time
import threading
from dataclasses import dataclass
from typing import Optional
from collections import OrderedDict

import torch


@dataclass
class TierStats:
    """Statistics for a single cache tier."""
    name: str
    capacity_mb: float
    used_mb: float
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    avg_access_time_ms: float = 0.0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    @property
    def utilization(self) -> float:
        return self.used_mb / self.capacity_mb if self.capacity_mb > 0 else 0.0


class HierarchicalKVCache:
    """
    Multi-tier KV cache: device → CPU RAM.

    Automatically manages data placement across memory tiers based
    on access frequency and recency. Supports asynchronous prefetching
    to hide transfer latency.

    Key features:
    - LRU eviction within each tier
    - Async prefetch overlapping with compute
    - Per-tier capacity limits
    - Detailed per-tier statistics
    """

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        gpu_budget_mb: float = 2048.0,
        cpu_budget_mb: float = 8192.0,
        enable_disk: bool = False,
        disk_path: Optional[str] = None,
        prefetch_layers: int = 2,
        device: str = "cuda",
    ):
        if enable_disk:
            raise NotImplementedError("Disk storage is unavailable in the two-tier cache")
        if any(not math.isfinite(size) or size < 0 for size in (gpu_budget_mb, cpu_budget_mb)):
            raise ValueError("Tier budgets must be finite and nonnegative")
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.gpu_budget_mb = gpu_budget_mb
        self.cpu_budget_mb = cpu_budget_mb
        self.enable_disk = enable_disk
        self.disk_path = disk_path
        self.prefetch_layers = prefetch_layers
        self.device = device

        # GPU tier: OrderedDict for LRU
        self._gpu_cache: OrderedDict[str, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._gpu_used_mb: float = 0.0

        # CPU tier
        self._cpu_cache: OrderedDict[str, tuple[torch.Tensor, torch.Tensor]] = OrderedDict()
        self._cpu_used_mb: float = 0.0

        # Stats
        self._gpu_stats = TierStats("GPU", gpu_budget_mb, 0.0)
        self._cpu_stats = TierStats("CPU", cpu_budget_mb, 0.0)

        # Prefetch thread
        self._lock = threading.RLock()
        self._prefetched: set[str] = set()

    def _cache_key(self, layer_idx: int, seq_start: int = 0) -> str:
        return f"layer_{layer_idx}_seq_{seq_start}"

    def _entry_size_mb(self, tensor: torch.Tensor) -> float:
        return tensor.element_size() * tensor.nelement() / (1024 ** 2)

    def store(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        force_gpu: bool = False,
    ):
        """
        Store KV state, automatically managing tier placement.

        If GPU has space → store on GPU.
        If GPU is full → evict LRU to CPU and store new entry on GPU.
        If CPU is full → evict LRU from CPU (or to disk).
        """
        key = self._cache_key(layer_idx)
        entry_mb = self._entry_size_mb(k) + self._entry_size_mb(v)

        place_on_device = entry_mb <= self.gpu_budget_mb
        if not place_on_device and (force_gpu or entry_mb > self.cpu_budget_mb):
            raise ValueError("Entry exceeds the requested cache capacity")
        device = self.device if place_on_device else "cpu"
        k_copy, v_copy = [tensor.detach().to(device, copy=True).contiguous() for tensor in (k, v)]
        with self._lock:
            for cache, stat in ((self._gpu_cache, self._gpu_stats), (self._cpu_cache, self._cpu_stats)):
                if key in cache:
                    old_k, old_v = cache.pop(key)
                    stat.used_mb -= self._entry_size_mb(old_k) + self._entry_size_mb(old_v)
            self._gpu_used_mb = self._gpu_stats.used_mb
            self._cpu_used_mb = self._cpu_stats.used_mb
            if place_on_device:
                self._insert_device(key, k_copy, v_copy, entry_mb)
            else:
                self._store_cpu(key, k_copy, v_copy)

    def _insert_device(self, key, k, v, size):
        while self._gpu_used_mb + size > self.gpu_budget_mb:
            self._evict_gpu_to_cpu()
        self._gpu_cache[key] = (k, v)
        self._gpu_used_mb += size
        self._gpu_stats.used_mb = self._gpu_used_mb

    def _store_cpu(self, key: str, k: torch.Tensor, v: torch.Tensor):
        """Store on CPU tier, evicting if necessary."""
        entry_mb = self._entry_size_mb(k) + self._entry_size_mb(v)

        while self._cpu_used_mb + entry_mb > self.cpu_budget_mb and self._cpu_cache:
            evict_key, (ek, ev) = self._cpu_cache.popitem(last=False)
            self._cpu_used_mb -= (self._entry_size_mb(ek) + self._entry_size_mb(ev))
            self._cpu_stats.evictions += 1
            del ek, ev

        self._cpu_cache[key] = (k, v)
        self._cpu_cache.move_to_end(key)
        self._cpu_used_mb += entry_mb
        self._cpu_stats.used_mb = self._cpu_used_mb

    def _evict_gpu_to_cpu(self):
        """Move LRU entry from GPU to CPU."""
        if not self._gpu_cache:
            return

        key, (k, v) = self._gpu_cache.popitem(last=False)
        entry_mb = self._entry_size_mb(k) + self._entry_size_mb(v)
        self._gpu_used_mb -= entry_mb
        self._gpu_stats.used_mb = self._gpu_used_mb
        self._gpu_stats.evictions += 1

        # Move to CPU
        if entry_mb <= self.cpu_budget_mb:
            self._store_cpu(key, k.cpu(), v.cpu())

    def get(
        self,
        layer_idx: int,
    ) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        """
        Retrieve KV state, promoting from lower tiers if needed.

        Automatically moves data to GPU if found on CPU.
        """
        with self._lock:
            return self._get_locked(layer_idx)

    def _get_locked(self, layer_idx):
        key = self._cache_key(layer_idx)
        start = time.perf_counter()

        # Check GPU
        if key in self._gpu_cache:
            self._gpu_cache.move_to_end(key)
            self._gpu_stats.hits += 1
            elapsed = (time.perf_counter() - start) * 1000
            self._gpu_stats.avg_access_time_ms = (
                self._gpu_stats.avg_access_time_ms * 0.9 + elapsed * 0.1
            )
            return self._gpu_cache[key]

        self._gpu_stats.misses += 1

        # Check CPU
        if key in self._cpu_cache:
            k_cpu, v_cpu = self._cpu_cache[key]
            self._cpu_cache.move_to_end(key)
            entry_mb = self._entry_size_mb(k_cpu) + self._entry_size_mb(v_cpu)

            # Promote to GPU
            k_gpu = k_cpu.to(self.device)
            v_gpu = v_cpu.to(self.device)
            if entry_mb <= self.gpu_budget_mb:
                self._cpu_cache.pop(key)
                self._cpu_used_mb -= entry_mb
                self._cpu_stats.used_mb = self._cpu_used_mb
                self._insert_device(key, k_gpu, v_gpu, entry_mb)

            self._cpu_stats.hits += 1
            elapsed = (time.perf_counter() - start) * 1000
            self._cpu_stats.avg_access_time_ms = (
                self._cpu_stats.avg_access_time_ms * 0.9 + elapsed * 0.1
            )
            return k_gpu, v_gpu

        self._cpu_stats.misses += 1
        return None

    def prefetch(self, layer_idx: int):
        """
        Asynchronously prefetch a layer's cache to GPU.

        Called before the layer is needed to overlap data transfer
        with the computation of the current layer.
        """
        key = self._cache_key(layer_idx)

        with self._lock:
            if key not in self._cpu_cache or key in self._prefetched:
                return
            k, v = self._cpu_cache[key]
            if self._entry_size_mb(k) + self._entry_size_mb(v) > self.gpu_budget_mb:
                return
            self._prefetched.add(key)

        def promote():
            with self._lock:
                try:
                    if key in self._cpu_cache:
                        self._get_locked(layer_idx)
                finally:
                    self._prefetched.discard(key)

        worker = threading.Thread(target=promote, daemon=True)
        worker.start()
        return worker

    def prefetch_ahead(self, current_layer: int):
        """Prefetch the next N layers ahead of current computation."""
        for offset in range(1, self.prefetch_layers + 1):
            next_layer = current_layer + offset
            if next_layer < self.num_layers:
                self.prefetch(next_layer)

    def get_tier_stats(self) -> list[TierStats]:
        """Return statistics for all tiers."""
        return [self._gpu_stats, self._cpu_stats]

    def get_summary(self) -> dict:
        """Summary of cache utilization across tiers."""
        return {
            "gpu": {
                "used_mb": self._gpu_used_mb,
                "budget_mb": self.gpu_budget_mb,
                "utilization": self._gpu_stats.utilization,
                "hit_rate": self._gpu_stats.hit_rate,
                "entries": len(self._gpu_cache),
            },
            "cpu": {
                "used_mb": self._cpu_used_mb,
                "budget_mb": self.cpu_budget_mb,
                "utilization": self._cpu_stats.utilization,
                "hit_rate": self._cpu_stats.hit_rate,
                "entries": len(self._cpu_cache),
            },
        }

    def free(self):
        """Release all cache memory."""
        with self._lock:
            self._gpu_cache.clear()
            self._cpu_cache.clear()
            self._gpu_used_mb = self._gpu_stats.used_mb = 0.0
            self._cpu_used_mb = self._cpu_stats.used_mb = 0.0
            self._prefetched.clear()
