# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Hybrid MORI CPU offload connector adapter."""

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorBase_V1, KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
    DEFAULT_CPU_CAPACITY_BYTES,
    SimpleCPUOffloadConnector,
)
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes

if TYPE_CHECKING:
    from agentinfer.agentcache.mori.engine.hybrid_kv.offload import HybridMoriHiCacheController


class HybridMoriCPUOffloadConnector(SimpleCPUOffloadConnector):
    """Connect HybridHiRadix transfer controller to vLLM's DMA worker."""

    def __init__(self, vllm_config, role, kv_cache_config):
        KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)
        self.scheduler_manager: HybridMoriHiCacheController | None = None
        self.worker_handler = None
        if not vllm_config.cache_config.enable_prefix_caching:
            raise ValueError("Hybrid MORI requires prefix caching")
        extra = self._kv_transfer_config.kv_connector_extra_config or {}
        if extra.get("kv_offload_backend", "cpu") != "cpu" or extra.get("lazy_offload", False):
            raise ValueError("Hybrid MORI requires non-lazy RAM CPU transfers")
        capacity = int(extra.get("cpu_bytes_to_use", DEFAULT_CPU_CAPACITY_BYTES))
        world_size = vllm_config.parallel_config.world_size
        self.cpu_capacity_per_rank = int(extra.get("cpu_bytes_to_use_per_rank", capacity // world_size))
        if self.cpu_capacity_per_rank <= 0:
            raise ValueError("Hybrid MORI requires a positive per-rank CPU capacity")

        if role is KVConnectorRole.WORKER:
            from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker

            self.worker_handler = SimpleCPUOffloadWorker(vllm_config, kv_cache_config, self.cpu_capacity_per_rank)
        elif role is KVConnectorRole.SCHEDULER:
            # Wait for HybridHiRadix.with_controller() -> bind_controller().
            self._scheduler_block_size, self._hash_block_size = resolve_kv_cache_block_sizes(
                kv_cache_config, vllm_config
            )

    def bind_controller(self, controller: HybridMoriHiCacheController) -> None:
        if self.role is not KVConnectorRole.SCHEDULER or self.scheduler_manager is not None:
            raise RuntimeError("Hybrid MORI controller must bind to the scheduler connector once")
        if self._kv_cache_manager is None or controller._gpu_block_pool is not self._kv_cache_manager.block_pool:
            raise RuntimeError("Hybrid MORI controller and connector require the same GPU block pool")
        controller.bind_kv_cache_manager(self._kv_cache_manager)
        self.scheduler_manager = controller

    def unbind_controller(self, controller: HybridMoriHiCacheController) -> None:
        if self.scheduler_manager is controller:
            self.scheduler_manager = None

    def has_pending_block_frees(self) -> bool:
        manager = self.scheduler_manager
        if manager is not None and (manager.has_pending_evictions() or manager.has_pending_prefetches()):
            return True
        return super().has_pending_block_frees()

    def has_pending_push_work(self) -> bool:
        manager = self.scheduler_manager
        if manager is not None and (manager.has_pending_prefetches() or manager.has_pending_evictions()):
            return True
        return super().has_pending_push_work()


MoriHybridCPUOffloadConnector = HybridMoriCPUOffloadConnector
