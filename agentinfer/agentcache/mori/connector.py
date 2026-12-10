# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""CPU offload with explicit dependencies for MORI admission and eviction."""

from __future__ import annotations

from collections import deque
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from queue import SimpleQueue
from threading import Thread
from typing import NamedTuple

import numpy as np
import torch
from vllm.config import CUDAGraphMode
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorRole,
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.simple_cpu_offload_connector import (
    DEFAULT_CPU_CAPACITY_BYTES,
    SimpleCPUOffloadConnector,
)
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.v1.kv_offload.cpu.swap_blocks_triton import MIN_N, swap_blocks_batch
from vllm.v1.simple_kv_offload.copy_backend import DmaCopyBackend
from vllm.v1.simple_kv_offload.cuda_mem_ops import BatchMemcpyParams, copy_blocks
from vllm.v1.simple_kv_offload.metadata import SimpleCPUOffloadMetadata, SimpleCPUOffloadWorkerMetadata
from vllm.v1.simple_kv_offload.worker import SimpleCPUOffloadWorker

# vLLM installs the worker's INFO handler on its logger namespace.
logger = init_logger("vllm.agentinfer.mori.connector")

# Limit descriptor rebuilding to maps with enough potential savings.
_MIN_H2D_DESCRIPTORS_SAVED = 16


def _layer_slot_capacity(caches, bases, strides, device_type: str) -> int:
    """Return a common bound for independent dense regions in a native copy."""
    ranges = []
    capacities = []
    for tensor, base, stride in zip(caches.values(), bases, strides, strict=True):
        if (
            tensor.device.type != device_type
            or tensor.ndim != 2
            or not tensor.is_contiguous()
            or tensor.data_ptr() != base
            or tensor.size(1) * tensor.element_size() != stride
            or stride == 0
        ):
            return 0
        slots = tensor.size(0)
        ranges.append((int(base), int(base) + slots * int(stride)))
        capacities.append(slots)
    ranges.sort()
    if any(end > start for (_, end), (start, _) in zip(ranges, ranges[1:], strict=False)):
        return 0
    return min(capacities, default=0)


def _contiguous_load_runs(source: np.ndarray, destination: np.ndarray, slot_bounds: tuple[int, int]):
    """Find equally oriented consecutive pages in the existing transfer order."""
    if source.size <= _MIN_H2D_DESCRIPTORS_SAVED or source.size != destination.size:
        return None
    steps = np.diff(source.view(np.int64))
    adjacent = (steps == np.diff(destination.view(np.int64))) & ((steps == 1) | (steps == -1))
    if np.count_nonzero(adjacent) < max(_MIN_H2D_DESCRIPTORS_SAVED, (source.size + 3) // 4):
        return None
    if (
        source.min() == 0
        or destination.min() == 0
        or source.max() >= slot_bounds[0]
        or destination.max() >= slot_bounds[1]
        or np.unique(destination).size != destination.size
    ):
        return None
    boundaries = np.flatnonzero(~adjacent) + 1
    starts = np.r_[0, boundaries]
    stops = np.r_[boundaries, source.size]
    # In a descending run the final slots give the lowest two byte addresses.
    return (
        np.minimum(source[starts], source[stops - 1]),
        np.minimum(destination[starts], destination[stops - 1]),
        (stops - starts).astype(np.uint64),
    )


class _PreparedLayerLoad(NamedTuple):
    metadata: SimpleCPUOffloadMetadata
    events: dict[str, torch.Event]
    done: torch.Event


class _DenseLayerLoad(NamedTuple):
    bounds: tuple[int, int]
    src_bases: np.ndarray
    dst_bases: np.ndarray
    strides: np.ndarray


def configured_slot_bytes(kv_cache_config) -> int:
    """Count the distinct block-strided regions in vLLM's packed allocation."""
    seen = {}
    n = kv_cache_config.num_blocks
    for tensor in kv_cache_config.kv_cache_tensors:
        if tensor.host_resident:
            continue
        stride = tensor.block_stride
        span = n * stride
        if tensor.layer_stride >= span:
            for offset in range(tensor.offset, tensor.offset + len(tensor.layers) * tensor.layer_stride, span):
                if seen.setdefault(offset, stride) != stride:
                    raise ValueError("MORI aliased DMA regions disagree on their slot stride")
        elif seen.setdefault(0, stride) != stride:
            raise ValueError("MORI packed DMA regions disagree on their slot stride")
    return sum(seen.values())


def validate_dma_layout(load, store, load_stream, store_stream):
    if (
        load.num_layers != store.num_layers
        or not np.array_equal(load.bpb, store.bpb)
        or not np.array_equal(load.src_bases, store.dst_bases)
        or not np.array_equal(load.dst_bases, store.src_bases)
        or load.stream_handle != load_stream.cuda_stream
        or store.stream_handle != store_stream.cuda_stream
    ):
        raise ValueError("MORI H2D/D2H DMA layouts disagree")
    return int(load.bpb.sum())


@dataclass
class HybridWorkerMetadata(SimpleCPUOffloadWorkerMetadata):
    failed_store_events: set[int] = field(default_factory=set)
    workers_by_store: dict[int, set[int]] = field(default_factory=dict)
    dma_samples: dict[tuple[str, int], tuple[int, float]] = field(default_factory=dict)

    def aggregate(self, other):
        result = super().aggregate(other)
        workers = {ticket: ranks.copy() for ticket, ranks in self.workers_by_store.items()}
        for ticket, ranks in getattr(other, "workers_by_store", {}).items():
            workers.setdefault(ticket, set()).update(ranks)
        samples = self.dma_samples.copy()
        for ticket, sample in getattr(other, "dma_samples", {}).items():
            if ticket not in samples or sample[1] > samples[ticket][1]:
                samples[ticket] = sample
        return HybridWorkerMetadata(
            result.completed_store_events,
            self.failed_store_events | getattr(other, "failed_store_events", set()),
            workers,
            samples,
        )


class TimedDmaEvent(NamedTuple):
    start: torch.Event
    end: torch.Event
    slots: int

    def query(self):
        return self.end.query()


class SplitDmaCopyBackend(DmaCopyBackend):
    def __init__(self, native, device):
        super().__init__()
        self._store_params, self._load_params = native._store_params, native._load_params
        self._store_stream, self._load_stream = native._store_stream, native._load_stream
        self._load_queue, self._store_queue = SimpleQueue(), SimpleQueue()
        self._load_thread = Thread(target=self._run, args=(self._load_queue, device, self._load_stream), daemon=True)
        self._store_thread = Thread(target=self._run, args=(self._store_queue, device, self._store_stream), daemon=True)
        self._load_thread.start()
        self._store_thread.start()

    def launch_copy(self, src_blocks, dst_blocks, is_store, event_idx, events_list, wait_event=None):
        queue, params = (self._store_queue, self._store_params) if is_store else (self._load_queue, self._load_params)
        queue.put((src_blocks, dst_blocks, params, event_idx, events_list, wait_event))

    @staticmethod
    def _run(queue, device, stream):
        current_platform.set_device(device)
        while (job := queue.get()) is not None:
            source, target, params, ticket, completions, fence = job
            try:
                if fence is not None:
                    stream.wait_event(fence)
                start = torch.Event(enable_timing=True)
                start.record(stream)
                copy_blocks(source, target, params)
                end = torch.Event(enable_timing=True)
                end.record(stream)
                done = TimedDmaEvent(start, end, len(source))
            except Exception:
                logger.exception("MORI hybrid DMA submission failed for ticket %s", ticket)
                # Earlier descriptors in a failed submission may still be in flight.
                stream.synchronize()
                done = None
            completions.append((ticket, done))

    def shutdown(self):
        if not self._shutdown:
            self._shutdown = True
            self._load_queue.put(None)
            self._store_queue.put(None)
            self._load_thread.join()
            self._store_thread.join()
            self._load_stream.synchronize()
            self._store_stream.synchronize()


class MoriCPUOffloadConnector(SimpleCPUOffloadConnector):
    """Connect the tree's scheduler-side controller to the native DMA worker."""

    mori_batch_loads = True
    hybrid = False
    _layerwise_loads = False
    _triton_writeback = False
    _fence_previous_forward = True
    _layer_load_params: dict[str, BatchMemcpyParams] | None = None
    _dense_layer_load: _DenseLayerLoad | None = None
    _layer_load_events: dict[str, torch.Event] | None = None
    early_layerwise_loads = False
    _prepared_layer_load: _PreparedLayerLoad | None = None
    _worker_settings: ExitStack | None = None
    _policy_copy_times: dict | None = None
    _calibrate_dma = None
    _dma_page_bytes = 0
    _dma_copy_samples: dict | None = None

    def __init__(self, vllm_config, role, kv_cache_config):
        # Start at the connector protocol constructor. The SimpleCPU constructor
        # creates a scheduler manager, which belongs to HiRadix in this profile.
        KVConnectorBase_V1.__init__(self, vllm_config, role, kv_cache_config)
        self.scheduler_manager = None
        self.worker_handler = None
        if not vllm_config.cache_config.enable_prefix_caching:
            raise ValueError("MORI CPU offloading requires prefix caching")
        transfer = self._kv_transfer_config
        options = transfer.kv_connector_extra_config or {}
        if options.get("kv_offload_backend", "cpu") != "cpu" or options.get("lazy_offload", False):
            raise ValueError("MORI CPU offloading requires non-lazy RAM transfers")
        capacity = int(options.get("cpu_bytes_to_use", DEFAULT_CPU_CAPACITY_BYTES))
        world_size = vllm_config.parallel_config.world_size
        self.cpu_capacity_per_rank = int(options.get("cpu_bytes_to_use_per_rank", capacity // world_size))
        if self.cpu_capacity_per_rank <= 0:
            raise ValueError("MORI CPU offloading requires a positive per-rank CPU capacity")

        self.hybrid = kv_cache_config is not None and len(kv_cache_config.kv_cache_groups) > 1
        self.slot_bytes = configured_slot_bytes(kv_cache_config) if kv_cache_config is not None else 0
        self.writeback_bytes = options.get("mori_writeback_bytes", 128 << 20)
        if self.hybrid and (type(self.writeback_bytes) is not int or not 0 < self.writeback_bytes <= 256 << 20):
            raise ValueError("MORI hybrid D2H byte allowance must be in (0, 256 MiB]")
        self.mori_batch_loads = not self.hybrid
        self._layerwise_loads = not self.hybrid and options.get("mori_layerwise_loads", False)
        self._triton_writeback = options.get("mori_triton_writeback", False) and current_platform.is_cuda()
        # Native vLLM defers reuse of in-flight destinations for consumers.
        self._fence_previous_forward = not transfer.is_kv_consumer
        if role is KVConnectorRole.WORKER:
            self.worker_handler = SimpleCPUOffloadWorker(vllm_config, kv_cache_config, self.cpu_capacity_per_rank)
            if self.hybrid:
                self._load_results, self._store_results = deque(), deque()
                self._hybrid_load_requests = {}
                self._hybrid_store_submitted = set()
                self._hybrid_store_done = {}
                self._hybrid_store_failed = set()
                self._hybrid_dma_samples = {}
            settings = vllm_config.additional_config.get("agentcache", {})
            if settings.get("mori_joint_flashinfer_sampling"):
                from agentinfer.agentcache.mori.sampling import mori_joint_flashinfer_sampling

                self._worker_settings = ExitStack()
                self._worker_settings.enter_context(mori_joint_flashinfer_sampling(vllm_config.use_v2_model_runner))

    def shutdown(self) -> None:
        try:
            worker = self.worker_handler
            if worker is not None and isinstance(getattr(worker, "_backend", None), SplitDmaCopyBackend):
                worker._backend.shutdown()
            super().shutdown()
        finally:
            if self._worker_settings is not None:
                self._worker_settings.close()

    def bind_controller(self, controller) -> None:
        if self.role is not KVConnectorRole.SCHEDULER or self.scheduler_manager is not None:
            raise RuntimeError("MORI controller must bind to the scheduler connector exactly once")
        if self._kv_cache_manager is None or controller._gpu_block_pool is not self._kv_cache_manager.block_pool:
            raise RuntimeError("MORI controller and scheduler connector require the same GPU block pool")
        self.scheduler_manager = controller

    def unbind_controller(self, controller) -> None:
        if self.scheduler_manager is controller:
            self.scheduler_manager = None

    def register_kv_caches(self, kv_caches) -> None:
        super().register_kv_caches(kv_caches)
        self._layer_load_params = None
        self._dense_layer_load = None
        worker = self.worker_handler
        if self.hybrid and worker is not None:
            native = worker._backend
            load, store = native._load_params, native._store_params
            actual = validate_dma_layout(load, store, worker.load_stream, worker.store_stream)
            if actual != self.slot_bytes:
                raise ValueError(f"MORI expected {self.slot_bytes} bytes per DMA slot, worker has {actual}")
            native.shutdown()
            worker._backend = SplitDmaCopyBackend(native, worker.device)
            self._hybrid_worker_rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
        if not self._layerwise_loads or worker is None:
            return
        backend = worker._backend
        # A cross-layer or aliased storage layout can only use the batch fence.
        if not isinstance(backend, DmaCopyBackend) or set(kv_caches) != set(worker.gpu_kv_caches):
            logger.info_once("MORI layerwise H2D unavailable for this KV storage layout")
            return
        params = backend._load_params
        assert params is not None
        by_name = {name: index for index, name in enumerate(worker.gpu_kv_caches)}
        order = [by_name[name] for name in kv_caches]
        self._layer_load_params = {}
        for name, index in zip(kv_caches, order, strict=True):
            span = slice(index, index + 1)
            self._layer_load_params[name] = params._replace(
                src_bases=params.src_bases[span],
                dst_bases=params.dst_bases[span],
                bpb=params.bpb[span],
                num_layers=1,
            )
        if self._layer_load_params and self._vllm_config.use_v2_model_runner:
            from agentinfer.agentcache.mori.vllm_compat import install_mori_layerwise_graph_dispatch

            install_mori_layerwise_graph_dispatch()
        cpu_caches = worker.cpu_kv_caches
        if (
            current_platform.is_cuda()
            and type(worker) is SimpleCPUOffloadWorker
            and type(backend) is DmaCopyBackend
            and cpu_caches
            and list(cpu_caches) == list(worker.gpu_kv_caches)
            and all(
                isinstance(vector, np.ndarray) and vector.dtype == np.uint64 and vector.shape == (len(cpu_caches),)
                for vector in (params.src_bases, params.dst_bases, params.bpb)
            )
        ):
            cpu_slots = _layer_slot_capacity(cpu_caches, params.src_bases, params.bpb, "cpu")
            gpu_slots = _layer_slot_capacity(worker.gpu_kv_caches, params.dst_bases, params.bpb, "cuda")
            if cpu_slots and gpu_slots:
                self._dense_layer_load = _DenseLayerLoad(
                    (cpu_slots, gpu_slots), params.src_bases[order], params.dst_bases[order], params.bpb[order]
                )

    def has_pending_block_frees(self) -> bool:
        manager = self.scheduler_manager
        if manager is not None and (
            manager._eviction_store_gpu_ids or manager._prefetch_pins or manager.hybrid_pending()
        ):
            return True
        return super().has_pending_block_frees()

    def has_pending_push_work(self) -> bool:
        # Standalone H2D restores are tracked by job ID and can outlive the
        # last request. Keep sending empty steps until the worker returns ACK.
        manager = self.scheduler_manager
        return bool(manager and (manager._prefetch_pins or manager.hybrid_pending())) or super().has_pending_push_work()

    def enable_policy_copy_timing(self):
        self._dma_copy_samples = {}
        if self._policy_copy_times is None:
            self._policy_copy_times = {}
        return self.policy_copy_elapsed

    def enable_dma_calibration(self, page_bytes, observe):
        self._dma_page_bytes = page_bytes
        self._calibrate_dma = observe
        if self._policy_copy_times is None:
            self._policy_copy_times = {}
        return self.calibrate_copy

    def _copy_sample(self, direction, key):
        timing = self._policy_copy_times.pop((direction, key), None)
        if timing is None:
            return None
        start, end, pages = timing
        return pages, start.elapsed_time(end) if end.query() else None

    def calibrate_copy(self, direction, key, *, valid=True):
        sample = self._copy_sample(direction, key)
        if sample is not None:
            pages, elapsed = sample
            if valid:
                self._calibrate_dma(direction, pages * self._dma_page_bytes, elapsed)
            if self._dma_copy_samples is not None:
                self._dma_copy_samples[direction, key] = elapsed

    def policy_copy_elapsed(self, direction, key):
        if self._calibrate_dma is not None:
            return self._dma_copy_samples.pop((direction, key), None)
        sample = self._copy_sample(direction, key)
        return sample[1] if sample is not None else None

    def _start_policy_copy(self, stream):
        event = torch.Event(enable_timing=True)
        event.record(stream)
        return event

    def _end_policy_copy(self, direction, key, start, stream, pages):
        end = torch.Event(enable_timing=True)
        end.record(stream)
        self._policy_copy_times[direction, key] = start, end, pages

    def _submit_layer_load(self, metadata: SimpleCPUOffloadMetadata) -> _PreparedLayerLoad:
        worker = self.worker_handler
        assert worker is not None and self._layer_load_params
        source = np.asarray(metadata.load_cpu_blocks, dtype=np.uint64)
        destination = np.asarray(metadata.load_gpu_blocks, dtype=np.uint64)
        layout = self._dense_layer_load
        runs = _contiguous_load_runs(source, destination, layout.bounds) if layout is not None else None
        if runs is not None:
            assert layout is not None
            src_run, dst_run, lengths = runs
            strides = layout.strides[:, None]
            src_bases = layout.src_bases[:, None] + src_run * strides
            dst_bases = layout.dst_bases[:, None] + dst_run * strides
            sizes = lengths * strides
            logger.info_once("MORI H2D merges contiguous ranges in the native per-layer DMA")
        events = {}
        timing = self._start_policy_copy(worker.load_stream) if self._policy_copy_times is not None else None
        try:
            for index, (layer, params) in enumerate(self._layer_load_params.items()):
                if runs is None:
                    copy_blocks(source, destination, params)
                else:
                    # Treat each contiguous range as a single native byte-copy
                    # region. Keep this layer's stream and source access order.
                    copy_blocks(
                        [0],
                        [0],
                        params._replace(
                            src_bases=src_bases[index],
                            dst_bases=dst_bases[index],
                            bpb=sizes[index],
                            num_layers=len(lengths),
                        ),
                    )
                if timing is not None and index + 1 == len(self._layer_load_params):
                    self._end_policy_copy(
                        "h2d", metadata.load_event, timing, worker.load_stream, len(metadata.load_gpu_blocks)
                    )
                done = torch.Event()
                done.record(worker.load_stream)
                events[layer] = done
        except BaseException:
            # An error in a later layer may leave earlier copies in flight.
            worker.load_stream.synchronize()
            raise
        return _PreparedLayerLoad(metadata, events, done)

    @contextmanager
    def prepare_layer_load(self, scheduler_output):
        """Start copies before input preparation, then let pre_forward consume them."""
        metadata = scheduler_output.kv_connector_metadata
        if (
            not self.early_layerwise_loads
            or self._fence_previous_forward
            or not isinstance(metadata, SimpleCPUOffloadMetadata)
            or metadata.load_event < 0
            or not self.needs_layerwise_forward(scheduler_output)
            or metadata.need_flush
            or scheduler_output.new_block_ids_to_zero
            or scheduler_output.kv_cache_block_copies
        ):
            yield
            return

        assert self._prepared_layer_load is None
        prepared = self._submit_layer_load(metadata)
        self._prepared_layer_load = prepared
        logger.info_once("MORI H2D submits layer copies before V2 input preparation")
        try:
            yield
            if self._prepared_layer_load is prepared:
                raise RuntimeError("MORI V2 forward did not consume its prepared H2D load")
        finally:
            if self._prepared_layer_load is prepared:
                self._prepared_layer_load = None
                prepared.done.synchronize()

    def start_load_kv(self, forward_context, **kwargs) -> None:
        worker = self.worker_handler
        if worker is None or worker._connector_metadata is None:
            return
        meta = worker._connector_metadata
        if not meta.load_cpu_blocks:
            return

        backend = worker._backend
        if self.hybrid:
            if meta.load_event not in self._hybrid_load_requests:
                self._hybrid_load_requests[meta.load_event] = set(meta.load_event_to_reqs[meta.load_event])
                fence = torch.Event() if self._fence_previous_forward else None
                if fence is not None:
                    fence.record(torch.cuda.current_stream())
                backend.launch_copy(
                    meta.load_cpu_blocks, meta.load_gpu_blocks, False, meta.load_event, self._load_results, fence
                )
            return
        if not isinstance(backend, DmaCopyBackend) or backend._load_params is None:
            raise RuntimeError("MORI batch loads require the vLLM CPU DMA backend")

        # The normal backend submits after forward through a background
        # thread. An event must be recorded before this step's consumer can
        # wait on it, including when forward replays a CUDA graph.
        compute = torch.cuda.current_stream()
        if self._fence_previous_forward:
            worker.load_stream.wait_stream(compute)
        else:
            logger.info_once("MORI H2D overlaps previous forwards using native destination fences")
        # vLLM runner V2 passes attn_metadata separately for FULL replay and
        # supplies a placeholder context, whose mode alone looks eager.
        layerwise = (
            self._layer_load_params
            and "attn_metadata" not in kwargs
            and forward_context.attn_metadata is not None
            and forward_context.cudagraph_runtime_mode in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE)
        )
        prepared = self._prepared_layer_load
        if prepared is not None and prepared.metadata is not meta:
            raise RuntimeError("MORI V2 forward bound a different H2D job after preparation")
        if layerwise:
            logger.info_once("MORI H2D uses per-layer CUDA stream dependencies")
            transfer = prepared or self._submit_layer_load(meta)
            self._layer_load_events = transfer.events
            done = transfer.done
        else:
            if self._layerwise_loads:
                logger.info_once(
                    "MORI H2D uses a batch fence (mapped layers=%d, forward mode=%s, full replay=%s)",
                    len(self._layer_load_params or ()),
                    forward_context.cudagraph_runtime_mode,
                    "attn_metadata" in kwargs,
                )
            if prepared is None:
                timing = self._start_policy_copy(worker.load_stream) if self._policy_copy_times is not None else None
                copy_blocks(meta.load_cpu_blocks, meta.load_gpu_blocks, backend._load_params)
                if timing is not None:
                    self._end_policy_copy("h2d", meta.load_event, timing, worker.load_stream, len(meta.load_gpu_blocks))
                done = torch.Event()
                done.record(worker.load_stream)
            else:
                done = prepared.done
            compute.wait_event(done)
        worker._load_events.append((meta.load_event, done))
        self._prepared_layer_load = None

    def local_load_completed(self, event_id: int) -> bool:
        """Check the copy's completion without consuming the native ACK."""
        worker = self.worker_handler
        assert worker is not None
        if event_id <= worker._load_hwm:
            return True
        return any(index == event_id and event.query() for index, event in worker._load_events)

    def needs_layerwise_forward(self, scheduler_output) -> bool:
        metadata = scheduler_output.kv_connector_metadata
        return bool(
            self._layer_load_params
            and scheduler_output.has_sync_kv_loads
            and metadata is not None
            and metadata.load_cpu_blocks
        )

    def wait_for_layer_load(self, layer_name: str) -> None:
        if self._layer_load_events is not None and (ready := self._layer_load_events.pop(layer_name, None)):
            torch.cuda.current_stream().wait_event(ready)

    def clear_connector_metadata(self) -> None:
        if self._layer_load_events:
            raise RuntimeError(f"MORI layerwise H2D did not see attention for {sorted(self._layer_load_events)}")
        self._layer_load_events = None
        super().clear_connector_metadata()

    def wait_for_save(self) -> None:
        worker = self.worker_handler
        if worker is None or worker._connector_metadata is None:
            return
        meta = worker._connector_metadata
        if not meta.store_gpu_blocks:
            return
        if self.hybrid:
            if meta.store_event not in self._hybrid_store_submitted:
                self._hybrid_store_submitted.add(meta.store_event)
                fence = torch.Event()
                fence.record(torch.cuda.current_stream())
                worker._backend.launch_copy(
                    meta.store_gpu_blocks, meta.store_cpu_blocks, True, meta.store_event, self._store_results, fence
                )
            return
        done = self.writeback_inline(meta.store_gpu_blocks, meta.store_cpu_blocks)
        worker._store_events.append((meta.store_event, done))

    @staticmethod
    def _ready_transfers(results):
        while results:
            ticket, event = results[0]
            try:
                if event is not None and not event.query():
                    return
            except RuntimeError:
                logger.exception("MORI hybrid DMA completion failed for ticket %s", ticket)
                event = None
            results.popleft()
            yield ticket, event

    def get_transfer_results(self, finished_req_ids):
        if not self.hybrid:
            return super().get_transfer_results(finished_req_ids)
        result = KVConnectorTransferResults()
        worker = self.worker_handler
        for ticket, event in self._ready_transfers(self._load_results):
            requests = self._hybrid_load_requests.pop(ticket, set())
            worker._pending_load_event_indices.discard(ticket)
            result.finished_recving.update(requests)
            if event is None:
                result.failed_recving.update(requests)
            elif isinstance(event, TimedDmaEvent):
                self._hybrid_dma_samples["h2d", ticket] = (
                    event.slots * self.slot_bytes,
                    event.start.elapsed_time(event.end),
                )
        for ticket, event in self._ready_transfers(self._store_results):
            self._hybrid_store_submitted.discard(ticket)
            worker._pending_store_event_indices.discard(ticket)
            self._hybrid_store_done[ticket] = 1
            if event is None:
                self._hybrid_store_failed.add(ticket)
            elif isinstance(event, TimedDmaEvent):
                self._hybrid_dma_samples["d2h", ticket] = (
                    event.slots * self.slot_bytes,
                    event.start.elapsed_time(event.end),
                )
        return result

    def build_connector_worker_meta(self):
        if not self.hybrid:
            return super().build_connector_worker_meta()
        if not self._hybrid_store_done and not self._hybrid_dma_samples:
            return None
        workers = dict.fromkeys(self._hybrid_store_done, {self._hybrid_worker_rank})
        result = HybridWorkerMetadata(
            self._hybrid_store_done, self._hybrid_store_failed, workers, self._hybrid_dma_samples
        )
        self._hybrid_store_done, self._hybrid_store_failed, self._hybrid_dma_samples = {}, set(), {}
        return result

    def writeback_retired(self, gpu_blocks: list[int], cpu_blocks: list[int]) -> torch.Event:
        """Copy after native scheduler and transfer refs have retired."""
        logger.info_once("MORI D2H copies retired eviction sources independently of the compute stream")
        return self.writeback_inline(gpu_blocks, cpu_blocks, fence_compute_stream=False)

    def writeback_inline(
        self, gpu_blocks: list[int], cpu_blocks: list[int], *, fence_compute_stream: bool = True
    ) -> torch.Event:
        """Copy preserved HBM pages and return only after the DMA is visible."""
        worker = self.worker_handler
        assert worker is not None
        backend = worker._backend
        if not isinstance(backend, DmaCopyBackend) or backend._store_params is None:
            raise RuntimeError("MORI writeback requires the vLLM CPU DMA backend")

        stream = worker.store_stream
        if fence_compute_stream:
            stream.wait_stream(torch.cuda.current_stream())
        params = backend._store_params
        timing = self._start_policy_copy(stream) if self._policy_copy_times is not None else None
        if self._triton_writeback and len(gpu_blocks) * params.num_layers >= MIN_N and np.all(params.bpb % 8 == 0):
            # The native kernel writes pinned DRAM through CUDA unified
            # addressing on the same stream as the DMA fallback.
            logger.info_once("MORI D2H writeback uses the native vLLM Triton copy kernel")
            gpu = np.asarray(gpu_blocks, dtype=np.uint64)
            cpu = np.asarray(cpu_blocks, dtype=np.uint64)
            strides = params.bpb[:, None]
            source = params.src_bases[:, None] + gpu * strides
            destination = params.dst_bases[:, None] + cpu * strides
            sizes = np.repeat(params.bpb, len(gpu))
            with torch.cuda.stream(stream):
                swap_blocks_batch(
                    torch.from_numpy(source.ravel().view(np.int64)),
                    torch.from_numpy(destination.ravel().view(np.int64)),
                    torch.from_numpy(sizes.view(np.int64)),
                    bytes_per_chunk=4096,
                )
        else:
            copy_blocks(gpu_blocks, cpu_blocks, params)
        if timing is not None:
            self._end_policy_copy("d2h", tuple(gpu_blocks), timing, stream, len(gpu_blocks))
        done = torch.Event()
        done.record(stream)
        done.synchronize()
        if timing is not None and self._calibrate_dma is not None:
            self.calibrate_copy("d2h", tuple(gpu_blocks))
        return done
