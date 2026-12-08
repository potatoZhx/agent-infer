# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Install Program admission on the synchronous or asynchronous MORI engine."""

from time import monotonic

from vllm.v1.request import RequestStatus

from agentinfer.agentcache.core.scheduler import add_to_native_waiting, admission_settings
from agentinfer.agentcache.core.vllm_logging import attach_agentinfer_to_vllm_logging
from agentinfer.agentcache.mori.engine.scheduler import MoriAsyncScheduler, MoriScheduler
from agentinfer.agentcache.mori.ipc import install_core_utility, native_finished_requests
from agentinfer.agentcache.mori.runtime.controller import MoriProgramAdmissionController
from agentinfer.agentcache.mori.runtime.program_cache import HiRadixProgramCache, HybridProgramCache
from agentinfer.agentcache.mori.runtime.timer import install_mori_timer


class _MoriProgramAdmissionMixin:
    def __init__(self, vllm_config, kv_cache_config, *args, **kwargs):
        settings, backend_id, _, _ = admission_settings(vllm_config)
        if settings.get("strategy") != "mori":
            raise ValueError("The MORI scheduler bridge requires the MORI Program strategy")
        super().__init__(vllm_config, kv_cache_config, *args, **kwargs)
        self.program_admission = None
        try:
            attach_agentinfer_to_vllm_logging()
            self._install_program_admission(settings, backend_id)
            install_core_utility()
            install_mori_timer()
        except BaseException:
            self.shutdown()
            raise

    def _install_program_admission(self, settings, backend_id):
        tree = self.tree_cache
        self.program_admission = MoriProgramAdmissionController.from_settings(
            HiRadixProgramCache(tree), settings, backend_id
        )
        tree.placement.current_ref = self.program_admission.runtime.registry.current_ref

    def _detach_program_admission(self):
        self.tree_cache.placement.current_ref = None

    def add_request(self, request):
        queued_at = monotonic()
        native_add = super().add_request
        self.program_admission.add_request(request, lambda child: add_to_native_waiting(child, queued_at, native_add))

    def finish_requests(self, request_ids, finished_status):
        ids = request_ids if request_ids is None or isinstance(request_ids, str) else tuple(request_ids)
        retained = self.program_admission.finish_requests(ids, finished_status)
        return native_finished_requests(retained) + super().finish_requests(ids, finished_status)

    def shutdown(self):
        try:
            if self.program_admission is not None:
                self.program_admission.finish_requests(None, RequestStatus.FINISHED_ABORTED)
        finally:
            if self.program_admission is not None:
                self._detach_program_admission()
                self.program_admission = None
            super().shutdown()


class MoriSyncSchedulerBridge(_MoriProgramAdmissionMixin, MoriScheduler):
    """Admit Programs and run synchronous MORI request batches."""


class MoriAsyncSchedulerBridge(_MoriProgramAdmissionMixin, MoriAsyncScheduler):
    """Admit Programs and run MORI batches with native async output bookkeeping."""


class _MoriHybridProgramAdmissionMixin(_MoriProgramAdmissionMixin):
    def _install_program_admission(self, settings, backend_id):
        if settings.get("mori_hybrid_p0") is not True:
            raise ValueError("The MORI hybrid scheduler bridge requires the hybrid P0 serving profile")
        self.program_admission = MoriProgramAdmissionController.from_settings(
            HybridProgramCache(self, self.kv_layout),
            settings,
            backend_id,
            kv_layout=self.kv_layout,
            holder_needs_peer=self.holder_needs_peer,
            native_program_refs=self.native_program_refs,
        )
        if self.program_admission.config.hybrid_admission in ("physical", "fair"):
            self.hybrid_budget_reserves = self.program_admission.cache.native_reserves
            self.hybrid_can_start = self.program_admission.cache.can_start

    def _detach_program_admission(self):
        # Native pools have no Program ownership callback to detach.
        pass


def __getattr__(name: str):
    """Resolve the hybrid bridge only when vLLM selects its class path."""
    if name not in ("MoriHybridSyncSchedulerBridge", "MoriHybridAsyncSchedulerBridge"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    from agentinfer.agentcache.mori.engine.hybrid import MoriHybridAsyncScheduler, MoriHybridScheduler

    for bridge_name, engine in (
        ("MoriHybridSyncSchedulerBridge", MoriHybridScheduler),
        ("MoriHybridAsyncSchedulerBridge", MoriHybridAsyncScheduler),
    ):
        globals()[bridge_name] = type(bridge_name, (_MoriHybridProgramAdmissionMixin, engine), {"__module__": __name__})
    return globals()[name]
