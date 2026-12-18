# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Install Program admission on the synchronous or asynchronous MORI engine."""

from time import monotonic

from vllm.v1.request import RequestStatus

from agentinfer.agentcache.core.scheduler import add_to_native_waiting, admission_settings
from agentinfer.agentcache.core.vllm_logging import attach_agentinfer_to_vllm_logging
from agentinfer.agentcache.mori.admission import PROGRAM_STRATEGIES, MoriProgramAdmissionController
from agentinfer.agentcache.mori.connector import configured_slot_bytes
from agentinfer.agentcache.mori.ipc import install_core_utility, native_finished_requests
from agentinfer.agentcache.mori.program_cache import HiRadixProgramCache
from agentinfer.agentcache.mori.program_lifecycle import ProgramLifecycle
from agentinfer.agentcache.mori.scheduler import MoriAsyncScheduler, MoriScheduler
from agentinfer.agentcache.mori.timer import install_invalid_add_handler, install_mori_timer


class _MoriProgramAdmissionMixin:
    def __init__(self, vllm_config, kv_cache_config, *args, **kwargs):
        settings, backend_id, _, _ = admission_settings(vllm_config)
        if settings.get("strategy") not in PROGRAM_STRATEGIES:
            raise ValueError("The MORI scheduler bridge requires the MORI Program strategy or clean_joint")
        super().__init__(vllm_config, kv_cache_config, *args, **kwargs)
        self.program_admission = None
        try:
            attach_agentinfer_to_vllm_logging()
            tree = self.tree_cache
            self.program_admission = MoriProgramAdmissionController.from_settings(
                HiRadixProgramCache(tree), settings, backend_id
            )
            tree.placement.current_ref = self.program_admission.runtime.registry.current_ref
            if (factors := self.program_admission.v8_factors) is not None:
                tree.bind_v8(factors, self.program_admission.config)
            if (trace := self.program_admission.policy_trace) is not None:
                self.policy_trace = trace
                trace.owner = self
                tree.policy_trace = trace
                if tree.cache_controller is not None:
                    tree.cache_controller.policy_trace = trace
                    trace.page_bytes = configured_slot_bytes(kv_cache_config) or None
            if tree.hybrid is not None and tree.v8 is not None and tree.v8.v9 is not None:
                tree.v8.v9.physical.page_bytes = configured_slot_bytes(kv_cache_config)
            if trace is not None:
                self.program_admission._observe_policy("initial")
            install_core_utility()
            install_mori_timer()
        except BaseException:
            self.shutdown()
            raise

    def add_request(self, request):
        queued_at = monotonic()
        native_add = super().add_request

        def publish(child):
            add_to_native_waiting(child, queued_at, native_add)

        if self.program_admission.v8:
            self.program_admission.add_request(
                request,
                publish,
                queued_at=queued_at,
                is_published=lambda child: self.requests.get(child.request_id) is child,
            )
        else:
            self.program_admission.add_request(request, publish)

    def finish_requests(self, request_ids, finished_status):
        ids = request_ids if request_ids is None or isinstance(request_ids, str) else tuple(request_ids)
        retained = self.program_admission.finish_requests(ids, finished_status)
        finished = native_finished_requests(retained) + super().finish_requests(ids, finished_status)
        if self.program_admission.v8:
            for request in finished:
                self.tree_cache.forget_v8_child(request[0] if isinstance(request, tuple) else request.request_id)
            if ids is None:
                self.program_admission.shutdown_v8()
        return finished

    def shutdown(self):
        admission = self.program_admission
        try:
            if admission is not None:
                try:
                    if admission.v8 and self.tree_cache.v8 is not None:
                        self.finish_requests(None, RequestStatus.FINISHED_ABORTED)
                    else:
                        admission.finish_requests(None, RequestStatus.FINISHED_ABORTED)
                finally:
                    if (trace := admission.policy_trace) is not None:
                        try:
                            trace.summary(admission)
                        finally:
                            trace.close()
                            self.policy_trace = None
                            self.tree_cache.policy_trace = None
                            if self.tree_cache.cache_controller is not None:
                                self.tree_cache.cache_controller.policy_trace = None
        finally:
            if admission is not None:
                if admission.v8:
                    self.tree_cache.unbind_v8()
                self.tree_cache.placement.current_ref = None
                self.program_admission = None
            super().shutdown()


class MoriSyncSchedulerBridge(_MoriProgramAdmissionMixin, MoriScheduler):
    """Admit Programs and run synchronous MORI request batches."""


class MoriAsyncSchedulerBridge(_MoriProgramAdmissionMixin, MoriAsyncScheduler):
    """Admit Programs and run MORI batches with native async output bookkeeping."""


class _CleanJointV3Mixin:
    def __init__(self, vllm_config, kv_cache_config, *args, **kwargs):
        settings, backend_id, _, _ = admission_settings(vllm_config)
        if settings.get("strategy") != "clean_joint" or settings.get("stage_b") != "v3":
            raise ValueError("CleanJoint v3 requires an explicit stage_b=v3")
        super().__init__(vllm_config, kv_cache_config, *args, **kwargs)
        try:
            attach_agentinfer_to_vllm_logging()
            self.program_admission = self.lifecycle = ProgramLifecycle(self, backend_id)
            install_core_utility()
            install_invalid_add_handler()
        except BaseException:
            super().shutdown()
            raise

    def add_request(self, request):
        self.lifecycle.on_request_add(request, monotonic())
        try:
            super().add_request(request)
        except BaseException:
            self.lifecycle.on_request_abort([request.request_id])
            raise

    def finish_requests(self, request_ids, finished_status):
        ids = (
            tuple(self.requests)
            if request_ids is None
            else (request_ids,)
            if isinstance(request_ids, str)
            else tuple(request_ids)
        )
        finished = super().finish_requests(ids, finished_status)
        self.lifecycle.on_request_abort(ids)
        return finished

    def shutdown(self):
        try:
            self.finish_requests(None, RequestStatus.FINISHED_ABORTED)
            for pid in tuple(self.lifecycle.programs):
                self.lifecycle.release(pid)
            self.tree_cache.placement.current_ref = None
        finally:
            super().shutdown()


class CleanJointV3SyncSchedulerBridge(_CleanJointV3Mixin, MoriScheduler):
    """Synchronous native scheduler with engine-local Program lifecycle."""


class CleanJointV3AsyncSchedulerBridge(_CleanJointV3Mixin, MoriAsyncScheduler):
    """Async output bookkeeping with engine-local Program lifecycle."""
