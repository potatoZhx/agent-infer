# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""CleanJoint R6 native admission, bucket quotes, and winner validation."""

from bisect import bisect_left
from itertools import chain
from math import inf
from operator import itemgetter
from time import perf_counter_ns, thread_time_ns

from agentinfer.agentcache.mori.hiradix import LOAD_BACK_THRESHOLD
from agentinfer.agentcache.mori.programs import request_program
from agentinfer.scheduling.clean_joint.v9 import Latency, PhysicalSeconds, batching_gain, deficits, ema, small_cover


def quote_curve(rows, host_free, write, protected_host):
    """Price a reclaim prefix while consuming disjoint Host credits."""
    supply, unbacked, host = [], [], []
    for backed, remaining, only, cb, cold, ch in rows:
        if backed:
            supply.append((cb, backed))
        if remaining:
            unbacked.append((cb, cold, remaining))
        if only:
            host.append((ch, only))
    closed = [(n, n * rate) for rate, n in supply] if len(rows) <= 3 else ()
    host.sort()
    credit, available, ch = 0, host_free, 0.0
    for cb, cold, remaining in sorted(unbacked):
        while remaining:
            while not available and credit < len(host):
                ch, pages = host[credit]
                credit += 1
                skip = min(protected_host, pages)
                protected_host -= skip
                available = pages - skip
            store = write + cb + ch
            if not available or store >= cold:
                supply.append((cold, remaining))
                break
            pages = min(remaining, available)
            supply.append((store, pages))
            available -= pages
            remaining -= pages
    supply.sort()
    ends, losses = [0], [0.0]
    for rate, pages in supply:
        ends.append(ends[-1] + pages)
        losses.append(losses[-1] + pages * rate)

    def loss(deficit):
        if deficit <= 0:
            return 0.0
        if deficit > ends[-1]:
            return inf
        i = bisect_left(ends, deficit) - 1
        value = losses[i] + (deficit - ends[i]) * supply[i][0]
        return min(value, small_cover(closed, deficit)) if closed else value

    return loss


def finite_release(tree, ledger, request, steps):
    """Credit unused reservations and private tail slots with no reusable hash."""
    rid = request.request_id
    final = request.num_tokens + steps
    garbage = set()
    growth = 0
    for manager in ledger.manager.coordinator.single_type_managers:
        blocks, page_size = manager.req_to_blocks.get(rid, ()), manager.block_size
        growth += max(0, (final + page_size - 1) // page_size - len(blocks))
        garbage.update(
            b.block_id
            for b in blocks[final // page_size :]
            if not b.is_null
            and b.ref_cnt == 1
            and b.block_hash is None
            and b.block_id not in tree.device.by_id
            and b.block_id not in tree.device.pool._reuse_watchers
        )
    return max(0, ledger.outstanding[rid] - growth), len(garbage)


class NativeV9:
    def __init__(self, tree, index):
        self.tree, self.index, self.state = tree, index, index.factors.global_factors
        self.physical = PhysicalSeconds()
        self.output_estimate = 128.0
        self.h_hbm, self.h_as = 10.0, 120.0
        self.prices, self.forward_steps = {}, {}
        self.last_forward, self.previous_forward = None, False
        self.sched_cpu_ns, self.native_quote_ns, self.inline_dma_ns = Latency(), Latency(), Latency()
        self.pressured_sched_cpu_ns, self.plan_ns = Latency(), Latency()
        self.step_started = self.quote_elapsed = self.inline_dma_elapsed = self.inline_dma_cpu = 0
        self.curves, self.quote_revision, self.price_epoch, self.pressured = {}, None, -1, False
        self.winner_plans = self.pos = self.total_winner_plans = 0

    def start_step(self):
        self.step_started, self.pressured = thread_time_ns(), False
        self.quote_elapsed = self.inline_dma_elapsed = self.inline_dma_cpu = self.winner_plans = 0
        epoch = int(self.index.now * 4)
        if epoch != self.price_epoch:
            self.prices.clear()
            self.price_epoch = epoch

    def finish_step(self):
        cpu = max(0, thread_time_ns() - self.step_started - self.inline_dma_cpu)
        self.sched_cpu_ns.observe(cpu)
        self.native_quote_ns.observe(self.quote_elapsed)
        self.inline_dma_ns.observe(self.inline_dma_elapsed)
        if self.pressured:
            self.pressured_sched_cpu_ns.observe(cpu)

    def scheduled_forward(self, output, prefill, decode, marginal):
        if prefill or decode:
            self.forward_steps[id(output)] = self.previous_forward, prefill, decode, marginal
        self.previous_forward = bool(prefill or decode)

    def completed_forward(self, output, now):
        row = self.forward_steps.pop(id(output), None)
        if row is None:
            return
        busy, prefill, decode, marginal = row
        if busy and self.last_forward is not None and now > self.last_forward and not output.has_sync_kv_loads:
            self.physical.observe_step(now - self.last_forward, prefill, decode, marginal)
            self.h_hbm, self.h_as = self.physical.horizons(
                self.tree.device.pool.num_gpu_blocks - 1, self.tree.host.pool.num_gpu_blocks - 1
            )
        self.last_forward = now

    def note_arrival(self, request):
        depth = request.num_prompt_tokens // self.tree.page_size
        ref = request_program(request)
        self.physical.new_pages += depth - (self.state.observe_prefix(ref, request.block_hashes) if ref else 0)

    def note_completion(self, ref, request):
        depth = request.num_tokens // self.tree.page_size
        self.physical.context_pages += depth
        self.physical.new_pages += request.num_output_tokens // self.tree.page_size
        self.output_estimate = ema(self.output_estimate, request.num_output_tokens)
        if ref is not None:
            self.state.prefixes[ref] = tuple(request.block_hashes[:depth])

    def report(self, _page_bytes):
        return {
            "future_oracle_reads": self.state.future_oracle_reads,
            "loser_plans": 0,
            "winner_plans": min(1, self.total_winner_plans),
            "winner_plans_total": self.total_winner_plans,
            "pos": self.pos,
            "plan_ns": self.plan_ns.summary(),
            "sched_cpu_ns": self.sched_cpu_ns.summary(),
            "inline_dma_ns": self.inline_dma_ns.summary(),
            "pressured_sched_cpu_ns": self.pressured_sched_cpu_ns.summary(),
            "quote_ns": self.native_quote_ns.summary(),
            "turnover_horizon_s": {"hbm": self.h_hbm, "dram": self.h_as},
            "calibration": {key: getattr(self.physical, key) for key in ("t0", "cb", "s_pf", "bw_h2d", "bw_d2h")},
        }

    def tier_costs(self, bucket):
        if bucket in self.prices:
            return self.prices[bucket]
        state, p, model = self.state, self.tree.page_size, self.physical
        hbm = active = depth = 0
        for ref in bucket.owners if bucket is not None else (None,):
            program = self.index.factors.for_program(ref)
            if ref is not None and (program is None or not self.tree.placement.has_program(ref)):
                continue
            probability = state.p_cont(ref)
            depth = max(depth, len(state.prefixes.get(ref, ())))
            if program is not None and program.acting_since is None:
                hbm += probability
                active += probability
            else:
                age = 0 if program is None else max(0, self.index.now - program.acting_since)
                hbm += probability * state.survival.within(age, self.h_hbm)
                active += probability * state.survival.within(age, self.h_as)
        recompute = model.prefill((depth + 1) * p) - model.prefill(depth * p)
        load = model.transfer(1, p, "h2d")
        cb = hbm * min(load, recompute)
        result = cb, max(cb, active * recompute), active * max(0.0, recompute - load)
        self.prices[bucket] = result
        return result

    def retention(self, bucket, host, backed):
        cb, cold, ch = self.tier_costs(bucket)
        write = self.physical.transfer(1, self.tree.page_size, "d2h")
        return 0, ch if host else cb if backed else min(write + cb, cold)

    def quote(self, dn, dd, protected_host):
        started = perf_counter_ns()
        tree = self.tree
        index, host_free = self.index, tree.host.free_uncached()
        snapshot = index.revision, index.readiness, self.state.revision, self.price_epoch, host_free
        if snapshot != self.quote_revision:
            self.curves.clear()
            self.quote_revision = snapshot
        if protected_host not in self.curves:
            rows = [(b.dev_backed, b.dev_unbacked, b.host_only, *self.tier_costs(b)) for b in index.reclaimable]
            write = self.physical.transfer(1, tree.page_size, "d2h") if tree.cache_controller else inf
            self.curves[protected_host] = quote_curve(rows, host_free, write, protected_host)
        curve = self.curves[protected_host]
        losses = curve(dn), curve(dd)
        self.quote_elapsed += perf_counter_ns() - started
        return losses

    def exact_loss(self, plan):
        tree, buckets = self.tree, self.index.by_node
        write = self.physical.transfer(1, tree.page_size, "d2h")
        costs, dev, host = self.tier_costs, tree.device.by_id, tree.host.by_id
        return (
            sum(costs(buckets.get(dev[slot]))[slot in plan.cold] for slot in plan.discard)
            + sum(write + costs(buckets.get(dev[slot]))[0] for slot in plan.stores)
            + sum(costs(buckets.get(host[slot]))[2] for slot in plan.host_victims)
        )

    def remaining(self, request):
        return max(1, min(request.max_tokens, int(self.output_estimate)) - request.num_output_tokens)

    def admissions(self, scheduler, selected, waiting, holding, ledger, batch):
        tree, index = self.tree, self.index
        limit = min(selected.remaining(scheduler._prefill_step_budget()), scheduler.max_prefill_tokens - batch.tokens)
        busy = bool(scheduler.running)
        full = len(ledger.requests) + ledger.external_slots >= scheduler.max_num_active_reqs
        if limit <= 0 or tree.evictions_pending() or full and not holding:
            return False
        if busy:
            forecasts = {r: self.remaining(r) for r in scheduler.running}
            retiring = min(forecasts, key=forecasts.get)
            first, longest, released = forecasts[retiring], max(forecasts.values()), None
        unused, free = tree.device.free_uncached(), tree.device.pool.get_num_free_blocks()
        revision = index.revision, index.readiness, self.state.revision
        best, model, p = None, self.physical, tree.page_size
        active_loras = {r.lora_request.lora_int_id for r in scheduler.running if r.lora_request}
        lora_full = scheduler.lora_config and len(active_loras) >= scheduler.lora_config.max_loras
        candidates = []
        for request in chain(holding, waiting):
            rid = request.request_id
            held = rid in ledger.requests
            lora = request.lora_request
            if not scheduler._v8_ready(request):
                continue
            if not held and (full or lora_full and lora and lora.lora_int_id not in active_loras):
                continue
            local, host, blocked = tree.peek_prefix(request, cache=True)
            resident = ledger.pages - ledger.outstanding.get(rid, 0)
            horizon, _ = ledger.horizon(request, request.num_tokens, scheduler.num_lookahead_tokens)
            if (
                blocked
                or busy
                and scheduler.dense_kv
                and resident + horizon - local - ledger.manager.v8_attached(rid) > free
            ):
                continue
            host = host if host * p >= LOAD_BACK_THRESHOLD else 0
            matched = max(request.num_computed_tokens, (local + host) * p)
            restore = model.transfer(host, p, "h2d")
            prefill = max(0.0, model.prefill(request.num_prompt_tokens) - model.prefill(matched))
            service = max(0.05, prefill + restore)
            gain = 0.0
            if busy:
                duration = first * (model.t0 + len(forecasts) * model.cb)
                penalty = min(1.0, duration / self.h_hbm) * model.transfer(local, p, "h2d")
                gain = batching_gain(first, longest, self.remaining(request), model.t0, restore, restore + penalty)
            rank = gain / service if busy else 1 / service
            if rank > 0:
                candidates.append((rank, request, held, resident, host, matched, gain, service))
        for rank, request, held, resident, host, matched, gain, service in sorted(
            candidates, key=itemgetter(0), reverse=True
        ):
            if rank <= (best[0] if best else 0.0):
                break
            offer, reason = scheduler._v8_offer(request, ledger, limit, bypass=True)
            if offer is None:
                if reason == "native_prompt_limit":
                    scheduler.failed_decodes.add(request.request_id)
                continue
            if scheduler._v8_fit(offer, resident, check_reclaim=False)[0]:
                continue
            needed = max(0, offer.issue - offer.repins - unused)
            if not busy and needed and (tree.v8_transfers_pending() or scheduler.deferred_frees):
                continue
            quoted_now = quoted_later = dn = 0
            if busy:
                demand = min(offer.demand, host + (request.num_tokens - matched + self.remaining(request) + p - 1) // p)
                need = max(offer.issue - offer.repins, resident + demand)
                if need > unused and released is None:
                    released = finite_release(tree, ledger, retiring, first)
                dn, dd = deficits(need, unused, *(released or (0, 0)))
                self.pressured |= bool(dn)
                if dn:
                    quoted_now, quoted_later = self.quote(dn, dd, len(offer.protection.host))
                    if quoted_now == inf:
                        continue
                rank = (gain - (quoted_now - quoted_later)) / service
            if rank > (best[0] if best else 0.0):
                best = rank, offer, held, needed, gain, quoted_now - quoted_later, quoted_later, dn
        if best is None or revision != (index.revision, index.readiness, self.state.revision):
            return False
        _, offer, held, needed, gain, loss, quoted_later, dn = best
        if needed:
            self.pressured = True
            started = perf_counter_ns()
            assert not self.winner_plans
            self.winner_plans = 1
            self.total_winner_plans += 1
            plan = tree.plan_v8(needed, offer.protection)
            self.plan_ns.observe(perf_counter_ns() - started)
            if plan is None or revision != (index.revision, index.readiness, self.state.revision):
                return False
            if busy and (loss := max(loss, self.exact_loss(plan) - quoted_later)) >= gain:
                return False
            if tree.stage_v8(needed, offer.protection, plan=plan) != ():
                return False
        queue = scheduler.kv_holding_waiting if held else scheduler.waiting
        if scheduler._v8_try(selected, queue, offer.request, offer, ledger, batch, holding=held) is not None:
            return False
        self.pos += busy and bool(dn)
        if (trace := scheduler.policy_trace) is not None:
            rid, chunk = offer.request.request_id, offer.tokens
            trace.emit("v9_action", request=rid, delta_j=gain - loss, busy=busy, pressured=bool(dn), chunk=chunk)
        return True
