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
from agentinfer.scheduling.clean_joint.v8 import DrainWitness
from agentinfer.scheduling.clean_joint.v9 import Latency, PhysicalSeconds, batching_gain, ema


def quote_curve(rows, host_free, write):
    """Assign Host slots by savings, then index immediate and delayed loss by page count."""
    fixed = [(now[0], tau[0], n) for n, _, _, now, tau in rows if n]
    host = sorted((now[2], tau[2], n) for _, _, n, now, tau in rows if n)
    choices = sorted((write + cb - cold, write + cb, cold, tau, n) for _, n, _, (cb, cold, _, _), tau in rows if n)

    def prefix(protected):
        supply, credit = fixed.copy(), 0
        available, ch, host_tau = host_free, 0.0, 0.0
        for _, store, cold, tau, remaining in choices:
            while remaining:
                while not available and credit < len(host) and store <= cold:
                    ch, host_tau, available = host[credit]
                    credit += 1
                    available, protected = available - protected, False
                if not available or store + ch > cold:
                    supply.append((cold, tau[1], remaining))
                    break
                pages = min(remaining, available)
                supply.append((store + ch, tau[0] + write * tau[3] + host_tau, pages))
                available, remaining = available - pages, remaining - pages
        ends, now, tau = [0], [(0.0, 0.0)], [(0.0, 0.0)]
        for price, delayed, pages in sorted(supply):
            ends.append(ends[-1] + pages)
            now.append((now[-1][0] + price * pages, price))
            tau.append((tau[-1][0] + delayed * pages, delayed))
        return ends, now, tau

    base, alternate = prefix(False), None

    def quote(dn, dd, protected=False):
        nonlocal alternate
        if dn > base[0][-1]:
            return inf
        if protected and alternate is None:
            alternate = prefix(True) if host and host_free < base[0][-1] else base
        ends, now, tau = alternate if protected else base
        dd = min(dn, dd)
        n, d = bisect_left(ends, dn), bisect_left(ends, dd)
        return now[n][0] - (ends[n] - dn) * now[n][1] - now[d][0] + tau[d][0] + (ends[d] - dd) * (now[d][1] - tau[d][1])

    return quote


def finite_release(tree, ledger, request, steps):
    rid, final, garbage, growth = request.request_id, request.num_tokens + steps, set(), 0
    cached, watched = tree.device.by_id, tree.device.pool._reuse_watchers
    for manager in ledger.manager.coordinator.single_type_managers:
        blocks, page_size = manager.req_to_blocks.get(rid, ()), manager.block_size
        growth += max(0, (final + page_size - 1) // page_size - len(blocks))
        for block in blocks[final // page_size :]:
            slot = block.block_id
            private = not block.is_null and block.ref_cnt == 1 and block.block_hash is None
            if private and slot not in cached and slot not in watched:
                garbage.add(slot)
    return max(0, ledger.outstanding[rid] - growth), len(garbage)


class NativeV9:
    def __init__(self, tree, index):
        self.tree, self.index, self.state = tree, index, index.factors.global_factors
        self.physical = PhysicalSeconds()
        self.output_estimate, self.h_hbm, self.h_as = 128.0, 10.0, 120.0
        self.prices, self.forward_steps = {}, {}
        self.last_forward, self.previous_forward = None, False
        self.sched_cpu_ns, self.native_quote_ns, self.inline_dma_ns = Latency(), Latency(), Latency()
        self.pressured_sched_cpu_ns, self.plan_ns = Latency(), Latency()
        self.step_started = self.quote_elapsed = self.inline_dma_elapsed = self.inline_dma_cpu = 0
        self.curve, self.quote_revision, self.price_epoch = None, None, None
        self.rejections, self.drain_room, self.tail_horizon = {}, 0, 0
        self.winner_plans = self.pos = self.total_winner_plans = self.rejected = self.certificate_hits = 0

    def start_step(self, started, now):
        self.step_started, self.pressured = started, False
        self.quote_elapsed = self.inline_dma_elapsed = self.inline_dma_cpu = self.winner_plans = 0
        epoch = int(now * 4)
        if epoch != self.price_epoch:
            self.prices.clear()
            self.price_epoch = epoch
            gaps = (p.acting_since for _, p in self.index.factors.program_factors)
            self.state.survival.refresh(sum(min(120.0, max(0.0, now - gap)) for gap in gaps if gap is not None))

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
        ref = request_program(request)
        reused = self.state.observe_prefix(ref, request.block_hashes) if ref else 0
        self.physical.new_pages += request.num_prompt_tokens // self.tree.page_size - reused

    def note_completion(self, ref, request):
        self.physical.context_pages += (depth := request.num_tokens // self.tree.page_size)
        self.physical.new_pages += request.num_output_tokens // self.tree.page_size
        self.output_estimate = ema(self.output_estimate, request.num_output_tokens)
        if ref is not None:
            self.state.prefixes[ref] = tuple(request.block_hashes[:depth])

    def report(self, _page_bytes):
        timings = ("plan_ns", "sched_cpu_ns", "inline_dma_ns", "pressured_sched_cpu_ns")
        return {
            "future_oracle_reads": self.state.future_oracle_reads,
            "loser_plans": 0,
            "winner_plans": min(1, self.total_winner_plans),
            "winner_plans_total": self.total_winner_plans,
            "pos": self.pos,
            "plan_rejections": self.rejected,
            "rejection_certificate_hits": self.certificate_hits,
            **{key: getattr(self, key).summary() for key in timings},
            "quote_ns": self.native_quote_ns.summary(),
            "turnover_horizon_s": {"hbm": self.h_hbm, "dram": self.h_as},
            "calibration": {key: getattr(self.physical, key) for key in ("t0", "cb", "s_pf", "bw_h2d", "bw_d2h")},
        }

    def tier_costs(self, bucket, d_tau=None):
        key = bucket if d_tau is None else (bucket, d_tau)
        if key in self.prices:
            return self.prices[key]
        state, p, model = self.state, self.tree.page_size, self.physical
        hbm = active = depth = boost = 0
        miss = float(d_tau is not None)
        hbm_h, active_h = (self.h_hbm, self.h_as) if d_tau is None else (min(d_tau, self.h_hbm), min(d_tau, self.h_as))
        for ref in bucket.owners if bucket is not None else (None,):
            program = self.index.factors.for_program(ref)
            if ref is not None and (program is None or not self.tree.placement.has_program(ref)):
                continue
            probability, prefix = state.p_cont(ref), len(state.prefixes.get(ref, ()))
            depth = max(depth, prefix)
            acting = program is not None and program.acting_since is not None
            age = max(0.0, self.index.now - program.acting_since) if acting else 0.0
            if d_tau is None and program is not None and not acting:
                hb = act = 1.0 if prefix else probability
            else:
                returned = state.survival.within(age, hbm_h)
                hb, act = probability * returned, probability * state.survival.within(age, active_h)
                # A shared page pays one write when any of its owners returns.
                miss *= 1 - returned
            hbm, active = hbm + hb, active + act
            if d_tau is None and program is not None and self.index.now - state.restored.get(ref, -inf) <= self.h_hbm:
                boost += 1.0 - hb
        recompute = model.prefill((depth + 1) * p) - model.prefill(depth * p)
        load = model.transfer(1, p, "h2d")
        hit = min(load, recompute)
        cb = (hbm + boost) * hit
        result = cb, max(hbm * hit, active * recompute), active * max(0.0, recompute - load), 1 - miss
        if d_tau is not None:
            result = tuple(map(min, result, self.tier_costs(bucket)))
        return self.prices.setdefault(key, result)

    def retention(self, bucket, host, backed, ch_floor=0.0):
        cb, cold, ch, _ = self.tier_costs(bucket)
        write = self.physical.transfer(1, self.tree.page_size, "d2h")
        return 0, ch if host else cb if backed else min(write + cb + ch_floor, cold)

    def snapshot(self):
        index = self.index
        return index.revision, index.readiness, self.state.revision, self.price_epoch, self.tree.host.free_uncached()

    def quote(self, dn, dd, protected_host, snapshot, first, d_tau):
        started = perf_counter_ns()
        revision = snapshot, first, d_tau
        if revision != self.quote_revision:
            costs, buckets = self.tier_costs, self.index.reclaimable
            rows = [(b.dev_backed, b.dev_unbacked, b.host_only, costs(b), costs(b, d_tau)) for b in buckets]
            write = self.physical.transfer(1, self.tree.page_size, "d2h") if self.tree.cache_controller else inf
            self.curve, self.quote_revision = quote_curve(rows, snapshot[-1], write), revision
        losses = self.curve(dn, dd, protected_host)
        self.quote_elapsed += perf_counter_ns() - started
        return losses

    def exact_loss(self, plan, dd, d_tau):
        tree, costs, nodes = self.tree, self.tier_costs, self.index.by_node
        write = self.physical.transfer(1, tree.page_size, "d2h")
        stores = set(plan.stores)
        dd = min(dd, len(plan.steps))
        host_start = plan.steps[dd - 1][1] if dd else 0
        device_loss = 0.0
        for i, (slot, _) in enumerate(plan.steps):
            price = costs(nodes.get(tree.device.by_id[slot]), d_tau if i < dd else None)
            device_loss += price[0] + write * price[3] if slot in stores else price[slot in plan.cold]
        return device_loss + sum(
            costs(nodes.get(tree.host.by_id[slot]), d_tau if i < host_start else None)[2]
            for i, slot in enumerate(plan.host_victims)
        )

    def remaining(self, request):
        return max(1, min(request.max_tokens, int(self.output_estimate)) - request.num_output_tokens)

    def admissions(self, scheduler, selected, waiting, holding, ledger, batch):
        tree, index, model, p = self.tree, self.index, self.physical, self.tree.page_size
        limit = min(selected.remaining(scheduler._prefill_step_budget()), scheduler.max_prefill_tokens - batch.tokens)
        capacity, max_slots = tree.device.pool.num_gpu_blocks - 1, scheduler.max_num_active_reqs
        full = len(ledger.requests) + ledger.external_slots >= max_slots
        if limit <= 0 or tree.evictions_pending():
            return False
        forecasts = {r: self.remaining(r) for r in scheduler.running}
        if forecasts:
            retiring = min(forecasts, key=forecasts.get)
            first, longest, released = forecasts[retiring], max(forecasts.values()), None
            d_tau = first * (model.t0 + len(forecasts) * model.cb)
        unused, free = tree.device.free_uncached(), tree.device.pool.get_num_free_blocks()
        snapshot, witness, oldest = self.snapshot(), index.drain, None
        active_loras = {r.lora_request.lora_int_id for r in scheduler.running if r.lora_request}
        lora_full = scheduler.lora_config and len(active_loras) >= scheduler.lora_config.max_loras
        candidates = []
        for request in chain(holding, waiting):
            rid = request.request_id
            held, age = rid in ledger.requests, self.state.queued.get(rid)
            lora_blocked = lora_full and (lora := request.lora_request) and lora.lora_int_id not in active_loras
            if not scheduler._v8_ready(request) or not held and lora_blocked:
                continue
            local, host, blocked = tree.peek_prefix(request, cache=True)
            resident = ledger.pages - ledger.outstanding.get(rid, 0)
            horizon, _ = ledger.horizon(request, request.num_tokens, scheduler.num_lookahead_tokens)
            demand = horizon - local - ledger.manager.v8_attached(rid)
            tail = witness is not None and witness.child == rid
            physical = forecasts and scheduler.dense_kv and resident + demand > free
            aged = age and index.now - age.queued_since >= index.config.swap_wait_s
            if not witness and physical and not held and not blocked and horizon <= capacity and aged:
                if oldest is None or age.order < oldest[0]:
                    oldest = age.order, rid, horizon
            self.tail_horizon = horizon if tail else self.tail_horizon
            if blocked or not held and (full or physical):
                continue
            host = host if host * p >= LOAD_BACK_THRESHOLD else 0
            matched = max(request.num_computed_tokens, (local + host) * p)
            prefill = max(0.0, model.prefill(request.num_prompt_tokens) - model.prefill(matched))
            service = max(0.05, prefill + model.transfer(host, p, "h2d"))
            gain = batching_gain(first, longest, self.remaining(request), model.t0) if forecasts else 0.0
            rank = inf if tail else (gain if forecasts and not held else 1.0) / service
            if rank > 0:
                candidates.append((rank, request, held, resident, gain, service))
        if oldest:
            witness = DrainWitness(oldest[1], frozenset(ledger.requests))
            self.tail_horizon = oldest[2]
        if witness:
            retired = witness.retire(ledger.requests.keys())
            survivors = ledger.requests.keys() - retired.blockers
            attached = sum(ledger.manager.v8_attached(rid) for rid in survivors)
            if oldest or retired != witness:
                released_pages = scheduler._v8_project_release(ledger, retired.blockers, frozenset())
                self.drain_room = min(capacity, free + len(released_pages) + attached)
            index.drain = witness = retired
            charge = attached + sum(ledger.outstanding[r] for r in survivors)
            room = self.drain_room - charge - self.tail_horizon - ledger.manager.watermark_blocks
            spare_slot = len(survivors) + ledger.external_slots + 1 < max_slots
        best = None
        for rank, request, held, resident, gain, service in sorted(candidates, key=itemgetter(0), reverse=True):
            rid = request.request_id
            if best and rank <= best[0]:
                break
            offer, reason = scheduler._v8_offer(request, ledger, limit, bypass=True)
            if offer is None:
                if reason == "native_prompt_limit":
                    scheduler.failed_decodes.add(rid)
                continue
            priority = held or witness is not None and rid == witness.child
            if witness and not priority and (not spare_slot or offer.demand + offer.repins > room):
                continue
            if scheduler._v8_fit(offer, resident, check_reclaim=False)[0] is not None:
                continue
            needed = max(0, offer.issue - offer.repins - unused)
            if not forecasts and needed and (tree.v8_transfers_pending() or scheduler.deferred_frees):
                continue
            key, dd = None, needed
            if forecasts and needed and not priority:
                released = sum(finite_release(tree, ledger, retiring, first)) if released is None else released
                dd = max(0, needed - released)
                key = snapshot, needed, dd, first, offer.repins, offer.host_pages
                if (cert := self.rejections.get(rid)) and cert[0] == key and gain <= cert[1]:
                    self.certificate_hits += 1
                    continue
                path = offer.protection.match[1]
                protected = bool(tree.host.by_id[path[-1].block_id].host_only) if path else False
                rank = (gain - self.quote(needed, dd, protected, snapshot, first, d_tau)) / service
            if rank > (best[0] if best else 0.0):
                best = rank, offer, held, needed, gain, dd, key
        if best is None or snapshot != self.snapshot():
            return False
        _, offer, held, needed, gain, dd, key = best
        loss = 0.0
        if needed:
            self.pressured = True
            started = perf_counter_ns()
            assert not self.winner_plans
            self.winner_plans, self.total_winner_plans = 1, self.total_winner_plans + 1
            plan = tree.plan_v8(needed, offer.protection)
            self.plan_ns.observe(perf_counter_ns() - started)
            if snapshot != self.snapshot():
                return False
            if key is not None:
                loss = inf if plan is None else self.exact_loss(plan, dd, d_tau)
                if loss >= gain:
                    self.rejections[offer.request.request_id] = key, loss
                    self.rejected += 1
                    return False
            if plan is None or tree.stage_v8(needed, offer.protection, plan=plan) != ():
                return False
        queue = scheduler.kv_holding_waiting if held else scheduler.waiting
        if scheduler._v8_try(selected, queue, offer.request, offer, ledger, batch, holding=held) is not None:
            return False
        self.pos += bool(forecasts and needed and gain > loss)
        if (trace := scheduler.policy_trace) is not None:
            trace.emit("v9_action", request=offer.request.request_id, delta_j=gain - loss, chunk=offer.tokens)
        return True
