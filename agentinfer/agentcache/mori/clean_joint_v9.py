# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

"""CleanJoint R6 native admission, bucket quotes, and winner validation."""

from dataclasses import replace
from itertools import chain
from math import expm1, inf
from time import perf_counter_ns, thread_time_ns

from agentinfer.agentcache.mori.hiradix import V8_RECLAIM_BATCH_PAGES
from agentinfer.agentcache.mori.programs import request_program
from agentinfer.scheduling.clean_joint.v8 import WAITING_SCORE_AGE_S, DrainWitness
from agentinfer.scheduling.clean_joint.v9 import Latency, PhysicalSeconds, ema


class NativeV9:
    def __init__(self, tree, index):
        self.tree, self.index, self.state = tree, index, index.factors.global_factors
        self.physical = self.state.physical = PhysicalSeconds()
        self.state.page_size, self.output_estimate, self.h_hbm, self.h_as = tree.page_size, 128.0, 10.0, 120.0
        self.prices, self.forward_steps, self.planned_requests = {}, {}, []
        self.last_forward, self.previous_forward = None, False
        self.sched_cpu_ns, self.native_quote_ns, self.inline_dma_ns = Latency(), Latency(), Latency()
        self.pressured_sched_cpu_ns, self.plan_ns = Latency(), Latency()
        self.step_started = self.quote_elapsed = self.inline_dma_elapsed = self.inline_dma_cpu = self.pos = 0
        self.price_epoch = self.price_order_key = self.no_admit = None
        self.drain_room = self.tail_horizon = self.rejected = self.winner_plans = 0
        self.max_winner_plans = self.loser_plans = self.total_winner_plans = 0

    def invalidate_prices(self):
        self.prices.clear()
        self.index.price_changes.clear()
        self.price_epoch = self.price_order_key = self.no_admit = None

    def start_step(self, started, now):
        self.step_started = started
        self.quote_elapsed = self.inline_dma_elapsed = self.inline_dma_cpu = self.winner_plans = 0
        self.planned_requests.clear()
        epoch = int(now) // 4
        if epoch != self.price_epoch and self.price_order_key is not None:
            restored, reclaimable = self.state.restored.keys(), self.index.reclaimable
            for bucket, price in self.prices.copy().items():
                if bucket in reclaimable and (price[0] == 2 or not restored.isdisjoint(bucket.owners)):
                    self.prices.pop(bucket, None)
                    self.index.price_changes[bucket] = None
        self.price_epoch = epoch

    def finish_step(self):
        cpu = max(0, thread_time_ns() - self.step_started - self.inline_dma_cpu)
        self.sched_cpu_ns.observe(cpu)
        self.native_quote_ns.observe(self.quote_elapsed)
        self.inline_dma_ns.observe(self.inline_dma_elapsed)
        if self.planned_requests:
            self.loser_plans += self.winner_plans - self.planned_requests.count(self.planned_requests[-1])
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
        self.physical.new_pages += (added := request.num_prompt_tokens // self.tree.page_size - reused)
        self.physical.context_pages += added

    def note_completion(self, ref, request):
        depth, out = request.num_tokens // self.tree.page_size, request.num_output_tokens // self.tree.page_size
        self.physical.context_pages += out
        self.physical.new_pages += out
        self.output_estimate = ema(self.output_estimate, request.num_output_tokens)
        if ref is not None:
            self.state.prefixes[ref] = tuple(request.block_hashes[:depth])

    def report(self, _page_bytes):
        stat = ("plan_ns", "sched_cpu_ns", "inline_dma_ns", "pressured_sched_cpu_ns")
        res = {k: getattr(self, k) for k in ("loser_plans", "max_winner_plans", "pos")}
        res.update({k: getattr(self, k).summary() for k in stat}, quote_ns=self.native_quote_ns.summary())
        res["future_oracle_reads"], res["plan_rejections"] = self.state.future_oracle_reads, self.rejected
        res["winner_plans"], res["winner_plans_total"] = self.max_winner_plans, self.total_winner_plans
        res["turnover_horizon_s"] = {"hbm": self.h_hbm, "dram": self.h_as}
        res["calibration"] = {k: getattr(self.physical, k) for k in ("t0", "cb", "s_pf", "bw_h2d", "bw_d2h")}
        return res

    def tier_costs(self, bucket):
        if (cached := self.prices.get(bucket)) is not None:
            return cached
        state, p, model, now = self.state, self.tree.page_size, self.physical, self.index.now
        tier, live, rate, density, restored, tokens = int(bucket is None), 0, 0.0, 0.0, False, p
        for ref in bucket.owners if bucket is not None else ():
            if ref is not None and not self.tree.placement.has_program(ref):
                continue
            if (prog := self.index.factors.for_program(ref)) is None:
                tier = max(tier, 1)
                continue
            live += 1
            tier = max(tier, 3 if prog.acting_since is None else 2)
            tokens = max(tokens, prog.last_tokens, len(state.prefixes.get(ref, ())) * p)
            restored |= now - state.restored.get(ref, -inf) <= self.h_hbm
            if prog.acting_since is not None:
                age = max(0.0, now - prog.acting_since)
                hazard = prog.hazard if prog.turns_observed >= 2 else state.hazard
                r = hazard.rate(age, live_exposure_s=age if prog.open_tool_gap else 0.0)
                rate, density = max(rate, r), max(density, prog.maturity * r)
        tier = 4 if live > 1 else tier
        recompute = model.prefill(tokens) / max(1, tokens // p)
        load = model.transfer(1, p, "h2d")
        p_hbm = 1.0 if restored or tier >= 3 else -expm1(-rate * self.h_hbm)
        cb = p_hbm * min(load, recompute)
        ch = -expm1(-rate * 10.0) * max(0.0, recompute - load)
        cold = 0.0 if tier == 0 else recompute if tier == 1 else inf
        return self.prices.setdefault(bucket, (tier, density, cb, ch, cold))

    def retention(self, bucket, host, backed, ch_floor=0.0):
        tier, density, _, ch, _ = self.tier_costs(bucket)
        return tier, ch if host else density

    def quote(self, dn, *, protect_hot=True):
        started = thread_time_ns()
        loss = self._quote(dn, protect_hot) if dn > 0 else 0.0
        self.quote_elapsed += thread_time_ns() - started
        return loss

    def _quote(self, remaining, protect_hot):
        index = self.index
        if (remaining := remaining - index.released_ready) <= 0:
            return 0.0
        if self.price_order_key is None or index.price_changes:
            self.backed_order, self.host_order = index.quote_orders(self.price_order_key is None)
            self.price_order_key = self.price_epoch, self.state.revision
        scale, loss, stores = index.scale if protect_hot else 0, 0.0, 0
        for _, _, cb, b in self.backed_order:
            if (b.full if scale == 2 else scale == 1 and b.half) or not (supply := b.dev_backed + b.dev_unbacked):
                continue
            taken = min(remaining, supply)
            loss += taken * cb
            stores += max(0, taken - b.dev_backed)
            remaining -= taken
            if remaining <= 0:
                break
        else:
            return inf
        if stores:
            if self.tree.cache_controller is None:
                return inf
            loss += stores * self.physical.transfer(1, self.tree.page_size, "d2h")
            if (stores := stores - self.tree.host.free_uncached()) > 0:
                if self.host_order is None:
                    self.host_order = index.host_quote_order()
                for _, ch, b in self.host_order:
                    taken = min(stores, b.host_only)
                    loss, stores = loss + taken * ch, stores - taken
                    if not stores:
                        break
        return inf if stores > 0 else loss

    def exact_loss(self, plan):
        if plan is None:
            return inf
        tree, costs, nodes = self.tree, self.tier_costs, self.index.by_node
        write = self.physical.transfer(1, tree.page_size, "d2h")
        loss = sum(costs(nodes.get(tree.device.by_id[slot]))[4 if slot in plan.cold else 2] for slot in plan.discard)
        loss += sum(write + costs(nodes.get(tree.device.by_id[slot]))[2] for slot in plan.stores)
        return loss + sum(costs(nodes.get(tree.host.by_id[slot]))[3] for slot in plan.host_victims)

    def remaining(self, request):
        return max(1, min(request.max_tokens - request.num_output_tokens, int(self.output_estimate)))

    def admissions(self, scheduler, selected, waiting, holding, ledger, batch):
        tree, index, state, model = self.tree, self.index, self.state, self.physical
        limit = min(selected.remaining(scheduler._prefill_step_budget()), scheduler.max_prefill_tokens - batch.tokens)
        if limit <= 0 or tree.evictions_pending():
            return False
        pool, now, host_free = tree.device.pool, index.now, tree.host.free_uncached()
        capacity, free, unused = pool.num_gpu_blocks - 1, pool.get_num_free_blocks(), tree.device.free_uncached()
        hot = index.hot_count(free, unused, capacity)
        room = scheduler._v9_drain_room(ledger, index.drain, free) if index.drain is not None else inf
        room_at_check = free, unused, host_free, room, limit
        counts = len(waiting), len(holding), len(ledger.requests)
        miss = index.prefix_revision, state.revision, counts, index.drain, selected.defer_prefills
        if self.no_admit is not None and not tree.v8_transfers_pending():
            previous, old_slots, old_hot, old_room, wake_at = self.no_admit
            unchanged = miss == previous and now < wake_at and ledger.external_slots >= old_slots and hot >= old_hot
            if unchanged and all(current <= old for current, old in zip(room_at_check, old_room, strict=True)):
                return False
        self.no_admit = None
        ready, ready_holding = ([r for r in queue if scheduler._v8_ready(r)] for queue in (waiting, holding))
        ranked = scheduler._v8_order(ready, now)
        oldest = ranked[0] if ranked else None
        first = min((self.remaining(r) for r in scheduler.running), default=0)
        loras = {r.lora_request.lora_int_id for r in ledger.requests.values() if r.lora_request}
        max_loras = scheduler.lora_config.max_loras if scheduler.lora_config else inf
        admitted, best, wake_at, capped_limit = False, None, index.next_heat_expiry(), inf
        rej_pages, rej_gain = inf, 0.0
        for request in chain(ready_holding, ranked):
            rid, lora, held = request.request_id, request.lora_request, request.request_id in ledger.requests
            adapter, idle = lora.lora_int_id if lora else None, not ledger.requests
            too_many = not held and len(ledger.requests) + ledger.external_slots >= scheduler.max_num_active_reqs
            if too_many or adapter is not None and len(loras) >= max_loras and adapter not in loras:
                continue
            queued = state.queued[rid].queued_since
            swap_at = queued + index.config.swap_wait_s
            deadlines = (swap_at, queued + index.config.direct_fit_wait_s, queued + WAITING_SCORE_AGE_S)
            wake_at = min([wake_at, *(d for d in deadlines if d > now)])
            tail = index.drain is not None and index.drain.child == rid
            priority, aged = held or tail or idle, request is oldest and now >= swap_at
            resident = ledger.pages - ledger.outstanding.get(rid, 0)
            protected_hot = 0 if priority or aged else hot
            if (horizon := scheduler._v9_commitment_breach(request, ledger, free, resident, protected_hot)) is not None:
                if aged and index.drain is None and horizon <= capacity and not idle:
                    self.tail_horizon = horizon
                    room = scheduler._v9_drain_room(ledger, DrainWitness(rid, frozenset(ledger.requests)), free)
                continue
            offer, reason = scheduler._v8_offer(request, ledger, limit)
            if offer is None:
                if reason == "native_prompt_limit":
                    scheduler.failed_decodes.add(rid)
                elif reason == "scheduler_budget":
                    capped_limit = min(capped_limit, limit)
                continue
            blocked, _, _ = scheduler._v8_fit(offer, resident, check_reclaim=False)
            if blocked in ("physical_commitment", "reclaim_unavailable"):
                local = len(offer.protection.match[0])
                warm = local > 0 and 2 * local * tree.page_size >= request.num_tokens
                bypass = (
                    replace(offer, protection=replace(offer.protection, hbm_return=True, protect_hot=False))
                    if warm
                    else (scheduler._v8_offer(request, ledger, limit, bypass=True)[0] if priority or aged else None)
                )
                if bypass is not None and scheduler._v8_fit(bypass, resident, check_reclaim=False)[0] is None:
                    offer, blocked, priority = bypass, None, priority | warm
                if aged and index.drain is None and blocked and offer.horizon <= capacity and not idle:
                    self.tail_horizon = offer.horizon
                    room = scheduler._v9_drain_room(ledger, DrainWitness(rid, frozenset(ledger.requests)), free)
            if blocked and idle and offer.host_pages:
                cold, _ = scheduler._v8_offer(request, ledger, limit, bypass=True, cold=True)
                if cold is not None and scheduler._v8_fit(cold, resident, check_reclaim=False)[0] is None:
                    offer, blocked = cold, None
            if blocked or not priority and offer.demand + offer.repins > room:
                continue
            if offer.tokens == limit:
                capped_limit = min(capped_limit, limit)
            needed = max(0, offer.issue - offer.repins - unused)
            if needed and (idle or aged) and offer.protection.protect_hot:
                offer = replace(offer, protection=replace(offer.protection, protect_hot=False))
            economic = bool(first and not priority and not aged)
            if needed:
                if idle and (tree.v8_transfers_pending() or scheduler.deferred_frees) or economic and best is not None:
                    continue
                gain = 0.0
                if economic:
                    p, hp, guard, dram_warm = tree.page_size, offer.host_pages, offer.protection.protect_hot, False
                    gain = min(self.remaining(request), first) * model.t0
                    rem_tok = request.num_tokens - request.num_computed_tokens - hp * p
                    dram = host_free >= needed and not offer.protection.match[0] and 2 * hp * p >= request.num_tokens
                    if dram and offer.tokens >= rem_tok:
                        b_dma = model.transfer(needed, p, "d2h") + model.transfer(needed, p, "h2d")
                        wait_thr = max(4.0, b_dma)
                        if now - queued >= wait_thr:
                            gain, dram_warm = max(gain, b_dma + 1e-9), True
                        else:
                            wake_at = min(wake_at, queued + wait_thr)
                    if not dram_warm and needed >= rej_pages and gain <= rej_gain:
                        wake_at = min(wake_at, now + 4.0)
                        continue
                    loss = 0.0 if needed <= index.released_ready else inf
                    if loss == inf and gain > 0:
                        loss = self.quote(needed, protect_hot=guard)
                    if loss == inf or loss > 0 and loss >= gain:
                        if not dram_warm and guard and (needed <= rej_pages and gain >= rej_gain or rej_pages == inf):
                            rej_pages, rej_gain = needed, gain
                        wake_at = min(wake_at, now + 4.0)
                        continue
                if best is None or best[1] and not economic:
                    best = offer, economic, gain
                if tail or idle:
                    break
                continue
            if self._commit(scheduler, selected, ledger, batch, offer, held, False, 0.0, unused):
                admitted = True
                rej_pages, rej_gain = inf, 0.0
                limit -= offer.tokens
                unused, free = tree.device.free_uncached(), pool.get_num_free_blocks()
                room = scheduler._v9_drain_room(ledger, index.drain, free) if index.drain is not None else inf
                if adapter is not None:
                    loras.add(adapter)
                if limit <= 0 or tree.evictions_pending():
                    break
        if best is not None and not self.winner_plans and limit > 0 and not tree.evictions_pending():
            offer, economic, gain = best
            request, context, rid = offer.request, offer.protection, offer.request.request_id
            held, lora = rid in ledger.requests, request.lora_request
            if admitted:
                too_many = not held and len(ledger.requests) + ledger.external_slots >= scheduler.max_num_active_reqs
                if too_many or lora and len(loras) >= max_loras and lora.lora_int_id not in loras:
                    return True
                offer, _ = scheduler._v8_offer(request, ledger, limit, bypass=not context.protect_hot)
                if offer is None:
                    return True
                if context.hbm_return:
                    offer = replace(offer, protection=replace(offer.protection, hbm_return=True))
                if scheduler._v8_fit(offer, ledger.pages - ledger.outstanding.get(rid, 0), check_reclaim=False)[0]:
                    return True
            admitted = self._commit(scheduler, selected, ledger, batch, offer, held, economic, gain, unused) or admitted
            if not admitted:
                wake_at = min(wake_at, now + 4.0)
        if not admitted and not tree.v8_transfers_pending():
            self.no_admit = miss, ledger.external_slots, hot, (*room_at_check[:4], capped_limit), wake_at
        return admitted

    def record_plan(self, request):
        self.planned_requests.append(request)
        self.winner_plans += 1
        self.total_winner_plans += 1
        self.max_winner_plans = max(self.max_winner_plans, self.winner_plans)

    def _commit(self, scheduler, selected, ledger, batch, offer, held, economic, gain, unused):
        tree, request = self.tree, offer.request
        needed, loss = max(0, offer.issue - offer.repins - unused), 0.0
        if needed:
            started = perf_counter_ns()
            extra_batch = 0 if offer.protection.hbm_return or economic else max(0, V8_RECLAIM_BATCH_PAGES - needed)
            plan = tree.plan_v8(needed, offer.protection, extra_batch=extra_batch)
            self.plan_ns.observe(perf_counter_ns() - started)
            loss = self.exact_loss(plan) if economic else 0.0
            if economic and (loss == inf or loss > 0 and loss >= gain):
                self.rejected += 1
                return False
            if plan is None or tree.stage_v8(needed, offer.protection, plan=plan) != ():
                return False
        queue = scheduler.kv_holding_waiting if held else scheduler.waiting
        if scheduler._v8_try(selected, queue, request, offer, ledger, batch, holding=held) is not None:
            return False
        self.pos += bool(economic and gain > loss > 0)
        if (trace := scheduler.policy_trace) is not None:
            trace.emit("v9_action", request=request.request_id, delta_j=gain - loss, chunk=offer.tokens)
        return True
