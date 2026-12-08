# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Shadow radix for hybrid prefix coverage under native LRU."""

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import count, islice
from math import inf

from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec, SlidingWindowSpec


@dataclass(slots=True, eq=False)
class HybridRadixNode:
    parent: "HybridRadixNode | None" = None
    children: dict = field(default_factory=dict)
    key: bytes | None = None
    users: int = 0
    depth: int = 0
    full_ok: bool = False
    branch: bytes | None = None
    boundary: bool = False
    accessed: int = 0
    device_groups: dict = field(default_factory=lambda: defaultdict(dict))
    host_groups: dict = field(default_factory=lambda: defaultdict(dict))


@dataclass(slots=True)
class _NominationContext:
    full_hit: bool | None = None
    dependencies: dict[int, bool] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class HybridCut:
    hbm: int
    mixed: int
    full_hbm: int
    mixed_host_blocks: int

    @property
    def divergent(self):
        return self.mixed > self.hbm and self.full_hbm >= self.mixed


class HybridHiRadix:
    def __init__(self, specs, occupancy):
        self.root = HybridRadixNode(full_ok=True)
        self.pages = {}
        self._request_tails = {}
        self._clock = count(1)
        self.occupancy = occupancy
        self.block_size = specs[0].block_size
        self.full = tuple(g for g, spec in enumerate(specs) if isinstance(spec, FullAttentionSpec))
        self._full_groups = frozenset(self.full)
        self.swa = {
            g: max(1, cdiv(spec.sliding_window - 1, spec.block_size))
            for g, spec in enumerate(specs)
            if isinstance(spec, SlidingWindowSpec)
        }
        swa_by_window = defaultdict(list)
        for group, window in self.swa.items():
            swa_by_window[window].append(group)
        self._swa_by_window = tuple((window, tuple(groups)) for window, groups in swa_by_window.items())
        self._max_swa_window = max(self.swa.values(), default=0)
        self.mamba = tuple(g for g, spec in enumerate(specs) if isinstance(spec, MambaSpec))
        self.shadow_cut_mismatches = 0
        self.p0_garbage_nominations = 0
        self._nominated = set()
        self._nominations_by_scope = defaultdict(set)
        self._node_nominations = {}
        self.occupancy.on_alias_change = self._on_alias_change
        self.occupancy.on_adopt = self._on_adopt

    def _node(self, key):
        if (node := self.pages.get(key)) is None:
            node = self.pages[key] = HybridRadixNode(key=key)
        return node

    def _on_alias_change(self, slot, old):
        if len(slot.aliases) > 1 and slot.key in self._nominated:
            for page_key, group in slot.aliases | old:
                if (node := self.pages.get(page_key)) is not None:
                    self._discard_nominations(node, group, (slot.key,))
        soft = getattr(self.occupancy, "soft_bundles", False)
        tier = self.occupancy.tier_for(slot.key) if soft else slot.key.tier
        attribute = "device_groups" if tier == "hbm" else "host_groups"
        bid = slot.block.block_id if soft else slot.key.block_id
        for key, group in slot.aliases - old:
            node = self._node(key)
            replicas = getattr(node, attribute)[group]
            replicas[bid] = slot.key
            if group in self.full:
                self._sync_full_ok(node)
                if soft and tier == "hbm":
                    tokens = slot.block.block_hash_num_tokens or self.block_size
                    self.occupancy.depth_changed(slot.block, max(1, tokens // self.block_size))
            self._invalidate_publish(node, group)
            if not self.occupancy._reclaimable_slot(slot):
                self._clear_pinned_swa_ancestors(node)
        for key, group in old - slot.aliases:
            node = self.pages[key]
            groups = getattr(node, attribute)
            replicas = groups[group]
            replicas.pop(bid, None)
            if group in self.full:
                self._sync_full_ok(node)
            self._discard_nominations(node, group, (slot.key,))
            # A nomination can have depended on the disappearing replica.
            self._revalidate_node(node)
            if not replicas:
                del groups[group]
            self._prune(node)

    def _on_adopt(self, slot):
        if slot.key in self._nominated:
            for key, group in slot.aliases:
                self._discard_nominations(self.pages[key], group, (slot.key,))
        for page_key, group in slot.aliases:
            if (node := self.pages.get(page_key)) is None:
                continue
            # A pin can invalidate an equivalent replica on this node only
            # in the adopted group. Descendant pins are handled below.
            self._revalidate_node(node, (group,))
            self._clear_pinned_swa_ancestors(node)

    def _clear_pinned_swa_ancestors(self, node):
        if not (
            self._nominated
            and self.swa
            and node.parent is not None
            and node.parent.full_ok
            and any((node.branch, group) in self._nominations_by_scope for group in self.swa)
        ):
            return
        ancestor = node.parent
        for distance in range(1, self._max_swa_window):
            if ancestor is None or ancestor is self.root:
                break
            if (by_group := self._node_nominations.get(ancestor)) is not None:
                for group, keys in tuple(by_group.items()):
                    if self.swa.get(group, 0) > distance:
                        stale = {key for key in keys if not self._has_equivalent(ancestor, group, key)}
                        if stale:
                            self._discard_nominations(ancestor, group, stale)
            ancestor = ancestor.parent

    def _discard_nominations(self, node, group, keys):
        groups = self._node_nominations.get(node)
        if groups is None or group not in groups:
            return
        nominations = groups[group]
        removed = nominations.intersection(keys)
        nominations.difference_update(removed)
        self._nominated.difference_update(removed)
        scope = (node.branch, group)
        scoped = self._nominations_by_scope[scope]
        scoped.difference_update(removed)
        if not scoped:
            del self._nominations_by_scope[scope]
        if not nominations:
            del groups[group]
            if not groups:
                del self._node_nominations[node]

    def _has_full(self, node) -> bool:
        return all(self._has(node, group, True) for group in self.full)

    def _sync_full_ok(self, node):
        want = node.parent is not None and node.parent.full_ok and self._has_full(node)
        if want == node.full_ok:
            return
        node.full_ok = want
        frontier = [node]
        while frontier:
            for child in frontier.pop().children.values():
                if child.full_ok != want and (not want or self._has_full(child)):
                    child.full_ok = want
                    frontier.append(child)

    def _revalidate_node(self, node, group_ids=None):
        if (groups := self._node_nominations.get(node)) is None:
            return
        context = _NominationContext()
        for group, keys in tuple(groups.items()):
            if group_ids is None or group in group_ids:
                stale = {key for key in keys if not self._nomination_eligible(node, group, key, context)}
                if stale:
                    self._discard_nominations(node, group, stale)

    def _revalidate_swa_ancestors(self, node, distance):
        ancestor = node.parent
        for _ in range(distance):
            if ancestor is None or ancestor is self.root:
                break
            self._revalidate_node(ancestor, self.swa)
            ancestor = ancestor.parent

    def _revalidate_full_descendants(self, node):
        frontier = list(node.children.values())
        while frontier:
            child = frontier.pop()
            if child.full_ok:
                self._revalidate_node(child)
                frontier.extend(child.children.values())

    def _invalidate_publish(self, node, group, *, attached=False):
        self._revalidate_node(node)
        if group in self.full:
            if not self._nominated or not node.full_ok:
                return
            replicas = len(node.device_groups.get(group, ())) + len(node.host_groups.get(group, ()))
            if not attached and replicas != 1:
                return
            if self.swa and any((node.branch, g) in self._nominations_by_scope for g in self.swa):
                self._revalidate_swa_ancestors(node, self._max_swa_window - 1)
            if any((node.branch, g) in self._nominations_by_scope for g in (*self.full, *self.swa, *self.mamba)):
                self._revalidate_full_descendants(node)
            return
        if group not in self.swa or not any(
            (node.branch, g) in self._nominations_by_scope for g in (*self.swa, *self.full)
        ):
            return
        distance = self._max_swa_window - 1
        self._revalidate_swa_ancestors(node, distance)
        frontier = list(node.children.values())
        for _ in range(distance):
            if not frontier:
                break
            for descendant in frontier:
                self._revalidate_node(descendant, (*self.swa, *self.full))
            frontier = [child for descendant in frontier for child in descendant.children.values()]

    def _prune(self, node):
        while node is not self.root and not (node.children or node.users or node.device_groups or node.host_groups):
            self.pages.pop(node.key)
            parent = node.parent
            if parent is None:
                break
            del parent.children[node.key]
            node = parent

    def track_request(self, request_id, hashes):
        previous = self._request_tails.get(request_id)
        if previous is not None and hashes and previous.key == hashes[-1]:
            return
        if hashes:
            nodes = self.extend_path(
                hashes,
                previous.depth
                if previous is not None and len(hashes) >= previous.depth and hashes[previous.depth - 1] == previous.key
                else 0,
            )
            tail = nodes[-1] if nodes else self.pages[hashes[-1]]
            tail.users += 1
            self._request_tails[request_id] = tail
        else:
            self._request_tails.pop(request_id, None)
        if previous is not None:
            previous.users -= 1
            self._prune(previous)

    def forget_request(self, request_id):
        if (tail := self._request_tails.pop(request_id, None)) is not None:
            tail.users -= 1
            self._prune(tail)

    def register_path(self, hashes):
        return self.extend_path(hashes, 0)

    def extend_path(self, hashes, start):
        parent = self.pages.get(hashes[start - 1]) if start else self.root
        if parent is None or (parent is not self.root and parent.parent is None):
            parent, start = self.root, 0
        nodes = []
        for key in hashes[start:]:
            node = self._node(key)
            if node.parent is None:
                if parent.children and parent is not self.root and not parent.boundary:
                    self._split_edge(parent)
                parent.children[key] = node
                node.depth = parent.depth + 1
                node.branch = node.key if parent is self.root else parent.branch
                node.parent = parent
                self._sync_full_ok(node)
                self._revalidate_node(parent)
                for group in node.device_groups.keys() | node.host_groups.keys():
                    self._invalidate_publish(node, group, attached=True)
            elif node.parent is not parent:
                raise ValueError("Hybrid KV hash has incompatible parents")
            nodes.append(node)
            parent = node
        return nodes

    def _split_edge(self, node):
        accessed = next(self._clock)
        suffix = node
        while not suffix.boundary and len(suffix.children) == 1:
            suffix = next(iter(suffix.children.values()))
            suffix.accessed = accessed
        node.boundary = True
        node.accessed = next(self._clock)

    def _touch(self, nodes, length):
        accessed = next(self._clock)
        for node in nodes[:length]:
            if node.parent.boundary:
                accessed = next(self._clock)
            node.accessed = accessed
        end = nodes[length - 1]
        if end.children and not end.boundary:
            self._split_edge(end)

    def _has(self, node, group, mixed, exclude=None):
        slots = self.occupancy.slots
        valid = getattr(self.occupancy, "valid_replica", None)
        if replicas := node.device_groups.get(group):
            for key in replicas.values():
                if key != exclude and key in slots and (valid is None or valid(key, node.key, group)):
                    return True
        if mixed and (replicas := node.host_groups.get(group)):
            for key in replicas.values():
                if key != exclude and key in slots and (valid is None or valid(key, node.key, group)):
                    return True
        return False

    def _full_length(self, nodes, mixed):
        groups = self._full_groups
        for i, node in enumerate(nodes):
            if not self._has_lookup_groups(node, groups, mixed):
                return i
        return len(nodes)

    def _has_lookup_groups(self, node, groups, mixed):
        # Lookup runs after alias updates, when each group entry has a live replica.
        device = node.device_groups.keys()
        if groups <= device:
            return True
        if not mixed or not node.host_groups:
            return False
        if not getattr(self.occupancy, "soft_bundles", False):
            return groups <= device | node.host_groups.keys()
        missing = groups - device
        return missing <= node.host_groups.keys() and all(self._has(node, group, True) for group in missing)

    def _cut(self, nodes, full, mixed):
        if self.mamba:
            for i in range(full - 1, -1, -1):
                if all(self._has(nodes[i], g, mixed) for g in self.mamba):
                    return i + 1
            return 0
        # Equal-sized groups share a single right-to-left run. For unequal
        # windows, converge independently at the progressively shorter cut.
        while full:
            cut = full
            for window, groups in self._swa_by_window:
                wanted = frozenset(groups)
                run = 0
                for i in range(cut - 1, -1, -1):
                    run = run + 1 if self._has_lookup_groups(nodes[i], wanted, mixed) else 0
                    if run >= window:
                        cut = i + run
                        break
                else:
                    cut = run
            if cut == full:
                break
            full = cut
        return full

    def lookup(self, hashes, max_tokens, *, touch=False, nominate=False):
        limit = min(len(hashes), max(0, max_tokens) // self.block_size)
        if touch or nominate:
            for i in range(limit - 1, -1, -1):
                if hashes[i] in self.pages:
                    nodes = self.register_path(hashes[: i + 1])
                    break
            else:
                return HybridCut(0, 0, 0, 0)
        else:
            nodes = []
            for key in islice(hashes, limit):
                if (node := self.pages.get(key)) is None:
                    break
                nodes.append(node)
            if not nodes:
                return HybridCut(0, 0, 0, 0)
        full_hbm = self._full_length(nodes, False)
        full_mixed = full_hbm if full_hbm == len(nodes) else self._full_length(nodes, True)
        hbm = self._cut(nodes, full_hbm, False)
        mixed = hbm if hbm == full_mixed else self._cut(nodes, full_mixed, True)
        host = 0
        if mixed > hbm:
            for g in (*self.full, *self.swa, *self.mamba):
                start = mixed - 1 if g in self.mamba else max(0, mixed - self.swa.get(g, mixed))
                host += sum(not self._has(nodes[i], g, False) for i in range(max(0, start), mixed))
        if touch and hbm:
            self._touch(nodes, hbm)
        if nominate:
            self._nominate_suffix(nodes, mixed, full_mixed)
        if touch or nominate:
            self._prune(nodes[-1])
        return HybridCut(hbm * self.block_size, mixed * self.block_size, full_hbm * self.block_size, host)

    def compare_native(self, request, coordinator):
        _, native, _ = coordinator.find_longest_cache_hit(request.block_hashes, request.num_tokens - 1)
        return self.observe_native(request, native)

    def observe_native(self, request, native_tokens):
        cut = self.lookup(request.block_hashes, request.num_tokens - 1, touch=True, nominate=True)
        self.shadow_cut_mismatches += cut.hbm != native_tokens
        return cut

    def _nominate_suffix(self, nodes, mixed, full):
        if mixed >= full:
            return
        forks = {i for i in range(mixed, full) if len(nodes[i].children) > int(i + 1 < full)} if self.swa else set()
        spine_runs = []
        if forks:
            runs = (0,) * len(self._swa_by_window)
            for i in range(full):
                runs = self._advance_swa_runs(nodes[i], runs)
                spine_runs.append(runs)

        nearest_hit_depth = inf
        for i in range(full - 1, mixed - 1, -1):
            node = nodes[i]
            if i in forks:
                spine_next = nodes[i + 1] if i + 1 < full else None
                fork_hit = self._offspine_hit_depth(node, spine_next, spine_runs[i], i + self._max_swa_window)
                nearest_hit_depth = min(nearest_hit_depth, fork_hit)
            context = _NominationContext(full_hit=False)
            for groups in (node.device_groups, node.host_groups):
                for group, replicas in groups.items():
                    if group in self.swa:
                        window = self.swa[group]
                        context.dependencies[window] = nearest_hit_depth <= i + window
                    for key in replicas.values():
                        self.nominate(node, group, key, context)
            if self.swa and self._has_pinned_slot(node):
                nearest_hit_depth = min(nearest_hit_depth, i + 1)

    def nominate(self, node, group, key, context=None):
        if key in self._nominated or not self._nomination_eligible(node, group, key, context):
            return False
        self._nominated.add(key)
        self._nominations_by_scope[node.branch, group].add(key)
        self._node_nominations.setdefault(node, {}).setdefault(group, set()).add(key)
        self.p0_garbage_nominations += 1
        return True

    def _nomination_eligible(self, node, group, key, context=None) -> bool:
        slot = self.occupancy.slots.get(key)
        if (
            slot is None
            or not self.occupancy._reclaimable_slot(slot)
            or len(slot.aliases) != 1
            or self.occupancy.has_reuse_watcher(key)
            or node.parent is None
        ):
            return False
        if self._has_equivalent(node, group, key):
            return True
        if group in self.full and node.children:
            return False
        if not node.full_ok:
            return True
        if context is None:
            context = _NominationContext()
        if group in self.full:
            if context.full_hit is None:
                context.full_hit = (
                    all(self._has(node, g, True) for g in self.mamba)
                    if self.mamba
                    else self._has_swa_window(node.depth, self._swa_runs_at(node))
                )
            return not context.full_hit
        if group in self.mamba:
            return False
        window = self.swa[group]
        if window not in context.dependencies:
            context.dependencies[window] = self._window_dependency(node, window)
        return not context.dependencies[window]

    def _has_equivalent(self, node, group, key):
        # A ready alternate on the same tier leaves both coverage modes intact.
        tier = key.tier if not getattr(self.occupancy, "soft_bundles", False) else self.occupancy.tier_for(key)
        groups = node.device_groups if tier == "hbm" else node.host_groups
        replicas = groups.get(group)
        return (
            replicas is not None
            and len(replicas) > 1
            and any(
                other != key
                and other not in self._nominated
                and (alternate := self.occupancy.slots.get(other)) is not None
                and self.occupancy._reclaimable_slot(alternate)
                for other in replicas.values()
            )
        )

    def _has_pinned_slot(self, node):
        slots = self.occupancy.slots
        reclaimable = self.occupancy._reclaimable_slot
        return any(
            (slot := slots.get(key)) is not None and not reclaimable(slot)
            for groups in (node.device_groups, node.host_groups)
            for replicas in groups.values()
            for key in replicas.values()
        )

    def _swa_runs_at(self, node):
        runs = []
        for size, groups in self._swa_by_window:
            run = 0
            ancestor = node
            while run < min(size, node.depth) and all(self._has(ancestor, group, True) for group in groups):
                run += 1
                ancestor = ancestor.parent
            runs.append(run)
        return runs

    def _advance_swa_runs(self, node, runs):
        return tuple(
            min(size, run + 1) if all(self._has(node, group, True) for group in groups) else 0
            for run, (size, groups) in zip(runs, self._swa_by_window, strict=True)
        )

    def _has_swa_window(self, depth, runs):
        return all(run >= min(depth, size) for run, (size, _) in zip(runs, self._swa_by_window, strict=True))

    def _window_dependency(self, node, window):
        runs = self._swa_runs_at(node)
        return (
            self._has_swa_window(node.depth, runs)
            or self._offspine_hit_depth(node, None, runs, node.depth + window - 1) != inf
        )

    def _offspine_hit_depth(self, node, spine_next, base_runs, max_limit):
        best = max_limit + 1
        frontier = [(child, base_runs) for child in node.children.values() if child is not spine_next]
        while frontier:
            child, runs = frontier.pop()
            if child.depth >= best:
                continue
            if self._has_pinned_slot(child):
                best = child.depth
            elif self._has_full(child):
                child_runs = self._advance_swa_runs(child, runs)
                if self._has_swa_window(child.depth, child_runs):
                    best = child.depth
                elif child.depth + 1 < best:
                    frontier.extend((descendant, child_runs) for descendant in child.children.values())
        return best if best <= max_limit else inf
