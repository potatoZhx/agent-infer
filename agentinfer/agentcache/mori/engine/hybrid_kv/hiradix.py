# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Shadow radix for hybrid prefix coverage under native LRU."""

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import count

from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec, SlidingWindowSpec


@dataclass(slots=True, eq=False)
class HybridRadixNode:
    parent: "HybridRadixNode | None" = None
    children: dict = field(default_factory=dict)
    key: bytes | None = None
    users: int = 0
    depth: int = 0
    branch: bytes | None = None
    boundary: bool = False
    accessed: int = 0
    device_groups: dict = field(default_factory=lambda: defaultdict(dict))
    host_groups: dict = field(default_factory=lambda: defaultdict(dict))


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
        self.root = HybridRadixNode()
        self.pages = {}
        self._request_tails = {}
        self._clock = count(1)
        self.occupancy = occupancy
        self.block_size = specs[0].block_size
        self.full = tuple(g for g, spec in enumerate(specs) if isinstance(spec, FullAttentionSpec))
        self.swa = {
            g: cdiv(spec.sliding_window - 1, spec.block_size)
            for g, spec in enumerate(specs)
            if isinstance(spec, SlidingWindowSpec)
        }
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
        attribute = "device_groups" if slot.key.tier == "hbm" else "host_groups"
        for key, group in slot.aliases - old:
            node = self._node(key)
            replicas = getattr(node, attribute)[group]
            replicas[slot.key.block_id] = slot.key
            self._invalidate_publish(node, group)
        for key, group in old - slot.aliases:
            node = self.pages[key]
            groups = getattr(node, attribute)
            replicas = groups[group]
            replicas.pop(slot.key.block_id, None)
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
        if self._nominated and self.swa:
            distance = max(self.swa.values()) - 1
            for page_key, _ in slot.aliases:
                if (node := self.pages.get(page_key)) is not None and any(
                    (node.branch, group) in self._nominations_by_scope for group in self.swa
                ):
                    self._revalidate_swa_ancestors(node, distance)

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

    def _revalidate_node(self, node, group_ids=None):
        for group, keys in tuple(self._node_nominations.get(node, {}).items()):
            if group_ids is None or group in group_ids:
                stale = {key for key in keys if not self._nomination_eligible(node, group, key)}
                if stale:
                    self._discard_nominations(node, group, stale)

    def _revalidate_swa_ancestors(self, node, distance):
        ancestor = node.parent
        for _ in range(distance):
            if ancestor is None:
                break
            self._revalidate_node(ancestor, self.swa)
            ancestor = ancestor.parent

    def _invalidate_publish(self, node, group, *, attached=False):
        self._revalidate_node(node)
        if group in self.full:
            if not self._nominated or not all(self._has(node, g, True) for g in self.full):
                return
            replicas = len(node.device_groups.get(group, ())) + len(node.host_groups.get(group, ()))
            if not attached and replicas != 1:
                return
            if self.swa and any((node.branch, g) in self._nominations_by_scope for g in self.swa):
                self._revalidate_swa_ancestors(node, max(self.swa.values()) - 1)
            if any((node.branch, g) in self._nominations_by_scope for g in (*self.full, *self.swa, *self.mamba)):
                frontier = list(node.children.values())
                while frontier:
                    descendant = frontier.pop()
                    if all(self._has(descendant, g, True) for g in self.full):
                        self._revalidate_node(descendant)
                        frontier.extend(descendant.children.values())
            return
        if group not in self.swa or not any(
            (node.branch, g) in self._nominations_by_scope for g in (*self.swa, *self.full)
        ):
            return
        distance = max(self.swa.values()) - 1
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
                self._revalidate_node(parent)
                node.parent = parent
                node.depth = parent.depth + 1
                node.branch = node.key if parent is self.root else parent.branch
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

    def _replicas(self, node, group, mixed):
        yield from node.device_groups.get(group, {}).values()
        if mixed:
            yield from node.host_groups.get(group, {}).values()

    def _has(self, node, group, mixed, exclude=None):
        return any(key != exclude for key in self._replicas(node, group, mixed) if key in self.occupancy.slots)

    def _full_length(self, nodes, mixed):
        for i, node in enumerate(nodes):
            if not all(self._has(node, g, mixed) for g in self.full):
                return i
        return len(nodes)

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
            by_window = defaultdict(list)
            for group, window in self.swa.items():
                by_window[window].append(group)
            for window, groups in by_window.items():
                run = 0
                for i in range(cut - 1, -1, -1):
                    run = run + 1 if all(self._has(nodes[i], g, mixed) for g in groups) else 0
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
        nodes = self.register_path(hashes[: max(0, max_tokens) // self.block_size])
        full_hbm = self._full_length(nodes, False)
        full_mixed = self._full_length(nodes, True)
        hbm = self._cut(nodes, full_hbm, False)
        mixed = self._cut(nodes, full_mixed, True)
        host = 0
        for g in (*self.full, *self.swa, *self.mamba):
            start = mixed - 1 if g in self.mamba else max(0, mixed - self.swa.get(g, mixed))
            host += sum(not self._has(nodes[i], g, False) for i in range(max(0, start), mixed))
        if touch and hbm:
            self._touch(nodes, hbm)
        if nominate:
            for node in reversed(nodes[mixed:full_mixed]):
                for groups in (node.device_groups, node.host_groups):
                    for group, replicas in groups.items():
                        for key in replicas.values():
                            self.nominate(node, group, key)
        if nodes:
            self._prune(nodes[-1])
        return HybridCut(hbm * self.block_size, mixed * self.block_size, full_hbm * self.block_size, host)

    def compare_native(self, request, coordinator):
        _, native, _ = coordinator.find_longest_cache_hit(request.block_hashes, request.num_tokens - 1)
        return self.observe_native(request, native)

    def observe_native(self, request, native_tokens):
        cut = self.lookup(request.block_hashes, request.num_tokens - 1, touch=True, nominate=True)
        self.shadow_cut_mismatches += cut.hbm != native_tokens
        return cut

    def nominate(self, node, group, key):
        if key in self._nominated or not self._nomination_eligible(node, group, key):
            return False
        self._nominated.add(key)
        self._nominations_by_scope[node.branch, group].add(key)
        self._node_nominations.setdefault(node, {}).setdefault(group, set()).add(key)
        self.p0_garbage_nominations += 1
        return True

    def _nomination_eligible(self, node, group, key) -> bool:
        slot = self.occupancy.slots.get(key)
        if (
            slot is None
            or slot.ref_cnt
            or slot.owner_programs
            or slot.dma_pins
            or slot.cow_pending
            or slot.protected
            or len(slot.aliases) != 1
            or self.occupancy.has_reuse_watcher(key)
            or node.parent is None
        ):
            return False
        # A ready alternate on the same tier leaves both coverage modes intact.
        same_tier = node.device_groups if key.tier == "hbm" else node.host_groups
        equivalent = any(
            other != key
            and other not in self._nominated
            and (alternate := self.occupancy.slots.get(other)) is not None
            and not (alternate.dma_pins or alternate.cow_pending or alternate.protected)
            for other in same_tier.get(group, {}).values()
        )
        if not equivalent:
            if group in self.full and node.children:
                return False
            path = [node]
            while path[-1].parent not in (None, self.root):
                path.append(path[-1].parent)
            path.reverse()
            if path[0].parent is not self.root:
                return False
            if group in self.full:
                # Stop at any retained child or mixed-tier endpoint. An
                # unknown descendant dependency never qualifies for priority 0.
                if self._full_length(path, True) == len(path) and self._cut(path, len(path), True) == len(path):
                    return False
            elif self._full_length(path, True) == len(path):
                # Reachable Mamba state and any SWA scope that still has
                # a valid or pinned descendant remain in the normal LRU.
                if group in self.mamba or self._window_dependency(path, self.swa[group]):
                    return False
        return True

    def _window_dependency(self, path, window):
        limit = len(path) + max(0, window - 1)
        frontier = [path]
        while frontier:
            chain = frontier.pop()
            if all(self._has(node, group, True) for group, size in self.swa.items() for node in chain[-size:]):
                return True
            if len(chain) >= limit:
                continue
            for child in chain[-1].children.values():
                groups = (*child.device_groups.values(), *child.host_groups.values())
                if any(
                    (slot := self.occupancy.slots.get(key)) is not None
                    and (slot.ref_cnt or slot.owner_programs or slot.protected or slot.dma_pins or slot.cow_pending)
                    for replicas in groups
                    for key in replicas.values()
                ):
                    return True
                if all(self._has(child, group, True) for group in self.full):
                    frontier.append([*chain, child])
        return False
