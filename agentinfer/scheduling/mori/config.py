# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project
"""Configuration for ThunderAgent MORI Program scheduling."""

import math
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class MoriHybridKVLayout:
    """Resolved KV groups sharing one physical block pool per tier."""

    block_size: int
    full_groups: int
    swa_window_blocks: tuple[int, ...]
    mamba_active_blocks: tuple[int, ...]
    buffer_blocks: int = 1
    swa_steady_blocks: tuple[int, ...] = ()
    swa_hit_blocks: tuple[int, ...] = ()

    def sequence_blocks(self, tokens: int) -> int:
        return (max(tokens, 0) + self.block_size - 1) // self.block_size

    def full_blocks_for_tokens(self, tokens: int) -> int:
        return self.full_groups * self.sequence_blocks(tokens)

    def hbm_working_set_blocks(self, prompt_tokens: int, decode_horizon: int = 1, *, steady_swa: bool = False) -> int:
        pages = self.sequence_blocks(prompt_tokens + decode_horizon)
        swa_bounds = self.swa_steady_blocks if steady_swa and self.swa_steady_blocks else self.swa_window_blocks
        return pages * self.full_groups + sum(min(pages, bound) for bound in (*swa_bounds, *self.mamba_active_blocks))

    def hbm_hit_bundle_blocks(self, materialized_tokens: int) -> int:
        pages = max(0, materialized_tokens) // self.block_size
        swa = self.swa_hit_blocks or self.swa_steady_blocks or self.swa_window_blocks
        return (
            self.full_groups * pages
            + sum(min(pages, bound) for bound in swa)
            + (len(self.mamba_active_blocks) if pages else 0)
        )

    def dram_resident_blocks(self, prompt_tokens: int, decode_horizon: int = 0) -> int:
        # The CPU LRU can retain historical window pages and aligned state
        # checkpoints after they have rotated out of a live GPU block table.
        groups = self.full_groups + len(self.swa_window_blocks) + len(self.mamba_active_blocks)
        return self.sequence_blocks(prompt_tokens + decode_horizon) * groups

    def shared_prefix_blocks(self, prefix_tokens: int) -> int:
        # A common prefix length alone proves neither overlapping SWA windows
        # nor a shared Mamba state at the active sequence boundary.
        return max(prefix_tokens, 0) // self.block_size * self.full_groups


@dataclass(frozen=True)
class MoriConfig:
    interval_seconds: float = 5.0
    policy: Literal["mori", "safe"] = "mori"
    aging_threshold_s: float | None = None
    kv_layout: MoriHybridKVLayout | None = None

    hybrid_admission: Literal["shadow", "physical", "fair"] | None = None
    hybrid_bypass_quota: int = 8

    @property
    def relief_enabled(self) -> bool:
        return self.policy == "safe"

    def __post_init__(self) -> None:
        if self.policy not in ("safe", "mori"):
            raise ValueError("agentcache.mori.policy must be 'safe' or 'mori'")
        if self.relief_enabled and type(self.interval_seconds) not in (int, float):
            raise ValueError("agentcache.mori.interval_seconds must be numeric")
        if self.hybrid_admission not in (None, "shadow", "physical", "fair"):
            raise ValueError("agentcache.mori.hybrid_admission must be shadow, physical, or fair")
        if type(self.hybrid_bypass_quota) is not int or self.hybrid_bypass_quota < 1:
            raise ValueError("agentcache.mori.hybrid_bypass_quota must be a positive integer")
        age = self.aging_threshold_s
        if (self.kv_layout is not None or self.hybrid_admission is not None) and age is not None:
            raise ValueError("Hybrid MORI requires aging_threshold_s=None")
        if age is not None and not self.relief_enabled:
            raise ValueError("agentcache.mori.aging_threshold_s requires policy='safe'")
        if not math.isfinite(self.interval_seconds) or self.interval_seconds <= 0:
            raise ValueError("MORI schedule interval must be finite and positive")
        if age is not None and (type(age) not in (int, float) or not math.isfinite(age) or age < 0):
            raise ValueError("agentcache.mori.aging_threshold_s must be null or finite and non-negative")


def parse_mori_program_config(options: object) -> MoriConfig:
    """Validate Program policy options and apply the serving profile defaults."""
    if not isinstance(options, dict):
        raise ValueError("agentcache.mori must be a JSON object")
    if unknown := options.keys() - {
        "interval_seconds",
        "policy",
        "aging_threshold_s",
        "hybrid_admission",
        "hybrid_bypass_quota",
    }:
        raise ValueError(f"Unknown MORI Program settings: {sorted(unknown)}")
    policy = options.get("policy", "safe")
    interval = options.get("interval_seconds", MoriConfig().interval_seconds)
    if type(interval) not in (float, int):
        raise ValueError("agentcache.mori.interval_seconds must be numeric")
    try:
        return MoriConfig(
            float(interval),
            policy,
            options.get("aging_threshold_s"),
            hybrid_admission=options.get("hybrid_admission"),
            hybrid_bypass_quota=options.get("hybrid_bypass_quota", 8),
        )
    except OverflowError as exc:
        raise ValueError("MORI scheduling settings must be finite") from exc
