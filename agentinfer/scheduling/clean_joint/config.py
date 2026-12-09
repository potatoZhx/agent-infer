# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

from dataclasses import dataclass, field
from typing import ClassVar


@dataclass(frozen=True)
class CleanJointConfig:
    interval_seconds: ClassVar[float] = 0.25
    large_fraction: float | None = None
    direct_fit_wait_s: float | None = None
    swap_wait_s: float | None = None
    version: str = field(default="v6", kw_only=True)

    def __post_init__(self) -> None:
        if type(self.version) is not str or self.version not in ("v6", "v8", "v9"):
            raise ValueError("agentcache.clean_joint.version must be v6, v8 or v9")
        defaults = (0.0, 65.0, 80.0) if self.version == "v8" else (0.38, 60.0, 20.0 if self.version == "v9" else 280.0)
        for name, default in zip(("large_fraction", "direct_fit_wait_s", "swap_wait_s"), defaults, strict=True):
            if getattr(self, name) is None:
                object.__setattr__(self, name, default)

    @classmethod
    def from_options(cls, options: object) -> "CleanJointConfig":
        if not isinstance(options, dict) or options.keys() - {"version"}:
            raise ValueError("agentcache.clean_joint accepts only version in a JSON object")
        return cls(**options)
