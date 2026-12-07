# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

from dataclasses import dataclass, field
from typing import ClassVar


@dataclass(frozen=True)
class CleanJointConfig:
    interval_seconds: ClassVar[float] = 0.25
    large_fraction: float = 0.38
    direct_fit_wait_s: float = 60.0
    swap_wait_s: float = 280.0
    version: str = field(default="v6", kw_only=True)

    def __post_init__(self) -> None:
        if type(self.version) is not str or self.version not in ("v6", "v8"):
            raise ValueError("agentcache.clean_joint.version must be v6 or v8")

    @classmethod
    def from_options(cls, options: object) -> "CleanJointConfig":
        if not isinstance(options, dict) or options.keys() - {"version"}:
            raise ValueError("agentcache.clean_joint accepts only version in a JSON object")
        return cls(**options)
