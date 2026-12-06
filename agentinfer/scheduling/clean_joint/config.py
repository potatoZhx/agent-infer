# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class CleanJointConfig:
    interval_seconds: ClassVar[float] = 0.25
    large_fraction: float = 0.40
    large_wait_s: float = 120.0
    starvation_wait_s: float = 240.0
    cooldown_s: float = 45.0
