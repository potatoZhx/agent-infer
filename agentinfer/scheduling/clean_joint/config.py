# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AgentInfer project

from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class CleanJointConfig:
    interval_seconds: ClassVar[float] = 0.25
    large_fraction: float = 0.38
    direct_fit_wait_s: float = 60.0
    swap_wait_s: float = 280.0
