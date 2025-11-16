# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Data models for the Bird Bench Env Environment.

The bird_bench_env environment is a simple test environment that echoes back messages.
"""

from dataclasses import dataclass

from openenv_core.env_server.types import Action, Observation
from typing import Optional

@dataclass(kw_only=True)
class BirdBenchAction(Action):
    """Action for the Bird Bench Env environment - just a message to echo."""

    question: Optional[str]
    db_id: str
    generated_sql: str
    gold_sql: str


@dataclass(kw_only=True)
class BirdBenchObservation(Observation):
    """Observation from the Bird Bench Env environment - the echoed message."""

    generated_executed: bool
    gold_executed: bool

    #Results
    results_match: bool = False