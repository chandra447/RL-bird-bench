# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Bird Bench Env Environment HTTP Client.

This module provides the client for connecting to a BIRD-SQL Environment server
over HTTP.
"""

from typing import Any, Dict

from openenv_core.client_types import StepResult
from openenv_core.env_server.types import State
from openenv_core.http_env_client import HTTPEnvClient

from .models import BirdBenchAction, BirdBenchObservation


class BirdBenchEnv(HTTPEnvClient[BirdBenchAction, BirdBenchObservation]):
    """
    HTTP client for the BIRD-SQL Environment.

    This client connects to a BirdBenchEnvironment HTTP server and provides
    methods to interact with it: reset(), step(), and state access.

    Example:
        >>> # Connect to a running server
        >>> client = BirdBenchEnv(base_url="http://localhost:8000")
        >>> result = client.reset()
        >>> print(result.observation.generated_executed)
        >>> print(result.observation.gold_executed)
        >>> print(result.observation.results_match)
        >>>
        >>> # Execute SQL queries
        >>> result = client.step(BirdBenchAction(
        ...     question="How many customers are there?",
        ...     db_id="customer_db",
        ...     generated_sql="SELECT COUNT(*) FROM customers",
        ...     gold_sql="SELECT COUNT(*) FROM customers"
        ... ))
        >>> print(result.observation.generated_executed)
        >>> print(result.observation.gold_executed)
        >>> print(result.observation.results_match)
        >>> print(result.reward)

    Example with Docker:
        >>> # Automatically start container and connect
        >>> client = BirdBenchEnv.from_docker_image("bird_bench_env-env:latest")
        >>> result = client.reset()
        >>> result = client.step(BirdBenchAction(
        ...     question="Show all products",
        ...     db_id="product_db",
        ...     generated_sql="SELECT * FROM products",
        ...     gold_sql="SELECT * FROM products"
        ... ))
    """

    def _step_payload(self, action: BirdBenchAction) -> Dict:
        """
        Convert BirdBenchAction to JSON payload for step request.

        Args:
            action: BirdBenchAction instance

        Returns:
            Dictionary representation suitable for JSON encoding
        """
        return {
            "question": action.question,
            "db_id": action.db_id,
            "generated_sql": action.generated_sql,
            "gold_sql": action.gold_sql,
        }

    def _parse_result(self, payload: Dict) -> StepResult[BirdBenchObservation]:
        """
        Parse server response into StepResult[BirdBenchObservation].

        Args:
            payload: JSON response from server

        Returns:
            StepResult with BirdBenchObservation
        """
        # Get observation data
        obs_data = payload.get("observation", {})
        
        
        # Create observation with explicit parameters to ensure reward is set
        observation = BirdBenchObservation(
            generated_executed=obs_data.get("generated_executed", False),
            gold_executed=obs_data.get("gold_executed", False),
            results_match=obs_data.get("results_match", False),
            reward=payload.get("reward"),
            done=payload.get("done", False),
            metadata=obs_data.get("metadata", {}),
        )
        
        return StepResult(
            observation=observation,
            reward=payload.get("reward"),
            done=bool(payload.get("done", False)),
        )

    def _parse_state(self, payload: Dict) -> State:
        """
        Parse server response into State object.

        Args:
            payload: JSON response from /state endpoint

        Returns:
            State object with episode_id and step_count
        """
        return State(
            episode_id=payload.get("episode_id"),
            step_count=payload.get("step_count", 0),
        )
