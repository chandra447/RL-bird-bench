# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Bird Bench Env Environment Implementation.

A simple test environment that echoes back messages sent to it.
Perfect for testing HTTP server infrastructure.
"""

from optparse import Option
from uuid import uuid4

from openenv_core.env_server.interfaces import Environment
from openenv_core.env_server.types import State

from birdbench_env.models import BirdBenchAction, BirdBenchObservation
import time
import sqlite3
from uuid import uuid4
import json
from typing import Optional, Dict, Tuple, List
from pathlib import Path
from func_timeout import func_timeout, FunctionTimedOut


class BirdBenchEnvironment(Environment):
    """
    BIRD-SQL Environment for text-to-SQL evaluation.
    
    This environment:
    - Manages SQLite databases from train/train_databases folder
    - Executes SQL queries using DuckDB for better performance
    - Provides execution-based rewards (1.0/0.1/0.0)
    - Handles timeouts and error cases
    - Supports reasoning-based approaches
    """

    def __init__(self, db_root_path: str = "train/train_databases"):
        """Initialize the bird_bench_env environment."""
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._reset_count = 0

        #Database management
        self.db_root_path = Path(db_root_path)
        
        # DEBUG: Print initialization info
        print(f"DEBUG: Initializing BirdBenchEnvironment")
        print(f"DEBUG: db_root_path parameter: {db_root_path}")
        print(f"DEBUG: resolved db_root_path: {self.db_root_path}")
        print(f"DEBUG: absolute db_root_path: {self.db_root_path.absolute()}")
        print(f"DEBUG: current working directory: {Path.cwd()}")

        #Execution timeout
        self.sql_timeout = 30.0 #30 secs
        self.max_rows = 1000 #limit number of rows for comparision

        # Create the directory if it doesn't exist
        self.db_root_path.mkdir(parents=True, exist_ok=True)
        
        # DEBUG: Check what's in the directory
        print(f"DEBUG: db_root_path exists: {self.db_root_path.exists()}")
        if self.db_root_path.exists():
            print(f"DEBUG: contents of db_root_path: {list(self.db_root_path.iterdir())}")
        
        # Create a simple test database if none exists
        if not any(self.db_root_path.iterdir()):
            print(f"DEBUG: Directory is empty, creating test database")
            self._create_test_database()
        else:
            print(f"DEBUG: Directory has content, skipping test database creation")

    def _create_test_database(self):
        """Create a simple test database for demonstration purposes."""
        import os
        
        # Create a test database directory
        test_db_dir = self.db_root_path / "test_db"
        test_db_dir.mkdir(exist_ok=True)
        
        # Create a simple SQLite database
        test_db_path = test_db_dir / "test_db.sqlite"
        
        if not test_db_path.exists():
            conn = sqlite3.connect(str(test_db_path))
            cursor = conn.cursor()
            
            # Create a simple table
            cursor.execute('''
                CREATE TABLE employees (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    department TEXT NOT NULL,
                    salary INTEGER
                )
            ''')
            
            # Insert some sample data
            cursor.execute('''
                INSERT INTO employees (name, department, salary) VALUES
                ('Alice', 'Engineering', 90000),
                ('Bob', 'Marketing', 75000),
                ('Charlie', 'Engineering', 95000),
                ('Diana', 'HR', 70000)
            ''')
            
            conn.commit()
            conn.close()

    def _find_database_path(self, db_id: str)-> str:
        """Find the SQLite database file for the given db_id"""
        print(f"DEBUG: _find_database_path called with db_id: {db_id}")
        print(f"DEBUG: db_root_path: {self.db_root_path}")
        print(f"DEBUG: db_root_path absolute: {self.db_root_path.absolute()}")
        
        possible_paths = [
            self.db_root_path/db_id/f"{db_id}.sqlite"
        ]
        
        print(f"DEBUG: checking paths: {possible_paths}")
        
        for i, path in enumerate(possible_paths):
            print(f"DEBUG: checking path {i}: {path}")
            print(f"DEBUG: path {i} absolute: {path.absolute()}")
            print(f"DEBUG: path {i} exists: {path.exists()}")
            if path.exists():
                print(f"DEBUG: FOUND database at: {path}")
                return str(path)
        
        print(f"DEBUG: No database found for db_id: {db_id}")
        raise FileNotFoundError(f"Database not found for db_id: {db_id}")

    def _execute_sql_safe(self, sql: str, db_path:str)-> Tuple[bool, List[Tuple], Optional[str]]:
        """
        Execute sql query sagely without timeout and error handling

        Returns:
            (success, results, error_message)
        """
        print(f"DEBUG: _execute_sql_safe called with db_path: {db_path}")
        print(f"DEBUG: SQL to execute: {sql}")
        
        if not sql or not sql.strip():
            print("DEBUG: Empty SQL query")
            return False, [], "Empty sql query"
        
        sql = sql.strip().rstrip(';')

        try:
            uri = f"file:{db_path}?mode=ro&immutable=1"
            print(f"DEBUG: SQLite URI: {uri}")
            
            def _execute():
                with sqlite3.connect(uri, uri = True, timeout=self.sql_timeout) as conn:
                    # Check if SQL already has LIMIT clause
                    if "LIMIT" in sql.upper():
                        # SQL already has LIMIT, execute as-is
                        cursor = conn.execute(sql)
                    else:
                        # Add LIMIT clause
                        cursor = conn.execute(sql + f" LIMIT {self.max_rows}")
                    result = cursor.fetchall()
                    print(f"DEBUG: SQL executed successfully, got {len(result)} rows")
                    return result if result is not None else []
            
            result = func_timeout(self.sql_timeout,_execute)
            # Ensure we always return a List[Tuple] as expected
            if result is None:
                result = []
            print(f"DEBUG: Returning success=True with {len(result)} rows")
            return True, result, None
        except FunctionTimedOut:
            print(f"DEBUG: SQL execution timeout")
            return False, [], f"SQL execution timeout after {self.sql_timeout}s"
        except sqlite3.Error as e:
            print(f"DEBUG: SQLite error: {e}")
            return False, [], f"SQLite error: {str(e)}"
        except Exception as e:
            print(f"DEBUG: General execution error: {e}")
            return False, [], f"Execution error: {str(e)}"
    

    def _calculate_reward(self, gen_success: bool, gold_success: bool,
                            gen_results: Optional[List[Tuple]],
                            gold_results: Optional[List[Tuple]])-> Tuple[float, str]:
        """
        Calculate reward with soft matching for partial correctness.
        
        Returns:
            (reward, reward_reason)
        """
        # If generation failed, 0 reward
        if not gen_success:
            return 0.0, "SQL execution failed"
            
        # If gold failed (shouldn't happen usually), we can't compare
        if not gold_success:
            return 0.0, "Gold SQL execution failed"
            
        # If both are empty, it's a match (e.g. empty set result)
        if not gen_results and not gold_results:
            return 1.0, "Correct results (both empty)"
            
        # If one is empty and other is not, 0 reward (or small penalty?)
        if not gen_results or not gold_results:
             # One is empty, the other is not.
             # We could give a small reward if the query was valid SQL, 
             # but result-wise it's wrong.
             return 0.1, "Incorrect results (one empty)"

        # Convert to sets for comparison
        # Note: This ignores ordering, which is usually fine for SQL unless ORDER BY is strict
        # For strict ordering, we'd need list comparison.
        # Using frozenset for set operations
        gen_set = set(gen_results)
        gold_set = set(gold_results)
        
        # Exact match
        if gen_set == gold_set:
            return 1.0, "Correct results"
            
        # Jaccard Similarity for soft match
        # Intersection / Union
        intersection = gen_set.intersection(gold_set)
        union = gen_set.union(gold_set)
        
        if not union: # Should be covered by empty check, but safety first
            return 1.0, "Correct results (both empty)"
            
        jaccard_score = len(intersection) / len(union)
        
        # We scale the soft reward to be between 0.1 and 1.0
        # If jaccard is 0, we still give 0.1 for valid execution
        # If jaccard is 1.0, we give 1.0
        # Linear interpolation: 0.1 + 0.9 * jaccard
        reward = 0.1 + (0.9 * jaccard_score)
        
        return reward, f"Partial match (Jaccard: {jaccard_score:.2f})"

        


    def reset(self) -> BirdBenchObservation:
        """
        Reset the environment.

        Returns:
            BirdBenchObservation with initial state
        """
        self._state = State(episode_id=str(uuid4()), step_count=0)
        self._reset_count += 1

        return BirdBenchObservation(
            generated_executed=False,
            gold_executed=False,
            results_match=False,
        )
    def step(self, action: BirdBenchAction) -> BirdBenchObservation:  # type: ignore[override]
        """
        Execute a step in the environment by running SQL queries.

        Args:
            action: BirdBenchAction containing question, db_id, generated_sql, and gold_sql

        Returns:
            BirdBenchObservation with execution results and reward
        """
        self._state.step_count += 1
        
        # Extract action parameters
        question = action.question
        db_id = action.db_id
        generated_sql = action.generated_sql
        gold_sql = action.gold_sql
        
        # Find database path
        try:
            print(f"DEBUG: step() called with db_id: {db_id}")
            db_path = self._find_database_path(db_id)
            print(f"DEBUG: successfully found db_path: {db_path}")
        except FileNotFoundError as e:
            print(f"DEBUG: FileNotFoundError caught in step(): {e}")
            return BirdBenchObservation(
                generated_executed=False,
                gold_executed=False,
                results_match=False,
            )
        
        # Execute generated SQL
        gen_success, gen_results, gen_error = self._execute_sql_safe(generated_sql, db_path)
        
        # Execute gold SQL
        gold_success, gold_results, gold_error = self._execute_sql_safe(gold_sql, db_path)
        
        # Calculate reward
        reward, reward_reason = self._calculate_reward(
            gen_success, gold_success, gen_results, gold_results
        )
        
        # Check if results match
        results_match = False
        if gen_success and gold_success and gen_results and gold_results:
            results_match = frozenset(gen_results) == frozenset(gold_results)
        print(f"Debug: This is the reward {reward}")
        obs = BirdBenchObservation(
            generated_executed=gen_success,
            gold_executed=gold_success,
            results_match=results_match,
            done=False,
            reward=float(reward),
        )
        print(f"Debug: Created observation with reward: {obs.reward}")
        return obs

    @property
    def state(self) -> State:
        """
        Get the current environment state.

        Returns:
            Current State with episode_id and step_count
        """
        return self._state
