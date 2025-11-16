# RL Bird Bench

A BIRD-SQL environment for reinforcement learning agents to practice text-to-SQL query generation and execution.

## Overview

This project provides a BIRD-SQL environment that can be used to train and evaluate RL agents on text-to-SQL tasks. The environment manages SQLite databases, executes SQL queries, and provides execution-based rewards.

## Setup

### Prerequisites

- Python 3.12+
- Docker
- UV package manager

### Installation Steps

1. **Install dependencies:**
   ```bash
   uv sync
   ```

2. **Build the environment:**
   ```bash
   uv run openenv build birdbench_env
   ```

3. **Download the training data:**
   ```bash
   wget https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip
   unzip train.zip
   ```
   This will create a `train` folder containing the training data and databases.

4. **Extract the databases:**
   ```bash
   cd train
   # Extract the train_databases.zip file
   unzip train_databases.zip
   cd ..
   ```

5. **Build and run the Docker container:**
   ```bash
   docker build -t openenv-birdbench:latest -f birdbench_env/server/Dockerfile .
   docker run -p 8000:8000 -v $(pwd)/train:/app/env/train openenv-birdbench:latest
   ```

## Usage

### Python Client

```python
from birdbench_env.client import BirdBenchEnv
from birdbench_env.models import BirdBenchAction

# Connect to the running server
client = BirdBenchEnv(base_url="http://localhost:8000")

# Reset the environment
result = client.reset()
print(f"Generated executed: {result.observation.generated_executed}")
print(f"Gold executed: {result.observation.gold_executed}")
print(f"Results match: {result.observation.results_match}")

# Execute SQL queries
result = client.step(BirdBenchAction(
    question="How many customers are there?",
    db_id="customer_db",
    generated_sql="SELECT COUNT(*) FROM customers",
    gold_sql="SELECT COUNT(*) FROM customers"
))

# Access the results
print(f"Generated executed: {result.observation.generated_executed}")
print(f"Gold executed: {result.observation.gold_executed}")
print(f"Results match: {result.observation.results_match}")
print(f"Reward: {result.reward}")  # Use result.reward instead of result.observation.reward
```

### Key Components

- **BirdBenchEnvironment**: The main environment class that manages SQLite databases and executes SQL queries
- **BirdBenchAction**: Action class containing question, db_id, generated_sql, and gold_sql
- **BirdBenchObservation**: Observation class containing execution results and comparison status
- **StepResult**: Result object containing observation, reward, and done status

## Architecture

The environment follows a simple client-server architecture:

1. **Server**: Runs in a Docker container and manages the BIRD-SQL environment
2. **Client**: HTTP client that connects to the server and provides a simple interface for agents
3. **Database Management**: Uses SQLite databases from the BIRD-SQL benchmark
4. **Reward Calculation**: Provides execution-based rewards (1.0 for correct results, 0.1 for successful but incorrect execution, 0.0 for failed execution)

## Important Notes

- The reward value is available in `result.reward` rather than `result.observation.reward`
- The environment uses a 30-second timeout for SQL execution
- Results are limited to 1000 rows for comparison
- The environment supports both reasoning-based and execution-based approaches

## Troubleshooting

If you encounter issues with the reward value being None in the observation object, use `result.reward` instead, which contains the correct reward value.