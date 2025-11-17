#!/usr/bin/env python3
"""
Comprehensive Text-to-SQL Reinforcement Learning Training Pipeline

This script implements a complete RL pipeline for text-to-SQL tasks using:
- Unsloth for efficient training with LoRA adapters
- TRL GRPO trainer for policy optimization
- Qwen2-8B as the base model
- Custom BirdBench environment for execution-based evaluation
- birdsql/bird23-train-filtered dataset with dynamic schema retrieval
"""

import os
import json
import sqlite3
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import numpy as np
import torch
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import GRPOConfig, GRPOTrainer
from unsloth import FastLanguageModel
import trackio as wandb
import pandas as pd
from func_timeout import func_timeout, FunctionTimedOut

# Import our custom environment
from birdbench_env.client import BirdBenchEnv
from birdbench_env.models import BirdBenchAction

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

@dataclass
class TrainingConfig:
    """Configuration for the training pipeline"""
    
    # Model configuration
    model_name: str = "Qwen/Qwen2-8B-Instruct"
    max_seq_length: int = 2048
    dtype: Optional[str] = None  # None for auto detection
    load_in_4bit: bool = True
    
    # LoRA configuration
    lora_r: int = 64  # Will be optimized through experimentation
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    bias: str = "none"
    use_gradient_checkpointing: str = "unsloth"
    random_state: int = 3407
    use_rslora: bool = False
    loftq_config: Optional[Dict] = None
    
    # Training configuration
    output_dir: str = "./outputs"
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 5e-5
    lr_scheduler_type: str = "cosine"
    max_steps: int = 1000
    warmup_ratio: float = 0.1
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 100
    
    # GRPO specific configuration
    reward_function_type: str = "execution_based"  # "execution_based", "semantic", "hybrid"
    num_rollouts: int = 4
    whiten_rewards: bool = True
    epsilon: float = 0.2
    kl_penalty: str = "kl"
    kl_coeff: float = 0.1
    
    # Environment configuration
    birdbench_env_url: str = "http://localhost:8000"
    train_data_path: str = "train"
    sql_timeout: float = 30.0
    
    # Experimentation configuration
    lora_r_values: List[int] = None  # Will be set to [16, 32, 64, 128] for experimentation
    
    def __post_init__(self):
        if self.lora_r_values is None:
            self.lora_r_values = [16, 32, 64, 128]

class SchemaRetriever:
    """Handles dynamic schema retrieval from the train folder based on db_id"""
    
    def __init__(self, train_data_path: str):
        self.train_data_path = Path(train_data_path)
        self.schema_cache = {}
        
    def get_schema(self, db_id: str) -> str:
        """Retrieve database schema for given db_id"""
        if db_id in self.schema_cache:
            return self.schema_cache[db_id]
            
        schema_path = self.train_data_path / "train_databases" / db_id / "schema.sql"
        if not schema_path.exists():
            raise FileNotFoundError(f"Schema not found for db_id: {db_id}")
            
        with open(schema_path, 'r') as f:
            schema = f.read()
            
        self.schema_cache[db_id] = schema
        return schema
    
    def get_table_descriptions(self, db_id: str) -> str:
        """Retrieve table descriptions from CSV files"""
        descriptions_path = self.train_data_path / "train_databases" / db_id / "database_descriptions"
        if not descriptions_path.exists():
            logger.warning(f"No database_descriptions folder found for db_id: {db_id}")
            return ""
            
        descriptions = []
        
        # Get all CSV files in the database_descriptions folder
        csv_files = list(descriptions_path.glob("*.csv"))
        
        for csv_file in csv_files:
            try:
                import pandas as pd
                df = pd.read_csv(csv_file)
                # Convert DataFrame to string representation
                table_desc = f"\n--- Table: {csv_file.stem} ---\n"
                table_desc += df.to_string(index=False)
                descriptions.append(table_desc)
            except Exception as e:
                logger.error(f"Error reading CSV file {csv_file}: {e}")
                
        return "\n".join(descriptions)
    
    def get_table_info(self, db_id: str) -> Dict[str, Any]:
        """Extract detailed table information from schema and descriptions"""
        schema = self.get_schema(db_id)
        descriptions = self.get_table_descriptions(db_id)
        
        # Parse schema to extract table information
        db_path = self.train_data_path / "train_databases" / db_id / f"{db_id}.sqlite"
        
        if not db_path.exists():
            raise FileNotFoundError(f"Database not found for db_id: {db_id}")
            
        table_info = {}
        try:
            conn = sqlite3.connect(str(db_path))
            cursor = conn.cursor()
            
            # Get all table names
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = cursor.fetchall()
            
            for table_name, in tables:
                # Get table schema
                cursor.execute(f"PRAGMA table_info({table_name});")
                columns = cursor.fetchall()
                
                table_info[table_name] = {
                    'columns': [{'name': col[1], 'type': col[2], 'nullable': not col[3]} for col in columns],
                    'sample_data': self._get_sample_data(cursor, table_name, limit=3)
                }
                
            conn.close()
        except Exception as e:
            logger.error(f"Error extracting table info for {db_id}: {e}")
            
        # Add descriptions to table info
        table_info['descriptions'] = descriptions
            
        return table_info
    
    def _get_sample_data(self, cursor, table_name: str, limit: int = 3) -> List[Dict]:
        """Get sample data from table for better understanding"""
        try:
            cursor.execute(f"SELECT * FROM {table_name} LIMIT {limit}")
            rows = cursor.fetchall()
            cursor.execute(f"PRAGMA table_info({table_name});")
            columns = [col[1] for col in cursor.fetchall()]
            
            return [dict(zip(columns, row)) for row in rows]
        except Exception:
            return []

class DataPreprocessor:
    """Handles data preprocessing for text-to-SQL tasks"""
    
    def __init__(self, schema_retriever: SchemaRetriever, tokenizer: AutoTokenizer):
        self.schema_retriever = schema_retriever
        self.tokenizer = tokenizer
        
    def format_prompt(self, question: str, db_id: str, schema: str = None) -> str:
        """Format the input prompt for the model"""
        if schema is None:
            schema = self.schema_retriever.get_schema(db_id)
            
        # Get detailed table information including descriptions
        table_info = self.schema_retriever.get_table_info(db_id)
        
        # Format schema information
        schema_text = f"Database Schema for {db_id}:\n{schema}\n\n"
        
        # Add table descriptions from CSV files
        if 'descriptions' in table_info and table_info['descriptions']:
            schema_text += "Table Descriptions:\n"
            schema_text += table_info['descriptions']
            schema_text += "\n\n"
        
        # Add table information
        for table_name, info in table_info.items():
            if table_name == 'descriptions':  # Skip descriptions as it's already added
                continue
            schema_text += f"Table {table_name}:\n"
            for col in info['columns']:
                schema_text += f"  - {col['name']} ({col['type']})\n"
            if info['sample_data']:
                schema_text += f"Sample data:\n"
                for i, row in enumerate(info['sample_data'][:2]):
                    schema_text += f"  {row}\n"
            schema_text += "\n"
        
        prompt = f"""<|im_start|>user
You are a text-to-SQL expert. Given the following database schema, table descriptions, and natural language question, generate the correct SQL query.

{schema_text}
Question: {question}

Generate the SQL query:
<|im_end|>
<|im_start|>assistant
"""
        return prompt
    
    def preprocess_dataset(self, dataset: Dataset) -> Dataset:
        """Preprocess the dataset for training"""
        def preprocess_function(examples):
            prompts = []
            targets = []
            
            for i in range(len(examples['question'])):
                question = examples['question'][i]
                db_id = examples['db_id'][i]
                sql_query = examples['SQL'][i]
                
                prompt = self.format_prompt(question, db_id)
                target = f"{sql_query}<|im_end|>"
                
                prompts.append(prompt)
                targets.append(target)
            
            return {
                'prompt': prompts,
                'target': targets,
                'text': [p + t for p, t in zip(prompts, targets)]
            }
        
        return dataset.map(preprocess_function, batched=True)

class RewardFunction:
    """Custom reward function for text-to-SQL tasks"""
    
    def __init__(self, env: BirdBenchEnv, config: TrainingConfig):
        self.env = env
        self.config = config
        
    def compute_reward(self, question: str, db_id: str, generated_sql: str, gold_sql: str) -> Tuple[float, Dict[str, Any]]:
        """Compute reward based on execution accuracy and semantic correctness"""
        
        reward_info = {
            'execution_success': False,
            'results_match': False,
            'syntax_error': False,
            'timeout': False,
            'execution_time': 0.0
        }
        
        try:
            # Execute action in environment
            action = BirdBenchAction(
                question=question,
                db_id=db_id,
                generated_sql=generated_sql,
                gold_sql=gold_sql
            )
            
            result = self.env.step(action)
            
            # Extract reward information
            reward_info['execution_success'] = result.observation.generated_executed
            reward_info['results_match'] = result.observation.results_match
            reward_info['gold_executed'] = result.observation.gold_executed
            
            # Calculate reward
            if self.config.reward_function_type == "execution_based":
                reward = self._execution_based_reward(result)
            elif self.config.reward_function_type == "semantic":
                reward = self._semantic_reward(generated_sql, gold_sql)
            else:  # hybrid
                reward = self._hybrid_reward(result, generated_sql, gold_sql)
                
        except FunctionTimedOut:
            reward = 0.0
            reward_info['timeout'] = True
        except Exception as e:
            reward = 0.0
            reward_info['syntax_error'] = True
            logger.error(f"Error computing reward: {e}")
            
        return reward, reward_info
    
    def _execution_based_reward(self, result) -> float:
        """Reward based purely on execution results"""
        if result.observation.results_match:
            return 1.0
        elif result.observation.generated_executed:
            return 0.1
        else:
            return 0.0
    
    def _semantic_reward(self, generated_sql: str, gold_sql: str) -> float:
        """Reward based on semantic similarity (simplified)"""
        # This is a simplified version - in practice, you'd use more sophisticated methods
        gen_tokens = set(generated_sql.lower().split())
        gold_tokens = set(gold_sql.lower().split())
        
        if not gold_tokens:
            return 0.0
            
        overlap = len(gen_tokens.intersection(gold_tokens))
        return overlap / len(gold_tokens)
    
    def _hybrid_reward(self, result, generated_sql: str, gold_sql: str) -> float:
        """Hybrid reward combining execution and semantic similarity"""
        exec_reward = self._execution_based_reward(result)
        sem_reward = self._semantic_reward(generated_sql, gold_sql)
        
        # Weight the rewards
        return 0.8 * exec_reward + 0.2 * sem_reward

class TrainingPipeline:
    """Main training pipeline class"""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.schema_retriever = SchemaRetriever(config.train_data_path)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize wandb
        wandb.init(project="text-to-sql-rl", config=config.__dict__)
        
    def setup_model_and_tokenizer(self):
        """Setup model and tokenizer with Unsloth"""
        logger.info("Setting up model and tokenizer...")
        
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.config.model_name,
            max_seq_length=self.config.max_seq_length,
            dtype=self.config.dtype,
            load_in_4bit=self.config.load_in_4bit,
        )
        
        # Use fixed LoRA rank (no optimization to save costs)
        logger.info(f"Using fixed LoRA rank: {self.config.lora_r}")
        
        model = FastLanguageModel.get_peft_model(
            model,
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            bias=self.config.bias,
            use_gradient_checkpointing=self.config.use_gradient_checkpointing,
            random_state=self.config.random_state,
            use_rslora=self.config.use_rslora,
            loftq_config=self.config.loftq_config,
        )
        
        return model, tokenizer
    
    def setup_environment(self):
        """Setup the BirdBench environment"""
        logger.info("Setting up BirdBench environment...")
        env = BirdBenchEnv(base_url=self.config.birdbench_env_url)
        return env
    
    def load_and_preprocess_data(self, tokenizer):
        """Load and preprocess the dataset"""
        logger.info("Loading and preprocessing dataset...")
        
        # Load dataset
        dataset = load_dataset("birdsql/bird23-train-filtered", split="train")
        
        # Preprocess
        preprocessor = DataPreprocessor(self.schema_retriever, tokenizer)
        processed_dataset = preprocessor.preprocess_dataset(dataset)
        
        return processed_dataset
    
    def reward_function(self, prompts, outputs, **kwargs):
        """Custom reward function for GRPO trainer"""
        env = self.setup_environment()
        reward_fn = RewardFunction(env, self.config)
        
        rewards = []
        reward_infos = []
        
        # Extract dataset information from kwargs if available
        dataset = kwargs.get('dataset', None)
        
        for i, (prompt, output) in enumerate(zip(prompts, outputs)):
            try:
                # Extract question, db_id from prompt
                question = self._extract_question_from_prompt(prompt)
                db_id = self._extract_db_id_from_prompt(prompt)
                generated_sql = output.strip().replace('<|im_end|>', '').strip()
                
                # Get gold SQL from dataset if available
                gold_sql = "SELECT 1"  # Default fallback
                if dataset and i < len(dataset):
                    gold_sql = dataset[i]['SQL']
                
                reward, reward_info = reward_fn.compute_reward(
                    question, db_id, generated_sql, gold_sql
                )
                
                rewards.append(reward)
                reward_infos.append(reward_info)
                
            except Exception as e:
                logger.error(f"Error in reward function: {e}")
                rewards.append(0.0)
                reward_infos.append({})
        
        return rewards, reward_infos
    
    def _extract_question_from_prompt(self, prompt: str) -> str:
        """Extract question from the formatted prompt"""
        try:
            # Look for "Question:" in the prompt
            start = prompt.find("Question:")
            if start != -1:
                start += len("Question:")
                end = prompt.find("\n", start)
                if end != -1:
                    return prompt[start:end].strip()
        except Exception:
            pass
        return "Unknown question"
    
    def _extract_db_id_from_prompt(self, prompt: str) -> str:
        """Extract db_id from the formatted prompt"""
        try:
            # Look for "Database Schema for" in the prompt
            start = prompt.find("Database Schema for ")
            if start != -1:
                start += len("Database Schema for ")
                end = prompt.find(":", start)
                if end != -1:
                    return prompt[start:end].strip()
        except Exception:
            pass
        return "unknown_db"
    
class TrainingMonitor:
    """Monitor training progress and metrics"""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.step_metrics = []
        
    def on_step_end(self, step, logs=None):
        """Called at the end of each training step"""
        if logs:
            # Log metrics to wandb
            wandb.log(logs, step=step)
            
            # Track execution accuracy
            if 'rewards' in logs:
                avg_reward = np.mean(logs['rewards'])
                execution_rate = np.mean([r > 0.0 for r in logs['rewards']])
                semantic_rate = np.mean([r >= 1.0 for r in logs['rewards']])
                
                wandb.log({
                    'avg_reward': avg_reward,
                    'execution_accuracy': execution_rate,
                    'semantic_accuracy': semantic_rate
                }, step=step)
            
            # Log custom metrics
            step_metrics = {
                'step': step,
                'loss': logs.get('loss', 0.0),
                'learning_rate': logs.get('learning_rate', 0.0),
                'reward_mean': logs.get('rewards', [0.0])[0] if 'rewards' in logs else 0.0
            }
            self.step_metrics.append(step_metrics)
    
    def __call__(self, trainer):
        """Make this compatible with TRL callbacks"""
        self.trainer = trainer
        return self

class ErrorHandler:
    """Handles errors in training pipeline"""
    
    @staticmethod
    def handle_sql_execution_error(func):
        """Decorator to handle SQL execution errors gracefully"""
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except FunctionTimedOut:
                logger.warning(f"SQL execution timed out in {func.__name__}")
                return 0.0, {'timeout': True, 'execution_success': False}
            except sqlite3.Error as e:
                logger.warning(f"SQLite error in {func.__name__}: {e}")
                return 0.0, {'sql_error': True, 'execution_success': False}
            except Exception as e:
                logger.error(f"Unexpected error in {func.__name__}: {e}")
                return 0.0, {'unexpected_error': True, 'execution_success': False}
        return wrapper
    
    @staticmethod
    def handle_model_error(func):
        """Decorator to handle model-related errors"""
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except torch.cuda.OutOfMemoryError:
                logger.error("GPU out of memory - consider reducing batch size")
                raise
            except Exception as e:
                logger.error(f"Model error in {func.__name__}: {e}")
                raise
        return wrapper

class EvaluationMetrics:
    """Calculate and track evaluation metrics"""
    
    def __init__(self):
        self.metrics_history = []
        
    def calculate_execution_accuracy(self, results: List[Dict]) -> float:
        """Calculate execution accuracy across all results"""
        if not results:
            return 0.0
        successful_executions = sum(1 for r in results if r.get('execution_success', False))
        return successful_executions / len(results)
    
    def calculate_semantic_correctness(self, results: List[Dict]) -> float:
        """Calculate semantic correctness (full reward)"""
        if not results:
            return 0.0
        correct_results = sum(1 for r in results if r.get('results_match', False))
        return correct_results / len(results)
    
    def calculate_partial_credit(self, results: List[Dict]) -> float:
        """Calculate partial credit for executed but incorrect results"""
        if not results:
            return 0.0
        partial_credit = sum(1 for r in results if r.get('execution_success', False) and not r.get('results_match', False))
        return partial_credit / len(results)
    
    def log_metrics(self, step: int, results: List[Dict]):
        """Log evaluation metrics"""
        metrics = {
            'step': step,
            'execution_accuracy': self.calculate_execution_accuracy(results),
            'semantic_correctness': self.calculate_semantic_correctness(results),
            'partial_credit_rate': self.calculate_partial_credit(results),
            'total_samples': len(results)
        }
        
        self.metrics_history.append(metrics)
        
        # Log to wandb
        wandb.log(metrics, step=step)
        
        logger.info(f"Step {step} - Execution: {metrics['execution_accuracy']:.3f}, "
                   f"Semantic: {metrics['semantic_correctness']:.3f}, "
                   f"Partial: {metrics['partial_credit_rate']:.3f}")

    def train(self):
        """Main training loop"""
        logger.info("Starting training...")
        
        # Setup
        model, tokenizer = self.setup_model_and_tokenizer()
        dataset = self.load_and_preprocess_data(tokenizer)
        
        # Initialize monitoring and error handling
        monitor = TrainingMonitor(self.config)
        error_handler = ErrorHandler()
        eval_metrics = EvaluationMetrics()
        
        # Configure GRPO
        training_args = GRPOConfig(
            output_dir=self.config.output_dir,
            per_device_train_batch_size=self.config.per_device_train_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            learning_rate=self.config.learning_rate,
            lr_scheduler_type=self.config.lr_scheduler_type,
            max_steps=self.config.max_steps,
            warmup_ratio=self.config.warmup_ratio,
            logging_steps=self.config.logging_steps,
            save_steps=self.config.save_steps,
            eval_steps=self.config.eval_steps,
            num_rollouts=self.config.num_rollouts,
            whiten_rewards=self.config.whiten_rewards,
            epsilon=self.config.epsilon,
            kl_penalty=self.config.kl_penalty,
            kl_coeff=self.config.kl_coeff,
        )
        
        # Initialize trainer with error handling
        try:
            trainer = GRPOTrainer(
                model=model,
                args=training_args,
                train_dataset=dataset,
                reward_func=error_handler.handle_sql_execution_error(self.reward_function),
                tokenizer=tokenizer,
            )
            
            # Add callbacks for monitoring
            trainer.add_callback(monitor)
            
            # Train with error handling
            trainer.train()
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            raise
        finally:
            # Ensure cleanup
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # Save final model
        trainer.save_model()
        tokenizer.save_pretrained(self.config.output_dir)
        
        # Log final evaluation
        logger.info("Training completed!")
        
        return trainer

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Text-to-SQL RL Training Pipeline")
    parser.add_argument("--config", type=str, help="Path to config file")
    parser.add_argument("--optimize-lora", action="store_true", help="Optimize LoRA rank")
    parser.add_argument("--lora-r", type=int, default=64, help="LoRA rank")
    parser.add_argument("--max-steps", type=int, default=1000, help="Maximum training steps")
    parser.add_argument("--output-dir", type=str, default="./outputs", help="Output directory")
    
    args = parser.parse_args()
    
    # Load config
    config = TrainingConfig()
    if args.config:
        with open(args.config, 'r') as f:
            config_dict = json.load(f)
            config = TrainingConfig(**config_dict)
    
    # Override with command line arguments
    if args.optimize_lora:
        config.lora_r = -1  # Trigger optimization
    if args.lora_r:
        config.lora_r = args.lora_r
    if args.max_steps:
        config.max_steps = args.max_steps
    if args.output_dir:
        config.output_dir = args.output_dir
    
    # Create output directory
    os.makedirs(config.output_dir, exist_ok=True)
    
    # Initialize and run pipeline
    pipeline = TrainingPipeline(config)
    trainer = pipeline.train()
    
    logger.info("Training pipeline completed successfully!")

if __name__ == "__main__":
    main()