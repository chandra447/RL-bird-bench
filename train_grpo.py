import os
import re
import glob
import pandas as pd
from typing import List, Dict, Any
from datasets import load_dataset
from trl import GRPOTrainer, GRPOConfig
from unsloth import FastLanguageModel, is_bfloat16_supported
import torch

# Import BirdBench components
from birdbench_env.client import BirdBenchEnv
from birdbench_env.models import BirdBenchAction

# ============================================================================
# Configuration
# ============================================================================
MODEL_NAME = "Qwen/Qwen3-8B"  # User confirmed model
MAX_SEQ_LENGTH = 4096 # Supported by Qwen
LORA_RANK = 16
LORA_ALPHA = 32 # From Thinking Machines blog
LEARNING_RATE = 2e-4 # ~10x standard FullFT LR as per blog
DB_ROOT_PATH = "train/train_databases"
OUTPUT_DIR = "outputs/qwen3-8b-grpo-bird"

# System prompt for Text-to-SQL
SYSTEM_PROMPT = """You are an expert SQL data analyst. Given a database schema and a question, write a valid SQLite query to answer the question.
Return ONLY the SQL query, nothing else. Do not wrap it in markdown code blocks."""

# ============================================================================
# Schema Extraction
# ============================================================================
def get_schema(db_id: str) -> str:
    """
    Extract schema information from CSV files in the database description folder.
    Format:
    Table: [table_name]
    Columns:
    - [col_name] ([type]): [desc]
    ...
    """
    desc_path = os.path.join(DB_ROOT_PATH, db_id, "database_description")
    csv_files = glob.glob(os.path.join(desc_path, "*.csv"))
    
    schema_parts = []
    
    for csv_file in csv_files:
        try:
            # The filename is usually the table name (or close to it)
            # But the CSV content has 'original_column_name,column_name,column_description,data_format'
            # We should probably use the table name from the filename for now, 
            # or inferred from the file content if available.
            # Based on user provided example: Air Carriers.csv
            table_name = os.path.splitext(os.path.basename(csv_file))[0]
            
            # Read CSV
            df = pd.read_csv(csv_file)
            
            # Build table schema string
            table_str = f"Table: {table_name}\nColumns:\n"
            
            for _, row in df.iterrows():
                col_name = row.get('column_name', row.get('original_column_name', 'unknown'))
                col_type = row.get('data_format', 'text')
                col_desc = row.get('column_description', '')
                
                # Clean up values
                if pd.isna(col_name): col_name = "unknown"
                if pd.isna(col_type): col_type = "text"
                if pd.isna(col_desc): col_desc = ""
                
                table_str += f"- {col_name} ({col_type}): {col_desc}\n"
            
            schema_parts.append(table_str)
        except Exception as e:
            print(f"Warning: Failed to process schema for {csv_file}: {e}")
            continue
            
    return "\n".join(schema_parts)

# ============================================================================
# Environment Setup
# ============================================================================
# Connect to the running BirdBench server
# Ensure the server is running: docker run -p 8000:8000 ...
ENV_URL = os.environ.get("BIRDBENCH_URL", "http://localhost:8000")
print(f"Connecting to BirdBench environment at {ENV_URL}...")
try:
    client = BirdBenchEnv(base_url=ENV_URL)
    # Test connection
    client.reset()
    print("Successfully connected to BirdBench environment.")
except Exception as e:
    print(f"WARNING: Failed to connect to BirdBench environment at {ENV_URL}. Make sure the server is running.")
    print(f"Error: {e}")
    # We don't exit here to allow for dry runs or debugging, but training will fail if not fixed.

# ============================================================================
# Reward Function
# ============================================================================
def reward_function(prompts, completions, sql, db_id, question, **kwargs) -> List[float]:
    """
    Reward function for GRPO.
    Args:
        prompts: List of prompt strings
        completions: List of generated completion strings
        sql: List of gold SQL queries (from dataset)
        db_id: List of database IDs (from dataset)
        question: List of questions (from dataset)
    """
    rewards = []
    
    for i, completion in enumerate(completions):
        gen_sql = completion.strip()
        
        # Simple cleanup if model outputs markdown
        gen_sql = re.sub(r'^```sql\s*', '', gen_sql)
        gen_sql = re.sub(r'\s*```$', '', gen_sql)
        
        gold = sql[i]
        db = db_id[i]
        q = question[i]
        
        # Create action
        action = BirdBenchAction(
            question=q,
            db_id=db,
            generated_sql=gen_sql,
            gold_sql=gold
        )
        
        # Execute step via HTTP client
        try:
            # The client.step() returns a StepResult object
            # result.reward contains the reward value
            result = client.step(action)
            rewards.append(float(result.reward))
        except Exception as e:
            print(f"Error in reward calculation: {e}")
            rewards.append(0.0)
            
    return rewards

# ============================================================================
# Main Training Logic
# ============================================================================
def main():
    # 1. Load Dataset
    print("Loading dataset...")
    dataset = load_dataset("birdsql/bird23-train-filtered", split="train")
    
    # 3. Load Model with Unsloth (Load tokenizer first for template)
    print(f"Loading model {MODEL_NAME}...")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = MODEL_NAME,
        max_seq_length = MAX_SEQ_LENGTH,
        dtype = None, # Auto detection
        load_in_4bit = True, # Efficient for 8B
    )

    # 2. Format Prompts using apply_chat_template
    print("Formatting prompts...")
    def format_prompt(example):
        schema = get_schema(example['db_id'])
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Schema:\n{schema}\n\nQuestion: {example['question']}"}
        ]
        # Apply chat template
        # We don't add generation prompt here because TRL/Unsloth might handle it, 
        # but usually for training we want the full prompt.
        # However, GRPO expects "prompt" column.
        # The example uses apply_chat_template with add_generation_prompt=True
        prompt = tokenizer.apply_chat_template(
            messages, 
            tokenize=False, 
            add_generation_prompt=True
        )
        return {"prompt": prompt}
    
    dataset = dataset.map(format_prompt)
    
    # 4. Add LoRA Adapters
    print("Adding LoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r = LORA_RANK,
        target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                          "gate_proj", "up_proj", "down_proj",],
        lora_alpha = LORA_ALPHA,
        lora_dropout = 0, # Optimized for Unsloth
        bias = "none",    # Optimized for Unsloth
        use_gradient_checkpointing = "unsloth", # True or "unsloth" for very long context
        random_state = 3407,
        use_rslora = False,  # We use standard LoRA
        loftq_config = None, # And LoftQ
    )
    
    # 5. Configure Trainer
    training_args = GRPOConfig(
        output_dir = OUTPUT_DIR,
        learning_rate = LEARNING_RATE,
        per_device_train_batch_size = 4, # Adjust based on VRAM
        gradient_accumulation_steps = 4,
        max_prompt_length = MAX_SEQ_LENGTH,
        max_completion_length = 512, # SQL queries aren't usually huge
        num_generations = 4, # Number of samples for GRPO
        logging_steps = 1,
        save_steps = 100,
        max_steps = 1000, # Demo run, adjust as needed
        bf16 = is_bfloat16_supported(),
        fp16 = not is_bfloat16_supported(),
        report_to = "none", # Or "wandb" if configured
    )
    
    # 6. Initialize GRPO Trainer
    trainer = GRPOTrainer(
        model = model,
        processing_class = tokenizer,
        reward_funcs = reward_function,
        args = training_args,
        train_dataset = dataset,
    )
    
    # 7. Train
    print("Starting training...")
    trainer.train()
    
    # 8. Save
    print("Saving model...")
    model.save_pretrained(f"{OUTPUT_DIR}/final_model")
    tokenizer.save_pretrained(f"{OUTPUT_DIR}/final_model")

if __name__ == "__main__":
    main()
