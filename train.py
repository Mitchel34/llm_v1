import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from datasets import load_dataset

def main():
    model_name = "distilgpt2"
    data_file = "data/encyclopedia.txt"
    output_dir = "models/encyclopedia-model"
    
    # 1. Load Tokenizer
    print("Loading Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    # GPT2 tokenizer doesn't have a pad token by default
    tokenizer.pad_token = tokenizer.eos_token
    
    # 2. Load Dataset
    print("Loading Dataset...")
    if not os.path.exists(data_file):
        print(f"Error: {data_file} not found. Please run fetch_data.py first.")
        return
        
    dataset = load_dataset("text", data_files={"train": data_file})
    
    def tokenize_function(examples):
        return tokenizer(examples["text"])
        
    tokenized_datasets = dataset.map(tokenize_function, batched=True, num_proc=4, remove_columns=["text"])
    
    # Group texts into chunks
    block_size = 128
    def group_texts(examples):
        # Concatenate all texts
        concatenated_examples = {k: sum(examples[k], []) for k in examples.keys()}
        total_length = len(concatenated_examples[list(examples.keys())[0]])
        # We drop the small remainder
        if total_length >= block_size:
            total_length = (total_length // block_size) * block_size
        # Split by chunks of block_size
        result = {
            k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated_examples.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result
        
    lm_datasets = tokenized_datasets.map(
        group_texts,
        batched=True,
        batch_size=1000,
        num_proc=4,
    )
    
    print(f"Prepared {len(lm_datasets['train'])} sequences for training.")
    
    # 3. Load Model
    print("Loading Base Model...")
    # Determine appropriate device automatically (MPS for Mac Silicon, CPU otherwise)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
        
    model = AutoModelForCausalLM.from_pretrained(model_name)
    
    # 4. Training configuration
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="no",
        learning_rate=2e-5,
        weight_decay=0.01,
        num_train_epochs=3,                     # 3 epochs for decent fine-tuning
        per_device_train_batch_size=16,         # Increased from 8 to 16 for M1 Pro 32GB
        gradient_accumulation_steps=2,          # Adjusted to maintain effective batch size of 32
        save_strategy="epoch",
        logging_steps=10,
        use_cpu=(device.type == "cpu"),
        # mps support in HF Trainer can sometimes be tricky but is generally supported in newer versions.
        # It's automatically picked up if available.
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=lm_datasets["train"],
        data_collator=data_collator,
    )
    
    # 5. Train
    print("Starting Training...")
    trainer.train()
    
    # 6. Save final model
    print(f"Saving model to {output_dir}...")
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Training complete!")

if __name__ == "__main__":
    main()
