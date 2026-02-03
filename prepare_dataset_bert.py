import os
import json
import datasets
from transformers import AutoTokenizer, DataCollatorWithPadding

def prepare_dataset(
    model_name="bert-base-uncased", 
    train_path="/home/davidsc2/FOCAL/ctlm/brian/ibp_huggingface/data/imdb/train.json",
    test_path="/home/davidsc2/FOCAL/ctlm/brian/ibp_huggingface/data/imdb/test.json",
    validation_split=0.1  # NEW: Split 10% of training data for validation
):
    # First check if the tokenized dataset exists on disk
    if os.path.exists("tokenized_dataset/train") and os.path.exists("tokenized_dataset/validation") and os.path.exists("tokenized_dataset/test"):
        print("Loading tokenized dataset from disk...")
        tokenized = datasets.load_from_disk("tokenized_dataset")
    else:
        print("Tokenized dataset not found. Processing from scratch...")
        
        # Load train and test data from separate JSON files
        print(f"Loading training dataset from {train_path}...")
        with open(train_path, 'r') as f:
            train_data = json.load(f)
        
        print(f"Loading test dataset from {test_path}...")
        with open(test_path, 'r') as f:
            test_data = json.load(f)
        
        # Convert to format: [{"text": "...", "label": 0}, ...]
        train_formatted = [
            {"text": item[0], "label": item[1]} 
            for item in train_data
        ]
        
        test_formatted = [
            {"text": item[0], "label": item[1]} 
            for item in test_data
        ]
        
        # Create HuggingFace datasets
        train_dataset = datasets.Dataset.from_list(train_formatted)
        test_dataset = datasets.Dataset.from_list(test_formatted)
        
        # NEW: Split training data into train and validation
        print(f"Splitting training data: {100*(1-validation_split):.1f}% train, {100*validation_split:.1f}% validation...")
        train_val_split = train_dataset.train_test_split(test_size=validation_split, seed=42)
        train_dataset = train_val_split["train"]
        validation_dataset = train_val_split["test"]
        
        print(f"Train size: {len(train_dataset)}, Validation size: {len(validation_dataset)}, Test size: {len(test_dataset)}")
        
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        
        def tokenize_function(examples):
            tokenized_examples = tokenizer(
                examples["text"],
                truncation=True,
                padding=False,
                max_length=512,
                return_tensors=None
            )
            tokenized_examples["labels"] = examples["label"]
            return tokenized_examples
        
        print("Tokenizing datasets...")
        train_tokenized = train_dataset.map(
            tokenize_function,
            batched=True,
            batch_size=512,
            num_proc=32,
            remove_columns=["text"],
        )
        
        validation_tokenized = validation_dataset.map(  # NEW: Tokenize validation set
            tokenize_function,
            batched=True,
            batch_size=512,
            num_proc=32,
            remove_columns=["text"],
        )
        
        test_tokenized = test_dataset.map(
            tokenize_function,
            batched=True,
            batch_size=512,
            num_proc=32,
            remove_columns=["text"],
        )
        
        # Create DatasetDict with train, validation, and test
        tokenized = datasets.DatasetDict({
            "train": train_tokenized,
            "validation": validation_tokenized,  # NEW: Add validation set
            "test": test_tokenized
        })
        
        print("Saving tokenized dataset to disk...")
        tokenized.save_to_disk("tokenized_dataset")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    
    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer,
        return_tensors="pt",
    )
    
    # Create a training batch using the data collator
    training_batch = data_collator([tokenized["train"][i] for i in range(32)])
    
    # Print batch information
    print("Training batch shape:", training_batch["input_ids"].shape)
    if "attention_mask" in training_batch:
        print("Attention mask shape:", training_batch["attention_mask"].shape)
    if "labels" in training_batch:
        print("Labels shape:", training_batch["labels"].shape)
    
    return tokenized, data_collator