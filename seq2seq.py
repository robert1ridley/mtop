from transformers import T5ForConditionalGeneration, AutoTokenizer
from datasets import Dataset, load_dataset, DatasetDict
import pandas as pd
import numpy as np
import torch
import os
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import nltk
import shutil
import argparse


# Set device to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load the dataset
def load_mtop_dataset():
    ds = load_dataset("WillHeld/mtop")
    
    # EN DATASETS
    train_df = ds["train_en"].to_pandas()
    dev_df = ds["eval_en"].to_pandas()
    test_df = ds["test_en"].to_pandas()

    # NON EN DEV
    dev_de = ds["eval_de"].to_pandas()
    dev_es = ds["eval_es"].to_pandas()
    dev_fr = ds["eval_fr"].to_pandas()
    dev_hi = ds["eval_hi"].to_pandas()
    dev_th = ds["eval_th"].to_pandas()

    # NON EN TEST
    test_de = ds["test_de"].to_pandas()
    test_es = ds["test_es"].to_pandas()
    test_fr = ds["test_fr"].to_pandas()
    test_hi = ds["test_hi"].to_pandas()
    test_th = ds["test_th"].to_pandas()

    # EN DATASETS
    train_dataset = Dataset.from_pandas(train_df)
    dev_dataset = Dataset.from_pandas(dev_df)
    test_dataset = Dataset.from_pandas(test_df)

    # NON EN DEV DATASETS AS DICT
    non_en_dev_datasets = {
        "de_dev": Dataset.from_pandas(dev_de),
        "es_dev": Dataset.from_pandas(dev_es),
        "fr_dev": Dataset.from_pandas(dev_fr),
        "hi_dev": Dataset.from_pandas(dev_hi),
        "th_dev": Dataset.from_pandas(dev_th)
    }

    # NON EN TEST DATASETS AS DICT
    non_en_test_datasets = {
        "de_test": Dataset.from_pandas(test_de),
        "es_test": Dataset.from_pandas(test_es),
        "fr_test": Dataset.from_pandas(test_fr),
        "hi_test": Dataset.from_pandas(test_hi),
        "th_test": Dataset.from_pandas(test_th)
    }

    return train_dataset, dev_dataset, test_dataset, non_en_dev_datasets, non_en_test_datasets


# Preprocess the datasets - for T5, we need separate inputs and labels
def preprocess_function(examples):
    # For T5, we use a task prefix
    inputs = ["translate Utterance to Logical Form: " + utterance for utterance in examples["utterance"]]
    targets = examples["dcp_form"]
    
    # Tokenize inputs
    model_inputs = tokenizer(
        inputs, 
        padding="max_length", 
        truncation=True, 
        max_length=128,
        return_tensors=None  # Return Python lists, not tensors
    )
    
    # Tokenize targets 
    with tokenizer.as_target_tokenizer():
        labels = tokenizer(
            targets,
            padding="max_length",
            truncation=True,
            max_length=128,
            return_tensors=None
        )
    
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


# Define a function to evaluate exact match accuracy
def evaluate_exact_match(model, eval_dataset, tokenizer, raw_dataset):
    model.eval()
    
    # Batch size
    batch_size = 32
    
    # Fix the collate function to handle the dataset format correctly
    def collate_fn(batch):
        return {
            'input_ids': torch.tensor([item['input_ids'] for item in batch]),
            'attention_mask': torch.tensor([item['attention_mask'] for item in batch])
        }
    
    dataloader = DataLoader(
        eval_dataset, 
        batch_size=batch_size,
        collate_fn=collate_fn,
        shuffle=False
    )
    
    all_utterances = []
    all_preds = []
    all_refs = []
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(dataloader, desc="Evaluating")):
            # Calculate indices for raw dataset
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(raw_dataset))
            current_raw_indices = list(range(start_idx, end_idx))
            
            # Safeguard to ensure we don't exceed dataset bounds
            if not current_raw_indices:
                continue
                
            # Create input prompts for T5
            input_texts = [
                "translate Utterance to Logical Form: " + raw_dataset[i]["utterance"]
                for i in current_raw_indices
            ]
            utterances = [raw_dataset[i]["utterance"] for i in current_raw_indices]
            all_utterances.extend(utterances)
            
            # Handle potential empty batch
            if not input_texts:
                continue
                
            # Tokenize inputs for T5
            inputs = tokenizer(
                input_texts, 
                return_tensors="pt", 
                padding="max_length",
                max_length=128,
                truncation=True
            ).to(model.device)
            
            try:
                # Set up generation parameters
                generation_kwargs = {
                    'input_ids': inputs.input_ids,
                    'attention_mask': inputs.attention_mask,
                    'max_length': 128,
                    'num_return_sequences': 1,
                    'do_sample': False  # Use greedy decoding for stability
                }
                
                # Generate with configured parameters
                outputs = model.generate(**generation_kwargs)
                
                # Process outputs
                for i, output in enumerate(outputs):
                    pred = tokenizer.decode(output, skip_special_tokens=True)
                    all_preds.append(pred)
                    
                    # Get reference logical forms
                    if i < len(current_raw_indices):  # Safety check
                        ref_idx = current_raw_indices[i]
                        all_refs.append(raw_dataset[ref_idx]["dcp_form"])
            
            except RuntimeError as e:
                print(f"Error during generation for batch {batch_idx}: {e}")
                continue
    
    # Calculate exact match - handle cases with no predictions
    if not all_preds or not all_refs:
        print("Warning: No predictions or references collected!")
        return {"exact_match": 0.0}
        
    # Make sure predictions and references are same length
    min_len = min(len(all_preds), len(all_refs))
    all_preds = all_preds[:min_len]
    all_refs = all_refs[:min_len]
    
    exact_matches = sum(1 for pred, ref in zip(all_preds, all_refs) if pred.strip() == ref.strip())
    accuracy = exact_matches / len(all_preds) if all_preds else 0

    # calculate BLEU score
    BLEUscores = [nltk.translate.bleu_score.sentence_bleu([reference], hypothesis) for reference, hypothesis in zip(all_refs, all_preds)]
    BLEUscore = sum(BLEUscores) / len(BLEUscores)
    
    # Print some example predictions
    print("\nSample predictions:")
    for i in range(min(5, len(all_preds))):
        print(f"Pred: {all_preds[i]}")
        print(f"Ref:  {all_refs[i]}")
        print(f"Match: {all_preds[i].strip() == all_refs[i].strip()}")
        print("-" * 50)
    
    return {
        "exact_match": accuracy,
        "BLEUscore": BLEUscore,
        "all_utterances": all_utterances,
        "all_preds": all_preds,
        "all_refs": all_refs
    }

# Create DataLoaders for training and evaluation
def create_dataloaders(tokenized_datasets, batch_size=4):
    dataloaders = {}
    
    # Add a collate function to ensure all batch elements are tensors
    def collate_fn(batch):
        return {
            key: torch.tensor([example[key] for example in batch])
            for key in batch[0].keys()
        }
    
    for split, dataset in tokenized_datasets.items():
        # Convert to PyTorch format (remove non-tensor fields)
        torch_dataset = dataset.select_columns(['input_ids', 'attention_mask', 'labels'])
        
        # Create DataLoader with collate_fn
        dataloaders[split] = DataLoader(
            torch_dataset,
            batch_size=batch_size,
            shuffle=(split == 'train'),  # Only shuffle training data
            pin_memory=True if device.type == "cuda" else False,
            collate_fn=collate_fn  # Add this line
        )
    return dataloaders


if __name__ == "__main__":
    # Enable external parameters with Argparse
    parser = argparse.ArgumentParser(description='Run SLM Seq2Seq training')
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs to train')
    parser.add_argument('--model_name', type=str, default="t5-base", help='which model to use')
    parser.add_argument('--debug', action='store_true', help='Run in debug mode with smaller datasets')
    parser.add_argument('--results_dir', type=str, default="./results/mtop/T5-fine-tune/", help='path to save results')
    
    
    args = parser.parse_args()
    EPOCHS = args.epochs
    model_name = args.model_name
    results_dir = args.results_dir
    train_dataset, dev_dataset, test_dataset, non_en_dev_datasets, non_en_test_datasets = load_mtop_dataset()
    datasets = {
        'train': train_dataset,
        'dev': dev_dataset,
        'test': test_dataset,
    }
    for dataset in non_en_dev_datasets:
        datasets[dataset] = non_en_dev_datasets[dataset]
    for dataset in non_en_test_datasets:
        datasets[dataset] = non_en_test_datasets[dataset]
    DEBUG_MODE = args.debug

    # If debug mode is enabled, slice the datasets
    if DEBUG_MODE:
        print("--- DEBUG MODE ENABLED: Using smaller datasets ---")
        debug_sample_size = 20
        for split in datasets:
            datasets[split] = datasets[split].select(range(min(debug_sample_size, len(datasets[split]))))

    # Print some information to verify
    for split, dataset in datasets.items():
        print(f"{split} dataset size: {len(dataset)}")
        print(f"{split} example: {dataset[0]}")
        print("-" * 50)

    # Load the model and tokenizer based on device
    if device.type == "cuda":
        # Running on server with GPU
        print("GPU detected - Loading model from server path...")
        model = T5ForConditionalGeneration.from_pretrained(f"/root/autodl-tmp/{model_name}").to(device)
        tokenizer = AutoTokenizer.from_pretrained(f"/root/autodl-tmp/{model_name}")
    else:
        # Running locally on CPU
        print("CPU detected - Loading model from local path...")
        model_path = "t5-small"  # Using smaller model for CPU
        
        model = T5ForConditionalGeneration.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)

    # Apply preprocessing
    tokenized_datasets = {
        split: dataset.map(preprocess_function, batched=True)
        for split, dataset in datasets.items()
    }

    batch_size = 4
    dataloaders = create_dataloaders(tokenized_datasets, batch_size)

    # Setup optimizer and learning rate scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.01)
    total_steps = len(dataloaders['train']) * EPOCHS  # NUM epochs
    if DEBUG_MODE:
        warmup_steps = 5
    else:
        warmup_steps = 100
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, 
        max_lr=5e-5,
        total_steps=total_steps,
        pct_start=warmup_steps/total_steps
    )

    # Training loop

    if device.type == "cuda":
        output_dir = f"/root/autodl-tmp/model"
    else:
        output_dir = f"./model"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)
    best_exact_match = -1.0
    best_BLEUscore = -1.0
    best_epoch = 0
    best_model_path = os.path.join(output_dir, "best_model")

    print("Starting training...")
    for epoch in range(EPOCHS):  # Number of epochs
        # Training
        model.train()
        train_loss = 0.0
        progress_bar = tqdm(dataloaders['train'], desc=f"Epoch {epoch+1}")
        
        for step, batch in enumerate(progress_bar):
            # Move batch to device
            batch = {k: v.to(device) for k, v in batch.items()}
            
            # Forward pass for T5 (much simpler)
            try:
                outputs = model(**batch)
                loss = outputs.loss
                
                # Backward pass
                loss.backward()
                
                # Update parameters
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
                # Update metrics
                train_loss += loss.item()
                progress_bar.set_postfix({"loss": loss.item()})
                
                # Log every 10 steps
                if step % 10 == 0:
                    print(f"Epoch: {epoch+1}, Step: {step}, Loss: {loss.item():.4f}")
            except Exception as e:
                print(f"Error at step {step}: {e}")
                # Print tensor statistics for debugging
                for k, v in batch.items():
                    if hasattr(v, 'shape'):
                        print(f"{k} shape: {v.shape}, dtype: {v.dtype}, min: {v.min().item()}, max: {v.max().item()}")
                # Skip this batch and continue
                continue
        
        # Calculate average training loss for the epoch
        avg_train_loss = train_loss / len(dataloaders['train'])
        print(f"Epoch {epoch+1} - Average training loss: {avg_train_loss:.4f}")
        
        # Evaluation
        print(f"Evaluating on dev set...")
        dev_metrics = evaluate_exact_match(
            model, 
            tokenized_datasets["dev"], 
            tokenizer, 
            datasets["dev"]
        )
        exact_match = dev_metrics["exact_match"]
        BLEUscore = dev_metrics["BLEUscore"]
        print(f"Dev set exact match: {exact_match:.4f}")
        print(f"Dev set BLEU score: {BLEUscore:.4f}")
        
        # Save best model
        if BLEUscore > best_BLEUscore:
            # Remove all files in the output directory
            print(output_dir)
            for file in os.listdir(output_dir):
                print(file)
                file_path = os.path.join(output_dir, file)
                if os.path.isfile(file_path):
                    os.remove(file_path)
                else:
                    # Use shutil for directories
                    shutil.rmtree(file_path)

            best_epoch = epoch+1
            best_exact_match = exact_match
            best_BLEUscore = BLEUscore
            model_path = best_model_path + f"_epoch-{epoch+1}"
            print(f"New best model with exact match: {best_exact_match:.4f}")
            model.save_pretrained(model_path)
            tokenizer.save_pretrained(model_path)
        
        # Evaluation Non-EN DEV
        print(f"Evaluating on non-en dev set...")
        
        for non_en_dev_set in ['de_dev', 'es_dev', 'fr_dev', 'hi_dev', 'th_dev']:
            non_en_dev_metrics = evaluate_exact_match(
                model, 
                tokenized_datasets[non_en_dev_set], 
                tokenizer, 
                datasets[non_en_dev_set]
            )
            exact_match = non_en_dev_metrics["exact_match"]
            BLEUscore = non_en_dev_metrics["BLEUscore"]
            print(f"Dev set {non_en_dev_set} exact match: {exact_match:.4f}")
            print(f"Dev set {non_en_dev_set} BLEU score: {BLEUscore:.4f}")

    # Load the best model for final evaluation
    print("Loading best model for test evaluation...")
    import os

    # Convert to absolute path
    absolute_best_model_path = os.path.abspath(best_model_path + f"_epoch-{best_epoch}")
    print(f"Loading model from absolute path: {absolute_best_model_path}")

    try:
        model = T5ForConditionalGeneration.from_pretrained(
            absolute_best_model_path,
            local_files_only=True,
            trust_remote_code=False,
            revision=None
        ).to(device)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Falling back to last checkpoint...")
        # Try loading the last epoch checkpoint instead
        last_epoch = 5  # Assuming 5 epochs as in your code
        fallback_path = os.path.abspath(os.path.join(output_dir, f"epoch-{last_epoch}"))
        print(f"Trying to load from: {fallback_path}")
        model = T5ForConditionalGeneration.from_pretrained(
            fallback_path,
            local_files_only=True,
            trust_remote_code=False,
            revision=None
        ).to(device)

    # Evaluate on test set
    print("Evaluating on test set...")
    final_metrics = evaluate_exact_match(
        model, 
        tokenized_datasets["test"], 
        tokenizer, 
        datasets["test"],
    )
    print(f"Test set exact match: {final_metrics['exact_match']:.4f}")

    # Evaluation Non-EN TEST
    print(f"Evaluating on non-en Test set...")
    
    for non_en_test_set in ['de_test', 'es_test', 'fr_test', 'hi_test', 'th_test']:
        non_en_test_metrics = evaluate_exact_match(
            model, 
            tokenized_datasets[non_en_test_set], 
            tokenizer, 
            datasets[non_en_test_set]
        )
        exact_match = non_en_test_metrics["exact_match"]
        BLEUscore = non_en_test_metrics["BLEUscore"]
        print(f"test set {non_en_test_set} exact match: {exact_match:.4f}")
        print(f"test set {non_en_test_set} BLEU score: {BLEUscore:.4f}")

    # Save the outputs of best dev and test results in one file
    with open(os.path.join(results_dir, f"best_performance_results.txt"), "w") as f:
        f.write("utterance\tgenerated\tgold\n")
        for utterance, generated, gold in zip(final_metrics["all_utterances"], final_metrics["all_preds"], final_metrics["all_refs"]):
            f.write(f"{utterance}\t{generated}\t{gold}\n")
        f.write(f"Best Epoch: {best_epoch}\n")
        f.write(f"Best dev exact match: {best_exact_match:.4f}\n")
        f.write(f"Best dev BLEU score: {best_BLEUscore:.4f}\n")
        f.write(f"Test exact match: {final_metrics['exact_match']:.4f}\n")
        f.write(f"Test BLEU score: {final_metrics['BLEUscore']:.4f}\n")
