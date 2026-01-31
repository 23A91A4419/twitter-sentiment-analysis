import os
import json
import pandas as pd
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from transformers import (
    AutoTokenizer, 
    AutoModelForSequenceClassification, 
    Trainer, 
    TrainingArguments, 
    DataCollatorWithPadding
)
from datasets import Dataset

import argparse

# Configuration
MODEL_NAME = "bert-base-uncased"
DATA_DIR = os.path.join("data", "processed")
OUTPUT_DIR = "model_output"
RESULTS_DIR = "results"
MAX_LENGTH = 128
BATCH_SIZE = 16
EPOCHS = 1

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Run with a small subset of data for verification")
    return parser.parse_args()

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, predictions, average='binary')
    acc = accuracy_score(labels, predictions)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def main():
    args = parse_args()

    print("Loading data...")
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    
    if args.quick:
        print("Quick mode enabled: Using small subset of data.")
        train_df = train_df.iloc[:50]
        test_df = test_df.iloc[:10]
    
    # Convert to Hugging Face Dataset
    train_dataset = Dataset.from_pandas(train_df)
    test_dataset = Dataset.from_pandas(test_df)

    print(f"Loading tokenizer: {MODEL_NAME}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_function(examples):
        return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=MAX_LENGTH)

    print("Tokenizing data...")
    tokenized_train = train_dataset.map(tokenize_function, batched=True)
    tokenized_test = test_dataset.map(tokenize_function, batched=True)

    # Rename label column if needed, or ensure it's correct. 
    # BERT expects 'labels'
    # The imdb dataset 'label' column is already 0/1.

    print("Loading model...")
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    training_args = TrainingArguments(
        output_dir=os.path.join(RESULTS_DIR, "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=2e-5,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        num_train_epochs=EPOCHS,
        weight_decay=0.01,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        logging_dir=os.path.join(RESULTS_DIR, "logs"),
        logging_steps=10,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_test,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    print("Starting training...")
    trainer.train()

    print("Evaluating...")
    eval_results = trainer.evaluate()

    # Save metrics.json
    metrics_path = os.path.join(RESULTS_DIR, "metrics.json")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    final_metrics = {
        "accuracy": eval_results["eval_accuracy"],
        "precision": eval_results["eval_precision"],
        "recall": eval_results["eval_recall"],
        "f1_score": eval_results["eval_f1"]
    }
    
    with open(metrics_path, "w") as f:
        json.dump(final_metrics, f, indent=2)
    
    print(f"Metrics saved to {metrics_path}")

    # Save run_summary.json
    summary_path = os.path.join(RESULTS_DIR, "run_summary.json")
    summary = {
        "hyperparameters": {
            "model_name": MODEL_NAME,
            "learning_rate": training_args.learning_rate,
            "batch_size": BATCH_SIZE,
            "num_epochs": EPOCHS
        },
        "final_metrics": {
            "accuracy": eval_results["eval_accuracy"],
            "f1_score": eval_results["eval_f1"]
        }
    }
    
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
        
    print(f"Run summary saved to {summary_path}")

    # Save final model artifacts
    print(f"Saving model artifacts to {OUTPUT_DIR}...")
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print("Model saved successfully.")

if __name__ == "__main__":
    main()
