import os
import pandas as pd
from datasets import load_dataset
import re

def clean_text(text):
    """
    Basic text cleaning: remove HTML tags, etc.
    """
    # Remove HTML tags
    text = re.sub('<.*?>', '', text)
    # Remove special characters and extra spaces (optional, keep minimal for BERT)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess_data():
    print("Loading IMDB dataset...")
    # Load IMDB dataset from Hugging Face
    dataset = load_dataset("imdb")
    
    # Convert to pandas DataFrames
    train_df = pd.DataFrame(dataset['train'])
    test_df = pd.DataFrame(dataset['test'])
    
    print("Cleaning text...")
    # Apply cleaning
    train_df['text'] = train_df['text'].apply(clean_text)
    test_df['text'] = test_df['text'].apply(clean_text)
    
    # Ensure processed directory exists
    output_dir = os.path.join("data", "processed")
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Saving processed data to {output_dir}...")
    # Save to CSV
    train_df.to_csv(os.path.join(output_dir, "train.csv"), index=False)
    test_df.to_csv(os.path.join(output_dir, "test.csv"), index=False)
    
    print("Preprocessing complete!")

if __name__ == "__main__":
    preprocess_data()
