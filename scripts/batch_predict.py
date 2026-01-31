import os
import argparse
import pandas as pd
import requests
import sys

def batch_predict(input_file, output_file, api_url):
    print(f"Reading input file: {input_file}")
    try:
        df = pd.read_csv(input_file)
    except Exception as e:
        print(f"Error reading input file: {e}")
        sys.exit(1)

    if 'text' not in df.columns:
        print("Error: Input CSV must contain a 'text' column.")
        sys.exit(1)

    print(f"Processing {len(df)} records...")
    
    predictions = []
    
    for index, row in df.iterrows():
        text = row['text']
        try:
            response = requests.post(
                f"{api_url}/predict", 
                json={"text": text},
                timeout=10
            )
            if response.status_code == 200:
                result = response.json()
                predictions.append({
                    "predicted_sentiment": result.get("sentiment"),
                    "confidence": result.get("confidence")
                })
            else:
                print(f"Row {index} failed: {response.text}")
                predictions.append({
                    "predicted_sentiment": "error",
                    "confidence": 0.0
                })
        except Exception as e:
            print(f"Row {index} error: {e}")
            predictions.append({
                "predicted_sentiment": "error",
                "confidence": 0.0
            })
            
    # Combine results
    pred_df = pd.DataFrame(predictions)
    result_df = pd.concat([df, pred_df], axis=1)
    
    # Ensure output directory exists
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    
    print(f"Saving predictions to {output_file}")
    result_df.to_csv(output_file, index=False)
    print("Done.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch prediction using Sentiment Analysis API")
    parser.add_argument("--input_file", required=True, help="Path to input CSV file")
    parser.add_argument("--output_file", required=True, help="Path to output CSV file")
    parser.add_argument("--api_url", default="http://localhost:8000", help="API URL (default: http://localhost:8000)")
    
    args = parser.parse_args()
    
    batch_predict(args.input_file, args.output_file, args.api_url)
