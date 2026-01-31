Twitter Sentiment Analysis API using DistilBERT

A complete end-to-end MLOps project that fine-tunes a Transformer-based model for sentiment analysis and deploys it as a production-ready REST API with a simple web interface.
The system is fully containerized using Docker and orchestrated with docker-compose.

📌 Project Overview

This project performs sentiment analysis on text data (tweets/reviews) using a fine-tuned DistilBERT model.
It demonstrates the full machine learning lifecycle:

Data preprocessing

Model fine-tuning with Hugging Face

Model evaluation and experiment tracking

REST API deployment using FastAPI

Web UI using Streamlit

Docker-based deployment

🎯 Objectives

Apply transfer learning using Transformer models

Build a scalable sentiment analysis service

Learn real-world ML deployment practices

Implement MLOps concepts like experiment tracking and reproducibility

🧠 Model Choice

DistilBERT (distilbert-base-uncased) was chosen instead of full BERT because:

⚡ Faster inference speed

💾 Lower memory footprint

📉 Minimal accuracy drop (~3–5%)

✅ Better suited for real-time APIs

This makes it ideal for deployment scenarios where latency and cost matter.

📂 Project Structure
.
├── data/
│   ├── raw/                  # Raw dataset (optional)
│   ├── processed/            # Processed train/test CSVs
│   └── unseen/               # Input for batch prediction
│
├── model_output/             # Fine-tuned model artifacts (generated)
├── results/                  # Metrics, predictions, run summaries
│
├── scripts/
│   ├── preprocess.py         # Data preprocessing
│   ├── train.py              # Model fine-tuning & evaluation
│   ├── batch_predict.py      # Batch inference
│   └── verify_api.py         # API verification
│
├── src/
│   ├── api.py                # FastAPI backend
│   └── ui.py                 # Streamlit UI
│
├── tests/
│   └── test_api.py           # API tests
│
├── Dockerfile.api
├── Dockerfile.ui
├── docker-compose.yml
├── requirements.txt
├── requirements_ui.txt
├── .env.example
├── .gitignore
└── README.md

⚙️ Environment Variables

Create a .env file based on .env.example.

API_PORT=8000
MODEL_PATH=/app/model_output
API_URL=http://api:8000

🧹 Step 1: Data Preprocessing

Preprocess and split the dataset into training and testing sets.

python scripts/preprocess.py


Output:

data/processed/train.csv

data/processed/test.csv

Each CSV contains:

text,label

🏋️ Step 2: Model Training & Evaluation

Fine-tune DistilBERT on the processed dataset.

python scripts/train.py

Outputs

Model artifacts: model_output/

Evaluation metrics: results/metrics.json

Experiment summary: results/run_summary.json

Metrics Schema
{
  "accuracy": 0.91,
  "precision": 0.90,
  "recall": 0.92,
  "f1_score": 0.91
}


⚠️ model_output/ is not committed to Git due to size.
Run the training script before building Docker images.

🚀 Step 3: Run with Docker

Start both API and UI services using Docker Compose.

docker-compose up --build

Services
Service	URL
API Docs	http://localhost:8000/docs

Health Check	http://localhost:8000/health

UI	http://localhost:8501
🔌 API Endpoints
✅ Health Check
GET /health


Response

{ "status": "ok" }

🔍 Sentiment Prediction
POST /predict


Request

{
  "text": "I love this product!"
}


Response

{
  "sentiment": "positive",
  "confidence": 0.98
}

📊 Step 4: Batch Prediction

Run sentiment analysis on a CSV file.

python scripts/batch_predict.py \
  --input-file data/unseen/predict_data.csv \
  --output-file results/predictions.csv


Output columns added:

predicted_sentiment

confidence

🖥️ Web Interface

The Streamlit UI allows users to:

Enter text

Submit for analysis

View sentiment & confidence instantly

The UI communicates with the FastAPI backend internally.

🧪 Testing

Run API tests:

pytest tests/

📈 Scaling & Deployment Considerations

For large-scale traffic (e.g., 1M requests/day):

Enable batch inference

Use GPU-backed inference servers

Deploy with Kubernetes + auto-scaling

Add caching (Redis) for repeated queries

🔐 Security & Best Practices

Environment variables used for configuration

No secrets committed to Git

Model loaded once at API startup

Clean separation of concerns

📚 Tech Stack

NLP: Hugging Face Transformers

Model: DistilBERT

API: FastAPI

UI: Streamlit

ML: PyTorch

Data: Pandas

Deployment: Docker, Docker Compose

✅ Conclusion

This project demonstrates a production-grade sentiment analysis system with strong emphasis on ML engineering, deployment, and reproducibility.
It closely mirrors how ML models are built and served in real-world applications.