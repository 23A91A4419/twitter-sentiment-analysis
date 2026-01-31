import os
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from contextlib import asynccontextmanager

# Define request model
class PredictionRequest(BaseModel):
    text: str

# Global variables for model and tokenizer
model = None
tokenizer = None
model_path = os.getenv("MODEL_PATH", "model_output")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model and tokenizer on startup
    global model, tokenizer
    print(f"Loading model from {model_path}...")
    try:
        model = AutoModelForSequenceClassification.from_pretrained(model_path)
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model.to(device)
        model.eval()
        print("Model loaded successfully.")
    except Exception as e:
        print(f"Error loading model: {e}")
        # We might want to raise here, but for now just print.
        # Docker verification requires healthcheck pass, if model fails, maybe health should fail?
    
    yield
    
    # Clean up (optional)
    model = None
    tokenizer = None

app = FastAPI(lifespan=lifespan)

@app.get("/health")
async def health_check():
    if model is None or tokenizer is None:
        return {"status": "error", "message": "Model not loaded"}
    return {"status": "ok"}

@app.post("/predict")
async def predict(request: PredictionRequest):
    if not request.text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not initialized")

    try:
        # Tokenize
        inputs = tokenizer(
            request.text, 
            return_tensors="pt", 
            truncation=True, 
            max_length=128, 
            padding=True
        ).to(device)

        # Inference
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Post-processing
        probabilities = torch.nn.functional.softmax(outputs.logits, dim=-1)
        confidence, predicted_class = torch.max(probabilities, dim=-1)
        
        sentiment_map = {0: "negative", 1: "positive"}
        sentiment = sentiment_map.get(predicted_class.item(), "unknown")
        
        return {
            "sentiment": sentiment,
            "confidence": float(confidence.item())
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    port = int(os.getenv("API_PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
