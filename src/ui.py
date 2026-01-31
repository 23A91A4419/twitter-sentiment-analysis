import streamlit as st
import requests
import os
import json

# Configuration
API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Twitter Sentiment Analysis", page_icon="🐦")

st.title("🐦 Twitter Sentiment Analysis")
st.markdown("Enter a tweet or any text below to analyze its sentiment using our BERT-based model.")

# Text input
text_input = st.text_area("Enter text:", height=150)

if st.button("Analyze Sentiment"):
    if text_input.strip():
        with st.spinner("Analyzing..."):
            try:
                # Prepare payload
                payload = {"text": text_input}
                
                # Make request to API
                # In Docker, we might need to talk to the 'api' service hostname if running inside container
                # But for browser side, Streamlit runs on server and talks to API.
                # If these are separate services in docker-compose, UI calls API.
                # If we access from browser, we just see UI.
                
                response = requests.post(f"{API_URL}/predict", json=payload)
                
                if response.status_code == 200:
                    result = response.json()
                    sentiment = result.get("sentiment")
                    confidence = result.get("confidence")
                    
                    st.success("Analysis Complete!")
                    
                    # Display results
                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Sentiment", sentiment.upper())
                    with col2:
                        st.metric("Confidence", f"{confidence:.2%}")
                        
                    # Custom coloring
                    if sentiment == "positive":
                        st.balloons()
                    
                else:
                    st.error(f"Error: {response.status_code} - {response.text}")
            except Exception as e:
                st.error(f"Connection Error: {e}")
    else:
        st.warning("Please enter some text to analyze.")

# Sidebar info
st.sidebar.header("About")
st.sidebar.info(
    "This application uses a fine-tuned BERT model to classify text sentiment as Positive or Negative."
)
st.sidebar.markdown("---")
st.sidebar.markdown("Checking API Status...")
try:
    health = requests.get(f"{API_URL}/health", timeout=2)
    if health.status_code == 200:
        st.sidebar.success("API Online ✅")
    else:
        st.sidebar.error("API Offline ❌")
except:
    st.sidebar.error("API Offline ❌")
