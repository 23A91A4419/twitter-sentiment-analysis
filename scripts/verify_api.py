import requests
import sys

def verify_api():
    print("Verifying API...")
    url = "http://localhost:8000/predict"
    payload = {"text": "I love this product!"}
    
    try:
        response = requests.post(url, json=payload)
        if response.status_code == 200:
            data = response.json()
            print("Response:", data)
            if "sentiment" in data and "confidence" in data:
                print("API Verification PASSED")
            else:
                print("API Verification FAILED: Missing keys")
                sys.exit(1)
        else:
            print(f"API Verification FAILED: Status {response.status_code}")
            print(response.text)
            sys.exit(1)
    except Exception as e:
        print(f"API Verification FAILED: {e}")
        sys.exit(1)

if __name__ == "__main__":
    verify_api()
