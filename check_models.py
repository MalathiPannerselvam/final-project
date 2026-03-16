import google.generativeai as genai
import os

GEMINI_API_KEY = "AIzaSyAwup5kvtYLZz8_VlWzvR41T4X_8bEdr6U"
genai.configure(api_key=GEMINI_API_KEY)

print("Listing available models...")
try:
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            print(m.name)
except Exception as e:
    print(f"Error: {e}")
