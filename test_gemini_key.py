import google.generativeai as genai
import os

# Key from app.py
GEMINI_API_KEY = "AIzaSyAFzSJE65H__th0hEADnCK24czgfLrSDdE"

genai.configure(api_key=GEMINI_API_KEY)

print("Checking available models for key ending in ...LrSDdE")
try:
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            print(f"- {m.name}")
except Exception as e:
    print(f"Error listing models: {e}")

# Try a simple generation with gemini-1.5-flash
print("\nTesting generation with gemini-1.5-flash...")
try:
    model = genai.GenerativeModel('gemini-1.5-flash')
    response = model.generate_content("Hello, are you working?")
    print(f"Response: {response.text}")
except Exception as e:
    print(f"Error generating content: {e}")
