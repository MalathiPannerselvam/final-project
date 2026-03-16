import sys
import os

# Ensure we can import from the current directory
sys.path.append(os.getcwd())

print("⏳ Importing app (this may take a moment to load models)...")
try:
    from app import get_chat_response, tourist_df
    print(f"✅ App imported. Knowledge base size: {len(tourist_df)}")

    # Test Cases
    queries = [
        "What is famous in Madurai?",
        "Tell me about food in Ooty",
        "Is it safe in Coimbatore?", # Should find safe info
        "Where can I find hotels in Chennai?",
        "What is specifically famous in London?" # Should fail/fallback
    ]

    print("\n--- STARTING RAG TESTS ---\n")

    for q in queries:
        print(f"❓ User: {q}")
        response = get_chat_response(q)
        print(f"🤖 Bot: {response}")
        print("-" * 30)

except ImportError as e:
    print(f"❌ Import Error: {e}")
except Exception as e:
    print(f"❌ Error: {e}")
