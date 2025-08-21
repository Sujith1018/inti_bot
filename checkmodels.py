import google.generativeai as genai
import os
from dotenv import load_dotenv

print("--- Script started ---") # ADD THIS LINE

load_dotenv() # Load variables from .env file
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    print("Error: GOOGLE_API_KEY not found in your .env file or is empty.") # Modified message
    exit()

genai.configure(api_key=GOOGLE_API_KEY)

print("\nAvailable Gemini models for text generation:")
for m in genai.list_models():
    if "generateContent" in m.supported_generation_methods:
        print(f"- {m.name} (supports generateContent)")
    else:
        print(f"- {m.name} (DOES NOT support generateContent)")

print("--- Script finished ---") # ADD THIS LINE