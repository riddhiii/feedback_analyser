
import os
from dotenv import load_dotenv
from groq import Groq


# Load environment variables from .env
load_dotenv()

# Retrieve the API key
api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")

# Create Groq client
client = Groq(api_key=api_key)

# Send a test request
response = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[
        {
            "role": "system",
            "content": "You are a helpful AI assistant."
        },
        {
            "role": "user",
            "content": "Explain customer feedback analysis in two sentences."
        }
    ],
    temperature=0.3,
    max_completion_tokens=200
)

# Print the generated response
print("\nGroq API connection successful!")
print(response.choices[0].message.content)
