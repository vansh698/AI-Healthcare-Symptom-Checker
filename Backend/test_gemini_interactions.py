
from google import genai
from config import Config
import time
import traceback

print("Testing Gemini Interactions API...", flush=True)

client = None

try:
    if not Config.GEMINI_KEY:
        raise ValueError("GEMINI_KEY is missing in config.")

    print("Creating Gemini client...", flush=True)

    client = genai.Client(api_key=Config.GEMINI_KEY)

    print("Sending request to Gemini 3.5 Flash-Lite...", flush=True)

    start = time.time()

    response = client.interactions.create(
        model="gemini-3.5-flash-lite",
        input="Reply with exactly: GEMINI CONNECTION SUCCESSFUL",
        timeout=30,
        automatic_continuation=False
    )

    elapsed = time.time() - start

    print("\nResponse:", response.output_text, flush=True)
    print(f"Time taken: {elapsed:.2f} seconds", flush=True)

except Exception as e:
    print("\nGemini API Error:", repr(e), flush=True)
    traceback.print_exc()

finally:
    if client:
        client.close()

    print("\nTest finished.", flush=True)
