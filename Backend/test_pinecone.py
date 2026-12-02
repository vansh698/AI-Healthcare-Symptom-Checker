
import os
from dotenv import load_dotenv
from pinecone import Pinecone

# Load environment variables from Backend/.env
load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

api_key = os.getenv("PINECONE_API")
index_name = os.getenv("PINECONE_INDEX")

# Check environment variables
print("API Key found:", bool(api_key))
print("Index Name:", index_name)

if not api_key:
    raise ValueError("PINECONE_API not found in .env file")

if not index_name:
    raise ValueError("PINECONE_INDEX not found in .env file")

# Connect to Pinecone
pc = Pinecone(api_key=api_key)

description = pc.describe_index(index_name)

print("\nPinecone connected successfully!")
print("Index:", description.name)
print("Host:", description.host)
print("Index Dimensions:", description.dimension)