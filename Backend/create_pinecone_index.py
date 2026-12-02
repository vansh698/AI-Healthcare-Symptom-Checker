
import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

api_key = os.getenv("PINECONE_API")

if not api_key:
    raise ValueError("Pinecone API key not found!")

pc = Pinecone(api_key=api_key)

index_name = "healthcare-symptom-checker"

pc.create_index(
    name=index_name,
    dimension=384,
    metric="cosine",
    spec=ServerlessSpec(
        cloud="aws",
        region="us-east-1"
    )
)

print("Index created successfully!")

description = pc.describe_index(index_name)

print("Index Name:", description.name)
print("Dimensions:", description.dimension)
print("Host:", description.host)
