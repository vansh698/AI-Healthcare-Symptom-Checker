from services.pinecone_service import PineconeService

print("Initializing Pinecone service...")

service = PineconeService()

if service.index is None:
    raise Exception("Pinecone connection failed!")

print("Pinecone connected successfully!")

embedding = service.generate_embedding(
    "Headache, fever and body pain"
)

print("Embedding dimensions:", len(embedding))

results = service.index.query(
    vector=embedding,
    top_k=3,
    include_metadata=True
)

print("Pinecone search successful!")
print("Number of matches:", len(results.matches))

print("All tests completed successfully!")