
from pinecone import Pinecone, ServerlessSpec
from typing import List, Dict
from config import Config
import hashlib
import logging

logger = logging.getLogger(__name__)


class PineconeService:
    """Service class for Pinecone vector database operations (RAG)"""

    EMBEDDING_MODEL = "all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION = 384

    def __init__(self):
        """Initialize Pinecone client and embedding model connection."""
        self.pc = Pinecone(api_key=Config.PINECONE_API)
        self.index_name = Config.PINECONE_INDEX
        self.index = None
        self._embedding_model = None

        self._initialize_index()

    def _initialize_index(self):
        """Initialize or connect to Pinecone index."""

        try:
            existing_indexes = [
                idx.name for idx in self.pc.list_indexes()
            ]

            if self.index_name in existing_indexes:
                temp_index = self.pc.Index(self.index_name)
                description = self.pc.describe_index(self.index_name)
                
                index_dimension = description.dimension

                if index_dimension != self.EMBEDDING_DIMENSION:
                    raise ValueError(
                        f"Pinecone dimension mismatch: "
                        f"Expected {self.EMBEDDING_DIMENSION}, "
                        f"got {index_dimension}. "
                        "Please recreate the index with 384 dimensions."
                    )

            else:
                print("Creating new Pinecone index...")

                self.pc.create_index(
                    name=self.index_name,
                    dimension=self.EMBEDDING_DIMENSION,
                    metric="cosine",
                    spec=ServerlessSpec(
                        cloud="aws",
                        region="us-east-1"
                    )
                )

                print("Pinecone index created successfully!")

            self.index = self.pc.Index(self.index_name)

            print(
                f"Successfully connected to Pinecone index: "
                f"{self.index_name}"
            )

        except Exception as e:
            logger.exception("Error initializing Pinecone")
            print(f"Error initializing Pinecone: {e}")
            self.index = None
            raise

    def _validate_embedding(self, embedding: List[float]):
        """Ensure embedding has the correct dimension."""

        if len(embedding) != self.EMBEDDING_DIMENSION:
            raise ValueError(
                f"Expected {self.EMBEDDING_DIMENSION} dimensions, "
                f"but received {len(embedding)}."
            )

    def add_symptom_context(
        self,
        symptoms: str,
        conditions: List[str],
        recommendations: List[str],
        embedding: List[float]
    ):
        """Add symptom context to Pinecone for RAG."""

        if not self.index:
            return

        try:
            self._validate_embedding(embedding)

            symptom_id = hashlib.md5(
                symptoms.encode()
            ).hexdigest()

            metadata = {
                "symptoms": symptoms,
                "conditions": ",".join(conditions),
                "recommendations": ",".join(recommendations),
                "type": "symptom"
            }

            self.index.upsert(
                vectors=[{
                    "id": symptom_id,
                    "values": embedding,
                    "metadata": metadata
                }]
            )

        except Exception as e:
            logger.exception("Error adding symptom context to Pinecone")
            raise

    def add_pdf_chunk(
        self,
        chunk_text: str,
        chunk_id: str,
        pdf_name: str,
        embedding: List[float]
    ):
        """Add PDF chunk to Pinecone for RAG."""

        if not self.index:
            logger.warning("Pinecone index not available.")
            return

        try:
            self._validate_embedding(embedding)

            metadata = {
                "text": chunk_text[:500],
                "pdf_name": pdf_name,
                "type": "pdf",
                "chunk_id": chunk_id
            }

            logger.info(
                f"Adding PDF chunk: {chunk_id}, "
                f"dimension: {len(embedding)}"
            )

            self.index.upsert(
                vectors=[{
                    "id": chunk_id,
                    "values": embedding,
                    "metadata": metadata
                }]
            )

            logger.info(f"PDF chunk {chunk_id} added successfully.")

        except Exception as e:
            logger.exception("Error adding PDF chunk to Pinecone")
            raise

    def search_pdf_content(
        self,
        query_embedding: List[float],
        top_k: int = 5
    ) -> List[Dict]:
        """Search for relevant PDF content in Pinecone."""

        if not self.index:
            return []

        try:
            self._validate_embedding(query_embedding)

            results = self.index.query(
                vector=query_embedding,
                top_k=top_k,
                include_metadata=True
            )

            contexts = []

            for match in results.matches:
                if match.metadata and match.metadata.get("type") == "pdf":
                    contexts.append({
                        "text": match.metadata.get("text", ""),
                        "pdf_name": match.metadata.get("pdf_name", ""),
                        "score": match.score
                    })

            return contexts

        except Exception as e:
            logger.exception("Error searching PDF content")
            return []

    def search_similar_symptoms(
        self,
        embedding: List[float],
        top_k: int = 3
    ) -> List[Dict]:
        """Search for similar symptoms in Pinecone."""

        if not self.index:
            return []

        try:
            self._validate_embedding(embedding)

            results = self.index.query(
                vector=embedding,
                top_k=top_k,
                include_metadata=True
            )

            contexts = []

            for match in results.matches:
                if match.metadata and match.metadata.get("type") == "symptom":
                    contexts.append({
                        "symptoms": match.metadata.get("symptoms", ""),
                        "conditions": match.metadata.get(
                            "conditions", ""
                        ).split(","),
                        "recommendations": match.metadata.get(
                            "recommendations", ""
                        ).split(","),
                        "score": match.score
                    })

            return contexts

        except Exception as e:
            logger.exception("Error searching similar symptoms")
            return []

    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate 384-dimensional embeddings using
        all-MiniLM-L6-v2.
        """

        logger.info(
            f"Generating embedding for text "
            f"(length: {len(text)} characters)"
        )

        try:
            from sentence_transformers import SentenceTransformer

            # Load model only once
            if self._embedding_model is None:
                logger.info(
                    f"Loading embedding model: {self.EMBEDDING_MODEL}"
                )

                self._embedding_model = SentenceTransformer(
                    self.EMBEDDING_MODEL
                )

                logger.info("Embedding model loaded successfully.")

            # Generate embedding
            embedding = self._embedding_model.encode(
                text,
                convert_to_numpy=True
            ).tolist()

            self._validate_embedding(embedding)

            logger.info(
                f"Embedding generated successfully: "
                f"{len(embedding)} dimensions"
            )

            return embedding

        except ImportError as e:
            logger.error(
                "sentence-transformers is not installed. "
                "Run: pip install sentence-transformers"
            )
            raise

        except Exception as e:
            logger.exception("Error generating embedding")
            raise
