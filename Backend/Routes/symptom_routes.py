
from fastapi import APIRouter, HTTPException, Depends, UploadFile, File, Form
from pydantic import BaseModel, Field
from typing import List, Optional

from services.database_service import DatabaseService
from services.llm_service import LLMService
from services.pinecone_service import PineconeService
from services.pdf_service import PDFService
from services.image_service import ImageService

from Routes.auth_routes import get_current_user
from models.user import User

import hashlib
import uuid
import logging
import traceback


logger = logging.getLogger(__name__)

router = APIRouter(
    prefix="/api/symptoms",
    tags=["symptoms"]
)


# --------------------------------------------------
# SERVICE INITIALIZATION
# --------------------------------------------------

_db_service = None
_llm_service = None
_pinecone_service = None


def get_db_service():
    global _db_service

    if _db_service is None:
        _db_service = DatabaseService()

    return _db_service


def get_llm_service():
    global _llm_service

    if _llm_service is None:
        _llm_service = LLMService()

    return _llm_service


def get_pinecone_service():
    global _pinecone_service

    if _pinecone_service is None:
        _pinecone_service = PineconeService()

    return _pinecone_service


def get_pdf_service():
    return PDFService()


def get_image_service():
    return ImageService()


# --------------------------------------------------
# REQUEST AND RESPONSE MODELS
# --------------------------------------------------

class SymptomRequest(BaseModel):
    """Request model for symptom analysis."""

    symptoms: str = Field(
        ...,
        min_length=1,
        description="User input symptoms"
    )

    user_id: Optional[str] = Field(
        None,
        description="Optional user identifier"
    )


class SymptomResponse(BaseModel):
    """Response model for symptom analysis."""

    query_id: str
    symptoms: str
    conditions: List[str]
    recommendations: List[str]
    severity: Optional[str] = None

    disclaimer: str = (
        "This information is for educational purposes only and is not "
        "a substitute for professional medical advice, diagnosis, or "
        "treatment. Always consult with a qualified healthcare provider."
    )


class HistoryResponse(BaseModel):
    """Response model for query history."""

    queries: List[dict]


# --------------------------------------------------
# 1. NORMAL SYMPTOM ANALYSIS
# --------------------------------------------------

@router.post("/analyze", response_model=SymptomResponse)
async def analyze_symptoms(
    request: SymptomRequest,
    current_user: User = Depends(get_current_user)
):

    print(
        f"\n🏥 Symptom analysis request from: {current_user.email}"
    )

    print(f"Symptoms: {request.symptoms[:100]}...")

    try:

        db_service = get_db_service()
        llm_service = get_llm_service()
        pinecone_service = get_pinecone_service()

        # Generate embedding
        embedding = pinecone_service.generate_embedding(
            request.symptoms
        )

        # Search similar symptoms
        similar_contexts = pinecone_service.search_similar_symptoms(
            embedding,
            top_k=3
        )

        context = []

        if similar_contexts:

            for ctx in similar_contexts:

                context.append(
                    f"Similar case: {ctx['symptoms']} - "
                    f"Conditions: {', '.join(ctx['conditions'])}"
                )

        # Generate analysis
        analysis = llm_service.generate_symptom_analysis(
            request.symptoms,
            context if context else None
        )

        # Save history
        query_id = db_service.save_symptom_history(
            user_id=current_user.id,
            symptoms=request.symptoms,
            severity=analysis.get("severity", "Unknown"),
            conditions=analysis["conditions"],
            recommendations=analysis["recommendations"]
        )

        # Add context to Pinecone
        if analysis["conditions"] and analysis["recommendations"]:

            try:

                pinecone_service.add_symptom_context(
                    symptoms=request.symptoms,
                    conditions=analysis["conditions"],
                    recommendations=analysis["recommendations"],
                    embedding=embedding
                )

            except Exception as e:

                logger.error(
                    f"Error adding symptom context to Pinecone: {e}"
                )

        return SymptomResponse(
            query_id=query_id or "no-id",
            symptoms=request.symptoms,
            conditions=analysis["conditions"],
            recommendations=analysis["recommendations"],
            severity=analysis.get("severity")
        )

    except Exception as e:

        logger.exception("[SYMPTOMS] Analysis failed")

        raise HTTPException(
            status_code=500,
            detail=f"Error analyzing symptoms: {str(e)}"
        )


# --------------------------------------------------
# 2. GET SYMPTOM HISTORY
# --------------------------------------------------

@router.get("/history", response_model=HistoryResponse)
async def get_history(
    user_id: Optional[str] = None,
    limit: int = 10
):

    try:

        db_service = get_db_service()

        queries = db_service.get_query_history(
            user_id=user_id,
            limit=limit
        )

        for query in queries:

            query["_id"] = str(query["_id"])

            if "timestamp" in query:

                query["timestamp"] = query["timestamp"].isoformat()

        return HistoryResponse(
            queries=queries
        )

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving history: {str(e)}"
        )


# --------------------------------------------------
# 3. GET SINGLE QUERY
# --------------------------------------------------

@router.get("/query/{query_id}")
async def get_query(query_id: str):

    try:

        db_service = get_db_service()

        query = db_service.get_query_by_id(query_id)

        if not query:

            raise HTTPException(
                status_code=404,
                detail="Query not found"
            )

        query["_id"] = str(query["_id"])

        if "timestamp" in query:

            query["timestamp"] = query["timestamp"].isoformat()

        return query

    except HTTPException:

        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Error retrieving query: {str(e)}"
        )


# --------------------------------------------------
# 4. IMAGE SYMPTOM ANALYSIS
# --------------------------------------------------

@router.post("/analyze-image", response_model=SymptomResponse)
async def analyze_image_symptoms(
    image: UploadFile = File(
        ...,
        description="Medical image (JPEG, PNG, WEBP)"
    ),
    symptoms: Optional[str] = Form(
        None,
        description="Optional text description of symptoms"
    ),
    current_user: User = Depends(get_current_user)
):

    print(
        f"\n📸 Image analysis request from: {current_user.email}"
    )

    print(f"Image: {image.filename}")
    print(f"Description: {symptoms or 'None'}")

    try:

        # Read uploaded image
        image_bytes = await image.read()

        if not image_bytes:

            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty."
            )

        # Basic image validation
        image_service = get_image_service()

        if not image_service.validate_image(image_bytes):

            raise HTTPException(
                status_code=400,
                detail="Invalid image file."
            )

        # Get image information
        image_info = image_service.get_image_info(
            image_bytes
        )

        # Determine actual MIME type
        mime_types = {
            "JPEG": "image/jpeg",
            "PNG": "image/png",
            "WEBP": "image/webp"
        }

        mime_type = mime_types.get(
            image_info["format"]
        )

        if not mime_type:

            raise HTTPException(
                status_code=400,
                detail=(
                    "Unsupported image format. "
                    "Please upload JPEG, PNG, or WEBP."
                )
            )

        # Get LLM service
        llm_service = get_llm_service()

        # MEDICAL IMAGE VALIDATION
        logger.info(
            "[IMAGE UPLOAD] Checking medical relevance..."
        )

        try:

            is_medical = llm_service.validate_medical_image(
                image_bytes,
                mime_type
            )

        except RuntimeError as e:

            logger.error(
                f"[IMAGE UPLOAD] Gemini validation failed: {str(e)}"
            )

            raise HTTPException(
                status_code=503,
                detail=(
                    "Image validation service is temporarily "
                    "unavailable. Please try again."
                )
            )

        if not is_medical:

            logger.warning(
                "[IMAGE UPLOAD] Non-medical image rejected."
            )

            raise HTTPException(
                status_code=400,
                detail=(
                    "Please upload a medical or healthcare-related "
                    "image. Random or unrelated images are not accepted."
                )
            )

        logger.info(
            "[IMAGE UPLOAD] Medical image accepted."
        )

        # Get remaining services
        db_service = get_db_service()
        pinecone_service = get_pinecone_service()

        # Existing Base64 conversion
        image_base64 = image_service.image_to_base64(
            image_bytes
        )

        # Prepare prompt
        image_prompt = (
            "Analyze this medically relevant image and provide "
            "possible conditions and recommendations."
        )

        if symptoms:

            image_prompt += (
                f"\n\nUser also provided this description: {symptoms}"
            )

        # Existing text-based RAG workflow
        analysis_text = (
            symptoms or "Medical image analysis requested"
        )

        embedding = pinecone_service.generate_embedding(
            analysis_text
        )

        similar_contexts = pinecone_service.search_similar_symptoms(
            embedding,
            top_k=3
        )

        context = []

        if similar_contexts:

            for ctx in similar_contexts:

                context.append(
                    f"Similar case: {ctx['symptoms']} - "
                    f"Conditions: {', '.join(ctx['conditions'])}"
                )

        # Generate analysis
        analysis = llm_service.generate_symptom_analysis(
            f"Image analysis: {image_prompt}",
            context if context else None
        )

        # Save history
        symptom_text = (
            symptoms or f"Image analysis of {image.filename}"
        )

        query_id = db_service.save_symptom_history(
            user_id=current_user.id,
            symptoms=symptom_text,
            severity=analysis.get("severity", "Unknown"),
            conditions=analysis["conditions"],
            recommendations=analysis["recommendations"],
            image_analysis=f"Validated medical image: {image.filename}",
            image_filename=image.filename
        )

        return SymptomResponse(
            query_id=query_id or "no-id",
            symptoms=(
                f"Image: {image.filename}"
                + (f" - {symptoms}" if symptoms else "")
            ),
            conditions=analysis["conditions"],
            recommendations=analysis["recommendations"],
            severity=analysis.get("severity")
        )

    except HTTPException:

        raise

    except Exception as e:

        logger.exception(
            "[IMAGE UPLOAD] Image analysis failed"
        )

        raise HTTPException(
            status_code=500,
            detail=f"Error analyzing image: {str(e)}"
        )


# --------------------------------------------------
# 5. PDF UPLOAD AND MEDICAL VALIDATION
# --------------------------------------------------

@router.post("/upload-pdf")
async def upload_pdf(
    pdf: UploadFile = File(
        ...,
        description="Medical PDF file"
    ),
    current_user: User = Depends(get_current_user)
):

    print(
        f"\n📄 PDF upload request from: {current_user.email}"
    )

    print(f"PDF: {pdf.filename}")

    try:

        logger.info("[PDF UPLOAD] Starting PDF upload.")

        # Validate filename
        if not pdf.filename:

            raise HTTPException(
                status_code=400,
                detail="No filename provided."
            )

        if not pdf.filename.lower().endswith(".pdf"):

            raise HTTPException(
                status_code=400,
                detail="File must be a PDF."
            )

        # Check content type
        if (
            pdf.content_type
            and pdf.content_type != "application/pdf"
        ):

            logger.warning(
                f"[PDF UPLOAD] Unexpected content type: "
                f"{pdf.content_type}"
            )

        # Read PDF bytes
        pdf_bytes = await pdf.read()

        if not pdf_bytes:

            raise HTTPException(
                status_code=400,
                detail="PDF file is empty."
            )

        # Verify PDF signature
        if not pdf_bytes.startswith(b"%PDF-"):

            raise HTTPException(
                status_code=400,
                detail="Invalid PDF file."
            )

        logger.info(
            f"[PDF UPLOAD] PDF size: {len(pdf_bytes)} bytes"
        )

        # Extract PDF text
        pdf_service = get_pdf_service()

        try:

            pdf_text = pdf_service.extract_text_from_pdf(
                pdf_bytes
            )

        except ValueError as e:

            logger.error(
                f"[PDF UPLOAD] Text extraction failed: {str(e)}"
            )

            raise HTTPException(
                status_code=400,
                detail=str(e)
            )

        if not pdf_text or not pdf_text.strip():

            raise HTTPException(
                status_code=400,
                detail="PDF contains no extractable text."
            )

        logger.info(
            f"[PDF UPLOAD] Extracted {len(pdf_text)} characters."
        )

        # MEDICAL PDF VALIDATION
        logger.info(
            "[PDF UPLOAD] Checking medical relevance..."
        )

        llm_service = get_llm_service()

        try:

            is_medical = llm_service.validate_medical_pdf(
                pdf_text
            )

        except RuntimeError as e:

            logger.error(
                f"[PDF UPLOAD] Gemini validation failed: {str(e)}"
            )

            raise HTTPException(
                status_code=503,
                detail=(
                    "PDF validation service is temporarily "
                    "unavailable. Please try again."
                )
            )

        if not is_medical:

            logger.warning(
                "[PDF UPLOAD] Non-medical PDF rejected."
            )

            raise HTTPException(
                status_code=400,
                detail=(
                    "This PDF does not appear to contain medical "
                    "or healthcare-related information. Please upload "
                    "a medical report, prescription, laboratory report, "
                    "or another healthcare document."
                )
            )

        logger.info(
            "[PDF UPLOAD] Medical PDF accepted."
        )

        # Chunk text only after validation
        chunks = pdf_service.chunk_text(
            pdf_text,
            chunk_size=1000,
            overlap=200
        )

        if not chunks:

            raise HTTPException(
                status_code=400,
                detail="No usable text chunks found in PDF."
            )

        logger.info(
            f"[PDF UPLOAD] Created {len(chunks)} chunks."
        )

        # Get services
        pinecone_service = get_pinecone_service()
        db_service = get_db_service()

        # Process chunks
        stored_chunks = 0
        pdf_id = str(uuid.uuid4())

        for i, chunk in enumerate(chunks):

            try:

                logger.info(
                    f"[PDF UPLOAD] Processing chunk {i + 1}/{len(chunks)}"
                )

                embedding = pinecone_service.generate_embedding(
                    chunk
                )

                chunk_id = f"{pdf_id}_chunk_{i}"

                pinecone_service.add_pdf_chunk(
                    chunk_text=chunk,
                    chunk_id=chunk_id,
                    pdf_name=pdf.filename,
                    embedding=embedding
                )

                stored_chunks += 1

                logger.info(
                    f"[PDF UPLOAD] Chunk {i + 1} stored."
                )

            except Exception as e:

                logger.error(
                    f"[PDF UPLOAD] Error storing chunk {i + 1}: {str(e)}"
                )

                logger.error(
                    traceback.format_exc()
                )

        logger.info(
            f"[PDF UPLOAD] Stored {stored_chunks}/{len(chunks)} chunks."
        )

        # Save PDF metadata
        try:

            db_service.save_symptom_history(
                user_id=current_user.id,
                symptoms=f"Uploaded medical document: {pdf.filename}",
                severity="Information",
                conditions=[
                    f"Processed {stored_chunks} text chunks"
                ],
                recommendations=[
                    "PDF content is now available for symptom analysis"
                ],
                pdf_name=pdf.filename
            )

        except Exception as e:

            logger.warning(
                f"[PDF UPLOAD] Could not save metadata: {str(e)}"
            )

        return {
            "message": "Medical PDF processed and stored successfully",
            "filename": pdf.filename,
            "chunks_processed": stored_chunks,
            "total_text_length": len(pdf_text)
        }

    except HTTPException:

        raise

    except ValueError as e:

        logger.error(
            f"[PDF UPLOAD] ValueError: {str(e)}"
        )

        raise HTTPException(
            status_code=400,
            detail=str(e)
        )

    except Exception as e:

        logger.exception(
            "[PDF UPLOAD] Unexpected error"
        )

        raise HTTPException(
            status_code=500,
            detail=f"Error processing PDF: {str(e)}"
        )


# --------------------------------------------------
# 6. SYMPTOM ANALYSIS WITH PDF RAG
# --------------------------------------------------

@router.post(
    "/analyze-with-pdf",
    response_model=SymptomResponse
)
async def analyze_symptoms_with_pdf_rag(
    request: SymptomRequest,
    current_user: User = Depends(get_current_user)
):

    print(
        f"\n📚 PDF-enhanced analysis request from: "
        f"{current_user.email}"
    )

    print(f"Symptoms: {request.symptoms[:100]}...")

    try:

        db_service = get_db_service()
        llm_service = get_llm_service()
        pinecone_service = get_pinecone_service()

        # Generate embedding
        query_embedding = pinecone_service.generate_embedding(
            request.symptoms
        )

        # Search PDF content
        pdf_contexts = pinecone_service.search_pdf_content(
            query_embedding,
            top_k=5
        )

        # Search similar symptoms
        symptom_contexts = pinecone_service.search_similar_symptoms(
            query_embedding,
            top_k=3
        )

        # Combine contexts
        context = []

        if pdf_contexts:

            context.append(
                "Relevant information from medical documents:"
            )

            for pdf_ctx in pdf_contexts:

                context.append(
                    f"- {pdf_ctx['text']} "
                    f"(from {pdf_ctx['pdf_name']})"
                )

        if symptom_contexts:

            context.append("\nSimilar cases:")

            for ctx in symptom_contexts:

                context.append(
                    f"- {ctx['symptoms']} - "
                    f"Conditions: {', '.join(ctx['conditions'])}"
                )

        # Generate analysis
        analysis = llm_service.generate_symptom_analysis(
            request.symptoms,
            context if context else None
        )

        # Save history
        query_id = db_service.save_symptom_history(
            user_id=current_user.id,
            symptoms=request.symptoms,
            severity=analysis.get("severity", "Unknown"),
            conditions=analysis["conditions"],
            recommendations=analysis["recommendations"],
            image_analysis="Enhanced with PDF content from knowledge base"
        )

        return SymptomResponse(
            query_id=query_id or "no-id",
            symptoms=request.symptoms,
            conditions=analysis["conditions"],
            recommendations=analysis["recommendations"],
            severity=analysis.get("severity")
        )

    except Exception as e:

        logger.exception(
            "[PDF RAG] Symptom analysis failed"
        )

        raise HTTPException(
            status_code=500,
            detail=(
                "Error analyzing symptoms with PDF RAG: "
                f"{str(e)}"
            )
        )
