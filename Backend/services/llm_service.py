from google import genai
from langgraph.graph import StateGraph, END
from typing import List, Dict, Optional, TypedDict
from pydantic import BaseModel, Field
from config import Config

import logging
import json
import re
import time
import base64

logger = logging.getLogger(__name__)


# Structured symptom analysis response
class SymptomAnalysis(BaseModel):
    conditions: List[str] = Field(
        description="Possible medical conditions, not confirmed diagnoses"
    )

    recommendations: List[str] = Field(
        description="Practical health recommendations"
    )

    severity_assessment: str = Field(
        description="mild, moderate, severe, or unable to assess"
    )


# LangGraph state
class SymptomAnalysisState(TypedDict):
    symptoms: str
    context: Optional[List[str]]
    analysis: Optional[SymptomAnalysis]
    error: Optional[str]


class LLMService:

    def __init__(self):

        if not Config.GEMINI_KEY:
            raise ValueError("GEMINI_KEY is missing.")

        self.client = genai.Client(
            api_key=Config.GEMINI_KEY
        )

        self.model = "gemini-3.5-flash-lite"

        self.graph = self._build_graph()

        logger.info(
            "[LLM] Gemini 3.5 Flash-Lite initialized successfully"
        )

    # --------------------------------------------------
    # MEDICAL IMAGE VALIDATION
    # --------------------------------------------------

    def validate_medical_image(
        self,
        image_bytes: bytes,
        mime_type: str
    ) -> bool:
        """
        Check whether an uploaded image is medically relevant.

        Returns True only when Gemini classifies the image as MEDICAL.
        Raises RuntimeError if Gemini validation fails.
        """

        try:

            if not image_bytes:
                return False

            allowed_types = [
                "image/jpeg",
                "image/png",
                "image/webp"
            ]

            if mime_type not in allowed_types:
                logger.warning(
                    f"[LLM] Unsupported image MIME type: {mime_type}"
                )
                return False

            image_base64 = base64.b64encode(
                image_bytes
            ).decode("utf-8")

            prompt = """
You are an image classification system for a healthcare application.

Examine the uploaded image and decide whether it is genuinely
related to medical or healthcare information.

MEDICAL examples:
- Medical scans such as X-rays, CT scans, and MRI scans
- Medical reports, prescriptions, and laboratory reports
- Images of visible skin conditions, wounds, rashes, or injuries
- Medical diagrams and anatomical illustrations
- Healthcare-related clinical documents

NON_MEDICAL examples:
- Landscapes, scenery, and nature
- Animals and pets
- Food and drinks
- Cars, buildings, and objects
- Selfies and ordinary portraits
- Memes, cartoons, and unrelated screenshots
- Any image without a meaningful medical or healthcare connection

Important:
- Do not classify an image as medical merely because it contains text.
- Do not assume that an ordinary photograph is medical.
- If the image is unclear, unrelated, or ambiguous, classify it as NON_MEDICAL.
- Do not provide a diagnosis.

Return ONLY one of these exact labels:

MEDICAL
NON_MEDICAL
"""

            logger.info("[LLM] Validating uploaded image with Gemini...")

            response = self.client.interactions.create(
                model=self.model,
                input=[
                    {
                        "type": "text",
                        "text": prompt
                    },
                    {
                        "type": "image",
                        "data": image_base64,
                        "mime_type": mime_type
                    }
                ],
                timeout=30,
                automatic_continuation=False
            )

            response_text = (
                response.output_text or ""
            ).strip().upper()

            logger.info(
                f"[LLM] Image validation result: {response_text}"
            )

            # Accept only an exact MEDICAL response.
            if response_text == "MEDICAL":
                return True

            return False

        except Exception as e:

            logger.exception(
                "[LLM] Medical image validation failed"
            )

            raise RuntimeError(
                f"Could not validate image with Gemini: {str(e)}"
            )

    # --------------------------------------------------
    # MEDICAL PDF VALIDATION
    # --------------------------------------------------

    def validate_medical_pdf(self, pdf_text: str) -> bool:
        """
        Check whether extracted PDF text is medically relevant.

        Returns True only when Gemini classifies it as MEDICAL.
        Raises RuntimeError if Gemini validation fails.
        """

        try:

            if not pdf_text or not pdf_text.strip():
                return False

            # Limit the amount of text sent to Gemini.
            text_to_check = pdf_text[:12000]

            prompt = f"""
You are a document classification system for a healthcare application.

Determine whether the following PDF document contains genuinely
medical or healthcare-related information.

MEDICAL examples:
- Blood test and laboratory reports
- Prescriptions and medication documents
- Medical history and clinical records
- Doctor consultation reports
- Radiology and diagnostic reports
- Hospital discharge summaries
- Healthcare and medical research documents
- Medical insurance documents containing clinical information

NON_MEDICAL examples:
- School assignments
- College notes unrelated to healthcare
- Resumes and CVs
- Business reports
- Invoices and bills unrelated to healthcare
- Novels, stories, and general books
- Travel documents
- General unrelated text
- Empty or meaningless extracted content

Important:
- Do not classify a document as medical just because it contains
  words such as health, body, doctor, or medicine in an unrelated context.
- The actual content must be meaningfully related to healthcare.
- If the document is unclear or ambiguous, classify it as NON_MEDICAL.
- Do not provide medical advice or a diagnosis.

DOCUMENT TEXT:

{text_to_check}

Return ONLY one of these exact labels:

MEDICAL
NON_MEDICAL
"""

            logger.info("[LLM] Validating uploaded PDF with Gemini...")

            response = self.client.interactions.create(
                model=self.model,
                input=prompt,
                timeout=30,
                automatic_continuation=False
            )

            response_text = (
                response.output_text or ""
            ).strip().upper()

            logger.info(
                f"[LLM] PDF validation result: {response_text}"
            )

            if response_text == "MEDICAL":
                return True

            return False

        except Exception as e:

            logger.exception(
                "[LLM] Medical PDF validation failed"
            )

            raise RuntimeError(
                f"Could not validate PDF with Gemini: {str(e)}"
            )

    # --------------------------------------------------
    # LANGGRAPH WORKFLOW
    # --------------------------------------------------

    def _build_graph(self):

        workflow = StateGraph(SymptomAnalysisState)

        workflow.add_node(
            "analyze_symptoms",
            self._analyze_symptoms_node
        )

        workflow.set_entry_point("analyze_symptoms")

        workflow.add_edge(
            "analyze_symptoms",
            END
        )

        return workflow.compile()

    # --------------------------------------------------
    # SYMPTOM ANALYSIS
    # --------------------------------------------------

    def _analyze_symptoms_node(
        self,
        state: SymptomAnalysisState
    ):

        start_time = time.perf_counter()

        try:

            symptoms = state["symptoms"]

            context_text = ""

            if state.get("context"):

                context_text = (
                    "\nRelevant medical reference information:\n"
                    + "\n".join(state["context"][:2])
                )

            prompt = f"""
You are a careful healthcare information assistant.

Analyze the following symptoms for educational purposes.

Symptoms:
{symptoms}

{context_text}

Return ONLY valid JSON in this exact format:

{{
    "conditions": [
        "Possible condition 1",
        "Possible condition 2",
        "Possible condition 3",
        "Possible condition 4",
        "Possible condition 5"
    ],
    "recommendations": [
        "Recommendation 1",
        "Recommendation 2",
        "Recommendation 3",
        "Recommendation 4",
        "Recommendation 5"
    ],
    "severity_assessment": "mild, moderate, severe, or unable to assess"
}}

Important rules:
- Never claim a confirmed diagnosis.
- Keep recommendations short and practical.
- Consider the provided context carefully.
- Mention emergency warning signs when relevant.
- If symptoms suggest an emergency, recommend immediate emergency care.
- If information is insufficient, say so clearly.
- Do not invent medical conditions for meaningless or unclear input.
"""

            logger.info(
                "[LLM] Sending request to Gemini 3.5 Flash-Lite..."
            )

            response = self.client.interactions.create(
                model=self.model,
                input=prompt,
                timeout=30,
                automatic_continuation=False
            )

            response_text = response.output_text

            if not response_text:
                raise ValueError(
                    "Gemini returned an empty response."
                )

            response_text = str(response_text).strip()

            # Extract JSON safely, including if Gemini adds code fences.
            match = re.search(
                r"\{.*\}",
                response_text,
                re.DOTALL
            )

            if not match:
                raise ValueError(
                    "Gemini returned invalid JSON."
                )

            data = json.loads(match.group(0))

            analysis = SymptomAnalysis(
                conditions=data.get("conditions", []),
                recommendations=data.get("recommendations", []),
                severity_assessment=data.get(
                    "severity_assessment",
                    "unable to assess"
                )
            )

            state["analysis"] = analysis
            state["error"] = None

            elapsed = time.perf_counter() - start_time

            logger.info(
                f"[LLM] Analysis completed in {elapsed:.2f} seconds"
            )

        except Exception as e:

            logger.exception(
                "[LLM] Symptom analysis failed"
            )

            state["error"] = str(e)

            state["analysis"] = SymptomAnalysis(
                conditions=[
                    "Unable to analyze symptoms. "
                    "Consult a qualified healthcare professional."
                ],
                recommendations=[
                    "Seek medical attention if symptoms are severe.",
                    "Seek emergency care for potentially life-threatening symptoms."
                ],
                severity_assessment="unable to assess"
            )

        return state

    # --------------------------------------------------
    # MAIN FUNCTION CALLED BY SYMPTOM ROUTES
    # --------------------------------------------------

    def generate_symptom_analysis(
        self,
        symptoms: str,
        context: Optional[List[str]] = None
    ) -> Dict[str, object]:

        start_time = time.perf_counter()

        try:

            initial_state = {
                "symptoms": symptoms,
                "context": context,
                "analysis": None,
                "error": None
            }

            final_state = self.graph.invoke(initial_state)

            analysis = final_state.get("analysis")

            if analysis:

                result = {
                    "conditions": analysis.conditions,
                    "recommendations": analysis.recommendations,
                    "severity": analysis.severity_assessment
                }

            else:

                result = {
                    "conditions": [
                        "Unable to analyze symptoms. "
                        "Consult a healthcare professional."
                    ],
                    "recommendations": [
                        "Seek medical attention if symptoms are severe."
                    ],
                    "severity": "unable to assess"
                }

            elapsed = time.perf_counter() - start_time

            logger.info(
                f"[LLM] Total processing time: {elapsed:.2f} seconds"
            )

            return result

        except Exception:

            logger.exception(
                "[LLM] Error generating analysis"
            )

            return {
                "conditions": [
                    "Unable to analyze symptoms. "
                    "Consult a healthcare professional."
                ],
                "recommendations": [
                    "Seek medical attention if symptoms are severe."
                ],
                "severity": "unable to assess"
            }