from typing import List
import PyPDF2
import pdfplumber
from io import BytesIO
import logging

logger = logging.getLogger(__name__)


class PDFService:
    """Service class for PDF processing and text extraction."""

    @staticmethod
    def extract_text_with_ocr(pdf_bytes: bytes) -> str:
        """Extract text from image-based PDFs using OCR."""
        try:
            import pytesseract
            from pdf2image import convert_from_bytes

            logger.info("[PDF SERVICE] Attempting OCR extraction...")
            logger.info("[PDF SERVICE] Converting PDF pages to images...")

            images = convert_from_bytes(pdf_bytes)
            logger.info(f"[PDF SERVICE] Converted to {len(images)} images")

            text_content = []

            for i, image in enumerate(images):
                logger.info(f"[PDF SERVICE] Running OCR on page {i + 1}...")

                page_text = pytesseract.image_to_string(image)

                if page_text and page_text.strip():
                    text_content.append(page_text)
                    logger.info(
                        f"[PDF SERVICE] OCR extracted {len(page_text)} "
                        f"chars from page {i + 1}"
                    )
                else:
                    logger.warning(
                        f"[PDF SERVICE] No text extracted from page {i + 1}"
                    )

            if text_content:
                combined_text = "\n\n".join(text_content)
                logger.info(
                    f"[PDF SERVICE] OCR complete. "
                    f"Total text: {len(combined_text)} chars"
                )
                return combined_text

            logger.error("[PDF SERVICE] OCR extraction returned no text")
            return ""

        except ImportError as e:
            logger.error(f"[PDF SERVICE] OCR libraries unavailable: {e}")
            raise ValueError(
                "OCR libraries not installed. Install pytesseract and "
                "pdf2image, and the Tesseract OCR engine."
            )

        except Exception as e:
            logger.error(f"[PDF SERVICE] OCR extraction error: {str(e)}")
            raise ValueError(f"OCR extraction failed: {str(e)}")

    @staticmethod
    def extract_text_from_pdf(pdf_bytes: bytes) -> str:
        """Extract text from a PDF using pdfplumber, PyPDF2, or OCR."""

        text_content = []

        logger.info("[PDF SERVICE] Starting PDF text extraction")
        logger.info(f"[PDF SERVICE] PDF size: {len(pdf_bytes)} bytes")

        # First attempt: pdfplumber
        pdfplumber_success = False

        try:
            logger.info("[PDF SERVICE] Trying pdfplumber...")

            with pdfplumber.open(BytesIO(pdf_bytes)) as pdf:
                logger.info(
                    f"[PDF SERVICE] PDF pages: {len(pdf.pages)}"
                )

                for i, page in enumerate(pdf.pages):
                    page_text = page.extract_text()

                    if page_text and page_text.strip():
                        text_content.append(page_text)
                        pdfplumber_success = True
                        logger.info(
                            f"[PDF SERVICE] Page {i + 1}: "
                            f"{len(page_text)} characters"
                        )
                    else:
                        logger.warning(
                            f"[PDF SERVICE] No text on page {i + 1}"
                        )

        except ImportError as e:
            logger.warning(f"[PDF SERVICE] pdfplumber unavailable: {e}")

        except Exception as e:
            logger.warning(
                f"[PDF SERVICE] pdfplumber error: {str(e)}"
            )

        # Second attempt: PyPDF2
        if not pdfplumber_success or not text_content:
            logger.info("[PDF SERVICE] Trying PyPDF2 fallback...")

            try:
                pdf_reader = PyPDF2.PdfReader(BytesIO(pdf_bytes))

                if not pdfplumber_success:
                    text_content = []

                for i, page in enumerate(pdf_reader.pages):
                    try:
                        page_text = page.extract_text()

                        if page_text and page_text.strip():
                            text_content.append(page_text)
                            logger.info(
                                f"[PDF SERVICE] PyPDF2 page {i + 1}: "
                                f"{len(page_text)} characters"
                            )
                        else:
                            logger.warning(
                                f"[PDF SERVICE] No text on page {i + 1}"
                            )

                    except Exception as page_error:
                        logger.warning(
                            f"[PDF SERVICE] Page {i + 1} error: "
                            f"{str(page_error)}"
                        )

            except ImportError as e:
                logger.error(f"[PDF SERVICE] PyPDF2 unavailable: {e}")

                if not text_content:
                    raise ValueError(
                        "Neither pdfplumber nor PyPDF2 is installed."
                    )

            except Exception as e:
                logger.error(f"[PDF SERVICE] PyPDF2 error: {str(e)}")

                if not text_content:
                    raise ValueError(
                        f"Could not extract text from PDF: {str(e)}"
                    )

        # Third attempt: OCR for scanned PDFs
        if not text_content:
            logger.info(
                "[PDF SERVICE] No text extracted. Trying OCR..."
            )

            try:
                ocr_text = PDFService.extract_text_with_ocr(pdf_bytes)

                if ocr_text and ocr_text.strip():
                    logger.info(
                        f"[PDF SERVICE] OCR successful: "
                        f"{len(ocr_text)} characters"
                    )
                    return ocr_text

                raise ValueError(
                    "No text could be extracted from the PDF using OCR."
                )

            except Exception as ocr_error:
                logger.error(
                    f"[PDF SERVICE] OCR failed: {str(ocr_error)}"
                )
                raise ValueError(
                    "No text could be extracted from the PDF. "
                    f"Standard extraction and OCR failed: {str(ocr_error)}"
                )

        combined_text = "\n\n".join(text_content)

        logger.info(
            f"[PDF SERVICE] Extraction complete. "
            f"Total characters: {len(combined_text)}"
        )

        logger.info(
            f"[PDF SERVICE] First 200 characters: {combined_text[:200]}"
        )

        return combined_text

    @staticmethod
    def chunk_text(
        text: str,
        chunk_size: int = 1000,
        overlap: int = 200
    ) -> List[str]:
        """Split extracted text into overlapping chunks."""

        if not text:
            return []

        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")

        if overlap < 0 or overlap >= chunk_size:
            raise ValueError(
                "overlap must be non-negative and smaller than chunk_size."
            )

        if len(text) <= chunk_size:
            return [text.strip()] if text.strip() else []

        chunks = []
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk = text[start:end]

            if end < len(text):
                last_period = chunk.rfind(".")
                last_newline = chunk.rfind("\n")
                break_point = max(last_period, last_newline)

                if break_point > chunk_size * 0.5:
                    chunk = chunk[:break_point + 1]
                    end = start + break_point + 1

            cleaned_chunk = chunk.strip()

            if cleaned_chunk:
                chunks.append(cleaned_chunk)

            start = end - overlap

        return chunks