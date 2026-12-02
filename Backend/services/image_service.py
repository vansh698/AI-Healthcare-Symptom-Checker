from typing import Dict, Any
from PIL import Image
from io import BytesIO
import base64


class ImageService:
    """Service class for image processing."""

    @staticmethod
    def validate_image(image_bytes: bytes) -> bool:
        """Check whether the uploaded bytes represent a valid image."""
        try:
            with Image.open(BytesIO(image_bytes)) as img:
                img.verify()
            return True
        except Exception:
            return False

    @staticmethod
    def get_image_info(image_bytes: bytes) -> Dict[str, Any]:
        """Get image format, dimensions, and mode."""
        try:
            with Image.open(BytesIO(image_bytes)) as img:
                return {
                    "format": img.format,
                    "mode": img.mode,
                    "size": img.size,
                    "width": img.width,
                    "height": img.height
                }
        except Exception as e:
            raise ValueError(f"Could not process image: {str(e)}")

    @staticmethod
    def image_to_base64(image_bytes: bytes) -> str:
        """Convert image bytes to Base64."""
        return base64.b64encode(image_bytes).decode("utf-8")

    @staticmethod
    def base64_to_image(base64_string: str) -> bytes:
        """Convert Base64 back to image bytes."""
        return base64.b64decode(base64_string)