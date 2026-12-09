from dataclasses import dataclass
from functools import cache
from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError
from rapidocr import RapidOCR

IMAGE_FILE_TYPES = ["jpg", "jpeg", "png", "webp"]
# Large enough for OCR to read small print, small enough to keep it fast
# when phones produce 12+ megapixel photos.
MAX_IMAGE_DIMENSION = 2000


class ImageDocumentError(Exception):
    """Raised when an uploaded image cannot be analyzed."""


@dataclass(frozen=True)
class PreparedImage:
    jpeg_bytes: bytes
    pdf_bytes: bytes


def prepare_document_image(image_bytes: bytes) -> PreparedImage:
    """Normalize a photo for transcription and convert it to a one-page PDF."""
    try:
        with Image.open(BytesIO(image_bytes)) as opened:
            # Phone cameras store rotation in EXIF instead of rotating pixels.
            image = ImageOps.exif_transpose(opened).convert("RGB")
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as error:
        raise ImageDocumentError(f"Could not read this image: {error}") from error

    image.thumbnail((MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION))

    jpeg_buffer = BytesIO()
    image.save(jpeg_buffer, format="JPEG", quality=90)
    pdf_buffer = BytesIO()
    image.save(pdf_buffer, format="PDF", resolution=200)
    return PreparedImage(
        jpeg_bytes=jpeg_buffer.getvalue(),
        pdf_bytes=pdf_buffer.getvalue(),
    )


@cache
def _ocr_engine() -> RapidOCR:
    # Loading the OCR models takes several seconds, so reuse one engine.
    return RapidOCR()


def read_image_text(jpeg_bytes: bytes) -> str:
    """Read a photo's text on this machine, so the photo is never uploaded."""
    result = _ocr_engine()(jpeg_bytes)
    # RapidOCR's result types differ by stage; the full run has the texts.
    return "\n".join(getattr(result, "txts", None) or ())
