import unittest
from io import BytesIO

import pymupdf
from PIL import Image, ImageDraw, ImageFont
from speed import slow

from document_assistant.image_reader import (
    MAX_IMAGE_DIMENSION,
    ImageDocumentError,
    prepare_document_image,
    read_image_text,
)


def _image_bytes(size: tuple[int, int], image_format: str, exif=None) -> bytes:
    buffer = BytesIO()
    image = Image.new("RGB", size, "white")
    if exif is not None:
        image.save(buffer, format=image_format, exif=exif)
    else:
        image.save(buffer, format=image_format)
    return buffer.getvalue()


@slow
class PrepareDocumentImageTests(unittest.TestCase):
    def test_photo_is_converted_to_one_page_pdf(self) -> None:
        prepared = prepare_document_image(_image_bytes((800, 600), "PNG"))

        with pymupdf.open(stream=prepared.pdf_bytes, filetype="pdf") as document:
            self.assertEqual(document.page_count, 1)
        with Image.open(BytesIO(prepared.jpeg_bytes)) as image:
            self.assertEqual(image.format, "JPEG")

    def test_large_photo_is_downscaled(self) -> None:
        prepared = prepare_document_image(_image_bytes((4000, 3000), "JPEG"))

        with Image.open(BytesIO(prepared.jpeg_bytes)) as image:
            self.assertEqual(max(image.size), MAX_IMAGE_DIMENSION)

    def test_exif_rotation_is_applied(self) -> None:
        exif = Image.Exif()
        exif[0x0112] = 6  # Orientation: rotate 90 degrees clockwise.
        prepared = prepare_document_image(_image_bytes((800, 600), "JPEG", exif))

        with Image.open(BytesIO(prepared.jpeg_bytes)) as image:
            self.assertEqual(image.size, (600, 800))

    def test_non_image_file_is_rejected(self) -> None:
        with self.assertRaises(ImageDocumentError):
            prepare_document_image(b"not an image")


@slow
class ReadImageTextTests(unittest.TestCase):
    def test_text_is_read_locally(self) -> None:
        image = Image.new("RGB", (900, 200), "white")
        ImageDraw.Draw(image).text(
            (30, 60),
            "Nachzahlung: 184,60 EUR",
            fill="black",
            font=ImageFont.load_default(size=48),
        )
        buffer = BytesIO()
        image.save(buffer, format="JPEG")

        self.assertIn("184,60 EUR", read_image_text(buffer.getvalue()))

    def test_blank_image_has_no_text(self) -> None:
        self.assertEqual(read_image_text(_image_bytes((600, 400), "JPEG")), "")


if __name__ == "__main__":
    unittest.main()
