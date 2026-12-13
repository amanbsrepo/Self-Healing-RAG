"""Extract text in a short-lived process with a bounded output protocol."""
import io
import json
import sys

from PyPDF2 import PdfReader


def extract(data: bytes, page_limit: int, char_limit: int) -> dict:
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            return {"error": "encrypted_pdf"}
        if len(reader.pages) > page_limit:
            return {"error": "pdf_page_limit"}
        size = 0
        pages = []
        for number, page in enumerate(reader.pages, 1):
            text = page.extract_text() or ""
            size += len(text)
            if size > char_limit:
                return {"error": "text_limit"}
            if text.strip():
                pages.append((number, text))
        return {"pages": pages}
    except Exception:
        return {"error": "malformed"}


if __name__ == "__main__":
    print(json.dumps(extract(sys.stdin.buffer.read(), int(sys.argv[1]), int(sys.argv[2]))))
