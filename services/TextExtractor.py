
import pymupdf
import pymupdf4llm

from pathlib import Path
from services.PageDetector import PageDetector


class TextExtractor:

    def extract(self, page: pymupdf.Page) -> str:

        # Get the PDF document containing this page
        pdf = page.parent

        # PyMuPDF page numbers start from 0
        page_index = page.number

        # Convert the selected page to Markdown
        text = pymupdf4llm.to_markdown(
            pdf,
            pages=[page_index],
            use_ocr=False
        )

        return text.strip()


if __name__ == "__main__":

    folder = Path(
        "Data/Source/Beverages/unstructured/SUP-004/"
    )

    detector = PageDetector()
    extractor = TextExtractor()

    for pdf_file in folder.glob("*.pdf"):

        with pymupdf.open(pdf_file) as pdf:

            for page in pdf:

                page_type = detector.detect(page)

                if page_type in ("TEXT", "MIXED"):

                    text = extractor.extract(page)

                    if text:
                        print("PAGE:", page.number + 1)
                        print("TYPE:", page_type)
                        print(text)
