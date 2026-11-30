
import pymupdf4llm

pdf_path = (
    "Data/Source/Beverages/unstructured/SUP-004/"
    "bonne-catalogue-2025-9.pdf"
)

# Page index 4 = PDF page 5
markdown_text = pymupdf4llm.to_markdown(
    pdf_path,
    pages=[4]
)

print(markdown_text)
