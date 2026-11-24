
import json
import pymupdf

from services.AttributeDetectionService import AttributeDetectionService


pdf_path = (
    "Data/Source/Beverages/unstructured/SUP-003/"
    "Baltic_2026_Beverage_Portfolio.pdf"
)

pages = []

with pymupdf.open(pdf_path) as pdf:
    for page in pdf:
        pages.append({
            "page": page.number + 1,
            "text": page.get_text("text", sort=True)
        })

service = AttributeDetectionService()

result = service.detect(
    pages=pages,
    domain="beverages",
    attribute="product_name",
    strategy="linguistic"
)

print(json.dumps(result, indent=4, ensure_ascii=False))
