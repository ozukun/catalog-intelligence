
import json

from services.Orchestrator import Orchestrator
from services.AttributeDetectionService import AttributeDetectionService


# --------------------------------------------------
# TEST CONFIGURATION
# --------------------------------------------------

pdf_path = (
    "Data/Source/Beverages/unstructured/SUP-004/"
    "bonne-catalogue-2025-9.pdf"
)

domain = "beverages"
attribute = "product_name"

#strategies = ("zero_shot", "linguistic")
strategies = ["zero_shot"]

# --------------------------------------------------
# STEP 1: PDF READING + PAGE CLASSIFICATION + ROUTING
# --------------------------------------------------

orchestrator = Orchestrator()

pages = list(orchestrator.process(pdf_path))

print("\nPAGE ROUTING:")

for page in pages:
    print(
        f"Page {page['page']}: "
        f"{page['content_type']} | "
        f"{page['flag']} | "
        f"{page['route']}"
    )


# --------------------------------------------------
# STEP 2: SELECT VALID TEXT PAGES
# --------------------------------------------------

selected_pages = [
    page
    for page in pages
    if (
    page["page"] in (5,6,7) and 
    page["content_type"] in ("TEXT", "MIXED")
    and page["route"] == "LARGE_MODEL"
    and page["text"].strip()
    )
]

print("\nSELECTED PAGES:")
print([page["page"] for page in selected_pages])


# --------------------------------------------------
# STEP 3: RUN ATTRIBUTE DETECTION STRATEGIES
# --------------------------------------------------



service = AttributeDetectionService()


for page in selected_pages:

    print(f"\nPAGE {page['page']}:")

    for strategy in strategies:

        result = service.detect(
            pages=[page],
            domain=domain,
            attribute=attribute,
            strategy=strategy
        )

        print(f"\nSTRATEGY: {strategy}")

        print(
            json.dumps(
                result,
                indent=4,
                ensure_ascii=False
            )
        )
