
import os

from dotenv import load_dotenv
from openai import OpenAI

from services.AttributeDetectionModels import DetectionResult
from services.ContextManagementService import ContextManagementService


class AttributeDetectionService:

    def __init__(self):

        load_dotenv()

        self.client = OpenAI()
        self.model = os.getenv("EXTRACTION_MODEL", "gpt-4.1")

        self.context_manager = ContextManagementService()

    def detect(
        self,
        pages: list[dict],
        domain: str,
        attribute: str,
        strategy: str = "zero_shot"
    ) -> dict:

        # STEP 1 - Build context
        instructions = self.context_manager.build_attribute_context(
            domain=domain,
            attribute=attribute,
            strategy=strategy
        )

        # STEP 2 - Select readable pages
        selected = [
            page
            for page in pages
            if page.get("text", "").strip()
        ]

        if not selected:
            return {
                "attribute": attribute,
                "results": [],
                "rejected_results": [],
                "usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0
                }
            }

        # STEP 3 - Construct page-aware text
        page_text = ""

        for page in selected:
            page_text += (
                f"\n--- PAGE {page['page']} ---\n"
                f"{page['text']}\n"
            )

        # STEP 4 - LLM detection
        response = self.client.responses.parse(
            model=self.model,
            input=[
                {
                    "role": "system",
                    "content": instructions
                },
                {
                    "role": "user",
                    "content": page_text
                }
            ],
            text_format=DetectionResult
        )

        result = response.output_parsed

        if result is None:
            raise RuntimeError("Attribute detection failed")

        if result.attribute != attribute:
            raise ValueError(
                f"Unexpected attribute: {result.attribute}"
            )

        # STEP 5 - Source validation
        page_lookup = {
            page["page"]: page["text"]
            for page in selected
        }

        validated_results = []
        rejected_results = []

        for item in result.results:

            source_text = page_lookup.get(item.source_page)

            # Invalid page number
            if source_text is None:

                rejected_results.append({
                    **item.model_dump(),
                    "reason": "Invalid source page"
                })

                continue

            # Value must exist exactly in source
            if item.value not in source_text:

                rejected_results.append({
                    **item.model_dump(),
                    "reason": "Value not found in source text"
                })

                continue

            # Verify source evidence
            evidence_valid = (
                item.source_evidence in source_text
                and item.value in item.source_evidence
            )

            if not evidence_valid:
                item.source_evidence = item.value

            validated_results.append(item.model_dump())

        # STEP 6 - Return results
        usage = response.usage

        return {
            "attribute": attribute,
            "results": validated_results,
            "rejected_results": rejected_results,
            "usage": {
                "input_tokens": (
                    usage.input_tokens if usage else None
                ),
                "output_tokens": (
                    usage.output_tokens if usage else None
                ),
                "total_tokens": (
                    usage.total_tokens if usage else None
                )
            }
        }
