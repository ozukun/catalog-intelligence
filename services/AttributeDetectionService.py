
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

        instructions = self.context_manager.build_attribute_context(
            domain=domain,
            attribute=attribute,
            strategy=strategy
        )

        # Only pages containing readable text
        selected = [
            page for page in pages
            if page.get("text", "").strip()
        ]

        if not selected:
            return {
                "attribute": attribute,
                "results": [],
                "usage": {
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0
                }
            }

        # Construct page-aware source text
        page_text = ""

        for page in selected:
            page_text += (
                f"\n--- PAGE {page['page']} ---\n"
                f"{page['text']}\n"
            )

        # Structured LLM extraction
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

        # Validate evidence against the source pages
        page_lookup = {
            page["page"]: page["text"]
            for page in selected
        }


        for item in result.results:

            source_text = page_lookup.get(item.source_page)

            if source_text is None:
                raise ValueError(
                    f"Invalid source page: {item.source_page}"
                )

            # The detected value must exist in the source.
            if item.value not in source_text:
                raise ValueError(
                    f"Detected value not found: {item.value}"
                )

            # Prefer the original evidence if it is valid.
            evidence_valid = (
                item.source_evidence in source_text
                and item.value in item.source_evidence
            )

            # Recover from invalid LLM quotation formatting.
            if not evidence_valid:
                item.source_evidence = item.value


        usage = response.usage

        return {
            "attribute": attribute,
            "results": [
                item.model_dump()
                for item in result.results
            ],
            "usage": {
                "input_tokens": usage.input_tokens if usage else None,
                "output_tokens": usage.output_tokens if usage else None,
                "total_tokens": usage.total_tokens if usage else None
            }
        }
