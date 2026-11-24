import os

from dotenv import load_dotenv
from openai import OpenAI

from services.StructuredExtractionModels import ExtractionResult
from services.ContextManagementService import ContextManagementService


class TextExtractionService:

    def __init__(self):
        load_dotenv()

        self.client = OpenAI()
        self.model = os.getenv("EXTRACTION_MODEL", "gpt-4.1")
        self.context_strategy = os.getenv("CONTEXT_STRATEGY", "full")
        self.context_manager = ContextManagementService()


    def extract_text(self, pages: list[dict]) -> dict | None:

        selected = []

        for page in pages:
            if (
                page["content_type"] == "TEXT"
                and page["route"] == "LARGE_MODEL"
            ):
                selected.append(page)

        if not selected:
            return None

        page_text = ""

        for page in selected:
            page_text += (
                f"\n--- PAGE {page['page']} ---\n"
                f"{page['text']}\n"
            )

        instructions = self.context_manager.build_context(strategy=self.context_strategy)

        response = self.client.responses.parse(
            model=self.model,
            input=[
                {"role": "system", "content": instructions},
                {"role": "user", "content": page_text}
            ],
            text_format=ExtractionResult
        )

        if response.output_parsed is None:
            raise RuntimeError("Structured extraction failed")

        products = []

        for product in response.output_parsed.products:
            products.append(product.model_dump())

        usage = response.usage

        return {
            "document": selected[0]["document"],
            "products": products,
            "usage": {
                "input_tokens": usage.input_tokens if usage else None,
                "output_tokens": usage.output_tokens if usage else None,
                "total_tokens": usage.total_tokens if usage else None
            }
        }