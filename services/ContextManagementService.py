
import json
from pathlib import Path


class ContextManagementService:

    def __init__(self):

        self.root = Path(__file__).resolve().parents[1]

        self.schema_path = (
            self.root / "context" / "extraction_schema.json"
        )

        self.prompt_path = (
            self.root / "context" / "product_extraction_prompt.txt"
        )

        self.schema = json.loads(
            self.schema_path.read_text(encoding="utf-8")
        )

    # ------------------------------------------
    # EXISTING STRUCTURED EXTRACTION CONTEXT
    # ------------------------------------------

    def build_basic_context(self) -> str:

        field_lines = []

        for name, definition in self.schema["attributes"].items():

            description = definition["description"]

            if "allowed_values" in definition:
                description += (
                    "; allowed values: "
                    + ", ".join(definition["allowed_values"])
                )

            field_lines.append(f"- {name}: {description}")

        return "\n".join(field_lines)

    def build_full_context(self) -> str:

        schema_context = {
            "attributes": self.schema["attributes"],
            "extraction_rules": self.schema["extraction_rules"]
        }

        return json.dumps(
            schema_context,
            indent=2,
            ensure_ascii=False
        )

    def build_context(self, strategy: str = "full") -> str:

        if strategy == "basic":
            context = self.build_basic_context()

        elif strategy == "full":
            context = self.build_full_context()

        else:
            raise ValueError(
                f"Unknown context strategy: {strategy}"
            )

        instructions = self.prompt_path.read_text(
            encoding="utf-8"
        )

        return instructions.replace("{{FIELDS}}", context)

    # ------------------------------------------
    # NEW GENERIC ATTRIBUTE DETECTION CONTEXT
    # ------------------------------------------

    def build_attribute_context(
        self,
        domain: str,
        attribute: str,
        strategy: str = "zero_shot"
    ) -> str:

        if strategy not in ("zero_shot", "linguistic"):
            raise ValueError(
                f"Unknown detection strategy: {strategy}"
            )

        if not domain.isidentifier() or not attribute.isidentifier():
            raise ValueError("Invalid domain or attribute name")

        folder = (
            self.root / "context" / domain / attribute
        )

        definition_path = folder / "definition.json"

        definition = json.loads(
            definition_path.read_text(encoding="utf-8")
        )

        if (
            definition["domain"] != domain
            or definition["attribute"] != attribute
        ):
            raise ValueError("Attribute definition mismatch")

        instructions = (
            f"You are an information extraction engine "
            f"for the {domain} domain.\n\n"
            f"Target attribute: {attribute}\n"
            f"Definition: {definition['description']}\n\n"
            "Extract only values explicitly supported "
            "by the source document.\n"
            "Do not invent or infer missing values.\n"
            "Copy detected values exactly as written.\n"
            "Do not extract unrelated attributes.\n"
            "If no valid values exist, return an empty list.\n"
        )


        instructions += (
            "\nSTRICT EXTRACTION RULES:\n"
            "1. Extract product names verbatim from the source text.\n"
            "2. Preserve original spelling, capitalization, "
            "accents, punctuation and special characters.\n"
            "3. Never reconstruct, normalize, translate, "
            "or invent product names.\n"
            "4. Never combine words from different lines, "
            "sections or pages to create a new product name.\n"
            "5. Every extracted value must appear as an exact, "
            "contiguous substring of the specified source page.\n"
            "6. Distinguish individual sellable products from "
            "product categories and product family headings.\n"
            "7. Do not return a category or product family "
            "as an individual product unless the source "
            "clearly identifies it as a distinct product.\n"
            "8. Source evidence must be an exact quotation "
            "from the same page containing the detected value.\n"
            "9. If a candidate cannot be copied exactly "
            "from the source, omit it.\n"
        )


        if definition.get("allow_multiple", False):
            instructions += (
                "Identify all distinct valid values "
                "in the supplied document.\n"
            )

        if definition.get("evidence_required", False):
            instructions += (
                "For each value, provide the source page "
                "and an exact, contiguous source quote.\n"
            )

        if strategy == "linguistic":

            pattern_path = folder / "linguistic_patterns.json"

            pattern_config = json.loads(
                pattern_path.read_text(encoding="utf-8")
            )

            if (
                pattern_config["domain"] != domain
                or pattern_config["target_attribute"] != attribute
            ):
                raise ValueError("Pattern configuration mismatch")

            patterns = pattern_config["linguistic_patterns"]

            instructions += (
                "\nUse the following linguistic patterns "
                "as recognition hints, not mandatory rules.\n"
                "Do not extract placeholder names or examples "
                "unless they appear in the source document.\n\n"
                + json.dumps(
                    patterns,
                    indent=2,
                    ensure_ascii=False
                )
            )

        return instructions


if __name__ == "__main__":

    manager = ContextManagementService()

    for strategy in ("zero_shot", "linguistic"):

        context = manager.build_attribute_context(
            domain="beverages",
            attribute="product_name",
            strategy=strategy
        )

        print(f"{strategy}: {len(context)} characters")
