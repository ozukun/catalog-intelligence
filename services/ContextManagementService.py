import json
from pathlib import Path


class ContextManagementService:

    def __init__(self):

        root = Path(__file__).resolve().parents[1]

        self.schema_path = root / "context" / "extraction_schema.json"

        self.prompt_path = root / "context" / "product_extraction_prompt.txt"

        self.schema = json.loads(
            self.schema_path.read_text(encoding="utf-8")
        )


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

        return instructions.replace(
            "{{FIELDS}}",
            context
        )


if __name__ == "__main__":

    manager = ContextManagementService()

    print(manager.build_context(strategy="basic"))