import json
from pathlib import Path

folder = Path("context/beverages/product_name")

definition = json.loads(
    (folder / "definition.json").read_text(encoding="utf-8")
)

patterns = json.loads(
    (folder / "linguistic_patterns.json").read_text(encoding="utf-8")
)

assert definition["domain"] == patterns["domain"]
assert definition["attribute"] == patterns["target_attribute"]

print("Attribute:", definition["attribute"])
print("Pattern categories:", len(patterns["linguistic_patterns"]))
print("Configuration OK")