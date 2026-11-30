
from pydantic import BaseModel


class DetectedAttribute(BaseModel):
    value: str
    source_page: int
    source_evidence: str


class DetectionResult(BaseModel):
    attribute: str
    results: list[DetectedAttribute]
