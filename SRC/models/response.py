from pydantic import BaseModel
from typing import List, Dict, Optional


class ArenaPrediction(BaseModel):
    text: str
    predictions: Dict[str, Dict]   # { "bow": {...}, "tfidf": {...}, ..., "arabert": {...} }
    timings: Dict[str, float] = {}   # inference time in seconds per model, for this same request


class ArenaPredictions(BaseModel):
    results: List[ArenaPrediction]
    timings: Dict[str, float] = {}   # same timings, given once at the batch level


class ArenaStatus(BaseModel):
    models: Dict[str, Dict]        # { "bow": {status...}, ..., "arabert": {status...} }


class MethodPrediction(BaseModel):
    text: str
    method: str
    prediction: Dict             # { "class": prob, ... }
    elapsed_seconds: Optional[float] = None


class MethodPredictions(BaseModel):
    method: str
    results: List[MethodPrediction]
    elapsed_seconds: Optional[float] = None