from pydantic import BaseModel
from typing import List, Union


class TrainingData(BaseModel):
    method: str          # Supported methods: 'bow' | 'tfidf' | 'skip_gram' | 'word2vec' | 'dm' | 'dbow' | 'fasttext' | 'arabert'
    texts: List[str]
    labels: List[Union[str, int]]


class TestingData(BaseModel):
    texts: List[str]


class QueryText(BaseModel):
    text: str


class ResetRequest(BaseModel):
    method: str          # One method, or "all" for all 8 models