from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from src.models import Opportunity, QueryParams


class BaseRetriever(ABC):
    name: str = "base"

    @abstractmethod
    def search(self, query: str, params: QueryParams | None = None, *, max_results: int = 20) -> List[Opportunity]:
        raise NotImplementedError
