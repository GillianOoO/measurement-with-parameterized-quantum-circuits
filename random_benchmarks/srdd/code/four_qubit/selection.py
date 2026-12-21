from dataclasses import dataclass, field
from typing import Any
import numpy as np
from .models import Fragment

@dataclass
class FrontierPoint:
    size: int
    constant: float
    fragments: list[Fragment]
    approximate: np.ndarray
    residual: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)
