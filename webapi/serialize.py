"""Turn agent state and database rows into strict JSON."""
import math
from datetime import date, datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel


def clean(value: Any) -> Any:
    """JSON-safe copy: UTC-marked timestamps (SQLite returns naive UTC), no NaN/inf, no numpy or pydantic types."""
    if value is None or isinstance(value, (bool, int, str)) and not isinstance(value, Enum):
        return value
    if isinstance(value, Enum):
        return clean(value.value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [clean(v) for v in value]
    if isinstance(value, datetime):
        return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, BaseModel):
        return clean(value.model_dump())
    if hasattr(value, "item"):  # numpy scalar
        return clean(value.item())
    return str(value)
