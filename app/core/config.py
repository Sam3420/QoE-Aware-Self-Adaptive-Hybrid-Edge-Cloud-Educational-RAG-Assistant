from functools import lru_cache
from pathlib import Path

from typing import Literal

from pydantic import AliasChoices, Field, SecretStr, computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "QoE Educational Assistant"
    app_env: str = "local"
    log_level: str = "INFO"

    data_root: Path = Field(default=Path("data"))
    database_path: Path | None = Field(default=Path("data/app.db"))
    database_url: str | None = None
    knowledge_storage_path: Path = Field(default=Path("data/knowledge"))
    vector_index_storage_path: Path = Field(default=Path("data/vector_indexes"))
    metrics_storage_path: Path = Field(default=Path("data/metrics"))
    experience_storage_path: Path = Field(default=Path("data/experiences"))
    # Cloud LLM (Quick ask and MCQ generation): Groq. The model is LLM_MODEL_ID, or GROQ_MODEL as the agent uses.
    groq_api_key: SecretStr | None = Field(default=None, validation_alias=AliasChoices("GROQ_API_KEY", "GROK_API_KEY"))
    groq_url: str = "https://api.groq.com/openai/v1/chat/completions"
    llm_model_id: str = Field(default="openai/gpt-oss-120b", validation_alias=AliasChoices("LLM_MODEL_ID", "GROQ_MODEL"))
    groq_reasoning_effort: Literal["low", "medium", "high"] | None = "low"
    llm_timeout_seconds: float = Field(default=30.0, gt=0)
    llm_max_tokens: int = Field(default=512, gt=0)
    llm_temperature: float = Field(default=0.2, ge=0)
    default_runtime_configuration_name: str = "groq-text"
    competency_beginner_max: float = Field(default=0.4, ge=0, le=1)
    competency_intermediate_max: float = Field(default=0.75, ge=0, le=1)
    mcq_n_items: int = Field(default=5, gt=0)  # questions per LLM generation call (bank creation and top-ups)
    # Questions shown in a pre-test (and so asked again, or paired, in the post-test). None: MCQ_N_ITEMS, the original
    # behaviour. A content-package bank can hold more (e.g. 15); set PRETEST_ITEMS to show more in an experiment.
    pretest_items: int | None = Field(default=None, gt=0)

    @property
    def pretest_size(self) -> int:
        return self.pretest_items or self.mcq_n_items
    # A returning learner's pre-test re-asks at most this many previously missed questions.
    mcq_retest_max: int = Field(default=2, ge=0)
    # The topic bank grows with new questions when a returning learner has seen them all; it stops here.
    mcq_bank_max_items: int = Field(default=40, gt=0)
    mcq_max_retries: int = Field(default=1, ge=0)
    mcq_context_chunks: int = Field(default=5, gt=0)
    mcq_max_tokens: int = Field(default=1024, gt=0)

    # Web app login (webapi/auth.py). With AUTH_ENABLED=false every visitor is an admin: only for a server that is
    # reachable from this machine alone. AUTH_SECRET signs the session cookie; when it is unset, a random secret is
    # created once in data/auth_secret.
    auth_enabled: bool = True
    auth_secret: SecretStr | None = None
    auth_session_hours: float = Field(default=12.0, gt=0)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    @computed_field
    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        if self.database_path is None:
            raise ValueError("DATABASE_PATH is required when DATABASE_URL is not set.")
        return f"sqlite:///{self._resolve_path(self.database_path).as_posix()}"

    def resolved_data_root(self) -> Path:
        return self._resolve_path(self.data_root)

    def resolved_storage_paths(self) -> dict[str, Path]:
        return {
            "data_root": self.resolved_data_root(),
            "knowledge": self._resolve_path(self.knowledge_storage_path),
            "vector_indexes": self._resolve_path(self.vector_index_storage_path),
            "metrics": self._resolve_path(self.metrics_storage_path),
            "experiences": self._resolve_path(self.experience_storage_path),
        }

    @staticmethod
    def _resolve_path(path: Path) -> Path:
        return path if path.is_absolute() else Path.cwd() / path


# Predefined runtime policies (top_k x max_retries x route) used to seed the policies table.
# FLAG FOR SAMI: agent/policies.py should be the single source of truth. Once it is committed,
# seed from it and delete this copy. The P1-P4 mapping and threshold below are assumptions.
POLICY_SEED: tuple[dict, ...] = (
    {
        "policy_id": "P1",
        "name": "local-light",
        "top_k": 3,
        "threshold": 0.75,
        "max_retries": 0,
        "route": "local",
        "is_default": True,
        "description": "Local SLM, 3 chunks, no corrective retry.",
    },
    {
        "policy_id": "P2",
        "name": "local-thorough",
        "top_k": 5,
        "threshold": 0.75,
        "max_retries": 1,
        "route": "local",
        "is_default": False,
        "description": "Local SLM, 5 chunks, one corrective retry.",
    },
    {
        "policy_id": "P3",
        "name": "cloud-light",
        "top_k": 3,
        "threshold": 0.75,
        "max_retries": 0,
        "route": "cloud",
        "is_default": False,
        "description": "Cloud LLM, 3 chunks, no corrective retry.",
    },
    {
        "policy_id": "P4",
        "name": "cloud-thorough",
        "top_k": 5,
        "threshold": 0.75,
        "max_retries": 1,
        "route": "cloud",
        "is_default": False,
        "description": "Cloud LLM, 5 chunks, one corrective retry.",
    },
    {
        "policy_id": "P5",
        "name": "local-escalate",
        "top_k": 5,
        "threshold": 0.75,
        "max_retries": 1,
        "route": "escalate",
        "is_default": False,
        "description": "Local SLM, 5 chunks, one corrective retry; escalates to the cloud LLM when retrieval "
                       "confidence is low or a grounding check rejects the local answer.",
    },
)


@lru_cache
def get_settings() -> Settings:
    return Settings()
