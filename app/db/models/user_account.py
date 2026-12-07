from datetime import datetime

from sqlalchemy import ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column

from app.core.ids import new_id
from app.db.base import Base, utc_now


class UserAccount(Base):
    """A login for the web app. Admins see every page; a student is tied to one learner profile and sees only
    their own learning sessions, progress and history (webapi/auth.py enforces this on every API call)."""

    __tablename__ = "user_accounts"

    id: Mapped[str] = mapped_column(primary_key=True, default=new_id)
    username: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(256), nullable=False)
    role: Mapped[str] = mapped_column(String(16), nullable=False)  # "admin" | "student"
    learner_id: Mapped[str | None] = mapped_column(
        ForeignKey("learner_profiles.id", ondelete="CASCADE"), nullable=True, index=True)
    active: Mapped[bool] = mapped_column(nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(default=utc_now, nullable=False)
