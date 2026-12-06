from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator


Tone = Literal["Дружелюбный", "Нейтральный", "Профессиональный", "Краткий"]


class CommentWebhook(BaseModel):
    model_config = ConfigDict(extra="forbid")

    comment_id: str = Field(min_length=1, max_length=160)
    post_id: str = Field(min_length=1, max_length=160)
    platform: str = Field(default="test", min_length=1, max_length=80)
    author: str = Field(min_length=1, max_length=120)
    content: str = Field(
        min_length=1,
        max_length=2000,
        validation_alias=AliasChoices("content", "comment"),
    )
    created_at: str | None = None
    tone: Tone | None = None
    extra_context: str = Field(default="", max_length=500)

    @field_validator("comment_id", "post_id", "platform", "author", "content")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("This field cannot be blank.")
        return value

    @field_validator("extra_context")
    @classmethod
    def strip_extra_context(cls, value: str) -> str:
        return value.strip()


class SettingsUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    auto_reply_enabled: bool
    default_tone: Tone = "Дружелюбный"
