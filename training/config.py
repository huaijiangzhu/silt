"""Validated JSON presets and checkpoint model settings."""

from typing import Self

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    model_validator,
)


class ModelConfig(BaseModel):
    """Describe the decoder independently of the corpus vocabulary."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    n_layer: PositiveInt
    n_head: PositiveInt
    n_embd: PositiveInt
    dropout: float = Field(ge=0, lt=1)
    context_length: PositiveInt = Field(
        validation_alias=AliasChoices("context_length", "block_size")
    )

    @model_validator(mode="after")
    def validate_heads(self) -> Self:
        """Require equal-width attention heads."""
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        return self


class LanguageModelConfig(ModelConfig):
    """Include the vocabulary size resolved from the training snapshot."""

    vocab_size: PositiveInt
