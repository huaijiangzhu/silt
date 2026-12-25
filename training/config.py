"""Validated JSON presets and checkpoint model settings."""

from typing import Annotated, Self

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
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


Beta = Annotated[float, Field(ge=0, lt=1)]


class TrainingConfig(BaseModel):
    """Validate the model, data split, optimizer and schedule together."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    model: ModelConfig
    validation_fraction: float = Field(gt=0, lt=1)
    steps: PositiveInt
    batch_size: PositiveInt
    seed: int = Field(ge=0, lt=2**63)
    learning_rate: PositiveFloat
    min_learning_rate: float = Field(ge=0)
    weight_decay: float = Field(ge=0)
    betas: tuple[Beta, Beta]
    warmup_steps: PositiveInt
    eval_interval: PositiveInt
    max_grad_norm: PositiveFloat
    num_threads: PositiveInt
    frequency_exponent: float = Field(default=0, ge=0, le=1)
    source_weights: dict[str, Annotated[float, Field(gt=0, le=1)]] = Field(
        default_factory=dict
    )

    @model_validator(mode="after")
    def validate_schedule(self) -> Self:
        """Reject an increasing cosine decay."""
        if self.min_learning_rate > self.learning_rate:
            raise ValueError("min_learning_rate exceeds learning_rate")
        return self
