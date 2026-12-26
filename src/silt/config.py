"""Validated JSON presets and checkpoint model settings."""

from typing import Annotated, Literal, Self

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    StrictBool,
    model_validator,
)


class MaskedDiffusionConfig(BaseModel):
    """Use zero feedback probability for the matched plain masked baseline."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    self_conditioning_probability: float = Field(ge=0, le=1)
    sample_length: PositiveInt


class ModelConfig(BaseModel):
    """Describe the decoder independently of the corpus vocabulary."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    diffusion: MaskedDiffusionConfig | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    n_layer: PositiveInt
    n_head: PositiveInt
    n_embd: PositiveInt
    dropout: float = Field(ge=0, lt=1)
    tie_word_embeddings: StrictBool = True
    attention_dropout: Literal[0.0] = 0.0
    context_length: PositiveInt = Field(
        validation_alias=AliasChoices("context_length", "block_size")
    )

    @model_validator(mode="after")
    def validate_heads(self) -> Self:
        """Require equal-width attention heads."""
        if self.diffusion and self.diffusion.sample_length > self.context_length:
            raise ValueError("sample_length exceeds context_length")
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        return self


class LanguageModelConfig(ModelConfig):
    """Include the vocabulary size resolved from the training snapshot."""

    vocab_size: PositiveInt


Beta = Annotated[float, Field(ge=0, lt=1)]


class UnicodeBPEConfig(BaseModel):
    """Set the vocabulary cap and fraction of training graphemes to retain."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["unicode_bpe"]
    vocab_size: int = Field(gt=260)
    character_coverage: float = Field(gt=0, le=1)
    preserve_emoji: StrictBool = False


class TrainingConfig(BaseModel):
    """Validate the model, data split, optimizer and schedule together."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    tokenizer: UnicodeBPEConfig
    model: ModelConfig
    validation_fraction: float = Field(gt=0, lt=1)
    precision: Literal["fp32", "bf16"]
    max_training_tokens: PositiveInt
    tokens_per_batch: PositiveInt
    seed: int = Field(ge=0, lt=2**63)
    learning_rate: PositiveFloat
    min_learning_rate: float = Field(ge=0)
    weight_decay: float = Field(ge=0)
    betas: tuple[Beta, Beta]
    warmup_tokens: int = Field(ge=0)
    eval_interval_tokens: PositiveInt
    max_grad_norm: PositiveFloat
    num_threads: PositiveInt
    frequency_exponent: float = Field(default=0, ge=0, le=1)
    source_weights: dict[str, Annotated[float, Field(gt=0, le=1)]] = Field(
        default_factory=dict
    )

    @model_validator(mode="after")
    def validate_schedule(self) -> Self:
        """Reject an increasing cosine decay."""
        if self.tokens_per_batch < self.model.context_length:
            raise ValueError("tokens_per_batch must cover context_length")
        if self.min_learning_rate > self.learning_rate:
            raise ValueError("min_learning_rate exceeds learning_rate")
        return self
