"""Validated JSON presets and checkpoint model settings."""

from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveFloat,
    PositiveInt,
    StrictBool,
    model_validator,
)


class LearnedPositionConfig(BaseModel):
    """Learn an embedding for each absolute position."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    type: Literal["learned"] = "learned"


class RoPEConfig(BaseModel):
    """Set the frequency base for rotary query and key embeddings."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    type: Literal["rope"] = "rope"
    theta: float = Field(default=10_000.0, gt=1, strict=True)


PositionEmbeddingConfig = Annotated[
    LearnedPositionConfig | RoPEConfig, Field(discriminator="type")
]


class ModelConfig(BaseModel):
    """Share Transformer settings across model families."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    n_layer: PositiveInt
    n_head: PositiveInt
    n_embd: PositiveInt
    dropout: float = Field(ge=0, lt=1)
    tie_word_embeddings: StrictBool = True
    attention_dropout: Literal[0.0] = 0.0
    context_length: PositiveInt
    position_embedding: PositionEmbeddingConfig = Field(
        default_factory=LearnedPositionConfig
    )

    @model_validator(mode="after")
    def validate_heads(self) -> Self:
        """Split heads evenly and keep rotary channel pairs within each head."""
        if self.n_embd % self.n_head:
            raise ValueError("n_embd must be divisible by n_head")
        if (
            isinstance(self.position_embedding, RoPEConfig)
            and (self.n_embd // self.n_head) % 2
        ):
            raise ValueError("RoPE requires an even attention head dimension")
        return self


class AutoregressiveConfig(ModelConfig):
    """Predict the next token using causal attention."""

    type: Literal["autoregressive"] = "autoregressive"


class LoopholingConfig(BaseModel):
    """Choose the feedback representation and training self-conditioning rate."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    feedback: Literal["none", "hidden_states"] = "none"
    self_conditioning_probability: float = Field(default=0.5, ge=0, le=1)


class DiffusionConfig(ModelConfig):
    """Denoise masked tokens with optional hidden-state feedback."""

    type: Literal["diffusion"] = "diffusion"
    loopholing: LoopholingConfig = Field(default_factory=LoopholingConfig)
    sample_length: PositiveInt

    @model_validator(mode="after")
    def validate_sample_length(self) -> Self:
        """Keep the denoising canvas within the context length."""
        if self.sample_length > self.context_length:
            raise ValueError("sample_length exceeds context_length")
        return self


ModelSettings = Annotated[
    AutoregressiveConfig | DiffusionConfig, Field(discriminator="type")
]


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
    model: ModelSettings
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
