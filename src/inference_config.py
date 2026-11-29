from pydantic import BaseModel, Field


class InferenceConfig(BaseModel):
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_k: int = Field(default=40, ge=1)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    seed: int = Field(default=42, ge=0)
    num_predict: int = Field(default=512, ge=1)
