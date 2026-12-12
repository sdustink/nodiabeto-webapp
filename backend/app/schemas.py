"""Request bodies. Field names match what script.js sends."""
from pydantic import BaseModel, Field


class SignupIn(BaseModel):
    fullName: str = Field(min_length=1, max_length=60)
    email: str = Field(max_length=254)
    password: str = Field(min_length=8, max_length=128)


class LoginIn(BaseModel):
    email: str = Field(max_length=254)
    password: str = Field(min_length=1, max_length=128)


class PredictionIn(BaseModel):
    """The 7 questionnaire answers. BMI is calculated by the frontend from height and weight."""
    Age: int = Field(ge=1, le=13)                   # age group code, 1 = 18-24 ... 13 = 80+
    BMI: float = Field(ge=12, le=98)
    GenHlth: int = Field(ge=1, le=5)                # 1 = excellent ... 5 = poor
    HighBP: int = Field(ge=0, le=1)
    HighChol: int = Field(ge=0, le=1)
    Stroke: int = Field(ge=0, le=1)
    HeartDiseaseorAttack: int = Field(ge=0, le=1)
