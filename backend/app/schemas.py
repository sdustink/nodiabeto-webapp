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
    """The 10 questionnaire answers. BMI is calculated by the frontend from height and weight.
    Extra fields (for example the old Stroke answer) are ignored."""
    GenHlth: int = Field(ge=1, le=5)                # 1 = excellent ... 5 = poor
    HighBP: int = Field(ge=0, le=1)
    BMI: float = Field(ge=12, le=98)
    HighChol: int = Field(ge=0, le=1)
    DiffWalk: int = Field(ge=0, le=1)               # serious difficulty walking or climbing stairs
    Age: int = Field(ge=1, le=13)                   # age group code, 1 = 18-24 ... 13 = 80+
    HeartDiseaseorAttack: int = Field(ge=0, le=1)
    PhysHlth: int = Field(ge=0, le=30)              # days of poor physical health in the last 30
    Education: int = Field(ge=1, le=6)              # 1 = no schooling ... 6 = college graduate
    PhysActivity: int = Field(ge=0, le=1)           # any physical activity in the last 30 days
