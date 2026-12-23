from enum import Enum


class WeightType(str, Enum):
    UNIFORM = "UNIFORM"
    CORRELATION = "CORRELATION"
    SPECIFICITY = "SPECIFICITY"
    DENSITY = "DENSITY"
    EXISTING = "EXISTING"
