"""Texts shown to the user: what a level means, readable answers, and advice."""

AGE_GROUPS = {
    1: "18 to 24", 2: "25 to 29", 3: "30 to 34", 4: "35 to 39", 5: "40 to 44",
    6: "45 to 49", 7: "50 to 54", 8: "55 to 59", 9: "60 to 64", 10: "65 to 69",
    11: "70 to 74", 12: "75 to 79", 13: "80 or older",
}
GENERAL_HEALTH = {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}
EDUCATION = {
    1: "Never attended school or kindergarten only",
    2: "Elementary school",
    3: "Some high school",
    4: "High school graduate",
    5: "Some college or technical school",
    6: "College graduate",
}

# label, and whether it is something the person can change through habits
FACTOR_INFO = {
    "GenHlth": ("General health", False),
    "HighBP": ("High blood pressure", False),
    "BMI": ("BMI", True),
    "HighChol": ("High cholesterol", False),
    "DiffWalk": ("Difficulty walking or climbing stairs", False),
    "Age": ("Age group", False),
    "HeartDiseaseorAttack": ("Heart disease or heart attack", False),
    "PhysHlth": ("Days of poor physical health", False),
    "Education": ("Education level", False),
    "PhysActivity": ("Physical activity", True),
}

MEANINGS = {
    "Low": "Your answers point to a low chance of diabetes right now. Keep up the habits that got you here.",
    "Moderate": "Your answers fall in a gray zone, leaning toward no diabetes. The model can't be sure either way, so a blood sugar test is the best way to find out.",
    "High": "Your answers fall in a gray zone, leaning toward diabetes. A blood sugar test would tell you where you stand. This is a screening estimate, not a diagnosis.",
    "Very high": "Your answers closely match the pattern seen in people with diabetes. Please get a blood sugar test and talk to a health professional soon. This is a screening estimate, not a diagnosis.",
}


def bmi_category(bmi: float) -> str:
    if bmi < 18.5:
        return "Underweight"
    if bmi < 25:
        return "Normal"
    if bmi < 30:
        return "Overweight"
    return "Obese"


def yes_no(value) -> str:
    return "Yes" if int(value) == 1 else "No"


def readable_value(field: str, value) -> str:
    if field == "Age":
        return AGE_GROUPS[int(value)]
    if field == "BMI":
        return f"{value:.1f} ({bmi_category(value)})"
    if field == "GenHlth":
        return GENERAL_HEALTH[int(value)]
    if field == "Education":
        return EDUCATION[int(value)]
    if field == "PhysHlth":
        return f"{int(value)} of the last 30 days"
    return yes_no(value)


def build_recommendations(inputs: dict, risk_level: str, limit: int = 5) -> list:
    """Rule-based advice, most important first."""
    items = []

    def add(title, reason):
        items.append({"title": title, "reason": reason})

    if risk_level != "Low":
        add("Get a blood sugar test.",
            "A fasting glucose or HbA1c test at a clinic, lab or Puskesmas is the only way to know for sure.")
    elif inputs["Age"] >= 4:
        add("Get your blood sugar checked.",
            "Many guidelines recommend regular blood sugar screening from around age 35.")

    if inputs["BMI"] >= 25:
        add("Work toward a healthier weight.",
            f"Your BMI is {inputs['BMI']:.1f}. Losing 5 to 7% of body weight has been shown to cut diabetes risk in people at high risk.")
    elif inputs["BMI"] < 18.5:
        add("Talk to a professional about your weight.",
            f"Your BMI is {inputs['BMI']:.1f}, which is under the healthy range.")

    if inputs["PhysActivity"] == 0:
        add("Get moving a little more each week.",
            "You haven't been active in the last 30 days. Aim for 150 minutes a week of brisk walking, cycling or similar; even 10-minute walks add up.")
    if inputs["HighBP"] == 1:
        add("Keep your blood pressure under control.",
            "Check it regularly, follow your doctor's advice, and cut back on salt.")
    if inputs["HighChol"] == 1:
        add("Ask your doctor about your cholesterol.",
            "Eating more fibre and fewer fried and fatty foods can help.")
    if inputs["HeartDiseaseorAttack"] == 1:
        add("Keep up your heart check-ups.",
            "Heart disease shares risk factors with diabetes, so ask your doctor to include blood sugar in your check-ups.")
    if inputs["DiffWalk"] == 1:
        add("Ask a doctor about your trouble walking.",
            "A doctor or physiotherapist can suggest safe, low-impact ways to stay active.")
    if inputs["GenHlth"] >= 4 or inputs["PhysHlth"] >= 14:
        add("Don't ignore how you feel.",
            "If you often feel unwell, see a doctor instead of waiting for symptoms to get worse.")

    # Habits that help everyone; they fill the list when few risk factors apply.
    if inputs["PhysActivity"] == 1:
        add("Keep moving for at least 150 minutes a week.",
            "Brisk walking, cycling or jogging all count, and regular activity improves how your body uses sugar.")
    add("Fill half your plate with vegetables and fruit.",
        "Swap sugary drinks for water, and choose whole grains over refined ones when you can.")
    add("Check again in 3 to 6 months.",
        "Retake the questionnaire to see whether your changes are moving your score.")

    return items[:limit]
