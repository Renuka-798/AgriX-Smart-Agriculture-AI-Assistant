
import streamlit as st
from groq import Groq


@st.cache_resource
def get_groq_client():
    """Create and reuse the Groq API client."""

    api_key = st.secrets.get("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing from Streamlit secrets."
        )

    return Groq(api_key=api_key)


def generate_farming_guidance(
    module,
    region,
    soil,
    crop,
    rainfall,
    temperature,
    weather,
    days_to_harvest,
    yield_tons,
    prediction,
    fertilizer_used=None,
    language="English"
):
    """Generate personalized farming guidance in the selected language."""

    try:
        client = get_groq_client()

        if module == "irrigation":

            farming_task = """
            Generate an intelligent irrigation recommendation.

            Explain:
            1. Why irrigation is or is not recommended.
            2. Suitable irrigation methods for this crop and soil.
            3. Water management guidance.
            4. Suitable irrigation timing.
            5. How to monitor soil moisture.
            6. Precautions against over-irrigation and water stress.

            If irrigation is required, explain how to manage it.
            If irrigation is not required, explain how to monitor
            moisture and when to reassess.

            Do not invent exact water quantities or intervals.
            """

        elif module == "fertilizer":

            farming_task = """
            Generate an intelligent fertilizer recommendation.

            Explain:
            1. Why fertilizer is or is not recommended.
            2. Suitable fertilizer types to consider for this crop.
            3. Nitrogen, phosphorus and potassium requirements.
            4. Application methods.
            5. Suitable application timing.
            6. Precautions against excessive fertilizer use.

            Do not invent exact fertilizer dosages or NPK quantities.
            Recommend soil testing before specifying exact quantities.
            Clearly distinguish general guidance from a confirmed
            soil-specific fertilizer prescription.
            """

        else:
            raise ValueError("Unsupported farming module.")

        language_instructions = {
            "English": """
                Respond completely in English.
                Use simple, farmer-friendly English.
            """,

            "Telugu": """
                Respond completely in natural Telugu language.
                Use Telugu script (తెలుగు లిపి).
                Translate headings, explanations, precautions and
                recommendations into Telugu.
                Do not write the response in English.
                Keep technical agricultural terms in Telugu,
                with English terms in parentheses only when useful.
            """,

            "Hindi": """
                Respond completely in natural Hindi language.
                Use Devanagari script (हिन्दी).
                Translate headings, explanations, precautions and
                recommendations into Hindi.
                Do not write the response in English.
                Keep technical agricultural terms in Hindi,
                with English terms in parentheses only when useful.
            """
        }

        selected_language_instruction = language_instructions.get(
            language,
            language_instructions["English"]
        )

        user_input = f"""
        Generate farming guidance using these details:

        Module: {module}
        Region: {region}
        Soil Type: {soil}
        Crop: {crop}
        Rainfall: {rainfall} mm
        Temperature: {temperature} Celsius
        Weather: {weather}
        Days to Harvest: {days_to_harvest}
        Yield: {yield_tons} tons per hectare

        ML Model Prediction: {prediction}
        Fertilizer Already Used: {fertilizer_used}

        Task:
        {farming_task}

        LANGUAGE REQUIREMENT:
        Selected Language: {language}

        {selected_language_instruction}

        Important:
        - Respect the ML model prediction.
        - Do not change the prediction.
        - Personalize advice using the supplied information.
        - Never invent measurements or scientific facts.
        - Give practical, clearly structured advice.
        - Mention uncertainties where information is insufficient.
        - All headings and explanations must use the selected language.
        """

        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are AgriX, an expert agricultural AI "
                        "assistant providing responsible and practical "
                        "farming guidance. Always follow the user's "
                        "selected response language. Never fabricate "
                        "scientific data, fertilizer dosages or water "
                        "requirements."
                    )
                },
                {
                    "role": "user",
                    "content": user_input
                }
            ],
            temperature=0.3,
            max_tokens=1500,
            timeout=30
        )

        advice = response.choices[0].message.content

        if advice:
            return advice

        return "AI guidance could not be generated. Please try again."

    except Exception as e:
        print("Farming guidance error:", repr(e))
        return (
            "Unable to generate AI farming guidance right now. "
            "Please check your Groq API configuration."
        )
