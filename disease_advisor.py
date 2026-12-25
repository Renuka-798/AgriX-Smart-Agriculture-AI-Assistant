
import streamlit as st
from groq import Groq


# Reuse a cached Groq client
@st.cache_resource
def get_disease_groq_client():
    return Groq(
        api_key=st.secrets["GROQ_API_KEY"]
    )


def get_disease_advice(
    disease_name,
    crop_name="Unknown crop",
    language="English"
):

    try:
        client = get_disease_groq_client()

        language_instructions = {
            "English": """
            Respond completely in simple, farmer-friendly English.
            """,

            "Telugu": """
            Respond completely in natural Telugu.
            Use Telugu script (తెలుగు లిపి).
            Translate all headings, symptoms, explanations,
            precautions and management recommendations into Telugu.
            Do not respond in English, except for useful scientific
            terms in parentheses.
            """,

            "Hindi": """
            Respond completely in natural Hindi.
            Use Devanagari script (हिन्दी).
            Translate all headings, symptoms, explanations,
            precautions and management recommendations into Hindi.
            Do not respond in English, except for useful scientific
            terms in parentheses.
            """
        }

        selected_language = language_instructions.get(
            language,
            language_instructions["English"]
        )

        prompt = f"""
You are an agricultural expert helping farmers
understand crop diseases.

A CNN-based image classification model has predicted:

Crop: {crop_name}
Predicted disease: {disease_name}

Generate a detailed but easy-to-understand
agricultural explanation.

Use the following sections:

## 1. Disease Overview
Explain what this disease is and how it affects the crop.

## 2. Why This Disease Occurs
Explain the causes and environmental conditions
that encourage this disease.

## 3. Visible Symptoms
Describe the symptoms farmers can observe on leaves,
stems, fruits or other affected parts.

## 4. Precautions to Prevent Spread
Provide practical preventive measures.

## 5. Recommended Management
Explain cultural, biological and other suitable
management approaches wherever applicable.

## 6. Recovery and Monitoring Tips
Explain how farmers can monitor the crop and
reduce the risk of further damage.

LANGUAGE REQUIREMENT:
Selected language: {language}

{selected_language}

Important instructions:
- Provide crop-specific information wherever possible.
- Do not treat the CNN prediction as a confirmed diagnosis.
- Mention that image-based predictions can sometimes be incorrect.
- Do not invent pesticide names or chemical dosages.
- Recommend consulting local agricultural experts
  before applying chemical treatments.
- If the crop or disease is ambiguous, mention the uncertainty.
- Use headings and bullet points.
- Keep explanations easy for farmers to understand.
- Write every section in the selected language.
"""

        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are AgriX, an expert agricultural "
                        "assistant helping farmers. Always respond "
                        "in the language selected by the user."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=1500,
            temperature=0.5,
            timeout=30
        )

        advice = response.choices[0].message.content

        if advice:
            return advice

        return "AI guidance could not be generated. Please try again."

    except Exception as e:
        print("Disease advisor error:", repr(e))

        return (
            "Unable to generate AI disease guidance right now. "
            "Please check your Groq API configuration."
        )
