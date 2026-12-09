import html
import json
import os
import re

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from google import genai


# =========================================================
# Configuration
# =========================================================

load_dotenv()

st.set_page_config(
    page_title="Selinite",
    page_icon="🌐",
    layout="centered",
)

MODEL = "gemini-3.1-flash-lite"


# =========================================================
# Gemini client
# =========================================================

def create_client():
    api_key = None

    try:
        api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        pass

    if not api_key:
        api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY is missing. Add it to your "
            "Streamlit app secrets."
        )

    return genai.Client(api_key=api_key)


# =========================================================
# Languages
# =========================================================

LANGUAGES = {
    "English": "English",
    "Turkish": "Turkish",
    "Bulgarian": "Bulgarian",
    "German": "German",
    "French": "French",
    "Spanish": "Spanish",
    "Italian": "Italian",
    "Dutch": "Dutch",
    "Portuguese": "Portuguese",
    "Russian": "Russian",
    "Arabic": "Arabic",
    "Japanese": "Japanese",
    "Korean": "Korean",
    "Chinese": "Chinese",
    "Hindi": "Hindi",
}


# =========================================================
# Helpers
# =========================================================

def clean_youtube_url(url):
    url = url.strip()

    pattern = re.compile(
        r"^(https?://)?"
        r"(www\.)?"
        r"(youtube\.com|youtu\.be)/"
    )

    if not pattern.search(url):
        raise ValueError("Enter a valid public YouTube URL.")

    return url


def extract_response_text(response):
    """Support different response formats returned by the SDK."""

    if isinstance(response, str):
        return response

    text = getattr(response, "text", None)

    if text:
        return text

    outputs = getattr(response, "outputs", None)

    if outputs:
        collected = []

        for output in outputs:
            output_text = getattr(output, "text", None)

            if output_text:
                collected.append(output_text)

            content = getattr(output, "content", None)

            if isinstance(content, str):
                collected.append(content)

            elif content:
                for part in content:
                    part_text = getattr(part, "text", None)

                    if part_text:
                        collected.append(part_text)

        if collected:
            return "\n".join(collected)

    raise ValueError("Gemini returned an empty response.")


def parse_json_response(response_text):
    response_text = response_text.strip()

    # Remove Markdown code fences if Gemini added them.
    response_text = re.sub(
        r"^```(?:json)?\s*",
        "",
        response_text,
        flags=re.IGNORECASE,
    )

    response_text = re.sub(
        r"\s*```$",
        "",
        response_text,
    )

    try:
        return json.loads(response_text)

    except json.JSONDecodeError:
        # Try extracting the outermost JSON object.
        start = response_text.find("{")
        end = response_text.rfind("}")

        if start == -1 or end == -1 or end <= start:
            raise ValueError(
                "Gemini did not return valid translation data."
            )

        try:
            return json.loads(response_text[start:end + 1])

        except json.JSONDecodeError as error:
            raise ValueError(
                "Gemini returned malformed JSON."
            ) from error


def validate_translation_data(data):
    if not isinstance(data, dict):
        raise ValueError("Invalid response structure.")

    items = data.get("items")

    if not isinstance(items, list) or not items:
        raise ValueError(
            "No spoken subtitle sections were found."
        )

    cleaned_items = []

    for item in items:
        if not isinstance(item, dict):
            continue

        original = str(item.get("original", "")).strip()
        translation = str(item.get("translation", "")).strip()

        if not original and not translation:
            continue

        cleaned_items.append(
            {
                "original": original,
                "translation": translation,
            }
        )

    if not cleaned_items:
        raise ValueError(
            "No valid subtitle sections were returned."
        )

    return {
        "source_language": str(
            data.get("source_language", "Unknown")
        ),
        "items": cleaned_items,
    }


# =========================================================
# Translation
# =========================================================

@st.cache_data(show_spinner=False)
def translate_video(youtube_url, target_language):
    client = create_client()

    prompt = f"""
Transcribe the complete spoken content of this video and translate it
to {target_language}.

Return only valid JSON with exactly this structure:

{{
  "source_language": "detected language",
  "items": [
    {{
      "original": "original spoken text",
      "translation": "translated text"
    }}
  ]
}}

Rules:
- Preserve chronological order.
- Use natural subtitle-sized sections.
- Do not summarize the video.
- Do not omit spoken content.
- Preserve names, terminology, tone, and slang.
- Ignore music-only and sound-effect-only sections.
- Do not include timestamps.
- Do not include Markdown.
- Do not include explanations outside the JSON.
- If the original is already in {target_language}, repeat it as the
  translation.
"""

    response = client.interactions.create(
        model=MODEL,
        input=[
            {
                "type": "video",
                "uri": youtube_url,
            },
            {
                "type": "text",
                "text": prompt,
            },
        ],
    )

    response_text = extract_response_text(response)
    data = parse_json_response(response_text)

    return validate_translation_data(data)


# =========================================================
# Subtitle display
# =========================================================

def render_translation(data):
    source_language = html.escape(
        data.get("source_language", "Unknown")
    )

    subtitle_sections = []

    for item in data["items"]:
        original = html.escape(item["original"])
        translation = html.escape(item["translation"])

        original = original.replace("\n", "<br>")
        translation = translation.replace("\n", "<br>")

        subtitle_sections.append(
            f"""
            <section class="subtitle-section">
                <div class="original-text">
                    {original}
                </div>

                <div class="translated-text">
                    <em>{translation}</em>
                </div>
            </section>
            """
        )

    subtitles_html = "\n".join(subtitle_sections)

    page = f"""
    <div id="translation-root">
        <style>
            #translation-root {{
                font-family:
                    -apple-system,
                    BlinkMacSystemFont,
                    "Segoe UI",
                    sans-serif;
                color: #1f2937;
                line-height: 1.55;
                padding: 4px;
            }}

            #translation-root .language-info {{
                color: #6b7280;
                font-size: 0.9rem;
                margin-bottom: 14px;
            }}

            #translation-root .subtitle-section {{
                background: #ffffff;
                border: 1px solid #e5e7eb;
                border-radius: 10px;
                margin-bottom: 12px;
                padding: 14px 16px;
            }}

            #translation-root .original-text {{
                color: #111827;
                font-size: 1rem;
                margin-bottom: 8px;
            }}

            #translation-root .translated-text {{
                color: #2563eb;
                font-size: 1rem;
                border-top: 1px solid #f0f1f3;
                padding-top: 8px;
            }}

            #translation-root .translated-text em {{
                font-style: italic;
            }}

            @media (prefers-color-scheme: dark) {{
                #translation-root {{
                    color: #e5e7eb;
                }}

                #translation-root .language-info {{
                    color: #9ca3af;
                }}

                #translation-root .subtitle-section {{
                    background: #111827;
                    border-color: #374151;
                }}

                #translation-root .original-text {{
                    color: #f3f4f6;
                }}

                #translation-root .translated-text {{
                    color: #60a5fa;
                    border-top-color: #374151;
                }}
            }}
        </style>

        <div class="language-info">
            Detected source language: {source_language}
        </div>

        {subtitles_html}
    </div>
    """

    estimated_height = min(
        max(300, len(data["items"]) * 115),
        5000,
    )

    components.html(
        page,
        height=estimated_height,
        scrolling=True,
    )


# =========================================================
# Streamlit interface
# =========================================================

st.title("🌐 Selinite")
st.caption(
    "Translate the spoken content of a public YouTube video."
)

youtube_url = st.text_input(
    "YouTube URL",
    placeholder="https://www.youtube.com/watch?v=...",
)

target_language = st.selectbox(
    "Translate to",
    options=list(LANGUAGES.keys()),
)

translate_button = st.button(
    "Translate",
    type="primary",
    use_container_width=True,
)

if translate_button:
    try:
        valid_url = clean_youtube_url(youtube_url)

        with st.spinner(
            "Transcribing and translating the video..."
        ):
            result = translate_video(
                valid_url,
                LANGUAGES[target_language],
            )

        st.success("Translation completed.")
        render_translation(result)

    except Exception as error:
        st.error(str(error))
