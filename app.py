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

CACHE_TTL = 60 * 60 * 24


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
# Gemini client
# =========================================================

def get_api_key():
    """
    Read the Gemini API key from Streamlit Secrets or
    environment variables.
    """

    try:
        api_key = st.secrets.get(
            "GEMINI_API_KEY"
        )

        if api_key:
            return api_key

    except Exception:
        pass

    api_key = os.getenv(
        "GEMINI_API_KEY"
    )

    if api_key:
        return api_key

    api_key = os.getenv(
        "GOOGLE_API_KEY"
    )

    if api_key:
        return api_key

    raise ValueError(
        "GEMINI_API_KEY is missing. Add it to the "
        "Streamlit app secrets."
    )


def create_client():
    return genai.Client(
        api_key=get_api_key()
    )


# =========================================================
# YouTube URL handling
# =========================================================

def extract_video_id(url):
    """
    Extract an 11-character YouTube video ID.

    Supported formats:

    youtube.com/watch?v=
    youtu.be/
    youtube.com/embed/
    youtube.com/shorts/
    youtube.com/live/
    """

    if not isinstance(url, str):
        return None

    url = url.strip()

    patterns = [
        (
            r"(?:youtube\.com/watch\?"
            r"(?:[^#]*&)?v=)"
            r"([A-Za-z0-9_-]{11})"
        ),
        (
            r"(?:youtu\.be/)"
            r"([A-Za-z0-9_-]{11})"
        ),
        (
            r"(?:youtube\.com/embed/)"
            r"([A-Za-z0-9_-]{11})"
        ),
        (
            r"(?:youtube\.com/shorts/)"
            r"([A-Za-z0-9_-]{11})"
        ),
        (
            r"(?:youtube\.com/live/)"
            r"([A-Za-z0-9_-]{11})"
        ),
    ]

    for pattern in patterns:
        match = re.search(
            pattern,
            url,
            flags=re.IGNORECASE,
        )

        if match:
            return match.group(1)

    return None


def canonical_youtube_url(url):
    """
    Convert the submitted URL to a standard YouTube
    watch URL.
    """

    video_id = extract_video_id(
        url
    )

    if not video_id:
        raise ValueError(
            "Invalid YouTube URL."
        )

    return (
        "https://www.youtube.com/watch"
        f"?v={video_id}"
    )


# =========================================================
# Gemini output handling
# =========================================================

def remove_json_fences(text):
    """
    Remove optional Markdown JSON fences.
    """

    if not text:
        raise ValueError(
            "Gemini returned an empty response."
        )

    text = text.strip()

    text = re.sub(
        r"^```(?:json)?\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )

    text = re.sub(
        r"\s*```$",
        "",
        text,
    )

    return text.strip()


def parse_json_response(text):
    """
    Parse Gemini's JSON response.

    If Gemini adds text outside the JSON object,
    extract the outermost object.
    """

    text = remove_json_fences(
        text
    )

    try:
        return json.loads(
            text
        )

    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")

        if (
            start == -1
            or end == -1
            or end <= start
        ):
            raise ValueError(
                "Gemini did not return valid JSON."
            )

        try:
            return json.loads(
                text[start:end + 1]
            )

        except json.JSONDecodeError as exc:
            raise ValueError(
                "Gemini returned incomplete JSON. "
                "The video may be too long for one "
                "response."
            ) from exc


def validate_result(data):
    """
    Validate and normalize Gemini's response.
    """

    if not isinstance(data, dict):
        raise ValueError(
            "Gemini returned an unexpected result."
        )

    source_language = str(
        data.get(
            "source_language",
            "Unknown",
        )
    ).strip()

    raw_items = data.get(
        "items"
    )

    if not isinstance(raw_items, list):
        raise ValueError(
            "Gemini did not return subtitle items."
        )

    items = []

    for raw_item in raw_items:
        if not isinstance(
            raw_item,
            dict,
        ):
            continue

        original = raw_item.get(
            "original"
        )

        translation = raw_item.get(
            "translation"
        )

        if not isinstance(
            original,
            str,
        ):
            continue

        if not isinstance(
            translation,
            str,
        ):
            continue

        original = original.strip()
        translation = translation.strip()

        if not original:
            continue

        if not translation:
            continue

        items.append(
            {
                "original": original,
                "translation": translation,
            }
        )

    if not items:
        raise ValueError(
            "No spoken transcript could be extracted. "
            "The video may be private, age-restricted, "
            "unavailable, silent, or unsupported."
        )

    return {
        "source_language": source_language,
        "items": items,
    }


# =========================================================
# Gemini video translation
# =========================================================

@st.cache_data(
    ttl=CACHE_TTL,
    show_spinner=False,
)
def translate_youtube_video(
    youtube_url,
    target_language,
):
    """
    Send a public YouTube URL directly to Gemini.

    The Streamlit server does not download the video or
    contact the YouTube transcript endpoints.
    """

    client = create_client()

    prompt = f"""
Transcribe the complete spoken content of this video and
translate it into {target_language}.

Return only one valid JSON object with this structure:

{{
  "source_language": "detected source language",
  "items": [
    {{
      "original": "original spoken subtitle",
      "translation": "translation into {target_language}"
    }}
  ]
}}

Rules:

- Transcribe all spoken content in chronological order.
- Do not summarize.
- Do not omit spoken sentences.
- Do not invent content.
- Divide the speech into natural subtitle-sized segments.
- Each original segment must have one matching translation.
- Preserve names and technical terminology.
- Preserve conversational tone and slang.
- Ignore music-only and sound-effect-only sections.
- Do not include timestamps.
- Do not include Markdown.
- Do not include code fences.
- Do not add explanations outside the JSON.
- If the source is already {target_language}, repeat the
  original text in the translation field.
"""

    try:
        interaction = client.interactions.create(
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

    except Exception as exc:
        message = str(exc)
        lower_message = message.lower()

        if (
            "429" in message
            or "resource_exhausted" in lower_message
            or "quota" in lower_message
            or "rate limit" in lower_message
        ):
            raise ValueError(
                "The Gemini free quota is temporarily "
                "exhausted. Wait for the quota to reset "
                "and try again."
            ) from exc

        if (
            "403" in message
            or "permission_denied" in lower_message
            or "permission" in lower_message
        ):
            raise ValueError(
                "Gemini rejected the request. Check that "
                "the API key is valid and that the Gemini "
                "API is enabled."
            ) from exc

        if (
            "404" in message
            or "not_found" in lower_message
            or "not found" in lower_message
        ):
            raise ValueError(
                "Gemini 3.1 Flash-Lite or the YouTube "
                "video could not be found. Make sure the "
                "video is public and the google-genai "
                "package is current."
            ) from exc

        if (
            "youtube" in lower_message
            and (
                "unsupported" in lower_message
                or "invalid" in lower_message
            )
        ):
            raise ValueError(
                "Gemini could not access this YouTube "
                "video. It may be private, restricted, "
                "region-blocked, or unavailable."
            ) from exc

        raise ValueError(
            "Gemini could not process the video:\n\n"
            f"{message}"
        ) from exc

    response_text = getattr(
        interaction,
        "output_text",
        None,
    )

    if not response_text:
        raise ValueError(
            "Gemini returned no transcript. The video "
            "may be private, restricted, unavailable, "
            "or too long."
        )

    data = parse_json_response(
        response_text
    )

    return validate_result(
        data
    )


# =========================================================
# Text export
# =========================================================

def make_plain_text(items):
    """
    Produce text with the original line followed by its
    translation.
    """

    return "\n\n".join(
        (
            item["original"]
            + "\n"
            + item["translation"]
        )
        for item in items
    )


def make_html_document(items):
    """
    Produce an HTML document containing rich text.

    The translated text is italic.
    """

    paragraphs = []

    for item in items:
        original = html.escape(
            item["original"]
        )

        translation = html.escape(
            item["translation"]
        )

        paragraphs.append(
            "<p>"
            f"{original}<br>"
            f"<i>{translation}</i>"
            "</p>"
        )

    body = "\n".join(
        paragraphs
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Translated transcript</title>

<style>
body {{
    font-family:
        -apple-system,
        BlinkMacSystemFont,
        "Segoe UI",
        Arial,
        sans-serif;

    max-width: 900px;
    margin: 40px auto;
    padding: 0 20px;
    line-height: 1.55;
}}

p {{
    margin-bottom: 20px;
}}
</style>
</head>

<body>
{body}
</body>
</html>
"""


# =========================================================
# Rich result component
# =========================================================

def show_rich_result(items):
    """
    Display translated subtitles with a rich-text copy
    button.

    The translated text is italic.
    """

    serialized_items = json.dumps(
        items,
        ensure_ascii=False,
    )

    # Prevent a subtitle from closing the script element.
    serialized_items = serialized_items.replace(
        "</",
        "<\\/",
    )

    component_html = f"""
<div id="translator-root">

    <div class="toolbar">
        <button
            id="copy-button"
            type="button"
        >
            Copy
        </button>
    </div>

    <div id="transcript"></div>

</div>

<style>
#translator-root {{
    font-family:
        -apple-system,
        BlinkMacSystemFont,
        "Segoe UI",
        sans-serif;

    color: #262730;
    width: 100%;
}}

.toolbar {{
    position: sticky;
    top: 0;
    z-index: 10;

    display: flex;
    justify-content: flex-end;

    padding: 4px 0 12px 0;
    background: white;
}}

#copy-button {{
    border: 1px solid #d6d6d6;
    border-radius: 8px;

    background: white;
    color: #262730;

    padding: 7px 14px;

    font-size: 14px;
    font-weight: 500;

    cursor: pointer;
}}

#copy-button:hover {{
    background: #f0f2f6;
}}

#copy-button:active {{
    transform: translateY(1px);
}}

#copy-button.success {{
    color: #138a36;
    border-color: #138a36;
}}

#copy-button.error {{
    color: #d32f2f;
    border-color: #d32f2f;
}}

.subtitle-pair {{
    margin-bottom: 20px;
}}

.original {{
    margin-bottom: 4px;
    line-height: 1.55;
}}

.translation {{
    font-style: italic;
    line-height: 1.55;
}}

@media (prefers-color-scheme: dark) {{
    #translator-root {{
        color: #fafafa;
    }}

    .toolbar {{
        background: #0e1117;
    }}

    #copy-button {{
        background: #0e1117;
        color: #fafafa;
        border-color: #555;
    }}

    #copy-button:hover {{
        background: #262730;
    }}
}}
</style>

<script>
(function() {{

    const items = {serialized_items};

    const root =
        document.getElementById(
            "translator-root"
        );

    const transcript =
        root.querySelector(
            "#transcript"
        );

    const copyButton =
        root.querySelector(
            "#copy-button"
        );


    // -------------------------------------------------
    // Render subtitles safely
    // -------------------------------------------------

    const fragment =
        document.createDocumentFragment();

    for (const item of items) {{

        const pair =
            document.createElement("div");

        pair.className =
            "subtitle-pair";


        const original =
            document.createElement("div");

        original.className =
            "original";

        original.textContent =
            item.original;


        const translation =
            document.createElement("div");

        translation.className =
            "translation";

        translation.textContent =
            item.translation;


        pair.appendChild(
            original
        );

        pair.appendChild(
            translation
        );

        fragment.appendChild(
            pair
        );
    }}

    transcript.appendChild(
        fragment
    );


    // -------------------------------------------------
    // Helpers
    // -------------------------------------------------

    function escapeHtml(value) {{

        return String(value)
            .replace(
                /&/g,
                "&amp;"
            )
            .replace(
                /</g,
                "&lt;"
            )
            .replace(
                />/g,
                "&gt;"
            )
            .replace(
                /"/g,
                "&quot;"
            )
            .replace(
                /'/g,
                "&#039;"
            );
    }}


    function showStatus(
        text,
        className
    ) {{

        const previous =
            copyButton.textContent;

        copyButton.textContent =
            text;

        copyButton.classList.add(
            className
        );

        setTimeout(
            () => {{

                copyButton.textContent =
                    previous;

                copyButton.classList.remove(
                    className
                );

            }},
            1600
        );
    }}


    // -------------------------------------------------
    // Copy transcript
    // -------------------------------------------------

    async function copyResult() {{

        const htmlParagraphs =
            items.map(
                item =>
                    "<p>"
                    + escapeHtml(
                        item.original
                    )
                    + "<br><i>"
                    + escapeHtml(
                        item.translation
                    )
                    + "</i></p>"
            );

        const htmlText =
            htmlParagraphs.join("");

        const plainText =
            items
            .map(
                item =>
                    item.original
                    + "\\n"
                    + item.translation
            )
            .join(
                "\\n\\n"
            );

        try {{

            if (
                navigator.clipboard
                && window.ClipboardItem
            ) {{

                const clipboardItem =
                    new ClipboardItem({{

                        "text/html":
                            new Blob(
                                [htmlText],
                                {{
                                    type:
                                        "text/html"
                                }}
                            ),

                        "text/plain":
                            new Blob(
                                [plainText],
                                {{
                                    type:
                                        "text/plain"
                                }}
                            )
                    }});

                await navigator.clipboard.write(
                    [clipboardItem]
                );

            }} else {{

                await navigator.clipboard.writeText(
                    plainText
                );
            }}

            showStatus(
                "Copied",
                "success"
            );

        }} catch (error) {{

            try {{

                const textArea =
                    document.createElement(
                        "textarea"
                    );

                textArea.value =
                    plainText;

                textArea.style.position =
                    "absolute";

                textArea.style.left =
                    "-9999px";

                document.body.appendChild(
                    textArea
                );

                textArea.select();

                document.execCommand(
                    "copy"
                );

                textArea.remove();

                showStatus(
                    "Copied as text",
                    "success"
                );

            }} catch (fallbackError) {{

                showStatus(
                    "Copy failed",
                    "error"
                );
            }}
        }}
    }}


    copyButton.addEventListener(
        "click",
        copyResult
    );

}})();
</script>
"""

    # components.v1 does not resize automatically.
    # Limit the embedded area and allow scrolling for
    # long transcripts.
    estimated_height = (
        100
        + len(items) * 90
    )

    component_height = min(
        max(
            estimated_height,
            350,
        ),
        5000,
    )

    components.html(
        component_html,
        height=component_height,
        scrolling=True,
    )


# =========================================================
# Streamlit UI
# =========================================================

st.title(
    "🌐 YouTube Transcript Translator"
)

st.write(
    "Translate a public YouTube video while preserving "
    "the original spoken content and conversational context."
)

youtube_url = st.text_input(
    "YouTube URL",
    placeholder=(
        "https://www.youtube.com/watch?v=..."
    ),
)

target_language = st.selectbox(
    "Translate to",
    list(
        LANGUAGES.keys()
    ),
    index=0,
)

translate_button = st.button(
    "Translate",
    type="primary",
    use_container_width=True,
)


# =========================================================
# Main operation
# =========================================================

if translate_button:

    if not youtube_url.strip():
        st.error(
            "Please enter a YouTube URL."
        )

        st.stop()

    try:
        normalized_url = canonical_youtube_url(
            youtube_url
        )

        with st.spinner(
            "Transcribing and translating with "
            "Gemini 3.1 Flash-Lite..."
        ):
            result = translate_youtube_video(
                normalized_url,
                LANGUAGES[target_language],
            )

        items = result["items"]

        st.success(
            f"Translation complete: "
            f"{len(items)} subtitle segments."
        )

        st.info(
            "Detected source language: "
            f"**{result['source_language']}**"
        )

        st.divider()

        st.subheader(
            "Result"
        )

        show_rich_result(
            items
        )

        plain_text = make_plain_text(
            items
        )

        rich_html = make_html_document(
            items
        )

        col1, col2 = st.columns(2)

        with col1:
            st.download_button(
                label="Download text",
                data=plain_text,
                file_name=(
                    "translated_transcript.txt"
                ),
                mime=(
                    "text/plain; charset=utf-8"
                ),
                use_container_width=True,
            )

        with col2:
            st.download_button(
                label="Download rich text",
                data=rich_html,
                file_name=(
                    "translated_transcript.html"
                ),
                mime=(
                    "text/html; charset=utf-8"
                ),
                use_container_width=True,
            )

    except Exception as exc:
        st.error(
            "Something went wrong:\n\n"
            f"{str(exc)}"
        )
