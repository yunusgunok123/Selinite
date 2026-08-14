import re

import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types
from youtube_transcript_api import YouTubeTranscriptApi


# =========================================================
# Configuration
# =========================================================

load_dotenv()

client = genai.Client()

MODEL = "gemini-3.1-flash-lite"

# Approximate maximum number of characters in one
# Gemini request.
#
# Larger values:
#   - fewer API requests
#   - less repeated prompt overhead
#
# Smaller values:
#   - smaller individual requests
#   - slightly more contextual boundaries
MAX_BATCH_CHARS = 12000

MAX_TRANSLATION_RETRIES = 2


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
# YouTube utilities
# =========================================================

def extract_video_id(url):
    patterns = [
        r"(?:youtube\.com/watch\?v=)([^&]+)",
        r"(?:youtu\.be/)([^?&]+)",
        r"(?:youtube\.com/embed/)([^?&]+)",
        r"(?:youtube\.com/shorts/)([^?&]+)",
    ]

    for pattern in patterns:
        match = re.search(pattern, url)

        if match:
            return match.group(1)

    return None


def get_transcript(video_id):
    """
    Get the best available transcript.

    Preference:
        1. Manually created
        2. Auto-generated

    The source language comes directly from YouTube.
    No Gemini language-detection request is required.
    """

    api = YouTubeTranscriptApi()

    transcript_list = list(
        api.list(video_id)
    )

    if not transcript_list:
        raise ValueError(
            "No transcripts are available for this video."
        )

    # Prefer manually created transcripts.
    manual_transcripts = [
        transcript
        for transcript in transcript_list
        if not transcript.is_generated
    ]

    if manual_transcripts:
        selected = manual_transcripts[0]

    else:
        generated_transcripts = [
            transcript
            for transcript in transcript_list
            if transcript.is_generated
        ]

        if not generated_transcripts:
            raise ValueError(
                "No usable transcripts are available."
            )

        selected = generated_transcripts[0]

    transcript = selected.fetch()

    return {
        "language": selected.language,
        "is_generated": selected.is_generated,
        "lines": [
            {
                "text": snippet.text,
                "start": snippet.start,
                "duration": snippet.duration,
            }
            for snippet in transcript
        ],
    }


# =========================================================
# Subtitle utilities
# =========================================================

def is_non_speech(text):
    """
    Detect subtitle lines that contain only music/sound
    annotations.

    These are preserved locally and are not sent to Gemini.
    """

    text = text.strip()

    if not text:
        return True

    # Music symbols:
    # ♪
    # ♪♪♪
    # [♪♪♪]
    # (♫♫)
    if re.fullmatch(
        r"[\[\(]?\s*(?:♪|♫|🎵|🎶)+\s*[\]\)]?",
        text,
    ):
        return True

    # Common subtitle annotations.
    if re.fullmatch(
        r"[\[\(]\s*"
        r"(?:music|instrumental|applause|laughter)"
        r"\s*[\]\)]",
        text,
        flags=re.IGNORECASE,
    ):
        return True

    return False


# =========================================================
# Batch creation
# =========================================================

def make_batches(
    lines,
    max_chars=MAX_BATCH_CHARS,
):
    """
    Split subtitle lines by approximate character count.

    This is better than a fixed number of lines because
    subtitle lengths vary substantially.
    """

    batches = []

    current_batch = []
    current_chars = 0

    for line in lines:

        line_chars = len(line)

        if (
            current_batch
            and current_chars + line_chars > max_chars
        ):
            batches.append(current_batch)

            current_batch = []
            current_chars = 0

        current_batch.append(line)
        current_chars += line_chars

    if current_batch:
        batches.append(current_batch)

    return batches


# =========================================================
# Gemini translation
# =========================================================

def translate_batch(
    lines,
    target_language,
    source_language,
):
    """
    Translate one subtitle batch.

    Numeric IDs guarantee that the mapping between input
    subtitles and output translations can be checked.
    """

    translatable = []

    # Keeps original subtitle order.
    result = [None] * len(lines)

    # -----------------------------------------------------
    # Separate non-speech lines
    # -----------------------------------------------------

    for i, line in enumerate(lines):

        if is_non_speech(line):

            # No API call needed.
            result[i] = line

        else:

            translatable.append(
                {
                    "id": i,
                    "text": line,
                }
            )

    # Nothing needs translation.
    if not translatable:
        return result

    # -----------------------------------------------------
    # Compact input
    # -----------------------------------------------------

    input_text = "\n".join(
        f'{item["id"]}: {item["text"]}'
        for item in translatable
    )

    prompt = f"""
Translate these subtitle lines from {source_language} to {target_language}.

Each numbered line is a separate subtitle.

Rules:
- Return exactly one translation for every ID.
- Keep every ID unchanged.
- Do not omit, merge, split, or duplicate subtitles.
- Preserve conversational context, tone, slang, names and terminology.
- Make the translation natural for subtitles.
- Output no explanations.

INPUT:
{input_text}
"""

    last_error = None

    # -----------------------------------------------------
    # Retry
    # -----------------------------------------------------

    for _ in range(MAX_TRANSLATION_RETRIES):

        try:

            response = client.models.generate_content(
                model=MODEL,
                contents=prompt,

                config=types.GenerateContentConfig(

                    system_instruction=(
                        "You are a professional subtitle translator."
                    ),

                    # Force JSON output.
                    response_mime_type="application/json",

                    # Require:
                    #
                    # [
                    #   {"id": 0, "translation": "..."},
                    #   {"id": 1, "translation": "..."}
                    # ]
                    response_schema={
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {
                                    "type": "integer"
                                },
                                "translation": {
                                    "type": "string"
                                },
                            },
                            "required": [
                                "id",
                                "translation",
                            ],
                        },
                    },

                    # Translation usually does not require
                    # extensive reasoning.
                    thinking_config=types.ThinkingConfig(
                        thinking_level="minimal"
                    ),
                ),
            )

            translated = response.parsed

            if not translated:
                raise ValueError(
                    "Gemini returned an empty response."
                )

            # -------------------------------------------------
            # Validate IDs
            # -------------------------------------------------

            expected_ids = {
                item["id"]
                for item in translatable
            }

            returned_ids = [
                item["id"]
                for item in translated
            ]

            returned_id_set = set(
                returned_ids
            )

            missing_ids = (
                expected_ids -
                returned_id_set
            )

            extra_ids = (
                returned_id_set -
                expected_ids
            )

            duplicate_ids = {
                item_id
                for item_id in returned_ids
                if returned_ids.count(item_id) > 1
            }

            if missing_ids:
                raise ValueError(
                    "Gemini omitted subtitle IDs: "
                    f"{sorted(missing_ids)}"
                )

            if extra_ids:
                raise ValueError(
                    "Gemini returned unexpected IDs: "
                    f"{sorted(extra_ids)}"
                )

            if duplicate_ids:
                raise ValueError(
                    "Gemini returned duplicate IDs: "
                    f"{sorted(duplicate_ids)}"
                )

            if len(translated) != len(translatable):
                raise ValueError(
                    "Gemini returned "
                    f"{len(translated)} translations "
                    f"for {len(translatable)} subtitles."
                )

            # -------------------------------------------------
            # Reconstruct original order
            # -------------------------------------------------

            translated_by_id = {
                item["id"]: item["translation"]
                for item in translated
            }

            for item in translatable:

                index = item["id"]

                result[index] = (
                    translated_by_id[index]
                )

            # Final sanity check.
            if any(
                translation is None
                for translation in result
            ):
                raise ValueError(
                    "Some subtitle translations are missing."
                )

            return result

        except Exception as e:

            last_error = e

    raise ValueError(
        "Translation failed after "
        f"{MAX_TRANSLATION_RETRIES} attempts: "
        f"{last_error}"
    )


# =========================================================
# Full transcript translation
# =========================================================

def translate_transcript(
    transcript,
    target_language,
):
    """
    Translate the complete transcript.

    Source language is obtained from YouTube.
    """

    lines = [
        item["text"]
        for item in transcript["lines"]
    ]

    total = len(lines)

    if total == 0:
        return []

    # YouTube already provides this.
    source_language = transcript["language"]

    st.info(
        f"Source language: **{source_language}**"
    )

    # -----------------------------------------------------
    # Create batches
    # -----------------------------------------------------

    batches = make_batches(
        lines,
        MAX_BATCH_CHARS,
    )

    total_batches = len(batches)

    st.caption(
        f"Using {total_batches} translation batches."
    )

    results = []

    progress = st.progress(0)

    # -----------------------------------------------------
    # Translate
    # -----------------------------------------------------

    for batch_number, batch in enumerate(
        batches,
        start=1,
    ):

        translations = translate_batch(
            batch,
            target_language,
            source_language,
        )

        if len(translations) != len(batch):
            raise ValueError(
                "Translation count does not match "
                "the number of subtitle lines."
            )

        for original, translation in zip(
            batch,
            translations,
        ):

            results.append(
                {
                    "original": original,
                    "translation": translation,
                }
            )

        progress.progress(
            batch_number / total_batches
        )

    progress.empty()

    return results


# =========================================================
# Streamlit V2 rich-text component
# =========================================================

RICH_TEXT_COMPONENT_HTML = """
<div class="translator-root">

    <div class="toolbar">
        <button id="copy-button" class="copy-button">
            Copy
        </button>
    </div>

    <div id="transcript" class="transcript">
    </div>

</div>
"""


RICH_TEXT_COMPONENT_CSS = """
.translator-root {
    font-family:
        -apple-system,
        BlinkMacSystemFont,
        "Segoe UI",
        sans-serif;

    color: var(--st-text-color);

    width: 100%;
}

.toolbar {
    position: sticky;
    top: 0;
    z-index: 10;

    display: flex;
    justify-content: flex-end;

    padding: 4px 0 12px 0;

    background: var(--st-background-color);
}

.copy-button {
    border: 1px solid var(--st-border-color);
    border-radius: 8px;

    background: var(--st-background-color);
    color: var(--st-text-color);

    padding: 7px 14px;

    font-size: 14px;
    font-weight: 500;

    cursor: pointer;

    transition:
        background 0.15s,
        border-color 0.15s;
}

.copy-button:hover {
    background: var(--st-secondary-background-color);
}

.copy-button:active {
    transform: translateY(1px);
}

.copy-button.success {
    color: var(--st-primary-color);
}

.copy-button.error {
    color: #d32f2f;
}

.transcript {
    width: 100%;
}

.subtitle-pair {
    margin-bottom: 20px;
}

.original {
    font-style: italic;
    margin-bottom: 4px;
    line-height: 1.55;
}

.translation {
    line-height: 1.55;
}
"""


RICH_TEXT_COMPONENT_JS = """
export default function(component) {

    const {
        data,
        parentElement,
    } = component;


    const transcript =
        parentElement.querySelector(
            "#transcript"
        );

    const copyButton =
        parentElement.querySelector(
            "#copy-button"
        );


    // -----------------------------------------------------
    // Render transcript
    // -----------------------------------------------------

    transcript.replaceChildren();


    const fragment =
        document.createDocumentFragment();


    for (const item of data.items) {

        const pair =
            document.createElement("div");

        pair.className =
            "subtitle-pair";


        const original =
            document.createElement("div");

        original.className =
            "original";

        // textContent is intentionally used here instead
        // of innerHTML. This prevents transcript/LLM output
        // from being interpreted as HTML.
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
    }


    transcript.appendChild(
        fragment
    );


    // -----------------------------------------------------
    // Rich clipboard copy
    // -----------------------------------------------------

    async function copyRichText() {

        /*
         * We deliberately build the clipboard content from
         * the DOM rather than directly inserting LLM output
         * into HTML.
         */

        const paragraphs = [];


        for (const item of data.items) {

            // Escape HTML-sensitive characters.
            const original =
                escapeHtml(
                    item.original
                );

            const translation =
                escapeHtml(
                    item.translation
                );


            paragraphs.push(
                "<p>" +
                "<i>" +
                original +
                "</i><br>" +
                translation +
                "</p>"
            );
        }


        const htmlText =
            paragraphs.join("");


        const plainText =
            data.items
                .map(
                    item =>
                        item.original +
                        "\\n" +
                        item.translation
                )
                .join("\\n\\n");


        try {

            const htmlBlob =
                new Blob(
                    [htmlText],
                    {
                        type: "text/html"
                    }
                );


            const textBlob =
                new Blob(
                    [plainText],
                    {
                        type: "text/plain"
                    }
                );


            const clipboardItem =
                new ClipboardItem({
                    "text/html":
                        htmlBlob,

                    "text/plain":
                        textBlob
                });


            await navigator.clipboard.write([
                clipboardItem
            ]);


            showCopied(
                "Copied"
            );

        } catch (error) {

            console.error(
                "Rich clipboard failed:",
                error
            );


            // Plain-text fallback.
            try {

                await navigator.clipboard.writeText(
                    plainText
                );


                showCopied(
                    "Copied as text"
                );

            } catch (fallbackError) {

                console.error(
                    "Clipboard fallback failed:",
                    fallbackError
                );


                showError();
            }
        }
    }


    // -----------------------------------------------------
    // Helpers
    // -----------------------------------------------------

    function escapeHtml(value) {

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
    }


    function showCopied(text) {

        const previous =
            copyButton.textContent;


        copyButton.textContent =
            text;

        copyButton.classList.add(
            "success"
        );


        setTimeout(
            () => {

                copyButton.textContent =
                    previous;

                copyButton.classList.remove(
                    "success"
                );

            },
            1500
        );
    }


    function showError() {

        const previous =
            copyButton.textContent;


        copyButton.textContent =
            "Copy failed";

        copyButton.classList.add(
            "error"
        );


        setTimeout(
            () => {

                copyButton.textContent =
                    previous;

                copyButton.classList.remove(
                    "error"
                );

            },
            2000
        );
    }


    // -----------------------------------------------------
    // Connect button
    // -----------------------------------------------------

    copyButton.onclick =
        copyRichText;
}
"""


# Register the V2 component once.
rich_text_component = (
    st.components.v2.component(
        name="youtube_translator_rich_text",
        html=RICH_TEXT_COMPONENT_HTML,
        css=RICH_TEXT_COMPONENT_CSS,
        js=RICH_TEXT_COMPONENT_JS,
    )
)


def show_rich_result(translated):
    """
    Render translated subtitles using the Streamlit V2
    component.

    The component:
        - renders the result
        - keeps the Copy button at the top
        - copies rich HTML + plain text
    """

    rich_text_component(
        data={
            "items": translated
        }
    )


# =========================================================
# Streamlit UI
# =========================================================

st.set_page_config(
    page_title="Selinite",
    page_icon="🌐",
    layout="centered",
)


st.title(
    "🌐 YouTube Transcript Translator"
)


st.write(
    "Enter a YouTube link and translate its transcript "
    "while preserving conversational context."
)


youtube_url = st.text_input(
    "YouTube URL",
    placeholder=(
        "https://www.youtube.com/watch?v=..."
    ),
)


target_language = st.selectbox(
    "Translate to",
    list(LANGUAGES.keys()),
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

    # -----------------------------------------------------
    # Validate URL
    # -----------------------------------------------------

    if not youtube_url:

        st.error(
            "Please enter a YouTube URL."
        )

        st.stop()


    video_id = extract_video_id(
        youtube_url
    )


    if not video_id:

        st.error(
            "Invalid YouTube URL."
        )

        st.stop()


    try:

        # -------------------------------------------------
        # Get transcript
        # -------------------------------------------------

        with st.spinner(
            "Getting transcript..."
        ):

            transcript = get_transcript(
                video_id
            )


        if not transcript["lines"]:

            st.error(
                "No transcript was found."
            )

            st.stop()


        transcript_type = (
            "auto-generated"
            if transcript["is_generated"]
            else "manually created"
        )


        st.success(
            f"Transcript found: "
            f"{len(transcript['lines'])} subtitle lines "
            f"({transcript_type})."
        )


        # -------------------------------------------------
        # Translate
        # -------------------------------------------------

        with st.spinner(
            f"Translating to {target_language}..."
        ):

            translated = translate_transcript(
                transcript,
                LANGUAGES[target_language],
            )


        st.success(
            "Translation complete."
        )


        st.divider()


        st.subheader(
            "Result"
        )


        # -------------------------------------------------
        # Rich result with top copy button
        # -------------------------------------------------

        show_rich_result(
            translated
        )


    except Exception as e:

        st.error(
            f"Something went wrong:\n\n{str(e)}"
        )