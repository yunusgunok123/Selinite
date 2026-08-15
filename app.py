import html
import json
import random
import re
import time
import xml.etree.ElementTree as ET
from urllib.parse import urlparse, parse_qs

import requests
import streamlit as st
from dotenv import load_dotenv
from google import genai
from google.genai import types

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    IpBlocked,
    RequestBlocked,
    PoTokenRequired,
    TranscriptsDisabled,
    NoTranscriptFound,
    VideoUnavailable,
)


# =========================================================
# Configuration
# =========================================================

load_dotenv()

client = genai.Client()

MODEL = "gemini-3.1-flash-lite"


# ---------------------------------------------------------
# Translation batching
# ---------------------------------------------------------

# Smaller batches improve reliability of structured output.
#
# We also limit the number of subtitle lines because a batch
# containing many very short subtitles can otherwise contain
# a surprisingly large number of JSON objects.

MAX_BATCH_CHARS = 8000
MAX_BATCH_LINES = 100


# Number of normal attempts for a batch.
MAX_TRANSLATION_RETRIES = 2


# Missing IDs are repaired separately.
MAX_REPAIR_RETRIES = 2


# Number of subtitles supplied as non-output context around
# each translation batch.
CONTEXT_LINES = 5


# ---------------------------------------------------------
# Cache lifetime
# ---------------------------------------------------------

# One day is more than enough for a hobby application.
CACHE_TTL = 60 * 60 * 24


# ---------------------------------------------------------
# InnerTube configuration
# ---------------------------------------------------------

# Current Android client information commonly used by
# open-source YouTube InnerTube implementations.
#
# The exact client version can eventually change, since
# InnerTube is an undocumented API.
ANDROID_CLIENT_NAME = "ANDROID"
ANDROID_CLIENT_VERSION = "20.10.38"

ANDROID_USER_AGENT = (
    "com.google.android.youtube/"
    f"{ANDROID_CLIENT_VERSION} "
    "(Linux; U; Android 11) gzip"
)


# A currently known Android InnerTube API key.
#
# We first try to extract the key from the YouTube watch
# page. This is only a fallback if YouTube does not expose
# it in the page response.
FALLBACK_INNERTUBE_API_KEY = (
    "AIzaSyA8eiZmM1FaDVjRy-df2KTyQ_vz_yYM39w"
)


# ---------------------------------------------------------
# HTTP
# ---------------------------------------------------------

HTTP_TIMEOUT = 20

HTTP_RETRIES = 3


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
# Generic HTTP session
# =========================================================

def make_http_session():
    """
    Create one requests session for a transcript operation.

    Sharing a session allows YouTube cookies received from the
    watch page to be reused when fetching the caption URL.
    """

    session = requests.Session()

    session.headers.update(
        {
            "Accept-Language": "en-US,en;q=0.9",
            "User-Agent": (
                "Mozilla/5.0 "
                "(Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 "
                "(KHTML, like Gecko) "
                "Chrome/151.0.0.0 "
                "Safari/537.36"
            ),
        }
    )

    return session


# =========================================================
# YouTube utilities
# =========================================================

def extract_video_id(url):
    """
    Extract an 11-character YouTube video ID.

    Supports:
        youtube.com/watch?v=
        youtu.be/
        youtube.com/embed/
        youtube.com/shorts/
    """

    url = url.strip()

    patterns = [
        r"(?:youtube\.com/watch\?v=)([^&]+)",
        r"(?:youtu\.be/)([^?&]+)",
        r"(?:youtube\.com/embed/)([^?&]+)",
        r"(?:youtube\.com/shorts/)([^?&]+)",
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            url,
            flags=re.IGNORECASE,
        )

        if match:

            video_id = match.group(1)

            # YouTube IDs are normally exactly 11 characters.
            if len(video_id) == 11:
                return video_id

    return None


# =========================================================
# HTTP retry helper
# =========================================================

def request_with_retry(
    session,
    method,
    url,
    *,
    kwargs=None,
    retries=HTTP_RETRIES,
):
    """
    Retry transient network/HTTP errors with exponential backoff.
    """

    if kwargs is None:
        kwargs = {}

    last_error = None

    for attempt in range(retries):

        try:

            response = session.request(
                method,
                url,
                timeout=HTTP_TIMEOUT,
                **kwargs,
            )

            # Retry common transient server/rate-limit errors.
            if response.status_code in {
                429,
                500,
                502,
                503,
                504,
            }:

                if attempt == retries - 1:
                    response.raise_for_status()

                delay = (
                    1.0 * (2 ** attempt)
                    + random.uniform(0, 0.5)
                )

                time.sleep(delay)

                continue

            response.raise_for_status()

            return response

        except requests.RequestException as exc:

            last_error = exc

            if attempt == retries - 1:
                raise

            delay = (
                1.0 * (2 ** attempt)
                + random.uniform(0, 0.5)
            )

            time.sleep(delay)

    raise last_error


# =========================================================
# InnerTube
# =========================================================

def extract_innertube_api_key(page_html):
    """
    Extract INNERTUBE_API_KEY from YouTube HTML.

    YouTube normally embeds this value in the page's
    ytcfg/configuration data.
    """

    patterns = [
        r'"INNERTUBE_API_KEY":"([^"]+)"',
        r'"INNERTUBE_API_KEY"\s*:\s*"([^"]+)"',
    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            page_html,
        )

        if match:
            return match.group(1)

    return FALLBACK_INNERTUBE_API_KEY


def get_youtube_watch_page(
    session,
    video_id,
):
    """
    Fetch the normal YouTube watch page.

    This serves two purposes:
        1. establishes normal YouTube cookies
        2. gives us the current InnerTube API key
    """

    url = (
        "https://www.youtube.com/watch"
        f"?v={video_id}"
        "&hl=en"
        "&gl=US"
    )

    response = request_with_retry(
        session,
        "GET",
        url,
    )

    return (
        response.text,
        extract_innertube_api_key(
            response.text
        ),
    )


def build_android_player_context():
    """
    Build the Android InnerTube client context.
    """

    return {
        "client": {
            "clientName": ANDROID_CLIENT_NAME,
            "clientVersion": ANDROID_CLIENT_VERSION,
            "hl": "en",
            "gl": "US",
        }
    }


def get_inner_tube_player_response(
    session,
    video_id,
    api_key,
):
    """
    Ask YouTube's InnerTube player endpoint for the
    Android client player response.
    """

    url = (
        "https://www.youtube.com/youtubei/v1/player"
        f"?key={api_key}"
        "&prettyPrint=false"
    )

    body = {
        "context": build_android_player_context(),
        "videoId": video_id,

        # These values are commonly accepted by the player
        # endpoint and make the request resemble an ordinary
        # playback request.
        "contentCheckOk": True,
        "racyCheckOk": True,
    }

    headers = {
        "Content-Type": "application/json",
        "User-Agent": ANDROID_USER_AGENT,
        "X-YouTube-Client-Name": "3",
        "X-YouTube-Client-Version": (
            ANDROID_CLIENT_VERSION
        ),
    }

    response = request_with_retry(
        session,
        "POST",
        url,
        kwargs={
            "headers": headers,
            "json": body,
        },
    )

    return response.json()


# =========================================================
# Caption track selection
# =========================================================

def select_caption_track(caption_tracks):
    """
    Select the best available source transcript.

    Preference:
        1. manually created
        2. automatically generated

    We do not force a particular language because the source
    language should remain whatever YouTube actually provides.
    """

    if not caption_tracks:
        return None

    manual = [
        track
        for track in caption_tracks
        if track.get("kind") != "asr"
    ]

    if manual:
        return manual[0]

    generated = [
        track
        for track in caption_tracks
        if track.get("kind") == "asr"
    ]

    if generated:
        return generated[0]

    return caption_tracks[0]


# =========================================================
# Transcript parsing
# =========================================================

def parse_json3_transcript(data):
    """
    Parse YouTube's JSON3 caption format.

    JSON3 normally contains events with:
        tStartMs
        dDurationMs
        segs[].utf8
    """

    events = data.get("events", [])

    lines = []

    for event in events:

        segments = event.get("segs")

        if not segments:
            continue

        text_parts = []

        for segment in segments:

            text = segment.get("utf8")

            if text is not None:
                text_parts.append(text)

        text = "".join(
            text_parts
        )

        # YouTube occasionally emits newline-only events.
        text = text.replace(
            "\r\n",
            "\n",
        ).replace(
            "\r",
            "\n",
        )

        text = text.strip()

        if not text:
            continue

        start_ms = event.get(
            "tStartMs",
            0,
        )

        duration_ms = event.get(
            "dDurationMs",
            0,
        )

        lines.append(
            {
                "text": text,
                "start": float(
                    start_ms
                ) / 1000.0,
                "duration": float(
                    duration_ms
                ) / 1000.0,
            }
        )

    return lines


def parse_xml_transcript(xml_text):
    """
    Parse YouTube's XML/srv3 caption format.

    Example:

        <text start="1.2" dur="2.4">
            Hello
        </text>
    """

    root = ET.fromstring(
        xml_text
    )

    lines = []

    for element in root.iter():

        # YouTube normally uses <text>.
        if element.tag.lower() != "text":
            continue

        text = "".join(
            element.itertext()
        )

        text = html.unescape(
            text
        )

        text = (
            text
            .replace("\r\n", "\n")
            .replace("\r", "\n")
            .strip()
        )

        if not text:
            continue

        try:

            start = float(
                element.attrib.get(
                    "start",
                    "0",
                )
            )

            duration = float(
                element.attrib.get(
                    "dur",
                    "0",
                )
            )

        except ValueError:

            continue

        lines.append(
            {
                "text": text,
                "start": start,
                "duration": duration,
            }
        )

    return lines


def fetch_caption_track(
    session,
    track,
):
    """
    Fetch a selected caption track.

    JSON3 is tried first, followed by XML.
    """

    base_url = track.get(
        "baseUrl"
    )

    if not base_url:
        raise ValueError(
            "Caption track has no baseUrl."
        )

    headers = {
        "User-Agent": ANDROID_USER_AGENT,
        "Referer": "https://www.youtube.com/",
        "Accept-Language": "en-US,en;q=0.9",
    }

    # -----------------------------------------------------
    # Attempt 1: JSON3
    # -----------------------------------------------------

    try:

        response = request_with_retry(
            session,
            "GET",
            base_url,
            kwargs={
                "params": {
                    "fmt": "json3",
                },
                "headers": headers,
            },
        )

        body = response.text.strip()

        if body:

            try:

                data = response.json()

                lines = parse_json3_transcript(
                    data
                )

                if lines:
                    return lines

            except (
                json.JSONDecodeError,
                ValueError,
            ):
                pass

    except requests.RequestException:
        pass

    # -----------------------------------------------------
    # Attempt 2: XML
    # -----------------------------------------------------

    try:

        response = request_with_retry(
            session,
            "GET",
            base_url,
            kwargs={
                "headers": headers,
            },
        )

        body = response.text.strip()

        if body:

            lines = parse_xml_transcript(
                body
            )

            if lines:
                return lines

    except (
        requests.RequestException,
        ET.ParseError,
        ValueError,
    ):
        pass

    raise ValueError(
        "YouTube returned an empty or unusable "
        "caption response."
    )


# =========================================================
# Direct InnerTube transcript
# =========================================================

def get_transcript_innertube(video_id):
    """
    Fetch a YouTube transcript using the Android
    InnerTube player endpoint.

    No YouTube Data API key is required.
    """

    session = make_http_session()

    # -----------------------------------------------------
    # Get watch page + current InnerTube key
    # -----------------------------------------------------

    try:

        page_html, api_key = (
            get_youtube_watch_page(
                session,
                video_id,
            )
        )

    except Exception:
        # The Android endpoint can still be useful even if
        # the normal watch page could not be fetched.
        api_key = FALLBACK_INNERTUBE_API_KEY

    # -----------------------------------------------------
    # Get Android player response
    # -----------------------------------------------------

    player = get_inner_tube_player_response(
        session,
        video_id,
        api_key,
    )

    playability = player.get(
        "playabilityStatus",
        {},
    )

    status = playability.get(
        "status"
    )

    if status == "ERROR":

        reason = playability.get(
            "reason",
            "Unknown YouTube error.",
        )

        raise ValueError(
            f"YouTube rejected the video request: "
            f"{reason}"
        )

    # -----------------------------------------------------
    # Caption tracks
    # -----------------------------------------------------

    captions = player.get(
        "captions",
        {},
    )

    renderer = captions.get(
        "playerCaptionsTracklistRenderer",
        {},
    )

    tracks = renderer.get(
        "captionTracks",
        [],
    )

    if not tracks:

        raise NoTranscriptFound(
            video_id,
            [],
        )

    selected = select_caption_track(
        tracks
    )

    if selected is None:

        raise NoTranscriptFound(
            video_id,
            [],
        )

    # -----------------------------------------------------
    # Transcript content
    # -----------------------------------------------------

    lines = fetch_caption_track(
        session,
        selected,
    )

    if not lines:

        raise ValueError(
            "YouTube returned no usable subtitle lines."
        )

    # -----------------------------------------------------
    # Language metadata
    # -----------------------------------------------------

    language_code = selected.get(
        "languageCode",
        "",
    )

    language_name = (
        selected
        .get("name", {})
        .get("simpleText")
    )

    if not language_name:
        language_name = language_code or "Unknown"

    is_generated = (
        selected.get("kind") == "asr"
    )

    return {
        "language": language_name,
        "language_code": language_code,
        "is_generated": is_generated,
        "lines": lines,
    }


# =========================================================
# youtube-transcript-api fallback
# =========================================================

def get_transcript_library(video_id):
    """
    Final free fallback.

    The library remains useful for videos for which the
    InnerTube path happens to fail.
    """

    api = YouTubeTranscriptApi()

    transcript_list = list(
        api.list(video_id)
    )

    if not transcript_list:

        raise ValueError(
            "No transcripts are available for this video."
        )

    # -----------------------------------------------------
    # Manual first
    # -----------------------------------------------------

    manual = [
        transcript
        for transcript in transcript_list
        if not transcript.is_generated
    ]

    if manual:

        selected = manual[0]

    else:

        generated = [
            transcript
            for transcript in transcript_list
            if transcript.is_generated
        ]

        if not generated:

            raise ValueError(
                "No usable transcripts are available."
            )

        selected = generated[0]

    transcript = selected.fetch()

    return {
        "language": selected.language,
        "language_code": selected.language_code,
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
# Transcript fetching with free fallback chain
# =========================================================

@st.cache_data(
    ttl=CACHE_TTL,
    show_spinner=False,
)
def get_transcript(video_id):
    """
    Completely free transcript retrieval.

    Order:

        1. YouTube InnerTube Android
        2. youtube-transcript-api

    No external transcript API is used.
    """

    errors = []

    # -----------------------------------------------------
    # Primary: Android InnerTube
    # -----------------------------------------------------

    try:

        transcript = get_transcript_innertube(
            video_id
        )

        return transcript

    except Exception as exc:

        errors.append(
            f"InnerTube: {exc}"
        )

    # -----------------------------------------------------
    # Secondary: youtube-transcript-api
    # -----------------------------------------------------

    try:

        transcript = get_transcript_library(
            video_id
        )

        return transcript

    except (
        IpBlocked,
        RequestBlocked,
        PoTokenRequired,
        TranscriptsDisabled,
        NoTranscriptFound,
        VideoUnavailable,
        Exception,
    ) as exc:

        errors.append(
            f"youtube-transcript-api: {exc}"
        )

    raise ValueError(
        "Could not retrieve the YouTube transcript.\n\n"
        + "\n".join(errors)
        + "\n\n"
        "YouTube may be blocking the current server IP, "
        "or this particular video may require a "
        "browser-generated Proof-of-Origin Token."
    )


# =========================================================
# Subtitle utilities
# =========================================================

def is_non_speech(text):
    """
    Detect subtitle lines containing only music/sound
    annotations.

    These are preserved locally and never sent to Gemini.
    """

    text = text.strip()

    if not text:
        return True

    # Music symbols.
    if re.fullmatch(
        r"[\[\(]?\s*"
        r"(?:♪|♫|🎵|🎶)+"
        r"\s*[\]\)]?",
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
    max_lines=MAX_BATCH_LINES,
):
    """
    Split subtitles using both character and line limits.

    Returns lists of:

        {
            "id": global subtitle index,
            "text": subtitle text,
        }
    """

    batches = []

    current = []
    current_chars = 0

    for index, text in enumerate(lines):

        line = {
            "id": index,
            "text": text,
        }

        line_chars = len(text)

        should_split = (
            current
            and (
                current_chars + line_chars
                > max_chars
                or len(current)
                >= max_lines
            )
        )

        if should_split:

            batches.append(
                current
            )

            current = []
            current_chars = 0

        current.append(line)

        current_chars += line_chars

    if current:
        batches.append(
            current
        )

    return batches


# =========================================================
# Gemini API
# =========================================================

def gemini_request(
    items,
    target_language,
    source_language,
):
    """
    Make one structured Gemini translation request.
    """

    input_text = "\n".join(
        f'{item["id"]}: {item["text"]}'
        for item in items
    )

    prompt = f"""
Translate the subtitle lines below from
{source_language} to {target_language}.

Each numbered entry is a separate subtitle.

The subtitles may be part of a continuous conversation.

Rules:

- Return exactly one translation for every requested ID.
- Keep every ID unchanged.
- Never omit an ID.
- Never invent an ID.
- Never duplicate an ID.
- Do not merge subtitles.
- Do not split subtitles.
- Preserve the original meaning.
- Preserve conversational tone.
- Preserve slang when appropriate.
- Preserve names.
- Preserve technical terminology.
- Prefer natural subtitle wording over word-for-word translation.
- Do not add explanations.
- Do not add commentary.

INPUT:

{input_text}
"""

    response = client.models.generate_content(

        model=MODEL,

        contents=prompt,

        config=types.GenerateContentConfig(

            system_instruction=(
                "You are a professional subtitle translator."
            ),

            # Force machine-readable output.
            response_mime_type="application/json",

            response_schema={
                "type": "array",

                "items": {

                    "type": "object",

                    "properties": {

                        "id": {
                            "type": "integer",
                        },

                        "translation": {
                            "type": "string",
                        },

                    },

                    "required": [
                        "id",
                        "translation",
                    ],
                },
            },

            thinking_config=types.ThinkingConfig(
                thinking_level="minimal"
            ),
        ),
    )

    # -----------------------------------------------------
    # Prefer SDK parsed output
    # -----------------------------------------------------

    parsed = getattr(
        response,
        "parsed",
        None,
    )

    if parsed is not None:

        # Depending on SDK version, parsed may be a list
        # of dictionaries or model-like objects.
        output = []

        for item in parsed:

            if isinstance(
                item,
                dict,
            ):

                output.append(
                    {
                        "id": int(item["id"]),
                        "translation": str(
                            item["translation"]
                        ),
                    }
                )

            else:

                output.append(
                    {
                        "id": int(
                            item.id
                        ),
                        "translation": str(
                            item.translation
                        ),
                    }
                )

        return output

    # -----------------------------------------------------
    # Fallback: parse response text
    # -----------------------------------------------------

    text = getattr(
        response,
        "text",
        None,
    )

    if not text:

        raise ValueError(
            "Gemini returned no structured output."
        )

    raw = json.loads(
        text
    )

    if not isinstance(
        raw,
        list,
    ):

        raise ValueError(
            "Gemini returned an unexpected JSON structure."
        )

    return [
        {
            "id": int(item["id"]),
            "translation": str(
                item["translation"]
            ),
        }
        for item in raw
    ]


# =========================================================
# Validation
# =========================================================

def validate_translation_response(
    translated,
    expected_ids,
):
    """
    Validate the returned subtitle IDs.

    Returns:
        valid translations
        missing IDs
    """

    valid = {}

    counts = {}

    for item in translated:

        item_id = item.get(
            "id"
        )

        counts[item_id] = (
            counts.get(
                item_id,
                0,
            )
            + 1
        )

    for item in translated:

        item_id = item.get(
            "id"
        )

        translation = item.get(
            "translation"
        )

        # Ignore invalid IDs.
        if item_id not in expected_ids:
            continue

        # Ignore duplicate IDs.
        if counts[item_id] != 1:
            continue

        if not isinstance(
            translation,
            str,
        ):
            continue

        valid[item_id] = translation

    missing = (
        set(expected_ids)
        - set(valid)
    )

    return valid, missing


# =========================================================
# Translation of one batch
# =========================================================

def translate_batch(
    batch,
    all_lines,
    target_language,
    source_language,
):
    """
    Translate one batch.

    Important difference from the old implementation:

    If Gemini returns 99/100 subtitles correctly, we KEEP
    those 99 and request only the missing subtitle(s).
    """

    result = [None] * len(batch)

    # -----------------------------------------------------
    # Separate non-speech lines
    # -----------------------------------------------------

    translatable = []

    for local_index, item in enumerate(batch):

        if is_non_speech(
            item["text"]
        ):

            result[local_index] = (
                item["text"]
            )

        else:

            translatable.append(
                {
                    "local_index": local_index,
                    "id": item["id"],
                    "text": item["text"],
                }
            )

    if not translatable:
        return result

    # -----------------------------------------------------
    # Build contextual items
    # -----------------------------------------------------

    batch_ids = {
        item["id"]
        for item in batch
    }

    first_id = batch[0]["id"]
    last_id = batch[-1]["id"]

    context_before = []

    start_context = max(
        0,
        first_id - CONTEXT_LINES,
    )

    for index in range(
        start_context,
        first_id,
    ):

        # Do not send context that is part of the
        # current output batch.
        if index in batch_ids:
            continue

        context_before.append(
            {
                "id": index,
                "text": all_lines[index],
            }
        )

    context_after = []

    end_context = min(
        len(all_lines),
        last_id + CONTEXT_LINES + 1,
    )

    for index in range(
        last_id + 1,
        end_context,
    ):

        if index in batch_ids:
            continue

        context_after.append(
            {
                "id": index,
                "text": all_lines[index],
            }
        )

    # -----------------------------------------------------
    # Main request
    # -----------------------------------------------------

    expected_ids = {
        item["id"]
        for item in translatable
    }

    translated_by_id = {}

    last_error = None

    for attempt in range(
        MAX_TRANSLATION_RETRIES
    ):

        try:

            # -------------------------------------------------
            # We deliberately do NOT ask Gemini to translate
            # the context lines.
            # -------------------------------------------------

            output_items = gemini_request(
                context_before
                + translatable
                + context_after,
                target_language,
                source_language,
            )

            valid, missing = (
                validate_translation_response(
                    output_items,
                    expected_ids,
                )
            )

            translated_by_id.update(
                valid
            )

            if not missing:
                break

            # -------------------------------------------------
            # Repair missing items only
            # -------------------------------------------------

            missing_items = [
                item
                for item in translatable
                if item["id"] in missing
            ]

            for repair_attempt in range(
                MAX_REPAIR_RETRIES
            ):

                if not missing_items:
                    break

                try:

                    # For a repair request, include a very small
                    # amount of surrounding context.
                    repair_items = []

                    for item in missing_items:

                        item_id = item["id"]

                        before_id = item_id - 1
                        after_id = item_id + 1

                        if (
                            before_id >= 0
                            and before_id not in expected_ids
                        ):
                            repair_items.append(
                                {
                                    "id": before_id,
                                    "text": all_lines[
                                        before_id
                                    ],
                                }
                            )

                        repair_items.append(
                            item
                        )

                        if (
                            after_id < len(all_lines)
                            and after_id not in expected_ids
                        ):
                            repair_items.append(
                                {
                                    "id": after_id,
                                    "text": all_lines[
                                        after_id
                                    ],
                                }
                            )

                    repaired = gemini_request(
                        repair_items,
                        target_language,
                        source_language,
                    )

                    repaired_valid, remaining = (
                        validate_translation_response(
                            repaired,
                            {
                                item["id"]
                                for item in missing_items
                            },
                        )
                    )

                    translated_by_id.update(
                        repaired_valid
                    )

                    missing_items = [
                        item
                        for item in missing_items
                        if item["id"]
                        not in translated_by_id
                    ]

                    if not missing_items:
                        break

                except Exception as exc:

                    last_error = exc

                    # Small delay before repair.
                    time.sleep(
                        0.5
                        * (
                            2 ** repair_attempt
                        )
                    )

            # Check again after repair.
            remaining = (
                expected_ids
                - set(translated_by_id)
            )

            if not remaining:
                break

            last_error = ValueError(
                "Gemini omitted subtitle IDs: "
                f"{sorted(remaining)}"
            )

        except Exception as exc:

            last_error = exc

            if attempt < (
                MAX_TRANSLATION_RETRIES - 1
            ):

                # Exponential backoff.
                time.sleep(
                    0.75
                    * (
                        2 ** attempt
                    )
                )

    # -----------------------------------------------------
    # Final validation
    # -----------------------------------------------------

    missing = (
        expected_ids
        - set(translated_by_id)
    )

    if missing:

        raise ValueError(
            "Gemini could not translate subtitle IDs: "
            f"{sorted(missing)}\n\n"
            f"Last error: {last_error}"
        )

    # -----------------------------------------------------
    # Restore local batch order
    # -----------------------------------------------------

    for item in translatable:

        result[
            item["local_index"]
        ] = translated_by_id[
            item["id"]
        ]

    if any(
        value is None
        for value in result
    ):

        raise ValueError(
            "Internal error: a subtitle translation "
            "was not reconstructed correctly."
        )

    return result


# =========================================================
# Full transcript translation
# =========================================================

def translate_transcript(
    transcript,
    target_language,
):
    """
    Translate an entire transcript while retaining source
    subtitle segmentation.
    """

    all_lines = [
        item["text"]
        for item in transcript["lines"]
    ]

    if not all_lines:
        return []

    source_language = transcript[
        "language"
    ]

    st.info(
        f"Source language: **{source_language}**"
    )

    # -----------------------------------------------------
    # Make batches
    # -----------------------------------------------------

    batches = make_batches(
        all_lines,
        max_chars=MAX_BATCH_CHARS,
        max_lines=MAX_BATCH_LINES,
    )

    total_batches = len(
        batches
    )

    st.caption(
        f"Using {total_batches} translation batches "
        f"with up to {CONTEXT_LINES} context lines around "
        f"each batch."
    )

    results = []

    progress = st.progress(
        0
    )

    # -----------------------------------------------------
    # Translate sequentially
    # -----------------------------------------------------

    # We intentionally keep this sequential.
    #
    # Parallel requests are faster, but they are also much
    # more likely to trigger API rate limits on a free-tier
    # hobby application.
    #
    # With your ~5 uses/day workload, reliability is more
    # valuable than squeezing a few seconds out of a request.

    for batch_number, batch in enumerate(
        batches,
        start=1,
    ):

        translations = translate_batch(
            batch,
            all_lines,
            target_language,
            source_language,
        )

        for item, translation in zip(
            batch,
            translations,
        ):

            results.append(
                {
                    "original": item["text"],
                    "translation": translation,
                }
            )

        progress.progress(
            batch_number
            / total_batches
        )

    progress.empty()

    return results


# =========================================================
# Cached translation
# =========================================================

@st.cache_data(
    ttl=CACHE_TTL,
    show_spinner=False,
)
def translate_cached(
    transcript,
    target_language,
):
    """
    Cache completed translations.

    Repeating the same video + language combination during
    the cache lifetime does not consume another Gemini call.
    """

    return translate_transcript(
        transcript,
        target_language,
    )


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

        const paragraphs = [];


        for (const item of data.items) {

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


# Register the component once.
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
    Render translated subtitles.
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
        # Transcript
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
        # Translation
        # -------------------------------------------------

        with st.spinner(
            f"Translating to {target_language}..."
        ):

            translated = translate_cached(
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


        show_rich_result(
            translated
        )


    except Exception as e:

        st.error(
            f"Something went wrong:\n\n{str(e)}"
        )