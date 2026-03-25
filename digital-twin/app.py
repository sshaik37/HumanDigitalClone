"""
Digital Twin — Streamlit App
================================
Page 1 (setup):  Upload photo + voice → build the twin
Page 2 (call):   Video call UI — chat, see lip-synced video responses
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import streamlit as st

# ── Make sure pipeline/ is importable when running from digital-twin/ ────────
sys.path.insert(0, str(Path(__file__).parent))

from pipeline.utils import save_uploaded_file, check_ffmpeg
from pipeline.process_uploads import process_uploads
from pipeline.video_call import run_turn

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Digital Twin",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session-state defaults ────────────────────────────────────────────────────
_DEFAULTS: dict = {
    "page": "setup",
    "twin_ready": False,
    "face_path": None,
    "voice_path": None,
    "twin_name": "",
    "twin_personality": "",
    "chat_history": [],
    "groq_api_key": "",
    "llm_model": "llama-3.3-70b-versatile",
    "latest_video": None,
    "processing_warnings": [],
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* Chat bubbles */
    .bubble-user {
        background: #1e3a5f;
        color: #e8f0fe;
        border-radius: 18px 18px 4px 18px;
        padding: 10px 16px;
        margin: 6px 0 6px 60px;
        display: inline-block;
        max-width: 85%;
        float: right;
        clear: both;
        font-size: 0.95rem;
    }
    .bubble-twin {
        background: #1e1e2e;
        color: #cdd6f4;
        border-radius: 18px 18px 18px 4px;
        padding: 10px 16px;
        margin: 6px 60px 6px 0;
        display: inline-block;
        max-width: 85%;
        float: left;
        clear: both;
        font-size: 0.95rem;
    }
    .bubble-name {
        font-size: 0.72rem;
        opacity: 0.55;
        margin-bottom: 2px;
    }
    .chat-container {
        max-height: 420px;
        overflow-y: auto;
        padding: 8px 4px;
    }
    /* Warning banner */
    .warn-box {
        background: #2d2215;
        border-left: 3px solid #f5a623;
        padding: 8px 12px;
        border-radius: 4px;
        font-size: 0.82rem;
        color: #f5c872;
        margin-bottom: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")

    st.session_state.groq_api_key = st.text_input(
        "Groq API Key",
        value=st.session_state.groq_api_key,
        type="password",
        help="Get a free key at console.groq.com",
    )

    st.session_state.llm_model = st.selectbox(
        "LLM Model",
        options=[
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "mixtral-8x7b-32768",
        ],
        index=0,
    )

    st.divider()

    ffmpeg_ok = check_ffmpeg()
    if ffmpeg_ok:
        st.success("✓ ffmpeg found")
    else:
        st.error("✗ ffmpeg missing — install it!")

    try:
        from TTS.api import TTS as _TTS  # noqa: F401
        st.success("✓ Coqui XTTS available")
    except ImportError:
        st.warning("⚠ XTTS not installed (pyttsx3 fallback)")

    wav2lip_ok = (Path("models/Wav2Lip/inference.py").exists() and
                  Path("models/wav2lip_gan.pth").exists())
    if wav2lip_ok:
        st.success("✓ Wav2Lip found")
    else:
        st.warning("⚠ Wav2Lip not found (static video fallback)")

    if st.session_state.twin_ready:
        st.divider()
        if st.button("↩ Reset Twin", use_container_width=True):
            for k, v in _DEFAULTS.items():
                st.session_state[k] = v
            st.rerun()

# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — SETUP
# ═══════════════════════════════════════════════════════════════════════════════
def render_setup_page():
    st.title("🧠 Create Your Digital Twin")
    st.caption("Upload a photo and voice sample to bring your AI clone to life.")

    if not st.session_state.groq_api_key:
        st.warning("Add your Groq API key in the sidebar to continue.", icon="🔑")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Identity")
        twin_name = st.text_input(
            "Twin Name",
            value=st.session_state.twin_name,
            placeholder="e.g. Ayesha",
        )
        twin_personality = st.text_area(
            "Personality Description",
            value=st.session_state.twin_personality,
            placeholder=(
                "e.g. Warm, caring mother who calls everyone 'beta' or 'sweetheart'. "
                "Loves cooking and always brings up food. Speaks in a gentle but "
                "slightly dramatic tone. Pakistani-Canadian."
            ),
            height=160,
        )

    with col2:
        st.subheader("Media Uploads")
        photo_file = st.file_uploader(
            "Face Photo (jpg / png)",
            type=["jpg", "jpeg", "png"],
            help="Clear front-facing photo works best.",
        )
        voice_file = st.file_uploader(
            "Voice Sample (wav / mp3 / mp4 / mov) — 10 s minimum",
            type=["wav", "mp3", "mp4", "mov", "m4a", "ogg"],
            help="10–60 seconds of natural speech is ideal for voice cloning.",
        )

        if photo_file:
            st.image(photo_file, width=220, caption="Preview")

    st.divider()

    ready = (
        bool(twin_name.strip())
        and bool(twin_personality.strip())
        and photo_file is not None
        and voice_file is not None
        and bool(st.session_state.groq_api_key)
    )

    if st.button(
        "🚀 Create Twin",
        disabled=not ready,
        use_container_width=True,
        type="primary",
    ):
        _run_setup(twin_name, twin_personality, photo_file, voice_file)


def _run_setup(twin_name, twin_personality, photo_file, voice_file):
    st.session_state.twin_name = twin_name
    st.session_state.twin_personality = twin_personality

    progress_bar = st.progress(0, text="Saving uploads…")
    status_text = st.empty()

    # Save photo
    photo_result = save_uploaded_file(photo_file, Path("uploads"))
    if not photo_result["success"]:
        st.error(f"Could not save photo: {photo_result['error']}")
        return

    # Save voice/video sample
    voice_result = save_uploaded_file(voice_file, Path("uploads"))
    if not voice_result["success"]:
        st.error(f"Could not save voice sample: {voice_result['error']}")
        return

    voice_is_video = Path(voice_file.name).suffix.lower() in {".mp4", ".mov", ".m4a"}

    def _progress(pct: float, msg: str):
        progress_bar.progress(pct, text=msg)
        status_text.write(f"**{msg}**")

    with st.spinner("Processing uploads…"):
        result = process_uploads(
            photo_path=photo_result["path"],
            voice_path=voice_result["path"],
            voice_is_video=voice_is_video,
            progress_callback=_progress,
        )

    if not result["success"]:
        st.error(f"Setup failed: {result['error']}")
        return

    st.session_state.face_path = result["face_path"]
    st.session_state.voice_path = result["voice_path"]
    st.session_state.twin_ready = True
    st.session_state.page = "call"
    st.session_state.chat_history = []

    if not result.get("face_detected"):
        st.session_state.processing_warnings.append(
            "No face detected — using full photo. A clear front-facing shot improves Wav2Lip quality."
        )

    st.success(f"✅ Twin '{twin_name}' is ready! Starting video call…")
    st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — VIDEO CALL
# ═══════════════════════════════════════════════════════════════════════════════
def render_call_page():
    twin_name = st.session_state.twin_name

    st.title(f"📞 Video Call with {twin_name}")

    # Show any setup warnings
    for w in st.session_state.processing_warnings:
        st.markdown(f'<div class="warn-box">⚠ {w}</div>', unsafe_allow_html=True)

    video_col, chat_col = st.columns([1, 1], gap="large")

    # ── Video panel ───────────────────────────────────────────────────────────
    with video_col:
        st.subheader("Twin View")
        video_placeholder = st.empty()

        latest_video = st.session_state.get("latest_video")
        if latest_video and Path(latest_video).exists():
            video_placeholder.video(latest_video)
        else:
            face_path = st.session_state.face_path
            if face_path and Path(face_path).exists():
                video_placeholder.image(face_path, use_container_width=True, caption=twin_name)
            else:
                video_placeholder.info("No video yet — send a message to start!")

        engine_info = st.empty()

    # ── Chat panel ────────────────────────────────────────────────────────────
    with chat_col:
        st.subheader("Conversation")

        # Scrollable chat history
        chat_html = '<div class="chat-container">'
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                chat_html += (
                    f'<div class="bubble-user">'
                    f'<div class="bubble-name">You</div>'
                    f'{_escape(msg["content"])}'
                    f"</div>"
                )
            else:
                chat_html += (
                    f'<div class="bubble-twin">'
                    f'<div class="bubble-name">{_escape(twin_name)}</div>'
                    f'{_escape(msg["content"])}'
                    f"</div>"
                )
        chat_html += "</div>"
        st.markdown(chat_html, unsafe_allow_html=True)

        # Input row
        with st.form(key="chat_form", clear_on_submit=True):
            user_input = st.text_input(
                "Your message",
                placeholder=f"Say something to {twin_name}…",
                label_visibility="collapsed",
            )
            send_btn = st.form_submit_button("Send ➤", use_container_width=True, type="primary")

        if send_btn and user_input.strip():
            _handle_turn(user_input.strip(), engine_info)


def _handle_turn(user_input: str, engine_info_placeholder):
    with st.spinner("Twin is responding…"):
        result = run_turn(
            user_message=user_input,
            twin_name=st.session_state.twin_name,
            twin_personality=st.session_state.twin_personality,
            face_path=st.session_state.face_path,
            voice_path=st.session_state.voice_path,
            chat_history=st.session_state.chat_history,
            api_key=st.session_state.groq_api_key,
            model=st.session_state.llm_model,
        )

    if not result["success"]:
        st.error(f"Turn failed: {result['error']}")
        return

    st.session_state.chat_history = result["updated_history"]
    st.session_state.latest_video = result["video_path"]

    for w in result.get("warnings", []):
        st.session_state.processing_warnings.append(w)

    # Show engine badges
    tts = result.get("tts_engine", "?")
    vid = result.get("video_engine", "?")
    engine_info_placeholder.caption(f"TTS: `{tts}` · Video: `{vid}`")

    st.rerun()


def _escape(text: str) -> str:
    """Minimal HTML escaping for chat bubbles."""
    return (
        text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace("\n", "<br>")
    )


# ═══════════════════════════════════════════════════════════════════════════════
# ROUTER
# ═══════════════════════════════════════════════════════════════════════════════
if st.session_state.page == "call" and st.session_state.twin_ready:
    render_call_page()
else:
    render_setup_page()
