"""
Digital Twin — Streamlit App  (v2 — real video-call feel)
==========================================================
Page 1 (setup):  Upload photo + voice → build the twin
Page 2 (call):   Full-screen video-call UI with idle loop,
                 auto-play audio, call chrome, and live status strip
"""

from __future__ import annotations

import base64
import sys
import time
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

from pipeline.utils import save_uploaded_file, check_ffmpeg
from pipeline.process_uploads import process_uploads
from pipeline.video_call import run_turn

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Digital Twin Call",
    page_icon="📞",
    layout="wide",
    initial_sidebar_state="collapsed",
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
    "call_start_ts": None,
    "turn_warnings": [],
    "last_tts_engine": None,
    "last_vid_engine": None,
    "xtts_warned": False,
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ── CSS — full video-call chrome ──────────────────────────────────────────────
st.markdown("""
<style>
/* ── Global dark canvas ──────────────────────────── */
html, body, [data-testid="stAppViewContainer"],
[data-testid="stMain"], .block-container {
    background: #0a0a0f !important;
    color: #e8e8f0 !important;
    padding-top: 0 !important;
}
[data-testid="stSidebar"] { background: #0e0e1a !important; }

/* ── Video-call top bar ──────────────────────────── */
.call-topbar {
    background: linear-gradient(90deg,#0e0e1a,#1a1a2e);
    padding: 10px 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid #2a2a3e;
    margin-bottom: 10px;
}
.call-name  { font-size: 1.1rem; font-weight: 700; color: #cdd6f4; }
.call-timer { font-size: 0.85rem; color: #6c7086; font-variant-numeric: tabular-nums; }
.call-badge {
    background: #a6e3a1; color: #1e1e2e;
    border-radius: 12px; padding: 2px 10px;
    font-size: 0.72rem; font-weight: 700; letter-spacing: .5px;
}

/* ── Video panel ─────────────────────────────────── */
.video-frame {
    background: #0d0d14;
    border-radius: 16px;
    overflow: hidden;
    border: 1px solid #2a2a3e;
    position: relative;
}
.video-frame video, .video-frame img {
    width: 100% !important;
    border-radius: 16px;
}
.self-view {
    width: 120px !important;
    border-radius: 10px;
    border: 2px solid #6c63ff;
    margin-top: 8px;
    float: right;
}

/* ── Control bar ─────────────────────────────────── */
.controls {
    display: flex;
    justify-content: center;
    gap: 16px;
    padding: 10px 0;
}
.ctrl-btn {
    background: #1e1e2e;
    border: 1px solid #313244;
    border-radius: 50%;
    width: 50px; height: 50px;
    font-size: 1.2rem;
    display: flex; align-items: center; justify-content: center;
    cursor: default;
}
.ctrl-end { background: #f38ba8; border-color: #f38ba8; }

/* ── Engine status strip ─────────────────────────── */
.engine-strip {
    font-size: 0.68rem;
    color: #585b70;
    text-align: center;
    padding: 2px 0;
}
.engine-ok  { color: #a6e3a1; }
.engine-fb  { color: #fab387; }

/* ── Chat bubbles ────────────────────────────────── */
.chat-scroll {
    max-height: 380px;
    overflow-y: auto;
    padding: 6px 2px;
    display: flex;
    flex-direction: column;
    gap: 4px;
}
.bubble-wrap-user  { display:flex; justify-content:flex-end; }
.bubble-wrap-twin  { display:flex; justify-content:flex-start; }
.bubble {
    max-width: 82%;
    padding: 9px 14px;
    border-radius: 16px;
    font-size: 0.88rem;
    line-height: 1.45;
}
.bubble-user  { background:#1e3a5f; color:#dce8fc; border-radius:16px 16px 4px 16px; }
.bubble-twin  { background:#1e1e2e; color:#cdd6f4; border-radius:16px 16px 16px 4px; border:1px solid #313244; }
.bubble-label { font-size:0.65rem; color:#6c7086; margin-bottom:2px; }

/* ── Status bar ──────────────────────────────────── */
.status-typing {
    display:flex; align-items:center; gap:8px;
    font-size:0.82rem; color:#89b4fa;
    padding: 4px 8px;
}
.dot { width:6px; height:6px; background:#89b4fa; border-radius:50%; display:inline-block; }

/* ── Warning pill ────────────────────────────────── */
.warn-pill {
    background:#2d2215; border-left:3px solid #fab387;
    padding:5px 10px; border-radius:4px;
    font-size:0.75rem; color:#fab387; margin:3px 0;
}

/* ── XTTS model notice ───────────────────────────── */
.model-notice {
    background:#1a1f2e; border:1px solid #45475a;
    border-radius:8px; padding:12px 16px;
    font-size:0.82rem; color:#bac2de; margin-bottom:10px;
}
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────
def _esc(t: str) -> str:
    return t.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;").replace("\n","<br>")

def _call_timer() -> str:
    ts = st.session_state.get("call_start_ts")
    if not ts:
        return "00:00"
    elapsed = int(time.time() - ts)
    return f"{elapsed//60:02d}:{elapsed%60:02d}"

def _img_b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

def _autoplay_audio(audio_path: str):
    """Inject an invisible HTML audio element that auto-plays."""
    try:
        with open(audio_path, "rb") as f:
            data = f.read()
        b64 = base64.b64encode(data).decode()
        st.markdown(
            f'<audio autoplay style="display:none">'
            f'<source src="data:audio/wav;base64,{b64}" type="audio/wav">'
            f'</audio>',
            unsafe_allow_html=True,
        )
    except Exception:
        pass


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR  (settings — collapsed during call)
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.title("⚙️ Settings")

    st.session_state.groq_api_key = st.text_input(
        "Groq API Key",
        value=st.session_state.groq_api_key,
        type="password",
        help="Free key at console.groq.com",
    )
    st.session_state.llm_model = st.selectbox(
        "LLM Model",
        ["llama-3.3-70b-versatile","llama-3.1-8b-instant","mixtral-8x7b-32768"],
    )
    st.divider()

    # Status indicators
    def _dot(ok): return "🟢" if ok else "🔴"

    ffmpeg_ok = check_ffmpeg()
    st.write(f"{_dot(ffmpeg_ok)} ffmpeg {'found' if ffmpeg_ok else 'NOT found — install it!'}")

    try:
        from TTS.api import TTS as _TTS  # noqa
        xtts_ok = True
    except ImportError:
        xtts_ok = False
    st.write(f"{_dot(xtts_ok)} Coqui XTTS {'ready' if xtts_ok else 'not installed (pyttsx3 fallback)'}")

    wav2lip_ok = (Path("models/Wav2Lip/inference.py").exists()
                  and Path("models/wav2lip_gan.pth").exists())
    st.write(f"{_dot(wav2lip_ok)} Wav2Lip {'ready' if wav2lip_ok else 'not found (ffmpeg fallback)'}")

    if not ffmpeg_ok:
        st.error("ffmpeg is required. See README for install instructions.")

    st.divider()
    if st.session_state.twin_ready:
        if st.button("↩ New Twin", use_container_width=True):
            for k, v in _DEFAULTS.items():
                st.session_state[k] = v
            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — SETUP
# ═══════════════════════════════════════════════════════════════════════════════
def render_setup_page():
    st.markdown("## 🧠 Create Your Digital Twin")
    st.caption("Upload a clear face photo and 10+ seconds of voice to begin.")

    if not st.session_state.groq_api_key:
        st.info("🔑 Add your Groq API key in the **sidebar** to enable the AI brain.", icon="ℹ️")

    # XTTS download warning (shown once)
    if not xtts_ok and not st.session_state.xtts_warned:
        st.markdown(
            '<div class="model-notice">'
            '⚠️ <strong>Coqui XTTS not installed.</strong> The app will use pyttsx3 (robotic system voice) '
            'instead of voice cloning. To get voice cloning run:<br>'
            '<code>pip install TTS torch torchaudio</code><br>'
            'XTTS downloads a ~2 GB model on first use — that\'s normal.'
            '</div>',
            unsafe_allow_html=True,
        )
        st.session_state.xtts_warned = True

    if not wav2lip_ok:
        st.markdown(
            '<div class="model-notice">'
            '⚠️ <strong>Wav2Lip not found.</strong> Without it the video will be a <em>static face</em> '
            'with audio — no lip animation. See the README to install Wav2Lip.'
            '</div>',
            unsafe_allow_html=True,
        )

    col1, col2 = st.columns(2, gap="large")

    with col1:
        st.subheader("Identity")
        twin_name = st.text_input("Twin Name", value=st.session_state.twin_name,
                                   placeholder="e.g. Ayesha")
        twin_personality = st.text_area(
            "Personality",
            value=st.session_state.twin_personality,
            placeholder=(
                "e.g. Warm, caring mother who calls everyone 'beta' or 'sweetheart'. "
                "Loves cooking, always brings up food. Pakistani-Canadian, gentle but dramatic."
            ),
            height=160,
        )

    with col2:
        st.subheader("Media")
        photo_file = st.file_uploader("Face Photo (jpg/png)", type=["jpg","jpeg","png"],
                                       help="Clear, front-facing. Brighter = better Wav2Lip results.")
        voice_file = st.file_uploader(
            "Voice Sample — 10 s minimum (wav/mp3/mp4/mov)",
            type=["wav","mp3","mp4","mov","m4a","ogg"],
            help="Longer = better XTTS cloning. Background noise hurts quality.",
        )
        if photo_file:
            st.image(photo_file, width=200, caption="Preview")

    st.divider()
    ready = (bool(twin_name.strip()) and bool(twin_personality.strip())
             and photo_file and voice_file
             and bool(st.session_state.groq_api_key))

    if st.button("🚀 Create Twin & Start Call", disabled=not ready,
                  use_container_width=True, type="primary"):
        _run_setup(twin_name, twin_personality, photo_file, voice_file)


def _run_setup(twin_name, twin_personality, photo_file, voice_file):
    st.session_state.twin_name = twin_name
    st.session_state.twin_personality = twin_personality

    pb = st.progress(0, text="Saving uploads…")

    photo_res = save_uploaded_file(photo_file, Path("uploads"))
    if not photo_res["success"]:
        st.error(f"Photo save failed: {photo_res['error']}"); return

    voice_res = save_uploaded_file(voice_file, Path("uploads"))
    if not voice_res["success"]:
        st.error(f"Voice save failed: {voice_res['error']}"); return

    is_video = Path(voice_file.name).suffix.lower() in {".mp4",".mov",".m4a"}

    def _prog(pct, msg):
        pb.progress(pct, text=msg)

    with st.spinner("Processing…"):
        result = process_uploads(
            photo_path=photo_res["path"],
            voice_path=voice_res["path"],
            voice_is_video=is_video,
            progress_callback=_prog,
        )

    if not result["success"]:
        st.error(f"Setup failed: {result['error']}"); return

    st.session_state.face_path    = result["face_path"]
    st.session_state.voice_path   = result["voice_path"]
    st.session_state.twin_ready   = True
    st.session_state.page         = "call"
    st.session_state.chat_history = []
    st.session_state.call_start_ts = time.time()
    st.session_state.turn_warnings = []

    if not result.get("face_detected"):
        st.session_state.turn_warnings.append(
            "No face auto-detected — using full photo. A clear front-facing shot improves Wav2Lip."
        )
    st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — VIDEO CALL
# ═══════════════════════════════════════════════════════════════════════════════
def render_call_page():
    twin_name  = st.session_state.twin_name
    face_path  = st.session_state.face_path
    latest_vid = st.session_state.latest_video

    # ── Top call bar ──────────────────────────────────────────────────────────
    st.markdown(
        f'<div class="call-topbar">'
        f'  <span class="call-name">📞 {_esc(twin_name)}</span>'
        f'  <span class="call-badge">LIVE</span>'
        f'  <span class="call-timer">🕒 {_call_timer()}</span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    vid_col, chat_col = st.columns([5, 4], gap="large")

    # ── Video panel ───────────────────────────────────────────────────────────
    with vid_col:
        vid_placeholder = st.empty()
        _render_video_panel(vid_placeholder, face_path, latest_vid, twin_name)

        # Control bar (decorative — looks like a real call)
        st.markdown(
            '<div class="controls">'
            '  <div class="ctrl-btn" title="Mute">🎙️</div>'
            '  <div class="ctrl-btn" title="Camera">📷</div>'
            '  <div class="ctrl-btn" title="Screen share">🖥️</div>'
            '  <div class="ctrl-btn ctrl-end" title="End call">📵</div>'
            '</div>',
            unsafe_allow_html=True,
        )

        # Engine badge strip
        tts_e = st.session_state.last_tts_engine
        vid_e = st.session_state.last_vid_engine
        if tts_e:
            tts_cls = "engine-ok" if tts_e == "xtts"    else "engine-fb"
            vid_cls = "engine-ok" if vid_e == "wav2lip"  else "engine-fb"
            st.markdown(
                f'<div class="engine-strip">'
                f'Voice: <span class="{tts_cls}">{tts_e}</span> &nbsp;|&nbsp; '
                f'Video: <span class="{vid_cls}">{vid_e}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ── Chat panel ────────────────────────────────────────────────────────────
    with chat_col:
        st.markdown(f"**💬 {_esc(twin_name)}**")

        # Warnings
        for w in st.session_state.turn_warnings[-3:]:
            st.markdown(f'<div class="warn-pill">⚠ {_esc(w)}</div>',
                        unsafe_allow_html=True)

        # Chat history
        history = st.session_state.chat_history
        if history:
            html = '<div class="chat-scroll">'
            for msg in history:
                if msg["role"] == "user":
                    html += (
                        f'<div class="bubble-wrap-user">'
                        f'<div class="bubble bubble-user">'
                        f'<div class="bubble-label">You</div>'
                        f'{_esc(msg["content"])}</div></div>'
                    )
                else:
                    html += (
                        f'<div class="bubble-wrap-twin">'
                        f'<div class="bubble bubble-twin">'
                        f'<div class="bubble-label">{_esc(twin_name)}</div>'
                        f'{_esc(msg["content"])}</div></div>'
                    )
            html += "</div>"
            st.markdown(html, unsafe_allow_html=True)
        else:
            st.caption("Say something to start the conversation…")

        st.divider()

        # Input row — NO st.form so no hard reload flash
        user_input = st.text_input(
            "Your message",
            key="user_msg_input",
            placeholder=f"Message {twin_name}…",
            label_visibility="collapsed",
        )
        send = st.button("Send ➤", use_container_width=True, type="primary")

        if send and user_input.strip():
            _handle_turn(user_input.strip(), vid_placeholder, face_path, twin_name)


def _render_video_panel(placeholder, face_path, latest_vid, twin_name):
    """Show latest lip-sync video OR idle face image."""
    with placeholder.container():
        if latest_vid and Path(latest_vid).exists():
            st.video(latest_vid, autoplay=True, loop=False, muted=False)
        elif face_path and Path(face_path).exists():
            st.image(face_path, use_container_width=True, caption=f"{twin_name} (idle)")
        else:
            st.info("No video yet — send a message!")


def _handle_turn(user_input: str, vid_placeholder, face_path: str, twin_name: str):
    # Optimistically append user bubble immediately
    st.session_state.chat_history.append({"role": "user", "content": user_input})

    # Show "typing…" indicator
    status_box = st.empty()
    status_box.markdown(
        '<div class="status-typing">'
        '<span class="dot"></span>'
        f'{_esc(twin_name)} is thinking…'
        '</div>',
        unsafe_allow_html=True,
    )

    def _status(msg: str):
        status_box.markdown(
            f'<div class="status-typing"><span class="dot"></span>{_esc(msg)}</div>',
            unsafe_allow_html=True,
        )

    result = run_turn(
        user_message=user_input,
        twin_name=st.session_state.twin_name,
        twin_personality=st.session_state.twin_personality,
        face_path=face_path,
        voice_path=st.session_state.voice_path,
        # Pass history WITHOUT the optimistic user bubble we just added
        # (run_turn adds both messages internally)
        chat_history=st.session_state.chat_history[:-1],
        api_key=st.session_state.groq_api_key,
        model=st.session_state.llm_model,
        status_callback=_status,
    )

    status_box.empty()

    if not result["success"]:
        st.session_state.chat_history.pop()  # remove optimistic bubble
        st.error(f"Error: {result['error']}")
        return

    st.session_state.chat_history    = result["updated_history"]
    st.session_state.latest_video    = result["video_path"]
    st.session_state.last_tts_engine = result.get("tts_engine")
    st.session_state.last_vid_engine = result.get("video_engine")

    for w in result.get("warnings", []):
        st.session_state.turn_warnings.append(w)

    # Auto-play the TTS audio (hidden HTML audio tag)
    # This fires even if the video player has muted autoplay restrictions
    audio_file = result["video_path"].replace(".mp4", "_audio.wav")
    if not Path(audio_file).exists():
        # fall back: look for the most recent tts wav in output/
        from pathlib import Path as _P
        wavs = sorted(_P("output").glob("tts_*.wav"), key=lambda p: p.stat().st_mtime)
        if wavs:
            audio_file = str(wavs[-1])
    if Path(audio_file).exists():
        _autoplay_audio(audio_file)

    st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# ROUTER
# ═══════════════════════════════════════════════════════════════════════════════
if st.session_state.page == "call" and st.session_state.twin_ready:
    render_call_page()
else:
    render_setup_page()
