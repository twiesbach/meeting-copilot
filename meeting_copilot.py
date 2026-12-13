"""
Meeting Copilot
---------------
Local live transcription (runs on your laptop) + an optional AI assistant (Claude or OpenAI)
for live Q&A and meeting notes at the end.

- Your microphone is labeled "Me", the system audio (Teams/Zoom/etc.) is labeled "Them".
- Audio never leaves your machine; only text (transcript + your question + context files) goes to the AI provider you chose.
- Text appears live while people talk (grey, italic) and is replaced by the corrected final
  version once the speaker pauses.

Run:
    python meeting_copilot.py --context "C:\\path\\to\\project-folder"
"""

import argparse
import ctypes
import json
import datetime as dt
import os
import queue
import re
import sys
import threading
import time
import tkinter as tk
import warnings
import wave
import struct
import zlib
from pathlib import Path

import numpy as np
import logging

logging.getLogger("pypdf").setLevel(logging.ERROR)   # broken-PDF warnings are noise

warnings.filterwarnings("ignore", message="data discontinuity")  # harmless soundcard loopback noise

# ----------------------------------------------------------------------------- config
SAMPLE_RATE = 16000
BLOCK = 1600                 # 0.1 s blocks
SILENCE_RMS = 0.008          # below this = silence (tune if needed, see README)
SILENCE_END_SEC = 0.8        # pause length that closes a segment
MAX_SEGMENT_SEC = 12         # force a cut for long monologues (also caps live-update cost)
MIN_SEGMENT_SEC = 0.6        # ignore tiny blips
PARTIAL_EVERY_SEC = 0.7      # how often the live (unfinished) text is refreshed
PARTIAL_MIN_SEC = 0.5        # don't bother before this much speech

APP_VERSION = "0.0.1"
UPDATE_REPO = "twiesbach/meeting-copilot"     # GitHub releases are checked for newer versions

# Speech models the user can choose from (all tested). Settings key "speech".
SPEECH_MODES = {
    "cohere": ("Cohere Transcribe", "most accurate, ~2.4 GB"),
    "parakeet": ("Parakeet Ultra", "fast and light, ~700 MB, best for PCs without a graphics chip"),
}
# AI models per provider: key -> (label, live model, notes model). Settings key "<provider>_model".
AI_MODELS = {
    "claude": {
        "sonnet": ("Claude Sonnet 5.5 (recommended)", "claude-sonnet-5-5", "claude-sonnet-5-5"),
        "opus": ("Sonnet 5.5 live, Opus 5.5 for notes (better notes, higher cost)", "claude-sonnet-5-5", "claude-opus-5-5"),
        "haiku": ("Claude Haiku 5.5 (fastest, cheapest)", "claude-haiku-5-5", "claude-haiku-5-5"),
    },
    "openai": {
        "mini": ("GPT-5 mini live, GPT-5 for notes (recommended)", "gpt-5-mini", "gpt-5"),
        "cheap": ("GPT-5 mini only (cheapest)", "gpt-5-mini", "gpt-5-mini"),
        "full": ("GPT-5 for everything (slower)", "gpt-5", "gpt-5"),
    },
}
PROVIDERS = {   # AI assistants the user can pick at first start (or none: transcript only)
    "claude": {"label": "Claude (Anthropic)", "env": "ANTHROPIC_API_KEY", "hint": "sk-ant-…",
               "url": "https://console.anthropic.com/settings/keys"},
    "openai": {"label": "OpenAI", "env": "OPENAI_API_KEY", "hint": "sk-…",
               "url": "https://platform.openai.com/api-keys"},
}
MAX_CONTEXT_CHARS = 400_000  # safety cap for project context

APP_NAME = "Meeting Copilot"
FROZEN = getattr(sys, "frozen", False)                      # running as packaged .exe
APP_DATA = Path(os.environ.get("LOCALAPPDATA", Path.home())) / "MeetingCopilot"
# Models placed next to the .exe (e.g. copied in by hand when downloads are blocked): <app folder>\models
BUNDLED_MODELS = (Path(sys.executable).parent / "models") if FROZEN else (Path(__file__).parent / "models")
# Transcript only: no AI assistant (the user chose "no key" at first start). Nothing but the model
# downloads ever goes online, and the AI buttons are hidden. Decided in main() before any window is built.
TRANSCRIPT_ONLY = os.environ.get("COPILOT_NO_AI") == "1" or "--no-ai" in sys.argv
DEFAULT_OUT = (Path.home() / "Documents" / APP_NAME) if FROZEN else (Path(__file__).parent / "meetings")
ULTRA_REPO_FILE = "handy-computer/parakeet-ultra-gguf/resolve/main/parakeet-ultra-Q8_0.gguf"
ULTRA_URL = f"https://huggingface.co/{ULTRA_REPO_FILE}"
DIAR_URL = ("https://huggingface.co/handy-computer/diar_streaming_sortformer_4spk-v2.1-gguf/resolve/main/"
            "diar_streaming_sortformer_4spk-v2.1-Q8_0.gguf")      # NVIDIA Sortformer, who-spoke-when, max 4 speakers
ACCURATE_URL = ("https://huggingface.co/handy-computer/cohere-transcribe-2.0-gguf/resolve/main/"
                "cohere-transcribe-2.0-Q8_0.gguf")   # Cohere Transcribe 2.0 (Apache 2.0): fewer errors for finished sentences
VOICE_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
             "3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx")   # 3D-Speaker CAM++ (Apache 2.0), ~30 MB
VOICE_FILE = APP_DATA / "voice_profile.npy"
VOICE_THRESHOLD = 0.55     # own voice scored 0.77-0.92 in tests, other people 0.48 at most
VOICE_MIN_SEC = 1.5        # shorter bits ("ok", "genau") are always kept: too short to judge
PARA_GAP_SEC = 20          # same speaker again within this time -> same paragraph
PARA_MAX_CHARS = 900       # ...until the paragraph gets this long
PREROLL_BLOCKS = 3         # keep 0.3 s before speech starts, so short words ("ok", "genau") keep their onset
SUBDIRS = {"audio": "Audio", "tx": "Transcripts", "notes": "Notes"}   # override: settings "subdirs"
SPEAKER_COLORS = ["#86d5c4", "#e9bd82", "#a9b8f5", "#e59ac0", "#b7d98b"]

HANDY_MODEL_DIRS = [
    Path(os.environ.get("APPDATA", "")) / "com.pais.handy" / "models" / "parakeet-tdt-0.6b-v3-int8",
    Path(os.environ.get("LOCALAPPDATA", "")) / "com.pais.handy" / "models" / "parakeet-tdt-0.6b-v3-int8",
]

LIVE_SYSTEM = """You are a discreet live meeting assistant.
You get (1) optional background context about the project, (2) the live transcript so far, and (3) a question.
"Me" = the user, "Them" = the other side of the call. "Speaker 1-4" / "Them 1-4" (or names) come from automatic
speaker detection and can occasionally be wrong. The transcript is machine-generated and may contain errors.
Answer fast and short: 1-5 bullet points or a couple of sentences, no preamble.
Ground answers in the transcript and context; say clearly when something is not covered by either.
Always answer in the language the meeting is mainly held in (judge from the transcript), even if the question
or a quick-button prompt is written in English. Only if the transcript is empty, use the language of the question."""

SUMMARY_SYSTEM = """You write meeting notes from a machine-generated live transcript.
Readers were not in the meeting and want to know in two minutes what was said, what was decided and what happens next.
Your job is to condense, not to take minutes.

Transcript: "Me" = the user of the tool, "Them" = all other participants (everything that came through the speakers).
"Speaker 1-4" (in person, room microphone) or "Them 1-4" (online participants) come from automatic speaker detection:
same number = same voice, occasionally wrong. Assign names/roles where the conversation makes them clear
(introductions, how people address each other, content); in person, the user is one of the speakers.
Lines marked "⚑ FLAG" are moments the user marked as important: what was said there must appear in the notes.
Speech recognition misspells names, companies and numbers. Correct them from the project context (if any);
mark what stays uncertain with "(unclear)". If unsure who a speaker is, use the role instead of a name.

REMOVE: small talk, greetings, technical issues ("can you hear me?"), scheduling without a result, filler,
repetitions, broken-off sentences, off-topic and personal remarks without business relevance.
KEEP, even if mentioned in passing: numbers (with who said them), decisions, commitments, risks, open questions,
contradictions (also against the project context), agreements and to-dos.

OUTPUT: Markdown only, exactly this structure:
<!-- filename: Topic_with_underscores -->
# <Topic>

| | |
|---|---|
| Date / format | <date> · <online/in person> |
| Participants | Name – role, company; … |

## Summary
3–5 short sentences: purpose, key insights, outcome. The one thing to remember comes first.

## 01 <Topic block>
- Bullet
  - Sub-bullet (sparingly)

## 0N Next steps
- What – Who – By when

RULES:
- Topic/filename: 2–5 words, kind of meeting + subject, derived from the content. Not just "Notes" or "Call".
  Filename = topic with "_" instead of spaces, ASCII only.
- Group blocks by CONTENT, not by the order of the conversation; typically 3–6. Last block "Next steps" (if discussed).
- Write in the language the meeting was mainly held in.
- Telegram style: max ~15 words per bullet, facts first. Name speakers only when it matters (commitment, number, opinion).
- **Bold** only for the essentials. Invent nothing. No square brackets.
- As short as possible; a 60-minute meeting fits on 1–2 pages."""


def _local_text(name: str) -> str:
    """Optional personal files in %LOCALAPPDATA%\\MeetingCopilot (never part of the repo or the package)."""
    try:
        return (APP_DATA / name).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def live_system() -> str:
    """LIVE_SYSTEM + optional profile.md (who you are, your team, terminology)."""
    p = _local_text("profile.md")
    return LIVE_SYSTEM + (f"\n\nABOUT THE USER (from their profile):\n{p}" if p else "")


def summary_system() -> str:
    """notes_prompt.md replaces the default notes instructions; profile.md is appended."""
    base, p = _local_text("notes_prompt.md") or SUMMARY_SYSTEM, _local_text("profile.md")
    return base + (f"\n\nABOUT THE USER (from their profile):\n{p}" if p else "")


# ----------------------------------------------------------------------------- theme
THEME = {                    # graphite, like Plaud/Cluely-style overlays
    "bg": "#252525",         # window
    "btn": "#2b2b2b",        # square buttons / input
    "btn_hover": "#343434",
    "border": "#3b3b3b",
    "divider": "#323232",
    "text": "#ececec",
    "title": "#b4b4b4",
    "muted": "#9b9b9b",
    "faint": "#6a6a6a",
    "me": "#86d5c4",         # soft teal
    "them": "#e9bd82",       # soft amber
    "live": "#a2a2a2",
    "flag": "#f0c75e",
    "danger": "#e5484d",
    "card": "#2c2c2c",       # setup sections
    "field": "#363636",      # inputs / dropdowns on cards
    "field_hover": "#404040",
}
FONT = "Segoe UI"
ALPHA_STEPS = [1.0, 0.94, 0.88, 0.8]


def fmt_ts(sec) -> str:
    sec = int(sec or 0)
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


# ----------------------------------------------------------------------------- context
CONTEXT_EXT = (".md", ".txt", ".csv", ".docx", ".pdf")
MAX_FILE_CHARS = 60_000          # one huge IM must not eat the whole budget
MAX_PDF_MB = 40


def context_root() -> Path | None:
    """Start folder of the 'choose project folder' dialog (settings "context_root")."""
    p = load_ui_settings().get("context_root")
    return Path(p) if p and Path(p).exists() else None


def _context_rules() -> dict:
    """Optional %LOCALAPPDATA%\\MeetingCopilot\\context_rules.json to match your own folder structure:
    {"first_files": ["status.md"], "paper_prefixes": ["04_"], "notes_prefixes": ["01_"],
     "overview": ["02_", "01_"], "skip_prefixes": ["07_"],
     "paper_keywords": "offer|proposal", "paper_exclude": "draft|annex"}"""
    try:
        return json.loads((APP_DATA / "context_rules.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _is_cloud_only(p: Path) -> bool:
    """OneDrive/SharePoint 'online-only' file: reading it would trigger a download."""
    try:
        return bool(getattr(p.stat(), "st_file_attributes", 0) & 0x400000)   # RECALL_ON_DATA_ACCESS
    except OSError:
        return True


SKIP_FOLDER_WORDS = {                     # anywhere in the folder name, as a whole word
    "old", "obsolete", "outdated", "veraltet",
    "archive", "archived", "archiv", "archiviert",
    "delete", "deleted", "loeschen", "löschen", "geloescht", "gelöscht", "trash", "papierkorb",
}
SKIP_FOLDER_NAMES = {"alt", "alte", "altes", "backup", "backups", "tmp", "temp", "bin", "del"}   # only as the whole name


def _is_skip_folder(name: str) -> bool:
    """True for (sub)folders like '!_OLD', '00_Archive', 'zu löschen', 'DELETE', 'alt'. Whole-word match,
    so 'Stakeholder', 'Holding' or a folder '5.2.5 Backup & restore' are kept."""
    words = re.findall(r"[a-zäöüß]+", name.lower())
    if any(w in SKIP_FOLDER_WORDS or w.startswith(("archiv", "delete", "lösch", "loesch")) for w in words):
        return True
    return "".join(words) in SKIP_FOLDER_NAMES


def _context_plan(root: Path):
    """Pick and order files: notes/status files first, markdown before documents, newest first.
    Optional context_rules.json adds priorities for numbered folder structures. Returns [(tier, path)]."""
    r = _context_rules()
    first = {x.lower() for x in r.get("first_files", [])} | {"status.md", "claude.md", "readme.md"}
    papers = tuple(x.lower() for x in r.get("paper_prefixes", []))
    notes = tuple(x.lower() for x in r.get("notes_prefixes", []))
    overview = [x.lower() for x in r.get("overview", [])]
    skip = tuple(x.lower() for x in r.get("skip_prefixes", []))
    rows = []
    for p in root.rglob("*"):
        if not p.is_file() or p.name.startswith(("~$", ".")) or p.suffix.lower() not in CONTEXT_EXT:
            continue
        rel = [x.lower() for x in p.relative_to(root).parts]
        folders, name = rel[:-1], rel[-1]
        top = folders[0] if folders else ""
        if any(_is_skip_folder(f) for f in folders):
            continue
        if name in first:
            tier = 0                                        # the project's shared memory
        elif papers and top.startswith(papers):
            if len(folders) != 1:
                continue                                    # exhibits/annexes in subfolders are not the paper
            tier = 1                                        # current decision papers
        elif notes and top.startswith(notes):
            tier = 2                                        # meeting notes, own correspondence
        elif len(overview) == 2 and top.startswith(overview[0]) and len(folders) > 1 \
                and folders[1].startswith(overview[1]):
            tier = 3                                        # overview documents
        elif (skip and top.startswith(skip)) or (overview and top.startswith(overview[0])):
            tier = 9                                        # never auto-loaded
        elif p.suffix.lower() in (".md", ".txt"):
            tier = 4
        else:
            tier = 5
        try:
            mtime = p.stat().st_mtime
        except OSError:
            continue
        rows.append((tier, -mtime, p))
    kw, ex = r.get("paper_keywords"), r.get("paper_exclude")

    def paper_rank(p):   # inside paper folders: the paper itself first, never drafts/annexes
        n = p.name.lower()
        if ex and re.search(ex, n):
            return 2
        return 0 if kw and re.search(kw, n) else 1
    rows = [(t, (paper_rank(p) if t == 1 else 0), m, p) for t, m, p in rows]
    rows = [x for x in rows if not (x[0] == 1 and x[1] == 2)]
    rows.sort(key=lambda x: (x[0], x[1], x[2]))
    seen, plan = set(), []
    for tier, _, _, p in rows:
        if tier == 9:
            continue
        if tier == 1:                                       # only the newest paper per folder
            key = p.relative_to(root).parts[0]
            if key in seen:
                continue
            seen.add(key)
        plan.append((tier, p))
    return plan


def _read_file(p: Path) -> str:
    ext = p.suffix.lower()
    if ext in (".md", ".txt", ".csv"):
        return p.read_text(encoding="utf-8", errors="ignore")
    if ext == ".docx":
        import docx
        d = docx.Document(p)
        parts = [par.text for par in d.paragraphs]
        for t in d.tables:
            parts += [" | ".join(c.text for c in row.cells) for row in t.rows]
        return "\n".join(parts)
    if ext == ".pdf":
        if p.stat().st_size > MAX_PDF_MB * 1e6:
            return ""
        from pypdf import PdfReader
        return "\n".join((pg.extract_text() or "") for pg in PdfReader(p).pages)
    return ""


def load_context(folder: str | None, report=None) -> str:
    """Load the most useful files of a (project) folder up to MAX_CONTEXT_CHARS.
    report(list of (relative path, chars, note)) receives what was loaded."""
    if not folder:
        return ""
    root = Path(folder)
    if not root.exists():
        print(f"[context] folder not found: {root}")
        return ""
    parts, total, loaded = [], 0, []
    for tier, p in _context_plan(root):
        rel = p.relative_to(root)
        if tier >= 3 and _is_cloud_only(p):
            continue                                     # don't pull big online-only files from SharePoint
        try:
            text = _read_file(p).strip()
        except Exception as e:
            print(f"[context] skipped {rel}: {e}")
            continue
        if not text:
            continue
        note = ""
        if len(text) > MAX_FILE_CHARS:
            text, note = text[:MAX_FILE_CHARS] + "\n[… truncated]", "truncated"
        chunk = f"\n\n=== FILE: {rel} ===\n{text}"
        if total + len(chunk) > MAX_CONTEXT_CHARS:
            if tier <= 1:                                # always keep status + current papers, shortened
                chunk = chunk[: max(0, MAX_CONTEXT_CHARS - total)]
                note = "truncated"
            else:
                continue                                 # try smaller files further down
        if not chunk.strip():
            continue
        parts.append(chunk)
        total += len(chunk)
        loaded.append((str(rel), len(text), note))
        print(f"[context] loaded {rel} ({len(text):,} chars{', ' + note if note else ''})")
        if total >= MAX_CONTEXT_CHARS * 0.98:
            break
    if report:
        report(loaded)
    return "".join(parts)


# ----------------------------------------------------------------------------- ASR
class UltraASR:
    """A GGUF speech model via transcribe.cpp (Parakeet Ultra, Cohere Transcribe). Uses the GPU (Vulkan) when available."""

    def __init__(self, path):
        _native_lib_env()
        import transcribe_cpp as tc
        tc.set_log_callback(lambda level, msg: print(f"[asr] {msg.strip()}") if level == 3 else None)
        self.path = Path(path)
        self.model = tc.Model(str(path), backend=os.environ.get("COPILOT_ASR_BACKEND", "auto"))
        self.session = self.model.session()
        self.device = self.model.device.device_type          # 'igpu' / 'gpu' / 'cpu'
        self.accurate = "cohere" in self.path.name.lower()
        self.chunk_sec = 30 if self.accurate else 0          # long recordings: run in pieces (encoder-decoder model)

    def run_long(self, audio):
        """Whole recording -> (words [(t0_ms, t1_ms, text)], segments [(t_sec, text)])."""
        audio = np.ascontiguousarray(audio, dtype=np.float32)
        if not self.chunk_sec or len(audio) <= self.chunk_sec * SAMPLE_RATE:
            r = self.session.run(audio)
            words = [(w.t0_ms, w.t1_ms, w.text) for w in (r.words or ())]
            segs = [(sg.t0_ms / 1000, sg.text.strip()) for sg in (r.segments or ()) if sg.text.strip()]
            return words, segs or ([(0, r.text.strip())] if r.text.strip() else [])
        words, segs, pos, n = [], [], 0, len(audio)
        step, frame = self.chunk_sec * SAMPLE_RATE, SAMPLE_RATE // 10
        while pos < n:
            end = min(n, pos + step)
            if end < n:   # cut in the quietest 0.1 s of the last 5 s, not mid-word
                lo = end - 5 * SAMPLE_RATE
                fr = audio[lo:end][: (end - lo) // frame * frame].reshape(-1, frame)
                end = lo + int(np.argmin((fr ** 2).mean(1))) * frame + frame // 2
            r = self.session.run(np.ascontiguousarray(audio[pos:end]))
            off = pos * 1000 // SAMPLE_RATE
            words += [(w.t0_ms + off, w.t1_ms + off, w.text) for w in (r.words or ())]
            if r.text.strip():
                segs.append((pos / SAMPLE_RATE, r.text.strip()))
            pos = end
        return words, segs

    def recognize(self, audio, sample_rate=SAMPLE_RATE):
        self.last_words = []
        if len(audio) < SAMPLE_RATE // 4:
            return ""
        r = self.session.run(np.ascontiguousarray(audio, dtype=np.float32))
        self.last_words = [(w.t0_ms, w.t1_ms, w.text) for w in (r.words or ())]   # for splitting at speaker changes
        return r.text


def _native_lib_env():
    if FROZEN:   # packaged app: point the bindings at the bundled native library
        lib = Path(sys._MEIPASS) / "transcribe_cpp_native" / "_native" / "transcribe.dll"
        if lib.exists():
            os.environ.setdefault("TRANSCRIBE_LIBRARY", str(lib))


def find_diar_model():
    """Sortformer speaker-detection model: COPILOT_DIAR_MODEL, Hugging Face cache, or our own download."""
    if os.environ.get("COPILOT_DIAR_MODEL"):
        p = Path(os.environ["COPILOT_DIAR_MODEL"])
        return p if p.exists() else None
    hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    found = sorted(hub.glob("models--handy-computer--diar_streaming_sortformer*/snapshots/*/*Q8_0.gguf"))
    found += sorted((APP_DATA / "models").glob("diar_streaming_sortformer*.gguf"))
    found += sorted(BUNDLED_MODELS.glob("diar_streaming_sortformer*.gguf"))
    return found[0] if found else None


def find_accurate_model():
    """Cohere Transcribe 2.0 (more accurate DE/EN): COPILOT_ACCURATE_MODEL, Hugging Face cache, or our own download."""
    if os.environ.get("COPILOT_ACCURATE_MODEL"):
        p = Path(os.environ["COPILOT_ACCURATE_MODEL"])
        return p if p.exists() else None
    hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    found = sorted(hub.glob("models--handy-computer--cohere-transcribe-2.0-gguf/snapshots/*/*Q8_0.gguf"))
    found += sorted((APP_DATA / "models").glob("cohere-transcribe-2.0-Q8_0.gguf"))
    found += sorted(BUNDLED_MODELS.glob("cohere-transcribe-2.0-Q8_0.gguf"))
    return found[0] if found else None


def speech_mode() -> str:
    """'cohere' / 'parakeet' / 'both' (settings "speech"; env COPILOT_SPEECH overrides)."""
    m = os.environ.get("COPILOT_SPEECH") or load_ui_settings().get("speech")
    if m == "both":
        return "cohere"                                   # older setting: one model is enough
    if m in SPEECH_MODES:
        return m
    return "parakeet" if load_ui_settings().get("accurate", True) is False else "cohere"


def speech_missing(mode=None) -> list:
    """[(name, url, size)] of models the chosen speech mode still needs."""
    mode = mode or speech_mode()
    need = []
    if mode == "parakeet" and not find_ultra_model():
        need.append(("Parakeet Ultra", ULTRA_URL, "~700 MB"))
    if mode == "cohere" and not find_accurate_model():
        need.append(("Cohere Transcribe", ACCURATE_URL, "~2.4 GB"))
    return need


def load_accurate():
    """Cohere for finished sentences (modes 'cohere' and 'both'), or None (not downloaded / not chosen / failed)."""
    if os.environ.get("COPILOT_ACCURATE", "1") != "1" or speech_mode() == "parakeet":
        return None
    path = find_accurate_model()
    if not path:
        return None
    try:
        m = UltraASR(path)
        print(f"[asr] accurate model: {path.name} on {m.device}")
        return m
    except Exception as e:
        print(f"[asr] accurate model failed ({e}), using the live model for everything")
        return None


def find_voice_model():
    name = VOICE_URL.rsplit("/", 1)[1]
    for p in (APP_DATA / "models" / name, BUNDLED_MODELS / name):
        if p.exists():
            return p
    return None


def speech_model_ready():
    """The chosen speech mode has its models (the app falls back to whatever exists if not)."""
    return not speech_missing()


class VoiceProfile:
    """Your voice as a fingerprint (speaker embedding, computed locally). Used to leave out other people
    talking near your microphone. The profile is a list of numbers, not a recording."""

    def __init__(self, model_path, profile=None):
        import sherpa_onnx
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(model_path), num_threads=2)
        self.ex = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        self.ref = profile
        self.lock = threading.Lock()

    @classmethod
    def load(cls):
        """The saved profile, or None if there is none (or the model is missing)."""
        mp = find_voice_model()
        if not mp or not VOICE_FILE.exists():
            return None
        try:
            return cls(mp, np.load(VOICE_FILE))
        except Exception as e:
            print(f"[voice] could not load profile: {e}")
            return None

    def embed(self, audio):
        with self.lock:
            st = self.ex.create_stream()
            st.accept_waveform(SAMPLE_RATE, np.ascontiguousarray(audio, dtype=np.float32))
            st.input_finished()
            e = np.array(self.ex.compute(st), dtype=np.float32)
        return e / (np.linalg.norm(e) + 1e-9)

    def similarity(self, audio):
        return float(self.embed(audio) @ self.ref)

    def is_other(self, audio):
        """True only when we are fairly sure this is someone else (long enough to judge, low similarity)."""
        if self.ref is None or len(audio) < VOICE_MIN_SEC * SAMPLE_RATE:
            return False
        return self.similarity(audio) < VOICE_THRESHOLD

    def enroll(self, audio):
        """Build the profile from ~20-30 s of you speaking (silence is skipped). Returns seconds of speech used."""
        frame = SAMPLE_RATE // 10
        fr = audio[: len(audio) // frame * frame].reshape(-1, frame)
        rms = np.sqrt((fr ** 2).mean(1))
        speech = fr[rms > max(SILENCE_RMS, np.percentile(rms, 90) * 0.15)].reshape(-1)
        if len(speech) < 8 * SAMPLE_RATE:
            raise RuntimeError("Too little speech - please read a bit longer and closer to the microphone.")
        self.ref = self.embed(speech)
        VOICE_FILE.parent.mkdir(parents=True, exist_ok=True)
        np.save(VOICE_FILE, self.ref)
        return len(speech) / SAMPLE_RATE


class Diarizer:
    """Who spoke when on one audio track (NVIDIA Sortformer, up to 4 voices).

    Gets the same samples as the WAV writer (write / pad_to), so its clock is the meeting clock.
    On a GPU it runs live (~1 s behind); on CPU only it is too slow for live use and runs once at the end."""

    def __init__(self, path):
        _native_lib_env()
        import transcribe_cpp as tc
        self.tc = tc
        self.model = tc.Model(str(path), backend=os.environ.get("COPILOT_ASR_BACKEND", "auto"))
        self.session = tc.DiarizeSession(self.model)
        self.device = self.model.device.device_type
        self.live = self.device != "cpu" and os.environ.get("COPILOT_DIAR_LIVE", "1") == "1"
        self.segments: list = []          # (t0_ms, t1_ms, speaker_id)
        self.processed_ms = 0
        self.n = 0                        # samples received
        self.lock = threading.Lock()
        self.q: queue.Queue = queue.Queue()
        self.done = threading.Event()
        self.stream = None
        if self.live:
            self.stream = self.session.stream(family=tc.SortformerDiarizeOptions(preset="low_latency"))
            threading.Thread(target=self._run, daemon=True).start()

    # --- audio in (same interface as AudioWriter)
    def write(self, x):
        self.n += len(x)
        if self.live:
            self.q.put(np.asarray(x, dtype=np.float32))

    def pad_to(self, sec):
        missing = int(sec * SAMPLE_RATE) - self.n
        if missing > 0:
            self.write(np.zeros(missing, dtype=np.float32))

    def _update(self, u):
        with self.lock:
            self.segments = [(s.t0_ms, s.t1_ms, s.speaker_id) for s in u.segments]
            self.processed_ms = u.processed_ms

    def _run(self):
        pending, closing = [], False
        while True:
            try:
                item = self.q.get(timeout=0.3)
                if item is None:
                    closing = True
                else:
                    pending.append(item)
                while True:                                   # take everything that is queued
                    item = self.q.get_nowait()
                    closing = closing or item is None
                    if item is not None:
                        pending.append(item)
            except queue.Empty:
                pass
            try:
                if pending and (closing or sum(map(len, pending)) >= SAMPLE_RATE // 2):
                    self._update(self.stream.feed(np.concatenate(pending)))
                    pending = []
                if closing:
                    self._update(self.stream.flush())
                    break
            except Exception as e:
                print(f"[diar] live speaker detection stopped: {e}")
                self.live = False
                break
        self.done.set()

    def close(self, wav_path=None):
        """End of meeting: stop the live stream, then analyse the whole saved WAV once with the
        accurate offline setting (live labels are a quick first guess; ~1.5 min per hour on a GPU)."""
        if self.stream is not None and self.live:
            self.q.put(None)
            self.done.wait(timeout=60)
        if wav_path and Path(wav_path).exists():
            self.run_file(read_wav(wav_path))

    def run_file(self, pcm):
        segs = self.session.run(np.ascontiguousarray(pcm, dtype=np.float32))
        new = [(s.t0_ms, s.t1_ms, s.speaker_id) for s in segs]
        with self.lock:
            self.segments = self._remap(new, self.segments)
            self.processed_ms = int(len(pcm) * 1000 / SAMPLE_RATE)

    @staticmethod
    def _remap(new, old):
        """Give the new speaker ids the numbers the same voices had before (so names you set stay right)."""
        if not old or not new:
            return new
        ov = {}
        for a, b, s in new:
            for c, d, t in old:
                o = min(b, d) - max(a, c)
                if o > 0:
                    ov[(s, t)] = ov.get((s, t), 0) + o
        mapping, used = {}, set()
        for (s, t), _ in sorted(ov.items(), key=lambda x: -x[1]):
            if s not in mapping and t not in used:
                mapping[s] = t; used.add(t)
        free = [i for i in range(1, 20) if i not in used]
        for s in sorted({s for *_, s in new}):
            if s not in mapping:
                mapping[s] = free.pop(0)
        return [(a, b, mapping[s]) for a, b, s in new]

    # --- lookups (ms on the meeting clock)
    def speaker_at(self, t0, t1):
        with self.lock:
            segs = self.segments
        best, best_ov = None, 0
        for a, b, spk in segs:
            ov = min(b, t1) - max(a, t0)
            if ov > best_ov:
                best, best_ov = spk, ov
        return best

    def current(self):
        """Speaker of the most recent turn (for the live line)."""
        with self.lock:
            segs = self.segments
        return max(segs, key=lambda s: s[1])[2] if segs else None

    def split(self, t0_ms, dur_ms, words, text):
        """Assign one transcribed segment to speakers. words: [(t0_ms, t1_ms, text)] relative to t0_ms.
        Returns [(start_ms, speaker_id or None, text)], split where the voice changes."""
        if not words:
            return [(t0_ms, self.speaker_at(t0_ms, t0_ms + dur_ms), text)]
        runs, prev = [], None
        for a, b, w in words:
            spk = self.speaker_at(t0_ms + a, t0_ms + max(b, a + 40)) or prev
            prev = spk
            if runs and runs[-1][1] == spk:
                runs[-1][2].append(w)
            else:
                runs.append([t0_ms + a, spk, [w]])
        merged = []                                   # a 1-2 word blip is more likely an error than a turn
        for r in runs:
            if merged and len(r[2]) <= 2:
                merged[-1][2] += r[2]
            else:
                merged.append(r)
        if len(merged) > 1 and len(merged[0][2]) <= 2:
            merged[1][2] = merged[0][2] + merged[1][2]; merged[1][0] = merged[0][0]; merged.pop(0)
        return [(a, spk, " ".join(ws).strip()) for a, spk, ws in merged]


class Tee:
    """Send one track's audio to the WAV writer and the speaker detector."""

    def __init__(self, *targets):
        self.targets = targets

    def write(self, x):
        for t in self.targets:
            t.write(x)

    def pad_to(self, sec):
        for t in self.targets:
            t.pad_to(sec)


def find_ultra_model():
    """Model Handy is set to (or any Parakeet Ultra GGUF it downloaded); COPILOT_ASR_MODEL overrides."""
    if os.environ.get("COPILOT_ASR_MODEL"):
        return Path(os.environ["COPILOT_ASR_MODEL"])
    hub = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
    found = sorted(hub.glob("models--handy-computer--parakeet-ultra-gguf/snapshots/*/*.gguf"))   # Handy's copy
    found += sorted((APP_DATA / "models").glob("parakeet-ultra*.gguf"))                         # our own download
    found += sorted(BUNDLED_MODELS.glob("parakeet-ultra*.gguf"))                                 # shipped with the app
    try:  # prefer the exact file selected in Handy's settings
        settings = (Path(os.environ.get("APPDATA", "")) / "com.pais.handy" / "settings_store.json").read_text(encoding="utf-8")
        name = re.search(r'"selected_model"\s*:\s*"[^"]*/([^"/]+\.gguf)"', settings).group(1)
        found = sorted(found, key=lambda p: p.name != name)
    except Exception:
        pass
    return found[0] if found else None


def download_ultra(progress=lambda done, total: None, cancel=None, url=ULTRA_URL, dest_dir=None):
    """Download a model (default Parakeet Ultra, ~700 MB) to %LOCALAPPDATA%\\MeetingCopilot\\models. Returns the path."""
    import urllib.request
    try:
        import truststore            # use the Windows certificate store (works behind corporate SSL inspection)
        truststore.inject_into_ssl()
    except Exception:
        pass
    dest = Path(dest_dir or APP_DATA / "models") / url.rsplit("/", 1)[1]
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(".part")
    req = urllib.request.Request(url, headers={"User-Agent": "meeting-copilot"})
    with urllib.request.urlopen(req, timeout=60) as r, open(part, "wb") as f:
        total, done = int(r.headers.get("Content-Length", 0)), 0
        while True:
            if cancel and cancel.is_set():
                raise RuntimeError("cancelled")
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            progress(done, total)
    if total and part.stat().st_size != total:
        raise RuntimeError("download incomplete")
    part.replace(dest)
    return dest


SETTINGS_FILE = APP_DATA / "window.json"


def load_ui_settings() -> dict:
    try:
        import json
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def output_subdirs() -> dict:
    """Subfolder names inside the output folder (settings "subdirs" can rename them)."""
    return {**SUBDIRS, **load_ui_settings().get("subdirs", {})}


def save_ui_settings(**kw):
    try:
        import json
        data = load_ui_settings(); data.update(kw)
        APP_DATA.mkdir(parents=True, exist_ok=True)
        SETTINGS_FILE.write_text(json.dumps(data), encoding="utf-8")
    except Exception as e:
        print(f"[ui] could not save window settings: {e}")


def get_api_key(provider="claude"):
    """Environment first, then the per-user Windows environment (set by setx or by our setup screen)."""
    env = PROVIDERS[provider]["env"]
    key = os.environ.get(env, "").strip()
    if not key and sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                key = str(winreg.QueryValueEx(k, env)[0]).strip()
        except OSError:
            pass
    if key:
        os.environ[env] = key
    return key or None


def save_api_key(key, provider="claude"):
    env = PROVIDERS[provider]["env"]
    os.environ[env] = key
    if sys.platform == "win32":
        import winreg
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment", 0, winreg.KEY_SET_VALUE) as k:
            winreg.SetValueEx(k, env, 0, winreg.REG_SZ, key)


def check_api_key(key, provider="claude"):
    """Returns None if the key works, else an error message. Listing models costs nothing."""
    try:
        if provider == "openai":
            import openai
            try:
                openai.OpenAI(api_key=key).models.list()
                return None
            except openai.AuthenticationError:
                return "This key was rejected (401). Check it was copied completely."
        import anthropic
        try:
            anthropic.Anthropic(api_key=key).models.list(limit=1)
            return None
        except anthropic.AuthenticationError:
            return "This key was rejected (401). Check it was copied completely."
    except Exception as e:
        return f"Could not reach the {PROVIDERS[provider]['label']} API: {e}"


def _version(tag: str) -> tuple:
    nums = [int(x) for x in re.findall(r"\d+", tag.split("-")[0])[:3]]
    return tuple(nums + [0] * (3 - len(nums)))


def check_update():
    """Newest GitHub release (pre-releases included) if it is newer than this app, else None.
    Returns {"tag", "zip", "size", "page"}. Silent on any error (offline, private repo, rate limit)."""
    import urllib.request
    try:
        try:
            import truststore
            truststore.inject_into_ssl()
        except Exception:
            pass
        req = urllib.request.Request(f"https://api.github.com/repos/{UPDATE_REPO}/releases?per_page=10",
                                     headers={"User-Agent": "meeting-copilot", "Accept": "application/vnd.github+json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            releases = json.loads(r.read().decode("utf-8"))
    except Exception as e:
        print(f"[update] check failed: {e}")
        return None
    best = None
    for rel in releases:
        if rel.get("draft"):
            continue
        zips = [a for a in rel.get("assets", []) if a.get("name", "").lower().endswith(".zip")]
        if zips and (best is None or _version(rel["tag_name"]) > _version(best["tag"])):
            best = {"tag": rel["tag_name"], "zip": zips[0]["browser_download_url"], "size": zips[0].get("size", 0),
                    "page": rel.get("html_url", "")}
    if best and _version(best["tag"]) > _version(APP_VERSION):
        return best
    return None


def install_update(info, progress=lambda done, total: None):
    """Download the release zip, unpack it, and hand over to a small script that waits for this app
    to close, copies the new files over the app folder (models and settings stay) and restarts it."""
    import subprocess, zipfile
    app_dir = Path(sys.executable).parent
    upd = APP_DATA / "update"
    shutil_rm(upd)
    upd.mkdir(parents=True, exist_ok=True)
    zpath = download_ultra(progress, url=info["zip"], dest_dir=upd)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(upd / "new")
    exes = list((upd / "new").rglob("Meeting Copilot.exe"))
    if not exes:
        raise RuntimeError("the download contains no Meeting Copilot.exe")
    src = exes[0].parent
    script = APP_DATA / "update.cmd"
    # ASCII only: cmd misreads non-ASCII bytes in batch files, so all paths (user names with umlauts!)
    # come in as environment variables, which Windows passes on as Unicode
    script.write_text("\r\n".join([
        "@echo off",
        ":wait",
        '"%SystemRoot%\\System32\\tasklist.exe" /FI "PID eq %MC_PID%" | "%SystemRoot%\\System32\\find.exe" "%MC_PID%" >nul'
        ' && ("%SystemRoot%\\System32\\ping.exe" -n 2 127.0.0.1 >nul & goto wait)',
        '"%SystemRoot%\\System32\\robocopy.exe" "%MC_SRC%\\_internal" "%MC_DST%\\_internal" /MIR /R:5 /W:1 >nul',
        '"%SystemRoot%\\System32\\robocopy.exe" "%MC_SRC%" "%MC_DST%" /E /XD "%MC_SRC%\\_internal" /R:5 /W:1 >nul',
        'start "" "%MC_DST%\\Meeting Copilot.exe"',
        'rmdir /s /q "%MC_UPD%"',
    ]) + "\r\n", encoding="ascii", newline="")
    cmd, env = update_command(script, src, app_dir, upd)
    subprocess.Popen(cmd, env=env, close_fds=True, creationflags=0x08000000)   # CREATE_NO_WINDOW


def update_command(script: Path, src: Path, app_dir: Path, upd: Path, pid=None):
    env = {**os.environ, "MC_PID": str(pid or os.getpid()), "MC_SRC": str(src), "MC_DST": str(app_dir),
           "MC_UPD": str(upd)}
    return ["cmd", "/c", str(script)], env


def shutil_rm(p: Path):
    import shutil
    shutil.rmtree(p, ignore_errors=True)


def app_folder_writable() -> bool:
    try:
        t = Path(sys.executable).parent / ".write_test"
        t.write_text("x"); t.unlink()
        return True
    except OSError:
        return False


# Meeting apps whose microphone use means "a call is running". Only these count: talking to another
# app (a voice assistant, the browser, a recorder) never triggers the reminder.
MEETING_APPS = {"msteams_": "Teams", "teams.exe": "Teams", "ms-teams.exe": "Teams", "zoom.exe": "Zoom",
                "atmgr.exe": "Webex", "ciscocollabhost.exe": "Webex", "webexmta.exe": "Webex"}
MIC_USAGE_KEY = r"Software\Microsoft\Windows\CurrentVersion\CapabilityAccessManager\ConsentStore\microphone"
AUTOSTART_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
AUTOSTART_NAME = "MeetingCopilot"


def meeting_in_call():
    """Name of the meeting app that is using the microphone right now ('Teams', 'Zoom', 'Webex'), else None.
    Windows keeps this per app (the same info as the mic icon in the taskbar); a running use has stop time 0."""
    if sys.platform != "win32":
        return None
    import winreg

    def in_use(root, sub):
        try:
            with winreg.OpenKey(root, sub) as k:
                return winreg.QueryValueEx(k, "LastUsedTimeStop")[0] == 0 and \
                    winreg.QueryValueEx(k, "LastUsedTimeStart")[0] > 0
        except OSError:
            return False

    def app_of(name):
        n = name.lower().rsplit("#", 1)[-1]
        return next((label for key, label in MEETING_APPS.items() if n == key or (key.endswith("_") and n.startswith(key))), None)

    for sub in (MIC_USAGE_KEY, MIC_USAGE_KEY + r"\NonPackaged"):
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, sub) as k:
                i = 0
                while True:
                    try:
                        name = winreg.EnumKey(k, i)
                    except OSError:
                        break
                    i += 1
                    label = app_of(name)
                    if label and in_use(winreg.HKEY_CURRENT_USER, sub + "\\" + name):
                        return label
        except OSError:
            continue
    return None


def _app_command(*extra) -> str:
    exe = Path(sys.executable)
    if FROZEN:
        return f'"{exe}" ' + " ".join(extra)
    pyw = exe.with_name("pythonw.exe") if exe.with_name("pythonw.exe").exists() else exe
    return f'"{pyw}" "{Path(__file__).resolve()}" ' + " ".join(extra)


def autostart_enabled() -> bool:
    if sys.platform != "win32":
        return False
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, AUTOSTART_KEY) as k:
            winreg.QueryValueEx(k, AUTOSTART_NAME)
            return True
    except OSError:
        return False


def set_autostart(on: bool):
    """Start with Windows, minimized and ready (only for this Windows user, no admin rights)."""
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, AUTOSTART_KEY, 0, winreg.KEY_SET_VALUE) as k:
        if on:
            winreg.SetValueEx(k, AUTOSTART_NAME, 0, winreg.REG_SZ, _app_command("--background"))
        else:
            try:
                winreg.DeleteValue(k, AUTOSTART_NAME)
            except OSError:
                pass


def ai_provider():
    """'claude' / 'openai' / 'none' (transcript only), or None if the user hasn't chosen yet."""
    p = load_ui_settings().get("ai_provider")
    if p in ("claude", "openai", "none"):
        return p
    return "claude" if get_api_key("claude") else None     # installs from before the choice existed


def ai_models(provider) -> tuple:
    """(live model, notes model) for the provider: settings "<provider>_model", env variables override."""
    opts = AI_MODELS.get(provider, AI_MODELS["claude"])
    _, live, notes = opts.get(load_ui_settings().get(f"{provider}_model")) or next(iter(opts.values()))
    pre = "COPILOT_OPENAI_" if provider == "openai" else "COPILOT_"
    return os.environ.get(pre + "LIVE_MODEL") or live, os.environ.get(pre + "SUMMARY_MODEL") or notes


class AI:
    """The AI assistant behind questions and notes: Claude or OpenAI, same prompts for both.
    The model is read from the settings on every call, so a change in ••• applies right away."""

    def __init__(self, provider):
        self.provider = provider
        if provider == "openai":
            import openai
            self.openai = openai
            self.client = openai.OpenAI(api_key=get_api_key("openai"))
        else:
            import anthropic
            self.client = anthropic.Anthropic(api_key=get_api_key("claude"))

    def _openai_call(self, **kw):
        """Reasoning models want max_completion_tokens / reasoning_effort; retry plainly if a model refuses them."""
        try:
            return self.client.chat.completions.create(**kw)
        except self.openai.BadRequestError as e:
            if "reasoning_effort" in kw and "reasoning" in str(e).lower():
                kw.pop("reasoning_effort")
                return self.client.chat.completions.create(**kw)
            raise

    @staticmethod
    def _sys_text(system, context):
        return system + (f"\n\nPROJECT CONTEXT:\n{context}" if context else "")

    @staticmethod
    def _blocks(system, context):
        blocks = [{"type": "text", "text": system}]
        if context:   # cached -> fast & cheap on repeat questions
            blocks.append({"type": "text", "text": "PROJECT CONTEXT:\n" + context, "cache_control": {"type": "ephemeral"}})
        return blocks

    def stream(self, system, context, user, fast=False, max_tokens=800):
        """Yields the answer text piece by piece."""
        if self.provider == "openai":
            resp = self._openai_call(
                model=ai_models("openai")[0], stream=True, max_completion_tokens=max_tokens * 5,   # reasoning counts too
                reasoning_effort="minimal" if fast else "low",
                messages=[{"role": "system", "content": self._sys_text(system, context)},
                          {"role": "user", "content": user}])
            for chunk in resp:
                if chunk.choices and chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
            return
        model = ai_models("claude")[0]
        extra = {}
        if fast and model.startswith("claude-sonnet-5-5"):
            extra = {"thinking": {"type": "between_tools"}}      # no thinking -> first words within a second
        elif fast and model.startswith("claude-haiku"):
            extra = {"thinking": {"type": "disabled"}}
        with self.client.messages.stream(model=model, max_tokens=max_tokens, system=self._blocks(system, context),
                                         messages=[{"role": "user", "content": user}],
                                         output_config={"effort": "low"}, **extra) as st:
            for chunk in st.text_stream:
                yield chunk

    def complete(self, system, context, user, max_tokens=4000):
        """The whole answer at once (meeting notes)."""
        if self.provider == "openai":
            r = self._openai_call(model=ai_models("openai")[1], max_completion_tokens=max_tokens * 4,
                                  reasoning_effort="low",
                                  messages=[{"role": "system", "content": self._sys_text(system, context)},
                                            {"role": "user", "content": user}])
            return (r.choices[0].message.content or "").strip()
        r = self.client.messages.create(model=ai_models("claude")[1], max_tokens=max_tokens, system=self._blocks(system, context),
                                        messages=[{"role": "user", "content": user}])
        return "".join(b.text for b in r.content if getattr(b, "type", "") == "text").strip()


def load_asr():
    global PARTIAL_EVERY_SEC
    if speech_mode() == "cohere" and (acc := load_accurate()) is not None:
        print("[asr] Cohere Transcribe for live text and finished sentences")
        return acc                                   # one model for everything
    if os.environ.get("COPILOT_ASR", "ultra") == "ultra":
        path = find_ultra_model()
        if path and path.exists():
            try:
                try:
                    m = UltraASR(path)
                except Exception as e:
                    print(f"[asr] GPU start failed ({e}), trying CPU")
                    os.environ["COPILOT_ASR_BACKEND"] = "cpu"
                    m = UltraASR(path)
                if m.device != "cpu":
                    PARTIAL_EVERY_SEC = 0.4      # GPU is fast enough for snappier live text
                print(f"[asr] using Parakeet Ultra ({path.name}) on {m.device}")
                return m
            except Exception as e:
                print(f"[asr] Parakeet Ultra failed ({e}), falling back to Parakeet v3 (ONNX)")
        elif (acc := load_accurate() or (UltraASR(find_accurate_model()) if find_accurate_model() else None)) is not None:
            print("[asr] Parakeet Ultra not found, using Cohere Transcribe for live text too")
            return acc
        else:
            print("[asr] Parakeet Ultra not found in Handy's downloads, using Parakeet v3 (ONNX)")
    try:
        import onnx_asr
    except ImportError:
        raise RuntimeError("Speech model not available. Restart and download Parakeet Ultra in the setup screen.")
    for d in HANDY_MODEL_DIRS:
        if d.exists():
            try:
                m = onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", str(d), quantization="int8")
                print(f"[asr] using Handy's Parakeet model at {d}")
                return m
            except Exception as e:
                print(f"[asr] could not load Handy model ({e}), falling back to download")
    print("[asr] loading Parakeet v3 int8 (downloads once, ~650 MB)...")
    return onnx_asr.load_model("nemo-parakeet-tdt-0.6b-v3", quantization="int8")


class Transcriber:
    """One worker thread runs the ASR model.

    Final segments (speaker paused) always go first. Live/partial requests only keep the newest
    one per speaker, so the model never falls behind: if it is busy, stale partials are dropped.
    """

    def __init__(self, on_final, on_partial):
        self.model = load_asr()
        acc = None if getattr(self.model, "accurate", False) else load_accurate()
        self.final_model = acc or self.model          # finished sentences: the accurate model when we have it
        self.verify = None                            # (speaker, audio) -> True if it is someone in the background
        self.finals: queue.Queue = queue.Queue()
        self.partials: dict = {}            # speaker -> (seg_id, audio)
        self.finalized: set = set()         # seg_ids already finished (skip late partials)
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self.busy = False
        self.on_final, self.on_partial = on_final, on_partial
        self.model.recognize(np.zeros(SAMPLE_RATE, dtype=np.float32), sample_rate=SAMPLE_RATE)  # warm-up
        if self.final_model is not self.model:
            self.final_model.recognize(np.zeros(SAMPLE_RATE, dtype=np.float32))
        threading.Thread(target=self._run, daemon=True).start()

    def submit(self, speaker, seg_id, t_start, audio):
        self.finals.put((speaker, seg_id, t_start, audio))
        self.wake.set()

    def partial(self, speaker, seg_id, audio):
        with self.lock:
            self.partials[speaker] = (seg_id, audio)
        self.wake.set()

    def idle(self):
        with self.lock:
            return self.finals.empty() and not self.busy

    def _recognize(self, audio, model=None):
        text = (model or self.model).recognize(audio.astype(np.float32), sample_rate=SAMPLE_RATE)
        return (text if isinstance(text, str) else getattr(text, "text", str(text))).strip()

    def _run(self):
        while True:
            try:
                speaker, seg_id, t_start, audio = self.finals.get_nowait()
                self.busy = True
                try:
                    self.finalized.add(seg_id)
                    with self.lock:
                        if self.partials.get(speaker, (None,))[0] == seg_id:
                            del self.partials[speaker]
                    text = self._recognize(audio, self.final_model)
                    bg = False
                    if text and self.verify is not None:
                        try:
                            bg = bool(self.verify(speaker, audio))
                        except Exception as e:
                            print(f"[voice] check failed: {e}")
                    self.on_final(speaker, seg_id, t_start, text, getattr(self.final_model, "last_words", None),
                                  len(audio) / SAMPLE_RATE, bg=bg)
                except Exception as e:
                    print(f"[asr] error: {e}")
                    self.on_final(speaker, seg_id, t_start, "", None, 0)
                finally:
                    self.busy = False
                continue
            except queue.Empty:
                pass

            with self.lock:
                item = None
                if self.partials:
                    speaker = next(iter(self.partials))
                    item = (speaker, *self.partials.pop(speaker))
            if item is None:
                self.wake.wait(0.1)
                self.wake.clear()
                continue
            speaker, seg_id, audio = item
            if seg_id in self.finalized:
                continue
            try:
                text = self._recognize(audio)
                if text and seg_id not in self.finalized:
                    self.on_partial(speaker, seg_id, text)
            except Exception as e:
                print(f"[asr] partial error: {e}")


# ----------------------------------------------------------------------------- audio
def _com_init():
    """soundcard uses Windows COM; every thread that touches audio must initialize it
    (otherwise: Error 0x800401f0 CO_E_NOTINITIALIZED)."""
    import soundcard  # noqa: F401  must be imported BEFORE CoInitializeEx (its import fails on S_FALSE)
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.ole32.CoInitializeEx(None, 0x0)  # COINIT_MULTITHREADED


_seg_counter = iter(range(1, 10**9))
PAUSED = threading.Event()   # set = recorders keep running but ignore audio
MIC_MUTED = threading.Event()  # set = my microphone ("Me") is ignored, meeting audio keeps recording


def record_loop(get_recorder, speaker, transcriber, stop_event, t0, on_activity=None, writer=None):
    """Energy-based segmentation: collect speech until a pause, then send to ASR.
    While a segment is open, the growing buffer is sent for live (partial) transcription."""
    buf, silent_blocks, seg_start, seg_id = [], 0, None, None
    end_blocks = int(SILENCE_END_SEC * SAMPLE_RATE / BLOCK)
    max_blocks = int(MAX_SEGMENT_SEC * SAMPLE_RATE / BLOCK)
    partial_blocks = max(1, int(PARTIAL_EVERY_SEC * SAMPLE_RATE / BLOCK))
    partial_min = int(PARTIAL_MIN_SEC * SAMPLE_RATE / BLOCK)
    last_partial, active = 0, False
    preroll = []                      # the last few blocks before speech started
    _com_init()

    def close_segment():
        nonlocal buf, silent_blocks, seg_start, seg_id, last_partial
        audio = np.concatenate(buf)
        if len(audio) / SAMPLE_RATE >= MIN_SEGMENT_SEC:
            transcriber.submit(speaker, seg_id, seg_start, audio)
        elif on_activity:
            on_activity(speaker, "drop", seg_id)
        buf, silent_blocks, seg_start, seg_id, last_partial = [], 0, None, None, 0

    try:
        with get_recorder() as rec:
            print(f"[audio] {speaker}: recording")
            if writer:
                writer.pad_to(time.time() - t0)
            while not stop_event.is_set():
                data = rec.record(numframes=BLOCK)
                mono = data.mean(axis=1) if data.ndim > 1 else data
                if PAUSED.is_set() or (speaker == "Me" and MIC_MUTED.is_set()):
                    if writer:
                        writer.write(np.zeros(len(mono), dtype=np.float32))   # paused = silence, keeps tracks aligned
                    if buf:
                        close_segment()
                    continue
                if writer:
                    writer.write(mono)
                rms = float(np.sqrt(np.mean(mono ** 2)) + 1e-12)
                speaking = rms >= SILENCE_RMS
                if on_activity and speaking != active:
                    active = speaking
                    on_activity(speaker, "on" if speaking else "off", None)
                if speaking:
                    if seg_start is None:
                        seg_start = time.time() - t0 - len(preroll) * BLOCK / SAMPLE_RATE
                        seg_id = next(_seg_counter)
                        buf = list(preroll)
                        preroll = []
                    buf.append(mono)
                    silent_blocks = 0
                elif buf:
                    buf.append(mono)
                    silent_blocks += 1
                else:
                    preroll = (preroll + [mono])[-PREROLL_BLOCKS:]
                if buf and (silent_blocks >= end_blocks or len(buf) >= max_blocks):
                    close_segment()
                elif buf and len(buf) >= partial_min and len(buf) - last_partial >= partial_blocks:
                    last_partial = len(buf)
                    transcriber.partial(speaker, seg_id, np.concatenate(buf))
            if buf:
                close_segment()   # flush what was being said when the meeting ended
    except Exception as e:
        print(f"[audio] {speaker} stopped with error: {e}")


class AudioWriter:
    """Streams one speaker's audio to a 16 kHz mono WAV (header is updated on every write,
    so the file stays usable even if the app crashes)."""

    def __init__(self, path):
        self.path = Path(path)
        self.w = wave.open(str(self.path), "wb")
        self.w.setnchannels(1); self.w.setsampwidth(2); self.w.setframerate(SAMPLE_RATE)
        self.n = 0
        self.lock = threading.Lock()

    def write(self, x):
        pcm = (np.clip(x, -1.0, 1.0) * 32767).astype("<i2")
        with self.lock:
            if self.w:
                self.w.writeframes(pcm.tobytes())
                self.n += len(pcm)

    def pad_to(self, sec):
        """Write silence so this track lines up with the meeting clock."""
        missing = int(sec * SAMPLE_RATE) - self.n
        if missing > 0:
            self.write(np.zeros(missing, dtype=np.float32))

    def close(self):
        with self.lock:
            if self.w:
                self.w.close()
                self.w = None


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        a = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
        return a if w.getnchannels() == 1 else a.reshape(-1, w.getnchannels()).mean(axis=1)


def retranscribe_tracks(tracks, asr=None, progress=print, diar=None, diar_track=None, label=None, voice=None):
    """Transcribe full recordings in one pass (better context than the live segments).
    tracks: {speaker: wav_path}. With a Diarizer, diar_track is split into its voices (label(id) -> name).
    With a VoiceProfile, longer bits on the "Me" track that are not your voice are left out.
    Returns transcript lines sorted by time."""
    asr = asr or load_accurate() or load_asr()
    rows = []
    for speaker, path in tracks.items():
        if not path or not Path(path).exists():
            continue
        audio = read_wav(path)
        progress(f"Re-transcribing {speaker} ({fmt_ts(len(audio) / SAMPLE_RATE)} of audio)…")
        if isinstance(asr, UltraASR):
            words, segs = asr.run_long(audio)
            if diar is not None and speaker == diar_track and words:
                progress(f"Detecting speakers ({speaker})…")
                diar.run_file(audio)
                rows += _speaker_rows(diar, words, label or (lambda i: f"{speaker} {i}"), speaker)
                continue
            if voice is not None and speaker == "Me" and words:
                progress("Checking your voice profile…")
                groups = []                       # [t0_ms, t1_ms, [words]] split at pauses
                for t0, t1, txt in words:
                    if not groups or t0 - groups[-1][1] > 1500 or len(groups[-1][2]) > 60:
                        groups.append([t0, t1, []])
                    groups[-1][1] = t1
                    groups[-1][2].append(txt)
                segs = [(a / 1000, " ".join(ws).strip()) for a, b, ws in groups
                        if not voice.is_other(audio[a * SAMPLE_RATE // 1000:b * SAMPLE_RATE // 1000])]
        else:  # ONNX fallback: fixed 20 s windows
            segs, step = [], 20 * SAMPLE_RATE
            for i in range(0, len(audio), step):
                txt = asr.recognize(audio[i:i + step], sample_rate=SAMPLE_RATE)
                txt = (txt if isinstance(txt, str) else getattr(txt, "text", str(txt))).strip()
                if txt:
                    segs.append((i / SAMPLE_RATE, txt))
        rows += [(t, speaker, txt) for t, txt in segs]
    rows.sort(key=lambda r: r[0])
    return [f"[{fmt_ts(t)}] {spk}: {txt}" for t, spk, txt in rows]


def _ts_sec(ts):
    return sum(int(v) * 60 ** i for i, v in enumerate(reversed(ts.split(":"))))


def merge_paragraphs(lines):
    """'[ts] Speaker: text' lines: the same speaker back-to-back becomes one paragraph."""
    out, last = [], None
    for line in lines:
        m = re.match(r"\[([\d:]+)\] (.*?): (.*)$", line)
        if not m or "⚑" in line[:14]:
            out.append(line); last = None
            continue
        ts, spk, txt = m.groups()
        sec = _ts_sec(ts)
        if last and last[0] == spk and sec - last[1] <= PARA_GAP_SEC and len(out[-1]) + len(txt) < PARA_MAX_CHARS:
            out[-1] += " " + txt
        else:
            out.append(line)
        last = (spk, sec)
    return out


def _speaker_rows(diar, words, label, fallback):
    """Full-recording words [(t0_ms, t1_ms, text)] -> lines, a new line at every voice change or longer pause.
    Without a Diarizer: split at pauses only."""
    rows, cur, prev_spk, last_end = [], None, None, -1e9
    for t0, t1, text in words:
        spk = (diar.speaker_at(t0, max(t1, t0 + 40)) or prev_spk) if diar is not None else None
        if cur is None or spk != prev_spk or t0 - last_end > 1500 or len(cur[2]) > 60:
            cur = [t0 / 1000, spk, []]
            rows.append(cur)
        cur[2].append(text)
        prev_spk, last_end = spk, t1
    return [(t, label(spk) if spk else fallback, " ".join(ws).strip()) for t, spk, ws in rows if ws]


def find_tracks(any_track):
    """Given one of the saved WAVs, return {"Me": path, "Them": path} for that meeting."""
    p = Path(any_track)
    stem = re.sub(r"_audio_(me|them)$", "", p.stem, flags=re.I)
    return {spk: p.with_name(f"{stem}_audio_{spk.lower()}.wav") for spk in ("Me", "Them")}, stem


def _pick(devices, name_part, default, kind):
    if not name_part:
        return default
    for d in devices:
        if name_part.lower() in d.name.lower():
            return d
    print(f"[audio] no {kind} matching '{name_part}', using default: {default.name}")
    return default


def to_recycle_bin(paths):
    """Move files to the Windows Recycle Bin (restorable). Returns the paths that could not be moved."""
    paths = [str(Path(p).resolve()) for p in paths if Path(p).exists()]
    if not paths:
        return []
    if sys.platform == "win32":
        from ctypes import wintypes

        class SHFILEOPSTRUCTW(ctypes.Structure):
            _fields_ = [("hwnd", wintypes.HWND), ("wFunc", ctypes.c_uint), ("pFrom", wintypes.LPCWSTR),
                        ("pTo", wintypes.LPCWSTR), ("fFlags", ctypes.c_ushort),
                        ("fAnyOperationsAborted", wintypes.BOOL), ("hNameMappings", ctypes.c_void_p),
                        ("lpszProgressTitle", wintypes.LPCWSTR)]
        # FO_DELETE + FOF_ALLOWUNDO | FOF_NOCONFIRMATION | FOF_SILENT | FOF_NOERRORUI
        op = SHFILEOPSTRUCTW(None, 3, "\0".join(paths) + "\0\0", None, 0x40 | 0x10 | 0x4 | 0x400, False, None, None)
        ctypes.windll.shell32.SHFileOperationW(ctypes.byref(op))
    return [p for p in paths if Path(p).exists()]


def device_names():
    """(microphones, speakers, default mic, default speaker) - names only, for the device menu."""
    _com_init()
    import soundcard as sc
    return ([m.name for m in sc.all_microphones()], [x.name for x in sc.all_speakers()],
            sc.default_microphone().name, sc.default_speaker().name)


def list_devices():
    _com_init()
    import soundcard as sc
    print("Speakers (use with --speaker):")
    for s in sc.all_speakers():
        print("   ", s.name)
    print("Microphones (use with --mic):")
    for m in sc.all_microphones():
        print("   ", m.name)


def start_audio(transcriber, stop_event, t0, mic_only=False, mic_name=None, speaker_name=None,
                on_activity=None, writers=None):
    writers = writers or {}
    _com_init()
    import soundcard as sc

    threads = []
    mic = _pick(sc.all_microphones(), mic_name, sc.default_microphone(), "microphone")
    print(f"[audio] mic: {mic.name}")
    threads.append(threading.Thread(
        target=record_loop,
        args=(lambda: mic.recorder(samplerate=SAMPLE_RATE, channels=1, blocksize=BLOCK),
              "Me", transcriber, stop_event, t0, on_activity, writers.get("Me")),
        daemon=True))

    if not mic_only:
        threads.append(_loopback_thread(transcriber, stop_event, t0, speaker_name, on_activity, writers.get("Them")))
    for t in threads:
        t.start()
    return threads


def _loopback_thread(transcriber, stop_event, t0, speaker_name, on_activity, writer):
    """What the speakers/headset play (Teams, Zoom...) = "Them"."""
    _com_init()
    import soundcard as sc
    spk = _pick(sc.all_speakers(), speaker_name, sc.default_speaker(), "speaker")
    loop = sc.get_microphone(id=str(spk.name), include_loopback=True)
    print(f"[audio] system audio (loopback): {spk.name}")
    return threading.Thread(
        target=record_loop,
        args=(lambda: loop.recorder(samplerate=SAMPLE_RATE, blocksize=BLOCK),
              "Them", transcriber, stop_event, t0, on_activity, writer),
        daemon=True)


# ----------------------------------------------------------------------------- UI helpers
class Tooltip:
    """Small dark hint that appears after hovering ~0.5 s."""

    def __init__(self, widgets, text):
        self.text, self.tip, self.job = text, None, None
        self.widget = widgets[0]
        for w in widgets:
            w.bind("<Enter>", self._schedule, add="+")
            w.bind("<Leave>", self._hide, add="+")
            w.bind("<ButtonPress>", self._hide, add="+")

    def _schedule(self, _=None):
        self._hide()
        self.job = self.widget.after(500, self._show)

    def _show(self):
        T, w = THEME, self.widget
        self.tip = tk.Toplevel(w)
        self.tip.overrideredirect(True)
        self.tip.attributes("-topmost", True)
        tk.Label(self.tip, text=self.text, bg="#111111", fg=T["text"], font=(FONT, 8), padx=8, pady=4,
                 highlightthickness=1, highlightbackground=T["border"], justify="left").pack()
        self.tip.update_idletasks()
        x = w.winfo_rootx() + w.winfo_width() // 2 - self.tip.winfo_width() // 2
        y = w.winfo_rooty() - self.tip.winfo_height() - 6
        if y < 0:
            y = w.winfo_rooty() + w.winfo_height() + 6
        self.tip.geometry(f"+{max(0, x)}+{y}")

    def _hide(self, _=None):
        if self.job:
            self.widget.after_cancel(self.job); self.job = None
        if self.tip:
            self.tip.destroy(); self.tip = None


def _png_bytes(rgba):
    """Minimal PNG encoder (RGBA uint8 array) so the logo needs no extra library."""
    h, w, _ = rgba.shape
    raw = b"".join(b"\x00" + rgba[y].tobytes() for y in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def set_window_icon(root):
    """Give the real Windows window our logo (taskbar, Alt-Tab). Tk's iconphoto doesn't reach the
    taskbar for frameless windows, so Windows would show the Python icon instead."""
    if sys.platform != "win32":
        return
    try:
        import ctypes, struct
        ico = APP_DATA / "logo.ico"
        if not ico.exists():
            sizes = [256, 64, 48, 32, 16]
            pngs = [make_logo(n) for n in sizes]
            off = 6 + 16 * len(sizes)
            head, data = struct.pack("<HHH", 0, 1, len(sizes)), b""
            for n, png in zip(sizes, pngs):
                head += struct.pack("<BBBBHHII", n % 256, n % 256, 0, 0, 1, 32, len(png), off + len(data))
                data += png
            ico.parent.mkdir(parents=True, exist_ok=True)
            ico.write_bytes(head + data)
        u = ctypes.windll.user32
        u.LoadImageW.restype = ctypes.c_void_p
        u.SendMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p]
        root.update_idletasks()
        hwnd = u.GetParent(root.winfo_id()) or root.winfo_id()
        for kind, metric in ((1, 11), (0, 49)):          # ICON_BIG / SM_CXICON, ICON_SMALL / SM_CXSMICON
            n = u.GetSystemMetrics(metric)
            h = u.LoadImageW(None, str(ico), 1, n, n, 0x10)  # IMAGE_ICON, LR_LOADFROMFILE
            if h:
                u.SendMessageW(hwnd, 0x80, kind, h)          # WM_SETICON
        set_taskbar_identity(hwnd, ico)
    except Exception as e:
        print(f"[ui] window icon skipped: {e}")


def _propstore_set(hwnd, values, read_back=False):
    """Set System.AppUserModel.* properties on a window (IPropertyStore via plain ctypes)."""
    import ctypes, uuid
    from ctypes import byref, c_void_p, c_ushort, c_ulong, c_ubyte, c_wchar_p, POINTER, Structure, WINFUNCTYPE

    class GUID(Structure):
        _fields_ = [("d1", c_ulong), ("d2", c_ushort), ("d3", c_ushort), ("d4", c_ubyte * 8)]

    class PROPERTYKEY(Structure):
        _fields_ = [("fmtid", GUID), ("pid", c_ulong)]

    class PROPVARIANT(Structure):
        _fields_ = [("vt", c_ushort), ("r1", c_ushort), ("r2", c_ushort), ("r3", c_ushort),
                    ("val", c_wchar_p), ("pad", c_void_p)]

    def guid(text):
        return GUID.from_buffer_copy(uuid.UUID(text).bytes_le)

    fmt = guid("9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3")          # PKEY_AppUserModel_*
    store = c_void_p()
    hr = ctypes.windll.shell32.SHGetPropertyStoreForWindow(
        c_void_p(hwnd), byref(guid("886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99")), byref(store))
    if hr != 0 or not store:
        raise OSError(f"SHGetPropertyStoreForWindow failed ({hr:#x})")
    vt = ctypes.cast(store, POINTER(POINTER(c_void_p)))[0]
    HR = ctypes.c_long
    get_value = WINFUNCTYPE(HR, c_void_p, POINTER(PROPERTYKEY), POINTER(PROPVARIANT))(vt[5])
    set_value = WINFUNCTYPE(HR, c_void_p, POINTER(PROPERTYKEY), POINTER(PROPVARIANT))(vt[6])
    commit = WINFUNCTYPE(HR, c_void_p)(vt[7])
    release = WINFUNCTYPE(c_ulong, c_void_p)(vt[2])
    out = {}
    try:
        for pid, text in values.items():
            pv = PROPVARIANT(vt=31, val=text)                     # VT_LPWSTR
            hr = set_value(store, byref(PROPERTYKEY(fmt, pid)), byref(pv))
            if hr != 0:
                raise OSError(f"SetValue({pid}) failed ({hr & 0xFFFFFFFF:#x})")
        commit(store)
        if read_back:
            for pid in values:
                pv = PROPVARIANT()
                get_value(store, byref(PROPERTYKEY(fmt, pid)), byref(pv))
                out[pid] = pv.val if pv.vt == 31 else None
    finally:
        release(store)
    return out


def set_taskbar_identity(hwnd, ico):
    """When you pin the window, Windows pins what these say (our name, logo and start command)
    instead of pythonw.exe with the Python icon."""
    if FROZEN:
        cmd, icon = f'"{sys.executable}"', f"{sys.executable},0"
    else:
        exe = Path(sys.executable)
        exe = exe.with_name("pythonw.exe") if exe.with_name("pythonw.exe").exists() else exe
        cmd, icon = f'"{exe}" "{Path(__file__).resolve()}"', f"{ico},0"
    try:
        _propstore_set(hwnd, {5: "MeetingCopilot.App",            # AppUserModel.ID (same as the process)
                              2: cmd,                              # RelaunchCommand
                              3: icon,                             # RelaunchIconResource
                              4: APP_NAME})                        # RelaunchDisplayNameResource
    except Exception as e:
        print(f"[ui] taskbar pin info skipped: {e}")


def make_logo(size):
    """The ✦ mark on a rounded graphite tile, as a PNG (anti-aliased by 4x supersampling)."""
    ss = 4
    n = size * ss
    c = (np.arange(n) + 0.5) / n * 2 - 1
    x, y = np.meshgrid(c, c)
    r = 0.42                                                   # tile corner radius
    q = np.maximum(np.abs(x) - (1 - r), 0) ** 2 + np.maximum(np.abs(y) - (1 - r), 0) ** 2
    tile = q <= r * r
    k = 0.66                                                   # star size
    star = np.sqrt(np.abs(x) / k) + np.sqrt(np.abs(y) / k) <= 1.0
    def down(m):
        return m.reshape(size, ss, size, ss).mean(axis=(1, 3))
    a_tile, a_star = down(tile.astype(float)), down((star & tile).astype(float))
    bg, fg = np.array([0x25, 0x25, 0x25]), np.array([0xEC, 0xEC, 0xEC])
    rgb = bg * (1 - a_star[..., None]) + fg * a_star[..., None]
    rgba = np.dstack([rgb, a_tile * 255]).round().astype(np.uint8)
    return _png_bytes(rgba)


def make_mic_icon(size, color="#9b9b9b", muted=False):
    """Microphone glyph (struck through when muted), PNG with transparent background."""
    ss = 4
    n = size * ss
    c = (np.arange(n) + 0.5) / n * 2 - 1
    x, y = np.meshgrid(c, c)
    dy = np.maximum(np.abs(y + 0.28) - 0.26, 0)
    shape = x ** 2 + dy ** 2 <= 0.2 ** 2                                   # capsule
    r = np.sqrt(x ** 2 + (y + 0.12) ** 2)
    shape |= (np.abs(r - 0.4) <= 0.045) & (y > -0.12)                      # holder arc
    shape |= (np.abs(x) <= 0.045) & (y > 0.27) & (y < 0.62)                # stem
    shape |= (np.abs(x) <= 0.24) & (np.abs(y - 0.62) <= 0.045)             # base
    if muted:
        d = np.abs(x - y) / np.sqrt(2)
        shape &= d > 0.11                                                  # gap around the slash
        shape |= (d <= 0.05) & (np.abs(x) <= 0.66)
    a = shape.astype(float).reshape(size, ss, size, ss).mean(axis=(1, 3))
    rgb = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)
    rgba = np.dstack([np.broadcast_to(rgb, (size, size, 3)), a * 255]).round().astype(np.uint8)
    return _png_bytes(rgba)


class Pill(tk.Label):
    """Flat, hoverable text button (Tk buttons can't be styled on Windows)."""

    def __init__(self, master, text, command, bg=None, fg=None, hover=None, font_size=9, bold=False,
                 padx=10, pady=4, tip=None):
        T = THEME
        self._bg, self._hover = bg or T["btn"], hover or T["btn_hover"]
        super().__init__(master, text=text, bg=self._bg, fg=fg or T["text"], cursor="hand2",
                         font=(FONT, font_size, "bold" if bold else "normal"), padx=padx, pady=pady)
        self.bind("<Enter>", lambda e: self.config(bg=self._hover))
        self.bind("<Leave>", lambda e: self.config(bg=self._bg))
        self.bind("<Button-1>", lambda e: command())
        if tip:
            Tooltip([self], tip)


class Dropdown(tk.Frame):
    """Themed dropdown bound to a StringVar that holds the chosen key; shows the label, click opens a menu."""

    def __init__(self, master, var, options, command=None, placeholder="Choose…", scale=1.0, bg=None):
        T = THEME
        super().__init__(master, bg=T["border"], cursor="hand2")
        self.var, self.command, self.placeholder = var, command, placeholder
        self.inner = tk.Frame(self, bg=T["field"]); self.inner.pack(fill="both", expand=True, padx=1, pady=1)
        self.lbl = tk.Label(self.inner, bg=T["field"], fg=T["text"], font=(FONT, 9), anchor="w",
                            padx=int(10 * scale), pady=int(6 * scale))
        self.lbl.pack(side="left", fill="x", expand=True)
        self.arrow = tk.Label(self.inner, text="▾", bg=T["field"], fg=T["muted"], font=(FONT, 10), padx=int(10 * scale))
        self.arrow.pack(side="right")
        self.menu = tk.Menu(self, tearoff=0, bg=T["field"], fg=T["text"], activebackground=T["field_hover"],
                            activeforeground=T["text"], font=(FONT, 9), bd=0)
        for w in (self.inner, self.lbl, self.arrow):
            w.bind("<Button-1>", self._open)
            w.bind("<Enter>", lambda e: self._paint(T["field_hover"]))
            w.bind("<Leave>", lambda e: self._paint(T["field"]))
        self.set_options(options)
        var.trace_add("write", lambda *a: self._show())

    def _paint(self, c):
        for w in (self.inner, self.lbl, self.arrow):
            w.config(bg=c)

    def set_options(self, options):
        self.options = list(options)
        self.menu.delete(0, "end")
        for key, label in self.options:
            self.menu.add_command(label="  " + label + "  ", command=lambda k=key: self._pick(k))
        self._show()

    def _pick(self, key):
        self.var.set(key)
        if self.command:
            self.command()

    def _show(self):
        label = dict(self.options).get(self.var.get())
        self.lbl.config(text=label or self.placeholder, fg=THEME["text"] if label else THEME["faint"])

    def _open(self, e=None):
        self.menu.tk_popup(self.winfo_rootx(), self.winfo_rooty() + self.winfo_height())


NOTES_HELP = ("These instructions tell the AI how to write the meeting notes: language, sections, length, tone, "
              "names of your team. The transcript is added automatically. Keep the first output line "
              "<!-- filename: Topic --> if you want the file name to follow the topic.")


def notes_custom() -> bool:
    return (APP_DATA / "notes_prompt.md").exists()


def notes_editor(root, scale=1.0, on_done=None):
    """Window to edit the meeting-notes instructions (saved as notes_prompt.md; 'Reset' goes back to the default)."""
    T, S = THEME, (lambda v: int(v * scale))
    top = tk.Toplevel(root)
    top.title("Meeting notes instructions")
    top.configure(bg=T["bg"])
    top.geometry(f"{S(620)}x{S(560)}")
    top.transient(root)
    set_window_icon(top)
    tk.Label(top, text="How should notes be written?", bg=T["bg"], fg=T["text"], font=(FONT, 13),
             anchor="w").pack(fill="x", padx=S(18), pady=(S(16), S(4)))
    tk.Label(top, text=NOTES_HELP, bg=T["bg"], fg=T["muted"], font=(FONT, 9), anchor="w", justify="left",
             wraplength=S(580)).pack(fill="x", padx=S(18))
    row = tk.Frame(top, bg=T["bg"]); row.pack(side="bottom", fill="x", padx=S(18), pady=S(14))
    box = tk.Frame(top, bg=T["border"]); box.pack(fill="both", expand=True, padx=S(18), pady=(S(10), 0))
    txt = tk.Text(box, bg=T["field"], fg=T["text"], insertbackground=T["text"], font=("Consolas", 9), wrap="word",
                  bd=0, padx=S(10), pady=S(8), undo=True)
    sb = tk.Scrollbar(box, command=txt.yview); txt.config(yscrollcommand=sb.set)
    sb.pack(side="right", fill="y"); txt.pack(fill="both", expand=True, padx=1, pady=1)
    txt.insert("1.0", _local_text("notes_prompt.md") or SUMMARY_SYSTEM)
    state = tk.Label(row, bg=T["bg"], fg=T["faint"], font=(FONT, 8),
                     text="Custom instructions" if notes_custom() else "Default instructions")
    state.pack(side="left")

    def done():
        top.destroy()
        if on_done:
            on_done()

    def save():
        text = txt.get("1.0", "end").strip()
        APP_DATA.mkdir(parents=True, exist_ok=True)
        if not text or text == SUMMARY_SYSTEM.strip():
            (APP_DATA / "notes_prompt.md").unlink(missing_ok=True)
        else:
            (APP_DATA / "notes_prompt.md").write_text(text + "\n", encoding="utf-8")
        done()

    def reset():
        txt.delete("1.0", "end"); txt.insert("1.0", SUMMARY_SYSTEM)
        state.config(text="Default instructions (save to apply)")
    Pill(row, "Save", save, bg=T["text"], fg=T["bg"], hover="#ffffff", bold=True, padx=16, pady=6).pack(side="right")
    Pill(row, "Cancel", done, padx=14, pady=6).pack(side="right", padx=(0, S(8)))
    Pill(row, "Reset to default", reset, fg=T["muted"], padx=10, pady=6).pack(side="right", padx=(0, S(8)))
    top.protocol("WM_DELETE_WINDOW", done)
    top.focus_force()
    return top


class IconBtn(tk.Frame):
    """Square outlined button like the Plaud toolbar."""

    def __init__(self, master, icon, command, size, fg=None, font_size=13, tip=None):
        T = THEME
        super().__init__(master, bg=T["btn"], width=size, height=int(size * 0.9), cursor="hand2",
                         highlightthickness=1, highlightbackground=T["border"])
        self.pack_propagate(False)
        self.lbl = tk.Label(self, text=icon, bg=T["btn"], fg=fg or T["muted"], font=(FONT, font_size))
        self.lbl.pack(expand=True)
        for w in (self, self.lbl):
            w.bind("<Enter>", lambda e: self._bg(T["btn_hover"]))
            w.bind("<Leave>", lambda e: self._bg(T["btn"]))
            w.bind("<Button-1>", lambda e: command())
        if tip:
            Tooltip([self, self.lbl], tip)

    def _bg(self, c):
        self.config(bg=c); self.lbl.config(bg=c)


WAVE = ["ılıllı", "lıllıl", "ıllılı", "llıılı"]


# ----------------------------------------------------------------------------- app
class App:
    def __init__(self, root, context_folder, out_dir, title, mic_only, mic_name=None, speaker_name=None,
                 diarize=False, armed=False, background=False):
        """armed=True: open ready-to-go (models load in the background) and record when ◉ is pressed.
        background=True: start minimized (start with Windows) and wait for a meeting."""
        # transcript only: no AI service is ever contacted
        self.ai = None if TRANSCRIPT_ONLY else AI(ai_provider())
        self.context_text = ""
        self.context_files: list = []
        self.context_name = ""
        self.out_dir = Path(out_dir)
        self.title = title
        self.mic_only = mic_only
        self.lines: list = []                # (t_start, "[mm:ss] Speaker: text") - finals only
        self.lock = threading.Lock()
        self.ui_q: queue.Queue = queue.Queue()
        self.stop_event = threading.Event()
        self.t0 = None                       # set when recording starts
        self.armed = armed
        self.devices = None                  # filled in the background (device menu)
        self.loaded = threading.Event()
        self._discarded = False
        self.paused_at = None
        self.paused_total = 0.0
        self.started = dt.datetime.now()
        self.live: dict = {}                 # speaker -> (seg_id, text) currently being spoken
        self.speaking: set = set()
        self.wave_i = 0
        self.ui_cfg = load_ui_settings()
        self.mic_name = mic_name or self.ui_cfg.get("mic_name")          # None = Windows default
        self.speaker_name = speaker_name or self.ui_cfg.get("speaker_name")
        self._save_job = None
        self.alpha_i = self.ui_cfg.get("alpha_i", 1) if 0 <= self.ui_cfg.get("alpha_i", 1) < len(ALPHA_STEPS) else 1
        self.collapsed = False
        self.transcriber = None
        self.closable = False
        self.pinned = True
        self.subdirs = output_subdirs()
        self.dirs = {k: self.out_dir / v for k, v in self.subdirs.items()}
        self.writers = {}
        self.audio_threads = []
        # speaker detection: the room mic (in person) or the meeting audio (online) is split into voices
        self.diarize = diarize
        self.diar = None
        self.voice = None                    # VoiceProfile: filters other people near your mic (online)
        self.bg_count = 0
        self._set_mode(mic_only)
        self.dfinals: list = []              # transcribed segments of that track, kept for re-labelling
        self.pending: list = []              # (deadline, record) waiting for the detector to catch up
        self.names: dict = {}                # "Speaker 2" -> "Max Mustermann" (click a label to rename)
        self._tags: set = set()
        self._last_label = None
        self._last_end = -1e9
        self._relabeled = False
        self._para = None                    # (speaker, t, chars) of the paragraph at the bottom

        T = THEME
        self.root = root
        root.title("Meeting Copilot")
        root.configure(bg=T["bg"])
        root.overrideredirect(True)          # frameless overlay
        self.scale = max(1.0, root.winfo_fpixels("1i") / 96)   # high-DPI screens
        S = lambda v: int(v * self.scale)
        self.min_w, self.min_h = S(320), S(230)
        geo = self.ui_cfg.get("geometry")
        m = re.fullmatch(r"(\d+)x(\d+)\+?(-?\d+)\+?(-?\d+)", geo or "")
        if m:
            w, h, x, y = map(int, m.groups())       # "+-1162" = monitor left of the main one
            vx, vy, vw, vh = 0, 0, root.winfo_screenwidth(), root.winfo_screenheight()
            if sys.platform == "win32":             # whole desktop across all monitors
                try:
                    gm = ctypes.windll.user32.GetSystemMetrics
                    vx, vy, vw, vh = gm(76), gm(77), gm(78), gm(79)
                except Exception:
                    pass
            if vx - w // 2 < x < vx + vw - 80 and vy <= y < vy + vh - 80:   # still on a screen
                root.geometry(f"{w}x{h}+{x}+{y}")
                root.geometry(geo)
            else:
                root.geometry(f"{w}x{h}+40+40")
        else:
            root.geometry(f"{S(480)}x{S(660)}+40+40")
        root.attributes("-topmost", True)
        root.attributes("-alpha", ALPHA_STEPS[self.alpha_i])
        self._icons = [tk.PhotoImage(data=make_logo(n)) for n in (256, 64, 48, 32, 16)]
        root.iconphoto(True, *self._icons)

        shell = tk.Frame(root, bg=T["bg"])
        shell.pack(fill="both", expand=True)
        self.shell = shell

        # --- header: logo · status ......... ••• ⤡ ✕   (drag anywhere on it)
        hdr = tk.Frame(shell, bg=T["bg"])
        hdr.pack(fill="x", padx=S(16), pady=(S(12), S(10)))
        self._hdr_logo = tk.PhotoImage(data=make_logo(S(26)))
        logo = tk.Label(hdr, image=self._hdr_logo, bg=T["bg"])
        logo.pack(side="left")
        self.status = tk.Label(hdr, text="Loading speech model…", bg=T["bg"], fg=T["faint"], font=(FONT, 8))
        self.status.pack(side="left", padx=(S(10), 0))
        Pill(hdr, "✕", lambda: self.finish(), bg=T["bg"], fg=T["muted"], font_size=10, padx=6, pady=0,
             tip="End meeting (then close)").pack(side="right")
        Pill(hdr, "⤡", self.toggle_collapse, bg=T["bg"], fg=T["muted"], font_size=11, padx=6, pady=0,
             tip="Collapse / expand  (Esc)").pack(side="right")
        tk.Frame(hdr, bg=T["border"], width=1, height=S(18)).pack(side="right", padx=S(6))
        self.more = Pill(hdr, "•••", self._menu, bg=T["bg"], fg=T["muted"], font_size=9, padx=6, pady=0,
                         tip="More: opacity, always on top, re-transcribe…")
        self.more.pack(side="right")
        for w in (hdr, logo, self.status):
            w.bind("<ButtonPress-1>", self._drag_start)
            w.bind("<B1-Motion>", self._drag_move)
        tk.Frame(shell, bg=T["divider"], height=1).pack(fill="x")

        # --- bottom toolbar (packed before body so it always stays visible)
        bar = tk.Frame(shell, bg=T["bg"])
        bar.pack(side="bottom", fill="x", padx=S(16), pady=(S(8), S(16)))
        self.bar = bar
        sz = S(54)
        self.pause_btn = IconBtn(bar, "❙❙", self.toggle_pause, sz, font_size=11, tip="Pause / resume recording")
        self.pause_btn.pack(side="left")
        self.stop_btn = IconBtn(bar, "◉", self._rec_pressed, sz, fg=T["danger"], font_size=15,
                                tip="Start recording  ·  while recording: end meeting, save"
                                + (" and copy the transcript" if TRANSCRIPT_ONLY else ", write notes"))
        self.stop_btn.pack(side="left", padx=(S(8), 0))
        self.rec_dot = self.stop_btn.lbl
        self.mic_btn = IconBtn(bar, "", self.toggle_mute, sz,
                               tip="Mute / unmute my microphone (meeting audio keeps recording)")
        self.mic_btn.pack(side="left", padx=(S(8), 0))
        self._mic_icons = {m: tk.PhotoImage(data=make_mic_icon(S(22), T["danger"] if m else T["muted"], m))
                           for m in (False, True)}
        self.mic_btn.lbl.config(image=self._mic_icons[False])
        MIC_MUTED.clear()
        copy_btn = IconBtn(bar, "⧉", self.copy_transcript, sz, font_size=13, tip="Copy transcript to clipboard")
        copy_btn.pack(side="right")
        flag_btn = IconBtn(bar, "⚑", self.flag, sz, font_size=14, tip="Flag this moment as important")
        flag_btn.pack(side="right", padx=(0, S(8)))
        self.ctx_btn = IconBtn(bar, "＋", self.load_context_folder, sz, font_size=13,
                               tip="Add a project folder as context (any time, also mid-meeting)")
        if TRANSCRIPT_ONLY:
            self.bar_btns = [self.pause_btn, self.stop_btn, self.mic_btn, copy_btn, flag_btn]
        else:
            self.ctx_btn.pack(side="right", padx=(0, S(8)))
            self.bar_btns = [self.pause_btn, self.stop_btn, self.mic_btn, copy_btn, flag_btn, self.ctx_btn]
        mid = tk.Frame(bar, bg=T["bg"])
        mid.pack(expand=True)
        self.wave = tk.Label(mid, text=WAVE[0], bg=T["bg"], fg=T["faint"], font=(FONT, 12))
        self.wave.pack(side="left")
        self.timer = tk.Label(mid, text="00:00", bg=T["bg"], fg=T["muted"], font=(FONT, 12))
        self.timer.pack(side="left", padx=(S(8), 0))
        Tooltip([self.wave, self.timer], "Meeting time · waveform moves while someone talks")

        self.body = tk.Frame(shell, bg=T["bg"])
        self.body.pack(fill="both", expand=True, padx=S(16))

        # draggable split between transcript (top) and Claude (bottom)
        self.split = tk.PanedWindow(self.body, orient="vertical", bg=T["divider"], bd=0, sashwidth=S(7),
                                    sashrelief="flat", sashpad=0, opaqueresize=True, sashcursor="sb_v_double_arrow")
        self.split.pack(fill="both", expand=True)
        top = tk.Frame(self.split, bg=T["bg"])
        bottom = tk.Frame(self.split, bg=T["bg"])
        self.split.add(top, minsize=S(50), stretch="always")
        if not TRANSCRIPT_ONLY:                     # local edition: no Claude area, the transcript gets the whole window
            self.split.add(bottom, minsize=S(105), stretch="always")
            ratio = self.ui_cfg.get("split", 0.55)
            root.after(200, lambda: self.split.sash_place(0, 0, int(self.split.winfo_height() * ratio)))
        self.split.bind("<ButtonRelease-1>", lambda e: self._save_ui())

        # --- title + transcript
        trow = tk.Frame(top, bg=T["bg"])
        trow.pack(fill="x", pady=(S(14), S(6)))
        self.trow = trow
        self.tx_title = tk.Label(trow, text="Live transcript", bg=T["bg"], fg=T["title"], font=(FONT, 15))
        self.tx_title.pack(side="left")
        self.act = {}
        for spk in ("Them", "Me"):
            l = tk.Label(trow, text=f"● {spk}", bg=T["bg"], fg=T["faint"], font=(FONT, 8))
            l.pack(side="right", padx=(S(8), 0))
            self.act[spk] = (l, T["me"] if spk == "Me" else T["them"])
        self.mode_pill = Pill(trow, "", self._toggle_mode, fg=T["text"], font_size=8, padx=8, pady=2,
                              tip="Online = your mic + what Teams/Zoom plays.  In person = room microphone only "
                                  "(no meeting audio!). During a meeting you can still switch to Online.")
        self.mode_pill.pack(side="right", padx=(0, S(8)))
        self._show_mode()

        self.tx = tk.Text(top, wrap="word", height=6, bg=T["bg"], fg=T["text"], bd=0, highlightthickness=0,
                          font=(FONT, 10), padx=0, pady=6, spacing1=2, spacing3=7,
                          insertbackground=T["text"], selectbackground=T["border"], cursor="arrow")
        self.tx.pack(fill="both", expand=True)
        self.tx.tag_config("time", foreground=T["faint"], font=(FONT, 8))
        self.tx.tag_config("Me", foreground=T["me"], font=(FONT, 9, "bold"))
        self.tx.tag_config("Them", foreground=T["them"], font=(FONT, 9, "bold"))
        self.tx.tag_config("final", foreground=T["text"])
        self.tx.tag_config("live", foreground=T["live"], font=(FONT, 10, "italic"))
        self.tx.tag_config("flag", foreground=T["flag"], font=(FONT, 9, "bold"))
        self.tx.tag_config("hint", foreground=T["muted"], font=(FONT, 10))
        self.tx.tag_config("bglabel", foreground=T["faint"], font=(FONT, 8, "italic"))
        self.tx.tag_config("bg", foreground=T["faint"], font=(FONT, 9, "italic"), overstrike=False)
        self.tx.insert("end", ("◉  Press the red button to start recording.\n"
                               "＋  Add a project folder as context any time, also later.\n"
                               "Online / In person: switch above.\n") if self.armed else
                       "✎  Listening — text appears here as people talk\n", "hint")
        self.tx.mark_set("live", "end-1c")
        self.tx.mark_gravity("live", "left")
        self.tx.bind("<Key>", lambda e: "break" if e.keysym not in ("c", "C", "a", "A") else None)
        self._has_hint = True
        self._compact = None
        root.bind("<Configure>", self._on_root_resize, add="+")

        # --- ask
        af = tk.Frame(bottom, bg=T["btn"], highlightthickness=1, highlightbackground=T["border"],
                      highlightcolor=T["muted"])
        af.pack(fill="x", pady=(S(12), 0))
        self.entry = tk.Entry(af, bg=T["btn"], fg=T["text"], bd=0, font=(FONT, 10),
                              insertbackground=T["text"], highlightthickness=0)
        self.entry.pack(side="left", fill="x", expand=True, padx=(S(12), S(6)), ipady=S(7))
        self.entry.bind("<Return>", lambda e: self.ask(self.entry.get()))
        self.entry.bind("<Button-1>", lambda e: (self.root.focus_force(), self.entry.focus_set()))
        self._placeholder = "Ask Claude about this meeting…"
        self._set_placeholder()
        self.entry.bind("<FocusIn>", self._clear_placeholder)
        self.entry.bind("<FocusOut>", lambda e: self._set_placeholder())
        Pill(af, "↑", lambda: self.ask(self.entry.get()), bg=T["text"], fg=T["bg"], hover="#ffffff",
             font_size=10, bold=True, padx=9, pady=1, tip="Ask (Enter)").pack(side="right", padx=S(7), pady=S(6))

        chips = tk.Frame(bottom, bg=T["bg"])
        chips.pack(fill="x", pady=(S(8), 0))
        for label, q, tip, ctx in [
            ("Recap", "Summarize the CURRENT PART (last minutes) of the conversation in 3 short bullets.",
             "3-bullet recap of the last 2-3 minutes (conversation only, fast)", False),
            ("Follow-up", "Suggest exactly 3 short follow-up questions I could ask right now about the topic being "
                          "discussed in the CURRENT PART. They must fit what is being talked about at this moment, "
                          "not topics from earlier that are already closed. Use the earlier part only to avoid asking "
                          "what was already answered. One line each, max 15 words, no preamble, no explanations.",
             "3 short questions about what is being discussed right now (fast)", False),
            ("Inconsistencies", "Does anything said so far contradict or deviate from the project context? Be specific.",
             "Checks what was said against your project folder", True),
        ]:
            Pill(chips, label, lambda q=q, l=label, c=ctx: self.ask(q, header=l, context=c, fast=not c,
                                                                    focus_sec=None if c else 150),
                 fg=T["muted"], font_size=8, padx=9, pady=4, tip=tip).pack(side="left", padx=(0, S(6)))

        # --- answer
        self.ans = tk.Text(bottom, wrap="word", height=2, bg=T["bg"], fg=T["text"], bd=0,
                           highlightthickness=0, font=(FONT, 10), padx=0, pady=10, spacing1=2, spacing3=4,
                           insertbackground=T["text"], selectbackground=T["border"], cursor="arrow")
        self.ans.pack(fill="both", expand=True)
        self.ans.tag_config("q", foreground=T["title"], font=(FONT, 11))
        self.ans.tag_config("b", font=(FONT, 10, "bold"))
        self.ans.tag_config("h", foreground=T["text"], font=(FONT, 11, "bold"), spacing1=8)
        self.ans.tag_config("muted", foreground=T["faint"])
        self.ans.tag_config("err", foreground=T["danger"])
        self.ans.bind("<Key>", lambda e: "break" if e.keysym not in ("c", "C", "a", "A") else None)
        self.ans.insert("end", "Answers from Claude show up here.", "muted")
        self._ans_buf = ""

        # resize: invisible grab corner bottom-right
        # resize: right edge, bottom edge, bottom-right corner (invisible 5-14 px strips)
        for mode, cur, place in (("x", "sb_h_double_arrow", dict(relx=1.0, rely=0.5, anchor="e", width=S(5), relheight=0.8)),
                                 ("y", "sb_v_double_arrow", dict(relx=0.5, rely=1.0, anchor="s", height=S(5), relwidth=0.8)),
                                 ("xy", "size_nw_se", dict(relx=1.0, rely=1.0, anchor="se", width=S(14), height=S(14)))):
            g = tk.Frame(shell, bg=T["bg"], cursor=cur)
            g.place(**place)
            g.bind("<ButtonPress-1>", lambda e, m=mode: self._resize_start(e, m))
            g.bind("<B1-Motion>", self._resize_move)
            g.bind("<ButtonRelease-1>", lambda e: self._save_ui())

        root.bind("<Escape>", lambda e: self.toggle_collapse())
        root.after(100, self._pump)
        root.after(500, self._tick)
        root.after(50, self._win_style)
        threading.Thread(target=self._preload, daemon=True).start()
        if os.environ.get("COPILOT_NO_UPDATE") != "1":
            root.after(4000, self.check_updates)
        self._call_seen = None                            # meeting app we already reminded about
        if os.environ.get("COPILOT_NO_DETECT") != "1":
            root.after(3000, self._watch_meetings)
        if background:
            root.after(300, self._minimize)
        if not self.armed:
            self.start_recording()
        if context_folder and not TRANSCRIPT_ONLY:
            root.after(300, lambda: self._load_context_async(context_folder))

    # --- toolbar actions
    def _menu(self):
        m = tk.Menu(self.root, tearoff=0)
        if self.t0 is not None and not self.stop_event.is_set():
            m.add_command(label="Discard meeting (no notes)…", command=self.confirm_discard,
                          foreground=THEME["danger"], activeforeground=THEME["danger"])
            m.add_separator()
        for i, a in enumerate(ALPHA_STEPS):
            m.add_radiobutton(label=f"Opacity {int(a * 100)}%", command=lambda i=i: self.set_alpha(i),
                              value=i, variable=tk.IntVar(value=self.alpha_i))
        m.add_separator()
        m.add_command(label=("✓ " if self.pinned else "    ") + "Always on top", command=self.toggle_pin)
        if not TRANSCRIPT_ONLY:
            m.add_command(label="Load project folder (context)…", command=self.load_context_folder)
            m.add_command(label="Show loaded context files", command=self.show_context)
            m.add_command(label="Meeting notes instructions…" + ("  (custom)" if notes_custom() else ""),
                          command=lambda: notes_editor(self.root, self.scale))
        m.add_command(label="Copy transcript", command=self.copy_transcript)
        recording = self.t0 is not None and not self.stop_event.is_set()
        if self.devices:
            mics, spks, dmic, dspk = self.devices
            for title, names, default, key in (("Microphone", mics, dmic, "mic_name"),
                                               ("Meeting audio from (speaker / headset)", spks, dspk, "speaker_name")):
                sub = tk.Menu(m, tearoff=0)
                cur = getattr(self, key)
                sub.add_command(label=("✓ " if not cur else "    ") + f"Windows default ({default})",
                                command=lambda k=key: self._set_device(k, None))
                for n in names:
                    sub.add_command(label=("✓ " if cur and cur.lower() in n.lower() else "    ") + n,
                                    command=lambda k=key, n=n: self._set_device(k, n))
                m.add_cascade(label=title + ("  (next meeting)" if recording else ""), menu=sub)
            m.add_separator()
        m.add_command(label="Open meetings folder", command=lambda: os.startfile(self.out_dir))
        m.add_command(label=("✓ " if load_ui_settings().get("diarize", True) else "    ")
                      + "Speaker detection (next meeting)", command=lambda: save_ui_settings(
                          diarize=not load_ui_settings().get("diarize", True)))
        m.add_command(label=("✓ " if load_ui_settings().get("meeting_detect", True) else "    ")
                      + "Remind me when a Teams/Zoom/Webex call starts", command=self.toggle_meeting_detect)
        if sys.platform == "win32":
            m.add_command(label=("✓ " if autostart_enabled() else "    ") + "Start with Windows (minimized)",
                          command=self.toggle_autostart)
        m.add_separator()
        prov = ai_provider()
        m.add_command(label=("AI assistant: off (transcript only) - add a key…" if TRANSCRIPT_ONLY else
                             f"AI assistant: {PROVIDERS.get(prov, {}).get('label', prov)} - change…")
                      + ("  (after meeting)" if recording else ""),
                      command=self.open_setup, state="disabled" if recording else "normal")
        has_profile = VOICE_FILE.exists() and find_voice_model() is not None
        m.add_command(label=("Voice profile: re-record…" if has_profile else "Record voice profile…"),
                      command=self.voice_dialog)
        if has_profile:
            on = load_ui_settings().get("voice_filter", True)
            m.add_command(label=("✓ " if on else "    ") + "Filter background voices on my mic (online)",
                          command=self.toggle_voice_filter)
        sub = tk.Menu(m, tearoff=0)
        cur = speech_mode()
        for key, (name, desc) in SPEECH_MODES.items():
            miss = speech_missing(key)
            sub.add_command(label=("✓ " if key == cur else "    ") + f"{name} - {desc}"
                            + ("  (downloads first)" if miss else ""),
                            command=lambda k=key: self.set_speech_mode(k))
        m.add_cascade(label="Speech model" + ("  (next meeting)" if recording else ""), menu=sub)
        if not TRANSCRIPT_ONLY and prov in AI_MODELS:
            sub = tk.Menu(m, tearoff=0)
            curm = load_ui_settings().get(f"{prov}_model") or next(iter(AI_MODELS[prov]))
            for key, (label, _, _) in AI_MODELS[prov].items():
                sub.add_command(label=("✓ " if key == curm else "    ") + label,
                                command=lambda k=key: (save_ui_settings(**{f"{prov}_model": k}),
                                                       self.status.config(text=f"AI model: {AI_MODELS[prov][k][0]}")))
            m.add_cascade(label="AI model", menu=sub)
        m.add_separator()
        m.add_command(label="Re-transcribe from saved audio" + ("" if self.closable else "  (after meeting ends)"),
                      command=self.retranscribe, state="normal" if self.closable else "disabled")
        upd = getattr(self, "update_info", None)
        m.add_command(label=(f"Install update {upd['tag']}…" if upd else f"Check for updates (version {APP_VERSION})")
                      + ("  (after meeting)" if upd and recording else ""),
                      command=(self.offer_update if upd else lambda: self.check_updates(manual=True)),
                      state="disabled" if upd and recording else "normal")
        m.add_command(label="Resize: drag the bottom-right corner", state="disabled")
        m.tk_popup(self.more.winfo_rootx(), self.more.winfo_rooty() + self.more.winfo_height())

    def _set_device(self, key, name):
        setattr(self, key, name)
        save_ui_settings(**{key: name})
        label = "Mic" if key == "mic_name" else "Meeting audio"
        recording = self.t0 is not None and not self.stop_event.is_set()
        self.status.config(text=f"{label}: {name or 'Windows default'}" + ("  (from next meeting)" if recording else ""))

    def load_context_folder(self):
        from tkinter import filedialog
        d = filedialog.askdirectory(parent=self.root, title="Choose project folder",
                                    initialdir=str(context_root() or "") or None)
        if d:
            self._load_context_async(d)

    def _load_context_async(self, folder):
        self.ui_q.put(("status", f"Loading context from {Path(folder).name}…"))

        def run():
            files = []
            ctx = load_context(folder, report=files.extend)
            self.context_text, self.context_files, self.context_name = ctx, files, Path(folder).name
            self.ui_q.put(("status", f"Context: {self.context_name} · {len(files)} files"
                           if ctx else f"No readable files in {Path(folder).name}"))
            self.ui_q.put(("ctx", None))
        threading.Thread(target=run, daemon=True).start()

    def show_context(self):
        self.ans.delete("1.0", "end")
        if not self.context_files:
            self.ans.insert("end", "No context loaded. ＋ in the bar below → choose a project folder.", "muted")
            return
        total = sum(n for _, n, _ in self.context_files)
        self.ans.insert("end", f"Context from {self.context_name}\n", "q")
        self.ans.insert("end", f"{len(self.context_files)} files · {total // 1000}k characters "
                               f"(max {MAX_CONTEXT_CHARS // 1000}k). Skipped: archive/old/backup folders.\n\n", "muted")
        for rel, n, note in self.context_files:
            self.ans.insert("end", f"• {rel}", "b" if rel.lower().endswith("status.md") else ())
            self.ans.insert("end", f"  {n // 1000 or '<1'}k{' · ' + note if note else ''}\n", "muted")

    def set_alpha(self, i):
        self.alpha_i = i
        self.root.attributes("-alpha", ALPHA_STEPS[i])
        self._save_ui()

    def toggle_pause(self):
        if self.stop_event.is_set() or self.t0 is None:
            return
        if PAUSED.is_set():
            PAUSED.clear()
            self.paused_total += time.time() - self.paused_at
            self.pause_btn.lbl.config(text="❙❙", fg=THEME["muted"])
            self.status.config(text="Listening")
        else:
            PAUSED.set()
            self.paused_at = time.time()
            self.pause_btn.lbl.config(text="▶", fg=THEME["text"])
            self.status.config(text="Paused")

    def open_setup(self):
        """Restart into the setup screen (AI assistant, key, models). Not while recording."""
        if self.t0 is not None and not self.stop_event.is_set():
            return
        import subprocess
        self._save_ui()
        cmd = [sys.executable] + ([] if FROZEN else [str(Path(__file__).resolve())]) + ["--setup", "--out", str(self.out_dir)]
        subprocess.Popen(cmd, close_fds=True)
        self.root.destroy()

    # --- voice profile & accurate model
    def toggle_voice_filter(self):
        on = not load_ui_settings().get("voice_filter", True)
        save_ui_settings(voice_filter=on)
        self.voice = VoiceProfile.load() if on else None
        self.status.config(text="Background filter on" if self.voice else "Background filter off")

    def set_speech_mode(self, mode):
        """Choose the speech model; missing models are downloaded in the background first."""
        save_ui_settings(speech=mode)
        missing = speech_missing(mode)
        name = SPEECH_MODES[mode][0]
        if not missing:
            self.status.config(text=f"Speech model: {name} · used from the next meeting")
            return
        if getattr(self, "_dl_running", False):
            self.status.config(text="A download is already running")
            return
        self._dl_running = True

        def run():
            try:
                for mname, url, _ in missing:
                    def prog(done, total, mname=mname):
                        if total:
                            self.ui_q.put(("status", f"Downloading {mname}… {done * 100 // total}%"))
                    download_ultra(prog, url=url)
                self.ui_q.put(("status", f"Speech model: {name} ready · used from the next meeting"))
            except Exception as e:
                self.ui_q.put(("status", f"Download failed: {e}"))
            finally:
                self._dl_running = False
        threading.Thread(target=run, daemon=True).start()

    # --- meeting reminder
    def _hwnd(self):
        return ctypes.windll.user32.GetParent(self.root.winfo_id())

    def _minimize(self):
        try:
            ctypes.windll.user32.ShowWindow(self._hwnd(), 6)            # SW_MINIMIZE (frameless: not via Tk)
        except Exception as e:
            print(f"[ui] minimize failed: {e}")

    def _bring_to_front(self):
        try:
            hwnd = self._hwnd()
            ctypes.windll.user32.ShowWindow(hwnd, 9)                    # SW_RESTORE
            ctypes.windll.user32.SetForegroundWindow(hwnd)
        except Exception:
            pass
        self.root.lift()
        self.root.attributes("-topmost", True)
        if not self.pinned:
            self.root.after(1500, lambda: self.root.attributes("-topmost", False))

    def _watch_meetings(self):
        """Every few seconds: is Teams/Zoom/Webex using the mic while we are not recording? Then remind once per call."""
        try:
            on = load_ui_settings().get("meeting_detect", True)
            app = meeting_in_call() if on else None
            recording = self.t0 is not None and not self.stop_event.is_set()
            if not app:
                self._call_seen = None
                pop = getattr(self, "_remind_popup", None)
                if pop is not None and pop.winfo_exists():
                    pop.destroy()                                         # call is over: drop the reminder
            elif recording:
                self._call_seen = app
            elif not self.armed and not self.closable:
                pass                                                      # last meeting still finishing: ask after
            elif app != self._call_seen:
                self._call_seen = app
                print(f"[detect] {app} call without recording")
                self._bring_to_front()
                self._ask_popup(f"{app} meeting detected",
                                "Start recording this meeting? Remember to tell the participants.",
                                "Record", lambda: self._record_from_reminder(app), cancel="Not now")
                self._remind_popup = self._update_popup
        except Exception as e:
            print(f"[detect] {e}")
        self.root.after(4000, self._watch_meetings)

    def _record_from_reminder(self, app):
        if self.t0 is not None and not self.stop_event.is_set():
            return
        if self.armed:
            if self.mic_only:
                self._toggle_mode()                                       # a call is online
            self.title = f"{app} meeting"
            self.start_recording()
            return
        if not self.closable:                                             # still finishing the last meeting
            self._call_seen = None                                        # -> the reminder comes back afterwards
            return
        import subprocess                                                 # last meeting done: fresh window, recording
        self._save_ui()
        cmd = [sys.executable] + ([] if FROZEN else [str(Path(__file__).resolve())]) + \
              ["--restart", "--title", f"{app} meeting", "--out", str(self.out_dir)]
        subprocess.Popen(cmd, close_fds=True)
        self.root.destroy()

    def toggle_meeting_detect(self):
        on = not load_ui_settings().get("meeting_detect", True)
        save_ui_settings(meeting_detect=on)
        self.status.config(text="Meeting reminder on" if on else "Meeting reminder off")

    def toggle_autostart(self):
        try:
            set_autostart(not autostart_enabled())
            self.status.config(text="Starts with Windows (minimized)" if autostart_enabled() else "No autostart")
        except OSError as e:
            self.status.config(text=f"Autostart failed: {e}")

    # --- updates
    def check_updates(self, manual=False):
        """Ask GitHub for a newer release (automatically at most once a day)."""
        if not manual:
            last = load_ui_settings().get("update_checked", 0)
            if time.time() - last < 20 * 3600:
                return
        if manual:
            self.status.config(text="Checking for updates…")

        def run():
            info = check_update()
            save_ui_settings(update_checked=time.time())
            self.ui_q.put(("update", (info, manual)))
        threading.Thread(target=run, daemon=True).start()

    def offer_update(self):
        info = getattr(self, "update_info", None)
        if not info or (self.t0 is not None and not self.stop_event.is_set()):
            return
        mb = f" ({info['size'] / 1e6:.0f} MB)" if info.get("size") else ""
        if FROZEN and app_folder_writable():
            self._ask_popup(f"Update {info['tag']} available",
                            f"You have version {APP_VERSION}. The update{mb} is downloaded, then the app "
                            "restarts. Settings, models and meetings are kept.", "Update now", self.run_update)
        else:
            import webbrowser
            self._ask_popup(f"Update {info['tag']} available",
                            f"You have version {APP_VERSION}. Download the new version from the release page"
                            + (" (git pull, if you run it from source)." if not FROZEN else "."),
                            "Open release page", lambda: webbrowser.open(info["page"]))

    def run_update(self):
        if self.t0 is not None and not self.stop_event.is_set():
            return
        info = self.update_info

        def prog(done, total):
            if total:
                self.ui_q.put(("status", f"Downloading update {info['tag']}… {done * 100 // total}%"))

        def run():
            try:
                install_update(info, prog)
                self.ui_q.put(("status", "Installing update… the app restarts in a moment"))
                self.ui_q.put(("quit", None))
            except Exception as e:
                self.ui_q.put(("status", f"Update failed: {e}"))
        threading.Thread(target=run, daemon=True).start()

    def _ask_popup(self, title, text, ok_label, ok_cmd, cancel="Later"):
        T, S = THEME, (lambda v: int(v * self.scale))
        old = getattr(self, "_update_popup", None)
        if old is not None and old.winfo_exists():
            old.destroy()
        top = tk.Toplevel(self.root)
        top.overrideredirect(True)
        top.attributes("-topmost", True)
        top.configure(bg=T["border"])
        f = tk.Frame(top, bg=T["bg"]); f.pack(padx=1, pady=1)
        tk.Label(f, text=title, bg=T["bg"], fg=T["text"], font=(FONT, 12, "bold"),
                 anchor="w").pack(fill="x", padx=S(18), pady=(S(16), S(6)))
        tk.Label(f, text=text, bg=T["bg"], fg=T["muted"], font=(FONT, 9), justify="left", anchor="w",
                 wraplength=S(330)).pack(fill="x", padx=S(18))
        row = tk.Frame(f, bg=T["bg"]); row.pack(fill="x", padx=S(18), pady=(S(16), S(16)))

        def close(_=None):
            top.destroy()

        def go():
            close()
            ok_cmd()
        Pill(row, ok_label, go, bg=T["text"], fg=T["bg"], hover="#ffffff", font_size=10, bold=True,
             padx=14, pady=6).pack(side="right")
        Pill(row, cancel, close, fg=T["text"], font_size=10, padx=14, pady=6).pack(side="right", padx=(0, S(8)))
        top.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - top.winfo_reqwidth()) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - top.winfo_reqheight()) // 3
        top.geometry(f"+{max(0, x)}+{max(0, y)}")
        top.bind("<Escape>", close)
        top.lift()
        self._update_popup = top

    VOICE_TEXT = ("Hello, this is my voice for the Meeting Copilot. I am speaking the way I would in a normal "
                  "conversation. Today we are talking about the project plan, the budget and the next steps.\n\n"
                  "This is my voice. I am reading this text at a normal pace, so the copilot can recognise "
                  "me and ignore other people talking in the background.")

    def voice_dialog(self):
        """Read a short text aloud (~25 s); the voice fingerprint is computed and stored on this PC only."""
        if getattr(self, "_voice_popup", None) is not None and self._voice_popup.winfo_exists():
            self._voice_popup.lift()
            return
        T, S = THEME, (lambda v: int(v * self.scale))
        top = tk.Toplevel(self.root)
        top.overrideredirect(True)
        top.attributes("-topmost", True)
        top.configure(bg=T["border"])
        self._voice_popup = top
        f = tk.Frame(top, bg=T["bg"]); f.pack(padx=1, pady=1)
        tk.Label(f, text="Voice profile", bg=T["bg"], fg=T["text"], font=(FONT, 12, "bold"),
                 anchor="w").pack(fill="x", padx=S(18), pady=(S(16), S(4)))
        tk.Label(f, text="Read the text aloud at normal volume (about 25 s). In online meetings, longer passages on your "
                         "mic that are not your voice are then greyed out and not used for notes or the AI. Only a "
                         "voice fingerprint is stored on this PC, no recording.",
                 bg=T["bg"], fg=T["muted"], font=(FONT, 9), justify="left", anchor="w",
                 wraplength=S(380)).pack(fill="x", padx=S(18))
        tk.Label(f, text=self.VOICE_TEXT, bg=T["btn"], fg=T["text"], font=(FONT, 10),
                 justify="left", anchor="w", wraplength=S(360), padx=S(10), pady=S(10)
                 ).pack(fill="x", padx=S(18), pady=(S(10), S(4)))
        info = tk.Label(f, text="", bg=T["bg"], fg=T["muted"], font=(FONT, 9), anchor="w")
        info.pack(fill="x", padx=S(18))
        row = tk.Frame(f, bg=T["bg"]); row.pack(fill="x", padx=S(18), pady=(S(12), S(16)))
        state = {"stop": threading.Event(), "running": False}

        def close(_=None):
            state["stop"].set()
            self._voice_popup = None
            top.destroy()

        def say(text, color=None):
            if top.winfo_exists():
                top.after(0, lambda: info.config(text=text, fg=color or T["muted"]))

        def record():
            if state["running"]:
                state["stop"].set()          # second click = "fertig"
                return
            state["running"] = True
            state["stop"].clear()
            start.config(text="Fertig")
            threading.Thread(target=work, daemon=True).start()

        def work():
            try:
                mp = find_voice_model()
                if mp is None:
                    say("Lade Stimm-Modell (~30 MB)…")
                    mp = download_ultra(url=VOICE_URL)
                _com_init()
                import soundcard as sc
                mic = _pick(sc.all_microphones(), self.mic_name, sc.default_microphone(), "microphone")
                chunks, t_end = [], time.time() + 25
                with mic.recorder(samplerate=SAMPLE_RATE, channels=1, blocksize=BLOCK) as rec:
                    while time.time() < t_end and not state["stop"].is_set():
                        chunks.append(rec.record(numframes=BLOCK).reshape(-1).astype(np.float32))
                        if len(chunks) % 10 == 0:
                            say(f"● Recording… {int(t_end - time.time())} s  (click again = done)", T["danger"])
                audio = np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
                say("Berechne Profil…")
                vp = VoiceProfile(mp)
                sec = vp.enroll(audio)
                save_ui_settings(voice_filter=True)
                self.voice = vp
                say(f"✓ Profile saved ({sec:.0f} s of speech). Filter is on.", T["me"])
            except Exception as e:
                say(f"Nicht geklappt: {e}", T["danger"])
            finally:
                state["running"] = False
                if top.winfo_exists():
                    top.after(0, lambda: start.config(text="Record again" if VOICE_FILE.exists() else "Start recording"))

        def delete():
            try:
                VOICE_FILE.unlink(missing_ok=True)
            except OSError:
                pass
            self.voice = None
            say("Profile deleted.")

        start = Pill(row, "Record again" if VOICE_FILE.exists() else "Start recording", record,
                     bg=T["danger"], fg="#ffffff", hover="#f06368", font_size=10, bold=True,
                     padx=14, pady=6)
        start.pack(side="right")
        Pill(row, "Close", close, fg=T["text"], font_size=10, padx=14, pady=6).pack(side="right", padx=(0, S(8)))
        if VOICE_FILE.exists():
            Pill(row, "Delete profile", delete, fg=T["muted"], font_size=9, padx=10, pady=6).pack(side="left")
        top.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - top.winfo_reqwidth()) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - top.winfo_reqheight()) // 4
        top.geometry(f"+{max(0, x)}+{max(0, y)}")
        top.bind("<Escape>", close)
        top.focus_force()

    def toggle_mute(self):
        if MIC_MUTED.is_set():
            MIC_MUTED.clear()
        else:
            MIC_MUTED.set()
        muted = MIC_MUTED.is_set()
        self.mic_btn.lbl.config(image=self._mic_icons[muted])
        self.act["Me"][0].config(text="● Me (muted)" if muted else "● Me")
        if muted:
            self.speaking.discard("Me")
        self.status.config(text=("Mic muted" + (" · in person: nothing is recorded" if self.mic_only else
                                                " · meeting audio still recorded")) if muted else "Mic on")

    def elapsed(self):
        if self.t0 is None:
            return 0
        now = self.paused_at if PAUSED.is_set() else time.time()
        return now - self.t0 - self.paused_total

    def flag(self):
        if self.t0 is None:
            return
        t = time.time() - self.t0
        stamp = fmt_ts(t)
        with self.lock:
            self.lines.append((t, f"[{stamp}] ⚑ FLAG (user marked this moment as important)"))
            self.lines.sort(key=lambda x: x[0])
        self._add_line([(f"{stamp}  ", "time"), ("⚑ Flagged\n", "flag")])

    def copy_transcript(self):
        self.root.clipboard_clear()
        self.root.clipboard_append(self.transcript())
        self.status.config(text="Transcript copied")

    # --- small UI helpers
    def _set_placeholder(self):
        if not self.entry.get():
            self.entry.insert(0, self._placeholder)
            self.entry.config(fg=THEME["faint"])

    def _clear_placeholder(self, _=None):
        if self.entry.get() == self._placeholder:
            self.entry.delete(0, "end")
            self.entry.config(fg=THEME["text"])

    def _win_style(self):
        """Frameless windows vanish from taskbar/Alt-Tab on Windows -> put them back.
        On Windows 11 also ask for rounded corners and a subtle border."""
        if sys.platform != "win32":
            return
        try:
            import ctypes
            from ctypes import byref, c_int, sizeof
            GWL_EXSTYLE, WS_EX_APPWINDOW, WS_EX_TOOLWINDOW = -20, 0x40000, 0x80
            hwnd = ctypes.windll.user32.GetParent(self.root.winfo_id())
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, (style & ~WS_EX_TOOLWINDOW) | WS_EX_APPWINDOW)
            dwm = ctypes.windll.dwmapi
            dwm.DwmSetWindowAttribute(hwnd, 33, byref(c_int(2)), sizeof(c_int))         # round corners
            dwm.DwmSetWindowAttribute(hwnd, 34, byref(c_int(0x003B3B3B)), sizeof(c_int)) # border colour
            self.root.withdraw()
            self.root.after(10, self.root.deiconify)
        except Exception as e:
            print(f"[ui] window style skipped: {e}")
        set_window_icon(self.root)

    def _drag_start(self, e):
        self._dx, self._dy = e.x_root - self.root.winfo_x(), e.y_root - self.root.winfo_y()

    def _drag_move(self, e):
        self.root.geometry(f"+{e.x_root - self._dx}+{e.y_root - self._dy}")
        if self._save_job:
            self.root.after_cancel(self._save_job)
        self._save_job = self.root.after(800, self._save_ui)   # remember position after moving

    def _resize_start(self, e, mode="xy"):
        self._rs = (e.x_root, e.y_root, self.root.winfo_width(), self.root.winfo_height(), mode)

    def _resize_move(self, e):
        x0, y0, w0, h0, mode = self._rs
        w = max(self.min_w, w0 + e.x_root - x0) if "x" in mode else w0
        h = max(self.min_h, h0 + e.y_root - y0) if "y" in mode else h0
        self.root.geometry(f"{w}x{h}")

    def _on_root_resize(self, e=None):
        """Below ~520 px height (or narrow width) shrink title/toolbar so the transcript keeps room."""
        if e is not None and e.widget is not self.root:
            return
        S = lambda v: int(v * self.scale)
        compact = self.root.winfo_height() < S(520) or self.root.winfo_width() < S(400)
        if compact == self._compact or self.collapsed:
            return
        self._compact = compact
        sz = S(38) if compact else S(54)
        for b in self.bar_btns:
            b.config(width=sz, height=int(sz * 0.9))
        self.bar.pack_configure(pady=(S(6), S(10)) if compact else (S(8), S(16)))
        self.tx_title.config(font=(FONT, 11 if compact else 15))
        self.trow.pack_configure(pady=(S(6), S(2)) if compact else (S(14), S(6)))
        f = 10 if compact else 12
        self.wave.config(font=(FONT, f)); self.timer.config(font=(FONT, f))

    def _save_ui(self):
        if self.collapsed:
            return
        try:
            if TRANSCRIPT_ONLY:
                raise ValueError("no split in the local edition")
            h = max(1, self.split.winfo_height())
            split = round(self.split.sash_coord(0)[1] / h, 3)
        except Exception:
            split = self.ui_cfg.get("split", 0.55)
        save_ui_settings(geometry=self.root.geometry(), split=split, alpha_i=self.alpha_i)

    def toggle_pin(self):
        self.pinned = not self.pinned
        self.root.attributes("-topmost", self.pinned)

    def toggle_collapse(self):
        self.collapsed = not self.collapsed
        if self.collapsed:
            self._full_geom = self.root.geometry()
            self.body.pack_forget()
            self.root.update_idletasks()
            self.root.geometry(f"{self.root.winfo_width()}x{self.shell.winfo_reqheight()}")
        else:
            self.body.pack(fill="both", expand=True, padx=int(16 * self.scale))
            self.root.geometry(self._full_geom)

    def _tick(self):
        if not self.stop_event.is_set():
            self.timer.config(text=fmt_ts(self.elapsed()))
            if self.speaking and not PAUSED.is_set():
                self.wave_i = (self.wave_i + 1) % len(WAVE)
                self.wave.config(text=WAVE[self.wave_i], fg=THEME["text"])
            else:
                self.wave.config(fg=THEME["faint"])
            self.root.after(250, self._tick)

    # --- backend
    # --- mode (online / in person), chosen before recording
    def _set_mode(self, mic_only):
        self.mic_only = mic_only
        self.diar_track = "Me" if mic_only else "Them"
        self.diar_base = "Speaker" if mic_only else "Them"

    def _show_mode(self):
        self.mode_pill.config(text="In person ⇄" if self.mic_only else "Online ⇄")
        self.act["Them"][0].pack_configure() if not self.mic_only else self.act["Them"][0].pack_forget()

    def _toggle_mode(self):
        if not self.armed:
            if self.t0 is None or self.stop_event.is_set():
                return
            if self.mic_only:                    # in person -> online while recording: add meeting audio
                self._add_system_audio()
            else:
                self.status.config(text="Online → In person: possible from the next meeting")
            return
        self._set_mode(not self.mic_only)
        self.act["Them"][0].pack_forget(); self.act["Me"][0].pack_forget(); self.mode_pill.pack_forget()
        if not self.mic_only:
            self.act["Them"][0].pack(side="right", padx=(int(8 * self.scale), 0))
        self.act["Me"][0].pack(side="right", padx=(int(8 * self.scale), 0))
        self.mode_pill.pack(side="right", padx=(0, int(8 * self.scale)))
        self._show_mode()
        save_ui_settings(mic_only=self.mic_only)

    # --- backend
    def _preload(self):
        """Load the speech (and speaker) models while the window is already usable."""
        try:
            self.devices = device_names()
        except Exception as e:
            print(f"[audio] could not list devices: {e}")
        try:
            self.transcriber = Transcriber(self._on_final, self._on_partial)
            self.transcriber.verify = self._verify_voice
            if load_ui_settings().get("voice_filter", True):
                self.voice = VoiceProfile.load()
            if self.diarize and (path := find_diar_model()):
                try:
                    self.diar = Diarizer(path)
                except Exception as e:
                    print(f"[diar] could not start speaker detection: {e}")
            if self.armed:
                extras = [x for x, on in (("accurate model", getattr(self.transcriber.final_model, "accurate", False)),
                                          ("voice filter", self.voice is not None and not self.mic_only),
                                          ("transcript only", TRANSCRIPT_ONLY)) if on]
                self.ui_q.put(("status", "Ready · press ◉ to record" + "".join(f" · {x}" for x in extras)))
        except Exception as e:
            self.ui_q.put(("status", f"Error: {e}"))
        finally:
            self.loaded.set()

    def _rec_pressed(self):
        if self.armed:
            self.start_recording()
        else:
            self.finish()

    def start_recording(self):
        self.armed = False
        if self._has_hint:
            self.tx.delete("1.0", "end")
            self.tx.insert("end", "✎  Listening — text appears here as people talk\n", "hint")
            self.tx.mark_set("live", "end-1c")
        self.t0 = time.time()
        self.started = dt.datetime.now()
        self.stem = f"{self.started:%Y-%m-%d_%H%M}_{re.sub(r'[^\w\-]+', '_', self.title)}"
        for d in self.dirs.values():
            d.mkdir(parents=True, exist_ok=True)
        self.writers = {spk: AudioWriter(self.dirs["audio"] / f"{self.stem}_audio_{spk.lower()}.wav")
                        for spk in (("Me",) if self.mic_only else ("Me", "Them"))}
        self.status.config(text="Starting…" if self.loaded.is_set() else "Loading speech model…")
        self.rec_dot.config(fg=THEME["faint"])
        print(f"[start] recording ({'in person' if self.mic_only else 'online'})")
        threading.Thread(target=self._start_audio, daemon=True).start()

    def _add_system_audio(self):
        self.mic_only = False                    # speaker detection stays on the room mic it started on
        save_ui_settings(mic_only=False)
        self.act["Them"][0].pack_forget(); self.act["Me"][0].pack_forget(); self.mode_pill.pack_forget()
        self.act["Them"][0].pack(side="right", padx=(int(8 * self.scale), 0))
        self.act["Me"][0].pack(side="right", padx=(int(8 * self.scale), 0))
        self.mode_pill.pack(side="right", padx=(0, int(8 * self.scale)))
        self._show_mode()
        w = AudioWriter(self.dirs["audio"] / f"{self.stem}_audio_them.wav")
        self.writers["Them"] = w

        def run():
            self.loaded.wait()
            try:
                t = _loopback_thread(self.transcriber, self.stop_event, self.t0, self.speaker_name,
                                     self._on_activity, w)
                t.start()
                self.audio_threads.append(t)
                self.ui_q.put(("status", "Online · meeting audio added"))
            except Exception as e:
                self.ui_q.put(("status", f"Could not add meeting audio: {e}"))
        threading.Thread(target=run, daemon=True).start()

    def _start_audio(self):
        self.loaded.wait()
        if self.transcriber is None:
            return
        try:
            writers = dict(self.writers)
            spk_note = ""
            if self.diar is not None:
                writers[self.diar_track] = Tee(self.writers[self.diar_track], self.diar)
                spk_note = " · speakers live" if self.diar.live else " · speakers at end"
                print(f"[diar] speaker detection on '{self.diar_track}' "
                      f"({'live' if self.diar.live else 'after the meeting'}, {self.diar.device})")
            self.audio_threads = start_audio(self.transcriber, self.stop_event, self.t0, self.mic_only,
                                             self.mic_name, self.speaker_name, self._on_activity, writers)
            mode = "in person (mic only)" if self.mic_only else "online"
            self.ui_q.put(("status", f"Listening {mode} · " + (f"Kontext: {self.context_name}" if self.context_name
                                                               else "no context") + spk_note))
            self.ui_q.put(("rec", True))
        except Exception as e:
            self.ui_q.put(("status", f"Error: {e}"))

    def _on_activity(self, speaker, state, seg_id):
        self.ui_q.put(("act", (speaker, state, seg_id)))

    def _on_partial(self, speaker, seg_id, text):
        if self._discarded:
            return
        self.ui_q.put(("partial", (speaker, seg_id, text)))

    def _verify_voice(self, speaker, audio):
        """Online meetings only: on your mic, a longer bit that is clearly not your voice is background."""
        v = self.voice
        return speaker == "Me" and not self.mic_only and v is not None and v.is_other(audio)

    def _on_final(self, speaker, seg_id, t_start, text, words=None, dur=0.0, bg=False):
        if self._discarded:
            return
        if bg and text:              # someone near your mic, not in the meeting: shown grey, not used by the AI
            self.ui_q.put(("bg", (speaker, seg_id, t_start or 0, text)))
            return
        line = None
        if text and self.diar is not None and speaker == self.diar_track:
            rec = {"t": t_start or 0, "dur": dur, "words": words or [], "text": text, "seg": seg_id}
            with self.lock:
                self.dfinals.append(rec)
            self.ui_q.put(("dfinal", (speaker, seg_id, rec)))
            return
        if text:
            stamp = fmt_ts(t_start)
            line = f"[{stamp}] {speaker}: {text}"
            with self.lock:
                self.lines.append((t_start or 0, line))
                self.lines.sort(key=lambda x: x[0])
        self.ui_q.put(("final", (speaker, seg_id, t_start or 0, text)))

    def transcript(self) -> str:
        with self.lock:
            tx = "\n".join(merge_paragraphs([l for _, l in self.lines]))
        for raw, name in self.names.items():
            tx = tx.replace(f"] {raw}: ", f"] {name}: ")
        return tx

    # --- speaker detection helpers
    def _label(self, spk_id):
        return f"{self.diar_base} {spk_id}"

    def _is_diar_line(self, line):
        return re.match(rf"\[[\d:]+\] ({re.escape(self.diar_base)} \d+|{re.escape(self.diar_track)}): ", line) is not None

    def _chunks(self, rec, smooth=True):
        """One transcribed segment -> [(t_sec, label, text)], split where the voice changes.
        smooth (live): a short bit right after someone spoke stays with them - the live detector
        often flips for a word or two; the accurate pass at the end decides without smoothing."""
        t0_ms = rec["t"] * 1000 - BLOCK * 1000 / SAMPLE_RATE      # segment audio starts one block before t_start
        out = []
        for a, spk, txt in self.diar.split(t0_ms, rec["dur"] * 1000, rec["words"], rec["text"]):
            lbl = self._label(spk) if spk else None
            if (smooth and lbl and self._last_label and lbl != self._last_label and len(txt.split()) <= 4
                    and rec["t"] - self._last_end <= 3):
                lbl = self._last_label
            if lbl:
                self._last_label = lbl
            if txt:
                out.append((max(0.0, a / 1000), self._last_label or self.diar_track, txt))
        self._last_end = rec["t"] + rec["dur"]
        return out

    def _resolve_pending(self, force=False):
        """Place held segments once the speaker detector has heard past their end (max ~4 s wait)."""
        if not self.pending:
            return
        now, keep = time.time(), []
        for deadline, rec in self.pending:
            end_ms = (rec["t"] + rec["dur"]) * 1000
            if force or now > deadline or not self.diar.live or self.diar.processed_ms >= end_ms + 300:
                self.live.pop(("hold", rec["seg"]), None)
                with self.lock:
                    if self._relabeled:
                        continue
                    chunks = self._chunks(rec)
                    for t, lbl, txt in chunks:
                        self.lines.append((t, f"[{fmt_ts(t)}] {lbl}: {txt}"))
                    self.lines.sort(key=lambda x: x[0])
                for t, lbl, txt in chunks:
                    self._add_final(lbl, t, txt)
            else:
                keep.append((deadline, rec))
        self.pending = keep
        self._render_live()

    def _relabel_all(self):
        """End of meeting: the detector has the whole recording now, so label every segment again."""
        with self.lock:
            self._relabeled = True
            others = [x for x in self.lines if not self._is_diar_line(x[1])]
            self._last_label, self._last_end = None, -1e9
            new = [(t, f"[{fmt_ts(t)}] {lbl}: {txt}")
                   for rec in sorted(self.dfinals, key=lambda r: r["t"]) for t, lbl, txt in self._chunks(rec, False)]
            self.lines = sorted(others + new, key=lambda x: x[0])
            return [l for _, l in self.lines]

    def _display(self, label):
        return self.names.get(label, label)

    @staticmethod
    def _tag(label):
        return label.replace(" ", "_")          # Tk would read "Speaker 2" as two tags

    def _ensure_tag(self, label):
        if label in self._tags or label in ("Me", "Them"):
            return
        self._tags.add(label)
        tag = self._tag(label)
        m = re.search(r"(\d+)$", label)
        i = (int(m.group(1)) - 1 + (1 if self.diar_base == "Them" else 0)) if m else 0
        self.tx.tag_config(tag, foreground=SPEAKER_COLORS[i % len(SPEAKER_COLORS)], font=(FONT, 9, "bold"))
        self.tx.tag_bind(tag, "<Button-1>", lambda e, l=label: self._rename(l, e))
        self.tx.tag_bind(tag, "<Enter>", lambda e: self.tx.config(cursor="hand2"))
        self.tx.tag_bind(tag, "<Leave>", lambda e: self.tx.config(cursor="arrow"))

    def _rename(self, label, e):
        """Small popup: give a detected voice a name (used in transcript, questions and the notes)."""
        T, S = THEME, (lambda v: int(v * self.scale))
        top = tk.Toplevel(self.root)
        top.overrideredirect(True)
        top.attributes("-topmost", True)
        top.configure(bg=T["border"])
        top.geometry(f"+{e.x_root}+{e.y_root + S(12)}")
        f = tk.Frame(top, bg=T["btn"]); f.pack(padx=1, pady=1)
        tk.Label(f, text=f"Name for {label}  (Enter = save, Esc = cancel)", bg=T["btn"], fg=T["muted"],
                 font=(FONT, 8)).pack(anchor="w", padx=S(8), pady=(S(6), S(2)))
        ent = tk.Entry(f, bg=T["bg"], fg=T["text"], bd=0, font=(FONT, 10), insertbackground=T["text"],
                       highlightthickness=1, highlightbackground=T["border"], width=28)
        ent.insert(0, self.names.get(label, ""))
        ent.pack(padx=S(8), pady=(0, S(8)), ipady=S(4))

        def ok(_=None):
            name = ent.get().strip()
            top.destroy()
            self._apply_name(label, name)
        ent.bind("<Return>", ok)
        ent.bind("<Escape>", lambda _: top.destroy())
        top.after(50, lambda: (top.focus_force(), ent.focus_set()))

    def _apply_name(self, label, name):
        if name and name != label:
            self.names[label] = name
        else:
            self.names.pop(label, None)
        r = self.tx.tag_ranges(self._tag(label))
        for start, end in reversed(list(zip(r[0::2], r[1::2]))):
            self.tx.delete(start, end)
            self.tx.insert(start, f"{self._display(label)}  ", self._tag(label))
        self._render_live()

    # --- transcript rendering: finals above the "live" mark, live (partial) lines below it
    def _at_bottom(self):
        return self.tx.yview()[1] > 0.97

    def _render_live(self):
        follow = self._at_bottom()
        self.tx.delete("live", "end-1c")
        for key, (_, text) in self.live.items():
            spk = key if isinstance(key, str) else self.diar_track
            if self.diar is not None and spk == self.diar_track and self.diar.live:
                cur = self.diar.current()            # best guess until the line is placed
                spk = self._label(cur) if cur else spk
            self._ensure_tag(spk)
            self.tx.insert("end-1c", f"{self._display(spk)}  ", self._tag(spk))
            self.tx.insert("end-1c", text + " …\n", "live")
        if follow:
            self.tx.see("end")

    def _add_final(self, speaker, t_start, text):
        p = self._para
        if (p and not self._has_hint and p[0] == speaker and t_start - p[1] <= PARA_GAP_SEC
                and p[2] + len(text) < PARA_MAX_CHARS):
            follow = self._at_bottom()
            self.tx.insert("live -1c", " " + text, "final")          # continue the paragraph at the bottom
            self._para = (speaker, t_start, p[2] + len(text) + 1)
            if follow:
                self.tx.see("end")
            return
        stamp = fmt_ts(t_start)
        self._ensure_tag(speaker)
        self._add_line([(f"{stamp}  ", "time"), (f"{self._display(speaker)}  ", self._tag(speaker)), (text + "\n", "final")])
        self._para = (speaker, t_start, len(text))

    def _add_line(self, parts):
        self._para = None
        follow = self._at_bottom()
        if self._has_hint:
            self.tx.delete("1.0", "end")
            self._has_hint = False
        self.tx.delete("live", "end-1c")
        for txt, tag in parts:
            self.tx.insert("end-1c", txt, tag)
        self.tx.mark_set("live", "end-1c")
        self._render_live()
        if follow:
            self.tx.see("end")

    # --- live Q&A
    def _recent_split(self, sec):
        """(earlier, current) transcript text; current = what was said in the last `sec` seconds
        (at least the last 4 lines, so a quiet minute still gives the topic)."""
        now = self.elapsed() if self.t0 is not None else 0
        with self.lock:
            items = list(self.lines)
        cut = next((i for i, (t, _) in enumerate(items) if t >= now - sec), len(items))
        cut = min(cut, max(0, len(items) - 4))

        def fmt(part):
            tx = "\n".join(merge_paragraphs([l for _, l in part]))
            for raw, name in self.names.items():
                tx = tx.replace(f"] {raw}: ", f"] {name}: ")
            return tx
        return fmt(items[:cut]), fmt(items[cut:])

    def ask(self, question, header=None, context=True, fast=False, focus_sec=None):
        if TRANSCRIPT_ONLY:
            return
        """context=False: only the conversation is sent (no project folder) -> much faster first words.
        fast: thinking off, low effort (quick buttons).
        focus_sec: send the last N seconds as CURRENT PART, older talk only as background."""
        question = question.strip()
        if not question or question == self._placeholder:
            return
        if header is None:                     # typed question (not a quick button): clear the box
            self.entry.delete(0, "end")
        header = header or question
        self.ans.delete("1.0", "end")
        self.ans.insert("end", header + "\n\n", "q")
        self._ans_buf = ""

        def run():
            try:
                if focus_sec:
                    earlier, current = self._recent_split(focus_sec)
                    msg = (f"EARLIER IN THE MEETING (background only; these topics may be finished):\n"
                           f"{earlier[-12000:] or '(nothing)'}\n\n"
                           f"CURRENT PART - last ~{focus_sec // 60} minutes, what is being discussed right now "
                           f"(focus on this):\n{current or '(nothing yet)'}\n\nQUESTION: {question}")
                else:
                    tx = self.transcript()
                    if not context:
                        tx = tx[-15000:]       # the recent conversation is enough here
                    msg = (f"LIVE TRANSCRIPT {'SO FAR' if context else '(most recent part)'}:\n{tx or '(nothing yet)'}\n\n"
                           f"QUESTION: {question}")
                for chunk in self.ai.stream(live_system(), self.context_text if context else "", msg, fast=fast):
                    self.ui_q.put(("ans", chunk))
                self.ui_q.put(("ans_done", header))
            except Exception as e:
                self.ui_q.put(("ans_err", str(e)))
        threading.Thread(target=run, daemon=True).start()

    def _render_markdown(self, header, text, header_tag="q"):
        """Light markdown: '#' headings, **bold**, bullets."""
        self.ans.delete("1.0", "end")
        if header:
            self.ans.insert("end", header + "\n\n", header_tag)
        for line in text.splitlines():
            if line.strip().startswith("|"):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if all(set(c) <= set("-: ") for c in cells) or not any(cells):
                    continue
                line = f"**{cells[0]}:** " + " · ".join(cells[1:]) if len(cells) > 1 else cells[0]
            if line.strip() == "---":
                continue
            if line.lstrip().startswith("#"):
                self.ans.insert("end", line.lstrip("# ").strip() + "\n", "h")
                continue
            line = re.sub(r"^(\s*)[-*] ", r"\1• ", line)
            for i, part in enumerate(re.split(r"\*\*(.+?)\*\*", line)):
                self.ans.insert("end", part, "b" if i % 2 else ())
            self.ans.insert("end", "\n")

    # --- discard
    def confirm_discard(self):
        """Dark popup with a red button: stop without notes, recordings go to the Recycle Bin."""
        if self.t0 is None or self.stop_event.is_set():
            return
        T, S = THEME, (lambda v: int(v * self.scale))
        top = tk.Toplevel(self.root)
        top.overrideredirect(True)
        top.attributes("-topmost", True)
        top.configure(bg=T["border"])
        f = tk.Frame(top, bg=T["bg"]); f.pack(padx=1, pady=1)
        tk.Label(f, text="Discard meeting?", bg=T["bg"], fg=T["text"], font=(FONT, 12, "bold"),
                 anchor="w").pack(fill="x", padx=S(18), pady=(S(16), S(6)))
        tk.Label(f, text=("Recording stops and no transcript is kept.\n" if TRANSCRIPT_ONLY else
                          "Recording stops. No notes are created and nothing is sent to the AI.\n")
                         + "Audio and transcript of this meeting go to the Recycle Bin.",
                 bg=T["bg"], fg=T["muted"], font=(FONT, 9), justify="left", anchor="w",
                 wraplength=S(330)).pack(fill="x", padx=S(18))
        row = tk.Frame(f, bg=T["bg"]); row.pack(fill="x", padx=S(18), pady=(S(16), S(16)))

        def close(_=None):
            try:
                top.grab_release()
            except tk.TclError:
                pass
            top.destroy()

        def go():
            close()
            self.discard()
        Pill(row, "Discard", go, bg=T["danger"], fg="#ffffff", hover="#f06368", font_size=10, bold=True,
             padx=14, pady=6).pack(side="right")
        Pill(row, "Cancel", close, fg=T["text"], font_size=10, padx=14, pady=6).pack(side="right", padx=(0, S(8)))
        top.update_idletasks()
        x = self.root.winfo_rootx() + (self.root.winfo_width() - top.winfo_reqwidth()) // 2
        y = self.root.winfo_rooty() + (self.root.winfo_height() - top.winfo_reqheight()) // 3
        top.geometry(f"+{max(0, x)}+{max(0, y)}")
        top.bind("<Escape>", close)
        top.focus_force()
        try:
            top.grab_set()
        except tk.TclError:
            pass
        self._discard_popup = top

    def discard(self):
        if self.t0 is None or self.stop_event.is_set():
            return
        self._discarded = True
        self.stop_event.set()
        PAUSED.clear()
        self.ui_q.put(("rec", False))
        self.ui_q.put(("status", "Verwerfe…"))

        def run():
            for t in self.audio_threads:
                t.join(timeout=3)
            for w in self.writers.values():
                w.close()
            if self.diar is not None and self.diar.live:
                self.diar.q.put(None)
            left = to_recycle_bin([w.path for w in self.writers.values()])
            with self.lock:
                self.lines.clear()
                self.dfinals.clear()
            print("[discard] meeting discarded" + (f", could not remove: {left}" if left else ""))
            self.ui_q.put(("discarded", left))
        threading.Thread(target=run, daemon=True).start()

    # --- end of meeting
    def finish(self):
        self._save_ui()
        if self.closable or self.t0 is None:            # nothing recorded yet: just close
            self.root.destroy()
            return
        if self.stop_event.is_set():
            return
        self.stop_event.set()
        self.ui_q.put(("status", "Stopping · saving transcript…" if TRANSCRIPT_ONLY else "Stopping · writing summary…"))
        self.ui_q.put(("rec", False))
        if self.collapsed:
            self.toggle_collapse()
        self.ans.delete("1.0", "end")
        self.ans.insert("end", "Finishing transcription and writing summary…", "muted")

        def run():
            # let the recorders flush and the model finish the last segments
            deadline = time.time() + 20
            for t in self.audio_threads:
                t.join(timeout=3)
            for w in self.writers.values():
                w.close()
            while self.transcriber and not self.transcriber.idle() and time.time() < deadline:
                time.sleep(0.2)
            if self.diar is not None:
                try:
                    self.ui_q.put(("status", "Detecting speakers…"))
                    self.diar.close(self.writers[self.diar_track].path)
                    self.ui_q.put(("retx", self._relabel_all()))
                except Exception as e:
                    print(f"[diar] final speaker pass failed: {e}")
                if not TRANSCRIPT_ONLY:
                    self.ui_q.put(("status", "Stopping · writing summary…"))
            tx = self.transcript()
            tx_path = self.dirs["tx"] / f"{self.stem}_transcript.txt"
            tx_path.write_text(tx, encoding="utf-8")
            if TRANSCRIPT_ONLY:                      # no AI: keep the transcript ready to paste
                self.ui_q.put(("localdone", tx_path))
                self.ui_q.put(("closable", None))
                return
            summary, path = self._summarize(tx)
            self.ui_q.put(("summary", ("Meeting Notes", summary,
                                       f"Saved in {self.out_dir}: {self.subdirs['notes']}\\{path.name}, {self.subdirs['tx']}, {self.subdirs['audio']}\n"
                                       "Cleaner transcript? ••• → Re-transcribe from saved audio")))
            self.ui_q.put(("status", "Done · saved · close with ✕"))
            self.ui_q.put(("closable", None))
        threading.Thread(target=run, daemon=True).start()

    def _summarize(self, tx, suffix=""):
        """Meeting notes, saved as <YYYYMMDD>_<Topic>.md. Returns (markdown, path)."""
        date = f"{self.started:%Y%m%d}"
        meta = (f"Meeting date: {self.started:%A, %Y-%m-%d}, start {self.started:%H:%M}. "
                f"'Me' is the Windows user '{os.environ.get('USERNAME', '')}'. "
                f"Title in the tool: {self.title}. Format: {'in person' if self.mic_only else 'online (Teams/Zoom)'}."
                + (f" Speaker detection on ({'room microphone' if self.mic_only else 'online participants'}); "
                   f"speakers named by the user: {', '.join(f'{k} = {v}' for k, v in self.names.items()) or 'none'}."
                   if self.diar is not None else ""))
        if not tx.strip():
            md, thema = "(No speech was transcribed.)", self.stem
        else:
            try:
                md = self.ai.complete(summary_system(), self.context_text, f"{meta}\n\nTRANSCRIPT:\n{tx}")
            except Exception as e:
                md = f"[Summary failed: {e}]"
            m = re.search(r"<!--\s*(?:filename|dateiname):\s*(.+?)\s*-->", md)
            thema = m.group(1) if m else re.sub(r"^\d{4}-\d{2}-\d{2}_\d{4}_", "", self.stem)
            md = re.sub(r"<!--\s*(?:filename|dateiname):.*?-->\s*", "", md, count=1)
        for a_, b_ in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("Ä", "Ae"), ("Ö", "Oe"), ("Ü", "Ue"), ("ß", "ss"), ("&", "and")):
            thema = thema.replace(a_, b_)
        thema = re.sub(r"[^A-Za-z0-9_\-]+", "_", thema).strip("_")[:80] or "Meeting"
        path = self.dirs["notes"] / f"{date}_{thema}{suffix}.md"
        n = 2
        while path.exists():
            path = self.dirs["notes"] / f"{date}_{thema}{suffix}_{n}.md"; n += 1
        path.write_text(md + "\n", encoding="utf-8")
        return md, path

    def retranscribe(self):
        """Run the speech model over the full saved recordings, then rewrite transcript + summary."""
        if getattr(self, "_retx_running", False):
            return
        self._retx_running = True
        self.ans.delete("1.0", "end")
        self.ans.insert("end", "Re-transcribing the full recording… this takes a moment.", "muted")

        def run():
            try:
                asr = self.transcriber.final_model if self.transcriber else None
                tracks = {spk: w.path for spk, w in self.writers.items()}
                lines = retranscribe_tracks(tracks, asr, progress=lambda m: self.ui_q.put(("status", m)),
                                            diar=self.diar, diar_track=self.diar_track, label=self._label,
                                            voice=None if self.mic_only else self.voice)
                for raw, name in self.names.items():
                    lines = [l.replace(f"] {raw}: ", f"] {name}: ") for l in lines]
                with self.lock:   # keep the flags you set during the meeting
                    flags = [l for t, l in self.lines if "⚑ FLAG" in l]
                def key(l):
                    ts = l[1:l.index("]")].split(":")
                    return sum(int(v) * 60 ** i for i, v in enumerate(reversed(ts)))
                lines = sorted(lines + flags, key=key)
                tx = "\n".join(merge_paragraphs(lines))
                (self.dirs["tx"] / f"{self.stem}_transcript_retranscribed.txt").write_text(tx, encoding="utf-8")
                if TRANSCRIPT_ONLY:
                    self.ui_q.put(("retx", lines))
                    self.ui_q.put(("status", "Re-transcription done · ⧉ copies the new transcript"))
                    return
                self.ui_q.put(("status", "Writing new summary…"))
                summary, path = self._summarize(tx, "_retranscribed")
                self.ui_q.put(("retx", lines))
                self.ui_q.put(("summary", ("Meeting Notes (neu transkribiert)", summary,
                                           f"Gespeichert: Summaries\\{path.name}")))
                self.ui_q.put(("status", "Re-transcription done"))
            except Exception as e:
                self.ui_q.put(("ans_err", f"Re-transcription failed: {e}"))
            finally:
                self._retx_running = False
        threading.Thread(target=run, daemon=True).start()

    # --- UI pump (Tk is not thread-safe)
    def _pump(self):
        T = THEME
        try:
            while True:
                kind, p = self.ui_q.get_nowait()
                if kind == "partial":
                    spk, seg_id, text = p
                    self.live[spk] = (seg_id, text)
                    if self._has_hint:
                        self.tx.delete("1.0", "end")
                        self.tx.mark_set("live", "end-1c")
                        self._has_hint = False
                    self._render_live()
                elif kind == "dfinal":                 # diarized track: hold until the voice is known
                    spk, seg_id, rec = p
                    if self.live.get(spk, (None,))[0] == seg_id:
                        del self.live[spk]
                    self.live[("hold", seg_id)] = (seg_id, rec["text"])
                    self.pending.append((time.time() + 4, rec))
                    self._resolve_pending()
                elif kind == "localdone":
                    self.copy_transcript()
                    self.status.config(text=f"Done · transcript copied to clipboard · saved in "
                                            f"{self.subdirs['tx']}\\{p.name} · ⧉ copies it again")
                elif kind == "bg":
                    spk, seg_id, t_start, text = p
                    if self.live.get(spk, (None,))[0] == seg_id:
                        del self.live[spk]
                    self.bg_count += 1
                    self._add_line([(f"{fmt_ts(t_start)}  ", "time"), ("Background (filtered)  ", "bglabel"),
                                    (text + "\n", "bg")])
                elif kind == "final":
                    spk, seg_id, t_start, text = p
                    if self.live.get(spk, (None,))[0] == seg_id:
                        del self.live[spk]
                    if text:
                        self._add_final(spk, t_start, text)
                    else:
                        self._render_live()
                elif kind == "act":
                    spk, state, seg_id = p
                    if spk in self.act:
                        lbl, col = self.act[spk]
                        lbl.config(fg=col if state == "on" else T["faint"])
                    if state == "on":
                        self.speaking.add(spk)
                    elif state == "off":
                        self.speaking.discard(spk)
                    if state == "drop" and self.live.get(spk, (None,))[0] == seg_id:
                        del self.live[spk]
                        self._render_live()
                elif kind == "rec":
                    self.rec_dot.config(fg=T["danger"] if p else T["faint"])
                    if not p:
                        self.wave.config(fg=T["faint"])
                        self.speaking.clear()
                        for lbl, _ in self.act.values():
                            lbl.config(fg=T["faint"])
                elif kind == "ans":
                    self._ans_buf += p
                    self.ans.insert("end", p)
                    self.ans.see("end")
                elif kind == "ans_done":
                    self._render_markdown(p, self._ans_buf)
                elif kind == "ans_err":
                    self.ans.insert("end", f"\n{p}", "err")
                elif kind == "summary":
                    head, summary, note = p
                    self._render_markdown(head, summary)
                    self.ans.insert("end", f"\n{note}", "muted")
                    self.ans.see("1.0")
                elif kind == "retx":
                    self.tx.delete("1.0", "end")
                    self.live.clear()
                    self._has_hint = False
                    self._para = None
                    for line in merge_paragraphs(p):
                        m = re.match(r"\[([\d:]+)\] (?:(⚑).*|(.*?): (.*))", line)
                        if not m:
                            continue
                        ts, flag, spk, txt = m.groups()
                        self.tx.insert("end-1c", f"{ts}  ", "time")
                        if flag:
                            self.tx.insert("end-1c", "⚑ Flagged\n", "flag")
                        else:
                            self._ensure_tag(spk)
                            self.tx.insert("end-1c", f"{self._display(spk)}  ", self._tag(spk))
                            self.tx.insert("end-1c", txt + "\n", "final")
                    self.tx.mark_set("live", "end-1c")
                    self.tx.see("1.0")
                elif kind == "ctx":
                    self.show_context()
                    if self.context_text:
                        self.ctx_btn.lbl.config(fg=T["me"])
                elif kind == "status":
                    self.status.config(text=p)
                elif kind == "discarded":
                    self.tx.delete("1.0", "end")
                    self.live.clear()
                    self.pending.clear()
                    self.tx.insert("end", "Meeting discarded.\n", "hint")
                    self.tx.mark_set("live", "end-1c")
                    self.ans.delete("1.0", "end")
                    self.ans.insert("end", ("Audio is in the Recycle Bin (can be restored)." if not p else
                                            f"Could not move to the Recycle Bin: {', '.join(Path(x).name for x in p)}"),
                                    "muted" if not p else "err")
                    self.status.config(text="Discarded · close with ✕")
                    self.closable = True
                elif kind == "closable":
                    self.closable = True              # ✕ now closes the window
                elif kind == "update":
                    info, manual = p
                    if info:
                        self.update_info = info
                        if self.t0 is None or self.stop_event.is_set():
                            self.offer_update()
                        else:
                            self.status.config(text=f"Update {info['tag']} available · ••• after the meeting")
                    elif manual:
                        self.status.config(text=f"Version {APP_VERSION} is up to date (or GitHub not reachable)")
                elif kind == "quit":
                    self._save_ui()
                    self.root.destroy()
        except queue.Empty:
            pass
        if self.pending:
            self._resolve_pending()
        self.root.after(80, self._pump)


class Setup:
    """First screen: speech model, speaker detection, AI assistant (+ notes style), meeting -> Start."""

    def __init__(self, root, args, on_start):
        T, self.root, self.args, self.on_start = THEME, root, args, on_start
        self.scale = max(1.0, root.winfo_fpixels("1i") / 96)
        S = lambda v: int(v * self.scale)
        self.S = S
        root.title(APP_NAME)
        root.configure(bg=T["bg"])
        root.geometry(f"{S(520)}x{min(S(820), root.winfo_screenheight() - S(70))}+{S(80)}+{S(20)}")
        root.minsize(S(460), S(560))
        self.cancel = threading.Event()
        self.q: queue.Queue = queue.Queue()
        st = load_ui_settings()

        # content scrolls (mouse wheel) when the screen is too small; the Start bar stays at the bottom
        self.wrap = tk.Frame(root, bg=T["bg"]); self.wrap.pack(fill="both", expand=True)
        self.bot = tk.Frame(self.wrap, bg=T["bg"])
        self.bot.pack(side="bottom", fill="x", padx=S(22), pady=(S(8), S(16)))
        cv = tk.Canvas(self.wrap, bg=T["bg"], highlightthickness=0, bd=0)
        cv.pack(fill="both", expand=True)
        f = tk.Frame(cv, bg=T["bg"])
        win = cv.create_window(S(22), S(16), window=f, anchor="nw")
        f.bind("<Configure>", lambda e: cv.configure(scrollregion=(0, 0, e.width, e.height + S(24))))
        cv.bind("<Configure>", lambda e: cv.itemconfigure(win, width=e.width - S(44)))

        def wheel(e):
            if f.winfo_reqheight() + S(24) > cv.winfo_height():
                cv.yview_scroll(-1 if e.delta > 0 else 1, "units")
        root.bind_all("<MouseWheel>", wheel)
        self.canvas, self.f = cv, f

        head = tk.Frame(f, bg=T["bg"]); head.pack(fill="x", pady=(0, S(4)))
        self._logo = tk.PhotoImage(data=make_logo(S(38)))
        tk.Label(head, image=self._logo, bg=T["bg"]).pack(side="left")
        ht = tk.Frame(head, bg=T["bg"]); ht.pack(side="left", padx=S(12))
        tk.Label(ht, text=APP_NAME, bg=T["bg"], fg=T["text"], font=(FONT, 16), anchor="w").pack(fill="x")
        tk.Label(ht, text="Set up once. Everything can be changed later under •••.", bg=T["bg"], fg=T["faint"],
                 font=(FONT, 9), anchor="w").pack(fill="x")

        # --- transcription
        c = self._card(f, "Transcription", "Runs on this PC. Audio never leaves it.")
        self.speech = tk.StringVar(value=speech_mode())
        self._dropdown(c, "Speech model", self.speech,
                       [(k, f"{n}  ·  {d}") for k, (n, d) in SPEECH_MODES.items()], self._refresh)
        self.model_lbl = self._note(c)
        mrow = tk.Frame(c, bg=T["card"]); mrow.pack(fill="x")
        self.dl_btn = Pill(mrow, "Download", self.download, bg=T["field"], hover=T["field_hover"],
                           tip="Downloaded once from Hugging Face")
        self.bar = tk.Canvas(mrow, height=S(6), bg=T["field"], highlightthickness=0)
        self.diar_var = tk.StringVar(value="on" if st.get("diarize", True) else "off")
        self._dropdown(c, "Speakers", self.diar_var,
                       [("on", "Tell speakers apart (up to 4 voices)"), ("off", "Off")], self._refresh)
        self.diar_lbl = self._note(c)
        self.diar_btn = Pill(c, "Download speaker model (~140 MB)", self.download_diar, bg=T["field"],
                             hover=T["field_hover"], tip=DIAR_URL)

        # --- AI assistant
        c = self._card(f, "AI assistant", "Optional: questions during the meeting and notes afterwards.")
        self.ai_card = c
        self.prov = tk.StringVar(value=ai_provider() or "")
        self._dropdown(c, "Provider", self.prov, [("claude", "Claude (Anthropic)"), ("openai", "OpenAI"),
                                                  ("none", "None  ·  transcript only, nothing is sent")],
                       self._prov_changed, placeholder="Choose…")
        self.key_lbl = self._note(c)
        krow = tk.Frame(c, bg=T["card"]); krow.pack(fill="x")
        self.key_row = krow
        self.key_entry = tk.Entry(krow, show="•", bg=T["field"], fg=T["text"], bd=0, font=(FONT, 10),
                                  insertbackground=T["text"], highlightthickness=1,
                                  highlightbackground=T["border"], highlightcolor=T["muted"])
        self.key_btn = Pill(krow, "Save key", self.save_key, bg=T["field"], hover=T["field_hover"],
                            tip="Checks the key and stores it for your Windows user")
        self.key_change = Pill(krow, "Change key", self._show_key_entry, bg=T["field"], hover=T["field_hover"],
                               fg=T["muted"], font_size=8, padx=8, pady=3)
        self.ai_model = tk.StringVar()
        self.aim_row = self._dropdown(c, "Model", self.ai_model, [], None)
        self.notes_var = tk.StringVar(value="custom" if notes_custom() else "default")
        self.notes_row = self._dropdown(c, "Notes style", self.notes_var,
                                        [("default", "Default  ·  summary, topics, next steps"),
                                         ("custom", "Custom instructions…")], self._notes_changed)
        self.notes_edit = Pill(self.notes_row, "Edit…", self._edit_notes, bg=T["field"], hover=T["field_hover"],
                               padx=10, pady=5)
        self.notes_edit.pack(side="right", padx=(S(6), 0))

        # --- meeting
        c = self._card(f, "Meeting")
        self.title_e = self._entry(c, "Title", args.title or "Meeting")
        self.type_var = tk.StringVar(value="inperson" if (args.mic_only or st.get("mic_only", False)) else "online")
        self.type_var_row = self._dropdown(c, "Type", self.type_var,
                                           [("online", "Online  ·  Teams, Zoom, … (mic + meeting audio)"),
                                            ("inperson", "In person  ·  my microphone only")], None)
        self.ctx_box = tk.Frame(c, bg=T["card"]); self.ctx_box.pack(fill="x")   # hidden without an AI
        self.ctx_e = self._entry(self.ctx_box, "Context", args.context or "", browse=True)
        tk.Label(c, text=f"Saved to {args.out}", bg=T["card"], fg=T["faint"], font=(FONT, 8), anchor="w",
                 justify="left", wraplength=S(420)).pack(fill="x", padx=(S(84), 0), pady=(S(4), 0))

        bot = self.bot
        self.start_btn = Pill(bot, "Start meeting", self.start, bg=T["text"], fg=T["bg"], hover="#ffffff",
                              font_size=10, bold=True, padx=18, pady=8)
        self.start_btn.pack(side="right")
        self.msg = tk.Label(bot, bg=T["bg"], fg=T["danger"], font=(FONT, 8), anchor="w", justify="left",
                            wraplength=S(280))
        self.msg.pack(side="left", fill="x", expand=True)

        self.model_path = find_ultra_model()
        self.diar_path = find_diar_model()
        self.key = get_api_key(self.prov.get()) if self.prov.get() in PROVIDERS else None
        self._refresh()
        root.protocol("WM_DELETE_WINDOW", self._close)
        root.after(100, self._pump)

    # helpers
    def _card(self, parent, title, sub=None):
        T, S = THEME, self.S
        tk.Label(parent, text=title, bg=T["bg"], fg=T["title"], font=(FONT, 11), anchor="w").pack(
            fill="x", pady=(S(10), S(3)))
        outer = tk.Frame(parent, bg=T["border"]); outer.pack(fill="x")
        c = tk.Frame(outer, bg=T["card"]); c.pack(fill="x", padx=1, pady=1)
        inner = tk.Frame(c, bg=T["card"]); inner.pack(fill="x", padx=S(14), pady=(S(6), S(10)))
        if sub:
            tk.Label(inner, text=sub, bg=T["card"], fg=T["faint"], font=(FONT, 8), anchor="w").pack(
                fill="x", pady=(0, S(4)))
        return inner

    def _row(self, parent, label):
        T, S = THEME, self.S
        row = tk.Frame(parent, bg=T["card"]); row.pack(fill="x", pady=(S(5), 0))
        tk.Label(row, text=label, bg=T["card"], fg=T["muted"], font=(FONT, 9), anchor="w", width=11).pack(side="left")
        return row

    def _dropdown(self, parent, label, var, options, command, placeholder="Choose…"):
        row = self._row(parent, label)
        dd = Dropdown(row, var, options, command=command, placeholder=placeholder, scale=self.scale)
        dd.pack(side="left", fill="x", expand=True)
        row.dropdown = dd
        return row

    def _note(self, parent):
        T, S = THEME, self.S
        lbl = tk.Label(parent, bg=T["card"], fg=T["muted"], font=(FONT, 8), anchor="w", justify="left",
                       wraplength=S(420))
        lbl.pack(fill="x", pady=(S(2), S(1)), padx=(S(84), 0))
        return lbl

    def _entry(self, parent, label, value, browse=False, hint=None):
        T, S = THEME, self.S
        row = self._row(parent, label)
        e = tk.Entry(row, bg=T["field"], fg=T["text"], bd=0, font=(FONT, 10), insertbackground=T["text"],
                     highlightthickness=1, highlightbackground=T["border"], highlightcolor=T["muted"])
        e.insert(0, value)
        e.pack(side="left", fill="x", expand=True, ipady=S(5))
        if browse:
            def pick():
                from tkinter import filedialog
                d = filedialog.askdirectory(parent=self.root, title="Choose project folder",
                                            initialdir=str(context_root() or "") or None)
                if d:
                    e.delete(0, "end"); e.insert(0, d)
            Pill(row, "Browse…", pick, bg=T["field"], hover=T["field_hover"], font_size=8, padx=8, pady=5,
                 tip="Optional project folder (.pdf .docx .md .txt) the AI may use").pack(side="left", padx=(S(6), 0))
        if hint:
            tk.Label(parent, text=hint, bg=T["card"], fg=T["faint"], font=(FONT, 8), anchor="w").pack(
                fill="x", padx=(S(84), 0), pady=(S(2), 0))
        return e

    def _show_key_entry(self):
        self.key_change.pack_forget()
        self.key_entry.pack(side="left", fill="x", expand=True, ipady=self.S(5), padx=(self.S(84), 0))
        self.key_btn.pack(side="left", padx=(self.S(6), 0))
        self.key_entry.focus_set()

    def _prov_changed(self):
        p = self.prov.get()
        self.ai_model.set("")
        self.key = get_api_key(p) if p in PROVIDERS else None
        self.key_entry.delete(0, "end")
        self.msg.config(text="")
        self._refresh()

    def _notes_changed(self):
        if self.notes_var.get() == "custom":
            self._edit_notes()
        else:
            (APP_DATA / "notes_prompt.md").unlink(missing_ok=True)      # back to the default instructions

    def _edit_notes(self):
        notes_editor(self.root, self.scale,
                     on_done=lambda: self.notes_var.set("custom" if notes_custom() else "default"))

    def _refresh(self):
        T, S = THEME, self.S
        busy = getattr(self, "_downloading", False)
        mode = self.speech.get()
        name, desc = SPEECH_MODES[mode]
        missing = speech_missing(mode)
        if not busy:
            self.bar.pack_forget()
            if not missing:
                self.model_lbl.config(text=f"✓  {name} ready", fg=T["me"])
                self.dl_btn.pack_forget()
            else:
                n, _, size = missing[0]
                self.model_lbl.config(text="Needs a one-time download.", fg=T["muted"])
                self.dl_btn.config(text=f"Download {n} ({size})")
                self.dl_btn.pack(side="left", padx=(S(84), 0), pady=(0, S(4)))
        if self.diar_var.get() == "off":
            self.diar_lbl.config(text="Everyone on the other side is shown as \"Them\".", fg=T["faint"])
            self.diar_btn.pack_forget()
        elif self.diar_path:
            self.diar_lbl.config(text="✓  Speaker model ready · click a label later to name a person", fg=T["me"])
            self.diar_btn.pack_forget()
        else:
            self.diar_lbl.config(text="Needs a one-time download.", fg=T["muted"])
            self.diar_btn.pack(anchor="w", padx=(S(84), 0), pady=(0, S(4)), after=self.diar_lbl)
        p = self.prov.get()
        for w in (self.key_entry, self.key_btn, self.key_change):
            w.pack_forget()
        if p in AI_MODELS:
            opts = AI_MODELS[p]
            if self.ai_model.get() not in opts:
                saved = load_ui_settings().get(f"{p}_model")
                self.ai_model.set(saved if saved in opts else next(iter(opts)))
            self.aim_row.dropdown.set_options([(k, label) for k, (label, _, _) in opts.items()])
            self.key_row.pack(fill="x", after=self.key_lbl)
            self.aim_row.pack(fill="x", pady=(S(6), 0), after=self.key_row)
            self.notes_row.pack(fill="x", pady=(S(6), 0), after=self.aim_row)
            self.ctx_box.pack(fill="x", after=self.type_var_row)
        else:
            self.key_row.pack_forget(); self.aim_row.pack_forget(); self.notes_row.pack_forget()
            self.ctx_box.pack_forget()
        if p in PROVIDERS:
            info = PROVIDERS[p]
            if self.key:
                self.key_lbl.config(text=f"✓  {info['label']} key saved (…{self.key[-4:]})", fg=T["me"])
                self.key_change.pack(side="left", padx=(S(84), 0))
            else:
                self.key_lbl.config(text=f"Paste your API key ({info['hint']}) · get one at "
                                         f"{info['url'].split('//')[1].split('/')[0]}", fg=T["muted"])
                self._show_key_entry()
        elif p == "none":
            self.key_lbl.config(text="Record, transcribe and copy the transcript. Questions, recap and notes are "
                                     "hidden. You can add a key later.", fg=T["muted"])
        else:
            self.key_lbl.config(text="Choose an AI, or None for transcript only.", fg=T["muted"])

    def download(self):
        """Download every model the chosen speech mode still needs, one after the other."""
        T = THEME
        if getattr(self, "_downloading", False):
            return
        missing = speech_missing(self.speech.get())
        if not missing:
            return
        self._downloading = True
        self.dl_btn.pack_forget()
        self.bar.pack(fill="x", expand=True, padx=(self.S(84), 0), pady=(self.S(2), self.S(4)))
        self.model_lbl.config(text="Downloading… 0%", fg=T["muted"])

        def run():
            try:
                for name, url, _ in missing:
                    path = download_ultra(lambda d, t, n=name: self.q.put(("prog", (d, t, n))), self.cancel, url=url)
                self.q.put(("model", path))
            except Exception as e:
                self.q.put(("dlerr", str(e)))
        threading.Thread(target=run, daemon=True).start()

    def download_diar(self):
        self.diar_btn.pack_forget()
        self.diar_lbl.config(text="Downloading speaker model… 0%", fg=THEME["muted"])

        def run():
            try:
                path = download_ultra(lambda d, t: self.q.put(("dprog", (d, t))), self.cancel, url=DIAR_URL)
                self.q.put(("dmodel", path))
            except Exception as e:
                self.q.put(("dderr", str(e)))
        threading.Thread(target=run, daemon=True).start()

    def save_key(self):
        key = self.key_entry.get().strip()
        if not key:
            return
        prov = self.prov.get()
        if prov not in PROVIDERS:
            return
        self.key_lbl.config(text="Checking key…", fg=THEME["muted"])

        def run():
            err = check_api_key(key, prov)
            self.q.put(("key", (key, err, prov)))
        threading.Thread(target=run, daemon=True).start()

    def _pump(self):
        T = THEME
        try:
            while True:
                kind, p = self.q.get_nowait()
                if kind == "prog":
                    d, t, n = p
                    pct = d / t if t else 0
                    self.model_lbl.config(text=f"Downloading {n}… {pct:.0%}  ({d / 1e6:.0f} / {t / 1e6:.0f} MB)")
                    w = self.bar.winfo_width()
                    self.bar.delete("all")
                    self.bar.create_rectangle(0, 0, int(w * pct), self.S(6), fill=T["text"], width=0)
                elif kind == "model":
                    self._downloading = False
                    self.model_path = find_ultra_model()
                    self._refresh()
                elif kind == "dprog":
                    d, t = p
                    self.diar_lbl.config(text=f"Downloading speaker model… {d / t if t else 0:.0%}")
                elif kind == "dmodel":
                    self.diar_path = p
                    self._refresh()
                elif kind == "dderr":
                    self.diar_lbl.config(text=f"Download failed: {p}", fg=T["danger"])
                    self.diar_btn.pack(anchor="w", padx=(self.S(84), 0), pady=(0, self.S(4)), after=self.diar_lbl)
                elif kind == "dlerr":
                    self._downloading = False
                    self._refresh()
                    self.model_lbl.config(text=f"Download failed: {p}\nBlocked network? Put the .gguf file into "
                                               f"the models folder next to the app.", fg=T["danger"])
                elif kind == "key":
                    key, err, prov = p
                    if err:
                        self.key_lbl.config(text=err, fg=T["danger"])
                    else:
                        save_api_key(key, prov)
                        if prov == self.prov.get():
                            self.key = key
                        self.key_entry.delete(0, "end")
                        self._refresh()
        except queue.Empty:
            pass
        if self.f.winfo_exists():
            self.root.after(100, self._pump)

    def start(self):
        global TRANSCRIPT_ONLY
        if speech_missing(self.speech.get()):
            self.msg.config(text="Download the speech model first.")
            return
        prov = self.prov.get()
        if prov not in ("claude", "openai", "none"):
            self.msg.config(text="Choose Claude, OpenAI or 'No key'.")
            return
        if prov in PROVIDERS and not self.key:
            self.msg.config(text=f"Add your {PROVIDERS[prov]['label']} key first, or choose 'No key'.")
            return
        save_ui_settings(ai_provider=prov, speech=self.speech.get())
        if prov in AI_MODELS:
            save_ui_settings(**{f"{prov}_model": self.ai_model.get()})
        TRANSCRIPT_ONLY = prov == "none"
        self.cancel.set()
        title = self.title_e.get().strip() or "Meeting"
        ctx = self.ctx_e.get().strip() or None
        mic_only = self.type_var.get() == "inperson"
        save_ui_settings(diarize=self.diar_var.get() == "on")
        diarize = self.diar_var.get() == "on" and bool(self.diar_path)
        self.root.unbind_all("<MouseWheel>")
        self.wrap.destroy()
        self.root.protocol("WM_DELETE_WINDOW", lambda: None)
        self.on_start(title, ctx, mic_only, diarize)

    def _close(self):
        self.cancel.set()
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser(description=f"Meeting Copilot {APP_VERSION}: live transcription + optional AI assistant")
    ap.add_argument("--context", help="Folder with project files (.md .txt .docx .pdf)")
    ap.add_argument("--out", default=str(DEFAULT_OUT), help="Where to save audio, transcript & summary")
    ap.add_argument("--title", help="Meeting title for file names (skips the setup screen when all is ready)")
    ap.add_argument("--mic-only", action="store_true", help="Only record microphone (in-person meetings)")
    ap.add_argument("--speaker", help="Part of the output device name Teams/Zoom plays to (default: Windows default)")
    ap.add_argument("--mic", help="Part of the microphone name (default: Windows default)")
    ap.add_argument("--no-speakers", action="store_true", help="Turn speaker detection off")
    ap.add_argument("--no-ai", action="store_true", help="Transcript only for this run (no AI assistant)")
    ap.add_argument("--setup", action="store_true", help="Show the setup screen (model, key, speaker detection)")
    ap.add_argument("--list-devices", action="store_true", help="List audio devices and exit")
    ap.add_argument("--background", action="store_true", help="Start minimized and wait for a meeting (autostart)")
    ap.add_argument("--restart", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--retranscribe", metavar="WAV", help="Re-transcribe a saved meeting (give one of its _audio_*.wav files)")
    args = ap.parse_args()

    # logs: never crash on odd characters; the packaged app (no console) writes them to a file
    if sys.stdout is None:          # packaged .exe or pythonw.exe: no console -> log file
        APP_DATA.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = open(APP_DATA / "log.txt", "a", encoding="utf-8", buffering=1)
        print(f"\n===== {dt.datetime.now():%Y-%m-%d %H:%M} =====")
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except Exception:
            pass

    if args.list_devices:
        list_devices()
        return

    if args.retranscribe:
        tracks, stem = find_tracks(args.retranscribe)
        lines = retranscribe_tracks(tracks)
        src = Path(args.retranscribe)
        sub = output_subdirs()
        folder = src.parent.parent / sub["tx"] if src.parent.name == sub["audio"] else src.parent
        folder.mkdir(parents=True, exist_ok=True)
        out = folder / f"{stem}_transcript_retranscribed.txt"
        out.write_text("\n".join(merge_paragraphs(lines)), encoding="utf-8")
        print(f"Saved {out}")
        return

    if sys.platform == "win32":
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)   # crisp text on high-DPI screens
        except Exception:
            pass
        try:   # own taskbar identity, so Windows shows our logo instead of Python's
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("MeetingCopilot.App")
        except Exception:
            pass
        # one window at a time: a second start (e.g. autostart + double-click) brings the first one forward
        global _INSTANCE_MUTEX
        _INSTANCE_MUTEX = ctypes.windll.kernel32.CreateMutexW(None, False, "MeetingCopilot.SingleInstance")
        if ctypes.windll.kernel32.GetLastError() == 183:                  # ERROR_ALREADY_EXISTS
            if args.restart or args.setup:                                # handed over by the old window: wait for it
                ctypes.windll.kernel32.WaitForSingleObject(_INSTANCE_MUTEX, 15000)
            else:
                hwnd = ctypes.windll.user32.FindWindowW("TkTopLevel", APP_NAME)
                if hwnd:
                    ctypes.windll.user32.ShowWindow(hwnd, 9)
                    ctypes.windll.user32.SetForegroundWindow(hwnd)
                print("[start] already running")
                return
        else:
            ctypes.windll.kernel32.WaitForSingleObject(_INSTANCE_MUTEX, 0)  # own it until this process ends

    root = tk.Tk()
    root.iconphoto(True, *[tk.PhotoImage(data=make_logo(n)) for n in (256, 64, 48, 32, 16)])
    set_window_icon(root)

    def launch(title, context, mic_only, diarize=None, armed=False, background=False):
        if diarize is None:
            diarize = load_ui_settings().get("diarize", True) and bool(find_diar_model())
        diarize = diarize and not args.no_speakers
        save_ui_settings(mic_only=mic_only)
        print(f"[open] {title}" + (" · speaker detection" if diarize else ""))
        App(root, context, args.out, title, mic_only, args.mic, args.speaker, diarize=diarize, armed=armed,
            background=background)

    global TRANSCRIPT_ONLY
    prov = ai_provider()
    if prov == "none":
        TRANSCRIPT_ONLY = True
    key_ok = TRANSCRIPT_ONLY or (prov in PROVIDERS and bool(get_api_key(prov)))
    ready = speech_model_ready() and key_ok
    if args.title and ready:                       # scripted start: record right away
        launch(args.title, args.context, args.mic_only)
    elif ready and not args.setup:                 # normal start: overlay opens ready, ◉ records
        launch("Meeting", args.context, args.mic_only or load_ui_settings().get("mic_only", False), armed=True,
               background=args.background)
    else:
        Setup(root, args, launch)
    root.mainloop()


if __name__ == "__main__":
    main()
