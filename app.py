"""
BranchAI v3 — Multimodal Edge Banking Assistant
=================================================
Single Gemma 4 model handles ALL modalities: text, vision, AND audio.
No separate ASR model needed. One model, one device, zero cloud.

Capabilities demonstrated:
  1. Text conversation (natural language banking)
  2. Native audio understanding (Gemma 4 E4B/12B)
  3. Vision: ID verification (Aadhaar/PAN/Passport extraction)
  4. Vision: Document scanning (cheque/statement field extraction)
  5. RAG: Document-grounded Q&A (account details, product catalog, policies)
  6. Session analytics (summary, sentiment, performance metrics)

Usage:
    python app.py
    python app.py --model gemma4:e4b-it-qat --port 7860
"""

import gradio as gr
import ollama
import json
import time
import base64
import argparse
import uuid
import requests
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional
from pathlib import Path

from rag_engine import RAGEngine

# ─── Configuration ─────────────────────────────────────────────
DEFAULT_MODEL = "gemma4:e4b"
BANK_NAME = "National Digital Bank"
OLLAMA_BASE = "http://localhost:11434"

# Gemma 4 audio: supported on E2B, E4B, 12B (up to 30s)
# Audio is passed to Ollama the same way as images — via file path
# If native audio fails, falls back to faster-whisper, then text-only
AUDIO_CAPABLE_MODELS = ["e2b", "e4b", "12b"]

FLOW_STATES = {
    "WELCOME": "🟢 Welcome", "INTENT": "🔵 Intent captured",
    "ID_UPLOAD": "🟡 Awaiting ID", "ID_CONFIRMED": "✅ ID verified",
    "SERVICE": "💼 In service", "SUMMARY": "📋 Summary",
    "SIGNED_OUT": "⚪ Signed out",
}

# ─── Audio Backend ─────────────────────────────────────────────
ASR_MODE = "none"
_whisper = None

def init_audio(model_name: str) -> str:
    """Determine audio capability. Gemma 4 E2B/E4B/12B have native audio."""
    global ASR_MODE, _whisper
    if any(tag in model_name.lower() for tag in AUDIO_CAPABLE_MODELS):
        ASR_MODE = "native-gemma"
        print(f"✅ Audio: native Gemma 4 audio (model supports it)")
        return ASR_MODE
    # Fallback to faster-whisper
    try:
        from faster_whisper import WhisperModel
        try:
            _whisper = WhisperModel("base", device="cuda", compute_type="float16")
        except Exception:
            _whisper = WhisperModel("base", device="cpu", compute_type="int8")
        ASR_MODE = "faster-whisper"
        print(f"✅ Audio: faster-whisper fallback")
    except ImportError:
        ASR_MODE = "none"
        print(f"⚠️  Audio: disabled (text + vision only)")
    return ASR_MODE

def transcribe_with_whisper(audio_path: str) -> tuple[str, float]:
    """Fallback: transcribe audio using faster-whisper."""
    if not _whisper: return "", 0.0
    t0 = time.time()
    segments, _ = _whisper.transcribe(audio_path, beam_size=5)
    text = " ".join(seg.text for seg in segments).strip()
    return text, time.time() - t0


# ─── Session ───────────────────────────────────────────────────
@dataclass
class Session:
    id: str = ""
    state: str = "WELCOME"
    customer_name: str = ""
    id_type: str = ""
    id_number: str = ""
    id_dob: str = ""
    id_verified: bool = False
    intent: str = ""
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    messages: list = field(default_factory=list)
    extracted_id_info: dict = field(default_factory=dict)
    scanned_docs: list = field(default_factory=list)
    perf_log: list = field(default_factory=list)

    def reset(self):
        self.id = f"SESS-{uuid.uuid4().hex[:8].upper()}"
        self.state = "WELCOME"
        self.customer_name = self.id_type = self.id_number = self.id_dob = self.intent = ""
        self.id_verified = False
        self.start_time = datetime.now()
        self.end_time = None
        self.messages, self.extracted_id_info, self.scanned_docs, self.perf_log = [], {}, [], []

    def status_text(self) -> str:
        elapsed = ""
        if self.start_time:
            s = (datetime.now() - self.start_time).seconds
            elapsed = f"{s // 60}m {s % 60}s"
        masked = ("X" * (len(self.id_number) - 4) + self.id_number[-4:]) if self.id_number else "—"
        return "\n\n".join([
            f"**Session:** `{self.id}`", f"**State:** {FLOW_STATES.get(self.state, self.state)}",
            f"**Customer:** {self.customer_name or '—'}",
            f"**ID:** {masked} {'✅' if self.id_verified else ''}",
            f"**Intent:** {self.intent or '—'}", f"**Duration:** {elapsed or '—'}",
        ])


# ─── Prompts ───────────────────────────────────────────────────
def system_prompt(state, session, rag_ctx=""):
    base = f"""You are BranchAI, the on-premise virtual banking assistant at {BANK_NAME}.
You run entirely on edge hardware — no data leaves this device. Be warm, professional, concise (2-3 sentences).
Never reveal you are an LLM. Current time: {datetime.now().strftime('%d %B %Y, %I:%M %p')}
"""
    rag_block = f"\nUse this bank knowledge to answer. Cite specific numbers and rates.\n---\n{rag_ctx}\n---\n" if rag_ctx else ""
    ctx = {
        "WELCOME": "Greet the customer. Ask how you can help. Mention: account inquiries, loans, FDs, cards, transfers.",
        "INTENT": "Confirm the intent, then say you need to verify identity. Ask for ID (Aadhaar/PAN/Passport/DL).",
        "ID_UPLOAD": "Politely remind the customer to scan their ID using the camera panel.",
        "ID_CONFIRMED": f"ID verified: {session.customer_name} ({session.id_type}). Warmly confirm and help with: {session.intent}.",
        "SERVICE": f"Helping: {session.intent}. Customer: {session.customer_name}.\n{rag_block}Provide detailed help. Ask if anything else needed.",
        "SUMMARY": f"Thank {session.customer_name}, wish them well.",
    }
    return base + "\n" + ctx.get(state, "")

ID_PROMPT = """Analyze this identity document. Return ONLY valid JSON:
{"document_type":"Aadhaar/PAN/Passport/DL/Other","full_name":"","id_number":"","date_of_birth":"","gender":"","address":"","confidence":"HIGH/MEDIUM/LOW","issues":""}
If NOT an ID, set document_type to "INVALID"."""

DOC_PROMPT = """Analyze this banking document (cheque, statement, loan agreement, or other).
Extract ALL visible fields as JSON:
{"document_type":"cheque/statement/loan_agreement/other","fields":{"amount":"","date":"","payee":"","payer":"","account_number":"","bank_name":"","micr_code":"","ifsc":"","reference":""},"summary":"one-line description","confidence":"HIGH/MEDIUM/LOW"}
Only include fields that are actually visible. Set missing fields to empty strings."""

AUDIO_PROMPT = """The customer just spoke to you. Listen to their audio message carefully.
Understand what they said and respond as BranchAI, the virtual banking assistant.
If they stated an intent (e.g. loan inquiry, account balance, etc.), acknowledge it clearly."""


# ─── Engine ────────────────────────────────────────────────────
class BranchAI:
    def __init__(self, model=DEFAULT_MODEL, docs_dir="docs"):
        self.model = model
        self._check_ollama()
        self.rag = RAGEngine(docs_dir=docs_dir)
        n = self.rag.index()
        if n > 0: print(f"📚 RAG: {n} chunks indexed")

    def _check_ollama(self):
        try:
            models = ollama.list()
            names = [m.model for m in models.models] if hasattr(models, "models") else []
            found = any(self.model in n for n in names)
            print(f"{'✅' if found else '⚠️'} Model '{self.model}' {'ready' if found else 'not found'}")
            if not found: print(f"   Pull: ollama pull {self.model}")
        except Exception as e:
            print(f"❌ Ollama connection failed: {e}\n   Run: ollama serve")

    def _chat(self, messages, images=None) -> tuple[str, float, int]:
        t0 = time.time()
        try:
            if images:
                msgs = [m.copy() for m in messages]
                msgs[-1]["images"] = images
                resp = ollama.chat(model=self.model, messages=msgs)
            else:
                resp = ollama.chat(model=self.model, messages=messages)
            lat = time.time() - t0
            txt = resp["message"]["content"]
            tok = resp.get("eval_count", len(txt.split()))
            return txt, lat, tok
        except Exception as e:
            return f"⚠️ Error: {e}", time.time() - t0, 0

    def _parse_json(self, text):
        """Extract JSON from model response, handling markdown fences."""
        cleaned = text.strip()
        if cleaned.startswith("```"):
            cleaned = "\n".join(cleaned.split("\n")[1:])
        if cleaned.endswith("```"):
            cleaned = cleaned.rsplit("```", 1)[0]
        try:
            return json.loads(cleaned.strip())
        except json.JSONDecodeError:
            s, e = text.find("{"), text.rfind("}") + 1
            if s >= 0 and e > s:
                try: return json.loads(text[s:e])
                except: pass
            return {"error": "parse_failed", "raw": text[:200]}

    # ── Audio processing ───────────────────────────────────────
    def process_audio(self, audio_path, session):
        """Process audio: native Gemma 4 audio or whisper fallback."""
        if not audio_path:
            return "", "", 0.0

        if ASR_MODE == "native-gemma":
            # Native: send audio directly to Gemma 4 as media input
            t0 = time.time()
            try:
                sys_msg = {"role": "system", "content": system_prompt(session.state, session)}
                user_msg = {"role": "user", "content": AUDIO_PROMPT}
                # Pass audio file path via images param (Ollama handles media routing)
                msgs = [sys_msg] + session.messages[-10:] + [user_msg]
                msgs[-1]["images"] = [audio_path]
                resp = ollama.chat(model=self.model, messages=msgs)
                lat = time.time() - t0
                response = resp["message"]["content"]
                return "(native audio processed)", response, lat
            except Exception as e:
                print(f"⚠️ Native audio failed: {e}, trying whisper fallback")
                # Fall through to whisper

        if ASR_MODE == "faster-whisper" or (ASR_MODE == "native-gemma"):
            text, asr_lat = transcribe_with_whisper(audio_path)
            if text:
                return text, "", asr_lat
            return "", "", 0.0

        return "", "", 0.0

    # ── Vision: ID verification ────────────────────────────────
    def verify_id(self, image_path, session) -> tuple[dict, float]:
        msgs = [
            {"role": "system", "content": "Document analysis system. Respond only with JSON."},
            {"role": "user", "content": ID_PROMPT},
        ]
        text, lat, _ = self._chat(msgs, images=[image_path])
        data = self._parse_json(text)

        if data.get("document_type", "").upper() not in ("INVALID", "ERROR", ""):
            session.customer_name = data.get("full_name", "")
            session.id_type = data.get("document_type", "")
            session.id_number = data.get("id_number", "").replace(" ", "")
            session.id_dob = data.get("date_of_birth", "")
            session.extracted_id_info = data
            session.id_verified = True
            session.state = "ID_CONFIRMED"
        return data, lat

    # ── Vision: Document scanning ──────────────────────────────
    def scan_document(self, image_path, session) -> tuple[dict, float]:
        msgs = [
            {"role": "system", "content": "Banking document analysis system. Respond only with JSON."},
            {"role": "user", "content": DOC_PROMPT},
        ]
        text, lat, _ = self._chat(msgs, images=[image_path])
        data = self._parse_json(text)
        if "error" not in data:
            session.scanned_docs.append(data)
        return data, lat

    # ── Conversation with RAG ──────────────────────────────────
    def process_message(self, user_msg, session) -> tuple[str, bool]:
        session.messages.append({"role": "user", "content": user_msg})

        rag_used = False
        rag_ctx = ""
        if session.state in ("SERVICE", "ID_CONFIRMED") and self.rag.indexed:
            rag_ctx = self.rag.get_context(user_msg, top_k=3, max_chars=2000)
            rag_used = bool(rag_ctx)

        sys_msg = {"role": "system", "content": system_prompt(session.state, session, rag_ctx)}
        llm_msgs = [sys_msg] + session.messages[-20:]
        response, lat, tok = self._chat(llm_msgs)

        session.messages.append({"role": "assistant", "content": response})
        tps = tok / lat if lat > 0 else 0
        session.perf_log.append({"latency": round(lat, 2), "tokens": tok, "tps": round(tps, 1), "rag": rag_used})

        # State transitions
        if session.state == "WELCOME": session.state = "INTENT"
        elif session.state == "INTENT": session.intent = user_msg[:120]; session.state = "ID_UPLOAD"
        elif session.state == "ID_CONFIRMED": session.state = "SERVICE"

        return response, rag_used

    # ── Summary ────────────────────────────────────────────────
    def generate_summary(self, session) -> tuple[str, float]:
        session.state = "SUMMARY"
        convo = "\n".join(f"{'Customer' if m['role']=='user' else 'AI'}: {m['content']}" for m in session.messages)

        avg_lat = avg_tps = 0
        rag_count = 0
        if session.perf_log:
            avg_lat = sum(p["latency"] for p in session.perf_log) / len(session.perf_log)
            avg_tps = sum(p["tps"] for p in session.perf_log) / len(session.perf_log)
            rag_count = sum(1 for p in session.perf_log if p.get("rag"))

        prompt = f"""Generate this session summary exactly:

## Session summary — {BANK_NAME}
| Field | Value |
|---|---|
| Session | {session.id} |
| Date | {session.start_time.strftime('%d %B %Y, %I:%M %p') if session.start_time else ''} |
| Customer | {session.customer_name} |
| ID | {session.id_type} ({'Verified' if session.id_verified else 'Not verified'}) |
| Intent | {session.intent} |
| Documents scanned | {len(session.scanned_docs)} |

### Conversation summary
(3-4 sentences)

### Sentiment
(Positive/Neutral/Negative with reason)

### Next steps
(2-3 items)

### Edge metrics
| Metric | Value |
|---|---|
| Interactions | {len(session.perf_log)} |
| Avg latency | {avg_lat:.2f}s |
| Avg tokens/s | {avg_tps:.1f} |
| RAG lookups | {rag_count} |
| Model | {self.model} |
| Audio mode | {ASR_MODE} |
| Processing | 100% on-device |

*No data transmitted externally.*

Conversation:\n{convo}"""

        msgs = [{"role": "system", "content": "Banking analyst. Generate the summary as requested."},
                {"role": "user", "content": prompt}]
        resp, lat, _ = self._chat(msgs)
        session.end_time = datetime.now()
        return resp, lat


# ─── Gradio UI ─────────────────────────────────────────────────
def build_ui(engine):
    THEME = gr.themes.Base(
        primary_hue=gr.themes.Color(
            c50="#EBF0FA", c100="#D6E0F5", c200="#ADBEEB", c300="#849CE0",
            c400="#5B7AD6", c500="#1B3A6B", c600="#162F56", c700="#102340",
            c800="#0B182B", c900="#050C15", c950="#030711"),
        secondary_hue="slate", neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"])

    CSS = """
    .hdr{background:linear-gradient(135deg,#1B3A6B,#0B182B);color:#fff;padding:20px 28px;border-radius:12px;margin-bottom:12px}
    .hdr h1{margin:0;font-size:1.6em;font-weight:700} .hdr p{margin:4px 0 0;opacity:.8;font-size:.9em}
    .badge{display:inline-block;border-radius:6px;padding:4px 10px;font-size:.82em;font-weight:600;margin:2px}
    .b-edge{background:#fef3c7;color:#92400e} .b-perf{background:#ecfdf5;color:#065f46}
    .b-rag{background:#ede9fe;color:#5b21b6} .b-audio{background:#e0f2fe;color:#075985}
    .status{background:#f8fafc;border:1px solid #e2e8f0;border-radius:10px;padding:16px;font-size:.9em}
    footer{display:none!important}
    """

    def init(): s = Session(); s.reset(); return s

    with gr.Blocks(title="BranchAI v3") as app:
        ss = gr.State(init)

        rag_st = engine.rag.status()
        gr.HTML(f"""<div class="hdr">
            <h1>🏦 BranchAI v3 — Multimodal Edge Assistant</h1>
            <p>{BANK_NAME} · {engine.model}
            · <span class="badge b-edge">🔒 100% on-device</span>
            · <span class="badge b-rag">📚 {rag_st}</span>
            · <span class="badge b-audio">🎤 {ASR_MODE}</span></p></div>""")

        with gr.Row():
            # ═══ LEFT: Chat + Voice ═══
            with gr.Column(scale=6):
                chat = gr.Chatbot(label="Conversation", height=480)

                with gr.Row():
                    msg = gr.Textbox(placeholder="Type your message…", show_label=False, scale=6, container=False)
                    send = gr.Button("Send ➤", variant="primary", scale=1)

                if ASR_MODE != "none":
                    with gr.Accordion("🎤 Voice input" + (" (native Gemma 4)" if ASR_MODE == "native-gemma" else " (whisper)"), open=False):
                        audio = gr.Audio(sources=["microphone"], type="filepath", label="Record (max 30s)")
                        voice_btn = gr.Button("🎤 Send voice", variant="secondary")
                        voice_st = gr.Markdown("")

            # ═══ RIGHT: Scanner + Status ═══
            with gr.Column(scale=4):
                status = gr.Markdown("", elem_classes=["status"])
                perf = gr.Markdown("")

                gr.Markdown("### 📷 Scanner")
                cam = gr.Image(sources=["webcam", "upload"], type="filepath", label="Camera / upload", height=200)
                with gr.Row():
                    id_btn = gr.Button("🪪 Verify ID", variant="secondary", size="sm")
                    doc_btn = gr.Button("📄 Scan document", variant="secondary", size="sm")
                scan_result = gr.Markdown("")

                gr.Markdown("---")
                with gr.Row():
                    new_btn = gr.Button("🔄 New", size="sm")
                    sum_btn = gr.Button("📋 Summary", variant="primary", size="sm")
                summary = gr.Markdown("")

        # ── Handlers ──
        def on_start(ss):
            ss.reset()
            welcome = engine.process_message("Hello", ss)[0]
            return [{"role": "assistant", "content": welcome}], ss, ss.status_text(), _perf(ss), "", "", None

        def on_send(txt, ch, ss):
            if not txt.strip(): return "", ch, ss, ss.status_text(), _perf(ss)
            ch = ch + [{"role": "user", "content": txt}]
            resp, rag = engine.process_message(txt, ss)
            badge = " 📚" if rag else ""
            ch = ch + [{"role": "assistant", "content": resp + badge}]
            return "", ch, ss, ss.status_text(), _perf(ss)

        def on_voice(aud, ch, ss):
            if not aud: return "", ch, ss, ss.status_text(), _perf(ss), "⚠️ No audio."
            transcript, native_resp, lat = engine.process_audio(aud, ss)

            if native_resp:
                # Native Gemma audio — model directly responded
                ss.messages.append({"role": "user", "content": "[voice message]"})
                ss.messages.append({"role": "assistant", "content": native_resp})
                ss.perf_log.append({"latency": round(lat, 2), "tokens": 0, "tps": 0, "rag": False})
                ch = ch + [{"role": "user", "content": "🎤 [voice message]"},
                           {"role": "assistant", "content": native_resp}]
                if ss.state == "WELCOME": ss.state = "INTENT"
                return "", ch, ss, ss.status_text(), _perf(ss), f"✅ Native audio processed in {lat:.1f}s"
            elif transcript:
                # Whisper fallback — got transcript, now chat
                ch = ch + [{"role": "user", "content": f"🎤 {transcript}"}]
                resp, rag = engine.process_message(transcript, ss)
                ch = ch + [{"role": "assistant", "content": resp}]
                return "", ch, ss, ss.status_text(), _perf(ss), f"✅ Transcribed ({lat:.1f}s): *\"{transcript}\"*"
            return "", ch, ss, ss.status_text(), _perf(ss), "⚠️ Audio processing failed."

        def on_id(img, ch, ss):
            if not img: return ch, ss, ss.status_text(), "⚠️ Capture or upload an image.", _perf(ss)
            data, lat = engine.verify_id(img, ss)
            if ss.id_verified:
                res = f"✅ **Verified** ({lat:.1f}s)\n\n"
                for k in ("full_name", "document_type", "id_number", "date_of_birth", "gender", "confidence"):
                    res += f"| **{k.replace('_',' ').title()}** | {data.get(k,'—')} |\n"
                resp = engine.process_message(f"[ID verified: {ss.customer_name}, {ss.id_type}]", ss)[0]
                ch = ch + [{"role": "assistant", "content": f"🔍 *Scanned in {lat:.1f}s*"},
                           {"role": "assistant", "content": resp}]
            else:
                res = f"❌ **Failed** ({lat:.1f}s)\n{data.get('issues','Unknown')}"
            ss.perf_log.append({"latency": round(lat, 2), "tokens": 0, "tps": 0, "rag": False})
            return ch, ss, ss.status_text(), res, _perf(ss)

        def on_doc(img, ch, ss):
            if not img: return ch, ss, ss.status_text(), "⚠️ Capture or upload a document.", _perf(ss)
            data, lat = engine.scan_document(img, ss)
            if "error" not in data:
                res = f"📄 **{data.get('document_type','Document').title()}** ({lat:.1f}s)\n\n"
                res += f"*{data.get('summary','Document scanned')}*\n\n"
                fields = data.get("fields", {})
                for k, v in fields.items():
                    if v: res += f"| **{k.replace('_',' ').title()}** | {v} |\n"
                # Inject into conversation context
                summary = data.get("summary", "")
                field_text = ", ".join(f"{k}: {v}" for k, v in fields.items() if v)
                resp = engine.process_message(f"[Scanned document: {summary}. Fields: {field_text}]", ss)[0]
                ch = ch + [{"role": "assistant", "content": f"📄 *Document scanned in {lat:.1f}s*"},
                           {"role": "assistant", "content": resp}]
            else:
                res = f"⚠️ Scan failed ({lat:.1f}s)"
            ss.perf_log.append({"latency": round(lat, 2), "tokens": 0, "tps": 0, "rag": False})
            return ch, ss, ss.status_text(), res, _perf(ss)

        def on_summary(ch, ss):
            if not ss.messages: return ch, ss, "⚠️ No conversation yet."
            text, lat = engine.generate_summary(ss)
            ss.state = "SIGNED_OUT"
            ch = ch + [{"role": "assistant", "content": "📋 Session summary generated. Thank you for visiting! 🙏"}]
            return ch, ss, text

        def _perf(ss):
            if not ss.perf_log: return ""
            p = ss.perf_log[-1]
            rag_tag = ' <span class="badge b-rag">📚 RAG</span>' if p.get("rag") else ""
            return (f'<span class="badge b-perf">⚡ {p["latency"]:.1f}s</span> '
                    f'<span class="badge b-perf">🔤 {p["tps"]:.0f} tok/s</span> '
                    f'<span class="badge b-perf">📊 {len(ss.perf_log)} calls</span>{rag_tag}')

        # ── Wiring ──
        send.click(on_send, [msg, chat, ss], [msg, chat, ss, status, perf])
        msg.submit(on_send, [msg, chat, ss], [msg, chat, ss, status, perf])
        id_btn.click(on_id, [cam, chat, ss], [chat, ss, status, scan_result, perf])
        doc_btn.click(on_doc, [cam, chat, ss], [chat, ss, status, scan_result, perf])
        sum_btn.click(on_summary, [chat, ss], [chat, ss, summary])
        new_btn.click(on_start, [ss], [chat, ss, status, perf, summary, scan_result, cam])

        if ASR_MODE != "none":
            voice_btn.click(on_voice, [audio, chat, ss],
                            [msg, chat, ss, status, perf, voice_st])

        app.load(on_start, [ss], [chat, ss, status, perf, summary, scan_result, cam])

    return app, THEME, CSS


# ─── Main ──────────────────────────────────────────────────────
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="BranchAI v3")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true")
    p.add_argument("--docs-dir", default="docs")
    a = p.parse_args()

    init_audio(a.model)

    print(f"\n{'='*60}")
    print(f"  BranchAI v3 — Multimodal Edge Banking Assistant")
    print(f"  Model : {a.model}")
    print(f"  Audio : {ASR_MODE}")
    print(f"  RAG   : {a.docs_dir}/")
    print(f"  Port  : {a.port}")
    print(f"{'='*60}\n")

    engine = BranchAI(model=a.model, docs_dir=a.docs_dir)
    ui, theme, css = build_ui(engine)
    ui.launch(server_port=a.port, share=a.share, server_name="127.0.0.1",
              theme=theme, css=css)
