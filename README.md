# BranchAI v3 — Multimodal Edge Banking Assistant

**One model. One device. Six capabilities. Zero cloud.**

A complete virtual branch assistant demo running 100% on-device using **Gemma 4 QAT** via Ollama on **NVIDIA Jetson Orin**. Gemma 4 handles text, vision, AND audio natively — no separate ASR model needed.

## What it does

| Capability | How | Model feature used |
|---|---|---|
| Natural conversation | Text chat | Gemma 4 text generation |
| Voice understanding | Mic input → direct comprehension | Gemma 4 native audio (E2B/E4B/12B) |
| ID verification | Camera scan → JSON extraction | Gemma 4 vision encoder |
| Document scanning | Cheque/statement → field extraction | Gemma 4 vision encoder |
| Account Q&A | RAG over bank docs → grounded answers | Nomic Embed + Gemma 4 |
| Session analytics | Auto-generated summary + metrics | Gemma 4 summarization |

## Quick start

```bash
# 1. Install Ollama + pull model
curl -fsSL https://ollama.com/install.sh | sh
ollama pull gemma4:e4b-it-qat        # 5GB, fits Jetson Orin Nano (8GB)
ollama pull nomic-embed-text          # for RAG embeddings

# 2. Install Python deps
pip install -r requirements.txt

# 3. Generate test IDs
python mock_id_generator.py --output-dir mock_ids

# 4. Run
python app.py
# → open http://localhost:7860
```

## Model selection

| Your hardware | Model | RAM | Command |
|---|---|---|---|
| Jetson Orin Nano (8GB) | E4B QAT | ~5GB | `ollama pull gemma4:e4b-it-qat` |
| Jetson Orin NX (16GB) | 12B QAT | ~7GB | `ollama pull gemma4:12b-it-qat` |
| RTX 3060 (12GB) | 12B QAT | ~7GB | `ollama pull gemma4:12b-it-qat` |
| RTX 4090 (24GB) | 26B QAT | ~15GB | `ollama pull gemma4:26b-a4b-it-qat` |

All three (E2B, E4B, 12B) support native audio. The 26B and 31B models are text+vision only.

## Demo flow (5 minutes)

1. **Greeting** — App loads, BranchAI greets the customer
2. **Voice intent** — Customer speaks into mic, Gemma 4 understands directly
3. **ID scan** — Customer shows Aadhaar/PAN to camera, fields extracted live
4. **Account Q&A** — RAG retrieves from bank docs, model cites specific numbers
5. **Document scan** — Customer shows cheque, fields extracted in real-time
6. **Summary** — Auto-generated report with sentiment + edge performance metrics

## Why Gemma 4 native audio matters

Previous versions required a separate Whisper model for speech-to-text. Gemma 4 E4B and 12B understand audio natively (up to 30 seconds), which means:

- **One model** handles all three modalities (text + vision + audio)
- **Less VRAM** — no second model competing for GPU memory
- **Simpler stack** — Ollama + one model tag, that's it
- **Better demo narrative** — "one brain, every sense"

## RAG setup

Drop `.txt` or `.md` files into the `docs/` folder. The app indexes them on startup.

Three sample docs are included:
- `product_catalog.txt` — loan rates, FD rates, card benefits
- `policies_faq.txt` — KYC policy, transfer limits, fee waivers
- `customer_accounts.txt` — sample account data (matches mock Aadhaar)

For your expo, replace these with your bank's actual product sheets.

## Project structure

```
branch_ai/
├── app.py                  # Main application (540 lines)
├── rag_engine.py           # RAG pipeline (Ollama embeddings + NumPy)
├── mock_id_generator.py    # Generate test Aadhaar/PAN cards
├── requirements.txt
├── docs/                   # Banking documents for RAG
│   ├── product_catalog.txt
│   ├── policies_faq.txt
│   └── customer_accounts.txt
├── mock_ids/               # Generated test ID cards
│   ├── mock_aadhaar.png
│   └── mock_pan.png
├── create_deck.js          # Expo presentation generator
└── BranchAI_Expo_Deck.pptx # 10-slide expo deck
```

## Expo tips

- **The ethernet cable moment:** Pull the cable mid-demo. Everything keeps working.
- **The cost punchline:** Point at the metrics — "$0 per interaction, infinite scale."
- **The one-model story:** "Text, voice, vision — all from the same 5GB model."
- Use `--share` to create a public URL for booth visitors to try on their phones.

## License

Demo/internal use. Not for production banking.
