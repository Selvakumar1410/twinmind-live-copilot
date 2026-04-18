# TwinMind Live Copilot

A real-time AI meeting assistant that listens to your microphone, transcribes speech, and surfaces 3 intelligent suggestions every ~30 seconds — question to ask, talking point, fact-check, direct answer, or clarification.

---

## Live Demo

[Your deployed URL here]

---

## Quick Start (Local)

```bash
git clone <your-repo>
cd twinmind-live-copilot
npm install
npm run dev
```

Open http://localhost:5173, click **Settings**, paste your Groq API key, and click **Start**.

---

## Stack

| Layer | Choice | Why |
|-------|--------|-----|
| Frontend | React 18 + Vite | Fast dev, zero-config build |
| Transcription | Groq Whisper Large V3 | Fastest ASR available, free tier generous |
| LLM | Groq `llama-3.3-70b-versatile` | Excellent quality at very low latency |
| Hosting | Vercel / Netlify | Static build, no backend needed |
| Persistence | localStorage | API key + settings only; no session data |

No backend. All API calls go directly from the browser to Groq. Groq supports CORS.

---

## Deployment to Vercel (recommended)

```bash
npm run build          # Creates /dist folder
npx vercel --prod      # Deploy to Vercel
```

Or connect your GitHub repo to Vercel — it auto-deploys on every push.

---

## Deployment to Netlify

```bash
npm run build
# Drag-and-drop the /dist folder to netlify.com/drop
```

Or via CLI:
```bash
npx netlify-cli deploy --prod --dir=dist
```

---

## How it works

### Audio pipeline

```
Microphone → MediaRecorder (1s timeslices)
          → Every 30s: stop → collect Blob → restart
          → Groq Whisper Large V3 → transcript text
          → Append to transcript
          → Groq LLM → 3 suggestions
```

The MediaRecorder is stopped and restarted every 30 seconds (or on manual Refresh). This "stop → flush → restart" pattern ensures all audio data is captured before sending to Whisper.

### Suggestion generation

The suggestion prompt is the core of the product. Key design decisions:

1. **Type classification** — The LLM picks from 5 types (`question`, `talking_point`, `answer`, `fact_check`, `clarification`) based on what just happened in the conversation. If someone asked a question, it answers it. If a bold claim was made, it fact-checks it.

2. **Context window** — Only the last 3,000 chars of transcript are sent. This keeps latency low and focuses the model on what was *just* said, not the whole meeting.

3. **Preview value** — The suggestion prompt explicitly requires that the `preview` field alone is "immediately valuable on its own (not a teaser)." This means even without clicking, the card delivers real information.

4. **JSON-only output** — The prompt instructs the model to return only a JSON array. We then sanitize with `parseSuggestions()` which strips markdown fences and finds the JSON array via regex.

### Chat

- **Streaming** — Chat responses stream token-by-token using Groq's SSE streaming. This makes responses feel instant vs. waiting for the full response.
- **Context** — Up to 8,000 chars of transcript is included in the system prompt so the AI can reference anything that was said.
- **Suggestion clicks** → add suggestion to chat as a user message → call the detail prompt → stream detailed response.
- **Typed questions** → full conversation history (last 12 messages) + transcript context.

---

## Prompt Strategy

### Suggestion prompt (most important)

The key insight is **type-based routing**: instead of always generating generic questions, the model is instructed to read the conversation and pick the most *situationally useful* type.

- Someone just asked "what's the ROI on this?" → `answer` type
- Speaker says "This will 10x your revenue" → `fact_check` type  
- New topic introduced → `clarification` or `talking_point`
- Natural pause / topic settling → `question` to ask

The preview is constrained to 15–25 words and must be "immediately valuable" — not a teaser. This means the card itself delivers information even without clicking.

### Detail prompt (on click)

Receives the full transcript context. Instructed to give 150–300 words with bullet points when listing. Prioritizes actionability: "what can they DO or SAY right now?"

### Chat prompt

Concise and direct — the user is in a live meeting. References transcript when possible, falls back to training knowledge otherwise.

---

## Settings (all editable in-app)

| Setting | Default | Notes |
|---------|---------|-------|
| Model | `llama-3.3-70b-versatile` | Check console.groq.com for latest models |
| Refresh interval | 30,000ms | Lower = more frequent but more API calls |
| Suggestion context | 3,000 chars | ~last 2–3 min of conversation |
| Chat context | 8,000 chars | ~last 5–8 min |
| All 3 prompts | See App.jsx | Fully editable in UI |

---

## Tradeoffs

- **No streaming for suggestions** — Suggestions use non-streaming chat because we need the full JSON before parsing. Given Groq's speed (~200ms), this is imperceptible.
- **30s chunk size** — Shorter (15s) gives faster feedback but smaller audio context for Whisper. 30s is the sweet spot for meeting use.
- **English-only** — Whisper is set to `language: "en"`. Remove that param for auto-detection (slower).
- **No backend** — Keeping it frontend-only keeps deployment trivially simple. The Groq API key is stored in localStorage. In production, you'd want a proxy.

---

## File structure

```
twinmind-live-copilot/
├── index.html          # HTML entry point
├── package.json
├── vite.config.js
└── src/
    ├── main.jsx        # React root
    ├── index.css       # Reset + scrollbar styles
    └── App.jsx         # Entire application (~400 lines)
```

The entire app is in one file (App.jsx) to keep it readable and auditable. The structure within the file:
1. Constants & config
2. Utility functions
3. Groq API helpers
4. Sub-components (SuggestionCard, ChatMessage, SettingsModal)
5. Main App component
