import { useState, useRef, useEffect, useCallback } from "react";

// ═══════════════════════════════════════════════════════════════
// CONSTANTS & CONFIGURATION
// ═══════════════════════════════════════════════════════════════

const GROQ_API = "https://api.groq.com/openai/v1";

// Visual labels / colors for each suggestion type
const SUGGESTION_TYPES = {
  question:      { emoji: "💬", label: "Question to Ask",  bg: "#1e1b4b", border: "#818cf8", text: "#a5b4fc" },
  talking_point: { emoji: "💡", label: "Talking Point",    bg: "#052e16", border: "#4ade80", text: "#86efac" },
  answer:        { emoji: "✅", label: "Direct Answer",    bg: "#431407", border: "#fb923c", text: "#fed7aa" },
  fact_check:    { emoji: "🔍", label: "Fact Check",       bg: "#4c0519", border: "#fb7185", text: "#fecdd3" },
  clarification: { emoji: "ℹ️",  label: "Clarification",   bg: "#082f49", border: "#38bdf8", text: "#bae6fd" },
};

// Default settings — tuned for best results. All editable in Settings.
const DEFAULTS = {
  model: "llama-3.3-70b-versatile",  // Change to meta-llama/llama-4-maverick-17b-128e-instruct if available on your Groq account
  refreshMs: 30000,                   // How often to auto-cycle (ms)
  suggestionCtxChars: 3000,           // How many chars of recent transcript to feed suggestions
  chatCtxChars: 8000,                 // How many chars of transcript to feed the chat

  // SUGGESTION PROMPT — the most important prompt in this app.
  // It determines WHAT kind of help appears at the right time.
  suggestionPrompt: `You are a real-time AI meeting copilot. Read the live conversation transcript and generate exactly 3 suggestions to help the listener right now.

Pick the type that is most USEFUL based on what just happened in the conversation:
- "question"      — A smart follow-up question the listener could ask to dig deeper
- "talking_point" — A relevant fact, statistic, counter-point, or insight they could raise
- "answer"        — A direct answer to a question that was JUST asked in the transcript
- "fact_check"    — Verification of a specific claim or number just stated
- "clarification" — Important context or nuance about a topic just mentioned

Rules:
1. Be SPECIFIC to the transcript — generic suggestions are useless
2. "preview" should be 15–25 words and already valuable on its own (not a teaser)
3. Mix types intelligently: if someone just asked a question, one suggestion should answer it; if a bold claim was made, fact-check it
4. "title" = 4–6 words, punchy action label
5. Never repeat the same suggestion twice across batches

Return ONLY a JSON array, no markdown, no prose, no code fences:
[{"type":"...","title":"...","preview":"..."},{"type":"...","title":"...","preview":"..."},{"type":"...","title":"...","preview":"..."}]`,

  // Prompt for when a suggestion card is clicked — detailed answer
  detailPrompt: `You are a knowledgeable meeting assistant. The user clicked a live suggestion while in a meeting and needs a detailed, well-structured response they can use immediately.

Reference the transcript when relevant. Be specific and accurate.
Aim for 150–300 words. Use bullet points when listing multiple items.
Prioritize actionability: what can they DO or SAY right now?`,

  // Prompt for the free-form chat panel
  chatPrompt: `You are an AI meeting assistant. Answer questions clearly and accurately based on the conversation transcript provided.
Reference specific things from the transcript when relevant.
If the answer is not in the transcript, answer from your knowledge and briefly note that.
Be concise and direct — the user is in a live meeting.`,
};

// ═══════════════════════════════════════════════════════════════
// UTILITY FUNCTIONS
// ═══════════════════════════════════════════════════════════════

const ts    = () => new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
const uid   = () => `${Date.now()}-${Math.random().toString(36).slice(2)}`;

// Return the last `maxChars` characters from all transcript entries joined
function getSlice(entries, maxChars) {
  return entries.map(e => e.text).join(" ").slice(-maxChars);
}

// Pick the best MIME type the browser's MediaRecorder supports
function getBestMime() {
  return ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"]
    .find(m => MediaRecorder.isTypeSupported(m)) || "";
}

// Safely parse the LLM's JSON response for suggestions
function parseSuggestions(raw) {
  // Strip any accidental markdown fences the model might add
  const cleaned = raw.replace(/```(?:json)?[\s\S]*?```/g, s => s.replace(/```(?:json)?|```/g, "")).trim();
  // Find the JSON array even if there's surrounding text
  const match = cleaned.match(/\[[\s\S]*\]/);
  return JSON.parse(match ? match[0] : cleaned);
}

// ═══════════════════════════════════════════════════════════════
// GROQ API HELPERS
// ═══════════════════════════════════════════════════════════════

// Send audio blob → Groq Whisper → return transcript text
async function whisperTranscribe(blob, apiKey) {
  const fd = new FormData();
  fd.append("file", blob, "audio.webm");
  fd.append("model", "whisper-large-v3");
  fd.append("language", "en");
  fd.append("response_format", "text");
  const r = await fetch(`${GROQ_API}/audio/transcriptions`, {
    method: "POST",
    headers: { Authorization: `Bearer ${apiKey}` },
    body: fd,
  });
  if (!r.ok) throw new Error(`Whisper error: ${await r.text()}`);
  return (await r.text()).trim();
}

// Non-streaming chat completion — used for suggestions (need full JSON)
async function groqChat(messages, { apiKey, model, maxTokens = 800, temperature = 0.6 }) {
  const r = await fetch(`${GROQ_API}/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${apiKey}` },
    body: JSON.stringify({ model, messages, max_tokens: maxTokens, temperature }),
  });
  if (!r.ok) throw new Error(`Chat error: ${await r.text()}`);
  return (await r.json()).choices[0].message.content;
}

// Streaming chat completion — used for chat panel so tokens appear immediately
async function groqChatStream(messages, { apiKey, model, maxTokens = 1000, temperature = 0.6 }, onChunk) {
  const r = await fetch(`${GROQ_API}/chat/completions`, {
    method: "POST",
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${apiKey}` },
    body: JSON.stringify({ model, messages, max_tokens: maxTokens, temperature, stream: true }),
  });
  if (!r.ok) throw new Error(`Stream error: ${await r.text()}`);

  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let full = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    for (const line of dec.decode(value).split("\n")) {
      if (!line.startsWith("data: ")) continue;
      const payload = line.slice(6).trim();
      if (payload === "[DONE]") return full;
      try {
        const delta = JSON.parse(payload).choices?.[0]?.delta?.content || "";
        full += delta;
        onChunk(full);
      } catch { /* partial JSON line — skip */ }
    }
  }
  return full;
}

// ═══════════════════════════════════════════════════════════════
// SUB-COMPONENTS
// ═══════════════════════════════════════════════════════════════

function SuggestionCard({ s, onClick }) {
  const t = SUGGESTION_TYPES[s.type] || SUGGESTION_TYPES.clarification;
  const [hovered, setHovered] = useState(false);
  return (
    <div
      onClick={() => onClick(s)}
      onMouseEnter={() => setHovered(true)}
      onMouseLeave={() => setHovered(false)}
      style={{
        background: t.bg,
        border: `1.5px solid ${t.border}`,
        borderRadius: 10,
        padding: "11px 13px",
        cursor: "pointer",
        transition: "transform 0.12s, box-shadow 0.12s",
        transform: hovered ? "translateY(-1px)" : "none",
        boxShadow: hovered ? `0 4px 16px ${t.border}44` : "none",
        marginBottom: 8,
      }}
    >
      <div style={{ fontSize: 10, fontWeight: 700, color: t.text, letterSpacing: "0.6px", textTransform: "uppercase", marginBottom: 5 }}>
        {t.emoji} {t.label}
      </div>
      {s.title && (
        <div style={{ fontSize: 13, fontWeight: 600, color: "#e2e8f0", marginBottom: 4 }}>{s.title}</div>
      )}
      <div style={{ fontSize: 12.5, color: "#cbd5e1", lineHeight: 1.6 }}>{s.preview}</div>
    </div>
  );
}

function ChatMessage({ msg }) {
  const isUser = msg.role === "user";
  return (
    <div style={{ display: "flex", justifyContent: isUser ? "flex-end" : "flex-start", marginBottom: 12 }}>
      <div style={{
        maxWidth: "88%",
        background: isUser ? "#4f46e5" : "#1e293b",
        color: "#e2e8f0",
        borderRadius: isUser ? "14px 14px 3px 14px" : "14px 14px 14px 3px",
        padding: "10px 14px",
        fontSize: 13,
        lineHeight: 1.7,
        whiteSpace: "pre-wrap",
      }}>
        {msg.content || <span style={{ opacity: 0.4 }}>●●●</span>}
        <div style={{ fontSize: 10, opacity: 0.45, marginTop: 5, textAlign: isUser ? "right" : "left" }}>{msg.time}</div>
      </div>
    </div>
  );
}

function Btn({ children, onClick, disabled, style: extra }) {
  return (
    <button
      onClick={onClick}
      disabled={disabled}
      style={{
        background: "#1e293b",
        color: disabled ? "#374151" : "#94a3b8",
        border: "1px solid #334155",
        borderRadius: 7,
        padding: "5px 12px",
        fontSize: 12,
        fontWeight: 500,
        cursor: disabled ? "default" : "pointer",
        ...extra,
      }}
    >
      {children}
    </button>
  );
}

function Empty({ children }) {
  return (
    <div style={{ color: "#334155", fontSize: 13, textAlign: "center", marginTop: 50, lineHeight: 2 }}>
      {children}
    </div>
  );
}

// ─── Settings Modal ───────────────────────────────────────────

function SettingsModal({ initKey, initSettings, onSave, onClose }) {
  const [key, setKey] = useState(initKey);
  const [cfg, setCfg] = useState(initSettings);
  const set = (k, v) => setCfg(p => ({ ...p, [k]: v }));

  const Field = ({ label, k, type = "text", rows }) => (
    <div style={{ marginBottom: 14 }}>
      <div style={{ fontSize: 11, color: "#64748b", fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.5px", marginBottom: 5 }}>{label}</div>
      {rows
        ? <textarea rows={rows} value={cfg[k]} onChange={e => set(k, e.target.value)} style={inputCss} />
        : <input type={type} value={cfg[k]} onChange={e => set(k, type === "number" ? +e.target.value : e.target.value)} style={inputCss} />}
    </div>
  );

  return (
    <div style={{ position: "fixed", inset: 0, background: "#000000cc", display: "flex", alignItems: "center", justifyContent: "center", zIndex: 200 }}>
      <div style={{ background: "#0f172a", border: "1px solid #1e293b", borderRadius: 16, width: 570, maxHeight: "90vh", display: "flex", flexDirection: "column", overflow: "hidden" }}>
        <div style={{ padding: "16px 20px", borderBottom: "1px solid #1e293b", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
          <b style={{ fontSize: 15 }}>⚙ Settings</b>
          <button onClick={onClose} style={{ background: "none", border: "none", color: "#64748b", fontSize: 24, cursor: "pointer", lineHeight: 1 }}>×</button>
        </div>
        <div style={{ overflowY: "auto", padding: 20 }}>
          <div style={{ marginBottom: 14 }}>
            <div style={{ fontSize: 11, color: "#64748b", fontWeight: 600, textTransform: "uppercase", letterSpacing: "0.5px", marginBottom: 5 }}>
              Groq API Key &nbsp;
              <a href="https://console.groq.com/keys" target="_blank" rel="noopener noreferrer" style={{ color: "#818cf8", fontSize: 11, textTransform: "none" }}>Get a free key →</a>
            </div>
            <input type="password" value={key} onChange={e => setKey(e.target.value)} placeholder="gsk_..." style={inputCss} />
          </div>
          <Field label="Model (check console.groq.com/docs/models for latest)" k="model" />
          <Field label="Auto-refresh interval (ms)" k="refreshMs" type="number" />
          <Field label="Suggestion context window (chars of recent transcript)" k="suggestionCtxChars" type="number" />
          <Field label="Chat context window (chars of full transcript)" k="chatCtxChars" type="number" />
          <hr style={{ border: "none", borderTop: "1px solid #1e293b", margin: "12px 0" }} />
          <Field label="Suggestion system prompt" k="suggestionPrompt" rows={8} />
          <Field label="Detail answer prompt (on card click)" k="detailPrompt" rows={4} />
          <Field label="Chat system prompt" k="chatPrompt" rows={3} />
          <button onClick={() => setCfg(DEFAULTS)} style={{ background: "#1e293b", border: "1px solid #334155", color: "#94a3b8", borderRadius: 8, padding: "8px 16px", cursor: "pointer", width: "100%", marginTop: 6 }}>
            ↺ Reset all prompts to defaults
          </button>
        </div>
        <div style={{ padding: "12px 20px", borderTop: "1px solid #1e293b", display: "flex", gap: 10, justifyContent: "flex-end" }}>
          <Btn onClick={onClose}>Cancel</Btn>
          <button onClick={() => onSave(key, cfg)} style={{ background: "#4f46e5", border: "none", color: "white", borderRadius: 8, padding: "8px 20px", fontWeight: 600, cursor: "pointer" }}>Save</button>
        </div>
      </div>
    </div>
  );
}

const inputCss = {
  width: "100%", background: "#1e293b", border: "1px solid #334155",
  borderRadius: 8, padding: "8px 12px", color: "#e2e8f0", fontSize: 13,
  fontFamily: "inherit", outline: "none", resize: "vertical", boxSizing: "border-box",
};

// ═══════════════════════════════════════════════════════════════
// MAIN APP
// ═══════════════════════════════════════════════════════════════

export default function App() {
  // ── Persistent state (saved to localStorage)
  const [apiKey, setApiKey]     = useState(() => localStorage.getItem("gk") || "");
  const [settings, setSettings] = useState(() => {
    try { return { ...DEFAULTS, ...JSON.parse(localStorage.getItem("cfg") || "{}") }; }
    catch { return DEFAULTS; }
  });
  const [showSettings, setShowSettings] = useState(false);

  // ── Session state (cleared on reload — no persistence needed per spec)
  const [recording,   setRecording]   = useState(false);
  const [transcript,  setTranscript]  = useState([]);   // [{id, text, time}]
  const [batches,     setBatches]     = useState([]);   // [{id, time, suggestions:[]}]
  const [chat,        setChat]        = useState([]);   // [{id, role, content, time}]
  const [chatInput,   setChatInput]   = useState("");

  // ── Status display
  const [statusMsg,   setStatusMsg]   = useState("Ready");
  const [isSuggesting, setSuggesting] = useState(false);
  const [isChatBusy,   setChatBusy]   = useState(false);

  // ── Refs — allow callbacks to read latest state without stale closures
  const streamRef    = useRef(null);     // MediaStream from getUserMedia
  const recorderRef  = useRef(null);     // Active MediaRecorder
  const chunksRef    = useRef([]);       // Accumulated audio Blobs
  const timerRef     = useRef(null);     // setInterval handle
  const transcriptR  = useRef([]);       // Mirror of transcript state
  const recordingR   = useRef(false);    // Mirror of recording state
  const settingsR    = useRef(settings); // Mirror of settings state
  const apiKeyR      = useRef(apiKey);   // Mirror of apiKey state
  const txEndRef     = useRef(null);     // Scroll anchor for transcript
  const chatEndRef   = useRef(null);     // Scroll anchor for chat

  // Keep ref mirrors in sync after every render
  useEffect(() => { transcriptR.current = transcript; },  [transcript]);
  useEffect(() => { recordingR.current  = recording; },   [recording]);
  useEffect(() => { settingsR.current   = settings; },    [settings]);
  useEffect(() => { apiKeyR.current     = apiKey; },      [apiKey]);

  // Auto-scroll to newest content
  useEffect(() => { txEndRef.current?.scrollIntoView({ behavior: "smooth" }); },   [transcript]);
  useEffect(() => { chatEndRef.current?.scrollIntoView({ behavior: "smooth" }); }, [chat]);

  // ── Save helpers
  const saveKey = k => { setApiKey(k); localStorage.setItem("gk", k); };
  const saveCfg = c => { setSettings(c); localStorage.setItem("cfg", JSON.stringify(c)); };

  // ── Generate suggestions from current transcript context
  const generateSuggestions = useCallback(async () => {
    const key     = apiKeyR.current;
    const cfg     = settingsR.current;
    const entries = transcriptR.current;
    if (!key || !entries.length) return;

    const ctx = getSlice(entries, cfg.suggestionCtxChars);
    if (!ctx.trim()) return;

    setSuggesting(true);
    setStatusMsg("Generating suggestions…");
    try {
      const raw = await groqChat(
        [
          { role: "system", content: cfg.suggestionPrompt },
          { role: "user",   content: `Live transcript (last ${cfg.suggestionCtxChars} chars):\n\n${ctx}\n\nGenerate 3 suggestions.` },
        ],
        { apiKey: key, model: cfg.model, maxTokens: 500, temperature: 0.75 }
      );
      const arr = parseSuggestions(raw);
      setBatches(prev => [{ id: uid(), time: ts(), suggestions: arr.slice(0, 3) }, ...prev]);
    } catch (e) {
      console.error("Suggestions failed:", e);
    } finally {
      setSuggesting(false);
      setStatusMsg(recordingR.current ? "● Recording" : "Ready");
    }
  }, []); // stable — only uses refs

  // ── Process audio chunks: transcribe, then suggest
  const processChunks = useCallback(async () => {
    const chunks = [...chunksRef.current];
    chunksRef.current = [];
    if (!chunks.length) return;

    const blob = new Blob(chunks, { type: getBestMime() || "audio/webm" });
    if (blob.size < 1500) return; // skip tiny/silent blobs

    setStatusMsg("Transcribing…");
    try {
      const text = await whisperTranscribe(blob, apiKeyR.current);
      if (!text) return;

      const entry = { id: uid(), text, time: ts() };
      // Update BOTH state and ref atomically
      setTranscript(prev => {
        const next = [...prev, entry];
        transcriptR.current = next;
        return next;
      });
      await generateSuggestions();
    } catch (e) {
      console.error("Transcribe/suggest failed:", e);
      setStatusMsg("Error — check API key and console");
      setTimeout(() => setStatusMsg(recordingR.current ? "● Recording" : "Ready"), 4000);
    }
  }, [generateSuggestions]);

  // ── Spawn a fresh MediaRecorder on the given stream
  const spawnRecorder = useCallback((stream) => {
    const mime = getBestMime();
    const rec  = new MediaRecorder(stream, mime ? { mimeType: mime } : {});
    rec.ondataavailable = e => { if (e.data.size > 0) chunksRef.current.push(e.data); };
    rec.start(1000); // fire ondataavailable every 1s
    recorderRef.current = rec;
    return rec;
  }, []);

  // ── Stop recorder → process audio → optionally restart (used by interval + manual)
  const cycleRecording = useCallback(async () => {
    const rec = recorderRef.current;
    if (!rec || rec.state === "inactive") return;

    // Wait for final ondataavailable to fire before processing
    await new Promise(resolve => { rec.onstop = resolve; rec.stop(); });
    await processChunks();

    if (recordingR.current && streamRef.current?.active) {
      spawnRecorder(streamRef.current);
    }
  }, [processChunks, spawnRecorder]);

  // ── Start recording
  const startRecording = async () => {
    if (!apiKey) { setShowSettings(true); return; }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { echoCancellation: true, noiseSuppression: true, sampleRate: 16000 },
      });
      streamRef.current = stream;
      spawnRecorder(stream);
      recordingR.current = true;
      setRecording(true);
      setStatusMsg("● Recording");
      timerRef.current = setInterval(cycleRecording, settingsR.current.refreshMs);
    } catch {
      alert("Microphone access denied. Please allow microphone access and try again.");
    }
  };

  // ── Stop recording
  const stopRecording = async () => {
    clearInterval(timerRef.current);
    recordingR.current = false;
    setRecording(false);
    setStatusMsg("Finishing up…");
    const rec = recorderRef.current;
    if (rec && rec.state !== "inactive") {
      await new Promise(resolve => { rec.onstop = resolve; rec.stop(); });
    }
    await processChunks();
    streamRef.current?.getTracks().forEach(t => t.stop());
    streamRef.current = null;
    setStatusMsg("Ready");
  };

  // ── Manual refresh button
  const handleRefresh = async () => {
    if (recording) await cycleRecording();
    else            await generateSuggestions();
  };

  // ── Suggestion card click → streaming detailed answer in chat
  const handleSuggestionClick = async (s) => {
    if (!apiKey) return;
    const userMsg = { id: uid(), role: "user", content: `📌 ${s.title}\n\n${s.preview}`, time: ts() };
    const aiId    = uid();
    setChat(prev => [...prev, userMsg, { id: aiId, role: "assistant", content: "", time: ts() }]);
    setChatBusy(true);

    const ctx = getSlice(transcriptR.current, settingsR.current.chatCtxChars);
    try {
      await groqChatStream(
        [
          { role: "system", content: `${settingsR.current.detailPrompt}\n\nTranscript:\n${ctx}` },
          { role: "user",   content: `Suggestion clicked:\nType: ${s.type}\nTitle: ${s.title}\nPreview: ${s.preview}\n\nGive me a detailed, actionable response.` },
        ],
        { apiKey, model: settingsR.current.model, temperature: 0.5 },
        // onChunk: update the placeholder message with each streamed token
        (partial) => setChat(prev => prev.map(m => m.id === aiId ? { ...m, content: partial } : m))
      );
    } catch (e) {
      console.error("Detail answer failed:", e);
    } finally {
      setChatBusy(false);
    }
  };

  // ── Manual chat send
  const sendChat = async () => {
    const text = chatInput.trim();
    if (!text || isChatBusy || !apiKey) return;

    const userMsg = { id: uid(), role: "user", content: text, time: ts() };
    const aiId    = uid();
    const history = [...chat, userMsg];
    setChat([...history, { id: aiId, role: "assistant", content: "", time: ts() }]);
    setChatInput("");
    setChatBusy(true);

    const ctx = getSlice(transcriptR.current, settingsR.current.chatCtxChars);
    try {
      await groqChatStream(
        [
          { role: "system", content: `${settingsR.current.chatPrompt}\n\nTranscript:\n${ctx}` },
          // Include last 12 messages for conversation context
          ...history.slice(-12).map(m => ({ role: m.role, content: m.content })),
        ],
        { apiKey, model: settingsR.current.model, temperature: 0.6 },
        (partial) => setChat(prev => prev.map(m => m.id === aiId ? { ...m, content: partial } : m))
      );
    } catch (e) {
      console.error("Chat failed:", e);
    } finally {
      setChatBusy(false);
    }
  };

  // ── Export full session to JSON
  const exportSession = () => {
    const data = {
      exportedAt: new Date().toISOString(),
      transcript: transcript.map(e => ({ time: e.time, text: e.text })),
      suggestionBatches: batches.map(b => ({
        time: b.time,
        suggestions: b.suggestions.map(s => `[${s.type}] ${s.title}: ${s.preview}`),
      })),
      chat: chat.map(m => ({ time: m.time, role: m.role, content: m.content })),
    };
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
    const a = Object.assign(document.createElement("a"), {
      href: URL.createObjectURL(blob),
      download: `twinmind-${new Date().toISOString().slice(0, 10)}.json`,
    });
    a.click();
  };

  // ── Cleanup on unmount
  useEffect(() => () => {
    clearInterval(timerRef.current);
    streamRef.current?.getTracks().forEach(t => t.stop());
  }, []);

  // ══════════════════════════════════════════════
  // RENDER
  // ══════════════════════════════════════════════

  const statusColor = recording ? "#ef4444" : isSuggesting ? "#a78bfa" : "#22d3ee";

  return (
    <div style={{ display: "flex", flexDirection: "column", height: "100vh", fontFamily: "'Inter', system-ui, sans-serif", background: "#020617", color: "#e2e8f0", overflow: "hidden" }}>

      {/* ── Header bar */}
      <header style={{ display: "flex", alignItems: "center", justifyContent: "space-between", padding: "10px 20px", background: "#0f172a", borderBottom: "1px solid #1e293b", flexShrink: 0 }}>
        <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
          <span style={{ fontSize: 22 }}>🧠</span>
          <span style={{ fontWeight: 800, fontSize: 16, background: "linear-gradient(135deg,#818cf8,#c084fc)", WebkitBackgroundClip: "text", WebkitTextFillColor: "transparent" }}>TwinMind</span>
          <span style={{ fontSize: 10, background: "#1e293b", padding: "2px 8px", borderRadius: 12, color: "#475569", letterSpacing: "0.5px" }}>LIVE COPILOT</span>
        </div>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          <span style={{ fontSize: 12, color: "#64748b" }}>
            <span style={{ display: "inline-block", width: 7, height: 7, borderRadius: "50%", background: statusColor, marginRight: 5, verticalAlign: "middle" }} />
            {statusMsg}
          </span>
          <Btn onClick={exportSession}>⬇ Export</Btn>
          <Btn onClick={() => setShowSettings(true)}>⚙ Settings</Btn>
        </div>
      </header>

      {/* ── 3-column layout */}
      <div style={{ flex: 1, display: "flex", overflow: "hidden" }}>

        {/* LEFT: Transcript */}
        <div style={col(28)}>
          <div style={colHead}>
            <span>📝 Transcript</span>
            <button
              onClick={recording ? stopRecording : startRecording}
              style={{ background: recording ? "#dc2626" : "#4f46e5", color: "white", border: "none", borderRadius: 8, padding: "5px 13px", fontSize: 12, fontWeight: 700, cursor: "pointer" }}
            >
              {recording ? "⏹ Stop" : "🎙 Start"}
            </button>
          </div>
          <div style={colBody}>
            {transcript.length === 0
              ? <Empty>Press <b>Start</b> to begin.<br /><br />Transcript updates every ~30s as you speak.</Empty>
              : transcript.map(e => (
                <div key={e.id} style={{ marginBottom: 16 }}>
                  <div style={{ fontSize: 10, color: "#475569", marginBottom: 3 }}>{e.time}</div>
                  <div style={{ fontSize: 13.5, lineHeight: 1.75, color: "#cbd5e1" }}>{e.text}</div>
                </div>
              ))
            }
            <div ref={txEndRef} />
          </div>
        </div>

        {/* MIDDLE: Live Suggestions */}
        <div style={{ ...col(37), borderLeft: "1px solid #1e293b", borderRight: "1px solid #1e293b" }}>
          <div style={colHead}>
            <span>⚡ Live Suggestions</span>
            <Btn onClick={handleRefresh} disabled={isSuggesting || !transcript.length}>
              {isSuggesting ? "⏳ Working…" : "↻ Refresh"}
            </Btn>
          </div>
          <div style={colBody}>
            {batches.length === 0
              ? <Empty>Suggestions appear here every ~30s.<br /><br />Each card is immediately useful — click for full detail.</Empty>
              : batches.map((batch, bi) => (
                <div key={batch.id} style={{ marginBottom: 22 }}>
                  {/* Batch timestamp divider */}
                  <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 10 }}>
                    <span style={{ flex: 1, height: 1, background: "#1e293b" }} />
                    <span style={{ fontSize: 10, color: "#475569" }}>{batch.time}</span>
                    {bi === 0 && <span style={{ background: "#312e81", color: "#a5b4fc", fontSize: 9, padding: "1px 7px", borderRadius: 10, fontWeight: 700 }}>LATEST</span>}
                    <span style={{ flex: 1, height: 1, background: "#1e293b" }} />
                  </div>
                  {batch.suggestions.map((s, i) => (
                    <SuggestionCard key={i} s={s} onClick={handleSuggestionClick} />
                  ))}
                </div>
              ))
            }
          </div>
        </div>

        {/* RIGHT: Chat */}
        <div style={{ ...col(35), flex: 1 }}>
          <div style={colHead}>
            <span>💬 AI Chat</span>
            <span style={{ fontSize: 11, color: "#475569" }}>Click a card or type below</span>
          </div>
          <div style={colBody}>
            {chat.length === 0
              ? <Empty>Click any suggestion card for a detailed answer, or type a question below.</Empty>
              : chat.map(m => <ChatMessage key={m.id} msg={m} />)
            }
            <div ref={chatEndRef} />
          </div>
          {/* Chat input */}
          <div style={{ padding: "10px 14px", borderTop: "1px solid #1e293b", display: "flex", gap: 8, flexShrink: 0 }}>
            <input
              value={chatInput}
              onChange={e => setChatInput(e.target.value)}
              onKeyDown={e => e.key === "Enter" && !e.shiftKey && sendChat()}
              placeholder="Ask anything about the meeting…"
              style={{ flex: 1, background: "#0f172a", border: "1px solid #1e293b", borderRadius: 10, padding: "9px 13px", color: "#e2e8f0", fontSize: 13, fontFamily: "inherit", outline: "none" }}
            />
            <button
              onClick={sendChat}
              disabled={isChatBusy || !chatInput.trim()}
              style={{ background: isChatBusy || !chatInput.trim() ? "#1e293b" : "#4f46e5", color: isChatBusy || !chatInput.trim() ? "#475569" : "white", border: "none", borderRadius: 10, padding: "9px 15px", fontWeight: 700, cursor: "pointer", fontSize: 16, transition: "background 0.15s" }}
            >
              ↑
            </button>
          </div>
        </div>

      </div>

      {/* ── Settings modal */}
      {showSettings && (
        <SettingsModal
          initKey={apiKey}
          initSettings={settings}
          onSave={(k, c) => { saveKey(k); saveCfg(c); setShowSettings(false); }}
          onClose={() => setShowSettings(false)}
        />
      )}
    </div>
  );
}

// ── Shared layout styles
const col   = (pct) => ({ width: `${pct}%`, display: "flex", flexDirection: "column", overflow: "hidden" });
const colHead = { display: "flex", alignItems: "center", justifyContent: "space-between", padding: "10px 14px", borderBottom: "1px solid #1e293b", fontSize: 13, fontWeight: 600, color: "#818cf8", background: "#0f172a", flexShrink: 0 };
const colBody = { flex: 1, overflowY: "auto", padding: "14px 14px" };
