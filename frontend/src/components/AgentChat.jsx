import { useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { api } from "../api";
import { Spinner } from "./MatchPage";
import { Alert, Card, Expander, FileUpload } from "./ui";

const EXAMPLES = [
  "Find remote data analyst internships",
  "Fresher React frontend jobs in Bangalore",
  "What are the best jobs for my resume?",
];

export default function AgentChat({ llmEnabled }) {
  const [chatId, setChatId] = useState(null); // the server keeps the conversation under this id
  const [messages, setMessages] = useState([]); // { role: "user" | "assistant", text, tools }
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState(null); // { kind, text }
  const [resumeName, setResumeName] = useState("");
  const bottom = useRef(null);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [messages, sending]);

  if (llmEnabled === false) {
    return (
      <Alert kind="info">
        The agent needs an LLM. Copy <code>.env.example</code> to <code>.env</code>, add an API key, and restart.
      </Alert>
    );
  }

  // Runs a call that needs a chat id. Starts a chat if there isn't one yet; if the server
  // forgot ours (restart or idle too long), starts a new one and tries once more.
  async function withChat(call) {
    let id = chatId ?? (await api.newChat()).session_id;
    setChatId(id);
    try {
      return await call(id);
    } catch (e) {
      if (e.status !== 404) throw e;
      id = (await api.newChat()).session_id;
      setChatId(id);
      setResumeName("");
      return call(id);
    }
  }

  async function send(event, text = input) {
    event?.preventDefault();
    const message = text.trim();
    if (!message || sending) return;
    setInput("");
    setError("");
    setMessages((old) => [...old, { role: "user", text: message }]);
    setSending(true);
    try {
      const reply = await withChat((id) => api.chatMessage(id, message));
      setMessages((old) => [...old, { role: "assistant", text: reply.reply, tools: reply.tool_calls }]);
    } catch (e) {
      setError(e.message);
    } finally {
      setSending(false);
    }
  }

  async function giveResume(file) {
    setNotice(null);
    setSending(true);
    try {
      await withChat((id) => api.chatResume(id, file));
      setResumeName(file.name);
      setNotice({ kind: "success", text: "Resume loaded. Try: 'what are the best jobs for me?'" });
    } catch (e) {
      setNotice({ kind: e.status === 422 ? "warning" : "error", text: e.message });
    } finally {
      setSending(false);
    }
  }

  return (
    <div className="max-w-4xl space-y-5 pb-24">
      <FileUpload label="Give the agent your resume (optional)" fileName={resumeName} onFile={giveResume} />
      {notice && <Alert kind={notice.kind}>{notice.text}</Alert>}

      <Card className="min-h-[16rem] space-y-5 p-5">
        {messages.length === 0 && !sending && (
          <div className="py-8 text-center">
            <p className="text-3xl" aria-hidden>
              🤖
            </p>
            <p className="mt-2 font-medium">Ask in plain words. The agent searches the jobs for you.</p>
            <div className="mt-4 flex flex-wrap justify-center gap-2">
              {EXAMPLES.map((q) => (
                <button
                  key={q}
                  onClick={() => send(null, q)}
                  className="rounded-full border border-line bg-white px-3.5 py-1.5 text-sm shadow-sm hover:border-brand hover:text-brand"
                >
                  {q}
                </button>
              ))}
            </div>
          </div>
        )}
        {messages.map((m, i) => (
          <Message key={i} message={m} />
        ))}
        {sending && <Spinner text="Thinking..." />}
        {error && <Alert>{error}</Alert>}
        <div ref={bottom} />
      </Card>

      {/* Chat box stays at the bottom of the screen, like st.chat_input */}
      <form onSubmit={send} className="sticky bottom-4 flex items-center gap-2 rounded-xl border border-line bg-white py-1.5 pl-4 pr-1.5 shadow-lg shadow-stone-200/60 focus-within:border-brand">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="e.g. find remote data analyst internships"
          aria-label="Message the agent"
          maxLength={2000}
          className="min-w-0 flex-1 bg-transparent py-2 text-[15px] placeholder:text-stone-400 focus:outline-none"
        />
        <button
          type="submit"
          disabled={!input.trim() || sending}
          aria-label="Send"
          className="rounded-lg bg-brand px-3.5 py-2 text-white hover:bg-brand-dark disabled:bg-stone-200 disabled:text-stone-400"
        >
          ➤
        </button>
      </form>
    </div>
  );
}

function Message({ message }) {
  const isUser = message.role === "user";
  return (
    <div className="flex gap-4">
      <span
        aria-hidden
        className={`flex size-8 shrink-0 items-center justify-center rounded-lg text-sm text-white ${
          isUser ? "bg-brand" : "bg-amber-400"
        }`}
      >
        {isUser ? "👤" : "🤖"}
      </span>
      <div className="min-w-0 flex-1 space-y-3 pt-1">
        {message.tools?.length > 0 && (
          <Expander title={`Used ${message.tools.length} tool call(s)`}>
            <div className="space-y-2">
              {message.tools.map((t, i) => (
                <pre key={i} className="overflow-x-auto whitespace-pre-wrap rounded-lg bg-panel p-3 font-mono text-xs leading-relaxed">
                  {t.name}({JSON.stringify(t.arguments)}){"\n"}→ {t.result_preview}
                </pre>
              ))}
            </div>
          </Expander>
        )}
        <div className="markdown text-[15px] leading-relaxed">
          {isUser ? <p>{message.text}</p> : <Markdown remarkPlugins={[remarkGfm]}>{message.text}</Markdown>}
        </div>
      </div>
    </div>
  );
}
