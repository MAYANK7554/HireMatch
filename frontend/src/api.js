// Small wrapper around fetch for the HireMatch API (see hirematch/api.py).
// In development Vite forwards /api to FastAPI. Set VITE_API_URL only if the
// API lives on a different domain from the website.
const BASE = import.meta.env.VITE_API_URL || "";

async function request(path, options = {}) {
  let res;
  try {
    res = await fetch(BASE + path, { ...options, signal: AbortSignal.timeout(90000) });
  } catch (error) {
    if (error.name === "TimeoutError" || error.name === "AbortError") throw new Error("The server took too long to respond. It may be starting up; please try again.");
    throw new Error("Can't reach the server. It may be starting up; please try again.");
  }
  if (!res.ok) {
    // FastAPI sends errors as {"detail": "message"} or, for bad input, {"detail": [{msg: ...}]}
    let message = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (typeof body.detail === "string") message = body.detail;
      else if (Array.isArray(body.detail)) message = body.detail.map((d) => d.msg).join(", ");
    } catch {
      // response wasn't JSON: keep the generic message
    }
    const error = new Error(message);
    error.status = res.status;
    throw error;
  }
  return res.status === 204 ? null : res.json();
}

function postJson(body) {
  return { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
}

function postFile(file) {
  const form = new FormData();
  form.append("file", file);
  return { method: "POST", body: form };
}

export const api = {
  info: () => request("/api/info"),
  samples: () => request("/api/samples"),
  parseResume: (file) => request("/api/resumes/parse", postFile(file)),
  match: (params) => request("/api/match", postJson(params)),
  evaluation: () => request("/api/eval"),
  newChat: () => request("/api/agent/sessions", { method: "POST" }),
  chatResume: (chatId, file) => request(`/api/agent/sessions/${chatId}/resume`, postFile(file)),
  chatMessage: (chatId, message) => request(`/api/agent/sessions/${chatId}/messages`, postJson({ message })),
};
