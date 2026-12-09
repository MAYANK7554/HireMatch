// Small wrapper around fetch for the HireMatch API (see hirematch/api.py).
// In development Vite forwards /api to FastAPI. Set VITE_API_URL only if the
// API lives on a different domain from the website.
import { useSyncExternalStore } from "react";

const BASE = import.meta.env.VITE_API_URL || "";

// ---------------------------------------------------------------- waking the server
// On a free host the API goes to sleep when nobody uses it, and the first request
// can take a minute or more while it starts again. So: start waking it the moment
// the page opens, tell the user what is going on, and make every other request
// wait until it answers instead of failing with a timeout.
const WAKE_GIVE_UP_MS = 4 * 60 * 1000; // after this, say it's down (the user can still retry)
const PING_TIMEOUT_MS = 15000;
const PING_PAUSE_MS = 2000;

let status = "checking"; // checking | waking | ready | down
let wakeStartedAt = 0;
let waking = null; // the promise of the current wake-up, shared by every caller
let lastHeard = 0; // when the API last answered
const ASLEEP_AFTER_MS = 14 * 60 * 1000; // the host puts it to sleep after ~15 idle minutes
const listeners = new Set();

function setStatus(next) {
  if (status === next) return;
  status = next;
  listeners.forEach((fn) => fn());
}

async function ping() {
  try {
    const res = await fetch(BASE + "/api/health", { signal: AbortSignal.timeout(PING_TIMEOUT_MS) });
    return res.ok;
  } catch {
    return false;
  }
}

/** Resolves once the API answers. Safe to call many times: they all share one wake-up. */
export function waitForServer() {
  // Page left open a long time: the server has probably gone back to sleep.
  if (status === "ready" && Date.now() - lastHeard > ASLEEP_AFTER_MS) setStatus("checking");
  if (status === "ready") return Promise.resolve();
  if (waking) return waking;
  wakeStartedAt = Date.now();
  waking = (async () => {
    // If it isn't up within ~2 s, it's asleep: show the "starting up" message.
    const slow = setTimeout(() => status === "checking" && setStatus("waking"), 2000);
    try {
      while (Date.now() - wakeStartedAt < WAKE_GIVE_UP_MS) {
        if (await ping()) {
          lastHeard = Date.now();
          setStatus("ready");
          return;
        }
        if (status === "checking") setStatus("waking");
        await new Promise((r) => setTimeout(r, PING_PAUSE_MS));
      }
      setStatus("down");
      throw new Error("The server isn't responding right now. Please try again in a minute.");
    } finally {
      clearTimeout(slow);
      waking = null;
    }
  })();
  return waking;
}

/** React hook: { status, since } so a banner can show "starting up, 25 s...". */
export function useServerStatus() {
  const s = useSyncExternalStore(
    (fn) => {
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
    () => status,
  );
  return { status: s, since: wakeStartedAt };
}

/** Try again after the server was reported down. */
export function retryServer() {
  setStatus("checking");
  return waitForServer().catch(() => {});
}

waitForServer().catch(() => {}); // start waking it as soon as the page loads

async function request(path, options = {}, retried = false) {
  await waitForServer();
  let res;
  try {
    res = await fetch(BASE + path, { ...options, signal: AbortSignal.timeout(90000) });
  } catch (error) {
    // It may have gone back to sleep since we last checked: wake it and try once more.
    if (!retried && error.name !== "TimeoutError") {
      setStatus("checking");
      return request(path, options, true);
    }
    if (error.name === "TimeoutError" || error.name === "AbortError") throw new Error("The server took too long to respond. Please try again.");
    throw new Error("Can't reach the server. Please try again in a minute.");
  }
  lastHeard = Date.now();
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
