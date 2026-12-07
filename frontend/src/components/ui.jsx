// Small building blocks shared by the pages, styled like the original Streamlit app.
import { useState } from "react";

export function Toggle({ checked, onChange, label, help }) {
  return (
    <div className="flex items-center gap-3">
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        aria-label={label}
        onClick={() => onChange(!checked)}
        className={`relative h-4 w-8 shrink-0 rounded-full transition-colors ${checked ? "bg-brand" : "bg-stone-300"}`}
      >
        <span
          className={`absolute top-0.5 size-3 rounded-full bg-white shadow transition-all ${checked ? "left-[18px]" : "left-0.5"}`}
        />
      </button>
      <span className="text-[15px]">{label}</span>
      {help && <Help text={help} />}
    </div>
  );
}

// The little (?) icon: hover or focus it to read the help text.
export function Help({ text }) {
  return (
    <span
      tabIndex={0}
      title={text}
      aria-label={text}
      className="inline-flex size-4 cursor-help items-center justify-center rounded-full border border-stone-400 text-[10px] font-semibold text-stone-500"
    >
      ?
    </span>
  );
}

// A collapsible box with a ▸ / ▾ arrow, like st.expander.
export function Expander({ title, children, defaultOpen = false }) {
  const [open, setOpen] = useState(defaultOpen);
  return (
    <div className="rounded-xl border border-line bg-white">
      <button
        type="button"
        onClick={() => setOpen(!open)}
        aria-expanded={open}
        className="flex w-full items-center gap-2 px-4 py-2.5 text-left text-[15px] hover:text-brand"
      >
        <svg viewBox="0 0 20 20" className={`size-4 transition-transform ${open ? "rotate-90" : ""}`} aria-hidden>
          <path d="M7 5l5 5-5 5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
        </svg>
        {title}
      </button>
      {open && <div className="px-4 pb-4">{children}</div>}
    </div>
  );
}

export function Alert({ kind = "error", children }) {
  const styles = {
    error: "bg-red-50 text-red-800",
    warning: "bg-amber-50 text-amber-900",
    info: "bg-sky-50 text-sky-900",
    success: "bg-emerald-50 text-emerald-900",
  }[kind];
  return (
    <div role={kind === "error" ? "alert" : "status"} className={`rounded-lg px-4 py-3 text-[15px] ${styles}`}>
      {children}
    </div>
  );
}

// Upload box: drop a file on it or click Upload, like st.file_uploader.
export function FileUpload({ label, fileName, onFile }) {
  const [dragging, setDragging] = useState(false);
  return (
    <div>
      {label && <p className="mb-2 text-sm font-medium">{label}</p>}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragging(false);
          const file = e.dataTransfer.files[0];
          if (file) onFile(file);
        }}
        className={`flex flex-wrap items-center gap-4 rounded-xl border-2 border-dashed p-4 transition-colors ${
          dragging ? "border-brand bg-red-50" : "border-line bg-panel"
        }`}
      >
        <label className="inline-flex cursor-pointer items-center gap-2 rounded-lg border border-line bg-white px-4 py-2 text-[15px] shadow-sm hover:border-brand hover:text-brand">
          <span aria-hidden>⤒</span> Upload
          <input
            type="file"
            accept=".pdf,.txt"
            className="sr-only"
            onChange={(e) => {
              const file = e.target.files[0];
              e.target.value = ""; // so picking the same file again still triggers onChange
              if (file) onFile(file);
            }}
          />
        </label>
        <span className="text-sm text-muted">
          {fileName ? <span className="font-medium text-ink">📄 {fileName}</span> : "or drop a file here · PDF, TXT · max 5MB"}
        </span>
      </div>
    </div>
  );
}

// White box with a soft shadow: the main surface for content.
export function Card({ className = "", children, ...rest }) {
  return (
    <div className={`rounded-xl border border-line/70 bg-white shadow-sm ${className}`} {...rest}>
      {children}
    </div>
  );
}

export const inputClass =
  "w-full rounded-lg border border-transparent bg-panel px-3 py-2.5 text-[15px] placeholder:text-stone-400 focus:border-brand focus:outline-none";
