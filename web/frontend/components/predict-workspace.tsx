"use client";

import {
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
  type KeyboardEvent,
} from "react";
import { predictImage, type PredictResponse } from "@/lib/api";
import { formatClassName, formatPercent } from "@/lib/format";

export function PredictWorkspace() {
  const inputId = useId();
  const inputRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [preview, setPreview] = useState<string | null>(null);
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [dragging, setDragging] = useState(false);

  const clearPreview = useCallback(() => {
    setPreview((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return null;
    });
  }, []);

  useEffect(() => () => clearPreview(), [clearPreview]);

  function assignFile(next: File | null) {
    setFile(next);
    setResult(null);
    setError(null);
    clearPreview();
    if (next) setPreview(URL.createObjectURL(next));
  }

  function onInputChange(e: ChangeEvent<HTMLInputElement>) {
    assignFile(e.target.files?.[0] ?? null);
  }

  function onDrop(e: DragEvent<HTMLLabelElement>) {
    e.preventDefault();
    setDragging(false);
    const dropped = e.dataTransfer.files?.[0];
    if (dropped && dropped.type.startsWith("image/")) {
      assignFile(dropped);
    } else if (dropped) {
      setError("Image file required");
    }
  }

  async function onPredict() {
    if (!file || loading) return;
    setLoading(true);
    setError(null);
    setResult(null);
    try {
      setResult(await predictImage(file));
    } catch (e) {
      setError(e instanceof Error ? e.message : "Prediction failed");
    } finally {
      setLoading(false);
    }
  }

  function onKeyDown(e: KeyboardEvent<HTMLDivElement>) {
    if (e.key === "Enter" && file && !loading) {
      e.preventDefault();
      void onPredict();
    }
  }

  function onClear() {
    assignFile(null);
    if (inputRef.current) inputRef.current.value = "";
  }

  const canClear = Boolean(file || result || error);

  return (
    <div
      className="grid flex-1 items-stretch gap-5 lg:grid-cols-2 lg:gap-6"
      onKeyDown={onKeyDown}
    >
      <section className="flex flex-col gap-3">
        <div className="flex h-5 items-center justify-between">
          <label htmlFor={inputId} className="text-xs font-medium text-muted">
            Image
          </label>
          {file && (
            <span className="max-w-[65%] truncate text-xs text-muted">
              {file.name}
            </span>
          )}
        </div>

        <input
          ref={inputRef}
          id={inputId}
          type="file"
          accept="image/*"
          className="sr-only"
          onChange={onInputChange}
        />

        <label
          htmlFor={inputId}
          onDragEnter={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={(e) => {
            e.preventDefault();
            if (!e.currentTarget.contains(e.relatedTarget as Node)) {
              setDragging(false);
            }
          }}
          onDrop={onDrop}
          className={[
            "relative flex min-h-[220px] flex-1 cursor-pointer flex-col items-center justify-center overflow-hidden rounded-lg border border-dashed bg-surface shadow-panel transition-[border-color,background-color] duration-150 sm:min-h-[280px]",
            dragging
              ? "border-foreground bg-surface-hover"
              : "border-border hover:border-border-strong hover:bg-surface-hover/50",
          ].join(" ")}
        >
          {preview ? (
            <>
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={preview}
                alt=""
                className="fade-in h-full w-full object-contain p-4"
              />
              <span className="pointer-events-none absolute bottom-3 left-1/2 -translate-x-1/2 rounded-md border border-border bg-surface/90 px-2 py-1 text-[11px] text-muted backdrop-blur-sm">
                Replace
              </span>
            </>
          ) : (
            <div className="flex flex-col items-center gap-3 px-4 text-center">
              <span className="flex size-9 items-center justify-center rounded-md border border-border bg-background text-muted">
                <svg
                  viewBox="0 0 24 24"
                  className="size-4"
                  fill="none"
                  aria-hidden
                >
                  <path
                    d="M12 16V8m0 0 3 3m-3-3-3 3M6 18h12"
                    stroke="currentColor"
                    strokeWidth="1.5"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                  />
                </svg>
              </span>
              <div>
                <p className="text-sm font-medium text-foreground">Upload</p>
                <p className="mt-0.5 text-xs text-muted">Drop or click</p>
              </div>
            </div>
          )}
        </label>

        <div className="flex gap-2 pt-0.5">
          <button
            type="button"
            disabled={!file || loading}
            onClick={onPredict}
            className="inline-flex h-9 flex-1 items-center justify-center rounded-md bg-accent px-3 text-sm font-medium text-accent-fg transition-colors hover:bg-accent-hover active:scale-[0.99] disabled:pointer-events-none disabled:opacity-40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background"
          >
            {loading ? "Predicting…" : "Predict"}
          </button>
          <button
            type="button"
            disabled={!canClear || loading}
            onClick={onClear}
            className="inline-flex h-9 min-w-[4.5rem] items-center justify-center rounded-md border border-border bg-surface px-3 text-sm text-foreground transition-colors hover:bg-surface-hover active:scale-[0.99] disabled:pointer-events-none disabled:opacity-40 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring focus-visible:ring-offset-2 focus-visible:ring-offset-background"
          >
            Clear
          </button>
        </div>
      </section>

      <section className="flex flex-col gap-3">
        <div className="flex h-5 items-center">
          <p className="text-xs font-medium text-muted">Result</p>
        </div>

        <div className="flex min-h-[220px] flex-1 flex-col rounded-lg border border-border bg-surface p-4 shadow-panel sm:min-h-[280px] sm:p-5">
          {loading && (
            <div className="fade-in flex flex-1 flex-col justify-center gap-3">
              <div className="h-1 w-full overflow-hidden rounded-full bg-bar-track">
                <div className="progress-indeterminate h-full w-1/3 rounded-full bg-bar" />
              </div>
              <p className="text-xs text-muted">Running inference</p>
            </div>
          )}

          {error && !loading && (
            <div className="fade-in rounded-md border border-danger/20 bg-danger-bg px-3 py-2.5 text-sm text-danger">
              {error}
            </div>
          )}

          {!loading && !error && !result && (
            <div className="flex flex-1 items-center justify-center">
              <p className="text-sm text-muted">—</p>
            </div>
          )}

          {result && !loading && (
            <div className="fade-in flex flex-1 flex-col gap-5">
              <div className="flex items-start justify-between gap-4">
                <div className="min-w-0">
                  <p className="text-xs text-muted">Class</p>
                  <p className="mt-1 truncate text-lg font-semibold tracking-tight text-foreground sm:text-xl">
                    {formatClassName(result.class)}
                  </p>
                </div>
                <span className="shrink-0 rounded-md border border-border bg-success-bg px-2 py-1 text-xs font-medium tabular-nums text-success">
                  {formatPercent(result.confidence)}
                </span>
              </div>

              <div className="mt-auto space-y-3.5 border-t border-border pt-4">
                {result.top_k.map((item, index) => {
                  const isTop = index === 0;
                  return (
                    <div key={item.class} className="space-y-1.5">
                      <div className="flex items-baseline justify-between gap-3 text-sm">
                        <span
                          className={
                            isTop
                              ? "font-medium text-foreground"
                              : "text-foreground"
                          }
                        >
                          <span className="mr-2 inline-block w-3 text-right text-xs tabular-nums text-muted">
                            {index + 1}
                          </span>
                          {formatClassName(item.class)}
                        </span>
                        <span className="shrink-0 tabular-nums text-muted">
                          {formatPercent(item.confidence)}
                        </span>
                      </div>
                      <div className="h-1 overflow-hidden rounded-full bg-bar-track">
                        <div
                          className="h-full rounded-full bg-bar transition-[width] duration-400 ease-out"
                          style={{
                            width: `${Math.max(item.confidence * 100, 1)}%`,
                            opacity: isTop ? 1 : 0.55,
                          }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
