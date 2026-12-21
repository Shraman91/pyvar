"use client";

import React, { useEffect, useRef, useState } from "react";
import { Upload, X, Film } from "lucide-react";
import { api } from "@/lib/api";
import type { ClipMeta } from "@/lib/types";

interface UploadDialogProps {
  open: boolean;
  onClose: () => void;
  onUploaded: (clip: ClipMeta) => void;
}

export function UploadDialog({ open, onClose, onUploaded }: UploadDialogProps) {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [dragging, setDragging] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [progress, setProgress] = useState<number>(0);
  const [error, setError] = useState<string | null>(null);
  const [fileName, setFileName] = useState<string | null>(null);

  useEffect(() => {
    const dlg = dialogRef.current;
    if (!dlg) return;
    if (open && !dlg.open) {
      setError(null);
      setProgress(0);
      setFileName(null);
      dlg.showModal();
    } else if (!open && dlg.open) {
      dlg.close();
    }
  }, [open]);

  const handleFile = async (file: File) => {
    setError(null);
    setFileName(file.name);
    setUploading(true);
    setProgress(0);
    try {
      const res = await api.uploadClip(file, setProgress);
      onUploaded(res.clip);
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      className="var-dialog"
      aria-labelledby="upload-dialog-title"
      onCancel={(e) => {
        if (uploading) e.preventDefault();
        else onClose();
      }}
    >
      <div className="tile-header">
        <div>
          <p className="eyebrow">Ingest Footage</p>
          <h2 id="upload-dialog-title" className="font-display text-base font-semibold tracking-tight">
            Upload Match Clip
          </h2>
        </div>
        <button
          type="button"
          className="btn-ghost px-2"
          onClick={onClose}
          disabled={uploading}
          aria-label="Close upload dialog"
        >
          <X className="size-4" aria-hidden="true" />
        </button>
      </div>

      <div className="p-5 flex flex-col gap-4">
        <div
          onDragOver={(e) => {
            e.preventDefault();
            setDragging(true);
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(e) => {
            e.preventDefault();
            setDragging(false);
            const f = e.dataTransfer.files?.[0];
            if (f) void handleFile(f);
          }}
          className={`rounded-xl border border-dashed p-8 text-center transition-colors ${
            dragging
              ? "border-[var(--ink)] bg-[var(--surface-hover)]"
              : "border-[var(--hairline-strong)] bg-[var(--canvas)]"
          }`}
        >
          <div className="mx-auto mb-3 flex size-11 items-center justify-center rounded-full border border-[var(--hairline-strong)] bg-[var(--surface)]">
            {uploading ? (
              <Film className="size-5 text-[var(--ink)]" aria-hidden="true" />
            ) : (
              <Upload className="size-5 text-[var(--ink)]" aria-hidden="true" />
            )}
          </div>
          <p className="font-display text-sm font-semibold">
            {uploading
              ? `Ingesting & transcoding ${fileName}...`
              : "Drop a football match clip here"}
          </p>
          <p className="mt-1 text-xs text-[var(--ink-muted)]">
            MP4, MOV, MKV, AVI, or WebM. Non-H.264 clips are auto-converted for frame-accurate scrubbing.
          </p>

          <input
            ref={inputRef}
            id="clip-file-input"
            type="file"
            accept=".mp4,.mov,.mkv,.avi,.webm,video/*"
            className="visually-hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleFile(f);
            }}
            disabled={uploading}
          />
          <button
            type="button"
            className="btn-primary mt-5"
            onClick={() => inputRef.current?.click()}
            disabled={uploading}
          >
            Select Video File
          </button>
        </div>

        {uploading && (
          <div className="flex flex-col gap-2">
            <div className="flex justify-between font-mono text-xs text-[var(--ink-muted)] tabular">
              <span>{progress < 100 ? "Uploading" : "Generating H.264 web proxy"}</span>
              <span>{progress}%</span>
            </div>
            <progress
              className="var-progress"
              aria-label="Clip upload progress"
              max={100}
              value={progress < 100 ? progress : undefined}
            />
          </div>
        )}

        {error && (
          <div role="alert" className="rounded-lg border border-[var(--ink)] bg-[var(--surface-elevated)] px-3 py-2 text-xs text-[var(--ink)]">
            {error}
          </div>
        )}
      </div>
    </dialog>
  );
}
