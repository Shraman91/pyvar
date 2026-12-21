"use client";

import React from "react";
import { Download, FileJson, Film, AlertTriangle, CheckCircle2, MinusCircle, ShieldAlert } from "lucide-react";
import { api } from "@/lib/api";
import type { EvaluationPayload } from "@/lib/types";

interface DecisionPanelProps {
  clipId: string;
  evaluation: EvaluationPayload | null;
  evaluating: boolean;
  hasExport: boolean;
  onExportVideo: () => void;
  exportBusy: boolean;
}

export function DecisionPanel({
  clipId,
  evaluation,
  evaluating,
  hasExport,
  onExportVideo,
  exportBusy,
}: DecisionPanelProps) {
  const off = evaluation?.offside ?? null;
  const verdict = off?.verdict ?? "PENDING";
  const isOffside = Boolean(off?.is_offside);
  const marginM = off?.margin_m ?? 0;
  const marginCm = off?.margin_cm ?? 0;
  const errCm = off?.margin_of_error_cm ?? 0;
  const confPct = Math.round((off?.confidence ?? 0) * 100);

  // Error bar mapping (-150cm .. +150cm -> 0% .. 100%)
  const clampPct = (cm: number) => Math.max(0, Math.min(100, 50 + (cm / 150) * 50));
  const loPct = clampPct(marginCm - errCm);
  const hiPct = clampPct(marginCm + errCm);
  const centerPct = clampPct(marginCm);

  const VerdictIcon =
    verdict === "OFFSIDE"
      ? ShieldAlert
      : verdict === "MARGINAL" || verdict === "LOW_CONFIDENCE"
      ? AlertTriangle
      : verdict === "PENDING"
      ? MinusCircle
      : CheckCircle2;

  return (
    <div className="tile flex flex-col">
      <div className="tile-header">
        <div>
          <p className="eyebrow">Law 11 Verdict</p>
          <h2 className="font-display text-sm font-semibold tracking-tight">
            Decision Telemetry
          </h2>
        </div>
        {off && (
          <span className="font-mono text-[11px] tabular text-[var(--ink-muted)]">
            CONF {confPct}%
          </span>
        )}
      </div>

      <div className="p-4 flex flex-col gap-4">
        {/* Inverted monochrome hero stamp for decisive verdicts */}
        <div
          className={`rounded-lg border p-4 transition-colors ${
            isOffside
              ? "bg-[var(--ink)] text-[var(--canvas)] border-[var(--ink)]"
              : "bg-[var(--canvas)] text-[var(--ink)] border-[var(--hairline-strong)]"
          }`}
        >
          <div className="flex items-start justify-between gap-3">
            <div className="min-w-0">
              <div className="flex items-center gap-2">
                <VerdictIcon className="size-4 shrink-0" aria-hidden="true" />
                <span className="font-mono text-[11px] uppercase tracking-[0.14em] opacity-75">
                  {evaluating ? "Evaluating..." : off?.restart_type?.replace("_", " ") ?? "No Decision"}
                </span>
              </div>
              <p className="mt-1 font-display font-bold tracking-tight leading-none text-[clamp(1.75rem,3vw,2.45rem)]">
                {evaluating ? "CHECKING" : verdict.replace("_", " ")}
              </p>
            </div>
            {off && (
              <div className="text-right shrink-0">
                <p className="font-mono text-[10px] uppercase tracking-widest opacity-70">Margin</p>
                <p className="font-mono text-xl font-semibold tabular leading-tight">
                  {marginM >= 0 ? "+" : ""}
                  {marginM.toFixed(2)}m
                </p>
                <p className="font-mono text-[11px] tabular opacity-75">
                  {marginCm >= 0 ? "+" : ""}
                  {marginCm.toFixed(1)} cm
                </p>
              </div>
            )}
          </div>
        </div>

        {/* Visual Uncertainty Error-Bar Gauge */}
        {off && (
          <div className="flex flex-col gap-1.5">
            <div className="flex items-center justify-between font-mono text-[10px] uppercase tracking-wider text-[var(--ink-subtle)]">
              <span>Onside (−1.5m)</span>
              <span className="text-[var(--ink-muted)] tabular">±{errCm.toFixed(1)} cm band</span>
              <span>Offside (+1.5m)</span>
            </div>
            <div className="relative h-5 rounded border border-[var(--hairline)] bg-[var(--canvas)]">
              {/* Zero line */}
              <div className="absolute inset-y-0 left-1/2 w-px bg-[var(--hairline-strong)]" />
              {/* Tolerance band */}
              <div
                className="absolute inset-y-1 rounded-sm bg-[var(--ink)] opacity-25"
                style={{ left: `${loPct}%`, width: `${Math.max(1.5, hiPct - loPct)}%` }}
              />
              {/* Point estimate */}
              <div
                className="absolute inset-y-0.5 w-1 -translate-x-1/2 rounded-full bg-[var(--ink)]"
                style={{ left: `${centerPct}%` }}
              />
            </div>
          </div>
        )}

        {/* Key metrics grid */}
        {off && (
          <dl className="grid grid-cols-2 gap-px rounded-lg border border-[var(--hairline)] bg-[var(--hairline)] overflow-hidden">
            <div className="bg-[var(--surface)] p-2.5">
              <dt className="eyebrow">Attacker</dt>
              <dd className="mt-0.5 font-mono text-xs tabular font-medium">
                {off.attacker_id !== null && off.attacker_id >= 0 ? `#${off.attacker_id}` : "N/A"} · {off.attacker_body_part.toUpperCase()}
              </dd>
            </div>
            <div className="bg-[var(--surface)] p-2.5">
              <dt className="eyebrow">2nd-Last Def</dt>
              <dd className="mt-0.5 font-mono text-xs tabular font-medium">
                {off.defender_id !== null && off.defender_id >= 0 ? `#${off.defender_id}` : "N/A"} · {off.defender_body_part.toUpperCase()}
              </dd>
            </div>
            <div className="bg-[var(--surface)] p-2.5">
              <dt className="eyebrow">Reference Line</dt>
              <dd className="mt-0.5 font-mono text-xs tabular font-medium">
                {off.offside_line_x_pitch !== null ? `${off.offside_line_x_pitch.toFixed(2)}m` : "—"} ({off.reference_source.replace("_", " ")})
              </dd>
            </div>
            <div className="bg-[var(--surface)] p-2.5">
              <dt className="eyebrow">Calibration</dt>
              <dd className="mt-0.5 font-mono text-xs tabular font-medium">
                {Math.round((evaluation?.calibration.confidence ?? 0) * 100)}% ·{" "}
                {(evaluation?.calibration.source ?? "none").replace("_", " ")}
              </dd>
            </div>
          </dl>
        )}

        {off?.explanation && (
          <p className="text-xs leading-relaxed text-[var(--ink-muted)] text-pretty">
            {off.explanation}
          </p>
        )}

        {off?.warnings && off.warnings.length > 0 && (
          <ul className="flex flex-col gap-1.5">
            {off.warnings.map((w, i) => (
              <li
                key={i}
                className="flex items-start gap-2 rounded-md border border-[var(--hairline-strong)] bg-[var(--surface-elevated)] px-2.5 py-1.5 text-[11px] text-[var(--ink-muted)]"
              >
                <AlertTriangle className="size-3.5 shrink-0 mt-0.5 text-[var(--ink)]" aria-hidden="true" />
                <span>{w}</span>
              </li>
            ))}
          </ul>
        )}

        {/* Export actions */}
        <div className="grid grid-cols-3 gap-2 pt-1">
          <button
            type="button"
            className="btn-primary col-span-3"
            onClick={onExportVideo}
            disabled={!evaluation || exportBusy}
          >
            <Film className="size-3.5" aria-hidden="true" />
            {exportBusy ? "Rendering H.264..." : "Export Freeze-Frame MP4"}
          </button>
          <a
            href={evaluation ? api.exportImageUrl(clipId) : undefined}
            download
            aria-disabled={!evaluation}
            className={`btn-ghost text-xs ${!evaluation ? "pointer-events-none opacity-40" : ""}`}
          >
            <Download className="size-3.5" aria-hidden="true" />
            PNG
          </a>
          <a
            href={evaluation ? api.exportReportUrl(clipId) : undefined}
            download
            aria-disabled={!evaluation}
            className={`btn-ghost text-xs ${!evaluation ? "pointer-events-none opacity-40" : ""}`}
          >
            <FileJson className="size-3.5" aria-hidden="true" />
            JSON
          </a>
          <a
            href={hasExport ? api.exportVideoUrl(clipId) : undefined}
            download
            aria-disabled={!hasExport}
            className={`btn-ghost text-xs ${!hasExport ? "pointer-events-none opacity-40" : ""}`}
          >
            <Film className="size-3.5" aria-hidden="true" />
            MP4
          </a>
        </div>
      </div>
    </div>
  );
}
