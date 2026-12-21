"use client";

import React, { useMemo, useRef, useState } from "react";
import { Crosshair, RotateCcw, Sparkles, Trash2, Check } from "lucide-react";
import type { CalibPoint, Landmark } from "@/lib/types";

interface CalibrationCanvasProps {
  frameUrl: string;
  frameWidth: number;
  frameHeight: number;
  frameIndex: number;
  landmarks: Landmark[];
  points: CalibPoint[];
  onPointsChange: (pts: CalibPoint[]) => void;
  onApplyManual: () => Promise<void>;
  onRunAuto: () => Promise<void>;
  onClear: () => Promise<void>;
  busy: boolean;
  statusMsg: string | null;
  previewUrl: string | null;
}

const QUICK_PRESET_IDS = [
  "big_rect_right_top_pt2",
  "big_rect_right_top_pt1",
  "big_rect_right_bottom_pt1",
  "big_rect_right_bottom_pt2",
];

export function CalibrationCanvas({
  frameUrl,
  frameWidth,
  frameHeight,
  frameIndex,
  landmarks,
  points,
  onPointsChange,
  onApplyManual,
  onRunAuto,
  onClear,
  busy,
  statusMsg,
  previewUrl,
}: CalibrationCanvasProps) {
  const [selectedLandmarkId, setSelectedLandmarkId] = useState<string>(QUICK_PRESET_IDS[0]);
  const [showPreview, setShowPreview] = useState(false);
  const imgRef = useRef<HTMLImageElement | null>(null);

  const usedIds = useMemo(() => new Set(points.map((p) => p.landmark_id)), [points]);

  const activeLandmark = useMemo(
    () => landmarks.find((l) => l.id === selectedLandmarkId) || landmarks[0],
    [landmarks, selectedLandmarkId]
  );

  const handleImageClick = (ev: React.MouseEvent<HTMLDivElement>) => {
    if (!imgRef.current || !activeLandmark) return;
    const rect = imgRef.current.getBoundingClientRect();
    const rx = (ev.clientX - rect.left) / rect.width;
    const ry = (ev.clientY - rect.top) / rect.height;
    if (rx < 0 || rx > 1 || ry < 0 || ry > 1) return;

    const ix = Number((rx * frameWidth).toFixed(1));
    const iy = Number((ry * frameHeight).toFixed(1));

    const next: CalibPoint[] = [
      ...points.filter((p) => p.landmark_id !== activeLandmark.id),
      {
        landmark_id: activeLandmark.id,
        label: activeLandmark.label,
        image_xy: [ix, iy],
        pitch_xy: [activeLandmark.pitch_x, activeLandmark.pitch_y],
      },
    ];
    onPointsChange(next);
    setShowPreview(false);

    // Auto-advance to next preset corner if still following the penalty box sequence
    const curPresetIdx = QUICK_PRESET_IDS.indexOf(activeLandmark.id);
    if (curPresetIdx >= 0 && curPresetIdx < QUICK_PRESET_IDS.length - 1) {
      setSelectedLandmarkId(QUICK_PRESET_IDS[curPresetIdx + 1]);
    }
  };

  return (
    <div className="flex flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <Crosshair className="size-4 text-[var(--ink)]" aria-hidden="true" />
          <span className="font-mono text-xs uppercase tracking-wider text-[var(--ink)]">
            Calibration · Frame {frameIndex}
          </span>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button type="button" className="btn-ghost" onClick={onRunAuto} disabled={busy}>
            <Sparkles className="size-3.5" aria-hidden="true" />
            Auto 29-KP
          </button>
          <button
            type="button"
            className="btn-ghost"
            onClick={() => {
              onPointsChange(points.slice(0, -1));
              setShowPreview(false);
            }}
            disabled={points.length === 0 || busy}
          >
            <RotateCcw className="size-3.5" aria-hidden="true" />
            Undo
          </button>
          <button
            type="button"
            className="btn-ghost"
            onClick={async () => {
              setShowPreview(false);
              await onClear();
            }}
            disabled={busy}
          >
            <Trash2 className="size-3.5" aria-hidden="true" />
            Reset
          </button>
          <button
            type="button"
            className="btn-primary"
            onClick={async () => {
              await onApplyManual();
              setShowPreview(true);
            }}
            disabled={points.length < 4 || busy}
          >
            <Check className="size-3.5" aria-hidden="true" />
            Apply ({points.length}/4+)
          </button>
        </div>
      </div>

      {/* Clickable image frame */}
      <div
        className="relative rounded-lg border border-[var(--hairline-strong)] bg-[var(--canvas)] overflow-hidden cursor-crosshair select-none"
        onClick={handleImageClick}
        role="application"
        aria-label="Click pitch landmarks on the frame to calibrate camera homography"
      >
        <img
          ref={imgRef}
          src={showPreview && previewUrl ? previewUrl : frameUrl}
          alt={`Calibration frame ${frameIndex}`}
          className="block w-full h-auto"
          draggable={false}
        />

        {/* Render placed points */}
        {!showPreview &&
          points.map((pt, i) => (
            <div
              key={pt.landmark_id}
              className="pointer-events-none absolute -translate-x-1/2 -translate-y-1/2 flex flex-col items-center"
              style={{
                left: `${(pt.image_xy[0] / frameWidth) * 100}%`,
                top: `${(pt.image_xy[1] / frameHeight) * 100}%`,
              }}
            >
              <span className="flex size-5 items-center justify-center rounded-full bg-white text-[10px] font-mono font-bold text-black ring-2 ring-black">
                {i + 1}
              </span>
              <span className="mt-1 whitespace-nowrap rounded bg-black/85 px-1.5 py-0.5 font-mono text-[10px] text-white border border-white/25">
                {pt.label}
              </span>
            </div>
          ))}

        {/* Active prompt chip */}
        <div className="pointer-events-none absolute top-2.5 left-2.5 rounded-md bg-black/85 border border-white/25 px-2.5 py-1 font-mono text-[11px] text-white">
          CLICK: <strong>{activeLandmark?.label ?? "—"}</strong>
        </div>
      </div>

      {/* Mini SVG Landmark Picker */}
      <div className="grid grid-cols-1 md:grid-cols-[1fr_220px] gap-3">
        <div className="rounded-lg border border-[var(--hairline)] bg-[var(--canvas)] p-2">
          <p className="eyebrow mb-1.5 px-1">Select FIFA Landmark, Then Click Frame</p>
          <svg
            viewBox="-4 -4 113 76"
            className="block w-full h-auto"
            role="group"
            aria-label="Selectable FIFA pitch landmarks"
          >
            <g fill="none" stroke="var(--hairline-strong)" strokeWidth={0.45}>
              <rect x={0} y={0} width={105} height={68} />
              <line x1={52.5} y1={0} x2={52.5} y2={68} />
              <circle cx={52.5} cy={34} r={9.15} />
              <rect x={0} y={13.84} width={16.5} height={40.32} />
              <rect x={0} y={24.84} width={5.5} height={18.32} />
              <rect x={88.5} y={13.84} width={16.5} height={40.32} />
              <rect x={99.5} y={24.84} width={5.5} height={18.32} />
            </g>
            {landmarks.map((lm) => {
              const isSelected = lm.id === selectedLandmarkId;
              const isPlaced = usedIds.has(lm.id);
              return (
                <g
                  key={lm.id}
                  transform={`translate(${lm.pitch_x}, ${lm.pitch_y})`}
                  className="cursor-pointer"
                  onClick={() => setSelectedLandmarkId(lm.id)}
                >
                  <title>{lm.label}</title>
                  <circle
                    r={isSelected ? 2.5 : 1.75}
                    fill={isPlaced ? "var(--ink)" : isSelected ? "var(--ink)" : "var(--canvas)"}
                    stroke="var(--ink)"
                    strokeWidth={isSelected ? 0.8 : 0.45}
                  />
                </g>
              );
            })}
          </svg>
        </div>

        <div className="rounded-lg border border-[var(--hairline)] bg-[var(--canvas)] p-2.5 flex flex-col gap-2">
          <p className="eyebrow">Placed ({points.length})</p>
          <div className="max-h-40 overflow-y-auto flex flex-col gap-1.5">
            {points.length === 0 ? (
              <p className="text-xs text-[var(--ink-subtle)]">
                Pick 4+ visible intersections (e.g. penalty box corners or center circle points).
              </p>
            ) : (
              points.map((pt, i) => (
                <div
                  key={pt.landmark_id}
                  className="flex items-center justify-between gap-2 rounded border border-[var(--hairline)] px-2 py-1 text-[11px] font-mono"
                >
                  <span className="truncate">
                    {i + 1}. {pt.label}
                  </span>
                  <span className="text-[var(--ink-subtle)] tabular shrink-0">
                    {Math.round(pt.image_xy[0])},{Math.round(pt.image_xy[1])}
                  </span>
                </div>
              ))
            )}
          </div>
          {statusMsg && (
            <p className="mt-auto border-t border-[var(--hairline)] pt-2 font-mono text-[11px] text-[var(--ink-muted)]">
              {statusMsg}
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
