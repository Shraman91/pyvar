"use client";

import React, { useState } from "react";
import type { OffsideResult, RadarPlayer } from "@/lib/types";

interface PitchRadarProps {
  players: RadarPlayer[];
  ballPitch: [number, number] | null;
  offside: OffsideResult | null;
  selectedAttackerId: number | null;
  onSelectAttacker: (trackId: number) => void;
}

const PITCH_L = 105;
const PITCH_W = 68;
const PAD = 6;

export function PitchRadar({
  players,
  ballPitch,
  offside,
  selectedAttackerId,
  onSelectAttacker,
}: PitchRadarProps) {
  const [hovered, setHovered] = useState<RadarPlayer | null>(null);
  const viewW = PITCH_L + PAD * 2;
  const viewH = PITCH_W + PAD * 2;

  const refX = offside?.offside_line_x_pitch ?? null;
  const ballX = ballPitch?.[0] ?? offside?.ball_x_pitch ?? null;
  const errM = (offside?.margin_of_error_cm ?? 0) / 100;
  const activeAttId = selectedAttackerId ?? offside?.attacker_id ?? null;

  return (
    <div className="tile flex flex-col">
      <div className="tile-header">
        <div>
          <p className="eyebrow">Tactical Radar</p>
          <h2 className="font-display text-sm font-semibold tracking-tight">
            105 × 68m Metric Plane
          </h2>
        </div>
        <span className="font-mono text-[11px] text-[var(--ink-subtle)] tabular">
          {players.length} ENTITIES
        </span>
      </div>

      <div className="p-3 sm:p-4 flex-1 flex flex-col gap-3">
        <div className="relative rounded-lg border border-[var(--hairline)] bg-[var(--canvas)] overflow-hidden">
          <svg
            viewBox={`0 0 ${viewW} ${viewH}`}
            className="block w-full h-auto"
            role="img"
            aria-label="Top-down football pitch radar showing player positions and offside line"
          >
            <g transform={`translate(${PAD}, ${PAD})`}>
              {/* Subtle mowed grass stripes in monochrome */}
              {Array.from({ length: 14 }).map((_, i) => (
                <rect
                  key={i}
                  x={i * (PITCH_L / 14)}
                  y={0}
                  width={PITCH_L / 14}
                  height={PITCH_W}
                  fill={i % 2 === 0 ? "var(--surface)" : "var(--canvas)"}
                />
              ))}

              {/* Offside zone wash */}
              {refX !== null && offside && offside.attack_direction === "right" && (
                <rect
                  x={Math.max(0, Math.min(PITCH_L, refX))}
                  y={0}
                  width={Math.max(0, PITCH_L - Math.max(0, Math.min(PITCH_L, refX)))}
                  height={PITCH_W}
                  fill="currentColor"
                  className="text-[var(--ink)]"
                  opacity={offside.is_offside ? 0.11 : 0.05}
                />
              )}
              {refX !== null && offside && offside.attack_direction === "left" && (
                <rect
                  x={0}
                  y={0}
                  width={Math.max(0, Math.min(PITCH_L, refX))}
                  height={PITCH_W}
                  fill="currentColor"
                  className="text-[var(--ink)]"
                  opacity={offside.is_offside ? 0.11 : 0.05}
                />
              )}

              {/* Uncertainty band */}
              {refX !== null && errM > 0.02 && (
                <rect
                  x={refX - errM}
                  y={0}
                  width={errM * 2}
                  height={PITCH_W}
                  fill="currentColor"
                  className="text-[var(--ink)]"
                  opacity={0.18}
                />
              )}

              {/* Pitch markings */}
              <g
                fill="none"
                stroke="currentColor"
                className="text-[var(--hairline-strong)]"
                strokeWidth={0.45}
              >
                <rect x={0} y={0} width={PITCH_L} height={PITCH_W} />
                <line x1={PITCH_L / 2} y1={0} x2={PITCH_L / 2} y2={PITCH_W} />
                <circle cx={PITCH_L / 2} cy={PITCH_W / 2} r={9.15} />
                <circle cx={PITCH_L / 2} cy={PITCH_W / 2} r={0.4} fill="currentColor" />

                {/* Left Penalty & Goal Box */}
                <rect x={0} y={(PITCH_W - 40.32) / 2} width={16.5} height={40.32} />
                <rect x={0} y={(PITCH_W - 18.32) / 2} width={5.5} height={18.32} />
                <circle cx={11} cy={PITCH_W / 2} r={0.35} fill="currentColor" />

                {/* Right Penalty & Goal Box */}
                <rect x={PITCH_L - 16.5} y={(PITCH_W - 40.32) / 2} width={16.5} height={40.32} />
                <rect x={PITCH_L - 5.5} y={(PITCH_W - 18.32) / 2} width={5.5} height={18.32} />
                <circle cx={PITCH_L - 11} cy={PITCH_W / 2} r={0.35} fill="currentColor" />

                {/* Goals */}
                <rect x={-1.8} y={(PITCH_W - 7.32) / 2} width={1.8} height={7.32} />
                <rect x={PITCH_L} y={(PITCH_W - 7.32) / 2} width={1.8} height={7.32} />
              </g>

              {/* Ball vertical guide line (if distinct from ref line) */}
              {ballX !== null && refX !== null && Math.abs(ballX - refX) > 0.25 && (
                <line
                  x1={ballX}
                  y1={0}
                  x2={ballX}
                  y2={PITCH_W}
                  stroke="currentColor"
                  className="text-[var(--ink-subtle)]"
                  strokeWidth={0.4}
                  strokeDasharray="1.8 1.5"
                />
              )}

              {/* Primary Offside Reference Line */}
              {refX !== null && (
                <line
                  x1={refX}
                  y1={-1.5}
                  x2={refX}
                  y2={PITCH_W + 1.5}
                  stroke="currentColor"
                  className="text-[var(--ink)]"
                  strokeWidth={0.85}
                />
              )}

              {/* Players */}
              {players.map((p) => {
                if (p.pitch_x < -4 || p.pitch_x > PITCH_L + 4 || p.pitch_y < -4 || p.pitch_y > PITCH_W + 4) {
                  return null;
                }
                const isSelected = p.track_id === activeAttId;
                const isDefRef = p.track_id === offside?.defender_id;
                const isGk = p.role === "goalkeeper" || p.team_id === "goalkeeper";
                const isRef = p.role === "referee" || p.team_id === "referee";

                return (
                  <g
                    key={`${p.track_id}-${p.role}`}
                    transform={`translate(${p.pitch_x}, ${p.pitch_y})`}
                    className={p.is_attacker ? "cursor-pointer" : "cursor-default"}
                    onClick={() => {
                      if (p.is_attacker && p.track_id >= 0) onSelectAttacker(p.track_id);
                    }}
                    onMouseEnter={() => setHovered(p)}
                    onMouseLeave={() => setHovered(null)}
                  >
                    {(isSelected || isDefRef) && (
                      <circle
                        r={3.2}
                        fill="none"
                        stroke="currentColor"
                        className="text-[var(--ink)]"
                        strokeWidth={0.45}
                        strokeDasharray={isDefRef ? "1 1" : undefined}
                      />
                    )}
                    {isGk ? (
                      <polygon
                        points="0,-2.1 2.1,0 0,2.1 -2.1,0"
                        fill="var(--ink)"
                        stroke="var(--canvas)"
                        strokeWidth={0.4}
                      />
                    ) : isRef ? (
                      <rect
                        x={-1.3}
                        y={-1.3}
                        width={2.6}
                        height={2.6}
                        fill="var(--ink-subtle)"
                      />
                    ) : (
                      <circle
                        r={1.9}
                        fill={p.is_attacker ? "var(--ink)" : "var(--canvas)"}
                        stroke="var(--ink)"
                        strokeWidth={0.55}
                      />
                    )}
                    <text
                      y={-2.8}
                      textAnchor="middle"
                      fontSize={2.4}
                      fontFamily="var(--font-mono), monospace"
                      fill="var(--ink)"
                      opacity={isSelected || isDefRef ? 1 : 0.65}
                    >
                      {p.track_id >= 0 ? p.track_id : ""}
                    </text>
                  </g>
                );
              })}

              {/* Ball */}
              {ballPitch && (
                <g transform={`translate(${ballPitch[0]}, ${ballPitch[1]})`}>
                  <circle r={2.3} fill="none" stroke="var(--ink)" strokeWidth={0.35} opacity={0.5} />
                  <circle r={1.15} fill="var(--ink)" stroke="var(--canvas)" strokeWidth={0.35} />
                </g>
              )}

              {/* Direction arrow */}
              {offside && (
                <text
                  x={PITCH_L / 2}
                  y={-2.2}
                  textAnchor="middle"
                  fontSize={2.7}
                  fontFamily="var(--font-mono), monospace"
                  fill="var(--ink-subtle)"
                  letterSpacing={0.5}
                >
                  {offside.attack_direction === "right" ? "ATTACK DIRECTION  →" : "←  ATTACK DIRECTION"}
                </text>
              )}
            </g>
          </svg>
        </div>

        {/* Compact legend + hover readout */}
        <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-[var(--ink-muted)]">
          <div className="flex flex-wrap items-center gap-3">
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-block size-2.5 rounded-full bg-[var(--ink)]" />
              ATT (Click)
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-block size-2.5 rounded-full border border-[var(--ink)] bg-[var(--canvas)]" />
              DEF
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-block size-2 rotate-45 bg-[var(--ink)]" />
              GK
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span className="inline-block size-2 bg-[var(--ink-subtle)]" />
              REF
            </span>
          </div>
          <span className="tabular text-[var(--ink)]">
            {hovered
              ? `#${hovered.track_id} · ${hovered.pitch_x.toFixed(1)}m, ${hovered.pitch_y.toFixed(1)}m (${hovered.body_part})`
              : refX !== null
              ? `LINE ${refX.toFixed(2)}m (${offside?.reference_source.replace("_", " ").toUpperCase()})`
              : "AWAITING CALIBRATION"}
          </span>
        </div>
      </div>
    </div>
  );
}
