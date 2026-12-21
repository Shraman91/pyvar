"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ArrowLeftRight,
  ChevronLeft,
  ChevronRight,
  Crosshair,
  Film,
  Flag,
  Layers,
  Moon,
  Pause,
  Play,
  SlidersHorizontal,
  Sun,
  Target,
  Trash2,
  Upload,
  Zap,
} from "lucide-react";
import { api } from "@/lib/api";
import type {
  AnalysisSummary,
  CalibPoint,
  ClipMeta,
  EvaluationPayload,
  HealthResponse,
  JobState,
  Landmark,
  RenderOptions,
} from "@/lib/types";
import { CalibrationCanvas } from "./CalibrationCanvas";
import { DecisionPanel } from "./DecisionPanel";
import { PitchRadar } from "./PitchRadar";
import { UploadDialog } from "./UploadDialog";

type ViewMode = "source" | "decision" | "compare" | "calibrate" | "export";
type SortField = "margin_m" | "track_id" | "pitch_x" | "pose_confidence";

const DEFAULT_RENDER_OPTIONS: RenderOptions = {
  theme: "monochrome",
  show_boxes: true,
  show_tracks: true,
  show_pose: true,
  show_minimap: true,
  show_pitch_mesh: true,
  show_offside_zone: true,
  show_zoom_inset: true,
  show_decision_card: true,
  show_header: true,
  show_ball_reticle: true,
};

const STAGE_ORDER = [
  { id: "loading_models", label: "Load models" },
  { id: "detecting", label: "Detect & track" },
  { id: "calibrating", label: "Calibrate pitch" },
  { id: "events", label: "Find passes" },
  { id: "done", label: "Ready" },
];

const OVERLAY_TOGGLES: Array<{ key: keyof Omit<RenderOptions, "theme">; label: string }> = [
  { key: "show_boxes", label: "Boxes" },
  { key: "show_tracks", label: "Trails" },
  { key: "show_pose", label: "Pose" },
  { key: "show_minimap", label: "Radar" },
  { key: "show_pitch_mesh", label: "Pitch Mesh" },
  { key: "show_offside_zone", label: "Offside Zone" },
  { key: "show_zoom_inset", label: "Magnifier" },
  { key: "show_decision_card", label: "Card" },
  { key: "show_ball_reticle", label: "Ball Reticle" },
];

function formatTimecode(frame: number, fps: number): string {
  const safeFps = fps > 0 ? fps : 25;
  const totalSec = Math.max(0, frame / safeFps);
  const mins = Math.floor(totalSec / 60);
  const secs = Math.floor(totalSec % 60);
  const centi = Math.floor((totalSec - Math.floor(totalSec)) * 100);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${String(centi).padStart(2, "0")}`;
}

export function VarStudio() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const jobUnsubRef = useRef<(() => void) | null>(null);
  const pollTimerRef = useRef<ReturnType<typeof setInterval> | null>(null);

  const [themeMode, setThemeMode] = useState<"dark" | "light">("dark");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [landmarks, setLandmarks] = useState<Landmark[]>([]);
  const [clips, setClips] = useState<ClipMeta[]>([]);
  const [activeClipId, setActiveClipId] = useState<string | null>(null);
  const [analysis, setAnalysis] = useState<AnalysisSummary | null>(null);
  const [evaluation, setEvaluation] = useState<EvaluationPayload | null>(null);
  const [uploadOpen, setUploadOpen] = useState(false);

  const [viewMode, setViewMode] = useState<ViewMode>("source");
  const [currentFrame, setCurrentFrame] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [compareSplit, setCompareSplit] = useState(50);
  const [exportBust, setExportBust] = useState<number>(Date.now());

  // Analysis & rule parameters
  const [stride, setStride] = useState<number>(2);
  const [preset, setPreset] = useState<"pro" | "fast">("pro");
  const [attackDirection, setAttackDirection] = useState<"auto" | "left" | "right">("auto");
  const [attackingTeam, setAttackingTeam] = useState<"auto" | "team_a" | "team_b">("auto");
  const [restartType, setRestartType] = useState<"open_play" | "throw_in" | "corner" | "goal_kick">("open_play");
  const [footMode, setFootMode] = useState<"pose" | "bottom_center" | "leading_edge">("pose");
  const [freezeSeconds, setFreezeSeconds] = useState<number>(2.0);
  const [renderOptions, setRenderOptions] = useState<RenderOptions>(DEFAULT_RENDER_OPTIONS);
  const [targetAttackerId, setTargetAttackerId] = useState<number | null>(null);
  const [useManualCalib, setUseManualCalib] = useState(true);

  // Calibration editor state
  const [calibPoints, setCalibPoints] = useState<CalibPoint[]>([]);
  const [calibBusy, setCalibBusy] = useState(false);
  const [calibStatus, setCalibStatus] = useState<string | null>(null);
  const [calibPreviewUrl, setCalibPreviewUrl] = useState<string | null>(null);

  // Jobs & status feedback
  const [activeJob, setActiveJob] = useState<JobState | null>(null);
  const [evaluating, setEvaluating] = useState(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [toast, setToast] = useState<string | null>(null);

  // Table sort
  const [sortField, setSortField] = useState<SortField>("margin_m");
  const [sortAsc, setSortAsc] = useState(false);

  const activeClip = useMemo(
    () => clips.find((c) => c.clip_id === activeClipId) ?? null,
    [clips, activeClipId]
  );

  const fps = activeClip?.fps ?? 25;
  const maxFrame = Math.max(0, (activeClip?.frame_count ?? 1) - 1);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    setTimeout(() => setToast((prev) => (prev === msg ? null : prev)), 3200);
  }, []);

  // Theme initialization & persistence
  useEffect(() => {
    const saved = typeof window !== "undefined" ? localStorage.getItem("pyvar-theme") : null;
    const mode = saved === "light" ? "light" : "dark";
    setThemeMode(mode);
    document.documentElement.classList.toggle("light", mode === "light");
  }, []);

  const toggleTheme = useCallback(() => {
    setThemeMode((prev) => {
      const next = prev === "dark" ? "light" : "dark";
      document.documentElement.classList.toggle("light", next === "light");
      try {
        localStorage.setItem("pyvar-theme", next);
      } catch {
        // ignore storage restrictions
      }
      return next;
    });
  }, []);

  const stopJobWatchers = useCallback(() => {
    if (jobUnsubRef.current) {
      jobUnsubRef.current();
      jobUnsubRef.current = null;
    }
    if (pollTimerRef.current) {
      clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  useEffect(() => stopJobWatchers, [stopJobWatchers]);

  const refreshClips = useCallback(async (preferredId?: string) => {
    try {
      const res = await api.listClips();
      setClips(res.clips);
      if (preferredId) {
        setActiveClipId(preferredId);
      } else if (res.clips.length > 0) {
        setActiveClipId((prev) =>
          prev && res.clips.some((c) => c.clip_id === prev) ? prev : res.clips[0].clip_id
        );
      } else {
        setActiveClipId(null);
      }
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Failed to load clips from API.");
    }
  }, []);

  // Initial bootstrap
  useEffect(() => {
    void (async () => {
      try {
        const [h, l] = await Promise.all([api.health(), api.landmarks()]);
        setHealth(h);
        setLandmarks(l.landmarks);
      } catch {
        setErrorBanner(
          "Backend API unreachable at :8000. Start it with: python main.py --serve"
        );
      }
      await refreshClips();
    })();
  }, [refreshClips]);

  // Load clip analysis & manual calibration whenever activeClip changes
  useEffect(() => {
    if (!activeClipId) {
      setAnalysis(null);
      setEvaluation(null);
      setCalibPoints([]);
      return;
    }
    setCurrentFrame(0);
    setEvaluation(null);
    setTargetAttackerId(null);
    setCalibPreviewUrl(null);
    setCalibStatus(null);
    setViewMode("source");
    setErrorBanner(null);

    const clip = clips.find((c) => c.clip_id === activeClipId);
    setCalibPoints(clip?.manual_calibration_points ?? []);

    if (clip?.has_analysis) {
      void api
        .getAnalysis(activeClipId)
        .then((sum) => {
          setAnalysis(sum);
          if (sum.pass_candidates.length > 0) {
            setCurrentFrame(sum.pass_candidates[0].frame_index);
          }
        })
        .catch(() => setAnalysis(null));
    } else {
      setAnalysis(null);
    }
  }, [activeClipId]); // eslint-disable-line react-hooks/exhaustive-deps

  // Sync HTML5 video currentTime with frame index when scrubbed externally
  const seekToFrame = useCallback(
    (frameIdx: number) => {
      const clamped = Math.max(0, Math.min(maxFrame, Math.round(frameIdx)));
      setCurrentFrame(clamped);
      const vid = videoRef.current;
      if (vid && fps > 0) {
        const target = clamped / fps;
        if (Math.abs(vid.currentTime - target) > 0.015) {
          vid.currentTime = target;
        }
      }
    },
    [fps, maxFrame]
  );

  // Reflect playback position onto frame counter
  useEffect(() => {
    const vid = videoRef.current;
    if (!vid) return;
    let raf = 0;
    const tick = () => {
      if (!vid.paused && !vid.ended) {
        setCurrentFrame(Math.min(maxFrame, Math.round(vid.currentTime * fps)));
        raf = requestAnimationFrame(tick);
      }
    };
    const onPlay = () => {
      setIsPlaying(true);
      raf = requestAnimationFrame(tick);
    };
    const onPause = () => {
      setIsPlaying(false);
      cancelAnimationFrame(raf);
      setCurrentFrame(Math.min(maxFrame, Math.round(vid.currentTime * fps)));
    };
    vid.addEventListener("play", onPlay);
    vid.addEventListener("pause", onPause);
    vid.addEventListener("ended", onPause);
    return () => {
      cancelAnimationFrame(raf);
      vid.removeEventListener("play", onPlay);
      vid.removeEventListener("pause", onPause);
      vid.removeEventListener("ended", onPause);
    };
  }, [activeClipId, fps, maxFrame, viewMode]);

  const togglePlayback = useCallback(() => {
    const vid = videoRef.current;
    if (!vid) return;
    if (vid.paused) void vid.play();
    else vid.pause();
  }, []);

  const watchJob = useCallback(
    (jobId: string, onDone: (job: JobState) => void) => {
      stopJobWatchers();

      const handleUpdate = (job: JobState) => {
        setActiveJob(job);
        if (job.status === "done" || job.status === "error") {
          stopJobWatchers();
          onDone(job);
        }
      };

      // Primary: SSE stream directly from :8000 (unbuffered)
      try {
        jobUnsubRef.current = api.subscribeJob(jobId, handleUpdate);
      } catch {
        // Fallback polling handled below
      }

      // Backup polling in case SSE drops on local proxy/browser
      pollTimerRef.current = setInterval(async () => {
        try {
          const res = await fetch(`/api/jobs/${jobId}`);
          if (res.ok) {
            const j = (await res.json()) as JobState;
            handleUpdate(j);
          }
        } catch {
          // ignore transient poll failures
        }
      }, 1500);
    },
    [stopJobWatchers]
  );

  const handleAnalyze = useCallback(async () => {
    if (!activeClipId) return;
    setErrorBanner(null);
    try {
      const res = await api.startAnalyze(activeClipId, {
        stride,
        preset,
        use_manual_calibration: useManualCalib,
      });
      setActiveJob(res.job);
      watchJob(res.job_id, async (job) => {
        if (job.status === "done") {
          await refreshClips(activeClipId);
          const sum = await api.getAnalysis(activeClipId);
          setAnalysis(sum);
          showToast(`Analysis complete — ${sum.pass_candidates.length} pass candidate(s)`);
          if (sum.pass_candidates.length > 0) {
            seekToFrame(sum.pass_candidates[0].frame_index);
          }
        } else {
          setErrorBanner(job.error || job.message);
        }
      });
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Failed to start analysis.");
    }
  }, [activeClipId, stride, preset, useManualCalib, watchJob, refreshClips, showToast, seekToFrame]);

  const handleEvaluate = useCallback(
    async (
      overrideFrame?: number,
      overrideAttacker?: number | null,
      overrideRenderOpts?: RenderOptions,
      switchToDecision = true
    ) => {
      if (!activeClipId) return;
      if (!analysis) {
        setErrorBanner("Analyze the clip first to detect players and ball before checking offside.");
        return;
      }
      setErrorBanner(null);
      setEvaluating(true);
      const frame = overrideFrame ?? currentFrame;
      const att = overrideAttacker === undefined ? targetAttackerId : overrideAttacker;
      const ro = overrideRenderOpts ?? renderOptions;

      try {
        const payload = await api.evaluateFrame(activeClipId, {
          pass_frame: frame,
          attack_direction: attackDirection,
          attacking_team: attackingTeam,
          target_attacker_id: att,
          restart_type: restartType,
          foot_mode: footMode,
          preset,
          use_manual_calibration: useManualCalib && Boolean(activeClip?.has_manual_calibration),
          render_options: ro,
        });
        setEvaluation(payload);
        if (switchToDecision && viewMode === "source") {
          setViewMode("decision");
        }
      } catch (err) {
        setErrorBanner(err instanceof Error ? err.message : "Frame evaluation failed.");
      } finally {
        setEvaluating(false);
      }
    },
    [
      activeClipId,
      analysis,
      currentFrame,
      targetAttackerId,
      renderOptions,
      attackDirection,
      attackingTeam,
      restartType,
      footMode,
      preset,
      useManualCalib,
      activeClip,
      viewMode,
    ]
  );

  const handleExportVideo = useCallback(async () => {
    if (!activeClipId || !evaluation) return;
    setErrorBanner(null);
    try {
      const res = await api.startExport(activeClipId, {
        pass_frame: evaluation.frame_index,
        attack_direction: attackDirection,
        attacking_team: attackingTeam,
        target_attacker_id: targetAttackerId,
        restart_type: restartType,
        foot_mode: footMode,
        preset,
        use_manual_calibration: useManualCalib && Boolean(activeClip?.has_manual_calibration),
        freeze_seconds: freezeSeconds,
        render_options: renderOptions,
      });
      setActiveJob(res.job);
      watchJob(res.job_id, async (job) => {
        if (job.status === "done") {
          setExportBust(Date.now());
          await refreshClips(activeClipId);
          setViewMode("export");
          showToast("H.264 VAR export ready for playback & download.");
        } else {
          setErrorBanner(job.error || job.message);
        }
      });
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Failed to start export.");
    }
  }, [
    activeClipId,
    evaluation,
    attackDirection,
    attackingTeam,
    targetAttackerId,
    restartType,
    footMode,
    preset,
    useManualCalib,
    activeClip,
    freezeSeconds,
    renderOptions,
    watchJob,
    refreshClips,
    showToast,
  ]);

  const handleSwapTeams = useCallback(async () => {
    if (!activeClipId || !analysis) return;
    try {
      const res = await api.swapTeams(activeClipId);
      setAnalysis((prev) => (prev ? { ...prev, team_swatches: res.team_swatches } : prev));
      showToast("Swapped Team A / Team B labels.");
      if (evaluation) {
        void handleEvaluate(evaluation.frame_index, null, renderOptions, false);
      }
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : "Failed to swap teams.");
    }
  }, [activeClipId, analysis, evaluation, handleEvaluate, renderOptions, showToast]);

  const handleDeleteClip = useCallback(
    async (clipId: string) => {
      try {
        await api.deleteClip(clipId);
        showToast("Clip deleted.");
        await refreshClips(activeClipId === clipId ? undefined : activeClipId ?? undefined);
      } catch (err) {
        setErrorBanner(err instanceof Error ? err.message : "Could not delete clip.");
      }
    },
    [activeClipId, refreshClips, showToast]
  );

  // Calibration handlers
  const handleAutoCalibrate = useCallback(async () => {
    if (!activeClipId) return;
    setCalibBusy(true);
    setCalibStatus("Running 29-keypoint SoccerNet detector...");
    try {
      const res = await api.autoCalibrate(activeClipId, currentFrame, preset);
      setCalibPreviewUrl(res.preview_data_url);
      setCalibStatus(
        res.calibrated
          ? `Auto calibrated · ${Math.round(res.confidence * 100)}% conf (${res.keypoints.length} keypoints, ${res.source})`
          : "Auto calibration confidence low — place 4+ points manually."
      );
    } catch (err) {
      setCalibStatus(err instanceof Error ? err.message : "Auto calibration error.");
    } finally {
      setCalibBusy(false);
    }
  }, [activeClipId, currentFrame, preset]);

  const handleApplyManualCalib = useCallback(async () => {
    if (!activeClipId || calibPoints.length < 4) return;
    setCalibBusy(true);
    setCalibStatus("Solving homography with DLT refinement...");
    try {
      const res = await api.manualCalibrate(activeClipId, currentFrame, calibPoints);
      setCalibPreviewUrl(res.preview_data_url);
      setCalibStatus(
        `Applied · ${Math.round(res.confidence * 100)}% conf · ${res.reprojection_error_m.toFixed(2)}m RMSE`
      );
      setUseManualCalib(true);
      await refreshClips(activeClipId);
      showToast("Manual homography saved and projected.");
    } catch (err) {
      setCalibStatus(err instanceof Error ? err.message : "Calibration failed.");
    } finally {
      setCalibBusy(false);
    }
  }, [activeClipId, calibPoints, currentFrame, refreshClips, showToast]);

  const handleClearCalib = useCallback(async () => {
    if (!activeClipId) return;
    setCalibBusy(true);
    try {
      await api.clearCalibration(activeClipId);
      setCalibPoints([]);
      setCalibPreviewUrl(null);
      setCalibStatus("Manual calibration cleared.");
      await refreshClips(activeClipId);
    } finally {
      setCalibBusy(false);
    }
  }, [activeClipId, refreshClips]);

  // Global keyboard shortcuts
  useEffect(() => {
    const onKey = (ev: KeyboardEvent) => {
      const tag = (ev.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA" || uploadOpen) return;
      if (ev.key === "ArrowLeft") {
        ev.preventDefault();
        seekToFrame(currentFrame - (ev.shiftKey ? 5 : 1));
      } else if (ev.key === "ArrowRight") {
        ev.preventDefault();
        seekToFrame(currentFrame + (ev.shiftKey ? 5 : 1));
      } else if (ev.key === " ") {
        ev.preventDefault();
        if (viewMode === "source") togglePlayback();
      } else if (ev.key.toLowerCase() === "p") {
        ev.preventDefault();
        void handleEvaluate();
      } else if (ev.key.toLowerCase() === "c") {
        ev.preventDefault();
        setViewMode((m) => (m === "calibrate" ? "source" : "calibrate"));
      } else if (ev.key.toLowerCase() === "e") {
        ev.preventDefault();
        if (evaluation) void handleExportVideo();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [
    currentFrame,
    evaluation,
    handleEvaluate,
    handleExportVideo,
    seekToFrame,
    togglePlayback,
    uploadOpen,
    viewMode,
  ]);

  const sortedAttackers = useMemo(() => {
    const list = evaluation?.offside?.attacker_evaluations ?? [];
    const copy = [...list];
    copy.sort((a, b) => {
      const va = a[sortField];
      const vb = b[sortField];
      return sortAsc ? Number(va) - Number(vb) : Number(vb) - Number(va);
    });
    return copy;
  }, [evaluation, sortField, sortAsc]);

  const handleSort = (field: SortField) => {
    if (sortField === field) setSortAsc((v) => !v);
    else {
      setSortField(field);
      setSortAsc(field === "track_id");
    }
  };

  const modelsReady = health
    ? Object.values(health.models).filter((m) => m.available).length
    : 0;
  const modelsTotal = health ? Object.keys(health.models).length : 0;
  const jobBusy = activeJob?.status === "queued" || activeJob?.status === "running";
  const exportBusy = jobBusy && activeJob?.kind === "export";
  const analyzeBusy = jobBusy && activeJob?.kind === "analyze";

  const uncertaintyEntries = Object.entries(evaluation?.offside?.uncertainty_breakdown ?? {});

  return (
    <div className="min-h-dvh flex flex-col">
      {/* Top SaaS Command Bar */}
      <header className="sticky top-0 z-30 border-b border-[var(--hairline)] bg-[color-mix(in_srgb,var(--canvas)_88%,transparent)] backdrop-blur-md">
        <div className="mx-auto flex w-full max-w-[1640px] flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3 min-w-0">
            <div className="flex size-9 shrink-0 items-center justify-center rounded-lg bg-[var(--accent-solid)] text-[var(--accent-ink)]">
              <Crosshair className="size-5 stroke-[2.2]" aria-hidden="true" />
            </div>
            <div className="min-w-0">
              <h1 className="font-display text-lg font-bold leading-none tracking-[-0.03em] text-[var(--ink)]">
                PYVAR
              </h1>
              <p className="mt-0.5 font-mono text-[10px] uppercase tracking-[0.16em] text-[var(--ink-subtle)]">
                Precision Offside Studio
              </p>
            </div>
          </div>

          <nav aria-label="Workspace actions" className="flex flex-wrap items-center gap-2">
            {/* Quick Clip Switcher */}
            {clips.length > 0 && (
              <label className="flex items-center gap-2 rounded-lg border border-[var(--hairline)] bg-[var(--surface)] px-2.5 py-1.5 text-xs">
                <Film className="size-3.5 text-[var(--ink-subtle)] shrink-0" aria-hidden="true" />
                <span className="visually-hidden">Active match clip</span>
                <select
                  value={activeClipId ?? ""}
                  onChange={(e) => setActiveClipId(e.target.value)}
                  className="bg-transparent font-mono text-xs text-[var(--ink)] focus:outline-none max-w-[180px] sm:max-w-[230px]"
                >
                  {clips.map((c) => (
                    <option key={c.clip_id} value={c.clip_id} className="bg-[var(--surface)] text-[var(--ink)]">
                      {c.name}
                    </option>
                  ))}
                </select>
              </label>
            )}

            {/* Backend Engine Status Pill */}
            <div
              className="hidden md:flex items-center gap-2 rounded-lg border border-[var(--hairline)] bg-[var(--surface)] px-2.5 py-1.5 font-mono text-[11px] text-[var(--ink-muted)] tabular"
              title="Python vision engine status"
            >
              <span
                className={`size-1.5 rounded-full ${
                  health ? "bg-[var(--ink)]" : "border border-[var(--ink-subtle)]"
                }`}
              />
              {health ? `${health.device.toUpperCase()} · ${modelsReady}/${modelsTotal} WEIGHTS` : "OFFLINE"}
            </div>

            <button
              type="button"
              className="btn-ghost px-2.5"
              onClick={toggleTheme}
              aria-label={`Switch to ${themeMode === "dark" ? "light" : "dark"} monochrome theme`}
            >
              {themeMode === "dark" ? (
                <Sun className="size-4" aria-hidden="true" />
              ) : (
                <Moon className="size-4" aria-hidden="true" />
              )}
            </button>

            <button type="button" className="btn-primary" onClick={() => setUploadOpen(true)}>
              <Upload className="size-3.5" aria-hidden="true" />
              Upload Clip
            </button>
          </nav>
        </div>
      </header>

      {/* Main Bento Grid Workspace */}
      <main id="workspace" className="mx-auto w-full max-w-[1640px] flex-1 p-4 sm:p-6 flex flex-col gap-4">
        {errorBanner && (
          <div
            role="alert"
            className="flex items-start justify-between gap-3 rounded-lg border border-[var(--ink)] bg-[var(--surface-elevated)] px-4 py-3 text-xs text-[var(--ink)]"
          >
            <div className="flex items-start gap-2.5">
              <AlertTriangle className="size-4 shrink-0 mt-0.5" aria-hidden="true" />
              <p className="font-mono">{errorBanner}</p>
            </div>
            <button
              type="button"
              className="font-mono text-[11px] underline shrink-0"
              onClick={() => setErrorBanner(null)}
            >
              Dismiss
            </button>
          </div>
        )}

        {toast && (
          <div
            role="status"
            aria-live="polite"
            className="fixed bottom-5 right-5 z-40 rounded-lg border border-[var(--ink)] bg-[var(--ink)] px-3.5 py-2 font-mono text-xs text-[var(--canvas)] shadow-lg"
          >
            {toast}
          </div>
        )}

        {/* Active background job banner */}
        {activeJob && (activeJob.status === "queued" || activeJob.status === "running") && (
          <section className="tile p-4 flex flex-col gap-2.5" aria-label="Job progress">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Activity className="size-4 animate-pulse" aria-hidden="true" />
                <span className="font-mono text-xs uppercase tracking-wider">
                  {activeJob.kind === "analyze" ? "Analyzing Clip" : "Rendering H.264 Export"} ·{" "}
                  {activeJob.message}
                </span>
              </div>
              <span className="font-mono text-xs tabular text-[var(--ink-muted)]">
                {Math.round(activeJob.progress * 100)}%
              </span>
            </div>
            <progress
              className="var-progress"
              max={100}
              value={activeJob.progress > 0 ? Math.round(activeJob.progress * 100) : undefined}
              aria-label="VAR pipeline progress"
            />
            {activeJob.kind === "analyze" && (
              <ol className="flex flex-wrap items-center gap-3 pt-0.5 font-mono text-[11px]">
                {STAGE_ORDER.map((s, idx) => {
                  const activeIdx = STAGE_ORDER.findIndex((st) => st.id === activeJob.stage);
                  const done = activeIdx > idx;
                  const current = activeIdx === idx;
                  return (
                    <li
                      key={s.id}
                      className={`inline-flex items-center gap-1.5 ${
                        current
                          ? "text-[var(--ink)] font-semibold"
                          : done
                          ? "text-[var(--ink-muted)] line-through"
                          : "text-[var(--ink-subtle)]"
                      }`}
                    >
                      <span
                        className={`size-1.5 rounded-full ${
                          done || current ? "bg-[var(--ink)]" : "border border-[var(--ink-subtle)]"
                        }`}
                      />
                      {s.label}
                    </li>
                  );
                })}
              </ol>
            )}
          </section>
        )}

        {/* Primary Hero Row: Review Viewport + Right Telemetry Rail */}
        <div className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_390px] gap-4 items-start">
          {/* Primary Video / Decision / Compare / Calibration Tile */}
          <section className="tile flex flex-col min-w-0" aria-label="Video review viewport">
            <div className="tile-header flex-wrap">
              <div className="flex items-center gap-3 min-w-0">
                <span className="eyebrow shrink-0">Viewport</span>
                <div role="tablist" aria-label="Viewport modes" className="flex flex-wrap items-center gap-1">
                  {(
                    [
                      { id: "source", label: "Source" },
                      { id: "decision", label: "Decision" },
                      { id: "compare", label: "Compare" },
                      { id: "calibrate", label: "Calibrate" },
                      { id: "export", label: "Exported MP4" },
                    ] as const
                  ).map((tab) => (
                    <button
                      key={tab.id}
                      type="button"
                      role="tab"
                      aria-selected={viewMode === tab.id}
                      onClick={() => setViewMode(tab.id)}
                      className={`rounded-md px-2.5 py-1 font-mono text-[11px] transition-colors ${
                        viewMode === tab.id
                          ? "bg-[var(--accent-solid)] text-[var(--accent-ink)] font-semibold"
                          : "text-[var(--ink-muted)] hover:bg-[var(--surface-hover)] hover:text-[var(--ink)]"
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>
              </div>
              {activeClip && (
                <div className="flex items-center gap-3 font-mono text-[11px] text-[var(--ink-subtle)] tabular">
                  <span>
                    {activeClip.width}×{activeClip.height}
                  </span>
                  <span>{fps.toFixed(2)} FPS</span>
                  <span className="text-[var(--ink)]">
                    F{String(currentFrame).padStart(4, "0")} / {formatTimecode(currentFrame, fps)}
                  </span>
                </div>
              )}
            </div>

            <div className="p-3 sm:p-4 flex flex-col gap-3">
              {!activeClip ? (
                <div className="flex flex-col items-center justify-center rounded-lg border border-dashed border-[var(--hairline-strong)] bg-[var(--canvas)] py-24 px-6 text-center">
                  <Film className="size-8 text-[var(--ink-subtle)] mb-3" aria-hidden="true" />
                  <p className="font-display text-base font-semibold">No match clip loaded</p>
                  <p className="mt-1 max-w-sm text-xs text-[var(--ink-muted)]">
                    Upload a single-camera football broadcast clip to run 29-keypoint pitch calibration, tracking, and pose-based Law 11 evaluation.
                  </p>
                  <button type="button" className="btn-primary mt-5" onClick={() => setUploadOpen(true)}>
                    <Upload className="size-3.5" aria-hidden="true" />
                    Upload First Clip
                  </button>
                </div>
              ) : viewMode === "calibrate" ? (
                <CalibrationCanvas
                  frameUrl={api.frameUrl(activeClip.clip_id, currentFrame)}
                  frameWidth={activeClip.width}
                  frameHeight={activeClip.height}
                  frameIndex={currentFrame}
                  landmarks={landmarks}
                  points={calibPoints}
                  onPointsChange={setCalibPoints}
                  onApplyManual={handleApplyManualCalib}
                  onRunAuto={handleAutoCalibrate}
                  onClear={handleClearCalib}
                  busy={calibBusy}
                  statusMsg={calibStatus}
                  previewUrl={calibPreviewUrl}
                />
              ) : viewMode === "decision" ? (
                <div className="relative rounded-lg border border-[var(--hairline)] bg-[var(--canvas)] overflow-hidden aspect-video flex items-center justify-center">
                  {evaluation?.annotated_image_data_url ? (
                    // eslint-disable-next-line @next/next/no-img-element
                    <img
                      src={evaluation.annotated_image_data_url}
                      alt={`VAR Law 11 decision graphic for frame ${evaluation.frame_index}`}
                      className="block w-full h-full object-contain"
                    />
                  ) : (
                    <div className="p-8 text-center">
                      <Target className="size-7 mx-auto mb-2 text-[var(--ink-subtle)]" aria-hidden="true" />
                      <p className="font-display text-sm font-semibold">No Decision Frame Rendered</p>
                      <p className="mt-1 text-xs text-[var(--ink-muted)]">
                        {analysis
                          ? "Scrub to a pass frame and press Mark Pass Frame (P) to render the offside overlay."
                          : "Run Analyze Clip first, then mark a pass frame to compute Law 11 geometry."}
                      </p>
                    </div>
                  )}
                </div>
              ) : viewMode === "compare" ? (
                <div className="flex flex-col gap-2">
                  <div className="relative rounded-lg border border-[var(--hairline)] bg-[var(--canvas)] overflow-hidden aspect-video select-none">
                    {/* eslint-disable-next-line @next/next/no-img-element */}
                    <img
                      src={api.frameUrl(activeClip.clip_id, evaluation?.frame_index ?? currentFrame)}
                      alt="Original source frame"
                      className="block w-full h-full object-contain"
                    />
                    {evaluation?.annotated_image_data_url && (
                      <div
                        className="absolute inset-0 overflow-hidden"
                        style={{ clipPath: `inset(0 ${100 - compareSplit}% 0 0)` }}
                      >
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img
                          src={evaluation.annotated_image_data_url}
                          alt="Annotated VAR overlay frame"
                          className="block w-full h-full object-contain"
                        />
                      </div>
                    )}
                    <div
                      className="pointer-events-none absolute inset-y-0 w-px bg-[var(--ink)]"
                      style={{ left: `${compareSplit}%` }}
                    >
                      <span className="absolute top-3 left-2 rounded bg-black/80 px-1.5 py-0.5 font-mono text-[10px] text-white border border-white/25 whitespace-nowrap">
                        VAR
                      </span>
                      <span className="absolute top-3 right-2 rounded bg-black/80 px-1.5 py-0.5 font-mono text-[10px] text-white border border-white/25 whitespace-nowrap">
                        RAW
                      </span>
                    </div>
                  </div>
                  <div className="flex items-center gap-3 font-mono text-[11px] text-[var(--ink-muted)]">
                    <span>SPLIT</span>
                    <input
                      type="range"
                      min={0}
                      max={100}
                      value={compareSplit}
                      onChange={(e) => setCompareSplit(Number(e.target.value))}
                      className="var-scrubber"
                      aria-label="Compare split-screen overlay position"
                    />
                    <span className="tabular w-9 text-right">{compareSplit}%</span>
                  </div>
                </div>
              ) : viewMode === "export" ? (
                <div className="relative rounded-lg border border-[var(--hairline)] bg-[var(--canvas)] overflow-hidden aspect-video flex items-center justify-center">
                  {activeClip.has_export ? (
                    <video
                      key={`exp-${activeClip.clip_id}-${exportBust}`}
                      src={api.exportVideoUrl(activeClip.clip_id, exportBust)}
                      controls
                      playsInline
                      className="block w-full h-full object-contain"
                    />
                  ) : (
                    <div className="p-8 text-center">
                      <Film className="size-7 mx-auto mb-2 text-[var(--ink-subtle)]" aria-hidden="true" />
                      <p className="font-display text-sm font-semibold">No H.264 Export Yet</p>
                      <p className="mt-1 text-xs text-[var(--ink-muted)]">
                        Evaluate a pass frame and click Export Freeze-Frame MP4 to render a playable broadcast clip.
                      </p>
                    </div>
                  )}
                </div>
              ) : (
                <div className="relative rounded-lg border border-[var(--hairline)] bg-[var(--canvas)] overflow-hidden aspect-video">
                  <video
                    ref={videoRef}
                    key={activeClip.clip_id}
                    src={api.videoUrl(activeClip.clip_id)}
                    playsInline
                    preload="metadata"
                    className="block w-full h-full object-contain"
                    onClick={togglePlayback}
                  />
                </div>
              )}

              {/* Timeline Scrubber with Pass Candidate & Goal-Line Ticks */}
              {activeClip && (
                <div className="flex flex-col gap-2 pt-1">
                  <div className="relative">
                    {/* Event ticks track */}
                    <div className="pointer-events-none absolute inset-x-[7px] top-0 h-2">
                      {analysis?.pass_candidates.map((pc) => {
                        const pct = maxFrame > 0 ? (pc.frame_index / maxFrame) * 100 : 0;
                        return (
                          <span
                            key={`pc-${pc.frame_index}`}
                            style={{ left: `${pct}%` }}
                            className="absolute -translate-x-1/2 h-2 w-1 rounded-full bg-[var(--ink)] opacity-80"
                            title={`Pass candidate F${pc.frame_index}`}
                          />
                        );
                      })}
                      {analysis?.goal_events.map((ge, i) => {
                        const pct = maxFrame > 0 ? (ge.frame_index / maxFrame) * 100 : 0;
                        return (
                          <span
                            key={`ge-${i}-${ge.frame_index}`}
                            style={{ left: `${pct}%` }}
                            className="absolute -translate-x-1/2 h-2.5 w-1.5 rounded-sm border border-[var(--ink)] bg-[var(--canvas)]"
                            title={`Goal-line alert F${ge.frame_index}`}
                          />
                        );
                      })}
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={maxFrame}
                      value={currentFrame}
                      onChange={(e) => seekToFrame(Number(e.target.value))}
                      className="var-scrubber mt-1"
                      aria-label="Frame-by-frame clip scrubber"
                    />
                  </div>

                  {/* Transport Bar */}
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <button
                        type="button"
                        className="btn-ghost px-2.5 font-mono text-xs"
                        onClick={() => seekToFrame(currentFrame - 5)}
                        title="Back 5 frames (Shift+Left)"
                      >
                        -5
                      </button>
                      <button
                        type="button"
                        className="btn-ghost px-2"
                        onClick={() => seekToFrame(currentFrame - 1)}
                        aria-label="Previous frame"
                      >
                        <ChevronLeft className="size-4" aria-hidden="true" />
                      </button>
                      <button
                        type="button"
                        className="btn-ghost px-3"
                        onClick={togglePlayback}
                        disabled={viewMode !== "source"}
                        aria-label={isPlaying ? "Pause clip" : "Play clip"}
                      >
                        {isPlaying ? (
                          <Pause className="size-4" aria-hidden="true" />
                        ) : (
                          <Play className="size-4" aria-hidden="true" />
                        )}
                      </button>
                      <button
                        type="button"
                        className="btn-ghost px-2"
                        onClick={() => seekToFrame(currentFrame + 1)}
                        aria-label="Next frame"
                      >
                        <ChevronRight className="size-4" aria-hidden="true" />
                      </button>
                      <button
                        type="button"
                        className="btn-ghost px-2.5 font-mono text-xs"
                        onClick={() => seekToFrame(currentFrame + 5)}
                        title="Forward 5 frames (Shift+Right)"
                      >
                        +5
                      </button>
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      <span className="hidden lg:inline font-mono text-[10px] text-[var(--ink-subtle)]">
                        KEYS: ←/→ · SPACE · P · C · E
                      </span>
                      <button
                        type="button"
                        className="btn-primary"
                        onClick={() => void handleEvaluate()}
                        disabled={!analysis || evaluating}
                      >
                        <Flag className="size-3.5" aria-hidden="true" />
                        {evaluating ? "Evaluating..." : "Mark Pass Frame"}
                      </button>
                    </div>
                  </div>
                </div>
              )}
            </div>
          </section>

          {/* Right Telemetry Rail */}
          <aside className="flex flex-col gap-4 min-w-0" aria-label="Decision and tactical radar">
            <DecisionPanel
              clipId={activeClipId ?? ""}
              evaluation={evaluation}
              evaluating={evaluating}
              hasExport={Boolean(activeClip?.has_export)}
              onExportVideo={() => void handleExportVideo()}
              exportBusy={exportBusy}
            />
            <PitchRadar
              players={evaluation?.radar_players ?? []}
              ballPitch={evaluation?.ball_pitch ?? null}
              offside={evaluation?.offside ?? null}
              selectedAttackerId={targetAttackerId}
              onSelectAttacker={(tid) => {
                setTargetAttackerId(tid);
                void handleEvaluate(evaluation?.frame_index ?? currentFrame, tid, renderOptions, false);
              }}
            />
          </aside>
        </div>

        {/* Lower Bento Row: Controls | Events | Library */}
        <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
          {/* Pipeline & Law 11 Controls Tile */}
          <section className="tile flex flex-col" aria-label="Pipeline and overlay controls">
            <div className="tile-header">
              <div>
                <p className="eyebrow">Engine & Rules</p>
                <h2 className="font-display text-sm font-semibold tracking-tight">
                  Pipeline Controls
                </h2>
              </div>
              <SlidersHorizontal className="size-4 text-[var(--ink-subtle)]" aria-hidden="true" />
            </div>

            <div className="p-4 flex flex-col gap-4">
              <div className="grid grid-cols-2 gap-2.5">
                <label className="flex flex-col gap-1 text-[11px] font-mono text-[var(--ink-subtle)]">
                  PRESET
                  <select
                    value={preset}
                    onChange={(e) => setPreset(e.target.value as "pro" | "fast")}
                    className="rounded-md border border-[var(--hairline)] bg-[var(--canvas)] px-2.5 py-2 text-xs text-[var(--ink)]"
                  >
                    <option value="pro">PRO (YOLO11m + 29-KP)</option>
                    <option value="fast">FAST (COCO + Hough)</option>
                  </select>
                </label>

                <label className="flex flex-col gap-1 text-[11px] font-mono text-[var(--ink-subtle)]">
                  FRAME STRIDE
                  <select
                    value={stride}
                    onChange={(e) => setStride(Number(e.target.value))}
                    className="rounded-md border border-[var(--hairline)] bg-[var(--canvas)] px-2.5 py-2 text-xs text-[var(--ink)]"
                  >
                    <option value={1}>Stride 1 (Max Precision)</option>
                    <option value={2}>Stride 2 (Balanced)</option>
                    <option value={3}>Stride 3 (Fast CPU)</option>
                  </select>
                </label>
              </div>

              <button
                type="button"
                className="btn-primary w-full"
                onClick={() => void handleAnalyze()}
                disabled={!activeClip || analyzeBusy}
              >
                <Zap className="size-3.5" aria-hidden="true" />
                {analyzeBusy
                  ? "Analyzing..."
                  : analysis
                  ? "Re-Analyze Clip"
                  : "Analyze Clip"}
              </button>

              <div className="grid grid-cols-2 gap-2.5 border-t border-[var(--hairline)] pt-3">
                <label className="flex flex-col gap-1 text-[11px] font-mono text-[var(--ink-subtle)]">
                  ATTACK DIRECTION
                  <select
                    value={attackDirection}
                    onChange={(e) => setAttackDirection(e.target.value as "auto" | "left" | "right")}
                    className="rounded-md border border-[var(--hairline)] bg-[var(--canvas)] px-2.5 py-1.5 text-xs text-[var(--ink)]"
                  >
                    <option value="auto">Auto-infer</option>
                    <option value="right">Left → Right</option>
                    <option value="left">Right → Left</option>
                  </select>
                </label>

                <label className="flex flex-col gap-1 text-[11px] font-mono text-[var(--ink-subtle)]">
                  ATTACKING TEAM
                  <select
                    value={attackingTeam}
                    onChange={(e) => setAttackingTeam(e.target.value as "auto" | "team_a" | "team_b")}
                    className="rounded-md border border-[var(--hairline)] bg-[var(--canvas)] px-2.5 py-1.5 text-xs text-[var(--ink)]"
                  >
                    <option value="auto">Auto (Ball-side)</option>
                    <option value="team_a">Team A</option>
                    <option value="team_b">Team B</option>
                  </select>
                </label>

                <label className="flex flex-col gap-1 text-[11px] font-mono text-[var(--ink-subtle)]">
                  RESTART TYPE
                  <select
                    value={restartType}
                    onChange={(e) =>
                      setRestartType(
                        e.target.value as "open_play" | "throw_in" | "corner" | "goal_kick"
                      )
                    }
                    className="rounded-md border border-[var(--hairline)] bg-[var(--canvas)] px-2.5 py-1.5 text-xs text-[var(--ink)]"
                  >
                    <option value="open_play">Open Play</option>
                    <option value="throw_in">Throw-in (Exempt)</option>
                    <option value="corner">Corner (Exempt)</option>
                    <option value="goal_kick">Goal Kick (Exempt)</option>
                  </select>
                </label>

                <label className="flex flex-col gap-1 text-[11px] font-mono text-[var(--ink-subtle)]">
                  BODY-PART RULE
                  <select
                    value={footMode}
                    onChange={(e) =>
                      setFootMode(e.target.value as "pose" | "bottom_center" | "leading_edge")
                    }
                    className="rounded-md border border-[var(--hairline)] bg-[var(--canvas)] px-2.5 py-1.5 text-xs text-[var(--ink)]"
                  >
                    <option value="pose">Pose (Law 11)</option>
                    <option value="bottom_center">Bottom Center</option>
                    <option value="leading_edge">Leading Edge</option>
                  </select>
                </label>
              </div>

              {/* Team Swatches & Swap */}
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[var(--hairline)] bg-[var(--canvas)] px-3 py-2">
                <div className="flex items-center gap-3 font-mono text-[11px]">
                  <span className="inline-flex items-center gap-1.5">
                    <span
                      className="size-3 rounded-sm border border-[var(--hairline-strong)]"
                      style={{ backgroundColor: analysis?.team_swatches?.team_a ?? "#e5e5e5" }}
                    />
                    Team A
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span
                      className="size-3 rounded-sm border border-[var(--hairline-strong)]"
                      style={{ backgroundColor: analysis?.team_swatches?.team_b ?? "#3b3b3f" }}
                    />
                    Team B
                  </span>
                </div>
                <button
                  type="button"
                  className="btn-ghost min-h-[1.85rem] px-2.5 text-[11px]"
                  onClick={() => void handleSwapTeams()}
                  disabled={!analysis}
                >
                  <ArrowLeftRight className="size-3" aria-hidden="true" />
                  Swap Teams
                </button>
              </div>

              {/* Render Theme + Freeze Duration */}
              <div className="grid grid-cols-2 gap-2.5">
                <label className="flex flex-col gap-1 text-[11px] font-mono text-[var(--ink-subtle)]">
                  OVERLAY THEME
                  <select
                    value={renderOptions.theme}
                    onChange={(e) => {
                      const next = {
                        ...renderOptions,
                        theme: e.target.value as "monochrome" | "broadcast",
                      };
                      setRenderOptions(next);
                      if (evaluation) void handleEvaluate(evaluation.frame_index, targetAttackerId, next, false);
                    }}
                    className="rounded-md border border-[var(--hairline)] bg-[var(--canvas)] px-2.5 py-1.5 text-xs text-[var(--ink)]"
                  >
                    <option value="monochrome">Monochrome Editorial</option>
                    <option value="broadcast">Broadcast Accent</option>
                  </select>
                </label>

                <label className="flex flex-col gap-1 text-[11px] font-mono text-[var(--ink-subtle)]">
                  FREEZE DURATION
                  <select
                    value={freezeSeconds}
                    onChange={(e) => setFreezeSeconds(Number(e.target.value))}
                    className="rounded-md border border-[var(--hairline)] bg-[var(--canvas)] px-2.5 py-1.5 text-xs text-[var(--ink)]"
                  >
                    <option value={1.5}>1.5s</option>
                    <option value={2.0}>2.0s</option>
                    <option value={3.0}>3.0s</option>
                    <option value={4.0}>4.0s</option>
                  </select>
                </label>
              </div>

              {/* Overlay toggles */}
              <div className="flex flex-col gap-1.5 border-t border-[var(--hairline)] pt-3">
                <p className="eyebrow flex items-center gap-1.5">
                  <Layers className="size-3" aria-hidden="true" />
                  Overlay Layers
                </p>
                <div className="flex flex-wrap gap-1.5">
                  {OVERLAY_TOGGLES.map((t) => {
                    const active = renderOptions[t.key];
                    return (
                      <button
                        key={t.key}
                        type="button"
                        aria-pressed={active}
                        className="btn-ghost min-h-[1.75rem] px-2.5 py-0.5 text-[11px] font-mono"
                        onClick={() => {
                          const next = { ...renderOptions, [t.key]: !active };
                          setRenderOptions(next);
                          if (evaluation) {
                            void handleEvaluate(evaluation.frame_index, targetAttackerId, next, false);
                          }
                        }}
                      >
                        {t.label}
                      </button>
                    );
                  })}
                </div>
              </div>

              {activeClip?.has_manual_calibration && (
                <label className="flex items-center gap-2 text-xs font-mono text-[var(--ink-muted)] cursor-pointer">
                  <input
                    type="checkbox"
                    checked={useManualCalib}
                    onChange={(e) => setUseManualCalib(e.target.checked)}
                    className="size-3.5 rounded border-[var(--hairline-strong)]"
                  />
                  Prefer saved manual calibration
                </label>
              )}
            </div>
          </section>

          {/* Pass Candidates & Goal-Line Alerts Tile */}
          <section className="tile flex flex-col" aria-label="Detected pass candidates and goal-line events">
            <div className="tile-header">
              <div>
                <p className="eyebrow">Event Timeline</p>
                <h2 className="font-display text-sm font-semibold tracking-tight">
                  Pass Candidates & Alerts
                </h2>
              </div>
              <span className="font-mono text-[11px] tabular text-[var(--ink-subtle)]">
                {analysis ? `${analysis.pass_candidates.length} KICKS` : "—"}
              </span>
            </div>

            <div className="p-4 flex-1 flex flex-col gap-3">
              {!analysis ? (
                <p className="text-xs text-[var(--ink-subtle)]">
                  Run clip analysis to rank ball-release moments and check Law 10 goal-line crossings.
                </p>
              ) : (
                <>
                  {analysis.goal_events.length > 0 && (
                    <div className="flex flex-col gap-1.5">
                      <p className="eyebrow">Goal-Line Crossing (Law 10)</p>
                      {analysis.goal_events.map((ge, idx) => (
                        <button
                          key={idx}
                          type="button"
                          onClick={() => seekToFrame(ge.frame_index)}
                          className="w-full rounded-lg border border-[var(--ink)] bg-[var(--surface-elevated)] px-3 py-2 text-left transition-colors hover:bg-[var(--surface-hover)]"
                        >
                          <div className="flex items-center justify-between font-mono text-[11px]">
                            <span className="font-semibold">
                              GOAL CHECK · {ge.side.toUpperCase()}
                            </span>
                            <span className="tabular">F{ge.frame_index}</span>
                          </div>
                          <p className="mt-0.5 text-[11px] text-[var(--ink-muted)]">
                            {ge.explanation}
                          </p>
                        </button>
                      ))}
                    </div>
                  )}

                  <div className="flex flex-col gap-1.5 max-h-[360px] overflow-y-auto pr-0.5">
                    {analysis.pass_candidates.length === 0 ? (
                      <p className="text-xs text-[var(--ink-subtle)]">
                        No automatic kick spikes detected. Scrub manually to the release frame and click Mark Pass Frame.
                      </p>
                    ) : (
                      analysis.pass_candidates.map((pc, idx) => {
                        const selected = Math.abs(pc.frame_index - currentFrame) <= stride;
                        return (
                          <button
                            key={pc.frame_index}
                            type="button"
                            onClick={() => {
                              seekToFrame(pc.frame_index);
                              void handleEvaluate(pc.frame_index, null, renderOptions, true);
                            }}
                            className={`w-full rounded-lg border px-3 py-2.5 text-left transition-colors ${
                              selected
                                ? "border-[var(--ink)] bg-[var(--surface-elevated)]"
                                : "border-[var(--hairline)] bg-[var(--canvas)] hover:bg-[var(--surface-hover)]"
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2 font-mono text-xs">
                              <span className="font-semibold tabular">
                                #{idx + 1} · Frame {pc.frame_index}
                              </span>
                              <span className="rounded border border-[var(--hairline-strong)] px-1.5 py-0.5 text-[10px] tabular">
                                {Math.round(pc.confidence * 100)}% CONF
                              </span>
                            </div>
                            <div className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-0.5 font-mono text-[10px] text-[var(--ink-subtle)] tabular">
                              <span>{formatTimecode(pc.frame_index, fps)}</span>
                              <span>
                                P{pc.passer_id ?? "?"} → R{pc.receiver_id ?? "?"}
                              </span>
                              <span>Δ{pc.direction_change_deg.toFixed(0)}°</span>
                              <span>a={pc.accel_magnitude.toFixed(1)}</span>
                            </div>
                          </button>
                        );
                      })
                    )}
                  </div>

                  <div className="mt-auto border-t border-[var(--hairline)] pt-2.5 flex flex-wrap justify-between gap-2 font-mono text-[10px] text-[var(--ink-subtle)] tabular">
                    <span>CALIBRATED: {Math.round(analysis.calibrated_frame_ratio * 100)}%</span>
                    <span>CUTS: {analysis.scene_cuts.length}</span>
                    <span>{analysis.elapsed_sec.toFixed(1)}s</span>
                  </div>
                </>
              )}
            </div>
          </section>

          {/* Clip Library Tile */}
          <section className="tile flex flex-col" aria-label="Clip library">
            <div className="tile-header">
              <div>
                <p className="eyebrow">Workspace Assets</p>
                <h2 className="font-display text-sm font-semibold tracking-tight">
                  Clip Library
                </h2>
              </div>
              <span className="font-mono text-[11px] tabular text-[var(--ink-subtle)]">
                {clips.length} CLIPS
              </span>
            </div>

            <div className="p-4 flex-1 flex flex-col gap-2.5 max-h-[460px] overflow-y-auto">
              {clips.length === 0 ? (
                <p className="text-xs text-[var(--ink-subtle)]">
                  Uploaded videos and seeded benchmarks appear here.
                </p>
              ) : (
                clips.map((c) => {
                  const isActive = c.clip_id === activeClipId;
                  return (
                    <div
                      key={c.clip_id}
                      className={`group flex gap-3 rounded-lg border p-2 transition-colors ${
                        isActive
                          ? "border-[var(--ink)] bg-[var(--surface-elevated)]"
                          : "border-[var(--hairline)] bg-[var(--canvas)] hover:bg-[var(--surface-hover)]"
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => setActiveClipId(c.clip_id)}
                        className="flex flex-1 min-w-0 items-center gap-3 text-left"
                      >
                        {/* eslint-disable-next-line @next/next/no-img-element */}
                        <img
                          src={api.thumbUrl(c.clip_id)}
                          alt=""
                          className="h-14 w-24 shrink-0 rounded border border-[var(--hairline)] object-cover bg-black"
                        />
                        <div className="min-w-0 flex-1">
                          <p className="truncate font-display text-xs font-semibold text-[var(--ink)]">
                            {c.name}
                          </p>
                          <p className="mt-0.5 font-mono text-[10px] text-[var(--ink-subtle)] tabular">
                            {c.width}×{c.height} · {c.fps.toFixed(1)}fps · {c.duration_sec.toFixed(1)}s
                          </p>
                          <div className="mt-1.5 flex flex-wrap gap-1">
                            {c.has_analysis && (
                              <span className="rounded bg-[var(--ink)] px-1.5 py-0.5 font-mono text-[9px] font-semibold text-[var(--canvas)]">
                                ANALYZED
                              </span>
                            )}
                            {c.has_manual_calibration && (
                              <span className="rounded border border-[var(--hairline-strong)] px-1.5 py-0.5 font-mono text-[9px]">
                                CALIBRATED
                              </span>
                            )}
                            {c.has_export && (
                              <span className="rounded border border-[var(--hairline-strong)] px-1.5 py-0.5 font-mono text-[9px]">
                                EXPORTED
                              </span>
                            )}
                          </div>
                        </div>
                      </button>
                      {!c.is_sample && (
                        <button
                          type="button"
                          onClick={() => void handleDeleteClip(c.clip_id)}
                          className="self-start rounded p-1.5 text-[var(--ink-subtle)] hover:bg-[var(--surface-hover)] hover:text-[var(--ink)]"
                          aria-label={`Delete ${c.name}`}
                        >
                          <Trash2 className="size-3.5" aria-hidden="true" />
                        </button>
                      )}
                    </div>
                  );
                })
              )}
            </div>
          </section>
        </div>

        {/* Bottom Bento Row: Per-Attacker Evaluation Table + Accuracy & Limits Notice */}
        <div className="grid grid-cols-1 xl:grid-cols-[minmax(0,1fr)_390px] gap-4">
          <section className="tile flex flex-col min-w-0" aria-label="Per-attacker offside evaluations">
            <div className="tile-header">
              <div>
                <p className="eyebrow">Frame Breakdown</p>
                <h2 className="font-display text-sm font-semibold tracking-tight">
                  Per-Attacker Evaluations
                </h2>
              </div>
              <span className="font-mono text-[11px] tabular text-[var(--ink-subtle)]">
                {sortedAttackers.length} ATTACKERS
              </span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left border-collapse">
                <thead>
                  <tr className="border-b border-[var(--hairline)] font-mono text-[10px] uppercase tracking-wider text-[var(--ink-subtle)]">
                    <th className="py-2.5 px-4">
                      <button type="button" onClick={() => handleSort("track_id")} className="hover:text-[var(--ink)]">
                        Player ID
                      </button>
                    </th>
                    <th className="py-2.5 px-3">
                      <button type="button" onClick={() => handleSort("pitch_x")} className="hover:text-[var(--ink)]">
                        X (m)
                      </button>
                    </th>
                    <th className="py-2.5 px-3">Y (m)</th>
                    <th className="py-2.5 px-3">
                      <button type="button" onClick={() => handleSort("margin_m")} className="hover:text-[var(--ink)]">
                        Margin
                      </button>
                    </th>
                    <th className="py-2.5 px-3">Body Part</th>
                    <th className="py-2.5 px-3">
                      <button type="button" onClick={() => handleSort("pose_confidence")} className="hover:text-[var(--ink)]">
                        Pose Conf
                      </button>
                    </th>
                    <th className="py-2.5 px-4 text-right">Verdict</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--hairline)] font-mono text-xs tabular">
                  {sortedAttackers.length === 0 ? (
                    <tr>
                      <td colSpan={7} className="py-8 px-4 text-center text-[var(--ink-subtle)] font-sans">
                        Evaluate a pass frame to inspect every attacking player against the offside line.
                      </td>
                    </tr>
                  ) : (
                    sortedAttackers.map((att) => {
                      const isTarget =
                        (targetAttackerId ?? evaluation?.offside?.attacker_id) === att.track_id;
                      return (
                        <tr
                          key={att.track_id}
                          onClick={() => {
                            setTargetAttackerId(att.track_id);
                            void handleEvaluate(
                              evaluation?.frame_index ?? currentFrame,
                              att.track_id,
                              renderOptions,
                              false
                            );
                          }}
                          className={`cursor-pointer transition-colors ${
                            isTarget
                              ? "bg-[var(--surface-elevated)] text-[var(--ink)]"
                              : "hover:bg-[var(--surface-hover)] text-[var(--ink-muted)]"
                          }`}
                        >
                          <td className="py-2.5 px-4 font-semibold text-[var(--ink)]">
                            #{att.track_id}
                          </td>
                          <td className="py-2.5 px-3">{att.pitch_x.toFixed(2)}</td>
                          <td className="py-2.5 px-3">{att.pitch_y.toFixed(2)}</td>
                          <td className="py-2.5 px-3 font-medium">
                            {att.margin_m >= 0 ? "+" : ""}
                            {att.margin_m.toFixed(2)}m ({att.margin_cm >= 0 ? "+" : ""}
                            {att.margin_cm.toFixed(1)}cm)
                          </td>
                          <td className="py-2.5 px-3 uppercase">{att.body_part}</td>
                          <td className="py-2.5 px-3">{Math.round(att.pose_confidence * 100)}%</td>
                          <td className="py-2.5 px-4 text-right">
                            <span
                              className={`inline-block rounded px-2 py-0.5 text-[10px] font-semibold ${
                                att.is_offside
                                  ? "bg-[var(--ink)] text-[var(--canvas)]"
                                  : "border border-[var(--hairline-strong)] text-[var(--ink)]"
                              }`}
                            >
                              {att.verdict.replace("_", " ")}
                            </span>
                          </td>
                        </tr>
                      );
                    })
                  )}
                </tbody>
              </table>
            </div>
          </section>

          {/* Accuracy & Assistive Uncertainty Budget Tile */}
          <section className="tile flex flex-col" aria-label="Uncertainty budget and assistive disclaimer">
            <div className="tile-header">
              <div>
                <p className="eyebrow">Optical Limits</p>
                <h2 className="font-display text-sm font-semibold tracking-tight">
                  Accuracy & Uncertainty
                </h2>
              </div>
              {evaluation?.offside && (
                <span className="font-mono text-[11px] tabular text-[var(--ink)]">
                  ±{evaluation.offside.margin_of_error_cm.toFixed(1)} CM
                </span>
              )}
            </div>

            <div className="p-4 flex flex-col gap-3">
              {uncertaintyEntries.length > 0 ? (
                <dl className="flex flex-col gap-2">
                  {uncertaintyEntries.map(([k, val]) => (
                    <div key={k} className="flex flex-col gap-1">
                      <div className="flex justify-between font-mono text-[10px] uppercase tracking-wider text-[var(--ink-muted)] tabular">
                        <span>{k.replace(/_/g, " ")}</span>
                        <span>±{Number(val).toFixed(1)} cm</span>
                      </div>
                      <div className="h-1.5 w-full overflow-hidden rounded-full bg-[var(--surface-elevated)]">
                        <div
                          className="h-full rounded-full bg-[var(--ink)]"
                          style={{ width: `${Math.min(100, (Number(val) / 35) * 100)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </dl>
              ) : (
                <p className="text-xs text-[var(--ink-subtle)]">
                  RSS uncertainty budget (perspective, calibration, localization, frame sampling) is calculated on every evaluated pass frame.
                </p>
              )}

              <p className="mt-auto border-t border-[var(--hairline)] pt-3 text-[11px] leading-relaxed text-[var(--ink-muted)]">
                {evaluation?.offside?.margin_of_error_note ??
                  "Assistive single-camera tool only — not official VAR technology. Perspective distortion, motion blur, frame-rate quantization, and occlusion create non-zero measurement uncertainty."}
              </p>
            </div>
          </section>
        </div>
      </main>

      <footer className="border-t border-[var(--hairline)] py-4 px-4 sm:px-6">
        <div className="mx-auto flex w-full max-w-[1640px] flex-wrap items-center justify-between gap-2 font-mono text-[10px] uppercase tracking-[0.14em] text-[var(--ink-subtle)]">
          <span>PYVAR · Assistive Single-Camera Football VAR</span>
          <span>FIFA Law 11 · 105×68m · SoccerNet 29-KP · YOLOv8-Pose</span>
        </div>
      </footer>

      <UploadDialog
        open={uploadOpen}
        onClose={() => setUploadOpen(false)}
        onUploaded={async (clip) => {
          showToast(`Uploaded ${clip.name}`);
          await refreshClips(clip.clip_id);
        }}
      />
    </div>
  );
}
