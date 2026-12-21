import type {
  AnalysisSummary,
  CalibPoint,
  ClipMeta,
  EvaluationPayload,
  HealthResponse,
  JobState,
  Landmark,
  RenderOptions,
} from "./types";

const API_BASE = "";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${url}`, init);
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try {
      const body = await res.json();
      if (body?.error) msg = body.error;
    } catch {
      // ignore non-json error bodies
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => jsonFetch<HealthResponse>("/api/health"),
  landmarks: () =>
    jsonFetch<{ pitch_length: number; pitch_width: number; landmarks: Landmark[] }>(
      "/api/landmarks"
    ),
  listClips: () => jsonFetch<{ clips: ClipMeta[] }>("/api/clips"),
  deleteClip: (clipId: string) =>
    jsonFetch<{ deleted: string }>(`/api/clips/${clipId}`, { method: "DELETE" }),
  getAnalysis: (clipId: string) => jsonFetch<AnalysisSummary>(`/api/clips/${clipId}/analysis`),
  swapTeams: (clipId: string) =>
    jsonFetch<{ swapped: boolean; team_swatches: Record<string, string> }>(
      `/api/clips/${clipId}/swap-teams`,
      { method: "POST" }
    ),
  autoCalibrate: (clipId: string, frameIndex: number, preset: "pro" | "fast") =>
    jsonFetch<{
      calibrated: boolean;
      confidence: number;
      source: string;
      keypoints: { index: number; name: string; image_xy: [number, number]; confidence: number }[];
      homography: number[][] | null;
      preview_data_url: string;
    }>(`/api/clips/${clipId}/calibrate/auto`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ frame_index: frameIndex, preset }),
    }),
  manualCalibrate: (clipId: string, frameIndex: number, points: CalibPoint[]) =>
    jsonFetch<{
      calibrated: boolean;
      confidence: number;
      reprojection_error_m: number;
      preview_data_url: string;
    }>(`/api/clips/${clipId}/calibrate/manual`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ frame_index: frameIndex, points, apply_to_analysis: true }),
    }),
  clearCalibration: (clipId: string) =>
    jsonFetch<{ cleared: boolean }>(`/api/clips/${clipId}/calibrate/clear`, {
      method: "POST",
    }),
  startAnalyze: (
    clipId: string,
    params: { stride: number; preset: "pro" | "fast"; max_frames?: number; use_manual_calibration?: boolean }
  ) =>
    jsonFetch<{ job_id: string; job: JobState }>(`/api/clips/${clipId}/analyze`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    }),
  evaluateFrame: (
    clipId: string,
    params: {
      pass_frame: number;
      attack_direction: "auto" | "left" | "right";
      attacking_team: "auto" | "team_a" | "team_b";
      target_attacker_id: number | null;
      restart_type: "open_play" | "throw_in" | "corner" | "goal_kick";
      foot_mode: "pose" | "bottom_center" | "leading_edge";
      preset: "pro" | "fast";
      use_manual_calibration: boolean;
      render_options: RenderOptions;
    }
  ) =>
    jsonFetch<EvaluationPayload>(`/api/clips/${clipId}/evaluate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    }),
  startExport: (
    clipId: string,
    params: {
      pass_frame: number;
      attack_direction: "auto" | "left" | "right";
      attacking_team: "auto" | "team_a" | "team_b";
      target_attacker_id: number | null;
      restart_type: "open_play" | "throw_in" | "corner" | "goal_kick";
      foot_mode: "pose" | "bottom_center" | "leading_edge";
      preset: "pro" | "fast";
      use_manual_calibration: boolean;
      freeze_seconds: number;
      render_options: RenderOptions;
    }
  ) =>
    jsonFetch<{ job_id: string; job: JobState }>(`/api/clips/${clipId}/export`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    }),
  uploadClip: (file: File, onProgress?: (pct: number) => void): Promise<{ clip: ClipMeta }> =>
    new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", `${API_BASE}/api/clips/upload`);
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable && onProgress) {
          onProgress(Math.round((ev.loaded / ev.total) * 100));
        }
      };
      xhr.onload = () => {
        try {
          const data = JSON.parse(xhr.responseText || "{}");
          if (xhr.status >= 200 && xhr.status < 300) resolve(data);
          else reject(new Error(data.error || `Upload failed (${xhr.status})`));
        } catch {
          reject(new Error(`Upload failed (${xhr.status})`));
        }
      };
      xhr.onerror = () => reject(new Error("Network error while uploading video."));
      const form = new FormData();
      form.append("file", file);
      xhr.send(form);
    }),
  subscribeJob: (jobId: string, onUpdate: (job: JobState) => void): (() => void) => {
    const directBase =
      typeof window !== "undefined" ? `http://${window.location.hostname}:8000` : "";
    const es = new EventSource(`${directBase}/api/jobs/${jobId}/stream`);
    es.onmessage = (ev) => {
      try {
        const job = JSON.parse(ev.data) as JobState;
        onUpdate(job);
        if (job.status === "done" || job.status === "error") es.close();
      } catch {
        // ignore malformed chunk
      }
    };
    es.onerror = () => {
      es.close();
    };
    return () => es.close();
  },
  videoUrl: (clipId: string) => `/api/clips/${clipId}/video`,
  thumbUrl: (clipId: string) => `/api/clips/${clipId}/thumbnail`,
  frameUrl: (clipId: string, idx: number) => `/api/clips/${clipId}/frame/${idx}`,
  exportVideoUrl: (clipId: string, bust?: number) =>
    `/api/clips/${clipId}/export/video${bust ? `?t=${bust}` : ""}`,
  exportImageUrl: (clipId: string) => `/api/clips/${clipId}/export/image`,
  exportReportUrl: (clipId: string) => `/api/clips/${clipId}/export/report`,
};
