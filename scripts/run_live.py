#!/usr/bin/env python3
"""Live EZVIZ CS-TY1 Real-Time CV & Active PTZ Auto-Tracking Runner.

Connects:
  EZVIZ CS-TY1 RTSP -> LatestFrameRTSPReader (NVDEC) -> TensorRT 11 FP16
  -> ByteTrack -> Spatial Analytics (ROI / Loitering / Tripwire)
  -> Optional Active ONVIF PTZ Auto-Tracking (--ptz)
  -> EventClipRingBuffer + EventDispatcher (JSONL / Webhook / Telegram)
  -> TelemetryHTTPServer (http://127.0.0.1:9108/stream & /metrics)
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
from rich.console import Console

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from ezviz_cv.analytics import AnalyticsEvent, ROIZone, SpatialAnalyticsEngine, Tripwire  # noqa: E402
from ezviz_cv.config import load_camera_config  # noqa: E402
from ezviz_cv.inference import create_detector  # noqa: E402
from ezviz_cv.ingest import LatestFrameRTSPReader  # noqa: E402
from ezviz_cv.pipeline import CVPipeline, render_overlay  # noqa: E402
from ezviz_cv.pose import (  # noqa: E402
    FallDetector,
    GestureRecognizer,
    PoseDetector,
    associate_poses_to_tracks,
    render_pose_overlay,
)
from ezviz_cv.ptz import ONVIFPTZClient, PTZControlConfig, PTZTrackingController  # noqa: E402
from ezviz_cv.sinks import EventClipRingBuffer, EventDispatcher  # noqa: E402
from ezviz_cv.telemetry.metrics import TelemetryHTTPServer  # noqa: E402
from ezviz_cv.tracking import ByteTracker  # noqa: E402

console = Console()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run live EZVIZ CS-TY1 CV & PTZ engine.")
    p.add_argument("--stream", choices=["main", "sub"], default="main", help="Camera stream")
    p.add_argument(
        "--decode-backend",
        choices=["ffmpeg_nvdec", "pyav_nvdec", "pyav_cpu", "opencv_cpu"],
        default="ffmpeg_nvdec",
    )
    p.add_argument("--width", type=int, default=640, help="Decode target width (0 = native; 640 = lowest lag)")
    p.add_argument("--height", type=int, default=360, help="Decode target height (0 = native; 360 = lowest lag)")
    p.add_argument(
        "--detect-backend",
        choices=["tensorrt_fp16", "tensorrt_int8", "pytorch_fp16", "pytorch_fp32"],
        default="tensorrt_fp16",
    )
    p.add_argument("--model", default=None, help="Override model path")
    p.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    p.add_argument("--ptz", action="store_true", help="Enable Active ONVIF PTZ Auto-Tracking")
    p.add_argument(
        "--ptz-pulse",
        type=float,
        default=0.30,
        help="PTZ pulse duration in sec (0 = continuous smooth move; default: 0.30)",
    )
    p.add_argument(
        "--ptz-return-home-sec",
        type=float,
        default=8.0,
        help="Auto-return camera to saved home preset N sec after target leaves frame (0 = disabled; default: 8.0)",
    )
    p.add_argument(
        "--ptz-save-home-on-start",
        action="store_true",
        help="Overwrite the hardware 'sentinel_home' preset with the camera's startup angle",
    )
    p.add_argument("--target", default="person", help="Target COCO label for PTZ & ROI (default: person)")
    p.add_argument("--invert-pan", action="store_true", help="Invert pan axis if camera is ceiling-mounted")
    p.add_argument("--port", type=int, default=9108, help="HTTP port for /stream and /metrics")
    p.add_argument("--host", default="127.0.0.1", help="HTTP bind address")
    p.add_argument("--save-events", action="store_true", help="Save pre/post MP4 clips & JSONL events")
    p.add_argument("--pose", action="store_true", help="Enable conditional YOLO11-Pose TensorRT Fall Detection")
    p.add_argument("--pose-gestures", action="store_true", help="Enable hands-free Pose Gesture Control (implies --pose)")
    p.add_argument("--pose-model", default=None, help="Override YOLO11-Pose model path (.engine or .pt)")
    p.add_argument("--duration", type=float, default=0.0, help="Auto-stop after N seconds (0 = infinite)")
    return p.parse_args()


def default_model_path(backend: str) -> Path:
    mdir = REPO_ROOT / "models"
    mapping = {
        "tensorrt_fp16": mdir / "yolo11s_fp16.engine",
        "tensorrt_int8": mdir / "yolo11s_int8.engine",
        "pytorch_fp16": mdir / "yolo11s.pt",
        "pytorch_fp32": mdir / "yolo11s.pt",
    }
    return mapping[backend]


def main() -> int:
    args = parse_args()
    cfg = load_camera_config()
    if not cfg.password:
        console.print("[red]Missing EZVIZ_PASSWORD in .env[/red]")
        return 2

    model_path = Path(args.model) if args.model else default_model_path(args.detect_backend)
    resize_wh = (args.width, args.height) if (args.width > 0 and args.height > 0) else None
    w_ref, h_ref = resize_wh if resize_wh else ((2304, 1296) if args.stream == "main" else (768, 432))

    console.print(
        f"[bold cyan]ezviz-cv-engine LIVE[/bold cyan] | Stream: {cfg.masked_rtsp_url(args.stream)}\n"
        f"Decode: {args.decode_backend} ({w_ref}x{h_ref}) | Detect: {args.detect_backend} | "
        f"PTZ: {'ON' if args.ptz else 'OFF'} | Preview: http://{args.host}:{args.port}/stream"
    )

    det = create_detector(args.detect_backend, model_path, imgsz=640, conf_thres=args.conf)
    det.warmup(batch_size=1, iters=20)

    pose_enabled = bool(args.pose or args.pose_gestures)
    pose_det: PoseDetector | None = None
    fall_detector: FallDetector | None = None
    gesture_recognizer: GestureRecognizer | None = None
    if pose_enabled:
        pose_path = (
            Path(args.pose_model)
            if args.pose_model
            else (REPO_ROOT / "models" / "yolo11s-pose_fp16.engine")
        )
        pose_backend = "tensorrt_fp16" if pose_path.suffix == ".engine" else "pytorch_fp16"
        if not pose_path.exists():
            fallback_pt = REPO_ROOT / "models" / "yolo11s-pose.pt"
            if fallback_pt.exists():
                pose_path = fallback_pt
                pose_backend = "pytorch_fp16"
            else:
                console.print(
                    f"[yellow]Pose model not found ({pose_path}); run exporter for yolo11s-pose.pt first.[/yellow]"
                )
                pose_enabled = False
        if pose_enabled:
            pose_det = PoseDetector(pose_backend, pose_path, imgsz=640, conf_thres=args.conf)
            pose_det.warmup(batch_size=1, iters=15)
            fall_detector = FallDetector()
            gesture_recognizer = GestureRecognizer() if args.pose_gestures else None
            console.print(
                f"[bold cyan]POSE ENGINE ON[/bold cyan] ({pose_backend}: {pose_path.name}) | "
                f"FallDetection=ON | Gestures={'ON' if args.pose_gestures else 'OFF'}"
            )

    # Load saved normalized doorway tripwire from configs/zones.json (if any)
    zones_file = REPO_ROOT / "configs" / "zones.json"
    zone_cfg = {
        "tripwire": {
            "name": "doorway",
            "p1": [0.50, 0.20],
            "p2": [0.50, 0.95],
            "flip_direction": False,
        }
    }
    if zones_file.exists():
        try:
            loaded_z = json.loads(zones_file.read_text(encoding="utf-8"))
            if isinstance(loaded_z.get("tripwire"), dict):
                zone_cfg["tripwire"].update(loaded_z["tripwire"])
        except Exception:
            pass

    def _tw_from_cfg() -> Tripwire:
        twc = zone_cfg["tripwire"]
        p1n = twc["p1"]
        p2n = twc["p2"]
        return Tripwire(
            name=str(twc.get("name", "doorway")),
            p1=(int(float(p1n[0]) * w_ref), int(float(p1n[1]) * h_ref)),
            p2=(int(float(p2n[0]) * w_ref), int(float(p2n[1]) * h_ref)),
            target_labels=(args.target,),
            flip_direction=bool(twc.get("flip_direction", False)),
        )

    roi = ROIZone(
        name="watch_zone",
        polygon=(
            (int(0.15 * w_ref), int(0.30 * h_ref)),
            (int(0.85 * w_ref), int(0.30 * h_ref)),
            (int(0.85 * w_ref), int(0.95 * h_ref)),
            (int(0.15 * w_ref), int(0.95 * h_ref)),
        ),
        target_labels=(args.target,),
        loitering_sec=5.0,
    )
    tw = _tw_from_cfg()
    pipe = CVPipeline(
        detector=det,
        tracker=ByteTracker(high_thresh=args.conf, min_hits=2),
        analytics=SpatialAnalyticsEngine(rois=[roi], tripwires=[tw]),
        render=False,
    )

    # Persistent occupancy counter (updated only when camera is parked at Home angle!)
    occ_lock = threading.Lock()
    occ_file = REPO_ROOT / "data" / "occupancy.json"
    occ_state: dict[str, object] = {
        "count": 0,
        "entries": 0,
        "exits": 0,
        "last_change_iso": None,
    }
    if occ_file.exists():
        try:
            saved_occ = json.loads(occ_file.read_text(encoding="utf-8"))
            occ_state["count"] = max(0, int(saved_occ.get("count", 0)))
            occ_state["entries"] = max(0, int(saved_occ.get("entries", 0)))
            occ_state["exits"] = max(0, int(saved_occ.get("exits", 0)))
            occ_state["last_change_iso"] = saved_occ.get("last_change_iso")
        except Exception:
            pass

    def _save_occ() -> None:
        try:
            occ_file.parent.mkdir(parents=True, exist_ok=True)
            occ_file.write_text(json.dumps(occ_state, indent=2), encoding="utf-8")
        except Exception:
            pass

    ptz_client: ONVIFPTZClient | None = None
    ptz_ctrl: PTZTrackingController | None = None
    ptz_home_token: str = "1"
    ptz_state = {
        "auto_track": bool(args.ptz),
        "manual_override_until": 0.0,
    }
    try:
        ptz_client = ONVIFPTZClient(
            ip=cfg.ip, user=cfg.user, password=cfg.password, port=cfg.onvif_port
        ).start_async()
        if args.ptz_return_home_sec > 0.0:
            try:
                ptz_home_token = ptz_client.ensure_home_preset_sync(
                    preset_name="sentinel_home",
                    force_save=args.ptz_save_home_on_start,
                )
                console.print(
                    f"[bold cyan]PTZ HOME PRESET[/bold cyan] token={ptz_home_token} "
                    f"(auto-return after {args.ptz_return_home_sec:.1f}s idle)"
                )
            except Exception as exc:
                console.print(f"[yellow]PTZ home preset unavailable: {exc}[/yellow]")
        ptz_ctrl = PTZTrackingController(
            PTZControlConfig(
                target_labels=(args.target,),
                invert_pan=args.invert_pan,
                pulse_sec=args.ptz_pulse,
                return_home_after_sec=args.ptz_return_home_sec,
            )
        )
    except Exception as exc:
        console.print(f"[yellow]ONVIF PTZ unavailable ({exc}); running camera view-only.[/yellow]")
        ptz_client = None
        ptz_ctrl = None
        ptz_state["auto_track"] = False

    clip_ring = (
        EventClipRingBuffer(
            out_dir=REPO_ROOT / "data" / "events",
            stream_id=f"ezviz_{args.stream}",
            fps=15.0 if args.stream == "main" else 10.0,
            pre_sec=3.0,
            post_sec=5.0,
        )
        if args.save_events
        else None
    )
    dispatcher = (
        EventDispatcher(jsonl_path=REPO_ROOT / "data" / "events" / "events.jsonl", cooldown_sec=15.0)
        if args.save_events
        else None
    )
    http_srv = TelemetryHTTPServer(host=args.host, port=args.port)

    def _handle_ptz_http(method: str, path: str, body: dict) -> tuple[int, dict]:
        nonlocal ptz_home_token

        # --- Doorway Tripwire Zones ---
        if path == "/zones":
            if method == "GET":
                return 200, {
                    "frame_wh": [w_ref, h_ref],
                    "tripwire": zone_cfg["tripwire"],
                    "tripwire_paused": bool(pipe.analytics.tripwire_paused),
                }
            if method in ("PUT", "POST"):
                tw_in = body.get("tripwire") if isinstance(body.get("tripwire"), dict) else body
                p1 = tw_in.get("p1")
                p2 = tw_in.get("p2")
                if not (isinstance(p1, list) and len(p1) == 2 and isinstance(p2, list) and len(p2) == 2):
                    return 400, {"error": "p1 and p2 must be [x, y] normalized 0..1"}
                p1_clamped = [round(max(0.0, min(1.0, float(p1[0]))), 4), round(max(0.0, min(1.0, float(p1[1]))), 4)]
                p2_clamped = [round(max(0.0, min(1.0, float(p2[0]))), 4), round(max(0.0, min(1.0, float(p2[1]))), 4)]
                flip = bool(tw_in.get("flip_direction", zone_cfg["tripwire"].get("flip_direction", False)))
                zone_cfg["tripwire"]["p1"] = p1_clamped
                zone_cfg["tripwire"]["p2"] = p2_clamped
                zone_cfg["tripwire"]["flip_direction"] = flip
                zones_file.parent.mkdir(parents=True, exist_ok=True)
                zones_file.write_text(json.dumps(zone_cfg, indent=2), encoding="utf-8")
                pipe.analytics.update_tripwire(
                    name=str(zone_cfg["tripwire"]["name"]),
                    p1=(int(p1_clamped[0] * w_ref), int(p1_clamped[1] * h_ref)),
                    p2=(int(p2_clamped[0] * w_ref), int(p2_clamped[1] * h_ref)),
                    flip_direction=flip,
                )
                return 200, {"ok": True, "tripwire": zone_cfg["tripwire"]}

        # --- Occupancy Counter ---
        if path == "/occupancy":
            if method == "GET":
                with occ_lock:
                    return 200, {
                        **occ_state,
                        "tripwire_active": not bool(pipe.analytics.tripwire_paused),
                    }
            if method == "POST":
                action = str(body.get("action", "")).lower()
                with occ_lock:
                    if action == "inc":
                        occ_state["count"] = int(occ_state["count"]) + 1
                        occ_state["entries"] = int(occ_state["entries"]) + 1
                    elif action == "dec":
                        occ_state["count"] = max(0, int(occ_state["count"]) - 1)
                        occ_state["exits"] = int(occ_state["exits"]) + 1
                    elif action == "set":
                        occ_state["count"] = max(0, int(body.get("value", 0)))
                    elif action == "reset":
                        occ_state["count"] = 0
                        occ_state["entries"] = 0
                        occ_state["exits"] = 0
                    else:
                        return 400, {"error": "action must be inc|dec|set|reset"}
                    occ_state["last_change_iso"] = datetime.now(timezone.utc).isoformat()
                    _save_occ()
                    return 200, {
                        **occ_state,
                        "tripwire_active": not bool(pipe.analytics.tripwire_paused),
                    }

        if ptz_client is None:
            return 503, {"available": False, "auto_track": False, "error": "onvif_unavailable"}

        if method == "GET" and path == "/ptz/status":
            rem = max(0.0, ptz_state["manual_override_until"] - time.monotonic())
            return 200, {
                "available": True,
                "auto_track": bool(ptz_state["auto_track"]),
                "home_preset": ptz_home_token,
                "manual_override_sec": round(rem, 1),
            }

        if method == "POST" and path == "/ptz/move":
            vx = float(body.get("vx", 0.0))
            vy = float(body.get("vy", 0.0))
            pulse_sec = float(body.get("pulse_sec", 0.35))
            # Enforce single-axis rule for EZVIZ CS-TY1 firmware
            if vx != 0.0 and vy != 0.0:
                if abs(vx) >= abs(vy):
                    vy = 0.0
                else:
                    vx = 0.0
            vx = max(-0.6, min(0.6, vx))
            vy = max(-0.5, min(0.5, vy))
            ptz_state["manual_override_until"] = time.monotonic() + 5.0
            ptz_client.send_move(vx, vy, pulse_sec=max(0.0, min(2.0, pulse_sec)))
            if ptz_ctrl is not None:
                ptz_ctrl._moved_from_home = True
                ptz_ctrl._last_activity_ts = time.monotonic()
            return 200, {"ok": True, "vx": vx, "vy": vy, "pulse_sec": pulse_sec}

        if method == "POST" and path == "/ptz/stop":
            ptz_client.send_stop()
            return 200, {"ok": True}

        if method == "POST" and path == "/ptz/home":
            ptz_state["manual_override_until"] = time.monotonic() + 4.0
            ptz_client.send_goto_preset(ptz_home_token)
            if ptz_ctrl is not None:
                ptz_ctrl._moved_from_home = False
            return 200, {"ok": True, "home_preset": ptz_home_token}

        if method == "POST" and path == "/ptz/set-home":
            try:
                ptz_home_token = ptz_client.ensure_home_preset_sync(
                    preset_name="sentinel_home", force_save=True
                )
                if ptz_ctrl is not None:
                    ptz_ctrl._moved_from_home = False
                return 200, {"ok": True, "home_preset": ptz_home_token}
            except Exception as exc:
                return 500, {"ok": False, "error": str(exc)}

        if method == "POST" and path == "/ptz/auto-track":
            enabled = bool(body.get("enabled", True))
            ptz_state["auto_track"] = enabled
            if not enabled:
                ptz_client.send_stop()
            elif ptz_ctrl is not None:
                ptz_ctrl.reset()
            return 200, {"ok": True, "auto_track": enabled}

        return 404, {"error": "unknown_ptz_route"}

    http_srv.set_ptz_handler(_handle_ptz_http)
    http_srv.start()

    stop_requested = False

    def _handle_sig(signum: int, frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    reader = LatestFrameRTSPReader(
        source=cfg.rtsp_url(args.stream),
        backend=args.decode_backend,
        stream_id=f"ezviz_{args.stream}",
        resize_wh=resize_wh,
    ).start()

    t_start = time.monotonic()
    t_last_log = t_start
    frames_since_log = 0

    try:
        while not stop_requested:
            if args.duration > 0 and (time.monotonic() - t_start) >= args.duration:
                break
            pkt = reader.read(timeout_sec=1.0)
            if pkt is None:
                continue

            # Home-position gating: pause doorway tripwire whenever PTZ is panned away from Home angle
            now_pre = time.monotonic()
            is_panned_away = bool(ptz_ctrl is not None and ptz_ctrl._moved_from_home)
            in_manual_grace = now_pre < float(ptz_state["manual_override_until"])
            pipe.analytics.tripwire_paused = is_panned_away or in_manual_grace

            res = pipe.process(pkt)
            now = time.monotonic()
            frames_since_log += 1

            # Update occupancy counter on Home-gated doorway tripwire crossings
            for ev in res.events:
                if ev.event_type in ("tripwire_in", "tripwire_out"):
                    with occ_lock:
                        if ev.event_type == "tripwire_in":
                            occ_state["count"] = int(occ_state["count"]) + 1
                            occ_state["entries"] = int(occ_state["entries"]) + 1
                        else:
                            occ_state["count"] = max(0, int(occ_state["count"]) - 1)
                            occ_state["exits"] = int(occ_state["exits"]) + 1
                        occ_state["last_change_iso"] = datetime.now(timezone.utc).isoformat()
                        _save_occ()
                    http_srv.set_gauge("ezviz_occupancy_count", float(occ_state["count"]))

            # Active PTZ control (yields cleanly during manual D-pad override)
            ptz_status_txt = ""
            if (
                ptz_state["auto_track"]
                and ptz_ctrl is not None
                and ptz_client is not None
                and now >= ptz_state["manual_override_until"]
            ):
                dec = ptz_ctrl.compute(res.tracks, (pkt.width, pkt.height), now)
                if dec.action == "move":
                    ptz_client.send_move(dec.vx, dec.vy, pulse_sec=ptz_ctrl.cfg.pulse_sec)
                    console.print(
                        f"[bold magenta]PTZ MOVE[/bold magenta] lock=#{dec.locked_track_id} "
                        f"err=({dec.err_x:+.2f},{dec.err_y:+.2f}) -> v=({dec.vx:+.2f},{dec.vy:+.2f}) "
                        f"pulse={ptz_ctrl.cfg.pulse_sec:.2f}s"
                    )
                elif dec.action == "stop":
                    ptz_client.send_stop()
                elif dec.action == "return_home":
                    ptz_client.send_goto_preset(ptz_home_token)
                    console.print(
                        f"[bold cyan]PTZ RETURN HOME[/bold cyan] target left frame for "
                        f"{ptz_ctrl.cfg.return_home_after_sec:.1f}s -> returning to preset #{ptz_home_token}"
                    )
                ptz_status_txt = (
                    f" | PTZ lock=#{dec.locked_track_id} act={dec.action} "
                    f"v=({dec.vx:+.2f},{dec.vy:+.2f})"
                )

            # Conditional YOLO11-Pose cascade (runs only when a target/person track exists)
            poses = []
            pose_events = []
            pose_infer_ms = 0.0
            if pose_det is not None and any(tr.label == "person" for tr in res.tracks):
                pout = pose_det.predict([pkt.frame])
                pose_infer_ms = pout.infer_ms
                poses = pout.poses[0] if pout.poses else []
                associate_poses_to_tracks(poses, res.tracks)
                if fall_detector is not None:
                    fall_evs = fall_detector.update(poses, now)
                    pose_events.extend(fall_evs)
                    for fev in fall_evs:
                        http_srv.inc_counter("ezviz_falls_detected_total", 1)
                        res.events.append(
                            AnalyticsEvent(
                                event_type="fall_detected",
                                zone_name="pose_guard",
                                track_id=fev.track_id,
                                label="person",
                                timestamp=fev.timestamp,
                                dwell_sec=float(fev.details.get("sustained_sec", 0.0)),
                                xyxy=fev.xyxy,
                            )
                        )
                        console.print(
                            f"[bold red]FALL DETECTED[/bold red] #{fev.track_id} "
                            f"angle={fev.details.get('torso_angle_deg')}deg "
                            f"sustained={fev.details.get('sustained_sec')}s"
                        )
                if gesture_recognizer is not None:
                    gest_evs = gesture_recognizer.update(poses, now)
                    pose_events.extend(gest_evs)
                    for gev in gest_evs:
                        http_srv.inc_counter("ezviz_gestures_triggered_total", 1)
                        console.print(f"[bold cyan]GESTURE[/bold cyan] {gev.event_type} (#{gev.track_id})")
                        if gev.event_type == "gesture_both_hands_up" and ptz_client is not None:
                            ptz_state["auto_track"] = not bool(ptz_state["auto_track"])
                            if not ptz_state["auto_track"]:
                                ptz_client.send_stop()
                            elif ptz_ctrl is not None:
                                ptz_ctrl.reset()
                            console.print(
                                f"[bold magenta]GESTURE -> PTZ AUTO-TRACK {'ON' if ptz_state['auto_track'] else 'OFF'}[/bold magenta]"
                            )
                        elif gev.event_type == "gesture_right_hand_up" and ptz_client is not None:
                            ptz_state["manual_override_until"] = now + 4.0
                            ptz_client.send_goto_preset(ptz_home_token)
                            if ptz_ctrl is not None:
                                ptz_ctrl._moved_from_home = False
                            console.print("[bold magenta]GESTURE -> PTZ RETURN HOME[/bold magenta]")
                        elif gev.event_type == "gesture_left_hand_up":
                            res.events.append(
                                AnalyticsEvent(
                                    event_type="gesture_snapshot",
                                    zone_name="pose_gesture",
                                    track_id=gev.track_id,
                                    label="person",
                                    timestamp=gev.timestamp,
                                    xyxy=gev.xyxy,
                                )
                            )
            http_srv.set_gauge("ezviz_pose_infer_ms", pose_infer_ms)

            # Annotated preview + dead-zone crosshair + optional pose skeleton
            fps_est = frames_since_log / max(now - t_last_log, 1e-3)
            pose_hud = f" Pose:{pose_infer_ms:.1f}ms" if pose_det is not None else ""
            hud = f"FPS:{fps_est:.1f} Inf:{res.timings.infer_ms:.2f}ms{pose_hud} Trk:{len(res.tracks)}{ptz_status_txt}"
            vis = render_overlay(
                pkt.frame,
                res.tracks,
                rois=pipe.analytics.rois,
                tripwires=pipe.analytics.tripwires,
                fps_text=hud,
            )
            if poses or pose_events:
                vis = render_pose_overlay(vis, poses, pose_events)
            if ptz_ctrl is not None:
                dzx = int(ptz_ctrl.cfg.deadzone_x * pkt.width * 0.5)
                dzy = int(ptz_ctrl.cfg.deadzone_y * pkt.height * 0.5)
                cx0, cy0 = pkt.width // 2, pkt.height // 2
                cv2.rectangle(vis, (cx0 - dzx, cy0 - dzy), (cx0 + dzx, cy0 + dzy), (255, 255, 0), 1)
            http_srv.update_preview_frame(vis)

            # Event ring buffer + alerting
            if clip_ring is not None and dispatcher is not None:
                clip_ring.push_frame(vis)
                for ev in res.events:
                    if dispatcher.should_dispatch(pkt.stream_id, ev.zone_name, ev.event_type):
                        payload = clip_ring.trigger(ev, vis)
                        dispatcher.dispatch(payload)
                        http_srv.inc_counter("ezviz_events_dispatched_total", 1)
                        console.print(
                            f"[bold yellow]EVENT[/bold yellow] {ev.event_type} in '{ev.zone_name}' "
                            f"(#{ev.track_id} {ev.label}) -> saved {payload.event_id}"
                        )

            # Update Prometheus gauges
            http_srv.set_gauge("ezviz_infer_latency_ms", res.timings.infer_ms)
            http_srv.set_gauge("ezviz_pipeline_total_ms", res.timings.total_ms)
            http_srv.set_gauge("ezviz_active_tracks", float(len(res.tracks)))
            http_srv.inc_counter("ezviz_frames_processed_total", 1)

            if (now - t_last_log) >= 2.0:
                st = reader.stats()
                http_srv.set_gauge("ezviz_stream_fps", fps_est)
                http_srv.set_gauge("ezviz_frames_dropped", float(st.frames_dropped))
                console.print(
                    f"[dim][{now - t_start:5.1f}s][/dim] FPS={fps_est:4.1f} | "
                    f"Inf={res.timings.infer_ms:.2f}ms | Tracks={len(res.tracks)} | "
                    f"Dropped={st.frames_dropped}{ptz_status_txt}"
                )
                t_last_log = now
                frames_since_log = 0
    finally:
        console.print("\n[cyan]Shutting down cleanly (stopping PTZ & streams)...[/cyan]")
        if ptz_client is not None:
            ptz_client.close()
        reader.stop()
        if clip_ring is not None:
            clip_ring.flush_and_close()
        http_srv.stop()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
