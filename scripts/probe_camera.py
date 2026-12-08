#!/usr/bin/env python3
"""Phase 0 Hardware Probe for EZVIZ CS-TY1 3MP (W1).

Verifies:
  1. LAN reachability & open TCP ports (RTSP 554, ONVIF 80, SDK 8000, etc.)
  2. ONVIF Device Info, Capabilities, Media Profiles, Stream URIs & PTZ support
  3. RTSP stream metadata (codec, resolution, real FPS, time-to-first-frame, audio)
     and host NVDEC decoder availability
  4. Optional safe PTZ nudge latency test (--test-ptz)
  5. Optional lossless sample clip capture (--record-seconds N --tag day|night_ir)

Credentials are loaded from `.env` at the repo root (never printed in plaintext).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit, urlunsplit

import av
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

REPO_ROOT = Path(__file__).resolve().parent.parent
console = Console()

FALLBACK_RTSP_PATHS = [
    "/ch1/main",
    "/ch1/sub",
    "/h264/ch1/main/av_stream",
    "/h264/ch1/sub/av_stream",
    "/h264_stream",
    "/Streaming/Channels/101",
    "/Streaming/Channels/102",
]


def mask_url(url: str) -> str:
    """Mask password in an RTSP/HTTP URL before logging or saving."""
    try:
        parts = urlsplit(url)
        if parts.password:
            user = parts.username or ""
            host = parts.hostname or ""
            port = f":{parts.port}" if parts.port else ""
            netloc = f"{user}:***@{host}{port}"
            return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))
    except Exception:
        pass
    return re.sub(r"://([^:/@]+):([^@]+)@", r"://\1:***@", url)


def inject_credentials(url: str, user: str, password: str) -> str:
    """Inject username/password into an RTSP URL if not already present."""
    parts = urlsplit(url)
    if parts.username:
        return url
    host = parts.hostname or ""
    port = f":{parts.port}" if parts.port else ""
    safe_user = quote(user, safe="")
    safe_pass = quote(password, safe="")
    netloc = f"{safe_user}:{safe_pass}@{host}{port}"
    return urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def check_ports(ip: str, ports: list[int], timeout: float = 1.5) -> dict[int, bool]:
    results: dict[int, bool] = {}
    for port in ports:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            results[port] = sock.connect_ex((ip, port)) == 0
        finally:
            sock.close()
    return results


def get_host_cuvid_decoders() -> set[str]:
    try:
        out = subprocess.check_output(
            ["ffmpeg", "-hide_banner", "-decoders"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        found = set()
        for dec in ("h264_cuvid", "hevc_cuvid"):
            if dec in out:
                found.add(dec)
        return found
    except Exception:
        return set()


def probe_onvif(
    ip: str,
    port: int,
    user: str,
    password: str,
    test_ptz: bool = False,
) -> dict[str, Any]:
    """Query ONVIF Device, Media Profiles, Stream URIs, and PTZ capabilities."""
    report: dict[str, Any] = {
        "connected": False,
        "device_info": {},
        "capabilities": {},
        "profiles": [],
        "stream_uris": [],
        "ptz": {"supported": False},
        "error": None,
    }

    try:
        import onvif
        from onvif import ONVIFCamera
    except ImportError as exc:
        report["error"] = f"onvif-zeep not installed: {exc}"
        return report

    try:
        wsdl_candidate = Path(onvif.__file__).resolve().parent.parent / "wsdl"
        if wsdl_candidate.is_dir():
            cam = ONVIFCamera(ip, port, user, password, wsdl_dir=str(wsdl_candidate))
        else:
            cam = ONVIFCamera(ip, port, user, password)
        report["connected"] = True

        # 1. Device info
        try:
            info = cam.devicemgmt.GetDeviceInformation()
            report["device_info"] = {
                "manufacturer": getattr(info, "Manufacturer", None),
                "model": getattr(info, "Model", None),
                "firmware": getattr(info, "FirmwareVersion", None),
                "serial": getattr(info, "SerialNumber", None),
                "hardware_id": getattr(info, "HardwareId", None),
            }
        except Exception as exc:
            report["device_info"] = {"error": str(exc)}

        # 2. Capabilities
        try:
            caps = cam.devicemgmt.GetCapabilities({"Category": "All"})
            report["capabilities"] = {
                "media": bool(getattr(caps, "Media", None)),
                "ptz": bool(getattr(caps, "PTZ", None)),
                "events": bool(getattr(caps, "Events", None)),
                "imaging": bool(getattr(caps, "Imaging", None)),
                "analytics": bool(getattr(caps, "Analytics", None)),
            }
        except Exception as exc:
            report["capabilities"] = {"error": str(exc)}

        # 3. Media profiles & Stream URIs
        media = cam.create_media_service()
        profiles = media.GetProfiles()
        seen_uris: set[str] = set()
        first_ptz_token: str | None = None

        for p in profiles:
            token = getattr(p, "token", "")
            name = getattr(p, "Name", token)
            vec = getattr(p, "VideoEncoderConfiguration", None)
            res = getattr(vec, "Resolution", None) if vec else None
            rate = getattr(vec, "RateControl", None) if vec else None
            ptz_cfg = getattr(p, "PTZConfiguration", None)
            if ptz_cfg and first_ptz_token is None:
                first_ptz_token = token

            uri_str = None
            try:
                uri_resp = media.GetStreamUri(
                    {
                        "StreamSetup": {
                            "Stream": "RTP-Unicast",
                            "Transport": {"Protocol": "RTSP"},
                        },
                        "ProfileToken": token,
                    }
                )
                uri_str = getattr(uri_resp, "Uri", None)
            except Exception:
                uri_str = None

            if uri_str and uri_str not in seen_uris:
                seen_uris.add(uri_str)
                report["stream_uris"].append({"profile": name, "token": token, "uri": uri_str})

            report["profiles"].append(
                {
                    "name": name,
                    "token": token,
                    "encoding": str(getattr(vec, "Encoding", "")) if vec else None,
                    "width": getattr(res, "Width", None) if res else None,
                    "height": getattr(res, "Height", None) if res else None,
                    "fps_limit": getattr(rate, "FrameRateLimit", None) if rate else None,
                    "bitrate_kbps": getattr(rate, "BitrateLimit", None) if rate else None,
                    "has_ptz_config": bool(ptz_cfg),
                    "uri_masked": mask_url(uri_str) if uri_str else None,
                }
            )

        # 4. PTZ service probe
        if report["capabilities"].get("ptz") or first_ptz_token:
            try:
                ptz = cam.create_ptz_service()
                report["ptz"]["supported"] = True
                target_token = first_ptz_token or (
                    report["profiles"][0]["token"] if report["profiles"] else None
                )
                report["ptz"]["profile_token"] = target_token

                if target_token:
                    try:
                        status = ptz.GetStatus({"ProfileToken": target_token})
                        pos = getattr(status, "Position", None)
                        pan_tilt = getattr(pos, "PanTilt", None) if pos else None
                        report["ptz"]["status"] = {
                            "pan": getattr(pan_tilt, "x", None) if pan_tilt else None,
                            "tilt": getattr(pan_tilt, "y", None) if pan_tilt else None,
                            "move_status": str(getattr(status, "MoveStatus", "")),
                        }
                    except Exception as exc:
                        report["ptz"]["status_error"] = str(exc)

                    if test_ptz:
                        report["ptz"]["nudge_test"] = run_ptz_nudge(ptz, target_token)
            except Exception as exc:
                report["ptz"]["error"] = str(exc)

    except Exception as exc:
        report["error"] = str(exc)

    return report


def run_ptz_nudge(ptz_service: Any, profile_token: str) -> dict[str, Any]:
    """Perform a tiny, safe Pan right -> stop -> Pan left -> stop latency test."""
    result: dict[str, Any] = {"ok": False}
    try:
        t0 = time.perf_counter()
        ptz_service.ContinuousMove(
            {
                "ProfileToken": profile_token,
                "Velocity": {"PanTilt": {"x": 0.2, "y": 0.0}},
            }
        )
        t1 = time.perf_counter()
        time.sleep(0.25)
        ptz_service.Stop({"ProfileToken": profile_token, "PanTilt": True, "Zoom": False})
        t2 = time.perf_counter()
        time.sleep(0.3)
        ptz_service.ContinuousMove(
            {
                "ProfileToken": profile_token,
                "Velocity": {"PanTilt": {"x": -0.2, "y": 0.0}},
            }
        )
        time.sleep(0.25)
        ptz_service.Stop({"ProfileToken": profile_token, "PanTilt": True, "Zoom": False})
        result = {
            "ok": True,
            "move_rpc_ms": round((t1 - t0) * 1000, 1),
            "stop_rpc_ms": round((t2 - t1 - 0.25) * 1000, 1),
        }
    except Exception as exc:
        result = {"ok": False, "error": str(exc)}
    return result


def probe_rtsp_stream(
    url_with_auth: str,
    measure_seconds: float = 3.0,
    cuvid_decoders: set[str] | None = None,
) -> dict[str, Any]:
    """Open an RTSP stream via PyAV over TCP and measure codec, resolution, and real FPS."""
    masked = mask_url(url_with_auth)
    info: dict[str, Any] = {"url": masked, "ok": False}
    options = {
        "rtsp_transport": "tcp",
        "stimeout": "4000000",  # 4s socket timeout (microseconds)
        "fflags": "nobuffer",
        "flags": "low_delay",
    }

    t_open = time.perf_counter()
    container = None
    try:
        container = av.open(url_with_auth, options=options, timeout=5.0)
        video_streams = [s for s in container.streams if s.type == "video"]
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not video_streams:
            info["error"] = "No video stream found"
            return info

        v = video_streams[0]
        v_codec = v.codec_context.name
        nominal_fps = float(v.average_rate) if v.average_rate else None

        frame_count = 0
        ttff_ms: float | None = None
        width = v.codec_context.width
        height = v.codec_context.height
        pix_fmt = v.codec_context.pix_fmt

        t_measure_start: float | None = None
        for frame in container.decode(video=0):
            now = time.perf_counter()
            if ttff_ms is None:
                ttff_ms = (now - t_open) * 1000.0
                t_measure_start = now
                width = frame.width
                height = frame.height
                pix_fmt = frame.format.name
            frame_count += 1
            if t_measure_start is not None and (now - t_measure_start) >= measure_seconds:
                break

        elapsed = (
            max(time.perf_counter() - t_measure_start, 1e-6)
            if t_measure_start is not None
            else 0.0
        )
        measured_fps = (frame_count - 1) / elapsed if frame_count > 1 else 0.0

        a_info = None
        if audio_streams:
            a = audio_streams[0]
            a_info = {
                "codec": a.codec_context.name,
                "sample_rate": a.codec_context.sample_rate,
                "channels": a.codec_context.channels,
            }

        cuvid_name = f"{v_codec}_cuvid"
        info.update(
            {
                "ok": True,
                "codec": v_codec,
                "width": width,
                "height": height,
                "pix_fmt": pix_fmt,
                "nominal_fps": round(nominal_fps, 2) if nominal_fps else None,
                "measured_fps": round(measured_fps, 2),
                "frames_sampled": frame_count,
                "ttff_ms": round(ttff_ms, 1) if ttff_ms is not None else None,
                "audio": a_info,
                "nvdec_decoder": cuvid_name if (cuvid_decoders and cuvid_name in cuvid_decoders) else None,
            }
        )
    except Exception as exc:
        info["error"] = str(exc)
    finally:
        if container is not None:
            try:
                container.close()
            except Exception:
                pass
    return info


def record_sample_clip(
    url_with_auth: str,
    out_path: Path,
    duration_sec: int,
) -> dict[str, Any]:
    """Record a lossless stream-copy MP4 sample clip using ffmpeg with wallclock timestamps."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-rtsp_transport",
        "tcp",
        "-timeout",
        "8000000",
        "-fflags",
        "+genpts+discardcorrupt",
        "-use_wallclock_as_timestamps",
        "1",
        "-i",
        url_with_auth,
        "-t",
        str(duration_sec),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-c",
        "copy",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=duration_sec + 25)
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "error": f"ffmpeg timed out after {duration_sec + 25}s (possible RTSP stall)",
            "path": str(out_path),
        }
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        return {"ok": False, "error": proc.stderr.strip(), "path": str(out_path)}
    size_mb = out_path.stat().st_size / (1024 * 1024) if out_path.exists() else 0.0
    return {
        "ok": True,
        "path": str(out_path),
        "size_mb": round(size_mb, 2),
        "elapsed_sec": round(elapsed, 1),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 0 hardware probe for EZVIZ CS-TY1 3MP.")
    parser.add_argument("--ip", default=None, help="Camera LAN IP (default: EZVIZ_IP in .env)")
    parser.add_argument("--user", default=None, help="Camera username (default: EZVIZ_USER or admin)")
    parser.add_argument("--password", default=None, help="Verification code (default: EZVIZ_PASSWORD in .env)")
    parser.add_argument("--rtsp-port", type=int, default=None, help="RTSP port (default: 554)")
    parser.add_argument("--onvif-port", type=int, default=None, help="ONVIF port (default: 80)")
    parser.add_argument(
        "--measure-seconds",
        type=float,
        default=3.0,
        help="Seconds to measure real FPS per RTSP stream (default: 3.0)",
    )
    parser.add_argument(
        "--test-ptz",
        action="store_true",
        help="Perform a tiny 0.25s Pan right/left nudge to measure ONVIF PTZ RPC latency",
    )
    parser.add_argument(
        "--record-seconds",
        type=int,
        default=0,
        help="If > 0, record lossless sample MP4 clip(s) of working streams into data/samples/",
    )
    parser.add_argument(
        "--tag",
        default="sample",
        help="Filename tag for recorded clips, e.g. 'day' or 'night_ir' (default: sample)",
    )
    parser.add_argument(
        "--probe-fallbacks",
        action="store_true",
        help="Also test fallback RTSP paths even when ONVIF already returned stream URIs",
    )
    parser.add_argument(
        "--json-out",
        default=str(REPO_ROOT / "data" / "probe_report.json"),
        help="Path to save sanitized JSON report (credentials masked)",
    )
    return parser.parse_args()


def main() -> int:
    load_dotenv(REPO_ROOT / ".env")
    args = parse_args()

    ip = args.ip or os.getenv("EZVIZ_IP", "192.168.1.151")
    user = args.user or os.getenv("EZVIZ_USER", "admin")
    password = args.password or os.getenv("EZVIZ_PASSWORD", "")
    rtsp_port = args.rtsp_port or int(os.getenv("EZVIZ_RTSP_PORT", "554"))
    onvif_port = args.onvif_port or int(os.getenv("EZVIZ_ONVIF_PORT", "80"))

    console.print(
        Panel.fit(
            f"[bold cyan]EZVIZ CS-TY1 Phase 0 Hardware Probe[/bold cyan]\n"
            f"Target IP: [bold]{ip}[/bold] | RTSP: {rtsp_port} | ONVIF: {onvif_port}",
            border_style="cyan",
        )
    )

    if not password or password == "YOUR_6_CHAR_VERIFICATION_CODE":
        console.print(
            "[bold yellow]Missing EZVIZ_PASSWORD![/bold yellow]\n"
            f"Copy [cyan]{REPO_ROOT / '.env.example'}[/cyan] to [cyan]{REPO_ROOT / '.env'}[/cyan] "
            "and set your 6-character EZVIZ Verification Code, then re-run."
        )
        return 2

    # 1. Port check
    ports_to_check = sorted({onvif_port, 443, rtsp_port, 8000, 8443, 9010})
    port_status = check_ports(ip, ports_to_check)
    port_table = Table(title="1. TCP Port Reachability")
    port_table.add_column("Port", justify="right")
    port_table.add_column("Status")
    for p, is_open in port_status.items():
        port_table.add_row(str(p), "[green]OPEN[/green]" if is_open else "[red]CLOSED[/red]")
    console.print(port_table)

    # 2. ONVIF probe
    onvif_report = probe_onvif(ip, onvif_port, user, password, test_ptz=args.test_ptz)
    if onvif_report["connected"]:
        dev = onvif_report["device_info"]
        caps = onvif_report["capabilities"]
        console.print(
            Panel(
                f"Manufacturer: [bold]{dev.get('manufacturer')}[/bold] | "
                f"Model: [bold]{dev.get('model')}[/bold]\n"
                f"Firmware: {dev.get('firmware')} | Serial: {dev.get('serial')}\n"
                f"Capabilities: Media={caps.get('media')} | "
                f"[bold]PTZ={caps.get('ptz')}[/bold] | "
                f"Events={caps.get('events')} | Imaging={caps.get('imaging')}",
                title="2. ONVIF Device & Capabilities",
                border_style="green",
            )
        )
        if onvif_report["profiles"]:
            prof_table = Table(title="ONVIF Media Profiles")
            prof_table.add_column("Profile")
            prof_table.add_column("Token")
            prof_table.add_column("Codec")
            prof_table.add_column("Resolution")
            prof_table.add_column("FPS")
            prof_table.add_column("PTZ Cfg")
            prof_table.add_column("Stream URI")
            for pr in onvif_report["profiles"]:
                prof_table.add_row(
                    str(pr["name"]),
                    str(pr["token"]),
                    str(pr["encoding"]),
                    f"{pr['width']}x{pr['height']}",
                    str(pr["fps_limit"]),
                    "[green]YES[/green]" if pr["has_ptz_config"] else "no",
                    str(pr["uri_masked"] or "-"),
                )
            console.print(prof_table)

        ptz_info = onvif_report["ptz"]
        if ptz_info.get("supported"):
            console.print(f"[bold green]ONVIF PTZ Service: SUPPORTED[/bold green] -> {ptz_info}")
        else:
            console.print("[yellow]ONVIF PTZ Service: NOT reported by camera[/yellow]")
    else:
        console.print(f"[yellow]ONVIF probe failed:[/yellow] {onvif_report.get('error')}")

    # 3. RTSP stream probing
    cuvid_decoders = get_host_cuvid_decoders()
    candidate_urls: list[tuple[str, str]] = []
    seen_clean: set[str] = set()

    for item in onvif_report.get("stream_uris", []):
        raw_uri = item["uri"]
        authed = inject_credentials(raw_uri, user, password)
        key = mask_url(authed)
        if key not in seen_clean:
            seen_clean.add(key)
            candidate_urls.append((f"onvif:{item['profile']}", authed))

    if not candidate_urls or args.probe_fallbacks:
        for path in FALLBACK_RTSP_PATHS:
            authed = inject_credentials(f"rtsp://{ip}:{rtsp_port}{path}", user, password)
            key = mask_url(authed)
            if key not in seen_clean:
                seen_clean.add(key)
                candidate_urls.append((f"fallback:{path}", authed))

    console.print(f"\n[bold]3. Probing {len(candidate_urls)} RTSP stream candidate(s)...[/bold]")
    rtsp_results: list[dict[str, Any]] = []
    working_streams: list[tuple[str, str, dict[str, Any]]] = []

    for label, authed_url in candidate_urls:
        res = probe_rtsp_stream(
            authed_url,
            measure_seconds=args.measure_seconds,
            cuvid_decoders=cuvid_decoders,
        )
        res["label"] = label
        rtsp_results.append(res)
        if res["ok"]:
            working_streams.append((label, authed_url, res))
            # If we already found ONVIF-discovered streams and fallback duplicates same res, keep going briefly

    rtsp_table = Table(title="RTSP Stream Probe Results")
    rtsp_table.add_column("Label")
    rtsp_table.add_column("URL")
    rtsp_table.add_column("Status")
    rtsp_table.add_column("Codec")
    rtsp_table.add_column("Resolution")
    rtsp_table.add_column("Real FPS")
    rtsp_table.add_column("TTFF (ms)")
    rtsp_table.add_column("Audio")
    rtsp_table.add_column("NVDEC")
    for r in rtsp_results:
        if r["ok"]:
            audio_str = (
                f"{r['audio']['codec']}@{r['audio']['sample_rate']}Hz" if r.get("audio") else "none"
            )
            rtsp_table.add_row(
                r["label"],
                r["url"],
                "[green]OK[/green]",
                str(r["codec"]),
                f"{r['width']}x{r['height']}",
                f"{r['measured_fps']} (nom: {r['nominal_fps']})",
                str(r["ttff_ms"]),
                audio_str,
                f"[green]{r['nvdec_decoder']}[/green]" if r.get("nvdec_decoder") else "CPU only",
            )
        else:
            rtsp_table.add_row(
                r["label"],
                r["url"],
                "[dim]fail[/dim]",
                "-",
                "-",
                "-",
                "-",
                "-",
                str(r.get("error", ""))[:40],
            )
    console.print(rtsp_table)

    # 4. Optional sample recording (unique resolutions only)
    recordings: list[dict[str, Any]] = []
    if args.record_seconds > 0 and working_streams:
        console.print(f"\n[bold]4. Recording {args.record_seconds}s lossless sample clip(s)...[/bold]")
        recorded_res: set[tuple[int, int]] = set()
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        for label, authed_url, meta in working_streams:
            res_key = (meta["width"], meta["height"])
            if res_key in recorded_res:
                continue
            recorded_res.add(res_key)
            fname = f"{args.tag}_{meta['width']}x{meta['height']}_{meta['codec']}_{ts}.mp4"
            out_path = REPO_ROOT / "data" / "samples" / fname
            console.print(f"  Recording {meta['width']}x{meta['height']} ({meta['codec']}) -> {out_path.name} ...")
            rec = record_sample_clip(authed_url, out_path, args.record_seconds)
            rec["resolution"] = f"{meta['width']}x{meta['height']}"
            rec["codec"] = meta["codec"]
            recordings.append(rec)
            if rec["ok"]:
                console.print(f"  [green]Saved[/green] {out_path} ({rec['size_mb']} MB)")
            else:
                console.print(f"  [red]Record failed:[/red] {rec.get('error')}")

    # Strip unmasked URIs before saving report
    sanitized_onvif = dict(onvif_report)
    sanitized_onvif["stream_uris"] = [
        {"profile": u["profile"], "token": u["token"], "uri": mask_url(u["uri"])}
        for u in onvif_report.get("stream_uris", [])
    ]

    full_report = {
        "timestamp": datetime.now().isoformat(),
        "ip": ip,
        "ports": port_status,
        "host_cuvid_decoders": sorted(cuvid_decoders),
        "onvif": sanitized_onvif,
        "rtsp": rtsp_results,
        "recordings": recordings,
    }
    json_path = Path(args.json_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    console.print(f"\n[dim]Sanitized report saved to:[/dim] {json_path}")

    return 0 if working_streams else 1


if __name__ == "__main__":
    sys.exit(main())
