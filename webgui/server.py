from __future__ import annotations

import argparse
import importlib
import base64
import hashlib
import gzip
import ipaddress
from functools import lru_cache
import sys
import tempfile
import io
import json
import math
import mimetypes
import os
import re
import shlex
import signal
import ssl
import select
import atexit
import subprocess
import threading
import time
import uuid
import webbrowser
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import storage, avp_recordings, nesting_cases


REPO_ROOT = Path(__file__).resolve().parents[1]
STATIC_ROOT = Path(__file__).resolve().parent / "static"
HOST = "127.0.0.1"
DEFAULT_PORT = 8767
REMOTE_HOST = "tk2"
REMOTE_ROOT = storage.DEFAULT_REMOTE_WORKSPACE
SSH_ARGS = [
    "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
    "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2",
]
MAX_LOG_CHARS = 180_000
PARAMETER_NAME = re.compile(r"^[a-z][a-z0-9_]*$")
DESIGN_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,79}$")
MINECRAFT_REGIONS_RELATIVE = "assets/minecraft_maps/regions.json"
MINECRAFT_REGION_LOCK = threading.RLock()


# Algorithm code runs in an isolated JSON-lines process, never imported by the host.
AVP_POSE_LOCK = threading.Lock()
AVP_POSE_PROCESS = None
AVP_POSE_SIGNATURE = None


def _stop_avp_pose():
    global AVP_POSE_PROCESS
    if AVP_POSE_PROCESS is not None:
        AVP_POSE_PROCESS.kill()
        AVP_POSE_PROCESS.wait(timeout=5)
        AVP_POSE_PROCESS = None


atexit.register(_stop_avp_pose)


def avp_pose(payload: dict) -> dict:
    global AVP_POSE_PROCESS, AVP_POSE_SIGNATURE
    with AVP_POSE_LOCK:
        root = REPO_ROOT / "algorithms/avp_remote"
        paths = [*root.glob("*.py"), root / "inputs/landau_v10/landau_v10_parallel_mesh.urdf"]
        signature = tuple((str(p), p.stat().st_mtime_ns) for p in paths)
        if signature != AVP_POSE_SIGNATURE:
            _stop_avp_pose()
            AVP_POSE_SIGNATURE = signature
        if AVP_POSE_PROCESS is None or AVP_POSE_PROCESS.poll() is not None:
            candidates = [os.environ.get("AVP_WEB_PYTHON", ""), sys.executable,
                *map(str, Path("/Applications/Blender.app/Contents/Resources").glob("*/python/bin/python*"))]
            python = None
            for candidate in candidates:
                if candidate and Path(candidate).is_file():
                    probe = subprocess.run([candidate, "-c", "import numpy"], capture_output=True, timeout=10)
                    if probe.returncode == 0:
                        python = candidate
                        break
            if python is None:
                raise ValueError("Pose solving needs NumPy. Set AVP_WEB_PYTHON to a Python with NumPy, or install Blender.")
            AVP_POSE_PROCESS = subprocess.Popen(
                [python, "-u", str(REPO_ROOT / "algorithms/avp_remote/web_pose.py")],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, cwd=REPO_ROOT)
        try:
            AVP_POSE_PROCESS.stdin.write(json.dumps(payload, allow_nan=False) + "\n")
            AVP_POSE_PROCESS.stdin.flush()
            if not select.select([AVP_POSE_PROCESS.stdout], [], [], 15)[0]:
                raise ValueError("AVP pose solver timed out")
            line = AVP_POSE_PROCESS.stdout.readline()
            if not line:
                raise ValueError("AVP pose worker stopped; prepare the browser scene first")
            return json.loads(line)
        except (OSError, ValueError):
            _stop_avp_pose()
            raise


def avp_artifact_paths() -> set[str]:
    manifest = json.loads((REPO_ROOT / 'algorithms/avp_remote/gui/manifest.json').read_text())
    return {item['path'] for group in [manifest, *manifest.get('examples', [])]
            for item in group.get('artifacts', [])}


def resolve_avp_artifact(relative: str) -> tuple[str, Path] | None:
    try:
        local = _safe_under(REPO_ROOT, relative)
    except ValueError:
        # Managed Nextcloud links use the same allowlist as other artifacts.
        return resolve_artifact(relative)
    if local.is_file():
        return ('repo', local)
    return resolve_artifact(relative)


@lru_cache(maxsize=24)
def compressed_file(path: str, modified: int, size: int) -> bytes:
    return gzip.compress(Path(path).read_bytes(), compresslevel=5, mtime=0)


@lru_cache(maxsize=1024)
def asset_digest(path: str, modified: int, changed: int, size: int) -> str:
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def asset_identity(path: Path) -> dict:
    stat = path.stat()
    return {'sha256': asset_digest(str(path.resolve()), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size),
            'byteLength': stat.st_size}


def motion_bundle_bytes(metadata_path: Path, frames_path: Path) -> bytes:
    """One lossless download from the existing, separately authorized evidence files."""
    if metadata_path.stat().st_size > 1024 * 1024 or frames_path.stat().st_size > 128 * 1024 * 1024:
        raise ValueError('Motion bundle exceeds the size limit')
    metadata = metadata_path.read_bytes()
    record = json.loads(metadata)
    if (not isinstance(record, dict) or record.get('format') != 'landau-walk-motion'
            or record.get('version') != 1 or record.get('payload') != 'motion.bin.gz'):
        raise ValueError('Unsupported motion bundle metadata')
    frames = frames_path.read_bytes()
    if len(frames) != record.get('compressedBytes') or hashlib.sha256(frames).hexdigest() != record.get('payloadSha256'):
        raise ValueError('Motion frames do not match their metadata')
    if 8 + len(metadata) + len(frames) > 128 * 1024 * 1024:
        raise ValueError('Motion bundle exceeds the size limit')
    return b'LWM1' + len(metadata).to_bytes(4, 'little') + metadata + frames


def gui_bind_host(value: str) -> str:
    if value == 'localhost':
        return '127.0.0.1'
    address = ipaddress.ip_address(value)
    if address.version == 4 and (address.is_loopback or address.is_unspecified or any(
            address in ipaddress.ip_network(network) for network in ('10.0.0.0/8', '172.16.0.0/12', '192.168.0.0/16', '100.64.0.0/10'))):
        return value
    raise ValueError('Bind to localhost, 0.0.0.0, or a LAN/Tailscale IPv4 address')


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def discover_manifests() -> list[dict]:
    manifests = []
    for path in sorted((REPO_ROOT / "algorithms").glob("*/gui/manifest.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        sandbox = path.parents[1].name
        if payload.get("id") != sandbox:
            raise ValueError(f"Manifest id {payload.get('id')!r} does not match {sandbox!r}")
        ledger_path = payload.get("milestonePath")
        if ledger_path:
            ledger = json.loads(_safe_under(REPO_ROOT, ledger_path).read_text())
            records=[*ledger.get('milestones',[]),*ledger.get('speedMilestones',[])]
            statuses = {item["id"]: item for item in records}
            declared={item['id']:item for item in payload.get('milestones',[])}
            order=ledger.get('executionOrder',list(declared))
            payload['milestones']=[{**declared.get(key,{}),**{k:v for k,v in statuses.get(key,{}).items()
                if k in ('id','name','displayLabel','targetSpeedMps','passWhen','status')}} for key in order]
            payload['currentGateId']=ledger.get('currentGateId')
            if payload.get("trainingDashboard"):
                session = ledger.get("sessionStatus", {})
                payload["trainingState"] = {
                    key: session[key] for key in
                    ("updatedAt", "nextWork", "checkpoint", "currentExperiment") if key in session
                }
                experiment = payload['trainingState'].get('currentExperiment', {})
                for key, suffix, kind in (('evidence', '.json', 'json'), ('video', '.mp4', 'video'), ('motion', '/motion.json', 'motion')):
                    relative = experiment.get(key)
                    if relative:
                        if (not relative.startswith(f'algorithms/{sandbox}/outputs/')
                                or not relative.endswith(suffix) or '..' in Path(relative).parts):
                            raise ValueError('Training evidence must be an algorithm output')
                        payload.setdefault('artifacts', []).append({
                            'label': 'Current experiment ' + key, 'path': relative, 'kind': kind,
                        })
                        if key == 'motion':
                            payload['artifacts'].append({'label':'Compressed motion samples',
                                'path':str(Path(relative).with_name('motion.bin.gz')),'kind':'binary'})
        payload["manifestPath"] = str(path.relative_to(REPO_ROOT))
        manifests.append(payload)
    return manifests


def manifest_map() -> dict[str, dict]:
    return {item["id"]: item for item in discover_manifests()}


def _safe_under(root: Path, relative: str) -> Path:
    if not relative or Path(relative).is_absolute():
        raise ValueError("Path must be a non-empty repository-relative path")
    root = root.resolve(strict=False)
    candidate = (root / relative).resolve(strict=False)
    candidate.relative_to(root)
    return candidate


def artifact_candidates(relative: str) -> list[tuple[str, Path]]:
    try:
        repo_path = _safe_under(REPO_ROOT, relative)
    except ValueError:
        # Release aliases may point at an explicitly managed Nextcloud asset.
        # Keep arbitrary external symlinks and traversal outside the allowlist.
        if not relative or Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise
        repo_path = (REPO_ROOT / relative).resolve(strict=False)
        managed_targets = {
            _safe_under(storage.cloud_root(), item["cloudPath"])
            for item in storage.managed_entries()
        }
        if repo_path not in managed_targets:
            raise
    return [
        ("repo", repo_path),
        ("nextcloud", _safe_under(storage.cloud_root() / "remote_outputs", relative)),
        ("nextcloud", _safe_under(storage.cloud_root(), relative)),
    ]


def resolve_artifact(relative: str) -> tuple[str, Path] | None:
    available = [(source, path) for source, path in artifact_candidates(relative) if path.is_file()]
    if not available:
        return None
    return max(available, key=lambda item: item[1].stat().st_mtime)


def evolution_artifacts(manifest: dict) -> list[dict]:
    """Allow only preview media explicitly attached to this sandbox's tree."""
    inspector = manifest.get("inspector", {})
    if inspector.get("type") != "evolutionTree" or not inspector.get("path"):
        return []
    resolved = resolve_artifact(inspector["path"])
    if not resolved:
        return []
    try:
        tree = json.loads(resolved[1].read_text())
    except (OSError, ValueError):
        return []
    prefix = f"algorithms/{manifest['id']}/outputs/"
    kinds = {".mp4": "video", ".webm": "video", ".png": "image", ".jpg": "image", ".json": "json"}
    artifacts = {}
    for node in tree.get("nodes", []):
        for item in node.get("artifacts", []):
            path = item.get("path", "")
            if not isinstance(path, str) or not path.startswith(prefix) or ".." in Path(path).parts:
                continue
            kind = "binary" if Path(path).name == "motion.bin.gz" else kinds.get(Path(path).suffix.lower())
            if not kind:
                continue
            try:
                for root in (REPO_ROOT, storage.cloud_root() / "remote_outputs", storage.cloud_root()):
                    _safe_under(root / prefix, path[len(prefix):])
            except ValueError:
                continue
            artifacts[path] = {**item, "kind": kind, "label": item.get("label") or f"{node.get('label', 'Run')} · {Path(path).name}", "evolutionOnly": True}
    return list(artifacts.values())


@lru_cache(maxsize=8)
def lineage_snapshot(path: str, modified: int, changed: int, size: int) -> tuple[dict, dict]:
    """Cache only the declared ledger; never inspect its checkpoint/media files."""
    tree = json.loads(Path(path).read_text())
    nodes = {node['id']: node for node in tree.get('nodes', [])}
    fields = {'id', 'label', 'modelId', 'parentIds', 'milestoneId', 'kind', 'status',
              'startedAt', 'result', 'step'}
    summary = {key: tree[key] for key in ('models', 'milestones', 'activeModelId',
               'currentNodeId', 'speedGoal', 'generatedAt') if key in tree}
    summary['nodes'] = [{**{key: value for key, value in node.items() if key in fields},
                         'hasPlayback': bool(node.get('playback'))} for node in nodes.values()]
    summary['revision'] = hashlib.sha256(f'{path}:{modified}:{changed}:{size}'.encode()).hexdigest()
    summary['summaryOnly'] = True
    return summary, nodes


def lineage_payload(sandbox: str, node_id: str = '') -> dict:
    manifest = manifest_map().get(sandbox, {})
    inspector = manifest.get('inspector', {})
    if inspector.get('type') != 'evolutionTree' or not inspector.get('path'):
        raise ValueError('Sandbox does not declare a checkpoint lineage')
    resolved = resolve_artifact(inspector['path'])
    if not resolved:
        raise ValueError('Checkpoint lineage is not available')
    path = resolved[1]
    stat = path.stat()
    summary, nodes = lineage_snapshot(str(path), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
    if not node_id:
        return summary
    if node_id not in nodes:
        raise ValueError('Unknown lineage node')
    return {'revision': summary['revision'], 'node': nodes[node_id]}


def _nesting_artifact_entries(root: Path):
    """Scan each directory once, without following file or directory symlinks."""
    root_names = {"problem.json", "solution.json", "run.json", "index.json", "analysis.json"}
    child_names = {"problem.json", "solution.json", "run.json"}
    def entries(directory, prefix=""):
        try:
            with os.scandir(directory) as scan:
                for entry in scan:
                    if entry.is_symlink():
                        continue
                    if entry.is_dir(follow_symlinks=False) and not prefix:
                        yield from entries(entry.path, entry.name + "/")
                    elif entry.is_file(follow_symlinks=False):
                        names = child_names if prefix else root_names
                        if entry.name in names or entry.name.endswith(".png") or (prefix and entry.name.endswith(".solution.json")):
                            yield prefix + entry.name, entry.stat(follow_symlinks=False)
        except FileNotFoundError:
            # A new run may be moving into the output root while it is scanned.
            return
    yield from entries(root)


def nesting_workspace_files() -> dict[str, dict]:
    """Only manifest-owned output roots and known inspection artifact filenames."""
    manifest = manifest_map().get("widget_nesting_2d", {})
    files = {}
    for relative_root in manifest.get("workspace", {}).get("outputRoots", []):
        if not relative_root.startswith("algorithms/widget_nesting_2d/outputs/"):
            continue
        for source, root in artifact_candidates(relative_root):
            if not root.is_dir():
                continue
            for name, stat in _nesting_artifact_entries(root):
                relative = relative_root.rstrip("/") + "/" + name
                item = {"path": relative, "source": source, "size": stat.st_size,
                        "modifiedAt": datetime.fromtimestamp(stat.st_mtime, timezone.utc).isoformat(),
                        "kind": "image" if name.endswith(".png") else "json"}
                if relative not in files or item["modifiedAt"] > files[relative]["modifiedAt"]:
                    files[relative] = item
    return files


def nesting_history(*, include_reports: bool = False) -> dict:
    """Bundle captured reports and legacy metrics in one inventory pass."""
    files = nesting_workspace_files()
    payload = {"files": list(files.values())}
    if not include_reports:
        return payload
    documents, errors = {}, []
    def read(relative):
        if relative not in files:
            return None
        try:
            resolved = resolve_artifact(relative)
            if resolved is None:
                raise FileNotFoundError("Artifact disappeared during refresh")
            document = json.loads(resolved[1].read_text())
            if not isinstance(document, dict):
                raise ValueError("Expected a JSON object")
            documents[relative] = document
            return document
        except (OSError, ValueError) as error:
            errors.append({"path": relative, "error": str(error)})
            return None
    for relative in files:
        if relative.endswith(("/analysis.json", "/index.json")):
            if relative.endswith("/index.json") and relative[:-10] + "analysis.json" in files:
                continue
            read(relative)
        elif relative.endswith("/run.json"):
            run = read(relative)
            if run is not None and not run.get("results"):
                # Legacy single-engine runs kept their metrics in solution.json.
                read(relative[:-8] + "solution.json")
    payload.update(documents=documents, errors=errors)
    return payload


def declared_artifact_paths(*, include_nesting: bool = True) -> set[str]:
    paths: set[str] = set(nesting_workspace_files()) if include_nesting else set()
    for manifest in discover_manifests():
        paths.update(item["path"] for item in evolution_artifacts(manifest))
        for artifact in manifest.get("artifacts", []):
            paths.add(artifact["path"])
        for example in manifest.get("examples", []):
            for artifact in example.get("artifacts", []):
                paths.add(artifact["path"])
        for candidate in manifest.get("viewer", {}).get("urdfCandidates", []):
            paths.add(candidate["path"])
        inspector = manifest.get("inspector", {})
        if inspector.get("path"):
            paths.add(inspector["path"])
    return paths


def _minecraft_map_config(map_id: str) -> dict:
    manifest = manifest_map().get("minecraft_building_mapper", {})
    maps = manifest.get("viewer", {}).get("maps", [])
    selected = next((item for item in maps if item.get("id") == map_id), None)
    if selected is None:
        raise ValueError("Unknown Minecraft map")
    return selected


def _minecraft_regions_path() -> Path:
    return _safe_under(storage.cloud_root(), MINECRAFT_REGIONS_RELATIVE)


def load_minecraft_regions() -> dict:
    path = _minecraft_regions_path()
    with MINECRAFT_REGION_LOCK:
        if not path.is_file():
            return {"schema": "geo.minecraft-map-regions/v1", "regions": []}
        payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "geo.minecraft-map-regions/v1" or not isinstance(payload.get("regions"), list):
        raise ValueError("Minecraft region index has an unsupported format")
    return payload


def _write_minecraft_regions(payload: dict) -> None:
    path = _minecraft_regions_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def save_minecraft_region(region: object) -> dict:
    if not isinstance(region, dict):
        raise ValueError("Region must be a JSON object")
    name = str(region.get("name", "")).strip()
    if not name or len(name) > 80 or any(ord(character) < 32 for character in name):
        raise ValueError("Region name must contain 1 to 80 printable characters")
    map_id = str(region.get("mapId", ""))
    selected = _minecraft_map_config(map_id)
    normalized = region.get("normalized")
    if not isinstance(normalized, dict):
        raise ValueError("Region requires normalized image coordinates")
    coordinates = {
        key: _require_finite(normalized.get(key), f"normalized.{key}")
        for key in ("x0", "y0", "x1", "y1")
    }
    if any(value < 0 or value > 1 for value in coordinates.values()):
        raise ValueError("Normalized region coordinates must stay between 0 and 1")
    if coordinates["x1"] <= coordinates["x0"] or coordinates["y1"] <= coordinates["y0"]:
        raise ValueError("Region must have positive width and height")
    image_size = region.get("imageSize")
    if not isinstance(image_size, dict):
        raise ValueError("Region requires the source image size")
    image_width = int(_require_finite(image_size.get("width"), "imageSize.width"))
    image_height = int(_require_finite(image_size.get("height"), "imageSize.height"))
    if not 1 <= image_width <= 100_000 or not 1 <= image_height <= 100_000:
        raise ValueError("Source image dimensions are outside the supported range")
    record = {
        "id": f"region-{uuid.uuid4().hex[:12]}",
        "name": name,
        "mapId": map_id,
        "mapLabel": str(selected.get("label", map_id)),
        "mapPath": str(selected.get("path", "")),
        "normalized": coordinates,
        "image": {"width": image_width, "height": image_height},
        "pixels": {
            key: round(coordinates[key] * (image_width if key.startswith("x") else image_height), 2)
            for key in coordinates
        },
        "createdAt": utc_now(),
    }
    world_bounds = selected.get("worldBounds")
    if isinstance(world_bounds, dict):
        min_x = _require_finite(world_bounds.get("minX"), "worldBounds.minX")
        max_x = _require_finite(world_bounds.get("maxXExclusive"), "worldBounds.maxXExclusive")
        min_z = _require_finite(world_bounds.get("minZ"), "worldBounds.minZ")
        max_z = _require_finite(world_bounds.get("maxZExclusive"), "worldBounds.maxZExclusive")
        record["world"] = {
            "x0": round(min_x + coordinates["x0"] * (max_x - min_x), 2),
            "z0": round(min_z + coordinates["y0"] * (max_z - min_z), 2),
            "x1": round(min_x + coordinates["x1"] * (max_x - min_x), 2),
            "z1": round(min_z + coordinates["y1"] * (max_z - min_z), 2),
        }
    with MINECRAFT_REGION_LOCK:
        payload = load_minecraft_regions()
        payload["regions"].append(record)
        _write_minecraft_regions(payload)
    return record


def delete_minecraft_region(region_id: str) -> dict:
    if not region_id.startswith("region-") or len(region_id) > 80:
        raise ValueError("Invalid Minecraft region id")
    with MINECRAFT_REGION_LOCK:
        payload = load_minecraft_regions()
        remaining = [item for item in payload["regions"] if item.get("id") != region_id]
        if len(remaining) == len(payload["regions"]):
            raise KeyError(region_id)
        payload["regions"] = remaining
        _write_minecraft_regions(payload)
    return {"ok": True, "id": region_id}


def _designer_config(sandbox: str, design_id: str = "") -> tuple[dict, Path]:
    manifest = manifest_map().get(sandbox)
    designer = manifest.get("designer", {}) if manifest else {}
    if designer.get("type") != "stellarisShipDesigner":
        raise ValueError("Sandbox does not declare a ship designer")
    designs = designer.get("designs", [])
    if designs:
        selected = design_id or str(designer.get("defaultDesign", "")) or str(designs[0].get("id", ""))
        config = next((item for item in designs if item.get("id") == selected), None)
        if config is None:
            raise ValueError("Unknown ship design")
    else:
        config = designer
    relative = str(config.get("configPath", ""))
    expected = f"algorithms/{sandbox}/inputs/"
    if not relative.startswith(expected) or not relative.endswith(".json"):
        raise ValueError("Ship design path must stay inside the sandbox inputs folder")
    return config, _safe_under(REPO_ROOT, relative)


def _designer_model(sandbox: str, design_id: str = "") -> Path:
    config, _ = _designer_config(sandbox, design_id)
    relative = str(config.get("modelPath", ""))
    allowed = (
        f"algorithms/{sandbox}/inputs/",
        f"algorithms/{sandbox}/outputs/heart_animation_editor_rebuild/",
    )
    if not relative.startswith(allowed) or not relative.endswith(".glb"):
        raise ValueError("Ship model path must stay inside a declared sandbox model folder")
    return storage._safe_repo_path(relative)


def _designer_asset_root(sandbox: str) -> Path:
    manifest = manifest_map().get(sandbox, {})
    relative = manifest.get("designer", {}).get("assetRoot", "")
    if not relative.startswith(f"algorithms/{sandbox}/inputs/"):
        raise ValueError("Designer does not declare an asset folder")
    return _safe_under(REPO_ROOT, relative)


def designer_asset(sandbox: str, relative: str) -> Path:
    root = _designer_asset_root(sandbox)
    candidate = _safe_under(REPO_ROOT / "algorithms" / sandbox, relative)
    candidate.relative_to(root)
    if candidate.suffix.lower() not in {".png", ".dds"}:
        raise ValueError("Only portrait image assets can be served")
    return candidate


def import_designer_portrait(sandbox: str, name: str, encoded: str) -> dict:
    from PIL import Image
    root = _designer_asset_root(sandbox)
    if Path(name).suffix.lower() not in {".png", ".dds"}:
        raise ValueError("Upload a PNG or DDS portrait")
    if len(encoded) > 7_000_000:
        raise ValueError("Portrait exceeds 5 MiB")
    try:
        data = base64.b64decode(encoded, validate=True)
        if len(data) > 5 * 1024 * 1024:
            raise ValueError("Portrait exceeds 5 MiB")
        with Image.open(io.BytesIO(data)) as source:
            if source.width * source.height > 16_777_216:
                raise ValueError("Portrait dimensions are too large")
            converted = source.convert("RGBA")
            converted.thumbnail((512, 512))
    except (OSError, ValueError) as error:
        raise ValueError(f"Invalid portrait: {error}") from error
    key = "eqn_import_" + hashlib.sha256(data).hexdigest()[:12]
    directory = root / "imported"
    directory.mkdir(exist_ok=True)
    texture = directory / (key + ".dds")
    preview = directory / (key + ".png")
    converted.save(texture)
    converted.thumbnail((144, 144))
    converted.save(preview)
    algorithm = REPO_ROOT / "algorithms" / sandbox
    return {"portrait": {"id": key + "_" + uuid.uuid4().hex[:6], "name": Path(name).stem,
            "enabled": True, "texture": str(texture.relative_to(algorithm)),
            "preview": str(preview.relative_to(algorithm)), "sha256": hashlib.sha256(texture.read_bytes()).hexdigest()}}


def _require_finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{label} must be a finite number")
    if abs(float(value)) > 1_000_000:
        raise ValueError(f"{label} is outside the supported range")
    return float(value)


def _validate_vector(value: object, label: str) -> None:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{label} must have exactly three numbers")
    for index, item in enumerate(value):
        _require_finite(item, f"{label}[{index}]")


def validate_ship_design(design: object) -> dict:
    if not isinstance(design, dict):
        raise ValueError("Ship design must be a JSON object")
    encoded = json.dumps(design, ensure_ascii=False).encode("utf-8")
    if len(encoded) > 512_000:
        raise ValueError("Ship design exceeds the 512 KB editor limit")
    ship = design.get("ship")
    sections = design.get("sections")
    locators = design.get("locators")
    animation = design.get("animation")
    if not isinstance(ship, dict) or not isinstance(sections, list) or not isinstance(locators, list) or not isinstance(animation, dict):
        raise ValueError("Ship design requires ship, sections, locators, and animation fields")
    clips = animation.get("clips")
    if not isinstance(clips, list) or not clips:
        raise ValueError("Ship design requires at least one animation clip")
    clip_ids: set[str] = set()
    for index, clip in enumerate(clips):
        if not isinstance(clip, dict):
            raise ValueError(f"animation.clips[{index}] must be an object")
        clip_id = str(clip.get("id", ""))
        if not DESIGN_ID.fullmatch(clip_id) or clip_id in clip_ids:
            raise ValueError(f"animation.clips[{index}] has an invalid or duplicate id")
        clip_ids.add(clip_id)
        duration = clip.get("duration")
        if isinstance(duration, bool) or not isinstance(duration, (int, float)) or not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"animation.clips[{index}].duration must be positive and finite")
    if animation.get("selected") not in clip_ids:
        raise ValueError("Selected animation does not name a declared clip")
    game_state_map = animation.get("gameStateMap", {})
    if not isinstance(game_state_map, dict) or any(clip_id not in clip_ids for clip_id in game_state_map.values()):
        raise ValueError("Game animation bindings must name declared clips")
    if not 1 <= len(sections) <= 24:
        raise ValueError("Ship design must contain between 1 and 24 sections")
    if len(locators) > 256:
        raise ValueError("Ship design supports at most 256 locators")
    identifiers: set[str] = set()
    for collection_name, collection in (("sections", sections), ("locators", locators)):
        for index, item in enumerate(collection):
            if not isinstance(item, dict):
                raise ValueError(f"{collection_name}[{index}] must be an object")
            identifier = str(item.get("id", ""))
            if not DESIGN_ID.fullmatch(identifier) or identifier in identifiers:
                raise ValueError(f"{collection_name}[{index}] has an invalid or duplicate id")
            identifiers.add(identifier)
            if "position" in item:
                _validate_vector(item["position"], f"{collection_name}[{index}].position")
            if "rotation" in item:
                _validate_vector(item["rotation"], f"{collection_name}[{index}].rotation")
            if collection_name == "sections":
                for child_name in ("parts", "slots"):
                    children = item.get(child_name, [])
                    if not isinstance(children, list) or len(children) > 256:
                        raise ValueError(f"{collection_name}[{index}].{child_name} is invalid")
                    for child_index, child in enumerate(children):
                        if not isinstance(child, dict):
                            raise ValueError(f"{child_name}[{child_index}] must be an object")
                        child_id = str(child.get("id", ""))
                        if not DESIGN_ID.fullmatch(child_id) or child_id in identifiers:
                            raise ValueError(f"{child_name}[{child_index}] has an invalid or duplicate id")
                        identifiers.add(child_id)
                        if child_name == "parts":
                            _validate_vector(child.get("position"), f"{child_name}[{child_index}].position")
                            _validate_vector(child.get("scale"), f"{child_name}[{child_index}].scale")
    return design


def designer_catalog(sandbox: str) -> list[dict]:
    manifest = manifest_map().get(sandbox)
    designer = manifest.get("designer", {}) if manifest else {}
    if designer.get("type") != "stellarisShipDesigner":
        raise ValueError("Sandbox does not declare a ship designer")
    designs = designer.get("designs", [])
    if not designs:
        designs = [{"id": "default", "label": designer.get("label", "Ship design")}]
    return [
        {"id": str(item["id"]), "label": str(item.get("label", item["id"])), "description": str(item.get("description", ""))}
        for item in designs
    ]


def load_ship_design(sandbox: str, design_id: str = "") -> dict:
    _, path = _designer_config(sandbox, design_id)
    return validate_ship_design(json.loads(path.read_text(encoding="utf-8")))


def save_ship_design(sandbox: str, design: object, *, design_id: str = "", sync_tk2: bool = False) -> dict:
    _, path = _designer_config(sandbox, design_id)
    validated = validate_ship_design(design)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(validated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if "mod" in validated:
        try:
            checked = subprocess.run([sys.executable, str(REPO_ROOT / "algorithms" / sandbox / "mod_builder.py"),
                                      "--check-config", "--config", str(temporary)], capture_output=True, text=True, timeout=30)
            if checked.returncode:
                raise ValueError(checked.stderr.strip() or "Mod configuration is invalid")
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    temporary.replace(path)
    result = {"ok": True, "path": str(path.relative_to(REPO_ROOT)), "savedAt": utc_now(), "sync": None}
    if sync_tk2:
        result["sync"] = storage.sync_source_tk2(remote=REMOTE_HOST)
    return result


def _rimworld_prepare_config(sandbox: str) -> tuple[dict, Path, Path]:
    manifest = manifest_map().get(sandbox)
    designer = manifest.get("designer", {}) if manifest else {}
    if designer.get("type") != "rimworldPrepare":
        raise ValueError("Sandbox does not declare a RimWorld Prepare editor")
    algorithm_root = _safe_under(REPO_ROOT, f"algorithms/{sandbox}")
    config_path = _safe_under(REPO_ROOT, str(designer.get("configPath", "")))
    catalog_path = _safe_under(REPO_ROOT, str(designer.get("catalogPath", "")))
    config_path.relative_to(algorithm_root / "inputs")
    catalog_path.relative_to(algorithm_root / "outputs")
    return designer, config_path, catalog_path


def rimworld_prepare_workspace(sandbox: str) -> dict:
    designer, config_path, catalog_path = _rimworld_prepare_config(sandbox)
    if not catalog_path.is_file():
        raise ValueError("Yuran catalog is missing; run Refresh Yuran source from TK2")
    payload = {
        "sandbox": sandbox,
        "designer": designer,
        "workspace": json.loads(config_path.read_text(encoding="utf-8")),
        "catalog": json.loads(catalog_path.read_text(encoding="utf-8")),
    }
    import_report = config_path.parents[1] / "outputs" / "imports" / "dragon_skin_import.json"
    if import_report.is_file():
        imported = json.loads(import_report.read_text(encoding="utf-8"))
        if imported.get("version") == 3:
            payload["skinImport"] = imported
    return payload


def save_rimworld_prepare_workspace(sandbox: str, workspace: object) -> dict:
    _, config_path, _ = _rimworld_prepare_config(sandbox)
    algorithm_root = config_path.parents[1]
    encoded = json.dumps(workspace, ensure_ascii=False).encode("utf-8")
    if len(encoded) > 512_000:
        raise ValueError("RimWorld workspace exceeds 512 KB")
    temporary = config_path.with_suffix(".json.tmp")
    temporary.write_bytes(encoded + b"\n")
    try:
        checked = subprocess.run(
            [sys.executable, str(algorithm_root / "builder.py"), "validate-config", "--config", str(temporary)],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=30, check=False,
        )
        if checked.returncode:
            raise ValueError(checked.stderr.strip() or checked.stdout.strip() or "RimWorld workspace is invalid")
        temporary.replace(config_path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return {"ok": True, "path": str(config_path.relative_to(REPO_ROOT)), "savedAt": utc_now()}


def rimworld_prepare_asset(sandbox: str, relative: str) -> Path:
    designer, _, _ = _rimworld_prepare_config(sandbox)
    if not relative or Path(relative).is_absolute() or ".." in Path(relative).parts:
        raise ValueError("Invalid RimWorld asset path")
    algorithm_root = _safe_under(REPO_ROOT, f"algorithms/{sandbox}")
    candidate = _safe_under(algorithm_root, relative)
    roots = [_safe_under(REPO_ROOT, str(value)) for value in designer.get("assetRoots", [])]
    if not any(_is_relative_to(candidate, root) for root in roots):
        raise ValueError("RimWorld asset is outside declared roots")
    if candidate.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
        raise ValueError("Only RimWorld image assets can be served")
    return candidate


def import_rimworld_skin(sandbox: str, name: str, encoded: str) -> dict:
    from PIL import Image

    _, config_path, _ = _rimworld_prepare_config(sandbox)
    if Path(name).suffix.lower() != ".png":
        raise ValueError("Upload the edited PNG skin sheet")
    if len(encoded) > 22_000_000:
        raise ValueError("Skin sheet exceeds 16 MiB")
    try:
        data = base64.b64decode(encoded, validate=True)
    except ValueError as error:
        raise ValueError("Skin sheet is not valid base64") from error
    if len(data) > 16 * 1024 * 1024:
        raise ValueError("Skin sheet exceeds 16 MiB")
    algorithm_root = config_path.parents[1]
    metadata_path = algorithm_root / "outputs" / "previews" / "yuran_skin_img2img.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_size = tuple(metadata.get("canvasSize", []))
    if metadata.get("version") != 3 or len(expected_size) != 2:
        raise ValueError("Dragon skin template metadata is missing or outdated; refresh the Yuran inventory")
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "PNG":
                raise ValueError("Skin sheet must be a PNG")
            original_size = image.size
            image.load()
    except OSError as error:
        raise ValueError(f"Invalid skin sheet: {error}") from error
    expected_ratio = expected_size[0] / expected_size[1]
    actual_ratio = original_size[0] / original_size[1]
    aspect_error = abs(actual_ratio - expected_ratio) / expected_ratio
    scale_error = max(abs(original_size[index] / expected_size[index] - 1) for index in (0, 1))
    if original_size != expected_size and (aspect_error > 0.01 or scale_error > 0.15):
        raise ValueError(
            f"Skin sheet is {original_size[0]}x{original_size[1]}; expected {expected_size[0]}x{expected_size[1]} "
            "or a near-proportional img2img export within 15%"
        )
    normalized_data = data
    normalized = original_size != expected_size
    if normalized:
        with Image.open(io.BytesIO(data)) as image:
            resized = image.convert("RGBA").resize(expected_size, Image.Resampling.LANCZOS)
            normalized_buffer = io.BytesIO()
            resized.save(normalized_buffer, format="PNG")
            normalized_data = normalized_buffer.getvalue()
    import_root = algorithm_root / "outputs" / "imports"
    run_id = hashlib.sha256(data).hexdigest()[:12]
    run_root = import_root / "runs" / run_id
    run_root.mkdir(parents=True, exist_ok=True)
    original_sheet = run_root / "uploaded_original.png"
    sheet = run_root / "dragon_skin_sheet.png"
    original_sheet.write_bytes(data)
    sheet.write_bytes(normalized_data)
    split = subprocess.run(
        [sys.executable, str(algorithm_root / "builder.py"), "split-skin", str(sheet)],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=45, check=False,
    )
    if split.returncode:
        raise ValueError(split.stderr.strip() or split.stdout.strip() or "Skin split failed")
    result = json.loads(split.stdout)
    result["upload"] = {
        "name": Path(name).name, "original": str(original_sheet.relative_to(algorithm_root)),
        "sha256": hashlib.sha256(data).hexdigest(), "originalSize": list(original_size),
        "normalizedSize": list(expected_size), "normalizationApplied": normalized,
        "aspectErrorPercent": round(aspect_error * 100, 4),
    }
    if normalized:
        stages = result.get("stages", [])
        stages.insert(1, {"id": "normalize", "order": 2,
                          "label": f"Normalized {original_size[0]}×{original_size[1]} → {expected_size[0]}×{expected_size[1]}",
                          "status": "success"})
        for order, stage in enumerate(stages, 1):
            stage["order"] = order
    report_path = import_root / "dragon_skin_import.json"
    report_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"ok": True, "path": str(sheet.relative_to(algorithm_root)), "sha256": hashlib.sha256(data).hexdigest(), "result": result}


def _parameter_values(example: dict, supplied: dict) -> dict[str, str]:
    definitions = {item["id"]: item for item in example.get("parameters", [])}
    unknown = set(supplied) - set(definitions)
    if unknown:
        raise ValueError(f"Unknown parameters: {', '.join(sorted(unknown))}")
    values: dict[str, str] = {}
    for name, definition in definitions.items():
        if not PARAMETER_NAME.fullmatch(name):
            raise ValueError(f"Invalid parameter id: {name}")
        value = supplied.get(name, definition.get("default"))
        if value is None:
            raise ValueError(f"Missing parameter: {name}")
        kind = definition.get("type", "text")
        if kind in {"number", "integer"}:
            number = float(value)
            if kind == "integer" and not number.is_integer():
                raise ValueError(f"{name} must be an integer")
            if "min" in definition and number < float(definition["min"]):
                raise ValueError(f"{name} is below the minimum")
            if "max" in definition and number > float(definition["max"]):
                raise ValueError(f"{name} is above the maximum")
            value = str(int(number)) if kind == "integer" else str(number)
        elif kind == "select":
            choices = [str(choice) for choice in definition.get("choices", [])]
            if str(value) not in choices:
                raise ValueError(f"{name} must be one of {', '.join(choices)}")
        else:
            value = str(value)
            pattern = definition.get("pattern")
            if pattern and not re.fullmatch(pattern, value):
                raise ValueError(f"{name} has an invalid value")
        values[name] = str(value)
    return values


def build_example_command(manifest: dict, example: dict, supplied: dict, target: str | None = None) -> list[str]:
    values = _parameter_values(example, supplied)
    template = example.get("commands", {}).get(target, example.get("command", []))
    command = []
    for token in template:
        expanded = str(token)
        for name, value in values.items():
            expanded = expanded.replace("{" + name + "}", value)
        if re.search(r"\{[a-z][a-z0-9_]*\}", expanded):
            raise ValueError(f"Unresolved command parameter in {expanded!r}")
        command.append(expanded)
    if not command:
        raise ValueError("Example has no command")
    return command


@dataclass
class Job:
    id: str
    sandbox: str
    example: str
    target: str
    command: list[str]
    resource: str | None
    artifacts: list[dict]
    preserve_runtime: bool = False
    status: str = "queued"
    createdAt: str = field(default_factory=utc_now)
    startedAt: str | None = None
    finishedAt: str | None = None
    returncode: int | None = None
    log: str = ""
    sync: list[dict] = field(default_factory=list)
    process: subprocess.Popen[str] | None = field(default=None, repr=False)

    def public(self) -> dict:
        payload = {
            "id": self.id,
            "sandbox": self.sandbox,
            "example": self.example,
            "target": self.target,
            "command": list(self.command),
            "resource": self.resource,
            "artifacts": list(self.artifacts),
            "status": self.status,
            "createdAt": self.createdAt,
            "startedAt": self.startedAt,
            "finishedAt": self.finishedAt,
            "returncode": self.returncode,
            "log": self.log,
            "sync": list(self.sync),
        }
        if self.sandbox == 'widget_nesting_2d' and self.example == 'case_comparison' and self.status == 'running':
            payload['comparisonProgress'] = nesting_cases.progress(REPO_ROOT, self.id)
        return payload


class JobManager:
    def __init__(self) -> None:
        self.jobs: dict[str, Job] = {}
        self.lock = threading.RLock()

    def list(self) -> list[dict]:
        with self.lock:
            return [job.public() for job in sorted(self.jobs.values(), key=lambda item: item.createdAt, reverse=True)[:30]]

    def get(self, job_id: str) -> Job:
        with self.lock:
            if job_id not in self.jobs:
                raise KeyError(job_id)
            return self.jobs[job_id]

    def start_example(self, sandbox: str, example_id: str, target: str | None, parameters: dict) -> dict:
        manifests = manifest_map()
        manifest = manifests.get(sandbox)
        if not manifest:
            raise ValueError("Unknown sandbox")
        example = next((item for item in manifest.get("examples", []) if item.get("id") == example_id), None)
        if not example:
            raise ValueError("Unknown example")
        allowed = example.get("targets", [example.get("target", "local")])
        chosen_target = target or example.get("target") or allowed[0]
        if chosen_target not in allowed or chosen_target not in {"local", "tk2"}:
            raise ValueError("Execution target is not allowed for this example")
        command = build_example_command(manifest, example, parameters, chosen_target)
        job_id = uuid.uuid4().hex[:12]
        artifacts = list(example.get("artifacts", []))
        if example.get("uniqueOutput") and manifest.get("workspace", {}).get("type") == "nesting":
            baseline = f"algorithms/{sandbox}/outputs/gui_example"
            destination = f"algorithms/{sandbox}/outputs/gui_runs/{job_id}"
            command = [token.replace(baseline, destination) for token in command]
            artifacts = [{**item, "path": item["path"].replace(baseline, destination)} for item in artifacts]
        resource = example.get("resource")
        with self.lock:
            if resource and any(job.status in {"queued", "running"} and job.resource == resource for job in self.jobs.values()):
                raise ValueError(f"A {resource} job is already running")
            job = Job(
                id=job_id, sandbox=sandbox, example=example_id,
                target=chosen_target, command=command, resource=resource,
                artifacts=artifacts,
                preserve_runtime=example.get("sourceSync") == "preserve-runtime",
            )
            self.jobs[job.id] = job
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job.public()

    def start_storage(self, action: str) -> dict:
        commands = {
            "hydrate": [os.fspath(Path(os.sys.executable)), "-m", "webgui.storage", "hydrate"],
            "audit": [os.fspath(Path(os.sys.executable)), "-m", "webgui.storage", "audit"],
            "push-tk2": [os.fspath(Path(os.sys.executable)), "-m", "webgui.storage", "push-tk2"],
            "pull-tk2": [os.fspath(Path(os.sys.executable)), "-m", "webgui.storage", "pull-tk2"],
            "sync-code-tk2": [os.fspath(Path(os.sys.executable)), "-m", "webgui.storage", "sync-code-tk2"],
        }
        if action not in commands:
            raise ValueError("Unknown storage action")
        with self.lock:
            job = Job(
                id=uuid.uuid4().hex[:12], sandbox="storage", example=action,
                target="local", command=commands[action], resource="storage", artifacts=[],
            )
            if any(item.status in {"queued", "running"} and item.resource == "storage" for item in self.jobs.values()):
                raise ValueError("A storage operation is already running")
            self.jobs[job.id] = job
        threading.Thread(target=self._run, args=(job,), daemon=True).start()
        return job.public()

    def cancel(self, job_id: str) -> dict:
        job = self.get(job_id)
        with self.lock:
            process = job.process
            if job.status not in {"queued", "running"}:
                return job.public()
            job.status = "cancelling"
        if process and process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                process.terminate()
        return job.public()

    def _append(self, job: Job, text: str) -> None:
        with self.lock:
            job.log = (job.log + text)[-MAX_LOG_CHARS:]

    def _persist_nesting_job(self, job: Job) -> None:
        if job.sandbox != "widget_nesting_2d":
            return
        relative = f"algorithms/widget_nesting_2d/outputs/gui_runs/{job.id}/run.json"
        record = {}
        resolved = resolve_artifact(relative)
        if resolved:
            try:
                record = json.loads(resolved[1].read_text())
            except (OSError, ValueError):
                pass
        command = job.command
        record.update(id=job.id, status=job.status, executionTarget=job.target,
                      startedAt=job.startedAt, finishedAt=job.finishedAt, command=command)
        record.setdefault("caseId", Path(command[command.index("--input") + 1]).stem)
        record.setdefault("parameters", {"seed": int(command[command.index("--seed") + 1])})
        if job.status in {"failed", "cancelled"}:
            record["error"] = job.log[-8000:]
        path = _safe_under(REPO_ROOT, relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Readers can request the catalog as soon as the worker exits.
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(path)

    def _run(self, job: Job) -> None:
        with self.lock:
            job.status = "running"
            job.startedAt = utc_now()
        if job.target == "tk2":
            self._append(job, ("$ use predeployed authoritative runtime\n" if job.preserve_runtime
                               else f"$ sync Mac source → {REMOTE_HOST}:{REMOTE_ROOT}\n"))
            try:
                synced = ({"ok": True, "output": "Preserving authoritative runtime; source sync disabled by manifest.\n"}
                          if job.preserve_runtime else storage.sync_source_tk2(remote=REMOTE_HOST, hydrate_assets=job.sandbox != "widget_nesting_2d"))
            except Exception as error:  # noqa: BLE001
                self._append(job, f"Source sync failed: {error}\n")
                with self.lock:
                    job.status = "failed"
                    job.returncode = -1
                    job.finishedAt = utc_now()
                self._persist_nesting_job(job)
                return
            self._append(job, synced.get("output", ""))
            if not synced.get("ok"):
                self._append(job, "\nSource sync failed; remote command was not started.\n")
                with self.lock:
                    job.status = "failed"
                    job.returncode = int(synced.get("returncode", -1))
                    job.finishedAt = utc_now()
                self._persist_nesting_job(job)
                return
            remote = f"cd {shlex.quote(REMOTE_ROOT)} && {shlex.join(job.command)}"
            command = ["ssh", *SSH_ARGS, REMOTE_HOST, remote]
        else:
            command = job.command
        self._append(job, f"$ {shlex.join(command)}\n\n")
        try:
            process = subprocess.Popen(
                command, cwd=REPO_ROOT, text=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, bufsize=1, start_new_session=True,
            )
            with self.lock:
                job.process = process
            assert process.stdout is not None
            for line in process.stdout:
                self._append(job, line)
            returncode = process.wait()
            with self.lock:
                job.returncode = returncode
                final_status = "succeeded" if returncode == 0 else ("cancelled" if job.status == "cancelling" else "failed")
            if (returncode == 0 or job.sandbox == "widget_nesting_2d") and job.target == "tk2" and job.artifacts:
                paths = [
                    item["path"].rstrip("/") + "/" if item.get("kind") == "directory" else item["path"]
                    for item in job.artifacts
                ]
                try:
                    job.sync = storage.pull_remote_artifacts(job.sandbox, paths)
                    for result in job.sync:
                        if result.get("ok"):
                            self._append(job, f"\nSynced artifact to Nextcloud: {result['path']}\n")
                        else:
                            self._append(job, f"\nArtifact not synced: {result['path']}\n{result.get('output', '')}\n")
                except Exception as error:  # noqa: BLE001
                    self._append(job, f"\nArtifact sync failed: {error}\n")
            with self.lock:
                job.status = final_status
        except Exception as error:  # noqa: BLE001
            self._append(job, f"\nLaunch failed: {error}\n")
            with self.lock:
                job.status = "failed"
                job.returncode = -1
        finally:
            with self.lock:
                job.finishedAt = utc_now()
                job.process = None
            self._persist_nesting_job(job)


JOBS = JobManager()


def remote_status() -> dict:
    command = ["ssh", *SSH_ARGS, REMOTE_HOST, "printf ready"]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False)
        return {"online": completed.returncode == 0 and completed.stdout == "ready", "detail": completed.stderr.strip()[:240]}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"online": False, "detail": str(error)}


def artifact_inventory(sandbox: str) -> list[dict]:
    manifest = manifest_map().get(sandbox)
    if not manifest:
        raise ValueError("Unknown sandbox")
    declared: dict[str, dict] = {}
    for artifact in manifest.get("artifacts", []):
        declared[artifact["path"]] = artifact
    for example in manifest.get("examples", []):
        for artifact in example.get("artifacts", []):
            if artifact.get("syncOnly"):
                continue
            declared[artifact["path"]] = artifact
    declared.update({item["path"]: item for item in evolution_artifacts(manifest)})
    inventory = []
    for path, artifact in declared.items():
        resolved = resolve_artifact(path)
        inventory.append({
            **artifact,
            "exists": bool(resolved),
            "source": resolved[0] if resolved else None,
            "size": resolved[1].stat().st_size if resolved else None,
            "modifiedAt": datetime.fromtimestamp(resolved[1].stat().st_mtime, timezone.utc).isoformat() if resolved else None,
            "url": f"/api/artifact?path={path}" if resolved else None,
        })
    return inventory


def robot_candidates() -> list[dict]:
    candidates = []
    allowed = declared_artifact_paths()
    for manifest in discover_manifests():
        for item in manifest.get("viewer", {}).get("urdfCandidates", []):
            path = item["path"]
            if path not in allowed:
                continue
            resolved = resolve_artifact(path)
            candidates.append({**item, "sandbox": manifest["id"], "exists": bool(resolved), "source": resolved[0] if resolved else None})
    return candidates


JOINT_GROUP_LABELS = {
    "left_arm": "Left arm",
    "right_arm": "Right arm",
    "left_leg": "Left leg",
    "right_leg": "Right leg",
    "body": "Body",
}


def _side_in_name(name: str, side: str) -> bool:
    tokens = re.split(r"[^a-z0-9]+", name.lower())
    short = "l" if side == "left" else "r"
    return side in tokens or short in tokens or name.lower().startswith(f"{side}_") or name.lower().endswith(f"_{short}")


def _joint_group(name: str) -> str:
    lowered = name.lower()
    leg_words = ("hip", "thigh", "knee", "shin", "ankle", "foot", "toe", "leg")
    for side in ("left", "right"):
        if not _side_in_name(lowered, side):
            continue
        return f"{side}_leg" if any(word in lowered for word in leg_words) else f"{side}_arm"
    return "body"


def _robot_joint_info(urdf_text: str) -> list[dict]:
    root = ET.fromstring(urdf_text)
    joints = []
    for node in root.findall("joint"):
        kind = node.attrib.get("type", "fixed")
        if kind == "fixed":
            continue
        limit = node.find("limit")
        lower = -3.141592653589793 if kind == "continuous" else float(limit.attrib.get("lower", -3.141592653589793)) if limit is not None else -3.141592653589793
        upper = 3.141592653589793 if kind == "continuous" else float(limit.attrib.get("upper", 3.141592653589793)) if limit is not None else 3.141592653589793
        name = node.attrib.get("name", "")
        group = _joint_group(name)
        joints.append({
            "name": name,
            "type": kind,
            "lower": lower,
            "upper": upper,
            "value": 0.0,
            "group": group,
            "groupLabel": JOINT_GROUP_LABELS[group],
        })
    return joints


def _mesh_workbench(sandbox: str) -> tuple[dict, dict]:
    manifest = manifest_map().get(sandbox)
    if not manifest or not manifest.get("meshWorkbench"):
        raise ValueError("Mesh workbench is not declared for this sandbox")
    return manifest, manifest["meshWorkbench"]


def _mesh_apply_example(manifest: dict, config: dict) -> dict:
    example_id = config.get("applyExample")
    example = next((item for item in manifest.get("examples", []) if item.get("id") == example_id), None)
    if not example:
        raise ValueError("Mesh workbench apply example is missing")
    return example


def _mesh_part_names(sandbox: str) -> list[str]:
    _, config = _mesh_workbench(sandbox)
    summary = resolve_artifact(config["summaryPath"])
    names: list[str] = []
    if summary:
        payload = json.loads(summary[1].read_text(encoding="utf-8"))
        links = payload.get("links", {})
        if isinstance(links, dict):
            names = [str(name) for name in links]
    if not names:
        stl_dir = config["stlDir"]
        for _, root in artifact_candidates(stl_dir):
            if root.is_dir():
                names.extend(path.stem for path in root.glob("*.stl"))
                break
    return sorted(set(names), key=lambda name: (_joint_group(name), name))


def _mesh_asset_relative(sandbox: str, part: str, variant: str, *, validate: bool = True) -> tuple[str, bool]:
    _, config = _mesh_workbench(sandbox)
    if validate and part not in _mesh_part_names(sandbox):
        raise ValueError("Unknown mesh body part")
    if variant not in {"source", "stl"}:
        raise ValueError("Mesh variant must be source or stl")
    directory = config["sourceMeshDir"] if variant == "source" else config["stlDir"]
    relative = f"{directory.rstrip('/')}/{part}.stl"
    return relative, False


def _mesh_catalog(sandbox: str) -> dict:
    manifest, config = _mesh_workbench(sandbox)
    example = _mesh_apply_example(manifest, config)
    parts = []
    for name in _mesh_part_names(sandbox):
        source_relative, source_fallback = _mesh_asset_relative(sandbox, name, "source", validate=False)
        stl_relative, _ = _mesh_asset_relative(sandbox, name, "stl", validate=False)
        source_resolved = resolve_artifact(source_relative)
        stl_resolved = resolve_artifact(stl_relative)
        group = _joint_group(name)
        parts.append({
            "name": name,
            "group": group,
            "groupLabel": JOINT_GROUP_LABELS[group],
            "sourceExists": bool(source_resolved) and not source_fallback,
            "stlExists": bool(stl_resolved),
            "sourceVersion": str(source_resolved[1].stat().st_mtime_ns) if source_resolved else "",
            "stlVersion": str(stl_resolved[1].stat().st_mtime_ns) if stl_resolved else "",
        })
    current = {}
    summary = resolve_artifact(config["summaryPath"])
    if summary:
        payload = json.loads(summary[1].read_text(encoding="utf-8"))
        lowpoly = payload.get("config", {}).get("lowpoly_default", {})
        current = {
            "method": payload.get("mesh_simplify_mode"),
            "target_face_ratio": lowpoly.get("target_face_ratio"),
            "max_faces": lowpoly.get("max_faces"),
            "max_hull_faces": payload.get("max_hull_faces"),
            "target_hull_points": payload.get("target_hull_points"),
            "min_thickness": payload.get("config", {}).get("min_thickness"),
        }
    return {
        "sandbox": sandbox,
        "parts": parts,
        "applyExample": example["id"],
        "target": example.get("target", "tk2"),
        "targets": example.get("targets", [example.get("target", "tk2")]),
        "parameters": example.get("parameters", []),
        "current": {key: value for key, value in current.items() if value is not None},
    }


def _mesh_part_urdf(sandbox: str, part: str, variant: str) -> dict:
    relative, fallback = _mesh_asset_relative(sandbox, part, variant)
    if not resolve_artifact(relative):
        raise ValueError("Selected mesh asset is not available")
    robot = ET.Element("robot", {"name": f"{part}_{variant}_preview"})
    link = ET.SubElement(robot, "link", {"name": part})
    visual = ET.SubElement(link, "visual")
    geometry = ET.SubElement(visual, "geometry")
    ET.SubElement(geometry, "mesh", {"filename": f"{part}.stl"})
    return {
        "urdf": ET.tostring(robot, encoding="unicode"),
        "path": relative,
        "joints": [],
        "part": part,
        "variant": variant,
        "sourceFallback": fallback,
    }


def _allowed_robot_path(relative: str) -> bool:
    # Asset requests only need the explicit declaration. Building the complete
    # robot catalog here repeatedly traverses remote artifacts for every STL.
    return any(item.get("path") == relative
               for manifest in discover_manifests()
               for item in manifest.get("viewer", {}).get("urdfCandidates", []))


def _resolve_robot_asset(urdf_relative: str, uri: str) -> Path | None:
    resolved = resolve_artifact(urdf_relative)
    if not resolved:
        return None
    _, urdf_path = resolved
    cleaned = uri.replace("\\", "/")
    variants = [cleaned]
    if cleaned.startswith("package://"):
        variants.append(cleaned.removeprefix("package://"))
        variants.append("/".join(cleaned.removeprefix("package://").split("/")[1:]))
    if cleaned.startswith("file://"):
        variants.append(cleaned.removeprefix("file://"))
    roots = [urdf_path.parent, REPO_ROOT, storage.cloud_root(), storage.cloud_root() / "remote_outputs"]
    for root in roots:
        for variant in variants:
            candidate = (root / variant).resolve(strict=False) if not Path(variant).is_absolute() else Path(variant).resolve(strict=False)
            allowed_roots = [REPO_ROOT.resolve(), storage.cloud_root().resolve(strict=False)]
            if not any(_is_relative_to(candidate, allowed) for allowed in allowed_roots):
                continue
            if candidate.is_file():
                return candidate
    return None


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def robot_asset_identities(relative: str, urdf: str) -> dict:
    identities = {}
    for uri in sorted({mesh.get('filename') for mesh in ET.fromstring(urdf).iter('mesh')} - {None, ''}):
        asset = _resolve_robot_asset(relative, uri)
        if asset:
            identities[uri] = asset_identity(asset)
    return identities


class GeoGuiServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True
    lan_https_url = None
    tls_profile = None


class Handler(BaseHTTPRequestHandler):
    server_version = "GeoLab/1.0"

    def log_message(self, format: str, *args) -> None:
        print(f"[geo-gui] {format % args}")

    def _json(self, payload: object, status: HTTPStatus = HTTPStatus.OK, *, revalidate: bool = False) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        decoded_size = len(data)
        if revalidate:
            import hashlib
            etag = 'W/"' + hashlib.sha256(data).hexdigest() + '"'
            if self.headers.get('If-None-Match') == etag:
                self.send_response(HTTPStatus.NOT_MODIFIED)
                self.send_header('ETag', etag)
                self.send_header('Cache-Control', 'private, no-cache')
                self.send_header('Vary', 'Accept-Encoding')
                self.end_headers()
                return
        compress = len(data) > 1024 and any(re.fullmatch(r'gzip(?:\s*;\s*q=(?!0(?:\.0*)?$)[0-9.]+)?', item.strip())
                                          for item in self.headers.get('Accept-Encoding', '').split(','))
        if compress:
            data = gzip.compress(data)
        self.send_response(status)
        self.send_header('Vary', 'Accept-Encoding')
        if compress:
            self.send_header('Content-Encoding', 'gzip')
        if revalidate:
            self.send_header('ETag', etag)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header('X-Uncompressed-Content-Length', str(decoded_size))
        self.send_header("Cache-Control", "private, no-cache" if revalidate else "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _error(self, message: str, status: HTTPStatus = HTTPStatus.BAD_REQUEST) -> None:
        self._json({"error": message}, status)

    def _recording(self, identifier: str, *, packed: bool = False) -> None:
        # Recordings are already immutable gzip files. Avoid expanding large
        # takes into Python objects and sending uncompressed JSON over Wi-Fi.
        compressed = any(re.fullmatch(r'gzip(?:\s*;\s*q=(?!0(?:\.0*)?$)[0-9.]+)?', item.strip())
                         for item in self.headers.get('Accept-Encoding', '').split(','))
        content = avp_recordings.download(identifier, compressed=compressed, packed=packed)
        etag = f'W/"{identifier}{"-packed" if packed else ""}"'
        unchanged = self.headers.get('If-None-Match') == etag
        self.send_response(HTTPStatus.NOT_MODIFIED if unchanged else HTTPStatus.OK)
        self.send_header('ETag', etag)
        self.send_header('Cache-Control', 'private, max-age=31536000, immutable')
        self.send_header('Vary', 'Accept-Encoding')
        if not unchanged:
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(content)))
            # Stored takes are bounded below 4 GiB; gzip ISIZE is their exact
            # decoded size. Browser streams are decoded before progress reads.
            decoded_size = int.from_bytes(content[-4:], 'little') if compressed else len(content)
            self.send_header('X-Uncompressed-Content-Length', str(decoded_size))
            self.send_header('X-Content-Type-Options', 'nosniff')
            if compressed:
                self.send_header('Content-Encoding', 'gzip')
        self.end_headers()
        if not unchanged:
            try:
                self.wfile.write(content)
            except (BrokenPipeError, ConnectionResetError):
                pass  # The user may cancel or switch takes during a download.

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        large_upload = self.path in {"/api/designer/import-portrait", "/api/rimworld/import-skin"}
        if length < 0 or length > (avp_recordings.MAX_UPLOAD if self.path == '/api/avp/recordings' else 22_100_000 if large_upload else 1_000_000):
            raise ValueError("Request body is too large")
        raw=self.rfile.read(length)
        encoding=self.headers.get('Content-Encoding','identity')
        if encoding=='gzip' and self.path=='/api/avp/recordings':
            try:
                with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
                    raw=stream.read(avp_recordings.MAX_UPLOAD+1)
            except (EOFError, OSError) as error:
                raise ValueError('Invalid compressed recording upload') from error
            if len(raw)>avp_recordings.MAX_UPLOAD:raise ValueError('Expanded upload is too large')
        elif encoding!='identity':raise ValueError('Unsupported upload encoding')
        return json.loads(raw or b"{}")

    def _asset_file(self, path: Path, query: dict, *, cache: str = 'no-cache') -> None:
        # Called only after the original path/URDF allowlist has been checked.
        if query.get('metadata') == ['1']:
            self._json(asset_identity(path), revalidate=True)
            return
        expected = query.get('sha256', [''])[0]
        if expected:
            if expected != asset_identity(path)['sha256']:
                self._error('Asset changed; refresh its identity', HTTPStatus.CONFLICT)
                return
            cache = 'private, max-age=31536000, immutable'
        self._file(path, cache=cache)

    def _motion_bundle(self, metadata: Path, frames: Path, query: dict) -> None:
        data = motion_bundle_bytes(metadata, frames)
        digest = hashlib.sha256(data).hexdigest()
        if query.get('metadata') == ['1']:
            self._json({'sha256': digest, 'byteLength': len(data)}, revalidate=True)
            return
        expected = query.get('sha256', [''])[0]
        if expected and expected != digest:
            self._error('Motion bundle changed; refresh its identity', HTTPStatus.CONFLICT)
            return
        etag = '"' + digest + '"'
        unchanged = self.headers.get('If-None-Match') == etag
        self.send_response(HTTPStatus.NOT_MODIFIED if unchanged else HTTPStatus.OK)
        self.send_header('ETag', etag)
        self.send_header('Cache-Control', 'private, max-age=31536000, immutable' if expected else 'private, no-cache')
        if not unchanged:
            self.send_header('Content-Type', 'application/octet-stream')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        if not unchanged:
            self.wfile.write(data)

    def _stream_large_file(self, path: Path, stat: os.stat_result, cache: str) -> None:
        # Send headers before reading cloud-backed data, and stop reading when
        # the client disconnects instead of materializing the entire artifact.
        etag = f'W/"{stat.st_mtime_ns:x}-{stat.st_size:x}"'
        unchanged = self.headers.get('If-None-Match') == etag
        self.send_response(HTTPStatus.NOT_MODIFIED if unchanged else HTTPStatus.OK)
        self.send_header('ETag', etag)
        self.send_header('Cache-Control', cache)
        self.send_header('Vary', 'Accept-Encoding')
        if not unchanged:
            self.send_header('Content-Type', mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
            self.send_header('Content-Length', str(stat.st_size))
            self.send_header('Permissions-Policy', 'xr-spatial-tracking=(self)')
            self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        if unchanged:
            return
        try:
            with path.open('rb') as source:
                remaining = stat.st_size
                while remaining:
                    chunk = source.read(min(64 * 1024, remaining))
                    if not chunk:
                        self.close_connection = True
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True
        except OSError as error:
            self.close_connection = True
            self.log_error('Artifact stream failed: %s', error)

    def _file(self, path: Path, *, cache: str = "no-cache") -> None:
        if not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        stat = path.stat()
        if stat.st_size > 16_000_000 and path.suffix.lower() != '.pgm':
            self._stream_large_file(path, stat, cache)
            return
        etag = f'W/"{stat.st_mtime_ns:x}-{stat.st_size:x}"'
        if self.headers.get('If-None-Match') == etag:
            self.send_response(HTTPStatus.NOT_MODIFIED)
            self.send_header('ETag', etag)
            self.send_header('Cache-Control', cache)
            self.send_header('Vary', 'Accept-Encoding')
            self.end_headers()
            return
        accepts_gzip = any(re.fullmatch(r'gzip(?:\s*;\s*q=(?!0(?:\.0*)?$)[0-9.]+)?', item.strip())
                           for item in self.headers.get('Accept-Encoding', '').split(','))
        compress = accepts_gzip and 1024 < stat.st_size < 16_000_000 and path.suffix.lower() in {'.js', '.css', '.html', '.json', '.glb', '.wasm', '.stl', '.urdf', '.svg'}
        content = compressed_file(str(path), stat.st_mtime_ns, stat.st_size) if compress else path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix.lower() == ".mobileconfig":
            content_type = "application/x-apple-aspen-config"
        if path.suffix.lower() == ".pgm":
            try:
                from PIL import Image

                converted = io.BytesIO()
                with Image.open(io.BytesIO(content)) as image:
                    image.save(converted, format="PNG")
                content = converted.getvalue()
                content_type = "image/png"
            except (ImportError, OSError):
                pass
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", cache)
        self.send_header('ETag', etag)
        self.send_header('Vary', 'Accept-Encoding')
        self.send_header('Permissions-Policy', 'xr-spatial-tracking=(self)')
        if compress:
            self.send_header('Content-Encoding', 'gzip')
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        try:
            if parsed.path == '/api/avp/recordings':
                self._json({'recordings': avp_recordings.summaries()})
                return
            if parsed.path.startswith('/api/avp/recordings/'):
                self._recording(parsed.path.rsplit('/', 1)[-1],packed=query.get('packed')==['1'])
                return
            if parsed.path == '/api/connection':
                self._json({'httpsUrl': self.server.lan_https_url,
                            'profileUrl': '/setup/vision-pro.mobileconfig' if self.server.tls_profile else None})
                return
            if parsed.path == '/setup/vision-pro':
                self._file(STATIC_ROOT / 'vision-pro-setup.html')
                return
            if parsed.path == '/setup/vision-pro.mobileconfig':
                if not self.server.tls_profile:
                    self._error('LAN certificate profile is not configured', HTTPStatus.NOT_FOUND)
                    return
                self._file(self.server.tls_profile, cache='no-store')
                return
            if parsed.path == "/api/character/presets":
                self._json(importlib.import_module("algorithms.3d_char_details.preset_store").handle("GET", query=query))
                return
            if parsed.path == "/api/avp/assets":
                try:
                    result = subprocess.run([sys.executable, str(REPO_ROOT / "algorithms/avp_remote/build_web_scene.py"), "--check"], capture_output=True, text=True, timeout=15)
                    self._json(json.loads(result.stdout) if result.returncode == 0 else {'ready': None, 'reason': 'Source check unavailable'})
                except subprocess.TimeoutExpired:
                    self._json({'ready': None, 'reason': 'Source check timed out; loaded models remain usable'})
                return
            if parsed.path == "/api/health":
                self._json({"status": "ok", "service": "geo-web-gui", "sandboxes": len(discover_manifests())})
                return
            if parsed.path == "/api/catalog":
                self._json({"sandboxes": discover_manifests(), "checkedAt": utc_now()})
                return
            if parsed.path == "/api/status":
                cloud = storage.status()
                self._json({"mac": {"online": True}, "tk2": remote_status(), "nextcloud": cloud, "checkedAt": utc_now()})
                return
            if parsed.path in {"/api/nesting/cases", "/api/nesting/geometry"}:
                manifest = json.loads((REPO_ROOT / "algorithms/widget_nesting_2d/gui/manifest.json").read_text())
                if parsed.path.endswith("/cases"):
                    self._json(nesting_cases.catalog(manifest, artifact_candidates), revalidate=True)
                else:
                    path = nesting_cases.geometry(manifest, artifact_candidates,
                        query.get("case", [""])[0], query.get("method", ["input"])[0], query.get("run", [""])[0])
                    if path:
                        self._file(path)
                    else:
                        self._error("Nesting geometry unavailable", HTTPStatus.NOT_FOUND)
                return
            if parsed.path == "/api/nesting/history":
                self._json(nesting_history(include_reports=query.get("include") == ["reports"]))
                return
            if parsed.path == "/api/jobs":
                self._json({"jobs": JOBS.list()})
                return
            if parsed.path == '/api/lineage':
                self._json(lineage_payload(query.get('sandbox', [''])[0], query.get('node', [''])[0]), revalidate=True)
                return
            if parsed.path.startswith("/api/jobs/"):
                self._json(JOBS.get(parsed.path.rsplit("/", 1)[-1]).public())
                return
            if parsed.path.startswith("/api/artifacts/"):
                self._json({"artifacts": artifact_inventory(parsed.path.rsplit("/", 1)[-1])})
                return
            if parsed.path == "/api/artifact":
                relative = query.get("path", [""])[0]
                if relative.startswith('algorithms/widget_nesting_2d/gui/'):
                    manifest = json.loads((REPO_ROOT / 'algorithms/widget_nesting_2d/gui/manifest.json').read_text())
                    if any(a['path'] == relative and a.get('kind') in ('javascript', 'css') for a in manifest['artifacts']):
                        self._file(_safe_under(REPO_ROOT, relative))
                    else:
                        self._error('Nesting UI asset is not declared', HTTPStatus.FORBIDDEN)
                    return
                is_avp = relative.startswith('algorithms/avp_remote/')
                allowed = relative in avp_artifact_paths() if is_avp else (
                    relative in declared_artifact_paths(include_nesting=False) or relative in nesting_workspace_files())
                if not allowed:
                    self._error("Artifact is not declared", HTTPStatus.FORBIDDEN)
                    return
                resolved = resolve_avp_artifact(relative) if is_avp else resolve_artifact(relative)
                if not resolved:
                    self._error("Artifact is not available", HTTPStatus.NOT_FOUND)
                    return
                if 'bundle' in query:
                    if (query['bundle'] != ['motion-v1'] or not relative.startswith('algorithms/urdf_learn_wasd_walk/outputs/')
                            or Path(relative).name != 'motion.json'):
                        raise ValueError('Unsupported motion bundle request')
                    frames_relative = str(Path(relative).with_name('motion.bin.gz'))
                    if frames_relative not in declared_artifact_paths(include_nesting=False):
                        self._error('Motion frames are not declared', HTTPStatus.FORBIDDEN)
                        return
                    frames = resolve_artifact(frames_relative)
                    if not frames:
                        self._error('Motion frames are not available', HTTPStatus.NOT_FOUND)
                        return
                    self._motion_bundle(resolved[1], frames[1], query)
                    return
                self._asset_file(resolved[1], query)
                return
            if parsed.path == "/api/storage":
                self._json({"storage": storage.status(), "audit": storage.audit_tracked_files()})
                return
            if parsed.path == "/api/minecraft/regions":
                self._json(load_minecraft_regions())
                return
            if parsed.path == "/api/designer/asset":
                self._file(designer_asset(query.get("sandbox", [""])[0], query.get("path", [""])[0]))
                return
            if parsed.path == "/api/designer/config":
                sandbox = query.get("sandbox", [""])[0]
                design_id = query.get("design", [""])[0]
                config, _ = _designer_config(sandbox, design_id)
                selected = str(config.get("id", design_id or "default"))
                self._json({"design": load_ship_design(sandbox, design_id), "designId": selected, "designs": designer_catalog(sandbox), "sandbox": sandbox})
                return
            if parsed.path == "/api/designer/model":
                sandbox = query.get("sandbox", [""])[0]
                design_id = query.get("design", [""])[0]
                model = _designer_model(sandbox, design_id)
                if not model.is_file():
                    self._error("Original Stellaris model is not hydrated yet", HTTPStatus.NOT_FOUND)
                    return
                self._file(model, cache="no-cache")
                return
            if parsed.path == "/api/rimworld/workspace":
                self._json(rimworld_prepare_workspace(query.get("sandbox", [""])[0]))
                return
            if parsed.path == "/api/rimworld/asset":
                self._file(rimworld_prepare_asset(query.get("sandbox", [""])[0], query.get("path", [""])[0]), cache="public, max-age=60")
                return
            if parsed.path == "/api/robot/catalog":
                self._json({"robots": robot_candidates()})
                return
            if parsed.path == "/api/robot/urdf":
                relative = query.get("path", [""])[0]
                if not _allowed_robot_path(relative):
                    self._error("URDF is not declared", HTTPStatus.FORBIDDEN)
                    return
                resolved = resolve_artifact(relative)
                if not resolved:
                    self._error("URDF is not available", HTTPStatus.NOT_FOUND)
                    return
                text = resolved[1].read_text(encoding="utf-8")
                self._json({"urdf": text, "path": relative, "joints": _robot_joint_info(text),
                            "assetIdentities": robot_asset_identities(relative, text)}, revalidate=True)
                return
            if parsed.path == "/api/robot/asset":
                urdf = query.get("urdf", [""])[0]
                uri = query.get("uri", [""])[0]
                if not _allowed_robot_path(urdf):
                    self._error("URDF is not declared", HTTPStatus.FORBIDDEN)
                    return
                asset = _resolve_robot_asset(urdf, uri)
                if not asset:
                    self._error("Robot asset is not available", HTTPStatus.NOT_FOUND)
                    return
                self._asset_file(asset, query, cache="public, max-age=300")
                return
            if parsed.path == "/api/mesh/catalog":
                sandbox = query.get("sandbox", [""])[0]
                self._json(_mesh_catalog(sandbox))
                return
            if parsed.path == "/api/mesh/urdf":
                sandbox = query.get("sandbox", [""])[0]
                part = query.get("part", [""])[0]
                variant = query.get("variant", [""])[0]
                self._json(_mesh_part_urdf(sandbox, part, variant))
                return
            if parsed.path == "/api/mesh/asset":
                sandbox = query.get("sandbox", [""])[0]
                part = query.get("part", [""])[0]
                variant = query.get("variant", [""])[0]
                relative, _ = _mesh_asset_relative(sandbox, part, variant)
                resolved = resolve_artifact(relative)
                if not resolved:
                    self._error("Mesh asset is not available", HTTPStatus.NOT_FOUND)
                    return
                self._asset_file(resolved[1], query, cache="public, max-age=60")
                return
            if parsed.path in {"/", "/index.html"}:
                self._file(STATIC_ROOT / "index.html")
                return
            relative = parsed.path.lstrip("/")
            static = _safe_under(STATIC_ROOT, relative)
            self._file(static, cache="public, max-age=60")
        except (BrokenPipeError, ConnectionResetError):
            return
        except KeyError:
            self._error("Not found", HTTPStatus.NOT_FOUND)
        except (ValueError, OSError, ET.ParseError) as error:
            self._error(str(error))

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        try:
            origin = self.headers.get('Origin')
            if origin and urlparse(origin).netloc != self.headers.get('Host', ''):
                raise ValueError('Same-origin requests required')
            body = self._body()
            if parsed.path == '/api/avp/recordings':
                if self.headers.get_content_type() != 'application/json':
                    raise ValueError('Recording uploads require application/json')
                self._json(avp_recordings.save(body))
                return
            if parsed.path == "/api/avp/pose":
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Pose requests require application/json")
                origin = self.headers.get("Origin")
                if origin and urlparse(origin).netloc != self.headers.get("Host", ""):
                    raise ValueError("Pose requests require the same origin")
                self._json(avp_pose(body))
                return
            if parsed.path == "/api/character/presets":
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Preset requests require application/json")
                origin = self.headers.get("Origin")
                if origin and urlparse(origin).netloc != self.headers.get("Host", ""):
                    raise ValueError("Preset writes require the local editor origin")
                self._json(importlib.import_module("algorithms.3d_char_details.preset_store").handle("POST", body=body))
                return
            if parsed.path == "/api/jobs":
                job = JOBS.start_example(
                    str(body.get("sandbox", "")), str(body.get("example", "")),
                    body.get("target"), body.get("parameters", {}),
                )
                self._json(job, HTTPStatus.ACCEPTED)
                return
            if parsed.path.endswith("/cancel") and parsed.path.startswith("/api/jobs/"):
                job_id = parsed.path.split("/")[-2]
                self._json(JOBS.cancel(job_id))
                return
            if parsed.path.startswith("/api/storage/"):
                action = parsed.path.rsplit("/", 1)[-1]
                self._json(JOBS.start_storage(action), HTTPStatus.ACCEPTED)
                return
            if parsed.path in {"/api/minecraft/regions", "/api/minecraft/regions/delete"}:
                if self.headers.get_content_type() != "application/json":
                    raise ValueError("Minecraft region requests require application/json")
                origin = self.headers.get("Origin")
                if origin and urlparse(origin).netloc != self.headers.get("Host", ""):
                    raise ValueError("Minecraft region writes require the local map origin")
                if parsed.path.endswith("/delete"):
                    self._json(delete_minecraft_region(str(body.get("id", ""))))
                else:
                    self._json(save_minecraft_region(body), HTTPStatus.CREATED)
                return
            if parsed.path == "/api/designer/import-portrait":
                self._json(import_designer_portrait(str(body.get("sandbox", "")), str(body.get("name", "")), str(body.get("data", ""))))
                return
            if parsed.path == "/api/designer/config":
                sandbox = str(body.get("sandbox", ""))
                result = save_ship_design(
                    sandbox, body.get("design"), design_id=str(body.get("designId", "")),
                    sync_tk2=body.get("syncTk2") is True,
                )
                self._json(result)
                return
            if parsed.path == "/api/rimworld/workspace":
                self._json(save_rimworld_prepare_workspace(str(body.get("sandbox", "")), body.get("workspace")))
                return
            if parsed.path == "/api/rimworld/import-skin":
                self._json(import_rimworld_skin(str(body.get("sandbox", "")), str(body.get("name", "")), str(body.get("data", ""))))
                return
            self._error("Not found", HTTPStatus.NOT_FOUND)
        except (BrokenPipeError, ConnectionResetError):
            return
        except KeyError:
            self._error("Not found", HTTPStatus.NOT_FOUND)
        except (ValueError, json.JSONDecodeError, OSError) as error:
            self._error(str(error))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Geo Library web GUI (localhost by default)")
    parser.add_argument("--host", default=HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument('--https-port', type=int, default=8443)
    parser.add_argument('--tls-cert', type=Path)
    parser.add_argument('--tls-key', type=Path)
    parser.add_argument('--tls-profile', type=Path)
    parser.add_argument('--https-url')
    args = parser.parse_args(argv)
    try:
        host = gui_bind_host(args.host)
    except ValueError as error:
        parser.error(str(error))
    if bool(args.tls_cert) != bool(args.tls_key):
        parser.error('--tls-cert and --tls-key must be supplied together')
    if args.tls_profile and not args.tls_cert:
        parser.error('--tls-profile requires --tls-cert and --tls-key')
    context = None
    if args.tls_cert:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(args.tls_cert, args.tls_key)
    server = GeoGuiServer((host, args.port), Handler)
    https_server = None
    if context:
        try:
            https_server = GeoGuiServer((host, args.https_port), Handler)
            https_server.socket = context.wrap_socket(https_server.socket, server_side=True)
            secure_url = args.https_url or f'https://{host}:{args.https_port}'
            for listener in (server, https_server):
                listener.lan_https_url = secure_url.rstrip('/')
                listener.tls_profile = args.tls_profile
            threading.Thread(target=https_server.serve_forever, daemon=True).start()
            print(f'Geo LAN HTTPS: {secure_url}', flush=True)
        except Exception:
            if https_server:
                https_server.server_close()
            server.server_close()
            raise
    url = f"http://{'127.0.0.1' if host == '0.0.0.0' else host}:{args.port}/"
    print(f"Geo Web GUI: {url}", flush=True)
    if not args.no_browser:
        threading.Timer(0.35, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever(poll_interval=0.3)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        if https_server:
            https_server.shutdown()
            https_server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
