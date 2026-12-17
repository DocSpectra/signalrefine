"""Host-side GitHub acquisition (standard library only): the only stage with a network.

The host fetches exactly the descriptors a capsule-written
``fetch_plan.round-N.json`` names, into an append-only observation cache
(``cache/<key>/<observed_at, filesystem-safe>/``: ``descriptor.json``, ``response.json``,
``body.sha256``; a refreshed response is a new observation directory). The
token comes from ``GITHUB_TOKEN`` and is never written anywhere. Rate-limit
headers and GraphQL ``rateLimit`` are recorded per call; the client backs off
to the reset time and checkpoints. ``errors`` with partial ``data`` is a
recorded ``partial`` observation, never a success. Pagination follows the
``link`` header; every page is its own observation and the base descriptor's
observation carries ``pages.json`` listing them. This module imports only the
standard library and ``dataset_maker._io``/``config`` (S053 host/capsule split).
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from docspectra_capstone.dataset_maker._io import (
    DatasetMakerError, append_jsonl, canonical_json_bytes, read_json, sha256_bytes, sha256_json, utc_now,
    write_bytes_atomic, write_json,
)
from docspectra_capstone.dataset_maker.config import load_pilot, owner_and_name

API_ROOT = "https://api.github.com"
GRAPHQL_URL = "https://api.github.com/graphql"
OLLAMA_SHOW = "http://127.0.0.1:11434/api/show"
KEPT_HEADERS = ("etag", "x-ratelimit-remaining", "x-ratelimit-reset", "x-ratelimit-used", "link", "content-type")
PER_PAGE = 100
MAX_PAGES = 50
RETRIES = 3
Transport = Callable[[str, str, dict[str, str], bytes | None], tuple[int, dict[str, str], bytes]]


def descriptor_key(descriptor: dict[str, Any]) -> str:
    return sha256_json(descriptor)[:24]


def rest_descriptor(path: str, *, paginate: bool = False, query: dict[str, Any] | None = None,
                    accept: str | None = None) -> dict[str, Any]:
    descriptor: dict[str, Any] = {"kind": "rest", "method": "GET", "path": path.lstrip("/")}
    if query:
        descriptor["query"] = {k: query[k] for k in sorted(query)}
    if paginate:
        descriptor["paginate"] = True
    if accept:
        descriptor["accept"] = accept
    return descriptor


def graphql_descriptor(document: str, variables: dict[str, Any]) -> dict[str, Any]:
    return {"kind": "graphql", "method": "POST", "path": "graphql", "document": document,
            "variables": {k: variables[k] for k in sorted(variables)}}


class Cache:
    """The observation cache under ``<run>/cache``."""

    def __init__(self, run_root: Path) -> None:
        self.root = Path(run_root) / "cache"

    def observations(self, key: str) -> list[Path]:
        base = self.root / key
        if not base.is_dir():
            return []
        # an observation is complete only with its response.json (a killed process leaves the directory alone)
        return sorted(p for p in base.iterdir() if p.is_dir() and (p / "response.json").is_file())

    def latest(self, key: str) -> Path | None:
        found = self.observations(key)
        return found[-1] if found else None

    def record(self, descriptor: dict[str, Any], status: int | str, headers: dict[str, str], body: Any,
               observed_at: str, *, extra: dict[str, Any] | None = None) -> Path:
        key = descriptor_key(descriptor)
        stamp = observed_at.replace("-", "").replace(":", "")  # filesystem-safe (no ':' on Windows); sorts chronologically
        directory = self.root / key / stamp
        suffix = 0
        while directory.exists():
            suffix += 1
            directory = self.root / key / f"{stamp}.{suffix}"
        directory.mkdir(parents=True)
        body_bytes = canonical_json_bytes(body) if not isinstance(body, (bytes, str)) else (
            body if isinstance(body, bytes) else body.encode("utf-8"))
        response = {"status": status, "headers": {k: headers[k] for k in sorted(headers) if k in KEPT_HEADERS},
                    "body": body, "observed_at": observed_at}
        if extra:
            response.update(extra)
        write_json(directory / "descriptor.json", descriptor)
        write_json(directory / "response.json", response)
        write_bytes_atomic(directory / "body.sha256", (sha256_bytes(body_bytes) + "\n").encode("ascii"))
        return directory

    def load(self, key: str) -> dict[str, Any] | None:
        latest = self.latest(key)
        if latest is None:
            return None
        return read_json(latest / "response.json")

    def load_pages(self, descriptor: dict[str, Any]) -> list[Any] | None:
        """Concatenate the pages of a paginated descriptor (each page its own observation)."""
        latest = self.latest(descriptor_key(descriptor))
        if latest is None:
            return None
        pages_file = latest / "pages.json"
        if not pages_file.is_file():
            response = read_json(latest / "response.json")
            return response["body"] if response.get("status") == 200 else None
        items: list[Any] = []
        for page_key in read_json(pages_file)["pages"]:
            response = self.load(page_key)
            if response is None or response.get("status") != 200:
                return None
            items.extend(response["body"])
        return items


def _parse_link(header: str | None) -> str | None:
    if not header:
        return None
    for part in header.split(","):
        match = re.match(r'\s*<([^>]+)>;\s*rel="next"', part)
        if match:
            return match.group(1)
    return None


def urllib_transport(token: str | None, api_version: str) -> Transport:
    """One keep-alive HTTPS connection per host (a fresh TLS handshake per call halves the throughput)."""
    import http.client
    connections: dict[str, http.client.HTTPSConnection] = {}

    def connection(host: str) -> http.client.HTTPSConnection:
        if host not in connections:
            connections[host] = http.client.HTTPSConnection(host, timeout=60)
        return connections[host]

    def transport(method: str, url: str, headers: dict[str, str], body: bytes | None) -> tuple[int, dict[str, str], bytes]:
        parts = urllib.parse.urlsplit(url)
        request_headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": api_version,
                           "User-Agent": "docspectra-dataset-maker", **headers}
        if token and url.startswith(API_ROOT):
            request_headers["Authorization"] = f"Bearer {token}"
        path = parts.path + (f"?{parts.query}" if parts.query else "")
        for attempt in (1, 2):
            conn = connection(parts.netloc)
            try:
                conn.request(method, path, body=body, headers=request_headers)
                response = conn.getresponse()
                data = response.read()
                return response.status, {k.lower(): v for k, v in response.getheaders()}, data
            except (http.client.HTTPException, OSError):
                conn.close()
                connections.pop(parts.netloc, None)
                if attempt == 2:
                    raise
        raise RuntimeError("unreachable")
    return transport


class Acquirer:
    def __init__(self, run_root: Path, *, transport: Transport, clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep, log: Callable[[str], None] | None = None) -> None:
        self.run_root = Path(run_root)
        self.cache = Cache(self.run_root)
        self.transport = transport
        self.clock = clock
        self.sleep = sleep
        self.log_path = self.run_root / "acquire.log"
        self._log = log
        self.calls = 0
        self.bytes = 0
        self.waits = 0.0

    def log(self, **fields: Any) -> None:
        line = {"at": utc_now(), **fields}
        append_jsonl(self.log_path, line)
        if self._log:
            self._log(json.dumps(line, ensure_ascii=False))

    def _request(self, descriptor: dict[str, Any], url: str, body: bytes | None) -> tuple[int, dict[str, str], Any]:
        headers = {"Accept": descriptor["accept"]} if descriptor.get("accept") else {}
        if descriptor["kind"] == "graphql":
            headers["Content-Type"] = "application/json"
        attempt = 0
        while True:
            attempt += 1
            status, response_headers, raw = self.transport(descriptor["method"], url, headers, body)
            self.calls += 1
            self.bytes += len(raw)
            remaining = response_headers.get("x-ratelimit-remaining")
            reset = response_headers.get("x-ratelimit-reset")
            self.log(key=descriptor_key(descriptor), status=status, remaining=remaining, attempt=attempt)
            if status in (403, 429) and remaining == "0" and reset:
                wait = max(0.0, float(reset) - self.clock()) + 1.0
                self.log(key=descriptor_key(descriptor), wait_seconds=wait, reason="rate_limit")
                self.waits += wait
                self.sleep(wait)
                continue
            if status >= 500 and attempt < RETRIES:
                self.sleep(2.0 * attempt)
                continue
            try:
                parsed: Any = json.loads(raw.decode("utf-8")) if raw else None
            except ValueError:
                parsed = raw.decode("utf-8", errors="replace")
            return status, response_headers, parsed

    def fetch(self, descriptor: dict[str, Any]) -> Path:
        """Fetch one descriptor (all its pages) into the cache; returns the base observation directory."""
        if descriptor["kind"] == "graphql":
            body = canonical_json_bytes({"query": descriptor["document"], "variables": descriptor["variables"]})
            status, headers, parsed = self._request(descriptor, GRAPHQL_URL, body)
            extra: dict[str, Any] = {}
            if status == 200 and isinstance(parsed, dict) and parsed.get("errors"):
                extra["partial"] = True
                status_label: int | str = "partial"
            else:
                status_label = status
            if isinstance(parsed, dict) and isinstance(parsed.get("data"), dict) and "rateLimit" in parsed["data"]:
                extra["graphql_rate_limit"] = parsed["data"]["rateLimit"]
            return self.cache.record(descriptor, status_label, headers, parsed, utc_now(), extra=extra)
        query = dict(descriptor.get("query") or {})
        if descriptor.get("paginate"):
            query.setdefault("per_page", PER_PAGE)
            query["page"] = 1
        url = f"{API_ROOT}/{descriptor['path']}" + (f"?{urllib.parse.urlencode(query)}" if query else "")
        status, headers, parsed = self._request(descriptor, url, None)
        if not descriptor.get("paginate"):
            return self.cache.record(descriptor, status, headers, parsed, utc_now())
        page_keys: list[str] = []
        page = 1
        while True:
            page_descriptor = {**descriptor, "page": page}
            page_descriptor.pop("paginate", None)
            self.cache.record(page_descriptor, status, headers, parsed, utc_now())
            page_keys.append(descriptor_key(page_descriptor))
            next_url = _parse_link(headers.get("link")) if status == 200 else None
            if next_url is None or page >= MAX_PAGES:
                break
            page += 1
            status, headers, parsed = self._request(descriptor, next_url, None)
        base = self.cache.record(descriptor, status, headers, {"pages": len(page_keys)}, utc_now(),
                                 extra={"paginated": True})
        write_json(base / "pages.json", {"pages": page_keys, "complete": next_url is None})
        return base

    def acquire_round(self, round_number: int, *, resume: bool = True) -> dict[str, Any]:
        plan_path = self.run_root / f"fetch_plan.round-{round_number}.json"
        if not plan_path.is_file():
            raise DatasetMakerError(f"fetch-plan-missing:{plan_path.name}")
        plan = read_json(plan_path)
        if plan.get("round") != round_number:
            raise DatasetMakerError("fetch-plan-round-mismatch")
        observed = partial = unavailable = skipped = 0
        for descriptor in plan["descriptors"]:
            key = descriptor_key(descriptor)
            if resume and self.cache.latest(key) is not None:
                skipped += 1
                continue
            directory = self.fetch(descriptor)
            response = read_json(directory / "response.json")
            if response["status"] == "partial":
                partial += 1
            elif response["status"] == 200:
                observed += 1
            else:
                unavailable += 1
        summary = {"schema_version": "docspectra.dataset_maker_acquisition.v1", "round": round_number,
                   "descriptors": len(plan["descriptors"]), "observed": observed + skipped, "fetched_now": observed,
                   "skipped_present": skipped, "partial": partial, "unavailable": unavailable,
                   "calls": self.calls, "bytes": self.bytes, "waits_seconds": round(self.waits, 3),
                   "completed_at": utc_now(), "plan_sha256": sha256_json(plan["descriptors"])}
        write_json(self.run_root / f"acquisition_complete.round-{round_number}.json", summary)
        return summary


def preflight_fetch(run_root: Path, *, transport: Transport | None = None,
                    ollama_show: Callable[[str], dict[str, Any] | None] | None = None) -> dict[str, Any]:
    """Host preflight: API version, repository visibility/license/default branch, Discussions, assist models."""
    pilot = load_pilot(run_root)
    owner, name = owner_and_name(pilot)
    token = os.environ.get("GITHUB_TOKEN")
    acquirer = Acquirer(run_root, transport=transport or urllib_transport(token, pilot["api_version"]))
    repo = rest_descriptor(f"repos/{owner}/{name}")
    acquirer.fetch(repo)
    discussions = graphql_descriptor(
        "query($owner:String!,$name:String!){repository(owner:$owner,name:$name){hasDiscussionsEnabled isPrivate}"
        " rateLimit{cost remaining resetAt}}", {"owner": owner, "name": name})
    acquirer.fetch(discussions)
    rate = rest_descriptor("rate_limit")
    acquirer.fetch(rate)
    repo_response = acquirer.cache.load(descriptor_key(repo)) or {}
    disc_response = acquirer.cache.load(descriptor_key(discussions)) or {}
    body = repo_response.get("body") if isinstance(repo_response.get("body"), dict) else {}
    disc_data = ((disc_response.get("body") or {}).get("data") or {}).get("repository") or {}
    models = []
    for tag in pilot["assist_models"]:
        shown = None
        try:
            shown = (ollama_show or _ollama_show)(tag)
        except Exception:  # noqa: BLE001 - recorded as unavailable, never blocks
            shown = None
        models.append({"tag": tag, "status": "available" if shown else "unavailable",
                       "digest": (shown or {}).get("digest"), "details": (shown or {}).get("details")})
    preflight = {
        "schema_version": "docspectra.dataset_maker_preflight_fetch.v1",
        "observed_at": utc_now(), "api_version": pilot["api_version"], "authenticated": token is not None,
        "repository": {"full_name": body.get("full_name"), "private": body.get("private"),
                       "default_branch": body.get("default_branch"),
                       "license": (body.get("license") or {}).get("spdx_id"), "status": repo_response.get("status")},
        "discussions": {"enabled": disc_data.get("hasDiscussionsEnabled"), "status": disc_response.get("status")},
        "assist_models": models,
    }
    write_json(Path(run_root) / "preflight_fetch.json", preflight)
    return preflight


def _ollama_show(tag: str) -> dict[str, Any] | None:
    request = urllib.request.Request(OLLAMA_SHOW, data=canonical_json_bytes({"name": tag}), method="POST",
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    digest = None
    tags = urllib.request.Request("http://127.0.0.1:11434/api/tags")
    with urllib.request.urlopen(tags, timeout=30) as response:
        for model in json.loads(response.read().decode("utf-8")).get("models", []):
            if model.get("name") == tag:
                digest = model.get("digest")
    return {"digest": digest, "details": payload.get("details")}


def _progress_printer(every: int = 100) -> Callable[[str], None]:
    state = {"calls": 0}

    def printer(line: str) -> None:
        if '"status"' not in line:
            return
        state["calls"] += 1
        if state["calls"] % every == 0:
            print(json.dumps({"progress_calls": state["calls"], "at": utc_now()}), flush=True)
    return printer


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog="dataset-maker-acquire")
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--stage", required=True, choices=("preflight-fetch", "acquire"))
    parser.add_argument("--round", type=int, default=None)
    parser.add_argument("--no-resume", action="store_true")
    arguments = parser.parse_args(argv)
    try:
        if arguments.stage == "preflight-fetch":
            result = preflight_fetch(arguments.run)
        else:
            if arguments.round is None:
                raise DatasetMakerError("acquire-round-required")
            pilot = load_pilot(arguments.run)
            # progress on stdout only: PowerShell 5.1 turns native stderr into terminating errors (host quirk)
            acquirer = Acquirer(arguments.run, transport=urllib_transport(os.environ.get("GITHUB_TOKEN"),
                                                                            pilot["api_version"]),
                                log=_progress_printer())
            result = acquirer.acquire_round(arguments.round, resume=not arguments.no_resume)
    except DatasetMakerError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(json.dumps({k: v for k, v in result.items() if k != "assist_models"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
