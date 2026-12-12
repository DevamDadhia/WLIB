"""
WLIB — Web Server & API for the AI Blog Writing Studio
Serves the frontend UI, manages the article library in output/,
and streams LangGraph blog generation events over SSE.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse
import uuid
import webbrowser

import blog_writer

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = BASE_DIR / "frontend"
OUTPUT_DIR = (BASE_DIR / blog_writer.OUTPUT_DIR).resolve() if not blog_writer.OUTPUT_DIR.is_absolute() else blog_writer.OUTPUT_DIR

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# JOB TRACKING (IN-MEMORY + THREAD-SAFE SSE)
# ============================================================

JOBS: dict[str, dict[str, Any]] = {}
JOBS_LOCK = threading.Lock()


def create_job(params: dict[str, Any]) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:12]
    job = {
        "id": job_id,
        "status": "queued",
        "params": params,
        "events": [],
        "result": None,
        "error": None,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "condition": threading.Condition(),
    }
    with JOBS_LOCK:
        JOBS[job_id] = job
    return job


def push_job_event(job: dict[str, Any], event_type: str, payload: dict[str, Any]):
    event = {
        "type": event_type,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "data": payload,
    }
    cond: threading.Condition = job["condition"]
    with cond:
        job["events"].append(event)
        if event_type == "started":
            job["status"] = "running"
        elif event_type == "completed":
            job["status"] = "completed"
            job["result"] = payload
        elif event_type == "error":
            job["status"] = "failed"
            job["error"] = payload.get("message", "Unknown error")
        cond.notify_all()


def run_generation_job(job: dict[str, Any]):
    params = job["params"]
    try:
        blog_writer.run_with_events(
            params["topic"],
            research_mode=params.get("research_mode", "auto"),
            enable_images=params.get("enable_images"),
            max_images=params.get("max_images"),
            tone=params.get("tone", ""),
            audience=params.get("audience", ""),
            on_event=lambda ev_type, payload: push_job_event(job, ev_type, payload),
        )
    except Exception as exc:
        push_job_event(job, "error", {"message": str(exc)})


# ============================================================
# ARTICLE LIBRARY HELPERS
# ============================================================

TIMESTAMP_SUFFIX_RE = re.compile(r"_(\d{8})_(\d{6})$")
H1_RE = re.compile(r"(?m)^#\s+(.+?)\s*$")
HEADING_RE = re.compile(r"(?m)^(#{2,3})\s+(.+?)\s*$")
IMAGE_MD_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
CREDIT_RE = re.compile(
    r"\*Photo by \[([^\]]+)\]\(([^)]+)\) on \[Unsplash\]\(([^)]+)\)\.\*"
)


def _strip_markdown(text: str) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[`*_>#~|]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _extract_excerpt(markdown_text: str) -> str:
    for block in markdown_text.splitlines():
        line = block.strip()
        if not line:
            continue
        if line.startswith("#") or line.startswith("![") or line.startswith("---"):
            continue
        if line.startswith("*Photo by ") or line.startswith("|"):
            continue
        cleaned = _strip_markdown(line)
        if len(cleaned) >= 24:
            return cleaned[:155].rstrip() + ("..." if len(cleaned) > 155 else "")
    return ""


def _parse_created_at(stem: str, fallback_path: Path, meta: dict[str, Any] | None) -> str:
    if meta and meta.get("created_at"):
        return str(meta["created_at"])
    match = TIMESTAMP_SUFFIX_RE.search(stem)
    if match:
        try:
            dt = datetime.strptime(f"{match.group(1)}_{match.group(2)}", "%Y%m%d_%H%M%S")
            return dt.isoformat(timespec="seconds")
        except ValueError:
            pass
    mtime = datetime.fromtimestamp(fallback_path.stat().st_mtime)
    return mtime.isoformat(timespec="seconds")


def _extract_topic_from_id(article_id: str) -> str:
    cleaned = TIMESTAMP_SUFFIX_RE.sub("", article_id)
    return cleaned.replace("_", " ").strip() or article_id


def _resolve_article_paths(article_id: str) -> tuple[Path, Path | None, Path | None, bool] | None:
    """Return (md_path, html_path, meta_path, is_dir_article) or None if invalid."""
    if not article_id or "/" in article_id or "\\" in article_id or ".." in article_id:
        return None

    folder = (OUTPUT_DIR / article_id).resolve()
    if folder.parent == OUTPUT_DIR and folder.is_dir():
        md_path = folder / "blog.md"
        if md_path.is_file():
            html_path = folder / "blog.html"
            meta_path = folder / "metadata.json"
            return (
                md_path,
                html_path if html_path.is_file() else None,
                meta_path if meta_path.is_file() else None,
                True,
            )

    file_candidate = (OUTPUT_DIR / f"{article_id}.md").resolve()
    if file_candidate.parent == OUTPUT_DIR and file_candidate.is_file():
        return (file_candidate, None, None, False)

    return None


def _build_article_summary(article_id: str) -> dict[str, Any] | None:
    resolved = _resolve_article_paths(article_id)
    if not resolved:
        return None

    md_path, html_path, meta_path, is_dir = resolved
    markdown_text = md_path.read_text(encoding="utf-8")

    meta: dict[str, Any] | None = None
    if meta_path:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = None

    h1_match = H1_RE.search(markdown_text)
    title = (
        (meta.get("blog_title") if meta else None)
        or (h1_match.group(1).strip() if h1_match else None)
        or _extract_topic_from_id(article_id)
    )
    topic = (meta.get("topic") if meta else None) or _extract_topic_from_id(article_id)
    created_at = _parse_created_at(article_id, md_path, meta)
    word_count = len(markdown_text.split())
    reading_minutes = max(1, round(word_count / 220))

    if meta and isinstance(meta.get("retrieved_images"), list):
        image_count = len(meta["retrieved_images"])
    else:
        image_count = len(IMAGE_MD_RE.findall(markdown_text))

    return {
        "id": article_id,
        "title": title,
        "topic": topic,
        "created_at": created_at,
        "word_count": word_count,
        "reading_minutes": reading_minutes,
        "image_count": image_count,
        "has_html": html_path is not None,
        "has_metadata": meta is not None,
        "is_dir": is_dir,
        "excerpt": _extract_excerpt(markdown_text),
    }


def list_articles() -> list[dict[str, Any]]:
    if not OUTPUT_DIR.exists():
        return []

    items: list[dict[str, Any]] = []
    for entry in OUTPUT_DIR.iterdir():
        if entry.is_dir() and (entry / "blog.md").is_file():
            summary = _build_article_summary(entry.name)
            if summary:
                items.append(summary)
        elif entry.is_file() and entry.suffix.lower() == ".md":
            summary = _build_article_summary(entry.stem)
            if summary:
                items.append(summary)

    items.sort(key=lambda item: item["created_at"], reverse=True)
    return items


def _synthesize_metadata(markdown_text: str, summary: dict[str, Any]) -> dict[str, Any]:
    headings = [
        {
            "id": index,
            "title": match.group(2).strip(),
            "level": len(match.group(1)),
        }
        for index, match in enumerate(HEADING_RE.finditer(markdown_text), 1)
    ]

    images = []
    credits = CREDIT_RE.findall(markdown_text)
    raw_imgs = IMAGE_MD_RE.findall(markdown_text)
    for idx, (alt, url) in enumerate(raw_imgs):
        credit = credits[idx] if idx < len(credits) else None
        images.append({
            "query": alt or "Article photograph",
            "image_url": url,
            "photographer": credit[0] if credit else "Unsplash",
            "photographer_url": credit[1] if credit else "",
            "photo_page": credit[2] if credit else url,
        })

    return {
        "id": summary["id"],
        "topic": summary["topic"],
        "blog_title": summary["title"],
        "audience": "Technical readers",
        "tone": "Editorial",
        "routing": {"mode": "archived", "needs_research": False, "queries": []},
        "plan": {"tasks": headings},
        "evidence": [],
        "retrieved_images": images,
        "synthetic": True,
    }


def get_article_detail(article_id: str) -> dict[str, Any] | None:
    resolved = _resolve_article_paths(article_id)
    summary = _build_article_summary(article_id)
    if not resolved or not summary:
        return None

    md_path, html_path, meta_path, _ = resolved
    markdown_text = md_path.read_text(encoding="utf-8")
    html_body = blog_writer.render_markdown_body(markdown_text)

    if meta_path:
        try:
            metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            metadata = _synthesize_metadata(markdown_text, summary)
    else:
        metadata = _synthesize_metadata(markdown_text, summary)

    return {
        **summary,
        "markdown": markdown_text,
        "html_body": html_body,
        "metadata": metadata,
    }


def update_article_markdown(article_id: str, new_markdown: str) -> dict[str, Any] | None:
    resolved = _resolve_article_paths(article_id)
    if not resolved:
        return None

    md_path, html_path, meta_path, is_dir = resolved
    md_path.write_text(new_markdown, encoding="utf-8")

    target_html = html_path or (md_path.with_name("blog.html") if is_dir else md_path.with_suffix(".html"))
    blog_writer.convert_markdown_to_html(md_path, target_html)

    if meta_path:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            h1_match = H1_RE.search(new_markdown)
            if h1_match:
                meta["blog_title"] = h1_match.group(1).strip()
            meta["word_count"] = len(new_markdown.split())
            meta_path.write_text(
                json.dumps(meta, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            pass

    return get_article_detail(article_id)


def delete_article(article_id: str) -> bool:
    resolved = _resolve_article_paths(article_id)
    if not resolved:
        return False

    md_path, _, _, is_dir = resolved
    if is_dir:
        shutil.rmtree(md_path.parent)
    else:
        md_path.unlink(missing_ok=True)
    return True


# ============================================================
# HTTP HANDLER
# ============================================================

class WLIBRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Keep console output concise.
        pass

    def _send_json(self, status: int, payload: Any):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(
        self,
        status: int,
        data: bytes,
        content_type: str,
        extra_headers: dict[str, str] | None = None,
    ):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _serve_static(self, rel_path: str):
        clean_rel = rel_path.lstrip("/") or "index.html"
        target = (FRONTEND_DIR / clean_rel).resolve()
        if FRONTEND_DIR.resolve() not in target.parents and target != FRONTEND_DIR.resolve():
            self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})
            return
        if not target.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "File not found"})
            return

        mime, _ = mimetypes.guess_type(str(target))
        content_type = mime or "application/octet-stream"
        if content_type.startswith("text/") or content_type in {
            "application/javascript",
            "application/json",
            "image/svg+xml",
        }:
            content_type = f"{content_type}; charset=utf-8"

        self._send_bytes(
            HTTPStatus.OK,
            target.read_bytes(),
            content_type,
            {"Cache-Control": "no-cache"},
        )

    def _stream_job_events(self, job_id: str):
        with JOBS_LOCK:
            job = JOBS.get(job_id)

        if not job:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Job not found"})
            return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        sent_index = 0
        cond: threading.Condition = job["condition"]

        try:
            while True:
                with cond:
                    while sent_index >= len(job["events"]) and job["status"] in {"queued", "running"}:
                        notified = cond.wait(timeout=15.0)
                        if not notified:
                            break
                    pending = job["events"][sent_index:]
                    status = job["status"]

                if not pending and status in {"queued", "running"}:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                    continue

                for ev in pending:
                    chunk = (
                        f"event: {ev['type']}\n"
                        f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
                    ).encode("utf-8")
                    self.wfile.write(chunk)
                    sent_index += 1

                self.wfile.flush()

                if status in {"completed", "failed"} and sent_index >= len(job["events"]):
                    break
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            self._serve_static("index.html")
            return

        if path.startswith("/static/"):
            self._serve_static(path[len("/static/"):])
            return

        if path == "/api/config":
            self._send_json(HTTPStatus.OK, {
                "app_name": "WLIB",
                "model": blog_writer.GROQ_MODEL,
                "tavily_available": bool(blog_writer.TAVILY_API_KEY),
                "unsplash_available": bool(blog_writer.UNSPLASH_ACCESS_KEY),
                "default_enable_images": blog_writer.ENABLE_IMAGES,
                "default_max_images": blog_writer.MAX_IMAGES,
            })
            return

        if path == "/api/articles":
            self._send_json(HTTPStatus.OK, {"articles": list_articles()})
            return

        download_match = re.fullmatch(r"/api/articles/([^/]+)/download/(md|html)", path)
        if download_match:
            article_id = unquote(download_match.group(1))
            fmt = download_match.group(2)
            resolved = _resolve_article_paths(article_id)
            if not resolved:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Article not found"})
                return

            md_path, html_path, _, _ = resolved
            inline = query.get("view", ["0"])[0] == "1"

            if fmt == "md":
                data = md_path.read_bytes()
                ctype = "text/markdown; charset=utf-8"
                filename = f"{article_id}.md"
            else:
                if html_path is None:
                    html_path = md_path.with_name("blog.html") if md_path.name == "blog.md" else md_path.with_suffix(".html")
                    blog_writer.convert_markdown_to_html(md_path, html_path)
                data = html_path.read_bytes()
                ctype = "text/html; charset=utf-8"
                filename = f"{article_id}.html"

            disposition = "inline" if inline else f'attachment; filename="{filename}"'
            self._send_bytes(
                HTTPStatus.OK,
                data,
                ctype,
                {"Content-Disposition": disposition, "Cache-Control": "no-store"},
            )
            return

        article_match = re.fullmatch(r"/api/articles/([^/]+)", path)
        if article_match:
            article_id = unquote(article_match.group(1))
            detail = get_article_detail(article_id)
            if not detail:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Article not found"})
                return
            self._send_json(HTTPStatus.OK, detail)
            return

        events_match = re.fullmatch(r"/api/jobs/([^/]+)/events", path)
        if events_match:
            self._stream_job_events(unquote(events_match.group(1)))
            return

        job_match = re.fullmatch(r"/api/jobs/([^/]+)", path)
        if job_match:
            job_id = unquote(job_match.group(1))
            with JOBS_LOCK:
                job = JOBS.get(job_id)
            if not job:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Job not found"})
                return
            self._send_json(HTTPStatus.OK, {
                "id": job["id"],
                "status": job["status"],
                "events": job["events"],
                "result": job["result"],
                "error": job["error"],
            })
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/generate":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        try:
            body = self._read_json_body()
        except Exception:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
            return

        topic = str(body.get("topic", "")).strip()
        if not topic:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Please enter a blog topic."})
            return

        research_mode = str(body.get("research_mode", "auto")).lower()
        if research_mode not in {"auto", "research", "closed_book"}:
            research_mode = "auto"

        enable_images = bool(body.get("enable_images", blog_writer.ENABLE_IMAGES))
        try:
            max_images = max(1, min(int(body.get("max_images", blog_writer.MAX_IMAGES)), 6))
        except (TypeError, ValueError):
            max_images = blog_writer.MAX_IMAGES

        params = {
            "topic": topic,
            "research_mode": research_mode,
            "enable_images": enable_images,
            "max_images": max_images,
            "tone": str(body.get("tone", "")).strip(),
            "audience": str(body.get("audience", "")).strip(),
        }

        job = create_job(params)
        thread = threading.Thread(
            target=run_generation_job,
            args=(job,),
            daemon=True,
        )
        thread.start()

        self._send_json(HTTPStatus.ACCEPTED, {"job_id": job["id"], "status": "queued"})

    def do_PUT(self):
        parsed = urlparse(self.path)
        article_match = re.fullmatch(r"/api/articles/([^/]+)", parsed.path)
        if not article_match:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        try:
            body = self._read_json_body()
        except Exception:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
            return

        markdown_text = body.get("markdown")
        if not isinstance(markdown_text, str) or not markdown_text.strip():
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Markdown content cannot be empty."})
            return

        article_id = unquote(article_match.group(1))
        updated = update_article_markdown(article_id, markdown_text)
        if not updated:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Article not found"})
            return

        self._send_json(HTTPStatus.OK, updated)

    def do_DELETE(self):
        parsed = urlparse(self.path)
        article_match = re.fullmatch(r"/api/articles/([^/]+)", parsed.path)
        if not article_match:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return

        article_id = unquote(article_match.group(1))
        if not delete_article(article_id):
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Article not found"})
            return

        self._send_json(HTTPStatus.OK, {"deleted": article_id})


def main():
    env_port = os.getenv("PORT")
    default_host = os.getenv("HOST") or ("0.0.0.0" if env_port else "127.0.0.1")
    default_port = int(env_port) if env_port else 8000

    parser = argparse.ArgumentParser(description="WLIB — AI Blog Writing Studio")
    parser.add_argument("--host", default=default_host, help="Bind host")
    parser.add_argument("--port", type=int, default=default_port, help="Port to listen on")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), WLIBRequestHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"WLIB Studio running at {url}", flush=True)

    if not args.no_browser and not env_port:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down WLIB Studio...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
