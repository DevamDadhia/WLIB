
"""
AI Blog Writing Agent
Groq + LangGraph + Tavily + Unsplash Image Retrieval
Markdown + HTML export
"""

from __future__ import annotations

import argparse
import html
import json
import operator
import os
import re
import time
from urllib.parse import urlencode, urlsplit, urlunsplit, parse_qsl

import requests
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

load_dotenv()

# ============================================================
# CONFIGURATION
# ============================================================

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_TEMPERATURE = float(os.getenv("GROQ_TEMPERATURE", "0"))

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
TAVILY_MAX_RESULTS = int(os.getenv("TAVILY_MAX_RESULTS", "5"))

# Unsplash API configuration.
# Create an application at https://unsplash.com/oauth/applications
# and place its Access Key in your .env file.
UNSPLASH_ACCESS_KEY = os.getenv("UNSPLASH_ACCESS_KEY")
UNSPLASH_APP_NAME = os.getenv("UNSPLASH_APP_NAME", "ai_blog_writer")
UNSPLASH_PER_QUERY = max(1, min(int(os.getenv("UNSPLASH_PER_QUERY", "5")), 30))

ENABLE_IMAGES = os.getenv("ENABLE_IMAGES", "false").lower() in {
    "true", "1", "yes", "on"
}

MAX_IMAGES = max(1, min(int(os.getenv("MAX_IMAGES", "3")), 6))

OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "output"))

if not GROQ_API_KEY:
    raise EnvironmentError("GROQ_API_KEY is missing from .env")

llm = ChatGroq(
    model=GROQ_MODEL,
    temperature=GROQ_TEMPERATURE,
    api_key=GROQ_API_KEY,
)

# ============================================================
# STATE
# ============================================================

class BlogState(TypedDict, total=False):
    topic: str
    research_mode: str
    enable_images: bool
    max_images: int
    tone_preference: str
    audience_preference: str
    routing: dict[str, Any]
    evidence: list[dict[str, Any]]
    plan: dict[str, Any]
    task: dict[str, Any]
    results: Annotated[list[dict[str, Any]], operator.add]
    final_blog: str
    output_path: str
    blog_dir: str
    image_plan: list[dict[str, Any]]
    retrieved_images: list[dict[str, Any]]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def invoke_llm(system_prompt: str, user_prompt: str) -> str:

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt)
    ])

    content = response.content

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        return "\n".join(
            str(item.get("text", item))
            if isinstance(item, dict) else str(item)
            for item in content
        )

    return str(content)


def extract_json(text: str) -> dict:

    cleaned = text.strip()

    cleaned = re.sub(
        r"^```(?:json)?\s*",
        "",
        cleaned,
        flags=re.IGNORECASE
    )

    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        result = json.loads(cleaned)

        if isinstance(result, dict):
            return result

    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start != -1 and end > start:

        try:
            result = json.loads(cleaned[start:end + 1])

            if isinstance(result, dict):
                return result

        except json.JSONDecodeError:
            pass

    raise ValueError("Invalid JSON returned by Groq:\n" + cleaned[:1000])


def normalize_list(value, fallback=None):

    if isinstance(value, list):
        return [
            str(x).strip()
            for x in value
            if str(x).strip()
        ]

    if isinstance(value, str) and value.strip():
        return [value.strip()]

    return fallback or []


def safe_slug(value):

    return (
        re.sub(r"[^a-zA-Z0-9_-]+", "_", value)
        .strip("_")[:60]
        or "blog"
    )


def format_evidence(evidence):

    if not evidence:
        return "No external research evidence available."

    blocks = []

    for i, item in enumerate(evidence, 1):

        blocks.append(
            f"[Source {i}] {item.get('title', 'Source')}\n"
            f"URL: {item.get('url', '')}\n"
            f"Content: {item.get('content', '')}"
        )

    return "\n\n".join(blocks)


# ============================================================
# MARKDOWN TO HTML CONVERTER
# ============================================================

def render_markdown_body(markdown_text: str) -> str:
    """Render Markdown text into an HTML body fragment."""
    import markdown

    return markdown.markdown(
        markdown_text,
        extensions=[
            "fenced_code",
            "tables",
            "toc",
            "sane_lists"
        ]
    )


def convert_markdown_to_html(markdown_file, html_file):

    markdown_text = Path(markdown_file).read_text(
        encoding="utf-8"
    )

    body_html = render_markdown_body(markdown_text)

    title = html.escape(
        Path(markdown_file).parent.name.replace("_", " ")
    )

    html_document = f"""
<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">

<meta name="viewport"
content="width=device-width, initial-scale=1.0">

<title>{title}</title>

<style>

* {{
    box-sizing: border-box;
}}

body {{
    margin: 0;
    padding: 40px 20px;
    background: #f5f7fb;
    color: #202938;
    font-family: Arial, sans-serif;
    line-height: 1.8;
}}

article {{
    max-width: 900px;
    margin: auto;
    padding: 45px 55px;
    background: white;
    border-radius: 16px;
    box-shadow: 0 10px 35px rgba(0,0,0,0.07);
}}

h1, h2, h3, h4 {{
    color: #14213d;
    line-height: 1.4;
}}

h1 {{
    font-size: 2.5rem;
}}

h2 {{
    margin-top: 2em;
    border-bottom: 1px solid #e5e7eb;
    padding-bottom: 10px;
}}

img {{
    display: block;
    max-width: 100%;
    height: auto;
    margin: 25px auto;
    border-radius: 14px;
}}

pre {{
    overflow-x: auto;
    padding: 20px;
    border-radius: 10px;
    background: #111827;
    color: white;
}}

code {{
    font-family: Consolas, monospace;
}}

:not(pre) > code {{
    padding: 3px 6px;
    background: #eef2f7;
    border-radius: 5px;
}}

blockquote {{
    border-left: 4px solid #5286e8;
    padding: 5px 20px;
    background: #f7f9fc;
    color: #536174;
}}

table {{
    width: 100%;
    border-collapse: collapse;
    overflow-x: auto;
}}

th, td {{
    padding: 12px;
    border: 1px solid #ddd;
    text-align: left;
}}

th {{
    background: #f1f5f9;
}}

a {{
    color: #2563eb;
}}

@media(max-width: 650px) {{
    body {{
        padding: 10px;
    }}

    article {{
        padding: 22px;
    }}

    h1 {{
        font-size: 2rem;
    }}
}}

</style>

</head>

<body>

<article>

{body_html}

</article>

</body>

</html>
"""

    Path(html_file).write_text(
        html_document,
        encoding="utf-8"
    )

    print(f"[HTML] Saved: {Path(html_file).resolve()}")


# ============================================================
# NORMALIZATION FUNCTIONS
# ============================================================

def normalize_router(data, topic):

    mode = str(data.get("mode", "")).lower()

    if mode not in {"research", "closed_book", "hybrid"}:
        mode = "research" if TAVILY_API_KEY else "closed_book"

    needs_research = data.get("needs_research")

    if not isinstance(needs_research, bool):
        needs_research = mode in {"research", "hybrid"}

    queries = normalize_list(data.get("queries"))

    if needs_research and not queries:
        queries = [f"{topic} latest developments and applications"]

    return {
        "mode": mode,
        "needs_research": needs_research,
        "queries": queries[:5]
    }


def normalize_plan(data, topic):

    raw_tasks = data.get("tasks")

    if not isinstance(raw_tasks, list):
        raw_tasks = data.get("sections", [])

    tasks = []

    for index, item in enumerate(raw_tasks, 1):

        if not isinstance(item, dict):
            continue

        title = str(
            item.get("title")
            or item.get("heading")
            or f"Part {index}"
        )

        goal = str(
            item.get("goal")
            or item.get("description")
            or f"Explain {title} for {topic}."
        )

        bullets = normalize_list(
            item.get("bullets") or item.get("key_points"),
            [
                f"Explain the fundamentals of {title}.",
                f"Discuss practical examples of {title}."
            ]
        )

        try:
            words = int(
                item.get(
                    "target_words",
                    item.get("word_count", 180)
                )
            )
        except (TypeError, ValueError):
            words = 180

        tasks.append({
            "id": index,
            "title": title,
            "goal": goal,
            "bullets": bullets[:7],
            "target_words": max(100, min(words, 500))
        })

    defaults = [
        "Introduction and core concepts",
        "How the workflow works",
        "Important techniques and tools",
        "Practical applications and examples",
        "Challenges and best practices"
    ]

    while len(tasks) < 5:

        index = len(tasks) + 1

        title = defaults[index - 1]

        tasks.append({
            "id": index,
            "title": title,
            "goal": f"Explain {title} for {topic}.",
            "bullets": [
                f"Discuss important ideas about {topic}.",
                f"Provide practical examples.",
                f"Explain common challenges."
            ],
            "target_words": 180
        })

    tasks = tasks[:8]

    for index, task in enumerate(tasks, 1):
        task["id"] = index

    return {
        "blog_title": str(
            data.get("blog_title")
            or data.get("title")
            or f"Understanding {topic}"
        ),
        "audience": str(
            data.get("audience")
            or "Developers and technical learners"
        ),
        "tone": str(
            data.get("tone")
            or "Clear, practical and technical"
        ),
        "tasks": tasks
    }


def normalize_image_plan(data, max_images=None):
    """
    Normalize the image-search plan returned by Groq.

    Each item contains a search query rather than an image-generation prompt.
    """
    limit = max(1, min(int(max_images or MAX_IMAGES), 6))
    raw_images = data.get("images", [])

    if not isinstance(raw_images, list):
        raw_images = []

    images = []

    for item in raw_images:
        if not isinstance(item, dict):
            continue

        query = str(
            item.get("query")
            or item.get("search_query")
            or item.get("prompt")
            or ""
        ).strip()

        if not query:
            continue

        placement = str(
            item.get("placement", "after_heading")
        ).lower()

        images.append({
            "kind": "cover" if placement == "cover" else "section",
            "heading": str(item.get("heading", "")).strip(),
            "alt": str(item.get("alt") or query).strip(),
            "query": query
        })

    covers = [item for item in images if item["kind"] == "cover"]
    sections = [item for item in images if item["kind"] == "section"]

    return (covers[:1] + sections)[:limit]


# ============================================================
# ROUTER AGENT
# ============================================================

def router_node(state: BlogState):

    topic = state["topic"]
    research_mode = str(state.get("research_mode", "auto")).lower()

    if research_mode == "closed_book":
        decision = {
            "mode": "closed_book",
            "needs_research": False,
            "queries": []
        }
        print("[Router] Research: False (forced offline)")
        return {"routing": decision}

    system = """
You are a routing agent for a technical blog writer.

Decide whether the topic requires web research.

Use research for recent or changing topics.
Use closed_book for stable fundamentals.

Return ONLY JSON:

{
 "mode": "research",
 "needs_research": true,
 "queries": ["query 1", "query 2"]
}
"""

    try:

        raw = invoke_llm(
            system,
            f"Blog topic: {topic}"
        )

        decision = normalize_router(
            extract_json(raw),
            topic
        )

    except Exception as exc:

        print("[Router] Fallback:", exc)

        decision = {
            "mode": "research" if TAVILY_API_KEY else "closed_book",
            "needs_research": bool(TAVILY_API_KEY),
            "queries": [f"{topic} overview"] if TAVILY_API_KEY else []
        }

    if research_mode == "research" and TAVILY_API_KEY:
        decision["mode"] = "research"
        decision["needs_research"] = True
        if not decision.get("queries"):
            decision["queries"] = [f"{topic} latest developments and overview"]

    print("[Router] Research:", decision["needs_research"])

    return {"routing": decision}


# ============================================================
# RESEARCH AGENT
# ============================================================

def research_node(state: BlogState):

    routing = state.get("routing", {})

    if not routing.get("needs_research") or not TAVILY_API_KEY:
        return {"evidence": []}

    from langchain_tavily import TavilySearch

    search_tool = TavilySearch(
        max_results=TAVILY_MAX_RESULTS,
        tavily_api_key=TAVILY_API_KEY
    )

    evidence = []

    for query in routing.get("queries", []):

        try:

            result = search_tool.invoke({"query": query})

            records = (
                result.get("results", [result])
                if isinstance(result, dict)
                else result if isinstance(result, list)
                else []
            )

            for record in records:

                if isinstance(record, dict):

                    evidence.append({
                        "title": record.get("title", ""),
                        "url": record.get("url", ""),
                        "content": record.get("content", "")
                    })

        except Exception as exc:
            print("[Research] Search error:", exc)

    print("[Research] Sources collected:", len(evidence))

    return {"evidence": evidence[:12]}


# ============================================================
# ORCHESTRATOR AGENT
# ============================================================

def orchestrator_node(state: BlogState):

    topic = state["topic"]
    tone_pref = str(state.get("tone_preference") or "").strip()
    audience_pref = str(state.get("audience_preference") or "").strip()

    system = """
You are the chief editor of a technical blog.

Create a logical outline with 5 to 8 sections.

Return ONLY JSON:

{
 "blog_title": "Title",
 "audience": "Target readers",
 "tone": "Writing tone",
 "tasks": [
   {
     "id": 1,
     "title": "Section title",
     "goal": "Section goal",
     "bullets": ["point 1", "point 2"],
     "target_words": 180
   }
 ]
}
"""

    prefs = []
    if tone_pref:
        prefs.append(f"PREFERRED TONE: {tone_pref}")
    if audience_pref:
        prefs.append(f"TARGET AUDIENCE: {audience_pref}")
    prefs_block = ("\n\n" + "\n".join(prefs)) if prefs else ""

    user = f"""
TOPIC: {topic}{prefs_block}

RESEARCH:
{format_evidence(state.get("evidence", []))}
"""

    try:

        raw = invoke_llm(system, user)

        plan = normalize_plan(
            extract_json(raw),
            topic
        )

    except Exception as exc:

        print("[Orchestrator] Fallback:", exc)

        plan = normalize_plan({}, topic)

    if tone_pref:
        plan["tone"] = tone_pref
    if audience_pref:
        plan["audience"] = audience_pref

    print("[Orchestrator] Tasks:", len(plan["tasks"]))

    return {"plan": plan}


# ============================================================
# PARALLEL WRITER AGENT
# ============================================================

def writer_node(state: BlogState):

    task = state["task"]
    plan = state["plan"]

    system = f"""
You are an expert technical blog writer.

Write ONLY the requested section.

Tone: {plan["tone"]}
Audience: {plan["audience"]}

Be accurate and detailed.
Explain technical terms.
Use practical examples.
Do not invent facts or sources.

Return polished Markdown.
"""

    user = f"""
BLOG TITLE: {plan["blog_title"]}

TOPIC: {state["topic"]}

SECTION: {task["title"]}

GOAL: {task["goal"]}

KEY POINTS:
{chr(10).join("- " + x for x in task["bullets"])}

TARGET WORDS: {task["target_words"]}

RESEARCH:
{format_evidence(state.get("evidence", []))}
"""

    try:

        content = invoke_llm(system, user).strip()

        if not content:
            raise ValueError("Empty response")

    except Exception as exc:

        print("[Writer] Error:", exc)

        content = f"## {task['title']}\n\n{task['goal']}"

    print("[Writer] Completed:", task["title"])

    return {
        "results": [{
            "id": task["id"],
            "title": task["title"],
            "content": content
        }]
    }


# ============================================================
# REDUCER / FINAL EDITOR
# ============================================================

def reducer_node(state: BlogState):

    plan = state["plan"]

    results = sorted(
        state.get("results", []),
        key=lambda x: x["id"]
    )

    sections = "\n\n".join(
        item["content"]
        for item in results
    )

    system = """
You are the senior editor of a technical publication.

Combine the supplied sections into one coherent blog.

Requirements:
- Start with an H1 title.
- Add a useful introduction.
- Preserve technical explanations and examples.
- Remove repetition.
- Add a meaningful conclusion.
- Preserve source citation markers.
- Do not invent citations.

Return only Markdown.
"""

    user = f"""
TITLE: {plan["blog_title"]}

AUDIENCE: {plan["audience"]}

TONE: {plan["tone"]}

TOPIC: {state["topic"]}

SECTIONS:
{sections}

RESEARCH:
{format_evidence(state.get("evidence", []))}
"""

    try:

        final_blog = invoke_llm(system, user).strip()

        if not final_blog:
            raise ValueError("Empty final blog")

    except Exception as exc:

        print("[Reducer] Fallback:", exc)

        final_blog = f"# {plan['blog_title']}\n\n{sections}"

    if not final_blog.startswith("#"):
        final_blog = f"# {plan['blog_title']}\n\n{final_blog}"

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    blog_dir = (
        OUTPUT_DIR /
        f"{safe_slug(state['topic'])}_{timestamp}"
    )

    blog_dir.mkdir(parents=True, exist_ok=True)

    output_path = blog_dir / "blog.md"

    output_path.write_text(
        final_blog,
        encoding="utf-8"
    )

    print("[Reducer] Markdown saved:", output_path)

    return {
        "final_blog": final_blog,
        "output_path": str(output_path.resolve()),
        "blog_dir": str(blog_dir.resolve())
    }


# ============================================================
# IMAGE SEARCH PLANNER AGENT
# ============================================================

def image_planner_node(state: BlogState):
    """
    Ask Groq for concise Unsplash search queries.

    This node does NOT generate images. It only plans searches for real
    photographs that already exist on Unsplash.
    """
    images_enabled = state.get("enable_images", ENABLE_IMAGES)
    max_images = max(1, min(int(state.get("max_images", MAX_IMAGES)), 6))

    if not images_enabled:
        print("[Image Planner] Disabled")
        return {"image_plan": []}

    if not UNSPLASH_ACCESS_KEY:
        print("[Image Planner] UNSPLASH_ACCESS_KEY is missing from .env")
        return {"image_plan": []}

    system = f"""
You are an image research assistant for a technical blog.

Analyze the blog and suggest up to {max_images} searches for REAL,
existing photographs on a stock photography website.

Return ONLY valid JSON in this format:

{{
  "images": [
    {{
      "placement": "cover",
      "heading": "",
      "alt": "Accessible description of the photograph",
      "query": "specific search keywords for a real photograph"
    }},
    {{
      "placement": "after_heading",
      "heading": "Exact or close section heading",
      "alt": "Accessible description of the photograph",
      "query": "specific search keywords for a real photograph"
    }}
  ]
}}

Rules:
- Suggest one cover photograph when a suitable real photograph exists.
- Add section photographs only where they genuinely improve the article.
- Search for real-world photography, people, devices, laboratories,
  data centres, computers, workplaces or relevant objects.
- Do NOT ask for AI-generated images, illustrations, diagrams, renders,
  drawings, charts, screenshots or synthetic images.
- Queries must be short, descriptive search phrases (roughly 3 to 8 words).
- Avoid vague queries such as "technology" or "future".
- Do not repeat the same search query.
- Use "after_heading" for section images.
- Do not invent an image URL. Return search queries only.
"""

    user = f"""
BLOG TITLE: {state["plan"]["blog_title"]}

BLOG CONTENT:
{state["final_blog"][:18000]}
"""

    try:
        raw = invoke_llm(system, user)
        image_plan = normalize_image_plan(extract_json(raw), max_images=max_images)
    except Exception as exc:
        print("[Image Planner] Error:", exc)
        image_plan = []

    print("[Image Planner] Search queries planned:", len(image_plan))
    for item in image_plan:
        print("  -", item["query"])

    return {"image_plan": image_plan}


# ============================================================
# UNSPLASH IMAGE RETRIEVAL
# ============================================================

UNSPLASH_API_BASE = "https://api.unsplash.com"


def add_unsplash_attribution_params(url: str) -> str:
    """Add the attribution parameters required for Unsplash links."""
    parts = urlsplit(url)
    query = dict(parse_qsl(parts.query, keep_blank_values=True))
    query["utm_source"] = UNSPLASH_APP_NAME
    query["utm_medium"] = "referral"
    return urlunsplit((
        parts.scheme,
        parts.netloc,
        parts.path,
        urlencode(query),
        parts.fragment
    ))


def search_unsplash_photo(query: str, seen_photo_ids: set[str] | None = None):
    """
    Search Unsplash for a real photograph.

    Returns the best available result from Unsplash's relevance-ranked
    search results. The original Unsplash image URL is used directly
    (hotlinking); the image itself is not generated or re-hosted.
    """
    if not UNSPLASH_ACCESS_KEY:
        raise EnvironmentError("UNSPLASH_ACCESS_KEY is missing from .env")

    headers = {
        "Authorization": f"Client-ID {UNSPLASH_ACCESS_KEY}",
        "Accept-Version": "v1"
    }
    params = {
        "query": query,
        "per_page": UNSPLASH_PER_QUERY,
        "orientation": "landscape",
        "content_filter": "high"
    }

    response = requests.get(
        f"{UNSPLASH_API_BASE}/search/photos",
        headers=headers,
        params=params,
        timeout=30
    )
    response.raise_for_status()

    payload = response.json()
    results = payload.get("results", [])

    if not results:
        print(f"[Unsplash] No photographs found for: {query}")
        return None

    seen_photo_ids = seen_photo_ids if seen_photo_ids is not None else set()

    # Unsplash search results are relevance-ranked. Prefer the first
    # result not already used elsewhere in this blog.
    photo = next(
        (item for item in results if item.get("id") not in seen_photo_ids),
        results[0]
    )

    photo_id = photo.get("id")
    if photo_id:
        seen_photo_ids.add(photo_id)

    urls = photo.get("urls") or {}
    links = photo.get("links") or {}
    user = photo.get("user") or {}

    image_url = urls.get("regular") or urls.get("full") or urls.get("small")
    photo_page = links.get("html")
    download_location = links.get("download_location")

    if not image_url or not photo_page or not download_location:
        print(f"[Unsplash] Result missing required URL metadata: {query}")
        return None

    photographer_name = user.get("name") or "Unknown photographer"
    photographer_profile = (user.get("links") or {}).get("html", "")

    return {
        "id": photo_id,
        "image_url": image_url,
        "photo_page": add_unsplash_attribution_params(photo_page),
        "download_location": download_location,
        "photographer": photographer_name,
        "photographer_url": (
            add_unsplash_attribution_params(photographer_profile)
            if photographer_profile else ""
        ),
        "description": (
            photo.get("alt_description")
            or photo.get("description")
            or query
        )
    }


def trigger_unsplash_download(download_location: str):
    """
    Notify Unsplash when a selected photograph is used in the generated blog.

    Unsplash requires this tracking request for download-like uses.
    The image is still displayed from the original Unsplash URL.
    """
    if not download_location:
        return

    headers = {
        "Authorization": f"Client-ID {UNSPLASH_ACCESS_KEY}",
        "Accept-Version": "v1"
    }

    response = requests.get(
        download_location,
        headers=headers,
        timeout=20
    )
    response.raise_for_status()


def insert_image_markdown(
    markdown_text: str,
    photo: dict[str, Any],
    alt_text: str,
    placement: str,
    heading: str = ""
):
    """Insert a remotely hosted Unsplash photo and its attribution."""
    safe_alt = re.sub(r"[\[\]\r\n]+", " ", alt_text).strip() or "Unsplash photograph"

    image_md = (
        f'\n\n![{safe_alt}]({photo["image_url"]})\n\n'
        f'*Photo by [{photo["photographer"]}]'
        f'({photo["photographer_url"]}) on '
        f'[Unsplash]({photo["photo_page"]}).*\n\n'
    )

    if placement == "cover":
        match = re.search(r"(?m)^# .+$", markdown_text)
        if match:
            return (
                markdown_text[:match.end()]
                + image_md
                + markdown_text[match.end():].lstrip("\n")
            )
        return image_md + markdown_text

    if heading:
        target = re.escape(heading.strip())
        match = re.search(
            rf"(?im)^#{{1,6}}\s+.*{target}.*$",
            markdown_text
        )
        if match:
            return (
                markdown_text[:match.end()]
                + image_md
                + markdown_text[match.end():].lstrip("\n")
            )

    # If the generated heading does not match exactly, append the image
    # rather than silently losing a successfully retrieved photograph.
    return markdown_text.rstrip() + image_md


def image_generator_node(state: BlogState):
    """
    Retrieve real Unsplash photographs and insert them into the blog.
    The historical node name is retained so the LangGraph workflow
    structure remains unchanged.
    """
    image_plan = state.get("image_plan", [])

    if not image_plan:
        return {"retrieved_images": []}

    if not UNSPLASH_ACCESS_KEY:
        print("[Unsplash] Access key unavailable; skipping image retrieval.")
        return {"retrieved_images": []}

    markdown_text = state["final_blog"]
    retrieved = []
    seen_photo_ids: set[str] = set()

    for index, item in enumerate(image_plan, 1):
        query = item["query"]

        try:
            photo = search_unsplash_photo(query, seen_photo_ids)

            if not photo:
                continue

            # Trigger Unsplash's required download tracking event for
            # each photograph selected for inclusion in the blog.
            trigger_unsplash_download(photo["download_location"])

            markdown_text = insert_image_markdown(
                markdown_text=markdown_text,
                photo=photo,
                alt_text=item["alt"],
                placement=item["kind"],
                heading=item["heading"]
            )

            retrieved.append({
                "id": photo["id"],
                "query": query,
                "image_url": photo["image_url"],
                "photo_page": photo["photo_page"],
                "photographer": photo["photographer"],
                "photographer_url": photo["photographer_url"]
            })

            print(
                f"[Unsplash] Retrieved image {len(retrieved)} "
                f"for query: {query}"
            )
            time.sleep(0.5)

        except requests.RequestException as exc:
            print(f"[Unsplash] Request failed for '{query}': {exc}")
            print("[Unsplash] Continuing without this photograph.")

        except Exception as exc:
            print(f"[Unsplash] Image {index} failed: {exc}")
            print("[Unsplash] Continuing without this photograph.")

    output_path = Path(state["output_path"])
    output_path.write_text(markdown_text, encoding="utf-8")

    print("[Image Retriever] Photographs retrieved:", len(retrieved))

    return {
        "final_blog": markdown_text,
        "retrieved_images": retrieved
    }


# ============================================================
# GRAPH ROUTING
# ============================================================

def route_after_router(state):

    if (
        state.get("routing", {}).get("needs_research")
        and TAVILY_API_KEY
    ):
        return "research"

    return "orchestrator"


def route_after_reducer(state):

    images_enabled = state.get("enable_images", ENABLE_IMAGES)

    if images_enabled and UNSPLASH_ACCESS_KEY:
        return "image_planner"

    return END


def dispatch_writers(state):

    return [
        Send(
            "writer",
            {
                "topic": state["topic"],
                "plan": state["plan"],
                "evidence": state.get("evidence", []),
                "task": task
            }
        )
        for task in state["plan"]["tasks"]
    ]


# ============================================================
# BUILD LANGGRAPH
# ============================================================

def build_graph():

    workflow = StateGraph(BlogState)

    workflow.add_node("router", router_node)
    workflow.add_node("research", research_node)
    workflow.add_node("orchestrator", orchestrator_node)
    workflow.add_node("writer", writer_node)
    workflow.add_node("reducer", reducer_node)
    workflow.add_node("image_planner", image_planner_node)
    workflow.add_node("image_generator", image_generator_node)

    workflow.add_edge(START, "router")

    workflow.add_conditional_edges(
        "router",
        route_after_router,
        {
            "research": "research",
            "orchestrator": "orchestrator"
        }
    )

    workflow.add_edge("research", "orchestrator")

    workflow.add_conditional_edges(
        "orchestrator",
        dispatch_writers
    )

    workflow.add_edge("writer", "reducer")

    workflow.add_conditional_edges(
        "reducer",
        route_after_reducer,
        {
            "image_planner": "image_planner",
            END: END
        }
    )

    workflow.add_edge("image_planner", "image_generator")
    workflow.add_edge("image_generator", END)

    return workflow.compile()


app = build_graph()


# ============================================================
# RUN APPLICATION
# ============================================================

def run_with_events(
    topic: str,
    *,
    research_mode: str = "auto",
    enable_images: bool | None = None,
    max_images: int | None = None,
    tone: str = "",
    audience: str = "",
    on_event=None,
):
    """Run the LangGraph workflow while emitting structured progress events."""
    topic = topic.strip()

    if not topic:
        raise ValueError("Please provide a blog topic")

    started_at = time.time()
    images_flag = ENABLE_IMAGES if enable_images is None else bool(enable_images)
    images_limit = MAX_IMAGES if max_images is None else max(1, min(int(max_images), 6))

    initial_state: BlogState = {
        "topic": topic,
        "research_mode": research_mode,
        "enable_images": images_flag,
        "max_images": images_limit,
        "tone_preference": tone.strip(),
        "audience_preference": audience.strip(),
        "evidence": [],
        "results": []
    }

    def emit(event_type: str, payload: dict[str, Any]):
        if on_event:
            on_event(event_type, payload)

    emit("started", {
        "topic": topic,
        "research_mode": research_mode,
        "enable_images": images_flag,
        "max_images": images_limit
    })

    state_acc: dict[str, Any] = {
        "topic": topic,
        "evidence": [],
        "results": [],
        "retrieved_images": []
    }

    for chunk in app.stream(initial_state, stream_mode="updates"):
        for node_name, update in chunk.items():
            if not isinstance(update, dict):
                continue

            if node_name == "writer":
                new_items = update.get("results", [])
                state_acc["results"].extend(new_items)
                for item in new_items:
                    emit("writer_done", {
                        "id": item.get("id"),
                        "title": item.get("title"),
                        "completed_count": len(state_acc["results"]),
                        "total_count": len(state_acc.get("plan", {}).get("tasks", []))
                    })
                continue

            state_acc.update(update)

            if node_name == "router":
                emit("router", update.get("routing", {}))
            elif node_name == "research":
                ev = update.get("evidence", [])
                emit("research", {
                    "count": len(ev),
                    "sources": [
                        {"title": s.get("title", ""), "url": s.get("url", "")}
                        for s in ev
                    ]
                })
            elif node_name == "orchestrator":
                plan = update.get("plan", {})
                emit("orchestrator", {
                    "blog_title": plan.get("blog_title", ""),
                    "audience": plan.get("audience", ""),
                    "tone": plan.get("tone", ""),
                    "tasks": [
                        {
                            "id": t.get("id"),
                            "title": t.get("title"),
                            "goal": t.get("goal"),
                            "target_words": t.get("target_words")
                        }
                        for t in plan.get("tasks", [])
                    ]
                })
            elif node_name == "reducer":
                emit("reducer", {
                    "output_path": update.get("output_path", ""),
                    "blog_dir": update.get("blog_dir", "")
                })
            elif node_name == "image_planner":
                emit("image_planner", {
                    "count": len(update.get("image_plan", [])),
                    "queries": [
                        item.get("query", "")
                        for item in update.get("image_plan", [])
                    ]
                })
            elif node_name == "image_generator":
                emit("image_generator", {
                    "count": len(update.get("retrieved_images", [])),
                    "images": update.get("retrieved_images", [])
                })

    markdown_path = Path(state_acc["output_path"])
    html_path = markdown_path.with_name("blog.html")

    convert_markdown_to_html(
        markdown_path,
        html_path
    )

    state_acc["html_path"] = str(html_path.resolve())
    duration_seconds = round(time.time() - started_at, 2)

    final_text = state_acc.get("final_blog", "")
    word_count = len(final_text.split())
    blog_dir = Path(state_acc["blog_dir"])

    metadata = {
        "id": blog_dir.name,
        "topic": topic,
        "blog_title": state_acc.get("plan", {}).get("blog_title", topic),
        "audience": state_acc.get("plan", {}).get("audience", ""),
        "tone": state_acc.get("plan", {}).get("tone", ""),
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "duration_seconds": duration_seconds,
        "word_count": word_count,
        "routing": state_acc.get("routing", {}),
        "plan": state_acc.get("plan", {}),
        "evidence": [
            {
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "content": item.get("content", "")[:400]
            }
            for item in state_acc.get("evidence", [])
        ],
        "image_plan": state_acc.get("image_plan", []),
        "retrieved_images": state_acc.get("retrieved_images", [])
    }

    (blog_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    emit("completed", {
        "article_id": blog_dir.name,
        "blog_title": metadata["blog_title"],
        "word_count": word_count,
        "duration_seconds": duration_seconds,
        "image_count": len(state_acc.get("retrieved_images", []))
    })

    return state_acc


def run(topic):

    return run_with_events(topic)


# ============================================================
# CLI
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="AI Blog Writing Agent with Unsplash image retrieval"
    )

    parser.add_argument(
        "topic",
        nargs="+",
        help='Blog topic, e.g. "Machine Learning"'
    )

    args = parser.parse_args()

    topic = " ".join(args.topic)

    print("\nGenerating blog:", topic)

    print(
        "Unsplash image retrieval:",
        "ON" if ENABLE_IMAGES else "OFF"
    )

    result = run(topic)

    print("\n" + "=" * 60)

    print(result.get("final_blog", ""))

    print("=" * 60)

    print("\nMarkdown:", result.get("output_path"))
    print("HTML:", result.get("html_path"))
    print("Output folder:", result.get("blog_dir"))

    print(
        "Images retrieved:",
        len(result.get("retrieved_images", []))
    )


if __name__ == "__main__":
    main()
