"""
MCP Visualization Server
=========================
Tools:
  - read_file          : Read text from txt, pdf, docx, csv, xlsx, pptx
  - summarize_text     : Summarize extracted text using OpenRouter API
  - generate_wordcloud : Generate a word-cloud PNG from text
  - generate_lda       : Run LDA topic modelling → interactive HTML
  - generate_flowchart : Build a flowchart via Graphviz → PNG
  - generate_concept_map : Build an interactive concept-map HTML (regex fallback)
"""

import asyncio
import io
import json
import math
import os
import random
import re
import string
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mcp.server.fastmcp import FastMCP
from mcp.types import TextContent

server = FastMCP("Visualizer")

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────
#  1. FILE READER
# ─────────────────────────────────────────────

@server.tool(
    name="read_file",
    description=(
        "Read and extract plain text from a file. "
        "Supported formats: .txt, .pdf, .docx, .csv, .xlsx, .pptx, .md"
    ),
)
async def read_file(file_path: str) -> str:
    """Extract text content from various file formats."""
    path = Path(file_path)
    if not path.exists():
        return f"Error: File not found: {file_path}"

    ext = path.suffix.lower()

    try:
        if ext in (".txt", ".md"):
            return path.read_text(encoding="utf-8", errors="ignore")

        elif ext == ".pdf":
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            pages = [p.extract_text() or "" for p in reader.pages]
            return "\n\n".join(pages)

        elif ext == ".docx":
            from docx import Document
            doc = Document(str(path))
            return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

        elif ext == ".csv":
            import pandas as pd
            df = pd.read_csv(path)
            return df.to_string()

        elif ext in (".xlsx", ".xls"):
            import pandas as pd
            df = pd.read_excel(path)
            return df.to_string()

        elif ext == ".pptx":
            from pptx import Presentation
            prs = Presentation(str(path))
            lines = []
            for i, slide in enumerate(prs.slides, 1):
                lines.append(f"--- Slide {i} ---")
                for shape in slide.shapes:
                    if hasattr(shape, "text") and shape.text.strip():
                        lines.append(shape.text.strip())
            return "\n".join(lines)

        else:
            return f"Unsupported file type: {ext}. Supported: .txt .md .pdf .docx .csv .xlsx .pptx"

    except Exception as e:
        return f"Error reading file: {e}"


# ─────────────────────────────────────────────
#  2. SUMMARIZER  (uses Anthropic Claude)
# ─────────────────────────────────────────────

@server.tool(
    name="summarize_text",
    description="Generate a concise summary of the provided text using OpenRouter AI.",
)
async def summarize_text(text: str, max_words: int = 200) -> str:
    """Summarize text using the OpenRouter API."""
    import httpx

    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key:
        return "Error: OPENROUTER_API_KEY not set in environment."

    snippet = text[:12000]  # stay within context
    prompt = (
        f"Please provide a clear and concise summary of the following text "
        f"in approximately {max_words} words. Focus on the main ideas, key points, "
        f"and important conclusions.\n\nTEXT:\n{snippet}"
    )

    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": "openai/gpt-oss-120b:free",
                "max_tokens": 1024,
                "messages": [{"role": "user", "content": prompt}],
            },
        )

    if resp.status_code != 200:
        return f"API error {resp.status_code}: {resp.text}"

    data = resp.json()
    return data["choices"][0]["message"]["content"]


# ─────────────────────────────────────────────
#  3. WORD CLOUD
# ─────────────────────────────────────────────

@server.tool(
    name="generate_wordcloud",
    description="Generate a word-cloud PNG image from input text. Returns the saved file path.",
)
async def generate_wordcloud(text: str, max_words: int = 100) -> str:
    """Create a word-cloud image from text."""
    try:
        from wordcloud import WordCloud, STOPWORDS

        clean = text.lower().translate(str.maketrans("", "", string.punctuation))
        stopwords = set(STOPWORDS)
        filtered = " ".join(w for w in clean.split() if w not in stopwords and len(w) > 2)

        if not filtered.strip():
            return "Error: No meaningful words found in the text."

        wc = WordCloud(
            width=900,
            height=450,
            background_color="white",
            max_words=max_words,
            colormap="viridis",
        ).generate(filtered)

        filename = OUTPUT_DIR / f"wordcloud_{uuid.uuid4().hex[:8]}.png"
        plt.figure(figsize=(12, 6))
        plt.imshow(wc, interpolation="bilinear")
        plt.axis("off")
        plt.title("Word Cloud Visualization", fontsize=16, pad=12)
        plt.tight_layout()
        plt.savefig(str(filename), dpi=150, bbox_inches="tight")
        plt.close()

        return f"Word cloud saved at: {filename}"

    except ImportError:
        return "Error: 'wordcloud' library not installed. Run: pip install wordcloud"
    except Exception as e:
        return f"Error generating word cloud: {e}"


# ─────────────────────────────────────────────
#  4. LDA TOPIC MODEL
# ─────────────────────────────────────────────

@server.tool(
    name="generate_lda",
    description=(
        "Run Latent Dirichlet Allocation (LDA) topic modelling on text and "
        "save an interactive HTML visualisation. Returns the saved file path."
    ),
)
async def generate_lda(text: str, n_topics: int = 3) -> str:
    """Run LDA and produce a pyLDAvis interactive HTML file."""
    try:
        from sklearn.feature_extraction.text import CountVectorizer
        from sklearn.decomposition import LatentDirichletAllocation

        # Split into sentences as pseudo-documents for better LDA results
        docs = [s.strip() for s in re.split(r"[.!?\n]+", text) if len(s.strip()) > 20]
        if len(docs) < 2:
            docs = [text]  # fallback: treat whole text as one document

        n_topics = min(n_topics, len(docs))  # can't have more topics than docs

        vectorizer = CountVectorizer(stop_words="english", min_df=1)
        dtm = vectorizer.fit_transform(docs)

        lda = LatentDirichletAllocation(n_components=n_topics, random_state=42)
        lda.fit(dtm)

        filename = OUTPUT_DIR / f"lda_{uuid.uuid4().hex[:8]}.html"

        try:
            import pyLDAvis
            import pyLDAvis.lda_model
            vis = pyLDAvis.lda_model.prepare(lda, dtm, vectorizer, mds="tsne", n_jobs=1)
            pyLDAvis.save_html(vis, str(filename))
            return f"LDA interactive visualisation saved at: {filename}"
        except Exception:
            # Fallback: simple static HTML with top words per topic
            feature_names = vectorizer.get_feature_names_out()
            topic_blocks = ""
            colors = ["#4f46e5", "#0891b2", "#059669", "#d97706", "#dc2626"]
            for i, topic in enumerate(lda.components_):
                top_words = [feature_names[j] for j in topic.argsort()[:-16:-1]]
                color = colors[i % len(colors)]
                word_pills = "".join(
                    f'<span style="background:{color}22;color:{color};border:1px solid {color}55;'
                    f'padding:3px 10px;border-radius:999px;margin:3px;display:inline-block;'
                    f'font-size:0.85rem">{w}</span>'
                    for w in top_words
                )
                topic_blocks += (
                    f'<div style="margin-bottom:24px;padding:18px;background:#f8fafc;'
                    f'border-left:4px solid {color};border-radius:8px">'
                    f'<h3 style="color:{color};margin-bottom:10px">Topic {i+1}</h3>'
                    f'<div>{word_pills}</div></div>'
                )
            html = (
                "<!DOCTYPE html><html><head><meta charset='UTF-8'>"
                "<title>LDA Topics</title></head><body style='font-family:sans-serif;"
                "max-width:800px;margin:40px auto;padding:20px'>"
                "<h1 style='color:#1e293b'>LDA Topic Model</h1>"
                f"<p style='color:#64748b'>{n_topics} topics extracted from "
                f"{len(docs)} text segments</p><hr style='margin:20px 0'>"
                + topic_blocks +
                "</body></html>"
            )
            filename.write_text(html, encoding="utf-8")
            return f"LDA topic summary saved at: {filename}"

    except ImportError as e:
        return f"Error: Missing library — {e}. Run: pip install scikit-learn pyLDAvis"
    except Exception as e:
        return f"Error generating LDA: {e}"


# ─────────────────────────────────────────────
#  5. FLOWCHART
# ─────────────────────────────────────────────

@server.tool(
    name="generate_flowchart",
    description=(
        "Generate a flowchart from a JSON list of steps. "
        "Each step: {label, shape} where shape is 'oval'|'rectangle'|'diamond'. "
        "Decision nodes (diamond) should have exactly 2 successors. "
        "Returns the saved PNG file path."
    ),
)
async def generate_flowchart(
    steps: list[dict],
    title: str = "Flowchart",
    output_format: str = "png",
) -> str:
    """
    steps example:
      [
        {"label": "Start", "shape": "oval"},
        {"label": "Read Input", "shape": "rectangle"},
        {"label": "Valid?", "shape": "diamond", "yes": "Process", "no": "Error"},
        {"label": "Process", "shape": "rectangle"},
        {"label": "Error", "shape": "rectangle"},
        {"label": "End", "shape": "oval"}
      ]
    """
    try:
        import graphviz

        dot = graphviz.Digraph(
            name=title,
            graph_attr={
                "rankdir": "TB",
                "splines": "ortho",
                "nodesep": "0.7",
                "ranksep": "0.9",
                "fontname": "Helvetica",
                "label": title,
                "labelloc": "t",
                "fontsize": "18",
            },
            node_attr={"fontname": "Helvetica", "fontsize": "13", "margin": "0.25,0.12"},
            edge_attr={"fontname": "Helvetica", "fontsize": "11", "color": "#555555"},
        )

        SHAPE_STYLE = {
            "oval":      {"shape": "oval",      "fillcolor": "#4DB6AC", "fontcolor": "white", "color": "#00796B"},
            "rectangle": {"shape": "rectangle", "fillcolor": "#42A5F5", "fontcolor": "white", "color": "#1565C0"},
            "diamond":   {"shape": "diamond",   "fillcolor": "#FFA726", "fontcolor": "white", "color": "#E65100",
                          "width": "1.8", "height": "1.0"},
        }

        # Register nodes
        id_map = {}
        for i, step in enumerate(steps):
            node_id = f"n{i}"
            label = step.get("label", f"Step {i}")
            shape_key = step.get("shape", "rectangle")
            style = SHAPE_STYLE.get(shape_key, SHAPE_STYLE["rectangle"])
            dot.node(node_id, label=label, style="filled", **style)
            id_map[label] = node_id

        # Draw edges: sequential by default, diamond uses yes/no labels
        for i, step in enumerate(steps):
            node_id = f"n{i}"
            shape_key = step.get("shape", "rectangle")

            if shape_key == "diamond":
                yes_label = step.get("yes", "")
                no_label = step.get("no", "")
                if yes_label and yes_label in id_map:
                    dot.edge(node_id, id_map[yes_label], label=" Yes",
                             color="#2E7D32", fontcolor="#2E7D32")
                if no_label and no_label in id_map:
                    dot.edge(node_id, id_map[no_label], label=" No",
                             color="#B71C1C", fontcolor="#B71C1C")
            else:
                # Connect to next non-referenced node
                if i + 1 < len(steps):
                    next_step = steps[i + 1]
                    next_label = next_step.get("label", f"Step {i+1}")
                    # Skip if next step is a yes/no target of a diamond
                    is_diamond_target = any(
                        s.get("shape") == "diamond" and
                        (s.get("yes") == next_label or s.get("no") == next_label)
                        for s in steps
                    )
                    if not is_diamond_target:
                        dot.edge(node_id, f"n{i+1}")

        fname = OUTPUT_DIR / f"flowchart_{uuid.uuid4().hex[:8]}"
        output_path = dot.render(
            filename=str(fname),
            format=output_format,
            cleanup=True,
            view=False,
        )
        return f"Flowchart saved at: {output_path}"

    except ImportError:
        return "Error: 'graphviz' not installed. Run: pip install graphviz (+ system graphviz binaries)"
    except Exception as e:
        return f"Error generating flowchart: {e}"


# ─────────────────────────────────────────────
#  6. CONCEPT MAP
# ─────────────────────────────────────────────

# ── layout ──────────────────────────────────

def _layout_force(nodes, edges, width=1200, height=800, iterations=250):
    if not nodes:
        return {}
    random.seed(42)
    pos = {n: [random.uniform(100, width - 100), random.uniform(80, height - 80)]
           for n in nodes}
    k = math.sqrt(width * height / max(len(nodes), 1)) * 0.55

    for step in range(iterations):
        disp = {n: [0.0, 0.0] for n in nodes}
        nlist = list(nodes)
        for i, u in enumerate(nlist):
            for v in nlist[i + 1:]:
                dx = pos[u][0] - pos[v][0]
                dy = pos[u][1] - pos[v][1]
                dist = max(math.hypot(dx, dy), 0.5)
                f = k * k / dist
                disp[u][0] += dx / dist * f
                disp[u][1] += dy / dist * f
                disp[v][0] -= dx / dist * f
                disp[v][1] -= dy / dist * f
        for u, v in edges:
            if u not in pos or v not in pos:
                continue
            dx = pos[u][0] - pos[v][0]
            dy = pos[u][1] - pos[v][1]
            dist = max(math.hypot(dx, dy), 0.5)
            f = dist * dist / k
            disp[u][0] -= dx / dist * f
            disp[u][1] -= dy / dist * f
            disp[v][0] += dx / dist * f
            disp[v][1] += dy / dist * f
        temp = k * max(0.05, 1 - step / iterations)
        for n in nodes:
            d = max(math.hypot(*disp[n]), 0.01)
            move = min(d, temp)
            pos[n][0] = max(80, min(width - 80,  pos[n][0] + disp[n][0] / d * move))
            pos[n][1] = max(60, min(height - 60, pos[n][1] + disp[n][1] / d * move))

    return {n: tuple(pos[n]) for n in nodes}


# ── regex extractor (no API) ─────────────────

_STOPWORDS_CM = {
    "the", "and", "for", "are", "was", "were", "been", "have", "has", "had",
    "this", "that", "with", "from", "they", "their", "which", "will", "would",
    "could", "should", "also", "more", "some", "such", "than", "then", "its",
    "can", "may", "not", "but", "all", "any", "one", "two", "use", "used",
    "using", "each", "into", "over", "out", "our", "you", "your", "about",
    "like", "just", "very", "both", "there", "these", "those", "when", "what",
    "who", "how", "why", "even", "only", "other", "another", "new", "many",
    "well", "here", "being", "make", "take", "get", "give", "know", "think",
}

_RELATION_PATTERNS = [
    (r"\b(\w+)\s+is\s+(?:a|an)\s+(\w+)\b",              "is a"),
    (r"\b(\w+)\s+are\s+(?:a|an)?\s*(\w+)\b",             "are"),
    (r"\b(\w+)\s+is\s+(?:part of|a part of)\s+(\w+)\b",  "part of"),
    (r"\b(\w+)\s+(?:uses?|using)\s+(\w+)\b",              "uses"),
    (r"\b(\w+)\s+enables?\s+(\w+)\b",                     "enables"),
    (r"\b(\w+)\s+(?:causes?|causing)\s+(\w+)\b",          "causes"),
    (r"\b(\w+)\s+requires?\s+(\w+)\b",                    "requires"),
    (r"\b(\w+)\s+produces?\s+(\w+)\b",                    "produces"),
    (r"\b(\w+)\s+(?:contains?|consisting of)\s+(\w+)\b",  "contains"),
    (r"\b(\w+)\s+(?:leads?|leading)\s+to\s+(\w+)\b",      "leads to"),
    (r"\b(\w+)\s+(?:includes?|including)\s+(\w+)\b",      "includes"),
    (r"\b(\w+)\s+(?:allows?|allowing)\s+(\w+)\b",         "allows"),
]


def _extract_simple(text: str):
    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())
    freq = defaultdict(int)
    for w in words:
        if w not in _STOPWORDS_CM:
            freq[w] += 1

    top = sorted(freq.items(), key=lambda x: -x[1])[:40]
    concepts = {}
    for w, c in top:
        if c >= 1:
            concepts[w] = {"label": w.title(), "weight": c, "type": "concept"}

    relations = []
    seen = set()
    tl = text.lower()
    for pattern, rel_label in _RELATION_PATTERNS:
        for m in re.finditer(pattern, tl):
            src, dst = m.group(1), m.group(2)
            if src in concepts and dst in concepts and src != dst:
                key = (src, dst)
                if key not in seen:
                    seen.add(key)
                    relations.append((src, rel_label, dst))

    sentences = re.split(r"[.!?\n]+", tl)
    clist = list(concepts.keys())
    for sent in sentences:
        present = [c for c in clist if re.search(r"\b" + re.escape(c) + r"\b", sent)]
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                key = (present[i], present[j])
                if key not in seen:
                    seen.add(key)
                    relations.append((present[i], "relates to", present[j]))

    return concepts, relations


# ── HTML renderer ────────────────────────────

_TYPE_COLORS = {
    "process":  ("#7c3aed", "#4c1d95"),
    "entity":   ("#2563eb", "#1e3a8a"),
    "system":   ("#0891b2", "#164e63"),
    "action":   ("#d97706", "#78350f"),
    "result":   ("#059669", "#064e3b"),
    "property": ("#db2777", "#831843"),
    "concept":  ("#6366f1", "#312e81"),
}

_HTML_TPL = """<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><title>Concept Map</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#07090f;font-family:'Segoe UI',system-ui,sans-serif;color:#e2e8f0;
     height:100vh;display:flex;flex-direction:column;overflow:hidden}
header{padding:10px 20px;background:#0e1118;border-bottom:1px solid #1e2535;
       display:flex;align-items:center;gap:14px;flex-wrap:wrap}
header h1{font-size:1rem;font-weight:700;color:#a78bfa}
.meta{font-size:.75rem;color:#4a5568}
#wrap{flex:1;overflow:hidden;position:relative;cursor:grab}
#wrap:active{cursor:grabbing}
svg{width:100%;height:100%;display:block}
.edge{stroke:#2d3748;stroke-width:1.4;fill:none;marker-end:url(#arr)}
.edge:hover,.edge.hi{stroke:#a78bfa;stroke-width:2.2}
.elabel{font-size:9px;fill:#4a5568;pointer-events:none;text-anchor:middle;dominant-baseline:middle}
.elabel.hi{fill:#c4b5fd}
.node-g{cursor:pointer}
.node-g:hover circle{filter:brightness(1.4) drop-shadow(0 0 10px #a78bfa99)}
.node-label{font-size:11px;fill:#f1f5f9;pointer-events:none;text-anchor:middle;
            dominant-baseline:middle;font-weight:600}
#tip{position:absolute;background:#0e1118;border:1px solid #2d3748;border-radius:8px;
     padding:8px 12px;font-size:.75rem;color:#cbd5e0;pointer-events:none;opacity:0;
     transition:opacity .12s;max-width:280px;line-height:1.6;z-index:99}
#tip b{color:#a78bfa}
#ctrl{position:absolute;bottom:14px;right:14px;display:flex;flex-direction:column;gap:5px}
#ctrl button{background:#0e1118;border:1px solid #2d3748;color:#e2e8f0;border-radius:6px;
             padding:5px 11px;cursor:pointer;font-size:.78rem}
#ctrl button:hover{background:#1e2535}
</style></head><body>
<header>
  <h1>&#x1F9E0; Concept Map</h1>
  <span class="meta">NODE_COUNT concepts &middot; EDGE_COUNT relations &middot;
    Scroll to zoom &middot; Drag to pan</span>
</header>
<div id="wrap">
  <svg id="svg" viewBox="0 0 SVG_W SVG_H">
    <defs>
      <marker id="arr" markerWidth="7" markerHeight="7" refX="5" refY="2.5" orient="auto">
        <path d="M0,0 L0,5 L7,2.5z" fill="#4a5568"/>
      </marker>
      GRADIENTS
    </defs>
    <g id="root">
      <g id="edges">EDGES_SVG</g>
      <g id="nodes">NODES_SVG</g>
    </g>
  </svg>
  <div id="tip"></div>
  <div id="ctrl">
    <button onclick="resetView()">&#x27F3; Reset</button>
    <button onclick="zoom(1.25)">&#xFF0B;</button>
    <button onclick="zoom(0.8)">&#xFF0D;</button>
  </div>
</div>
<script>
const svgEl=document.getElementById('svg'),root=document.getElementById('root'),
      tip=document.getElementById('tip');
let sc=1,tx=0,ty=0,drag=false,ox=0,oy=0;
function applyT(){root.setAttribute('transform',`translate(${tx},${ty})scale(${sc})`)}
svgEl.addEventListener('mousedown',e=>{drag=true;ox=e.clientX-tx;oy=e.clientY-ty});
window.addEventListener('mouseup',()=>drag=false);
window.addEventListener('mousemove',e=>{if(!drag)return;tx=e.clientX-ox;ty=e.clientY-oy;applyT()});
svgEl.addEventListener('wheel',e=>{
  e.preventDefault();
  const r=svgEl.getBoundingClientRect(),mx=e.clientX-r.left,my=e.clientY-r.top;
  const d=e.deltaY>0?0.88:1.14,ns=Math.min(4,Math.max(0.2,sc*d));
  tx=mx-(mx-tx)*(ns/sc);ty=my-(my-ty)*(ns/sc);sc=ns;applyT();
},{passive:false});
function resetView(){sc=1;tx=0;ty=0;applyT()}
function zoom(f){sc=Math.min(4,Math.max(0.2,sc*f));applyT()}
const nEls=document.querySelectorAll('.node-g'),eEls=document.querySelectorAll('.edge-g');
nEls.forEach(el=>{
  el.addEventListener('mouseenter',e=>{
    const id=el.dataset.id;
    eEls.forEach(eg=>{
      const a=eg.dataset.src===id||eg.dataset.dst===id;
      eg.querySelector('.edge').classList.toggle('hi',a);
      eg.querySelector('.elabel').classList.toggle('hi',a);
    });
    tip.style.opacity='1';tip.innerHTML=el.dataset.tip;
  });
  el.addEventListener('mousemove',e=>{tip.style.left=(e.clientX+16)+'px';tip.style.top=(e.clientY-12)+'px'});
  el.addEventListener('mouseleave',()=>{
    tip.style.opacity='0';
    eEls.forEach(eg=>{eg.querySelector('.edge').classList.remove('hi');eg.querySelector('.elabel').classList.remove('hi')});
  });
});
</script></body></html>"""


def _render_concept_map(concepts: dict, relations: list, output_path: str):
    W, H = 1200, 800
    node_ids = list(concepts.keys())
    edge_pairs = [(s, d) for s, _, d in relations if s in concepts and d in concepts]
    pos = _layout_force(node_ids, edge_pairs, W, H)
    nw = {n: concepts[n].get("weight", 1) for n in node_ids}

    def r_of(n): return max(26, min(56, 20 + nw.get(n, 1) * 3))
    def gid(t): return f"g_{t}"

    grads = []
    for t, (c1, c2) in _TYPE_COLORS.items():
        grads.append(
            f'<radialGradient id="{gid(t)}" cx="35%" cy="35%" r="65%">'
            f'<stop offset="0%" stop-color="{c1}"/>'
            f'<stop offset="100%" stop-color="{c2}"/>'
            f'</radialGradient>'
        )

    edges_parts = []
    for src, rel, dst in relations:
        if src not in pos or dst not in pos:
            continue
        x1, y1 = pos[src]; x2, y2 = pos[dst]
        dx, dy = x2 - x1, y2 - y1
        dist = max(math.hypot(dx, dy), 1)
        rs, rd = r_of(src), r_of(dst)
        sx2, sy2 = x1 + dx / dist * rs, y1 + dy / dist * rs
        ex2, ey2 = x2 - dx / dist * (rd + 7), y2 - dy / dist * (rd + 7)
        mx, my = (sx2 + ex2) / 2, (sy2 + ey2) / 2
        qx, qy = mx - (dy / dist) * 20, my + (dx / dist) * 20
        lbl = rel[:24] + ("..." if len(rel) > 24 else "")
        edges_parts.append(
            f'<g class="edge-g" data-src="{src}" data-dst="{dst}">'
            f'<path class="edge" d="M{sx2:.1f},{sy2:.1f} Q{qx:.1f},{qy:.1f} {ex2:.1f},{ey2:.1f}"/>'
            f'<text class="elabel" x="{qx:.1f}" y="{qy:.1f}">{lbl}</text></g>'
        )

    nodes_parts = []
    for n in sorted(node_ids, key=lambda x: nw.get(x, 1)):
        if n not in pos:
            continue
        x, y = pos[n]; r = r_of(n)
        nt = concepts[n].get("type", "concept")
        lbl = concepts[n].get("label", n.replace("_", " ").title())
        out_edges = [(rl, d) for s, rl, d in relations if s == n]
        in_edges  = [(rl, s) for s, rl, d in relations if d == n]
        tip_lines = [f"<b>{lbl}</b>", f"<i style='color:#718096'>type: {nt}</i>"]
        for rl, d in out_edges[:6]:
            tip_lines.append(f"&rarr; {rl} &rarr; <b>{concepts.get(d,{}).get('label',d)}</b>")
        for rl, s in in_edges[:6]:
            tip_lines.append(f"<b>{concepts.get(s,{}).get('label',s)}</b> &rarr; {rl} &rarr; here")
        tip_html = "<br/>".join(tip_lines).replace('"', "&quot;")

        max_ch = max(8, int(r / 5.2))
        wds = lbl.split(); lines2, cur = [], ""
        for w in wds:
            if len(cur) + len(w) + 1 <= max_ch:
                cur = (cur + " " + w).strip()
            else:
                if cur: lines2.append(cur)
                cur = w
        if cur: lines2.append(cur)
        lines2 = lines2[:3]
        th = len(lines2) * 13; sdy = -(th / 2) + 6
        tspans = "".join(
            f'<tspan x="0" dy="{sdy + i*13:.0f}">{l}</tspan>'
            for i, l in enumerate(lines2)
        )
        nodes_parts.append(
            f'<g class="node-g" data-id="{n}" data-label="{lbl}" data-tip="{tip_html}" '
            f'transform="translate({x:.1f},{y:.1f})">'
            f'<circle r="{r}" fill="url(#{gid(nt)})" stroke="#cbd5e040" stroke-width="1.2"/>'
            f'<text class="node-label">{tspans}</text></g>'
        )

    html = (_HTML_TPL
            .replace("NODE_COUNT", str(len(node_ids)))
            .replace("EDGE_COUNT", str(len(edge_pairs)))
            .replace("SVG_W", str(W)).replace("SVG_H", str(H))
            .replace("GRADIENTS", "\n      ".join(grads))
            .replace("EDGES_SVG", "\n".join(edges_parts))
            .replace("NODES_SVG", "\n".join(nodes_parts)))

    Path(output_path).write_text(html, encoding="utf-8")


@server.tool(
    name="generate_concept_map",
    description=(
        "Build an interactive concept-map HTML from input text. "
        "Extracts key concepts and relationships using NLP patterns. "
        "Returns the saved file path."
    ),
)
async def generate_concept_map(text: str) -> str:
    """Build an interactive concept map from text."""
    try:
        concepts, relations = _extract_simple(text)
        if not concepts:
            return "Error: No meaningful concepts found. Try longer or richer text."

        filename = OUTPUT_DIR / f"concept_map_{uuid.uuid4().hex[:8]}.html"
        _render_concept_map(concepts, relations, str(filename))
        return (
            f"Concept map saved at: {filename} "
            f"({len(concepts)} concepts, {len(relations)} relations)"
        )
    except Exception as e:
        return f"Error generating concept map: {e}"


# ─────────────────────────────────────────────

def main():
    server.run(transport="stdio")


if __name__ == "__main__":
    asyncio.run(main())
