"""Interactive visionOS-style Spatial Job Landscape builder and HTML renderer."""

from __future__ import annotations

import json
from typing import Any

from ui.helpers import format_salary_range, format_source_label, score_tier

INDIA_LOCATION_TERMS = (
    "india",
    "bengaluru",
    "bangalore",
    "pune",
    "hyderabad",
    "mumbai",
    "delhi",
    "gurugram",
    "noida",
    "chennai",
)


def build_spatial_nodes(
    matches: list[dict[str, Any]],
    one_skill_away: list[dict[str, Any]],
    saved_jobs: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Merge matched and one-skill-away jobs into normalized spatial nodes."""
    saved_keys = set((saved_jobs or {}).keys())
    merged: dict[int, dict[str, Any]] = {}

    for item in [*matches, *one_skill_away]:
        jid = int(item["job_id"])
        existing = merged.get(jid)
        if existing is None or (item.get("one_skill_away") and not existing.get("one_skill_away")):
            merged[jid] = item

    nodes: list[dict[str, Any]] = []
    for item in merged.values():
        jid = int(item["job_id"])
        final_score = float(item.get("final_score", 0.0))
        search_score = max(0.0, min(1.0, float(item.get("search_score", 0.0))))
        skill_overlap = max(0.0, min(1.0, float(item.get("skill_overlap", 0.0))))
        score_label, accent = score_tier(final_score)

        company = str(item.get("company") or "").strip()
        location = str(item.get("location") or "").strip()
        remote = bool(item.get("remote"))
        loc_lower = location.lower()
        is_india_remote = remote or any(term in loc_lower for term in INDIA_LOCATION_TERMS)

        source_label = format_source_label(item.get("source"))
        if company and f"· {company}".lower() in source_label.lower():
            source_label = source_label.split("·", 1)[0].strip()

        url = str(item.get("url") or "").strip()
        safe_url = url if url.startswith(("http://", "https://")) else ""

        nodes.append(
            {
                "job_id": jid,
                "title": str(item.get("title") or "Untitled role"),
                "company": company or "Unknown company",
                "location": "Remote" if remote and not location else (location or ("Remote" if remote else "Unspecified")),
                "remote": remote,
                "seniority": str(item.get("seniority") or "mid").capitalize(),
                "source": source_label,
                "salary": format_salary_range(
                    item.get("salary_min"),
                    item.get("salary_max"),
                    location=location,
                    source=item.get("source"),
                ),
                "overlap_pct": round(skill_overlap * 100.0, 1),
                "search_pct": round(search_score * 100.0, 1),
                "final_pct": int(round(max(0.0, min(1.0, final_score)) * 100)),
                "score_label": score_label,
                "accent": accent,
                "matched_skills": [str(s) for s in (item.get("matched_skills") or [])[:8]],
                "missing_skills": [str(s) for s in (item.get("missing_skills") or [])[:8]],
                "one_skill_away": str(item.get("one_skill_away") or ""),
                "is_india_remote": is_india_remote,
                "is_saved": str(jid) in saved_keys,
                "url": safe_url,
            }
        )

    nodes.sort(key=lambda n: (n["final_pct"], n["overlap_pct"], n["search_pct"]), reverse=True)
    return nodes


def render_spatial_map_html(nodes: list[dict[str, Any]], resume_skills: list[str] | None = None) -> str:
    """Return a self-contained HTML5 visionOS-style interactive Spatial Job Map."""
    payload = json.dumps(
        {"nodes": nodes, "resume_skills": [str(s) for s in (resume_skills or [])[:15]]}
    ).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: transparent;
    font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    color: #F8FAFC;
    user-select: none;
  }}
  .sv-shell {{
    position: relative;
    width: 100%;
    height: 520px;
    border-radius: 24px;
    overflow: hidden;
    background:
      radial-gradient(620px 340px at 18% 20%, rgba(99, 102, 241, 0.24), transparent 70%),
      radial-gradient(520px 300px at 82% 78%, rgba(16, 185, 129, 0.16), transparent 70%),
      linear-gradient(160deg, rgba(15, 23, 42, 0.88) 0%, rgba(6, 10, 24, 0.94) 100%);
    border: 1px solid rgba(255, 255, 255, 0.16);
    box-shadow:
      0 24px 60px rgba(2, 6, 23, 0.65),
      inset 0 1px 0 rgba(255, 255, 255, 0.22);
  }}
  .sv-pointer-glow {{
    position: absolute;
    inset: 0;
    pointer-events: none;
    background: radial-gradient(360px circle at var(--mx, 50%) var(--my, 50%), rgba(129, 140, 248, 0.16), transparent 70%);
    transition: opacity 0.2s ease;
  }}
  canvas {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    cursor: grab;
  }}
  canvas:active {{ cursor: grabbing; }}
  .sv-topbar {{
    position: absolute;
    top: 14px;
    left: 14px;
    right: 14px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
    pointer-events: none;
    z-index: 5;
  }}
  .sv-glass-dock {{
    pointer-events: auto;
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 5px 8px;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.56);
    backdrop-filter: blur(22px) saturate(180%);
    -webkit-backdrop-filter: blur(22px) saturate(180%);
    border: 1px solid rgba(255, 255, 255, 0.16);
    box-shadow: 0 10px 26px rgba(2, 6, 23, 0.45), inset 0 1px 0 rgba(255, 255, 255, 0.18);
  }}
  .sv-pill {{
    border: 1px solid transparent;
    background: transparent;
    color: #CBD5E1;
    font-size: 12px;
    font-weight: 600;
    padding: 5px 11px;
    border-radius: 999px;
    cursor: pointer;
    transition: all 0.18s ease;
  }}
  .sv-pill:hover {{
    color: #FFFFFF;
    background: rgba(255, 255, 255, 0.08);
  }}
  .sv-pill.active {{
    color: #FFFFFF;
    background: rgba(99, 102, 241, 0.34);
    border-color: rgba(165, 180, 252, 0.55);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.28);
  }}
  .sv-zoom-btn {{
    width: 28px;
    height: 28px;
    padding: 0;
    border-radius: 999px;
    border: 1px solid rgba(255, 255, 255, 0.14);
    background: rgba(255, 255, 255, 0.06);
    color: #E2E8F0;
    font-size: 14px;
    font-weight: 700;
    cursor: pointer;
  }}
  .sv-zoom-btn:hover {{
    background: rgba(255, 255, 255, 0.16);
  }}
  .sv-legend {{
    position: absolute;
    left: 14px;
    bottom: 14px;
    pointer-events: none;
    z-index: 4;
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 11px;
    color: #CBD5E1;
    background: rgba(15, 23, 42, 0.56);
    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
    border: 1px solid rgba(255, 255, 255, 0.14);
    display: flex;
    align-items: center;
    gap: 12px;
  }}
  .sv-dot {{
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    margin-right: 5px;
    vertical-align: middle;
  }}
  .sv-inspector {{
    position: absolute;
    right: 14px;
    bottom: 14px;
    width: min(335px, calc(100% - 28px));
    padding: 14px 16px;
    border-radius: 20px;
    background: rgba(15, 23, 42, 0.72);
    backdrop-filter: blur(28px) saturate(190%);
    -webkit-backdrop-filter: blur(28px) saturate(190%);
    border: 1px solid rgba(255, 255, 255, 0.2);
    box-shadow: 0 22px 48px rgba(2, 6, 23, 0.7), inset 0 1px 0 rgba(255, 255, 255, 0.24);
    z-index: 6;
    user-select: text;
  }}
  .sv-ins-top {{
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 8px;
    margin-bottom: 6px;
  }}
  .sv-ins-title {{ font-size: 14px; font-weight: 700; color: #F8FAFC; line-height: 1.3; }}
  .sv-ins-sub {{ font-size: 12px; color: #94A3B8; margin-bottom: 8px; }}
  .sv-ins-badge {{
    font-size: 11px;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
    white-space: nowrap;
  }}
  .sv-ins-row {{ font-size: 11px; color: #CBD5E1; margin: 6px 0 4px; text-transform: uppercase; letter-spacing: 0.05em; }}
  .sv-chips {{ display: flex; flex-wrap: wrap; gap: 4px; margin-bottom: 6px; }}
  .sv-chip {{
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 999px;
    border: 1px solid rgba(255,255,255,0.16);
    background: rgba(255,255,255,0.07);
    color: #E2E8F0;
  }}
  .sv-chip.match {{ background: rgba(16,185,129,0.16); color: #6EE7B7; border-color: rgba(16,185,129,0.38); }}
  .sv-chip.miss {{ background: rgba(245,158,11,0.16); color: #FCD34D; border-color: rgba(245,158,11,0.38); }}
  .sv-ins-foot {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-top: 8px;
    padding-top: 8px;
    border-top: 1px solid rgba(255, 255, 255, 0.12);
    font-size: 11px;
    color: #94A3B8;
  }}
  .sv-link {{
    display: inline-block;
    padding: 5px 12px;
    border-radius: 999px;
    background: rgba(99, 102, 241, 0.35);
    border: 1px solid rgba(165, 180, 252, 0.55);
    color: #FFFFFF;
    text-decoration: none;
    font-size: 11px;
    font-weight: 600;
  }}
  .sv-link:hover {{ background: rgba(99, 102, 241, 0.55); }}
</style>
</head>
<body>
<div class="sv-shell" id="shell">
  <div class="sv-pointer-glow"></div>
  <canvas id="canvas"></canvas>

  <div class="sv-topbar">
    <div class="sv-glass-dock" id="filters">
      <button class="sv-pill active" data-filter="all">All Nodes</button>
      <button class="sv-pill" data-filter="osa">1-Skill Away</button>
      <button class="sv-pill" data-filter="top">Match ≥ 70%</button>
      <button class="sv-pill" data-filter="india">India / Remote</button>
    </div>
    <div class="sv-glass-dock">
      <button class="sv-zoom-btn" id="zoomOut" title="Zoom out">−</button>
      <button class="sv-zoom-btn" id="zoomReset" title="Reset view">◎</button>
      <button class="sv-zoom-btn" id="zoomIn" title="Zoom in">+</button>
    </div>
  </div>

  <div class="sv-legend">
    <span><span class="sv-dot" style="background:#10B981;"></span>≥75% Match</span>
    <span><span class="sv-dot" style="background:#6366F1;"></span>55–74%</span>
    <span><span class="sv-dot" style="background:#F59E0B;"></span>&lt;55%</span>
    <span>◎ Gold Ring = 1-Skill-Away · Drag to pan · Scroll to zoom</span>
  </div>

  <div class="sv-inspector" id="inspector" style="display:none;"></div>
</div>

<script>
const DATA = {payload};
const shell = document.getElementById("shell");
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");
const inspector = document.getElementById("inspector");

let activeFilter = "all";
let zoom = 1.0;
let panX = 0;
let panY = 0;
let dragging = false;
let dragMoved = false;
let lastX = 0;
let lastY = 0;
let hoveredId = null;
let selectedId = DATA.nodes.length ? DATA.nodes[0].job_id : null;

// Assign deterministic spatial spread offsets so identical coordinates remain distinct orbs
const spreadNodes = DATA.nodes.map((n, idx) => {{
  const angle = idx * 2.39996;
  const ring = 2.2 * Math.sqrt((idx % 5) + 0.5);
  return {{
    ...n,
    dx: Math.cos(angle) * ring,
    dy: Math.sin(angle) * ring,
  }};
}});

function getFiltered() {{
  return spreadNodes.filter((n) => {{
    if (activeFilter === "osa") return Boolean(n.one_skill_away);
    if (activeFilter === "top") return n.final_pct >= 70;
    if (activeFilter === "india") return n.is_india_remote;
    return true;
  }});
}}

function worldToScreen(n, w, h) {{
  const padL = 72;
  const padR = 56;
  const padT = 76;
  const padB = 64;
  const plotW = Math.max(200, w - padL - padR);
  const plotH = Math.max(180, h - padT - padB);
  const cx = padL + (n.overlap_pct / 100) * plotW;
  const cy = padT + (1 - n.search_pct / 100) * plotH;
  const sx = w / 2 + (cx - w / 2 + n.dx) * zoom + panX;
  const sy = h / 2 + (cy - h / 2 + n.dy) * zoom + panY;
  const r = Math.max(10, Math.min(22, 8 + (n.final_pct / 100) * 14)) * Math.sqrt(zoom);
  return {{ sx, sy, r }};
}}

function resizeCanvas() {{
  const rect = shell.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = rect.width * dpr;
  canvas.height = rect.height * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}}

function draw() {{
  const w = shell.clientWidth;
  const h = shell.clientHeight;
  ctx.clearRect(0, 0, w, h);

  const padL = 72, padR = 56, padT = 76, padB = 64;
  const plotW = Math.max(200, w - padL - padR);
  const plotH = Math.max(180, h - padT - padB);

  // Subtle spatial coordinate grid lines
  ctx.strokeStyle = "rgba(148, 163, 184, 0.11)";
  ctx.lineWidth = 1;
  ctx.font = "11px Inter, sans-serif";
  ctx.fillStyle = "rgba(148, 163, 184, 0.72)";

  for (let i = 0; i <= 4; i++) {{
    const t = i / 4;
    const gx = w / 2 + (padL + t * plotW - w / 2) * zoom + panX;
    const gy = h / 2 + (padT + t * plotH - h / 2) * zoom + panY;
    ctx.beginPath();
    ctx.moveTo(gx, 52);
    ctx.lineTo(gx, h - 46);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(42, gy);
    ctx.lineTo(w - 20, gy);
    ctx.stroke();

    ctx.fillText(`${{Math.round(t * 100)}}%`, gx - 10, h - 48);
    ctx.fillText(`${{((1 - t) * 1.0).toFixed(2)}}`, 12, gy + 4);
  }}

  // Axis captions
  ctx.fillStyle = "rgba(203, 213, 225, 0.65)";
  ctx.fillText("SKILL OVERLAP →", w / 2 - 52, h - 48);
  ctx.save();
  ctx.translate(18, h / 2 + 42);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("SEARCH RELEVANCE →", 0, 0);
  ctx.restore();

  const visible = getFiltered();

  // Draw gentle spatial constellation lines between top anchor and visible orbs
  if (visible.length > 1) {{
    const anchor = worldToScreen(visible[0], w, h);
    ctx.strokeStyle = "rgba(129, 140, 248, 0.12)";
    ctx.lineWidth = 1;
    visible.slice(1, 8).forEach((n) => {{
      const p = worldToScreen(n, w, h);
      ctx.beginPath();
      ctx.moveTo(anchor.sx, anchor.sy);
      ctx.lineTo(p.sx, p.sy);
      ctx.stroke();
    }});
  }}

  visible.forEach((n) => {{
    const {{ sx, sy, r }} = worldToScreen(n, w, h);
    const isSel = n.job_id === selectedId;
    const isHov = n.job_id === hoveredId;

    // Outer glow aura
    const glowR = isSel || isHov ? r * 2.4 : r * 1.6;
    const grad = ctx.createRadialGradient(sx, sy, r * 0.2, sx, sy, glowR);
    grad.addColorStop(0, `${{n.accent}}66`);
    grad.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = grad;
    ctx.beginPath();
    ctx.arc(sx, sy, glowR, 0, Math.PI * 2);
    ctx.fill();

    // Optional gold ring for 1-skill-away roles
    if (n.one_skill_away) {{
      ctx.strokeStyle = "rgba(252, 211, 77, 0.85)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(sx, sy, r + 4, 0, Math.PI * 2);
      ctx.stroke();
    }}

    // Translucent glass orb fill + specular highlight
    ctx.fillStyle = isSel || isHov ? n.accent : `${{n.accent}}CC`;
    ctx.beginPath();
    ctx.arc(sx, sy, r, 0, Math.PI * 2);
    ctx.fill();

    ctx.strokeStyle = isSel ? "#FFFFFF" : "rgba(255, 255, 255, 0.55)";
    ctx.lineWidth = isSel ? 2.2 : 1.1;
    ctx.stroke();

    // Specular glare dot inside orb
    ctx.fillStyle = "rgba(255, 255, 255, 0.48)";
    ctx.beginPath();
    ctx.arc(sx - r * 0.3, sy - r * 0.3, Math.max(2, r * 0.22), 0, Math.PI * 2);
    ctx.fill();

    // Score text inside orb + concise company label
    ctx.fillStyle = "#04111D";
    ctx.font = "bold 10px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(`${{n.final_pct}}`, sx, sy + 0.5);

    ctx.fillStyle = isSel || isHov ? "#FFFFFF" : "rgba(226, 232, 240, 0.84)";
    ctx.font = isSel || isHov ? "600 11px Inter, sans-serif" : "500 10px Inter, sans-serif";
    ctx.fillText(n.company.slice(0, 18), sx, sy + r + 13);
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
  }});

  if (!visible.length) {{
    ctx.fillStyle = "rgba(203, 213, 225, 0.8)";
    ctx.font = "14px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("No nodes match this filter view.", w / 2, h / 2);
    ctx.textAlign = "left";
  }}
}}

function renderInspector(node) {{
  if (!node) {{
    inspector.style.display = "none";
    return;
  }}
  inspector.style.display = "block";
  inspector.replaceChildren();

  const top = document.createElement("div");
  top.className = "sv-ins-top";
  const titleEl = document.createElement("div");
  titleEl.className = "sv-ins-title";
  titleEl.textContent = node.title;
  const badge = document.createElement("span");
  badge.className = "sv-ins-badge";
  badge.style.background = `${{node.accent}}28`;
  badge.style.color = node.accent;
  badge.style.border = `1px solid ${{node.accent}}88`;
  badge.textContent = node.score_label;
  top.append(titleEl, badge);

  const sub = document.createElement("div");
  sub.className = "sv-ins-sub";
  const subParts = [node.company, node.location, node.seniority, node.source];
  if (node.salary) subParts.push(node.salary);
  sub.textContent = subParts.join(" · ");

  inspector.append(top, sub);

  const addChips = (label, items, cls) => {{
    const row = document.createElement("div");
    row.className = "sv-ins-row";
    row.textContent = label;
    const box = document.createElement("div");
    box.className = "sv-chips";
    if (!items.length) {{
      const s = document.createElement("span");
      s.className = "sv-chip";
      s.textContent = "none";
      box.appendChild(s);
    }} else {{
      items.slice(0, 6).forEach((skill) => {{
        const s = document.createElement("span");
        s.className = `sv-chip ${{cls}}`;
        s.textContent = skill;
        box.appendChild(s);
      }});
    }}
    inspector.append(row, box);
  }};

  addChips("Matched Skills", node.matched_skills, "match");
  addChips(node.one_skill_away ? `1-Skill-Away (${{node.one_skill_away}})` : "Missing Skills", node.missing_skills, "miss");

  const foot = document.createElement("div");
  foot.className = "sv-ins-foot";
  const stats = document.createElement("span");
  stats.textContent = `Overlap ${{Math.round(node.overlap_pct)}}% · Search ${{(node.search_pct / 100).toFixed(2)}} · #${{node.job_id}}`;
  foot.appendChild(stats);

  if (node.url && /^https?:\\/\\//i.test(node.url)) {{
    const link = document.createElement("a");
    link.className = "sv-link";
    link.href = node.url;
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    link.textContent = "Apply ↗";
    foot.appendChild(link);
  }}
  inspector.appendChild(foot);
}}

function hitTest(mx, my) {{
  const w = shell.clientWidth, h = shell.clientHeight;
  const visible = getFiltered();
  for (let i = visible.length - 1; i >= 0; i--) {{
    const n = visible[i];
    const {{ sx, sy, r }} = worldToScreen(n, w, h);
    const dist = Math.hypot(mx - sx, my - sy);
    if (dist <= r + 6) return n;
  }}
  return null;
}}

shell.addEventListener("mousemove", (e) => {{
  const rect = shell.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  shell.style.setProperty("--mx", `${{mx}}px`);
  shell.style.setProperty("--my", `${{my}}px`);

  if (dragging) {{
    const dx = e.clientX - lastX;
    const dy = e.clientY - lastY;
    if (Math.hypot(dx, dy) > 2) dragMoved = true;
    panX += dx;
    panY += dy;
    lastX = e.clientX;
    lastY = e.clientY;
    draw();
    return;
  }}

  const hit = hitTest(mx, my);
  const nextHover = hit ? hit.job_id : null;
  if (nextHover !== hoveredId) {{
    hoveredId = nextHover;
    canvas.style.cursor = hit ? "pointer" : "grab";
    draw();
  }}
}});

canvas.addEventListener("mousedown", (e) => {{
  dragging = true;
  dragMoved = false;
  lastX = e.clientX;
  lastY = e.clientY;
}});

window.addEventListener("mouseup", (e) => {{
  if (!dragging) return;
  dragging = false;
  if (!dragMoved) {{
    const rect = shell.getBoundingClientRect();
    const hit = hitTest(e.clientX - rect.left, e.clientY - rect.top);
    if (hit) {{
      selectedId = hit.job_id;
      renderInspector(hit);
      draw();
    }}
  }}
}});

canvas.addEventListener("wheel", (e) => {{
  e.preventDefault();
  const delta = e.deltaY < 0 ? 1.12 : 0.89;
  zoom = Math.max(0.65, Math.min(2.6, zoom * delta));
  draw();
}}, {{ passive: false }});

document.querySelectorAll("#filters .sv-pill").forEach((btn) => {{
  btn.addEventListener("click", () => {{
    document.querySelectorAll("#filters .sv-pill").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    activeFilter = btn.dataset.filter;
    const visible = getFiltered();
    if (!visible.some((n) => n.job_id === selectedId)) {{
      selectedId = visible.length ? visible[0].job_id : null;
      renderInspector(visible.find((n) => n.job_id === selectedId) || null);
    }}
    draw();
  }});
}});

document.getElementById("zoomIn").addEventListener("click", () => {{ zoom = Math.min(2.6, zoom * 1.18); draw(); }});
document.getElementById("zoomOut").addEventListener("click", () => {{ zoom = Math.max(0.65, zoom * 0.84); draw(); }});
document.getElementById("zoomReset").addEventListener("click", () => {{ zoom = 1.0; panX = 0; panY = 0; draw(); }});

window.addEventListener("resize", resizeCanvas);
renderInspector(spreadNodes.find((n) => n.job_id === selectedId) || null);
resizeCanvas();
</script>
</body>
</html>"""
