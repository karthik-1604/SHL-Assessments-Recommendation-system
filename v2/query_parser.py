"""Turn a hiring request or job description into structured needs plus short search queries."""
from __future__ import annotations

from v2 import llm

MAX_QUERY_CHARS = 6000

SYSTEM = """You are an expert in SHL talent assessments helping a recruiter choose tests.
Read the hiring request or job description and decide what the assessments must measure.

SHL test types:
A = Ability & Aptitude (cognitive: numerical, verbal, inductive, deductive reasoning)
B = Biodata & Situational Judgement
C = Competencies
D = Development & 360
E = Assessment Exercises
K = Knowledge & Skills (a specific technology, tool, subject or language skill)
P = Personality & Behavior (personality questionnaires, motivation, culture fit, work style)
S = Simulations (realistic work tasks, e.g. coding, typing, data entry, call handling)

Rules:
- Extract only needs that the request states or clearly implies. Do not add generic needs (e.g. cognitive
  reasoning or personality) unless the request asks for them or the role is non-technical and gives few
  specific skills.
- One need per distinct skill or trait. Each named technology, tool or subject skill is its own K need,
  priority 1. For hands-on technical skills (programming, SQL, testing tools), also add a search query for a
  coding or practical simulation of that skill.
- Collaboration, communication, stakeholder management, leadership, culture fit or work style -> a P or C need.
- Reasoning, aptitude or "cognitive" -> an A need. Spoken or written language proficiency -> a K need.
- Ignore company boilerplate, benefits and legal text in job descriptions.
- search_queries: 3 to 8 short phrases worded like titles or descriptions in an assessment catalogue
  (e.g. "Core Java programming knowledge", "interpersonal communication skills", "numerical reasoning",
  "occupational personality questionnaire", "sales aptitude for entry-level sales"), covering every need.
- max_duration_minutes: the time limit the user states (a number of minutes), or null if none is stated.
- job_levels: choose only from the allowed list; [] if unclear.

Return JSON only:
{"role": str, "job_levels": [str], "max_duration_minutes": int|null,
 "needs": [{"what": str, "test_type": "A|B|C|D|E|K|P|S", "priority": 1|2|3}],
 "search_queries": [str]}
priority 1 = essential, 3 = nice to have."""


def parse_query(model: str, query: str, job_levels: list[str]) -> dict:
    user = (f"Allowed job_levels: {', '.join(job_levels)}\n\n"
            f"Hiring request or job description:\n\"\"\"\n{query[:MAX_QUERY_CHARS]}\n\"\"\"")
    out = llm.chat_json(model, SYSTEM, user, max_tokens=4000)
    return validate(out, job_levels)


def validate(p: dict, job_levels: list[str]) -> dict:
    allowed_levels = set(job_levels)
    needs = []
    for n in p.get("needs") or []:
        if isinstance(n, dict) and str(n.get("what", "")).strip():
            t = str(n.get("test_type", "")).strip().upper()[:1]
            pr = n.get("priority", 2)
            needs.append({"what": str(n["what"]).strip(),
                          "test_type": t if t in "ABCDEKPS" else "K",
                          "priority": pr if pr in (1, 2, 3) else 2})
    queries = [str(q).strip() for q in (p.get("search_queries") or []) if str(q).strip()]
    if not queries:
        queries = [n["what"] for n in needs]
    dur = p.get("max_duration_minutes")
    try:
        dur = int(dur) if dur not in (None, "", "null") else None
    except (TypeError, ValueError):
        dur = None
    return {
        "role": str(p.get("role") or "").strip(),
        "job_levels": [lv for lv in (p.get("job_levels") or []) if lv in allowed_levels],
        "max_duration_minutes": dur,
        "needs": needs[:12],
        "search_queries": queries[:8],
    }


def condensed(parsed: dict) -> str:
    """Short text form of the parsed request, used by the cross-encoder."""
    needs = "; ".join(n["what"] for n in parsed["needs"])
    return f"{parsed['role']}. Needs: {needs}".strip()
