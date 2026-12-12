"""Build docs/venues.md and docs/venues.html from the deep venue-survey workflow.

python docs/venue_survey/build.py   (run from research/uw_thruster_denoising)
Inputs, all in this folder:
  deep.json      venue records from the venue-deep-survey workflow (venues, missing, corrections)
  notify.json    author-decision dates from the venue-notification-dates workflow
  places.json    city of each event, hand-normalized from the survey's edition text
  template.html  page layout; the data is injected at /*DATA*/, /*GROUPS*/ and /*QUARTERS*/
"""
import html
import json
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
R = json.load(open(HERE / "deep.json"))
V = R["venues"] + R["missing"]

GROUPS = [
    ("ocean", "Ocean engineering and underwater acoustics"),
    ("speech", "Speech and audio signal processing"),
    ("acoustics", "Acoustics society meetings"),
    ("robotics", "Robotics"),
    ("student", "Student and undergraduate"),
    ("journals", "Journals and special issues"),
]
AREA = {"geoscience": "ocean", "audio": "speech", "array": "speech"}

# Duplicates found by the critic (keep the first-named row).
DROP = {"ASA Fall 2027", "ASA Best Student Paper Awards", "NCUR 2027/2028", "SURPS", "RoboSub 2027", "ISOPE-2027"}
# Placeholder event windows the critic flagged: drop the bar, keep the text.
NO_EVENT = {"WUWNet'27", "BtS 2027", "ISOPE-2027 / ISOPE-2028"}
EST_EVENT = {"OSM 2028"}
STATUS = {"Acoustics '27": "unverified", "POMA": "unverified", "URTC 2027": "unverified",
          "RoboSub 2027 TDR": "unverified", "JOE SI UT2027": "unverified"}
CATCH = {c["n"]: c["value"] for c in R["corrections"] if c["field"] == "catch"}
NCUR_FIX = {"NCUR 2028": ("2028-03-29", "2028-03-31")}

QUARTERS = [
    {"n": "Winter", "a": "2027-01-04", "b": "2027-03-19", "k": "t"}, {"n": "Spring", "a": "2027-03-29", "b": "2027-06-09", "k": "t"},
    {"n": "Summer", "a": "2027-06-21", "b": "2027-08-14", "k": "s"}, {"n": "Autumn", "a": "2027-09-20", "b": "2027-12-10", "k": "t"},
    {"n": "Winter", "a": "2028-01-03", "b": "2028-03-17", "k": "t"}, {"n": "Spring", "a": "2028-03-27", "b": "2028-06-07", "k": "t"},
]


def group(x):
    a = x["area"].split()[0].strip(" /").lower()
    a = AREA.get(a, a)
    if x["kind"].lower().startswith(("journal", "letters", "special")) and a != "student":
        return "journals"
    return a if a in dict(GROUPS) else "journals"


def when(a, b):
    if not a:
        return ""
    b = b or a
    if any(a <= q["b"] and b >= q["a"] for q in QUARTERS if q["k"] == "t"):
        return "t"
    if any(a <= q["b"] and b >= q["a"] for q in QUARTERS):
        return "s"
    return "b"


PLACES = json.load(open(HERE / "places.json"))
THEME = {"ocean": "ocean", "speech": "speech/audio", "acoustics": "acoustics", "robotics": "robotics", "student": "student", "journals": "journal"}
rows, seen = [], set()
for x in V:
    n = x["n"]
    if x["status"] == "refuted" or n in DROP or n in seen:
        continue
    seen.add(n)
    es, ee, ese = x["event_start"], x["event_end"], x["event_est"]
    if n in NO_EVENT:
        es = ee = None
    if n in EST_EVENT:
        ese = True
    if n in NCUR_FIX:
        es, ee = NCUR_FIX[n]
    g = group(x)
    if g == "journals" and x["kind"].lower().startswith(("journal", "letters")):
        es = ee = None
    rows.append({
        "id": "".join(c for c in n.lower() if c.isalnum()), "n": n, "pl": PLACES.get(n, "online" if g == "journals" else "TBA"), "th": THEME[g], "full": x["full"], "g": g, "k": x["kind"],
        "e": x["edition"], "dtxt": x["deadline_text"], "f": x["format"], "why": CATCH.get(n, x["catch"]), "fit": x["fit"],
        "s": STATUS.get(n, x["status"]), "u": x["url"], "dl": x["deadline"], "dle": x["deadline_est"],
        "es": es, "ee": ee, "ese": bool(ese), "w": when(es, ee), "df": x["difficulty"],
        "rate": f"~{x['rate_pct']:g}%" if x.get("rate_pct") is not None else "", "acc": x["acceptance"],
        "arch": x["archival"], "dual": x["dual_submission"], "cost": x["student_cost"], "inp": x["in_person"], "src": x["sources"],
    })
NOTIFY = json.load(open(HERE / "notify.json")) if (HERE / "notify.json").exists() else {}
CYCLES = [f"{y}-{m:02d}-01" for y, ms in ((2027, range(1, 6)), (2027, range(10, 13)), (2028, range(1, 6))) for m in ms]
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
def grant(nt, es):
    """UAR Conference Grant: apply on a cycle date (1st, Oct-May) with acceptance in hand, before the conference starts."""
    if not es:
        return "", "No conference date yet."
    if not nt:
        return "?", "Decision date unknown."
    ok = [c for c in CYCLES if nt <= c < es]
    if not ok:
        return "no", "No UAR cycle between the decision and the conference (no summer cycle; last is 1 May)."
    c = ok[0]
    lab = f"1 {MON[int(c[5:7]) - 1]} {c[:4]}"
    from datetime import date
    gap = (date.fromisoformat(es) - date.fromisoformat(c)).days
    if gap < 45:
        return "tight", f"Only cycle is {lab}, {gap} days before the conference; funds arrive after it."
    return "ok", f"Apply {lab} (first cycle after the decision)" + (f"; later cycles until {MON[int(ok[-1][5:7]) - 1]} {ok[-1][:4]}" if len(ok) > 1 else "") + "."
for r in rows:
    k = NOTIFY.get(r["n"], {})
    r["nt"], r["nte"], r["ntxt"] = k.get("notify"), bool(k.get("notify_est")), k.get("notify_text", "")
    r["gr"], r["grt"] = grant(r["nt"], r["es"])
rows.sort(key=lambda r: (r["dl"] or r["es"] or "9999", -r["fit"]))
counts = {k: sum(1 for r in rows if r["s"] == k) for k in ("confirmed", "corrected", "unverified")}
print(len(rows), "venues", counts)

W = {"t": "in a quarter", "s": "summer quarter", "b": "between quarters", "": ""}
cell = lambda v: str(v or "").replace("|", "/").replace("\n", " ")
md = ["# Where to send the thruster-noise paper: venue survey", "",
      f"Compiled 2026-12-10 by a 21-agent search: six discovery sweeps, a deep check of every venue against its official site, and a completeness critic. {len(rows)} venues: {counts['confirmed']} confirmed on an official page, {counts['corrected']} corrected, {counts['unverified']} unverified (usually dates inferred from the previous edition). Refuted venues and duplicates are dropped.",
      "", "Fit is 1-5 for this paper. Difficulty is 1-5 from the acceptance rate (1 = almost all accepted, 3 = about 40-60%, 5 = under 25%). 'When held' compares the event with Stanford's quarters. 'UAR grant' applies the Stanford UAR Conference Grant timing rule: the application needs the acceptance in hand on a monthly cycle date (the 1st, October to May, no summer cycle) before the conference starts; 'tight' means the only usable cycle is under 45 days before the conference. Interactive version: `venues.html`."]
for gk, gname in GROUPS:
    g = [r for r in rows if r["g"] == gk]
    if not g:
        continue
    g.sort(key=lambda r: (-r["fit"], r["dl"] or "9999"))
    md += ["", f"## {gname}", "", "| Fit | Venue | Deadline | Decision | UAR grant | Held | When | Difficulty | Acceptance | Archival / dual submission | Student cost | Catch | Status |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in g:
        held = (f"{r['es']} to {r['ee'] or r['es']}" + (" (est.)" if r["ese"] else "")) if r["es"] else ""
        dl = (r["dl"] + (" (est.)" if r["dle"] else "")) if r["dl"] else cell(r["dtxt"])[:60]
        nt = (r["nt"] + (" (est.)" if r["nte"] else "")) if r["nt"] else ""
        md.append(f"| {r['fit']} | [{cell(r['n'])}]({r['u']}) | {dl} | {nt} | {r['gr'] or ''}: {cell(r['grt'])} | {held} | {W[r['w']]} | {r['df']} | {cell(r['acc'])} | {cell(r['arch'])} {cell(r['dual'])} | {cell(r['cost'])} | {cell(r['why'])} | {r['s']} |")
(ROOT / "docs" / "venues.md").write_text("\n".join(md) + "\n")

js = lambda o: json.dumps(o).replace("</", "<\\/")
tpl = (HERE / "template.html").read_text()
out = (tpl.replace("/*DATA*/", js(rows)).replace("/*GROUPS*/", js(GROUPS)).replace("/*QUARTERS*/", js(QUARTERS))
       .replace("<!--COUNTS-->", html.escape(f"{len(rows)} venues")))
(ROOT / "docs" / "venues.html").write_text(out)
