"""PhishGuard V18.3: read-only Jarvis suggestions alongside the existing V18.2 UI.

This wrapper does NOT replace the V18.2 implementation or mutate model/datasets.
The AI CSV is untrusted review-assistance data: no auto-approval, no outgoing
network, no execution of links; its labels are never treated as training truth.

Run: python -u ml/src/review_ui_v18_3.py --check
     python -u ml/src/review_ui_v18_3.py --serve --port 8768
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import re
from collections import Counter
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

import prepare_v18_verified_training as v18
import review_ui_v18_2 as original

AI_PATH = v18.V18 / "ai_review_proposals.csv"
AI_FIELDS = (
    "candidate_id", "url", "label", "group_key", "label_status",
    "source_id", "source_reference", "source_license", "reviewer",
    "review_date", "evidence_kind", "evidence_reference", "evidence_note",
    "confidence",
)
MAX_AI_BYTES = 3_000_000


def load_ai(path: Path, queue: list[dict]) -> dict[str, dict]:
    """Check every proposal matches an immutable V18/V18.1 candidate, by ID, URL and group."""
    if not path.exists():
        return {}
    if (path.is_symlink() or not path.is_file() or path.resolve().parent != v18.V18.resolve()
            or path.stat().st_size > MAX_AI_BYTES):
        raise ValueError("Jarvis CSV must be a regular, bounded file in the local V18 folder")
    available = {q["candidate_id"]: q for q in queue}
    if len(available) != len(queue):
        raise ValueError("Duplicate candidate IDs in existing review queue")
    mapped = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != AI_FIELDS:
            raise ValueError("Jarvis CSV has unexpected columns or order")
        for row in reader:
            if None in row or set(row) != set(AI_FIELDS):
                raise ValueError("Malformed Jarvis CSV row")
            cid, url, group = row["candidate_id"], row["url"], row["group_key"]
            if not original.HEX_ID.fullmatch(cid) or cid in mapped:
                raise ValueError("Invalid/duplicate candidate ID in Jarvis proposals")
            if (cid not in available or url != available[cid]["url"]
                    or group != available[cid]["group_key"]
                    or hashlib.sha256(url.encode("utf-8")).hexdigest() != cid):
                raise ValueError("Jarvis proposal does not match the immutable candidate queue")
            label, status, confidence = row["label"], row["label_status"], row["confidence"]
            if label not in {"", "0", "1"} or confidence not in {"high", "medium", "low"}:
                raise ValueError("Unexpected Jarvis label or confidence")
            if label and status != "ai_proposed_unverified":
                raise ValueError("AI labels must be marked unverified")
            if not label and status != "unverified":
                raise ValueError("Unclassified AI candidates must remain unverified")
            if row["reviewer"] and row["reviewer"] != "jarvis_ai":
                raise ValueError("Unexpected AI reviewer identity")
            if row["review_date"]:
                try:
                    reviewed = date.fromisoformat(row["review_date"])
                except ValueError as exc:
                    raise ValueError("Invalid AI review date") from exc
                if reviewed > date.today():
                    raise ValueError("AI review date cannot be in the future")
            if (len(row["evidence_note"]) > 2500 or len(row["evidence_reference"]) > 1024
                    or any(len(row[k]) > 4096 for k in AI_FIELDS)):
                raise ValueError("Oversized data in Jarvis CSV")
            if label:
                if (row["evidence_kind"] not in v18.EVIDENCE_KINDS
                        or len(row["evidence_note"].strip()) < 25
                        or not row["evidence_reference"].strip()):
                    raise ValueError("Labeled Jarvis proposal lacks documented evidence")
                if ((label == "0" and row["evidence_kind"] == "corroborated_abuse_report")
                        or (label == "1" and row["evidence_kind"] == "first_party_content")):
                    raise ValueError("AI evidence kind conflicts with proposed label")
                try:
                    ref = urlsplit(row["evidence_reference"])
                    valid_ref = (ref.scheme in {"http", "https"} and bool(ref.hostname)
                                 and ref.username is None and ref.password is None
                                 and not any(ord(ch) < 33 for ch in row["evidence_reference"]))
                except (ValueError, UnicodeError):
                    valid_ref = False
                if not valid_ref:
                    raise ValueError("Invalid AI evidence reference")
            # Keep only review-assistance content. Do not copy AI reviewer into human review.
            mapped[cid] = {
                "label": label, "confidence": confidence, "label_status": status,
                "evidence_kind": row["evidence_kind"],
                "evidence_reference": row["evidence_reference"],
                "evidence_note": row["evidence_note"],
                "review_date": row["review_date"],
            }
            if len(mapped) > v18.MAX_TOTAL:
                raise ValueError("Jarvis CSV exceeds review queue cap")
    return mapped


class JarvisStore(original.ReviewStore):
    def __init__(self, proposals_file: Path = AI_PATH):
        super().__init__()
        self.proposals_file = proposals_file

    def ai_proposals(self, queue: list[dict]) -> dict[str, dict]:
        return load_ai(self.proposals_file, queue)

    def stats(self) -> dict:
        with self.lock:
            result = super().stats()
            queue, _, _ = self.load()
            proposals = self.ai_proposals(queue)
            counts = Counter(p["label"] for p in proposals.values())
            result["ai"] = {
                "available": self.proposals_file.exists(), "matched": len(proposals),
                "benign_proposed": counts["0"], "phishing_proposed": counts["1"],
                "unclassified": counts[""], "missing_proposals": len(queue) - len(proposals),
                "approved_by_ai": 0,
            }
            return result

    def items(self, *, status: str, batch: str, search: str, offset: int) -> dict:
        with self.lock:
            result = super().items(status=status, batch=batch, search=search, offset=offset)
            queue, _, _ = self.load()
            proposals = self.ai_proposals(queue)
            for item in result["items"]:
                item["ai_proposal"] = proposals.get(item["candidate_id"])
            return result


def extend_page(page: str) -> str:
    """Add a read-only proposal panel and an explicit, never-auto-saving draft action."""
    replacements = [
        ("PhishGuard · V18.2 Review", "PhishGuard · V18.3 Review"),
        ("🛡 PhishGuard AI · V18.2", "🛡 PhishGuard AI · V18.3"),
        ("Revisión manual con evidencias · uso local",
         "Revisión humana asistida por propuestas de IA · uso local"),
        ("</p><hr>\n<div class=\"grid\">", '''</p><hr>
<section id="aiPanel" class="notice" hidden aria-label="Propuesta no verificada de Jarvis">
  <h2>Propuesta de Jarvis — NO verificada</h2>
  <p><strong id="aiDecision"></strong> · <span id="aiConfidence"></span></p>
  <p><small>Referencia declarada:</small> <code id="aiEvidence" class="wrap"></code></p>
  <p id="aiNote" class="wrap"></p>
  <p><small>La IA no ha aprobado ninguna etiqueta. Comprueba personalmente la evidencia
  antes de registrar una revisión humana. No se visitan enlaces automáticamente.</small></p>
  <button id="copyAi" type="button">Usar como borrador (sin guardar)</button>
</section>
<div class="grid">'''),
        ("text('claim',record.source_claim||'Sin etiqueta');",
         "text('claim',record.source_claim||'Sin etiqueta');showAi(record);"),
        ("function currentReview(clear){", '''function showAi(record){
  const p=record.ai_proposal;
  el('aiPanel').hidden=!p;
  if(!p)return;
  text('aiDecision',p.label==='0'?'Legítima (0)':p.label==='1'?'Phishing (1)':'Sin clasificar');
  text('aiConfidence','Confianza declarada: '+p.confidence);
  text('aiEvidence',p.evidence_reference||'Sin referencia');
  text('aiNote',p.evidence_note||'Sin evidencia suficiente');
  el('copyAi').disabled=!['0','1'].includes(p.label)||record.status!=='unreviewed';
}
el('copyAi').addEventListener('click',()=>{
  const p=selected?.ai_proposal;
  if(!p||!['0','1'].includes(p.label)||selected.status!=='unreviewed')return;
  if(!confirm('Esto solo rellenará un borrador. ¿Has comprobado personalmente la evidencia?'))return;
  fill('decision',p.label==='0'?'benign':'phishing');
  fill('kind',p.evidence_kind);
  fill('evidenceRef',p.evidence_reference);
  fill('note',p.evidence_note);
  fill('reviewer','');fill('date','');
  text('saveMessage','Borrador completado; verifica fuentes, añade tu identidad y fecha antes de guardar.');
});
function currentReview(clear){'''),
        ("async function refreshStats(){const data=await api('/api/stats');",
         "async function refreshStats(){const data=await api('/api/stats');"),
        ("<div class=\"panel\"><section class=\"card\">",
         '''<p id="aiSummary" class="wrap" aria-live="polite">Propuestas de Jarvis: sin comprobar</p>
<div class="panel"><section class="card">'''),
        ("text('countGroups',data.approved_distinct_groups||0);}",
         '''text('countGroups',data.approved_distinct_groups||0);
  const a=data.ai||{};
  text('aiSummary',a.available
    ? `Jarvis: ${a.matched} propuestas vinculadas · ${a.benign_proposed} legítimas · ${a.phishing_proposed} phishing · ${a.unclassified} sin clasificar · ${a.missing_proposals} sin propuesta. Ninguna aprobada automáticamente.`
    : 'No se encontró ai_review_proposals.csv (la revisión manual sigue disponible).');}'''),
    ]
    for old, new in replacements:
        if page.count(old) != 1:
            raise ValueError("Unexpected V18.2 UI source; cannot safely apply V18.3 patch")
        page = page.replace(old, new, 1)
    return page


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--check", action="store_true", help="Validate queue and unverified AI CSV")
    modes.add_argument("--serve", action="store_true", help="Serve read-only Jarvis sidecar with V18.2 UI")
    parser.add_argument("--port", type=int, default=original.DEFAULT_PORT)
    args = parser.parse_args(argv)
    store = JarvisStore()
    result = store.stats()
    ai = result["ai"]
    print(f"V18.3 READY: {result['queue_size']} original candidates; "
          f"{ai['matched']} AI proposals matched, {ai['benign_proposed']} proposed benign, "
          f"{ai['phishing_proposed']} proposed phishing, {ai['unclassified']} unclassified.", flush=True)
    print("No model trained, no original queue rewritten, no AI approvals, no URLs fetched.", flush=True)
    if args.check:
        return
    if not 1024 <= args.port <= 65535:
        parser.error("Port must be 1024..65535")
    original.PAGE = extend_page(original.PAGE)
    with original.ReviewServer((original.HOST, args.port), store) as server:
        print(f"Open manually: http://{original.HOST}:{server.server_port}/", flush=True)
        print("Use Ctrl+C to stop; AI sidecar remains read-only.", flush=True)
        try:
            server.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
