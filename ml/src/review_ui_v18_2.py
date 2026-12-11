"""PhishGuard V18.2: local-only manual evidence review UI for V18 + V18.1.

Runs an HTTP server ONLY on 127.0.0.1. No outbound connections, URL visits,
DNS lookups, label inference, model scoring, TRAIN/VALIDATION/TEST access.

Source queues and fingerprints remain immutable. Human review CSVs are updated
with validation, version checks, atomic replacement and a private backup per save.
The external evidence is an analyst's documented claim, NOT verified truth.

Usage: python -u ml/src/review_ui_v18_2.py --check
       python -u ml/src/review_ui_v18_2.py --serve --port 8768
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import hmac
import io
import json
import os
import re
import secrets
import threading
from collections import Counter
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import prepare_v18_verified_training as v18
import expand_v18_review_queue as v181

HOST = "127.0.0.1"
DEFAULT_PORT = 8768
MAX_POST_BYTES = 8192
PAGE_SIZE = 15
MAX_SEARCH = 160
HEX_ID = re.compile(r"^[0-9a-f]{64}$")
ALLOWED_DECISIONS = {"", "benign", "phishing", "reject"}


class ReviewConflict(ValueError):
    """The review changed since the user loaded it; never overwrite it."""


def row_version(record: dict) -> str:
    body = json.dumps(record, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def csv_bytes(records: list[dict]) -> bytes:
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=v18.REVIEW_FIELDS, extrasaction="raise", lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return output.getvalue().encode("utf-8")


def make_review(candidate_id: str, data: dict) -> dict:
    if not isinstance(data, dict):
        raise ValueError("Invalid review payload")
    if data.get("candidate_id") != candidate_id:
        raise ValueError("Candidate ID mismatch")
    if set(data) != {"candidate_id", "expected_version", "decision", "reviewer",
                     "review_date", "evidence_kind", "evidence_reference", "evidence_note"}:
        raise ValueError("Unexpected or missing review fields")
    if not isinstance(data["expected_version"], str) or not HEX_ID.fullmatch(data["expected_version"]):
        raise ValueError("Invalid revision token")
    for key in v18.REVIEW_FIELDS:
        if not isinstance(data[key], str) or len(data[key]) > (2500 if key == "evidence_note" else 1024):
            raise ValueError(f"Invalid or oversized {key}")
    decision = data["decision"].strip().lower()
    if decision not in ALLOWED_DECISIONS:
        raise ValueError("Unknown decision")
    row = {k: (data[k].strip() if k != "candidate_id" else data[k]) for k in v18.REVIEW_FIELDS}
    row["decision"] = decision
    # A reset must be explicit, not retain hidden evidence metadata.
    if not decision and any(row[k] for k in v18.REVIEW_FIELDS if k not in {"candidate_id", "decision"}):
        raise ValueError("Clearing a review requires all evidence fields to be blank")
    v18.validate_review(row)
    return row


class ReviewStore:
    """One-process writer with optimistic concurrency for hand-edited CSVs."""

    def __init__(self) -> None:
        self.lock = threading.RLock()

    def load(self) -> tuple[list[dict], list[dict], dict]:
        queue, reviews, context = v181.load_combined()
        if len(queue) != len(reviews) or len(queue) > v18.MAX_TOTAL:
            raise ValueError("Candidate/review count mismatch")
        v18.join_reviews(queue, reviews, v18.queue_fingerprint(queue))
        return queue, reviews, context

    def stats(self) -> dict:
        with self.lock:
            queue, reviews, context = self.load()
            _, result = v18.join_reviews(queue, reviews, v18.queue_fingerprint(queue))
            result.update({"existing_v18_rows": context["base_count"],
                           "new_v18_1_rows": context["new_count"],
                           "new_v18_1_groups": context["new_groups"]})
            return result

    def items(self, *, status: str, batch: str, search: str, offset: int) -> dict:
        if status not in {"all", "unreviewed", "benign", "phishing", "reject"}:
            raise ValueError("Unknown status filter")
        if batch not in {"all", "v18", "v18.1"}:
            raise ValueError("Unknown batch filter")
        if not isinstance(search, str) or len(search) > MAX_SEARCH or any(ord(x) < 32 for x in search):
            raise ValueError("Invalid search filter")
        if not isinstance(offset, int) or offset < 0 or offset > 100_000:
            raise ValueError("Invalid pagination offset")
        with self.lock:
            queue, reviews, context = self.load()
            filter_text = search.casefold()
            n0 = context["base_count"]
            filtered = []
            for i, (q, r) in enumerate(zip(queue, reviews)):
                current = v18.validate_review(r)
                part = "v18" if i < n0 else "v18.1"
                if status != "all" and status != current:
                    continue
                if batch != "all" and batch != part:
                    continue
                if filter_text and filter_text not in q["url"].casefold() and filter_text not in q["group_key"].casefold():
                    continue
                filtered.append({
                    "candidate_id": q["candidate_id"], "url": q["url"],
                    "group_key": q["group_key"], "batch": part,
                    "candidate_source": q["candidate_source"],
                    "source_reference": q["source_reference"],
                    "source_license": q["source_license"],
                    "source_claim": q["source_claim"],
                    "source_label_status": q["source_label_status"],
                    "status": current, "review": r, "expected_version": row_version(r),
                })
            return {"total": len(filtered), "offset": offset,
                    "limit": PAGE_SIZE, "items": filtered[offset:offset + PAGE_SIZE]}

    def save(self, data: dict) -> dict:
        cid = data.get("candidate_id") if isinstance(data, dict) else None
        if not isinstance(cid, str) or not HEX_ID.fullmatch(cid):
            raise ValueError("Invalid candidate ID")
        proposed = make_review(cid, data)
        with self.lock:
            queue, reviews, context = self.load()
            matches = [i for i, row in enumerate(queue) if row["candidate_id"] == cid]
            if len(matches) != 1:
                raise ValueError("Candidate does not exist in immutable queue")
            idx = matches[0]
            previous = reviews[idx]
            if not hmac.compare_digest(data["expected_version"], row_version(previous)):
                raise ReviewConflict("Review changed since you loaded it. Reload before editing.")
            if previous == proposed:
                return {"status": "unchanged", "review": previous, "expected_version": row_version(previous)}
            target = v18.REVIEWS if idx < context["base_count"] else v181.NEW_REVIEWS
            if target.is_symlink() or not target.is_file() or target.resolve().parent != v18.V18.resolve():
                raise ValueError("Review CSV file must stay in the local V18 data folder")
            # Keep original bytes for conflict detection and for recoverable backup.
            previous_bytes = target.read_bytes()
            reviews[idx] = proposed
            v18.join_reviews(queue, reviews, v18.queue_fingerprint(queue))
            current_batch = reviews[:context["base_count"]] if idx < context["base_count"] else reviews[context["base_count"]:]
            replacement = csv_bytes(current_batch)
            if target.read_bytes() != previous_bytes:
                raise ReviewConflict("CSV was edited externally. Reload before saving.")
            backup_dir = target.parent / "review_backups"
            if backup_dir.is_symlink():
                raise ValueError("Backup directory cannot be a symlink")
            backup_dir.mkdir(mode=0o700, exist_ok=True)
            suffix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + secrets.token_hex(4)
            backup = backup_dir / f"{target.name}.{suffix}.bak"
            temp = target.parent / f".{target.name}.{secrets.token_hex(12)}.partial"
            try:
                with backup.open("xb") as output:
                    output.write(previous_bytes)
                    output.flush()
                    os.fsync(output.fileno())
                # Must refuse an external edit made during backup creation.
                if target.read_bytes() != previous_bytes:
                    raise ReviewConflict("CSV changed externally during the save; no overwrite")
                with temp.open("xb") as output:
                    output.write(replacement)
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(temp, target)
            finally:
                temp.unlink(missing_ok=True)
            return {"status": "saved", "review": proposed,
                    "expected_version": row_version(proposed)}


# Inline local assets have no CDN or external requests. Candidate URLs are only
# inserted with textContent, never innerHTML, href, image, iframe or fetch target.
PAGE = r'''<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="csrf-token" content="__TOKEN__"><title>PhishGuard · V18.2 Review</title>
<style nonce="__NONCE__">
:root{color-scheme:dark;font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;background:#0b0f1b;color:#e6e9f2}*{box-sizing:border-box}
body{margin:0}header{padding:20px 24px;border-bottom:1px solid #29334c;background:#121b2c;display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
h1{font-size:23px;margin:0}header p{margin:2px 0;color:#aab8d0}.tag{border:1px solid #4f6184;border-radius:20px;padding:5px 12px;color:#c1ceec}
main{max-width:1380px;margin:0 auto;padding:24px}.notice{background:#292719;border:1px solid #6f5c29;border-radius:10px;padding:12px 16px;color:#f1dfab;margin-bottom:16px}
.metrics{display:grid;grid-template-columns:repeat(4,minmax(110px,1fr));gap:12px;margin:16px 0}.metric{border:1px solid #303d57;background:#131d2e;border-radius:11px;padding:14px}.metric b{font-size:25px;display:block}.metric small{color:#aab8d0}
.controls{display:flex;gap:12px;flex-wrap:wrap;align-items:end;margin:18px 0}.field{display:flex;flex-direction:column;gap:5px;flex:1;min-width:140px}label{color:#bfcce5;font-size:13px}
input,textarea,select{width:100%;background:#0d1524;border:1px solid #384663;color:#f3f5ff;border-radius:7px;padding:9px;font:inherit}input:focus,textarea:focus,select:focus{outline:2px solid #7d86f2}button{border:1px solid #546788;background:#273a59;color:white;border-radius:8px;padding:9px 14px;cursor:pointer;font:inherit}button:hover{background:#395579}button:disabled{opacity:.5;cursor:default}
.primary{background:#6462d6}.primary:hover{background:#7978ed}.danger{background:#683038}.danger:hover{background:#80424b}
.panel{display:grid;grid-template-columns:minmax(320px,45%) minmax(390px,55%);gap:14px}.card{background:#111b2b;border:1px solid #2e3b55;border-radius:12px;min-width:0;padding:14px}h2{font-size:17px;margin:0 0 12px}
.row{width:100%;text-align:left;background:#101b2c;display:block;margin:6px 0;border:1px solid #283855}.row:focus,.row.selected{border-color:#9c9bfb;background:#202d48}.row small{color:#9eafcc}.wrap{overflow-wrap:anywhere;word-break:break-word}.url{font-family:Consolas,ui-monospace,monospace;font-size:13px;color:#c9d8fa;white-space:pre-wrap}
.badge{font-size:12px;border:1px solid #566887;border-radius:5px;padding:2px 6px;margin-left:8px}.pagination{display:flex;justify-content:space-between;gap:10px;align-items:center;margin-top:12px}
.grid{display:grid;grid-template-columns:1fr 1fr;gap:12px}.wide{grid-column:1/-1}.message{min-height:28px;color:#b9f1ca;margin-top:10px}.error{color:#ffc4c4}.buttons{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px}
hr{border:0;border-top:1px solid #344057;margin:16px 0}code{color:#cfd8f9}@media(max-width:850px){.panel{grid-template-columns:1fr}.metrics{grid-template-columns:repeat(2,1fr)}.grid{grid-template-columns:1fr}}
</style></head><body>
<header><div><h1>🛡 PhishGuard AI · V18.2</h1><p>Revisión manual con evidencias · uso local</p></div><div class="tag">Solo 127.0.0.1 · Sin solicitudes externas</div></header>
<main><div class="notice"><strong>⚠️ Precaución:</strong> las URLs no están verificadas. No abras enlaces sospechosos en tu navegador principal. La herramienta NO visita las URLs ni valida sus etiquetas. Las referencias y URLs aparecen únicamente como texto. Comprueba las evidencias con procedimientos seguros.</div>
<section class="metrics" aria-label="Resumen"><div class="metric"><b id="countAll">—</b><small>Candidatas</small></div><div class="metric"><b id="countPending">—</b><small>Sin revisar</small></div><div class="metric"><b id="countApproved">—</b><small>Revisiones documentadas</small></div><div class="metric"><b id="countGroups">—</b><small>Grupos aprobados</small></div></section>
<div class="controls"><div class="field"><label for="filterStatus">Estado</label><select id="filterStatus"><option value="all">Todos</option><option value="unreviewed">Pendiente</option><option value="benign">Revisado como legítimo</option><option value="phishing">Revisado como phishing</option><option value="reject">Rechazado</option></select></div>
<div class="field"><label for="filterBatch">Lote</label><select id="filterBatch"><option value="all">V18 + V18.1</option><option value="v18">V18</option><option value="v18.1">V18.1</option></select></div>
<div class="field"><label for="filterSearch">Buscar URL o grupo (local)</label><input id="filterSearch" maxlength="160" placeholder="Ej. documentación, dominio..."></div><button id="refresh">Actualizar</button></div>
<div class="panel"><section class="card"><h2>Cola de revisión <small id="shown"></small></h2><div id="results" aria-live="polite"></div><div class="pagination"><button id="prev">← Anteriores</button><span id="pages">—</span><button id="next">Siguientes →</button></div></section>
<section class="card"><h2>Revisión y evidencia</h2><div id="empty">Selecciona una URL para revisar su procedencia y registrar una decisión.</div>
<div id="editor" hidden><p><strong>URL candidata (texto, no enlace)</strong></p><pre class="url wrap" id="fullUrl"></pre><p><small>Grupo: </small><code class="wrap" id="group"></code><br><small>Origen: </small><span class="wrap" id="origin"></span><br><small>Referencia declarada: </small><code class="wrap" id="ref"></code><br><small>Derechos declarados: </small><span class="wrap" id="license"></span><br><small>Etiqueta de la fuente (NO verificada): </small><span id="claim"></span></p><hr>
<div class="grid"><div class="field"><label for="decision">Decisión humana</label><select id="decision"><option value="">Sin revisar</option><option value="benign">Legítima (con evidencia)</option><option value="phishing">Phishing (con evidencia)</option><option value="reject">Rechazar / no concluyente</option></select></div>
<div class="field"><label for="reviewer">Revisor</label><input id="reviewer" maxlength="120" autocomplete="off" placeholder="Identificador del analista"></div>
<div class="field"><label for="date">Fecha de revisión</label><input id="date" type="date"></div><div class="field"><label for="kind">Tipo de evidencia</label><select id="kind"><option value="">Selecciona evidencia...</option><option value="first_party_content">Contenido de primera parte contrastado</option><option value="corroborated_abuse_report">Reporte de abuso contrastado</option><option value="manual_documented">Análisis manual documentado</option></select></div>
<div class="field wide"><label for="evidenceRef">Referencia de evidencia (HTTP/HTTPS; no se abre)</label><input id="evidenceRef" maxlength="1024" placeholder="https://..." autocomplete="off"></div><div class="field wide"><label for="note">Justificación (mín. 25 caracteres para aprobaciones)</label><textarea id="note" rows="5" maxlength="2500" placeholder="Explica cómo verificaste la etiqueta y qué fuente lo respalda."></textarea></div></div>
<div class="buttons"><button class="primary" id="save">Guardar revisión</button><button class="danger" id="clear">Dejar sin revisar</button></div><div id="saveMessage" class="message" role="status"></div>
</div></section></div></main>
<script nonce="__NONCE__">
'use strict';
const token = document.querySelector('meta[name="csrf-token"]').content;
const el = id => document.getElementById(id);
let offset = 0, selected = null, total = 0, items = [];
async function api(path, body) {
  const method = body === undefined ? 'GET' : 'POST';
  const opts = {method,cache:'no-store',credentials:'omit',headers:{'X-PhishGuard-Token':token}};
  if (body !== undefined) {opts.headers['Content-Type']='application/json';opts.body=JSON.stringify(body);}
  const res=await fetch(path,opts), data=await res.json();
  if(!res.ok) throw new Error(data.error||'Error local');return data;
}
function text(id,value){el(id).textContent=String(value??'');}
function statusText(status){return {unreviewed:'Pendiente',benign:'Legítima (revisada)',phishing:'Phishing (revisado)',reject:'Rechazada'}[status]||status;}
function newOption(tag,cls,val){const n=document.createElement(tag);if(cls)n.className=cls;n.textContent=val;return n;}
async function refreshStats(){const data=await api('/api/stats');text('countAll',data.queue_size);text('countPending',data.reviews.unreviewed||0);text('countApproved',data.approved_total||0);text('countGroups',data.approved_distinct_groups||0);}
async function refreshItems(){
  const q = new URLSearchParams({status:el('filterStatus').value,batch:el('filterBatch').value,search:el('filterSearch').value,offset:String(offset)});
  const data=await api('/api/items?'+q);items=data.items;total=data.total;
  text('shown','· '+total+' coincidencias');text('pages',total?`${offset+1}–${Math.min(offset+data.limit,total)} / ${total}`:'0 resultados');
  el('prev').disabled=offset===0;el('next').disabled=offset+data.limit>=total;
  const area=el('results');area.replaceChildren();
  if(!items.length){area.appendChild(newOption('p','','No hay resultados con este filtro.'));return;}
  for(const record of items){
    const btn=newOption('button','row'+(record.candidate_id===selected?.candidate_id?' selected':''),'');
    const domain=newOption('strong','wrap',record.group_key);btn.appendChild(domain);
    btn.appendChild(newOption('span','badge',statusText(record.status)));
    btn.appendChild(newOption('div','url wrap',record.url));
    btn.appendChild(newOption('small','',record.batch+' · '+record.candidate_source));
    btn.addEventListener('click',()=>selectRecord(record));area.appendChild(btn);
  }
}
function fill(id,val){el(id).value=val??'';}
function selectRecord(record){
  selected=record;el('empty').hidden=true;el('editor').hidden=false;text('fullUrl',record.url);
  text('group',record.group_key);text('origin',record.candidate_source+' · '+record.batch);
  text('ref',record.source_reference);text('license',record.source_license);
  text('claim',record.source_claim||'Sin etiqueta');
  for(const [id,key] of [['decision','decision'],['reviewer','reviewer'],['date','review_date'],['kind','evidence_kind'],['evidenceRef','evidence_reference'],['note','evidence_note']])fill(id,record.review[key]);
  text('saveMessage','');
  const marked=document.querySelectorAll('.row');marked.forEach(b=>b.classList.remove('selected'));
}
function currentReview(clear){
  if(!selected)throw new Error('Selecciona una candidata.');
  const decision=clear?'':el('decision').value;
  const obj={candidate_id:selected.candidate_id,expected_version:selected.expected_version,decision,
    reviewer:clear?'':el('reviewer').value,review_date:clear?'':el('date').value,
    evidence_kind:clear?'':el('kind').value,evidence_reference:clear?'':el('evidenceRef').value,
    evidence_note:clear?'':el('note').value};return obj;
}
async function save(clear=false){
  if(!selected)return;
  if(clear&&!confirm('¿Seguro que quieres quitar la revisión y su evidencia? Se guardará una copia local de seguridad.'))return;
  const body=currentReview(clear);if(!body.decision&&!clear&&[body.reviewer,body.review_date,body.evidence_kind,body.evidence_reference,body.evidence_note].some(Boolean))throw new Error('Para dejar sin revisar usa el botón específico.');
  const result=await api('/api/review',body);text('saveMessage',result.status==='saved'?'Guardado. Copia de seguridad local creada.':'Sin cambios.');
  selected=null;el('empty').hidden=false;el('editor').hidden=true;await refreshStats();await refreshItems();
}
async function guard(fn){try{await fn();}catch(e){const area=el('editor').hidden?'results':'saveMessage';text(area,'Error: '+e.message);el(area).classList.add('error');}}
for(const id of ['filterStatus','filterBatch'])el(id).addEventListener('change',()=>guard(async()=>{offset=0;await refreshItems();}));
let searchTimeout;el('filterSearch').addEventListener('input',()=>{clearTimeout(searchTimeout);searchTimeout=setTimeout(()=>guard(async()=>{offset=0;await refreshItems();}),300);});
el('refresh').addEventListener('click',()=>guard(async()=>{await refreshStats();await refreshItems();}));
el('prev').addEventListener('click',()=>guard(async()=>{offset=Math.max(0,offset-15);await refreshItems();}));
el('next').addEventListener('click',()=>guard(async()=>{offset+=15;await refreshItems();}));
el('save').addEventListener('click',()=>guard(()=>save(false)));
el('clear').addEventListener('click',()=>guard(()=>save(true)));
guard(async()=>{await refreshStats();await refreshItems();});
</script></body></html>'''


def html_page(token: str, nonce: str) -> bytes:
    if not re.fullmatch(r"[a-f0-9]{64}", token) or not re.fullmatch(r"[a-f0-9]{32}", nonce):
        raise ValueError("Invalid security token")
    return PAGE.replace("__TOKEN__", token).replace("__NONCE__", nonce).encode("utf-8")


class ReviewServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address: tuple[str, int], store: ReviewStore | None = None):
        if address[0] != HOST:
            raise ValueError("Review UI may bind only to 127.0.0.1")
        self.store = store or ReviewStore()
        self.token = secrets.token_hex(32)
        super().__init__(address, ReviewHandler)


class ReviewHandler(BaseHTTPRequestHandler):
    server: ReviewServer

    def log_message(self, fmt, *args):
        # Never log URL search queries, raw candidate URLs or evidence text.
        pass

    def _security_headers(self, *, nonce: str | None = None):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        csp = ("default-src 'none'; script-src 'nonce-" + nonce + "'; style-src 'nonce-" + nonce +
               "'; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'; "
               "object-src 'none'; img-src 'none'") if nonce else ("default-src 'none'; frame-ancestors 'none'")
        self.send_header("Content-Security-Policy", csp)

    def _respond(self, status: int, data: bytes, content_type: str, *, nonce: str | None = None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self._security_headers(nonce=nonce)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _json(self, code: int, value: dict):
        body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._respond(code, body, "application/json; charset=utf-8")

    def _valid_client(self) -> bool:
        expected = f"{HOST}:{self.server.server_port}"
        return self.client_address[0] == HOST and self.headers.get("Host") == expected

    def _authorized(self) -> bool:
        token = self.headers.get("X-PhishGuard-Token", "")
        return hmac.compare_digest(token, self.server.token)

    def do_GET(self):
        if not self._valid_client():
            self._json(403, {"error": "Only 127.0.0.1 Host is permitted"})
            return
        parsed = urlsplit(self.path)
        if parsed.path == "/" and not parsed.query:
            nonce = secrets.token_hex(16)
            self._respond(200, html_page(self.server.token, nonce), "text/html; charset=utf-8", nonce=nonce)
            return
        if parsed.path == "/favicon.ico":
            self._respond(204, b"", "text/plain")
            return
        if not self._authorized():
            self._json(403, {"error": "Missing local UI token"})
            return
        try:
            if parsed.path == "/api/stats" and not parsed.query:
                self._json(200, self.server.store.stats())
            elif parsed.path == "/api/items":
                args = parse_qs(parsed.query, keep_blank_values=True, max_num_fields=4)
                if any(len(x) != 1 for x in args.values()) or set(args) - {"status", "batch", "search", "offset"}:
                    raise ValueError("Invalid query parameters")
                try:
                    offset = int(args.get("offset", ["0"])[0])
                except ValueError as exc:
                    raise ValueError("Invalid offset") from exc
                self._json(200, self.server.store.items(status=args.get("status", ["all"])[0],
                                                      batch=args.get("batch", ["all"])[0],
                                                      search=args.get("search", [""])[0], offset=offset))
            else:
                self._json(404, {"error": "Not found"})
        except (ValueError, KeyError, OSError) as exc:
            self._json(400, {"error": str(exc)})

    def do_POST(self):
        if not self._valid_client() or not self._authorized():
            self._json(403, {"error": "Forbidden"})
            return
        expected_origin = f"http://{HOST}:{self.server.server_port}"
        if self.headers.get("Origin") != expected_origin:
            self._json(403, {"error": "Origin mismatch"})
            return
        if self.path != "/api/review" or self.headers.get("Content-Type", "").split(";")[0] != "application/json":
            self._json(404, {"error": "Invalid endpoint or content type"})
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if n < 1 or n > MAX_POST_BYTES:
                raise ValueError("Invalid payload length")
            body = self.rfile.read(n)
            request = json.loads(body)
            self._json(200, self.server.store.save(request))
        except ReviewConflict as exc:
            self._json(409, {"error": str(exc)})
        except (json.JSONDecodeError, ValueError, TypeError, KeyError, OSError) as exc:
            self._json(400, {"error": str(exc)})

    def do_OPTIONS(self):
        self._json(403, {"error": "Cross-origin requests are not supported"})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true", help="Print aggregate review stats without starting HTTP")
    mode.add_argument("--serve", action="store_true", help="Start manual review UI bound to loopback only")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = p.parse_args(argv)
    store = ReviewStore()
    stats = store.stats()  # Fail closed if queues are missing/modified.
    print(f"V18.2 READY — {stats['queue_size']} candidates; {stats['reviews'].get('unreviewed', 0)} pending", flush=True)
    print("No URLs visited. No TEST/model reads. No automatic labels.", flush=True)
    if args.check:
        return
    if not 1024 <= args.port <= 65535:
        p.error("Port must be in 1024..65535")
    with ReviewServer((HOST, args.port), store) as server:
        print(f"Open manually: http://{HOST}:{server.server_port}/", flush=True)
        print("Use Ctrl+C to stop the server. Keep review data out of Git.", flush=True)
        try:
            server.serve_forever(poll_interval=0.2)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
