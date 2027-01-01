"""V34: offline detection regression for an explicitly approved separate bank.

Never opens the historical TEST/E0 or trains a model. No default evaluation
bank; the operator supplies approved provenance, labels and development files.
"""
from __future__ import annotations

import argparse
import csv
from datetime import date, datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from io import StringIO, TextIOWrapper
import json
import math
import os
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit


MODEL_SHA = "8e105680d2962f5eb6fd998a857126404e5831fae5f2c885bf8cced9fbc1a608"
TRAIN_SHA = "4bf0d87d29829d6f4ea643af5b7c3a8efbc0712665d0e0000664b0bc2f79ef61"
VALIDATION_SHA = "78099847d7b0ed2e4721c2a0e38f9530e48a1cb1e92172769c2e3720b352ae88"
TRAIN_ROWS = 376898
VALIDATION_ROWS = 86578
EXCLUDED_SHA = frozenset((TRAIN_SHA, VALIDATION_SHA,
    "4f86216eb09c3134160a32fc81a43924579d468a8bfd7c5289d59c5ac71a82ef",  # V15 one-shot TEST
    "e6dda6a21d925f8aba36090f295b08e9808a5dfe8dd3276bf8cd82022855f14a")) # V17 exploratory mapping
EARLIEST = date(2027, 1, 16)  # Existing V26 embargo gate, not evidence of independence.
MIN_SUPPORT = 20
MAX_ROWS = 10000
MAX_BANK_BYTES = 16 * 1024 * 1024
MAX_DEVELOPMENT_BYTES = 80 * 1024 * 1024
MAX_JSON_BYTES = 32 * 1024
THRESHOLD = .5
DEGRADATION_PP = 2
SLICES = ("overall", "root", "path")
COUNTS = ("tn", "fp", "tp", "fn")
METRICS = ("precision", "recall", "fpr", "fnr")
MANIFEST_FIELDS = {"schema_version","role","bank_sha256","rows","provenance",
                   "approval_ref","label_evidence","observed_from","observed_through",
                   "development_inventory_complete"}
IDENTITY_FIELDS = {"bank_sha256","manifest_sha256","model_sha256","train_sha256",
                   "validation_sha256","threshold","protocol","environment_sha256"}


def require(condition):
    if not condition:
        raise ValueError("Invalid or incompatible V34 input")


def is_digest(value):
    return type(value) is str and re.fullmatch(r"[a-f0-9]{64}",value) is not None


def bounded_json(path):
    _reject_protected_path(path)
    require(Path(path).suffix.casefold()==".json")
    def pairs(items):
        result = {}
        for key,value in items:
            require(key not in result)
            result[key]=value
        return result
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_JSON_BYTES+1)
    require(len(raw)<=MAX_JSON_BYTES)
    return json.loads(raw, object_pairs_hook=pairs)


def today_utc():
    return datetime.now(timezone.utc).date()


def validate_manifest(m):
    require(type(m) is dict and set(m)==MANIFEST_FIELDS)
    require(type(m["schema_version"]) is int and m["schema_version"]==1)
    require(m["role"]=="approved-regression" and m["development_inventory_complete"] is True)
    require(is_digest(m["bank_sha256"]) and m["bank_sha256"] not in EXCLUDED_SHA)
    require(type(m["rows"]) is int and 2<=m["rows"]<=MAX_ROWS)
    for k in ("provenance","approval_ref","label_evidence"):
        require(type(m[k]) is str and 0<len(m[k].strip())<=2048)
    for k in ("observed_from","observed_through"):
        require(type(m[k]) is str and re.fullmatch(r"\d{4}-\d{2}-\d{2}",m[k]) is not None)
    require(EARLIEST<=date.fromisoformat(m["observed_from"])<=date.fromisoformat(m["observed_through"])<=today_utc())
    return m


def _reject_protected_path(path, allow_development=False):
    # Fail on obvious protected/historical filenames or directories before open.
    parts=Path(path).resolve().parts
    denied={"test","e0","heldout","holdout","v15","v17","protected"}
    if not allow_development:
        denied.update(("train","validation"))
    pattern=r"(?:^|[^a-z0-9])(?:"+"|".join(sorted(denied))+r")(?:$|[^a-z0-9])"
    require(not re.search(pattern,parts[-1].casefold()))
    require(not any(p.casefold() in denied for p in parts[:-1]))


def read_bank(path, manifest, group_of):
    validate_manifest(manifest)
    _reject_protected_path(path)
    with Path(path).open("rb") as stream:
        raw=stream.read(MAX_BANK_BYTES+1)
    require(len(raw)<=MAX_BANK_BYTES and sha256(raw).hexdigest()==manifest["bank_sha256"])
    reader=csv.reader(StringIO(raw.decode("utf-8-sig"),newline=""),strict=True)
    require(next(reader,None)==["url","label"])
    rows=[]
    seen=set()
    for row in reader:
        require(len(row)==2 and len(rows)<manifest["rows"])
        url,label=row
        require(0<len(url)<=2048 and url==url.strip() and
                not any(ord(c)<32 or ord(c)==127 for c in url))
        require(label in ("0","1") and url not in seen)
        group=group_of(url)
        require(type(group) is str and bool(group) and len(group)<=1024)
        parsed=urlsplit(url)
        require(parsed.scheme.lower() in ("http","https") and bool(parsed.hostname))
        # Fixed, non-sensitive structural slices. Do not copy arbitrary labels or categories.
        kind="root" if parsed.path in ("","/") else "path"
        seen.add(url)
        rows.append((url,int(label),group,kind))
    require(len(rows)==manifest["rows"] and {row[1] for row in rows}=={0,1})
    return rows


def _digest_stream(stream, limit):
    h=sha256()
    size=0
    while chunk:=stream.read(1024*1024):
        size+=len(chunk)
        require(size<=limit)
        h.update(chunk)
    return h.hexdigest()


def check_development(path, expected_sha, expected_rows, bank):
    """Stream exact pinned original development data, retain only bank identities."""
    _reject_protected_path(path, allow_development=True)
    urls={row[0] for row in bank}
    groups={row[2] for row in bank}
    count=0
    with Path(path).open("rb") as stream:
        require(_digest_stream(stream,MAX_DEVELOPMENT_BYTES)==expected_sha)
        stream.seek(0)
        text=TextIOWrapper(stream,encoding="utf-8-sig",newline="")
        try:
            reader=csv.reader(text,strict=True)
            header=next(reader,None)
            require(header is not None and len(header)==len(set(header))
                    and "url" in header and "group_key" in header)
            u,g=header.index("url"),header.index("group_key")
            for row in reader:
                count+=1
                require(len(row)==len(header) and count<=expected_rows and bool(row[g]))
                require(row[u].strip() not in urls and row[g] not in groups)
        finally:
            text.detach()
        require(count==expected_rows)
        stream.seek(0)
        require(_digest_stream(stream,MAX_DEVELOPMENT_BYTES)==expected_sha)


def summarize(counts):
    tn,fp,tp,fn=(counts[k] for k in COUNTS)
    def ratio(a,b):
        return round(a/b,8) if b>=MIN_SUPPORT else None
    return {"counts":dict(counts),"support":{"rows":tn+fp+tp+fn,
                "negative":tn+fp,"positive":tp+fn,"predicted_positive":tp+fp},
            "metrics":{"precision":ratio(tp,tp+fp),"recall":ratio(tp,tp+fn),
                       "fpr":ratio(fp,tn+fp),"fnr":ratio(fn,tp+fn)}}


def aggregate(observations):
    counts={s:dict.fromkeys(COUNTS,0) for s in SLICES}
    for actual,predicted,kind in observations:
        require(type(actual) is int and type(predicted) is int and
                actual in (0,1) and predicted in (0,1) and kind in ("root","path"))
        key=("tp" if predicted else "fn") if actual else ("fp" if predicted else "tn")
        counts[kind][key]+=1
        counts["overall"][key]+=1
        require(sum(counts["overall"].values())<=MAX_ROWS)
    return {s:summarize(counts[s]) for s in SLICES}


def make_report(manifest,environment_sha,slices):
    # Explicitly no provenance names, URL values, paths or per-row labels in output.
    return validate_report({"schema_version":1,
        "scope":"operator_declared_regression_only",
        "identity":{"bank_sha256":manifest["bank_sha256"],
                    "manifest_sha256":sha256(json.dumps(manifest,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
                    "model_sha256":MODEL_SHA,"train_sha256":TRAIN_SHA,
                    "validation_sha256":VALIDATION_SHA,"threshold":THRESHOLD,
                    "protocol":"v34-fixed-1","environment_sha256":environment_sha},
        "rows":manifest["rows"],"min_denominator":MIN_SUPPORT,"slices":slices})


def validate_report(report):
    require(type(report) is dict and set(report)=={"schema_version","scope","identity","rows","min_denominator","slices"})
    require(type(report["schema_version"]) is int and report["schema_version"]==1
            and report["scope"]=="operator_declared_regression_only"
            and report["min_denominator"]==MIN_SUPPORT and type(report["min_denominator"]) is int
            and type(report["rows"]) is int and 2<=report["rows"]<=MAX_ROWS)
    ident=report["identity"]
    require(type(ident) is dict and set(ident)==IDENTITY_FIELDS)
    require(all(is_digest(ident[k]) for k in IDENTITY_FIELDS-{"threshold","protocol"})
            and ident["bank_sha256"] not in EXCLUDED_SHA
            and ident["model_sha256"]==MODEL_SHA and ident["train_sha256"]==TRAIN_SHA
            and ident["validation_sha256"]==VALIDATION_SHA
            and type(ident["threshold"]) is float and ident["threshold"]==THRESHOLD
            and ident["protocol"]=="v34-fixed-1")
    slices=report["slices"]
    require(type(slices) is dict and set(slices)==set(SLICES))
    for segment in slices.values():
        require(type(segment) is dict and set(segment)=={"counts","support","metrics"})
        counts=segment["counts"]
        require(type(counts) is dict and set(counts)==set(COUNTS)
                and all(type(n) is int and 0<=n<=MAX_ROWS for n in counts.values()))
        expected=summarize(counts)
        require(type(segment["support"]) is dict and all(type(n) is int for n in segment["support"].values())
                and type(segment["metrics"]) is dict
                and all(v is None or type(v) is float and math.isfinite(v) for v in segment["metrics"].values())
                and segment==expected)
    require(all(slices["overall"]["counts"][k]==slices["root"]["counts"][k]+slices["path"]["counts"][k] for k in COUNTS)
            and slices["overall"]["support"]["rows"]==report["rows"]
            and slices["overall"]["support"]["negative"]>0 and slices["overall"]["support"]["positive"]>0)
    return report


def compare(baseline,current):
    validate_report(baseline); validate_report(current)
    if baseline["identity"]!=current["identity"] or baseline["rows"]!=current["rows"]:
        return {"status":"incompatible"}
    output={}
    for s in SLICES:
        old,new=baseline["slices"][s],current["slices"][s]
        if any(old["support"][k]!=new["support"][k] for k in ("rows","negative","positive")):
            return {"status":"incompatible"}
        output[s]={}
        for metric in METRICS:
            a,b=old["metrics"][metric],new["metrics"][metric]
            change=round((b-a)*100,6) if a is not None and b is not None else None
            denominator={"precision":"predicted_positive","recall":"positive","fpr":"negative","fnr":"positive"}[metric]
            bad=(change<=-DEGRADATION_PP if metric in ("precision","recall") else change>=DEGRADATION_PP) if change is not None else None
            output[s][metric]={"change_pp":change,"degradation":bad,
                               "baseline_denominator":old["support"][denominator],
                               "current_denominator":new["support"][denominator]}
    return {"status":"comparable","slices":output,"advisory_threshold_pp":DEGRADATION_PP,
            "note":"Observed on the same approved regression bank; not independent evidence or a production gate."}


def _local_model():
    # Restrict native threads for the explicit operator process only, before imports.
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[key]="1"
    from app.services.model_integrity import TRUSTED_ARTIFACT,load_model
    from predict_url import predict_url
    require(TRUSTED_ARTIFACT.sha256==MODEL_SHA and TRUSTED_ARTIFACT.threshold==THRESHOLD)
    package=load_model()
    require(package.get("training_samples")==TRAIN_ROWS and package.get("validation_samples")==VALIDATION_ROWS)
    def predict(url):
        result=predict_url(url,package)
        require(result["url"]==url and result["threshold"]==THRESHOLD and
                result["prediction"] in ("potential_phishing","not_flagged"))
        return int(result["prediction"]=="potential_phishing")
    return predict


def _environment_sha():
    names=("scikit-learn","numpy","scipy","joblib","pandas","tldextract")
    return sha256(json.dumps({"python":sys.version.split()[0],
                             "packages":{name:version(name) for name in names}},sort_keys=True).encode()).hexdigest()


def run(args):
    m=validate_manifest(bounded_json(args.manifest))
    # Domain grouping reuses the repository's offline PSL snapshot.
    os.environ["OMP_NUM_THREADS"]="1"
    os.environ["MKL_NUM_THREADS"]="1"
    os.environ["OPENBLAS_NUM_THREADS"]="1"
    from app.services import model_integrity  # sets shared ML module search path
    from extract_domains import extract_domain_info
    require(model_integrity.TRUSTED_ARTIFACT.sha256==MODEL_SHA)
    bank=read_bank(args.bank,m,lambda url:extract_domain_info(url)[2])
    check_development(args.train,TRAIN_SHA,TRAIN_ROWS,bank)
    check_development(args.validation,VALIDATION_SHA,VALIDATION_ROWS,bank)
    predict=_local_model()
    slices=aggregate((label,predict(url),kind) for url,label,_,kind in bank)
    return make_report(m,_environment_sha(),slices)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    evaluate=commands.add_parser("run",help="Evaluate an explicitly authorized new regression bank")
    for option in ("manifest","bank","train","validation"):
        evaluate.add_argument("--"+option,required=True)
    compare_cmd=commands.add_parser("compare")
    compare_cmd.add_argument("baseline");compare_cmd.add_argument("current")
    commands.add_parser("smoke",help="Test the real pinned predictor with unlabeled reserved strings")
    args=parser.parse_args(argv)
    try:
        if args.command=="run":
            output=run(args)
        elif args.command=="compare":
            output=compare(bounded_json(args.baseline),bounded_json(args.current))
        else:
            predict=_local_model()
            for url in ("https://example.com/","https://example.net/sample","https://example.org/a?x=1"):
                predict(url)
            output={"scope":"unlabeled_contract_smoke","verified_model_sha256":MODEL_SHA,
                    "completed":3,"accuracy_measured":False}
        print(json.dumps(output,indent=2,allow_nan=False))
        return 0
    except Exception:
        print("V34 blocked: invalid, protected, overlapping or unavailable input/model.",file=sys.stderr)
        return 2


if __name__=="__main__":
    sys.exit(main())
