import argparse
import hashlib
import json
import logging
import os
import re
import sys
from pathlib import Path
from urllib.parse import urlencode

logger = logging.getLogger(__name__)
OVERSIZE = 8 * 1024 * 1024
INDEX_DOCS = "atlas_docs"
MAPPINGS_DIR = Path(__file__).resolve().parent / "atlas" / "memory" / "mappings"
URI_RE = re.compile("viking://[^\\s\"')\\]}>]+")
RSTRIP = "\"{}()[]<>\\\"'.,;:!?"
SHORT_RE = re.compile(
    "(?:findings|specs|output|evidence|overviews)/[^\\s\"')\\]}>]+"
)

TERMS = (
    "last-run",
    "memory",
    "session",
    "finding",
    "Hermes",
    "agent",
    "spec",
    "project",
    "viking",
    "research",
    "migration",
    "approval",
    "reviewer",
    "oCIS",
    "Velero",
    "evidence",
    "task",
)


def build_parser():
    parser = argparse.ArgumentParser(prog="migrate.py")
    parser.add_argument("--namespace", default="chief-of-staff:hermes:default")
    parser.add_argument("--user-id", default="chief-of-staff")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true", default=True)
    parser.add_argument("--execute", action="store_true")
    return parser


def requests_transport(method, url, headers, body):
    import requests

    if method == "GET":
        resp = requests.get(url, headers=headers, timeout=30)
    elif method == "POST":
        resp = requests.post(url, headers=headers, json=body, timeout=30)
    else:
        raise SystemExit(1)
    payload = None
    if resp.content:
        try:
            payload = resp.json()
        except ValueError:
            payload = None
    return resp.status_code, payload


def _records(payload):
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("results", "records"):
            value = payload.get(key)
            if isinstance(value, list):
                return value
    return []


def enumerate_records(namespace, base, token, transport, terms):
    headers = {"Authorization": "Bearer " + token}
    records_url = base + "/v1/records?" + urlencode({"namespace": namespace})
    status, payload = _retry(lambda: transport("GET", records_url, headers, None))
    if status == 200:
        return _records(payload), [], False
    if status != 404:
        raise SystemExit(1)
    seen = []
    seen_ids = set()
    series = []
    recall_url = base + "/v1/recall"
    for term in terms:
        body = {"query": term, "namespace": namespace, "top_k": 50}
        status, payload = _retry(lambda: transport("POST", recall_url, headers, body))
        if status != 200:
            raise SystemExit(1)
        results = payload.get("results") if isinstance(payload, dict) else None
        new = 0
        for rec in results or []:
            rid = rec["rid"]
            if rid not in seen_ids:
                seen_ids.add(rid)
                seen.append(rec)
                new += 1
        series.append(new)
    return seen, series, True


def _retry(fn):
    from atlas.memory.operations import retry_call

    return retry_call(fn)


def extract_uris(text):
    found = []
    for match in URI_RE.findall(text or ""):
        cleaned = match.rstrip(RSTRIP)
        if cleaned:
            found.append(cleaned)
    return found


def short_form_paths(text):
    return SHORT_RE.findall(URI_RE.sub(" ", text or ""))


def ref_summary(texts):
    occurrences = []
    memories = 0
    short_form = 0
    for text in texts:
        uris = extract_uris(text)
        if uris:
            memories += 1
        occurrences.extend(uris)
        short_form += len(short_form_paths(text))
    unique = list(dict.fromkeys(occurrences))
    copied = [uri for uri in unique if not uri.endswith("/")]
    return {
        "occurrences": len(occurrences),
        "unique": len(unique),
        "memories": memories,
        "short_form": short_form,
        "copied": copied,
    }


def document_id_for(user_id, uri):
    digest = hashlib.sha256(uri.encode()).hexdigest()[:32]
    return user_id + "-" + digest


def init_atlas_docs(es):
    from elasticsearch import BadRequestError

    body = json.loads((MAPPINGS_DIR / "atlas_docs.json").read_text(encoding="utf-8"))
    if _retry(lambda: es.indices.exists(index=INDEX_DOCS)):
        try:
            _retry(
                lambda: es.indices.put_mapping(index=INDEX_DOCS, body=body["mappings"])
            )
        except BadRequestError as exc:
            logger.warning("atlas_docs mapping update skipped: %s", exc)
        return
    _retry(lambda: es.indices.create(index=INDEX_DOCS, body=body))


def read_openviking(uri, transport):
    base = os.environ["OPENVIKING_ENDPOINT"].rstrip("/")
    key = os.environ.get("OPENVIKING_API_KEY", "")
    url = base + "/api/v1/content/read?" + urlencode({"uri": uri, "raw": "true"})
    headers = {"Authorization": "Bearer " + key}
    status, payload = _retry(lambda: transport("GET", url, headers, None))
    if status != 200 or not isinstance(payload, dict) or payload.get("status") != "ok":
        raise OSError(uri)
    result = payload.get("result")
    if not isinstance(result, str):
        raise OSError(uri)
    return result


def write_docs(es, uris, user_id, transport):
    from elasticsearch import NotFoundError

    skipped = []
    for uri in uris:
        try:
            text = read_openviking(uri, transport)
        except Exception:
            logger.warning("skipped %s", uri)
            skipped.append(uri)
            continue
        digest = hashlib.sha256(text.encode()).hexdigest()
        size = len(text.encode())
        doc_id = document_id_for(user_id, uri)
        try:
            got = _retry(lambda: es.get(index=INDEX_DOCS, id=doc_id))
        except NotFoundError:
            got = None
        except Exception:
            logger.warning("skipped %s", uri)
            skipped.append(uri)
            continue
        existing_hash = None
        if got is not None:
            source = got.get("_source") or {}
            existing_hash = (source.get("metadata") or {}).get("content_sha256")
        if existing_hash == digest:
            continue
        document = {
            "document_id": doc_id,
            "user_id": user_id,
            "metadata": {
                "viking_uri": uri,
                "document_id": doc_id,
                "migrated_from": "yantrikdb",
                "content_sha256": digest,
                "size": size,
            },
        }
        if size <= OVERSIZE:
            document["text"] = text
        _retry(lambda: es.index(index=INDEX_DOCS, id=doc_id, document=document))
    return {"skipped": skipped}


def stub_writer(records):
    return None


def main(argv=None, transport=None, writer=None, es=None, ov_transport=None):
    args = build_parser().parse_args(argv)
    if transport is None:
        transport = requests_transport
    if writer is None:
        writer = stub_writer
    base = os.environ.get("YANTRIKDB_URL", "").rstrip("/")
    token = os.environ.get("YANTRIKDB_TOKEN", "")
    records, series, fallback = enumerate_records(
        args.namespace, base, token, transport, TERMS
    )
    if args.limit is None:
        preview = records
    else:
        preview = records[: args.limit]
    refs = ref_summary([rec.get("text") or "" for rec in records])
    writes = 0
    if args.execute:
        if es is not None:
            init_atlas_docs(es)
            write_docs(es, refs["copied"], args.user_id, ov_transport or transport)
        writer(records)
        writes = 1
    summary = {
        "dry-run": args.dry_run,
        "writes": writes,
        "preview": [rec["rid"] for rec in preview],
        "rids": [rec["rid"] for rec in records],
        "new_rids": series,
        "plateau": (series[-1] < 10) if series else None,
        "records_fallback": "recall_union" if fallback else None,
        "occurrences": refs["occurrences"],
        "unique": refs["unique"],
        "short_form": refs["short_form"],
    }
    json.dump(summary, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
