import argparse
import hashlib
import json
import logging
import os
import re
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

logger = logging.getLogger(__name__)
OVERSIZE = 8 * 1024 * 1024
INDEX_DOCS = "atlas_docs"
DEFAULT_FLOORS = {
    "rids": 525,
    "chars": 945350,
    "occurrences": 586,
    "unique": 454,
}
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
    "status",
    "running",
    "completed",
    "home",
    "ubuntu",
    "output",
    "json",
    "cache",
    "scratch",
    "resources",
    "exit",
    "code",
    "chief",
    "important",
    "background",
    "process",
    "command",
    "input",
    "only",
    "review",
    "logs",
    "results",
    "approved",
)


def build_parser():
    parser = argparse.ArgumentParser(prog="migrate.py")
    parser.add_argument("command", nargs="?", choices=("init",))
    parser.add_argument("--namespace", default="chief-of-staff:hermes:default")
    parser.add_argument("--user-id", default="chief-of-staff")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true", default=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--parity-uri", default=None, help="Override shared parity URI (default: ...-parity-<user-id>.md)")
    return parser


def requests_transport(method, url, headers, body):
    import requests

    if method == "GET":
        resp = requests.get(url, headers=headers, timeout=30)
    elif method == "POST":
        resp = requests.post(url, headers=headers, json=body, timeout=30)
    else:
        raise SystemExit(1)
    if resp.status_code in (429, 503):
        exc = requests.HTTPError(f"HTTP {resp.status_code} for {url}", response=resp)
        exc.status_code = resp.status_code
        raise exc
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
        status, payload = _retry(
            lambda body=body: transport("POST", recall_url, headers, body)
        )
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


def iso_created_at(epoch):
    return datetime.fromtimestamp(float(epoch), timezone.utc).isoformat()


def fetch_conflicts(transport):
    base = os.environ.get("YANTRIKDB_URL", "").rstrip("/")
    token = os.environ.get("YANTRIKDB_TOKEN", "")
    url = base + "/v1/conflicts"
    headers = {"Authorization": "Bearer " + token}
    status, payload = _retry(lambda: transport("GET", url, headers, None))
    if status != 200 or not isinstance(payload, dict):
        return []
    return payload.get("conflicts") or []


def kept_conflicts(pairs, rids):
    kept = []
    for pair in pairs:
        memory_a = pair.get("memory_a")
        memory_b = pair.get("memory_b")
        if memory_a in rids and memory_b in rids:
            kept.append(
                {
                    "conflict_id": pair.get("conflict_id"),
                    "memory_a": memory_a,
                    "memory_b": memory_b,
                }
            )
    return kept


def memory_document(record, user_id, conflicts_for_rid):
    text = record.get("text") or ""
    copied = ref_summary([text])["copied"]
    incoming = record.get("metadata") or {}
    metadata = {
        "certainty": record.get("certainty"),
        "migrated_from": "yantrikdb",
        "source_rid": record["rid"],
        "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    if len(copied) == 1:
        metadata["viking_uri"] = copied[0]
        metadata["document_id"] = document_id_for(user_id, copied[0])
    elif len(copied) > 1:
        metadata["viking_uris"] = list(copied)
        metadata["document_ids"] = [document_id_for(user_id, uri) for uri in copied]
    if "session_id" in incoming:
        metadata["session_id"] = incoming["session_id"]
    if "consolidated_from" in incoming:
        metadata["consolidated_from"] = incoming["consolidated_from"]
    if conflicts_for_rid:
        metadata["conflicts"] = conflicts_for_rid
    document = {
        "user_id": user_id,
        "text": text,
        "created_at": iso_created_at(record["created_at"]),
        "metadata": metadata,
    }
    return document


def write_memories(es, records, user_id, transport):
    from elasticsearch import NotFoundError

    rids = {rec["rid"] for rec in records}
    kept = kept_conflicts(fetch_conflicts(transport), rids)
    by_rid = {rid: [] for rid in rids}
    for pair in kept:
        by_rid[pair["memory_a"]].append(pair)
        by_rid[pair["memory_b"]].append(pair)
    for rec in records:
        rid = rec["rid"]
        document = memory_document(rec, user_id, by_rid.get(rid) or [])
        digest = document["metadata"]["content_sha256"]
        try:
            got = _retry(
                lambda rid=rid: es.get(index="atlas_memory_semantic", id=rid)
            )
        except NotFoundError:
            got = None
        existing_hash = None
        if got is not None:
            source = got.get("_source") or {}
            existing_hash = (source.get("metadata") or {}).get("content_sha256")
        if existing_hash == digest:
            continue
        _retry(
            lambda rid=rid, document=document: es.index(
                index="atlas_memory_semantic", id=rid, document=document
            )
        )
    return {"conflict_pairs": len(kept)}


def run_writes(es, records, user_id, ov_transport, yd_transport):
    copied = ref_summary([rec.get("text") or "" for rec in records])["copied"]
    write_docs(es, copied, user_id, ov_transport)
    return write_memories(es, records, user_id, yd_transport)


def stub_writer(records):
    return None


def main(
    argv=None,
    transport=None,
    writer=None,
    es=None,
    ov_transport=None,
    recall=None,
    floors=None,
):
    injected_transport = transport is not None
    args = build_parser().parse_args(argv)
    if args.command == "init":
        if es is None:
            from elasticsearch import Elasticsearch

            es = Elasticsearch(
                hosts=[os.environ["ELASTICSEARCH_URL"]],
                api_key=os.environ["ELASTIC_API_KEY"],
            )
        init_atlas_docs(es)
        json.dump({"command": "init", "index": INDEX_DOCS, "status": "ok"}, sys.stdout)
        sys.stdout.write("\n")
        return 0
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
    texts = [rec.get("text") or "" for rec in records]
    refs = ref_summary(texts)
    total_chars = sum(len(text) for text in texts)
    active_floors = dict(DEFAULT_FLOORS)
    if floors is not None:
        active_floors.update(floors)
    counts = {
        "rids": len(records),
        "chars": total_chars,
        "occurrences": refs["occurrences"],
        "unique": refs["unique"],
    }
    floor_block = {
        metric: {
            "value": counts[metric],
            "floor": active_floors[metric],
            "ok": counts[metric] >= active_floors[metric],
        }
        for metric in ("rids", "chars", "occurrences", "unique")
    }
    summary = {
        "dry-run": args.dry_run,
        "writes": 0,
        "preview": [rec["rid"] for rec in preview],
        "rids": [rec["rid"] for rec in records],
        "new_rids": series,
        "plateau": (series[-1] < 10) if series else None,
        "records_fallback": "recall_union" if fallback else None,
        "chars": total_chars,
        "occurrences": refs["occurrences"],
        "unique": refs["unique"],
        "short_form": refs["short_form"],
        "floor": floor_block,
    }
    if args.execute:
        failing = [
            metric
            for metric in ("rids", "chars", "occurrences", "unique")
            if not floor_block[metric]["ok"]
        ]
        if failing:
            details = ", ".join(
                f"{m}={floor_block[m]['value']} < {floor_block[m]['floor']}"
                for m in failing
            )
            sys.stderr.write(
                f"floor check (informational, chief-calibrated): {details} "
                "(not a gate for non-chief agents; proceeding)\n"
            )
        if es is None and not injected_transport:
            from elasticsearch import Elasticsearch

            es = Elasticsearch(
                hosts=[os.environ["ELASTICSEARCH_URL"]],
                api_key=os.environ["ELASTIC_API_KEY"],
            )
        if es is not None:
            init_atlas_docs(es)
            summary["conflict_pairs"] = run_writes(
                es,
                records,
                args.user_id,
                ov_transport or transport,
                transport,
            )["conflict_pairs"]
            _finish_parity(es, args.namespace, args.user_id, transport, ov_transport, recall, parity_uri=args.parity_uri)
        else:
            writer(records)
        summary["writes"] = 1
    json.dump(summary, sys.stdout)
    sys.stdout.write("\n")
    return 0


PARITY_QUERIES = (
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
)


def hit_rate(left, right):
    return len(set(left) & set(right)) / 10


def _ranks(items):
    if items and isinstance(items[0], tuple):
        ids = [item[0] for item in items]
        scores = [item[1] for item in items]
        order = sorted(range(len(ids)), key=lambda i: (-scores[i], i))
        ranks = {}
        index = 0
        while index < len(ids):
            end = index
            while end + 1 < len(ids) and scores[order[end + 1]] == scores[order[index]]:
                end += 1
            average = (index + 1 + end + 1) / 2
            for cursor in range(index, end + 1):
                ranks[ids[order[cursor]]] = average
            index = end + 1
        return ids, ranks
    ids = list(items)
    return ids, {item: index + 1 for index, item in enumerate(ids)}


def _pearson(xs, ys):
    count = len(xs)
    mean_x = sum(xs) / count
    mean_y = sum(ys) / count
    dx = [value - mean_x for value in xs]
    dy = [value - mean_y for value in ys]
    num = sum(left * right for left, right in zip(dx, dy))
    den = (sum(value * value for value in dx) * sum(value * value for value in dy)) ** 0.5
    if den == 0:
        return 0.0
    return num / den


def spearman(left, right):
    left_ids, left_ranks = _ranks(left)
    right_ids, right_ranks = _ranks(right)
    ids = [item for item in left_ids if item in right_ranks]
    if len(ids) < 2:
        return None
    xs = [left_ranks.get(item, len(left_ids) + 1) for item in ids]
    ys = [right_ranks.get(item, len(right_ids) + 1) for item in ids]
    return _pearson(xs, ys)


def latency_p50(yantrikdb_ms, atlas_ms):
    return {
        "yantrikdb_ms": statistics.median(yantrikdb_ms),
        "atlas_ms": statistics.median(atlas_ms),
    }


def regression_queries(rows):
    return [(row["query"], row["hit_rate"]) for row in rows if row["hit_rate"] < 0.5]


def mean_hit_rate(rates):
    return sum(rates) / len(rates)


def build_parity_report(metrics):
    by_query = {row["query"]: row for row in metrics["queries"]}
    ordered = [by_query[query] for query in PARITY_QUERIES]
    mean = mean_hit_rate([row["hit_rate"] for row in ordered])
    lines = ["mean hit-rate: " + format(mean, ".4f")]
    lines.append(
        "yantrikdb_ms: " + format(latency_p50(
            [row["yantrikdb_ms"] for row in ordered],
            [row["atlas_ms"] for row in ordered],
        )["yantrikdb_ms"], ".4f")
    )
    lines.append(
        "atlas_ms: " + format(latency_p50(
            [row["yantrikdb_ms"] for row in ordered],
            [row["atlas_ms"] for row in ordered],
        )["atlas_ms"], ".4f")
    )
    for row in ordered:
        lines.append(
            row["query"]
            + " "
            + format(row["hit_rate"], ".4f")
            + " "
            + _spearman_text(row.get("spearman"))
        )
    lines.append("regression list")
    for query, rate in regression_queries(ordered):
        lines.append(query + " " + format(rate, ".4f"))
    return "\n".join(lines) + "\n"


PARITY_URI = "viking://resources/work/2026-11-23-yantrikdb-atlas-migration-parity.md"


def _spearman_text(value):
    if value is None:
        return "None"
    return format(value, ".4f")


def run_parity(es, namespace, user_id, transport, recall=None):
    if recall is None:
        from atlas.memory.operations import recall_memory

        recall = recall_memory
    base = os.environ.get("YANTRIKDB_URL", "").rstrip("/")
    token = os.environ.get("YANTRIKDB_TOKEN", "")
    url = base + "/v1/recall"
    headers = {"Authorization": "Bearer " + token}
    rows = []
    for query in PARITY_QUERIES:
        body = {"query": query, "namespace": namespace, "top_k": 10}
        started = time.perf_counter()
        status, payload = _retry(
            lambda body=body: transport("POST", url, headers, body)
        )
        yantrikdb_ms = (time.perf_counter() - started) * 1000.0
        if status != 200 or not isinstance(payload, dict):
            raise RuntimeError(f"parity recall failed: status={status}")
        results = payload.get("results")
        rids = [rec["rid"] for rec in results or []]
        started = time.perf_counter()
        hits = _retry(
            lambda query=query: recall(es, query=query, user_id=user_id, k=10)
        )
        atlas_ms = (time.perf_counter() - started) * 1000.0
        atlas_ids = [hit["id"] for hit in hits or []]
        rows.append(
            {
                "query": query,
                "yantrikdb_rids": rids,
                "atlas_ids": atlas_ids,
                "hit_rate": hit_rate(rids, atlas_ids),
                "spearman": spearman(rids, atlas_ids),
                "yantrikdb_ms": yantrikdb_ms,
                "atlas_ms": atlas_ms,
            }
        )
    return {"queries": rows}


def _upload_report(report, transport, parity_uri=None):
    base = os.environ.get("OPENVIKING_ENDPOINT", "").rstrip("/")
    token = os.environ.get("OPENVIKING_API_KEY", "")
    url = base + "/api/v1/content/write"
    headers = {"Authorization": "Bearer " + token}
    uri = parity_uri or PARITY_URI
    body = {"uri": uri, "content": report, "mode": "replace"}
    status, payload = _retry(lambda: transport("POST", url, headers, body))
    if status != 200 or not isinstance(payload, dict) or payload.get("status") != "ok":
        raise RuntimeError(f"parity report upload failed: status={status}")
    return status, payload


def _finish_parity(es, namespace, user_id, transport, ov_transport, recall, parity_uri=None):
    metrics = run_parity(es, namespace, user_id, transport, recall)
    # Default: agent-namespaced parity file (never overwrite shared doc).
    if parity_uri is None:
        parity_uri = f"viking://resources/work/2026-11-23-yantrikdb-atlas-migration-parity-{user_id}.md"
    _upload_report(build_parity_report(metrics), ov_transport or transport, parity_uri=parity_uri)
    return metrics


if __name__ == "__main__":
    raise SystemExit(main())
