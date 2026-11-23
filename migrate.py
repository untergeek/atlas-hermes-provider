import argparse
import json
import os
import sys
from urllib.parse import urlencode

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
    status, payload = transport("GET", records_url, headers, None)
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
        status, payload = transport("POST", recall_url, headers, body)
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


def stub_writer(records):
    return None


def main(argv=None, transport=None, writer=None):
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
    writes = 0
    if args.execute:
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
    }
    json.dump(summary, sys.stdout)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
