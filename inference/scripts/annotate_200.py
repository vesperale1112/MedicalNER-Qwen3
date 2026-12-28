"""Send the selected articles only to OpenAI, checkpoint text replies, and export validated graphs."""
import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

import requests

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE.parent))
from scripts.schema1115_gpt62.annotate_gpt62_schema1115 import build_api_user_message, validate_and_clean_response

OUT = BASE / "outputs/gpt62_sol_200"
CHECKPOINT = OUT / "attempts.jsonl"
PROMPT = (BASE / "examples/general_LLM_version/prompt.txt").read_text()
MODEL = "gpt-6.2-sol"
URL = "https://api.openai.com/v1/responses"


def annotate(article, key):
    payload = {
        "model": MODEL,
        "input": [{"role":"system", "content":PROMPT},
                  {"role":"user", "content":build_api_user_message(article)}],
        "store": False, "max_output_tokens": 8192,
        "text": {"format": {"type": "json_object"}},
    }
    result = {"id":article["id"], "valid_output":False}
    try:
        r = requests.post(URL, json=payload, headers={"Authorization":"Bearer "+key},
                          timeout=(15, 300), allow_redirects=False)
    except requests.RequestException as exc:
        return dict(result, status="network_error", error=type(exc).__name__)
    if r.status_code != 200:
        error = r.json().get("error", {}) if "application/json" in r.headers.get("content-type","") else {}
        return dict(result, status="http_error", http=r.status_code, code=error.get("code"),
                    param=error.get("param"), request_id=r.headers.get("x-request-id"))
    data = r.json()
    content = "".join(part["text"] for item in data["output"] if item["type"]=="message"
                      for part in item["content"] if part["type"]=="output_text")
    result.update(status=data["status"], response_id=data["id"], model=data["model"],
                  created_at=data["created_at"], usage=data["usage"], raw_response=content)
    if data["status"] != "completed":
        return dict(result, incomplete_details=data.get("incomplete_details"))
    try:
        result.update(validate_and_clean_response(content, article, "stop"))
    except (ValueError, TypeError, KeyError) as exc:
        result.update(status="parse_error", validation_errors=[str(exc)[:200]])
    return result


def export(articles, history):
    valid = {r["id"]:r for r in history if r["valid_output"]}
    records = []
    usage = Counter()
    for r in history:
        tokens = r.get("usage", {})
        for k in ("input_tokens","output_tokens"):
            usage[k] += tokens.get(k, 0)
        usage["cached_tokens"] += tokens.get("input_tokens_details",{}).get("cached_tokens",0)
        details = tokens.get("input_tokens_details",{})
        usage["cache_writes"] += details.get("cache_write_tokens", 0)
        usage["cache_writes_12h"] += details.get("cache_write_tokens_details",{}).get("ttl_12h_tokens", 0)
        usage["reasoning_tokens"] += tokens.get("output_tokens_details",{}).get("reasoning_tokens",0)
    for a in articles:
        if a["id"] not in valid:
            continue
        result = valid[a["id"]]
        record = {k:a[k] for k in ("id","index","sample_group","source","title","doi","abstract")}
        record.update(model=result["model"],response_id=result["response_id"],graph=result["clean_graph"],
                      validation={k:result[k] for k in ("strict_json","raw_entity_count","raw_relation_count",
                                  "kept_entity_count","kept_relation_count","dropped_entities_count","dropped_relations_count")})
        records.append(record)
    summary = dict(model=MODEL, endpoint=URL, selected=len(articles),valid=len(records),attempts=len(history),
                   remaining=[a["id"] for a in articles if a["id"] not in valid],
                   entities=sum(len(x["graph"]["entities"]) for x in records),
                   relations=sum(len(x["graph"]["relations"]) for x in records), usage=usage)
    # Standard short-context prices per million tokens, 2026-12-28. Output includes reasoning.
    base = usage["input_tokens"] - usage["cached_tokens"] - usage["cache_writes"]
    summary["estimated_usd"] = round((2*base + 0.10*usage["cached_tokens"] + 2.5*usage["cache_writes"]
                                     + 2.5*usage["cache_writes_12h"] + 10*usage["output_tokens"])/1e6, 6)
    name = "partial.json"
    (OUT/name).write_text(json.dumps(dict(summary=summary,records=records), ensure_ascii=False, indent=2)+"\n")
    if len(records)==200:
        name = "annotated_200.json"
        (OUT/"partial.json").replace(OUT/name)
    print(name, "valid",len(records),"tokens",dict(usage), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=1, help="Maximum new requests, skipping valid IDs")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    articles = json.loads((OUT/"sample_200.json").read_text())["records"]
    history = [json.loads(line) for line in CHECKPOINT.open()] if CHECKPOINT.exists() else []
    valid = {r["id"] for r in history if r["valid_output"]}
    pending = [a for a in articles if a["id"] not in valid][:args.limit]
    if pending:
        key = re.search(r"(?m)^\s*OPENAI_API_KEY\s*=\s*(.+)$", (BASE/".env").read_text()).group(1).strip().strip('"\'')
        with CHECKPOINT.open("a") as stream, ThreadPoolExecutor(max_workers=args.workers) as pool:
            queue = iter(pending)
            futures = set()
            errors = 0
            while True:
                while len(futures) < args.workers and errors < args.workers:
                    article = next(queue, None)
                    if article is None:
                        break
                    futures.add(pool.submit(annotate, article, key))
                if not futures:
                    break
                finished, futures = wait(futures, return_when=FIRST_COMPLETED)
                for future in finished:
                    r = future.result()
                    history.append(r)
                    stream.write(json.dumps(r, ensure_ascii=False)+"\n")
                    stream.flush()
                    errors = errors + 1 if r["status"] in ("network_error","http_error") else 0
                    print(len(history), {k:v for k,v in r.items() if k in ("id","status","model","http","code","param","error",
                         "valid_output","kept_entity_count","kept_relation_count","validation_errors","incomplete_details")}, flush=True)
    export(articles, history)


if __name__ == "__main__":
    main()
