#!/usr/bin/env python3
"""Cache one OpenRouter interpretation per request, with usage and provenance."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import ssl
import time
import urllib.error
import urllib.request

import certifi

ROOT = Path(__file__).resolve().parents[1]
CONTEXTS = ("ordinary_work", "intensive_work", "leisure")
API = "https://openrouter.ai/api/v1/chat/completions"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def read_api_key(env_path):
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key
    if env_path:
        for line in env_path.read_text().splitlines():
            name, separator, value = line.strip().removeprefix("export ").partition("=")
            if separator and name.strip() == "OPENROUTER_API_KEY":
                return value.strip().strip("\"'")
    raise ValueError("Set OPENROUTER_API_KEY or supply --env. Keys are never saved.")


def validate_response(response):
    if response["choices"][0]["finish_reason"] != "stop":
        raise ValueError("Incomplete model response")
    parsed = json.loads(response["choices"][0]["message"]["content"])
    values = [parsed[name] for name in CONTEXTS]
    if any(type(value) not in (float, int) or not 0 <= value <= 1 for value in values):
        raise ValueError("Invalid context probabilities")
    if abs(sum(values) - 1) > 0.03:
        raise ValueError("Context probabilities do not sum to one")
    if not isinstance(parsed.get("evidence"), str):
        raise ValueError("Missing evidence string")
    return parsed


def payload_for(row, protocol, prompt):
    properties = {name: {"type": "number"} for name in CONTEXTS}
    properties["evidence"] = {"type": "string"}
    return {
        "model": protocol["model"],
        "temperature": protocol["temperature"],
        "max_tokens": protocol["max_tokens"],
        "provider": {"require_parameters": True},
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": row["request"]},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "household_context",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": properties,
                    "required": list(properties),
                    "additionalProperties": False,
                },
            },
        },
    }


def query(row, protocol, prompt, key, directory):
    payload = payload_for(row, protocol, prompt)
    encoded = json.dumps(payload, sort_keys=True).encode()
    fingerprint = hashlib.sha256(encoded).hexdigest()
    target = directory / f"{row['id']}.json"
    if target.exists():
        cached = json.loads(target.read_text())
        if cached["payload_sha256"] != fingerprint:
            raise ValueError(f"Changed input for cached request {row['id']}")
        validate_response(cached["response"])
        return False
    for attempt in range(3):
        request = urllib.request.Request(
            API,
            data=encoded,
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
        )
        started = time.perf_counter()
        record = {
            "id": row["id"],
            "payload_sha256": fingerprint,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "attempt": attempt + 1,
        }
        try:
            with urllib.request.urlopen(
                request,
                timeout=60,
                context=ssl.create_default_context(cafile=certifi.where()),
            ) as response:
                record["response"] = json.load(response)
            record["elapsed_seconds"] = time.perf_counter() - started
            validate_response(record["response"])
            write_json(target, record)
            return True
        except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as error:
            record["elapsed_seconds"] = time.perf_counter() - started
            # Keep returned bodies for audit, but never headers or credentials.
            record["error_type"] = type(error).__name__
            write_json(directory / f"{row['id']}.attempt{attempt + 1}.json", record)
            if attempt == 2:
                raise RuntimeError(
                    f"Request {row['id']} failed after three attempts"
                ) from None
            time.sleep(2**attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/language")
    parser.add_argument("--env", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    key = read_api_key(args.env)
    protocol = json.loads((ROOT / "data/language_protocol.json").read_text())
    prompt = (ROOT / "data/language_prompt.txt").read_text()
    rows = [
        json.loads(line)
        for line in (ROOT / "data/language_requests.jsonl").read_text().splitlines()
    ]
    snapshot = {
        "experiment": protocol,
        "input_sha256": {
            name: digest(ROOT / "data" / name)
            for name in (
                "language_protocol.json",
                "language_prompt.txt",
                "language_requests.jsonl",
                "preferences.json",
            )
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    saved = args.output / "protocol.json"
    if saved.exists():
        if json.loads(saved.read_text()) != snapshot:
            raise ValueError(
                "Existing run has different inputs. Choose a new output directory."
            )
    else:
        write_json(saved, snapshot)
    directory = args.output / "responses"
    directory.mkdir(exist_ok=True)
    started = time.perf_counter()
    new_calls = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(query, row, protocol, prompt, key, directory)
            for row in rows
        ]
        for count, future in enumerate(as_completed(futures), 1):
            new_calls += int(future.result())
            if count % 15 == 0 or count == len(rows):
                print(
                    f"Validated {count}/{len(rows)} cached interpretations", flush=True
                )
    records = [
        json.loads((directory / f"{row['id']}.json").read_text()) for row in rows
    ]
    usage = [record["response"].get("usage", {}) for record in records]
    write_json(
        args.output / "api_usage.json",
        {
            "model": protocol["model"],
            "requests": len(records),
            "new_calls_this_invocation": new_calls,
            "invocation_wall_seconds": time.perf_counter() - started,
            "prompt_tokens": sum(item.get("prompt_tokens", 0) for item in usage),
            "completion_tokens": sum(
                item.get("completion_tokens", 0) for item in usage
            ),
            "reported_cost_usd": sum(item.get("cost", 0) for item in usage),
            "cost_reported_for_all": all("cost" in item for item in usage),
            "providers": sorted(
                {record["response"].get("provider", "unknown") for record in records}
            ),
            "attempt_files": len(list(directory.glob("*.attempt*.json"))),
            "note": "Usage totals cover accepted responses. Any failed response usage remains in attempt files.",
        },
    )
    print(
        "All interpretations saved. No ground-truth activities or preferences were sent."
    )


if __name__ == "__main__":
    main()
