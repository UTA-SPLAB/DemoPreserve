#!/usr/bin/env python3
"""Collect Face++ cross-photo (S2) confidences for seven BFW methods.

For each identity with originals A and B, this script evaluates transformed
A against original B and transformed B against original A.  It stores raw
Face++ confidences and API thresholds, supports crash-safe SQLite resume, and
exports coverage-aware per-demographic and paper-ready summaries.

Face++ credentials are deliberately not accepted as command-line values.
Use FACEPP_API_KEY/FACEPP_API_SECRET for one credential, or point
FACEPP_CREDENTIALS_FILE at a protected JSON file containing a list such as:

  {"credentials": [
    {"name": "key1", "api_key": "...", "api_secret": "..."}
  ]}
"""

from __future__ import print_function

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sqlite3
import statistics
import sys
import time
from collections import OrderedDict, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

requests = None  # imported lazily after --validate-only inventory checks


SCRIPT_VERSION = "1.0"
SCENARIO = "S2"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}
FACEPP_URL = "https://api-us.faceplusplus.com/facepp/v3/compare"

DEFAULT_DATASET_ROOT = Path(
    "/home/sadegh/Demographic_Preserving/"
    "BFWsubset_balanced_82x2_after_human"
)
DEFAULT_RESULTS_ROOT = Path(
    "/home/sadegh/Demographic_Preserving/"
    "results_facepp_bfw_s2_seven_methods"
)

DEMOGRAPHICS = [
    "asian_females",
    "asian_males",
    "black_females",
    "black_males",
    "indian_females",
    "indian_males",
    "white_females",
    "white_males",
]
DEMO_ABBREVIATIONS = OrderedDict(
    [
        ("asian_females", "AF"),
        ("asian_males", "AM"),
        ("black_females", "BF"),
        ("black_males", "BM"),
        ("indian_females", "IF"),
        ("indian_males", "IM"),
        ("white_females", "WF"),
        ("white_males", "WM"),
    ]
)

TRANSIENT_ERROR_TOKENS = {
    "CONCURRENCY_LIMIT_EXCEEDED",
    "RATE_LIMIT_EXCEEDED",
    "INTERNAL_ERROR",
    "TIMEOUT",
    "SERVER_ERROR",
}
DISABLE_CREDENTIAL_TOKENS = {
    "AUTHENTICATION_ERROR",
    "AUTHORIZATION_ERROR",
    "INSUFFICIENT_CREDITS",
    "BALANCE_NOT_ENOUGH",
    "INVALID_API_KEY",
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Collect Face++ S2 confidences for DP2, CIAGAN, three C1 edits, "
            "StyleGAN0-3, and StyleGAN0-4 on balanced BFW."
        )
    )
    parser.add_argument(
        "--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT
    )
    parser.add_argument(
        "--original-root",
        type=Path,
        default=None,
        help="Defaults to DATASET_ROOT/BFW.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_RESULTS_ROOT)
    parser.add_argument(
        "--method",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Override or add a method root; may be repeated.",
    )
    parser.add_argument(
        "--only-method",
        action="append",
        default=[],
        help="Evaluate only the named method; may be repeated.",
    )
    parser.add_argument("--threshold", type=float, default=70.0)
    parser.add_argument("--endpoint", default=FACEPP_URL)
    parser.add_argument(
        "--credentials-file",
        type=Path,
        default=None,
        help="Defaults to FACEPP_CREDENTIALS_FILE when set.",
    )
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--min-interval", type=float, default=0.8)
    parser.add_argument("--max-attempts", type=int, default=8)
    parser.add_argument("--backoff-base", type=float, default=2.0)
    parser.add_argument("--backoff-cap", type=float, default=60.0)
    parser.add_argument(
        "--retry-failures",
        action="store_true",
        help="Retry cached permanent API/image failures.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate inventories and expected calls without using Face++.",
    )
    args = parser.parse_args()

    args.dataset_root = args.dataset_root.expanduser().resolve()
    args.original_root = (
        args.original_root.expanduser().resolve()
        if args.original_root is not None
        else args.dataset_root / "BFW"
    )
    args.output_dir = args.output_dir.expanduser().resolve()
    if args.credentials_file is None:
        from_env = os.environ.get("FACEPP_CREDENTIALS_FILE", "").strip()
        if from_env:
            args.credentials_file = Path(from_env).expanduser().resolve()
    else:
        args.credentials_file = args.credentials_file.expanduser().resolve()

    if not math.isfinite(args.threshold):
        parser.error("--threshold must be finite")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.min_interval < 0:
        parser.error("--min-interval cannot be negative")
    if args.max_attempts < 1:
        parser.error("--max-attempts must be positive")
    if args.backoff_base <= 0 or args.backoff_cap <= 0:
        parser.error("Backoff values must be positive")
    return args


def default_methods(dataset_root):
    return OrderedDict(
        [
            ("DP2", dataset_root / "BFW_DP2"),
            ("CIAGAN", dataset_root / "BFW_CIAGAN"),
            (
                "C1_delta28",
                dataset_root / "BFW_C_race_black_svm_c1_delta28",
            ),
            (
                "C1_delta32",
                dataset_root / "BFW_C_race_black_svm_c1_delta32",
            ),
            (
                "C1_delta32_vpush4",
                dataset_root / "BFW_C_race_black_svm_c1_delta32_vpush4",
            ),
            ("StyleGAN0-3", dataset_root / "BFW_StyleGAN03"),
            ("StyleGAN0-4", dataset_root / "BFW_StyleGAN04"),
        ]
    )


def resolve_methods(args):
    methods = default_methods(args.dataset_root)
    for specification in args.method:
        if "=" not in specification:
            raise ValueError(
                "--method must be NAME=PATH, got {!r}".format(specification)
            )
        name, path_text = specification.split("=", 1)
        name = name.strip()
        path_text = path_text.strip()
        if not name or not path_text:
            raise ValueError(
                "--method must have a non-empty name and path: {!r}".format(
                    specification
                )
            )
        methods[name] = Path(path_text).expanduser().resolve()
    if args.only_method:
        requested = set(args.only_method)
        missing = requested - set(methods)
        if missing:
            raise ValueError("Unknown --only-method values: {}".format(sorted(missing)))
        methods = OrderedDict(
            (name, path) for name, path in methods.items() if name in requested
        )
    return methods


def load_credentials(args):
    rows = None
    if args.credentials_file is not None:
        if not args.credentials_file.is_file():
            raise FileNotFoundError(
                "Credentials file not found: {}".format(args.credentials_file)
            )
        payload = json.loads(args.credentials_file.read_text(encoding="utf-8"))
        if isinstance(payload, dict) and "credentials" in payload:
            rows = payload["credentials"]
        elif isinstance(payload, list):
            rows = payload
        elif isinstance(payload, dict):
            rows = [payload]
        else:
            raise ValueError("Unsupported credentials JSON structure")
    else:
        api_key = os.environ.get("FACEPP_API_KEY", "").strip()
        api_secret = os.environ.get("FACEPP_API_SECRET", "").strip()
        if api_key and api_secret:
            rows = [
                {
                    "name": os.environ.get("FACEPP_CREDENTIAL_NAME", "env-key"),
                    "api_key": api_key,
                    "api_secret": api_secret,
                }
            ]

    if not rows:
        raise RuntimeError(
            "No Face++ credentials found. Set FACEPP_API_KEY and "
            "FACEPP_API_SECRET, or FACEPP_CREDENTIALS_FILE."
        )
    credentials = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise ValueError("Credential entry {} is not an object".format(index))
        key = str(row.get("api_key", "")).strip()
        secret = str(row.get("api_secret", "")).strip()
        name = str(row.get("name", "key{}".format(index))).strip()
        if not key or not secret:
            raise ValueError("Credential entry {} lacks key or secret".format(index))
        credentials.append(
            {"name": name or "key{}".format(index), "api_key": key, "api_secret": secret}
        )
    return credentials


def posix_relative(path, root):
    return PurePosixPath(*path.relative_to(root).parts).as_posix()


def stem_key(relative):
    return PurePosixPath(relative).with_suffix("").as_posix().casefold()


def image_index(root):
    index = {}
    if not root.is_dir():
        return index
    for path in sorted(root.rglob("*"), key=lambda p: p.as_posix().casefold()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        relative = posix_relative(path, root)
        key = stem_key(relative)
        if key in index:
            raise ValueError(
                "Ambiguous image stems under {}: {} and {}".format(
                    root, index[key][0], path
                )
            )
        index[key] = (path, relative)
    return index


def build_original_pairs(root):
    if not root.is_dir():
        raise FileNotFoundError("Original root not found: {}".format(root))
    originals = image_index(root)
    by_identity = defaultdict(list)
    for key, (path, relative) in originals.items():
        parts = PurePosixPath(relative).parts
        if len(parts) != 3:
            raise ValueError(
                "Expected demographic/identity/image under originals, got {}"
                .format(relative)
            )
        demographic, identity = parts[:2]
        by_identity[(demographic, identity)].append((key, path, relative))

    found_demos = sorted({demo for demo, _identity in by_identity})
    if found_demos != sorted(DEMOGRAPHICS):
        raise ValueError(
            "Expected demographics {}, found {}".format(
                sorted(DEMOGRAPHICS), found_demos
            )
        )
    for demographic in DEMOGRAPHICS:
        identities = [key for key in by_identity if key[0] == demographic]
        if len(identities) != 82:
            raise ValueError(
                "{} has {} identities; expected 82".format(
                    demographic, len(identities)
                )
            )
    pairs = []
    for (demographic, identity), items in sorted(by_identity.items()):
        items = sorted(items, key=lambda item: item[2].casefold())
        if len(items) != 2:
            raise ValueError(
                "{}/{} has {} originals; expected exactly 2".format(
                    demographic, identity, len(items)
                )
            )
        for index in range(2):
            source_key, source_path, source_relative = items[index]
            _other_key, reference_path, reference_relative = items[1 - index]
            pairs.append(
                {
                    "demographic": demographic,
                    "identity": identity,
                    "source_key": source_key,
                    "source_original_path": source_path,
                    "source_original_relpath": source_relative,
                    "reference_original_path": reference_path,
                    "reference_original_relpath": reference_relative,
                    "direction": "{}->{}".format(
                        PurePosixPath(source_relative).stem,
                        PurePosixPath(reference_relative).stem,
                    ),
                }
            )
    if len(pairs) != 1312:
        raise ValueError("Expected 1,312 directed S2 pairs, found {}".format(len(pairs)))
    return pairs, originals


def build_inventory(original_pairs, original_index, methods):
    all_rows = []
    inventory = []
    unexpected_rows = []
    original_keys = set(original_index)
    for method, method_root in methods.items():
        transformed = image_index(method_root)
        transformed_keys = set(transformed)
        unexpected = sorted(transformed_keys - original_keys)
        for key in unexpected:
            path, relative = transformed[key]
            unexpected_rows.append(
                {
                    "method": method,
                    "method_root": str(method_root),
                    "relative_path": relative,
                    "absolute_path": str(path),
                }
            )

        matched = 0
        for original_pair in original_pairs:
            row = dict(original_pair)
            row.update(
                {
                    "method": method,
                    "method_root": str(method_root),
                    "scenario": SCENARIO,
                    "transformed_path": None,
                    "transformed_relpath": "",
                    "status": "missing_output",
                }
            )
            match = transformed.get(original_pair["source_key"])
            if match is not None:
                matched += 1
                row["transformed_path"] = match[0]
                row["transformed_relpath"] = match[1]
                row["status"] = "pending"
            all_rows.append(row)
        inventory.append(
            {
                "method": method,
                "method_root": str(method_root),
                "root_exists": int(method_root.is_dir()),
                "intended_pairs": len(original_pairs),
                "matched_outputs": matched,
                "missing_outputs": len(original_pairs) - matched,
                "unexpected_outputs": len(unexpected),
                "path_coverage_percent": 100.0 * matched / len(original_pairs),
            }
        )
    return all_rows, inventory, unexpected_rows


def sha256_file(path, cache):
    key = str(path)
    if key in cache:
        return cache[key]
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    value = digest.hexdigest()
    cache[key] = value
    return value


def open_database(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path))
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("PRAGMA synchronous=FULL")
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS responses (
            cache_key TEXT PRIMARY KEY,
            endpoint TEXT NOT NULL,
            method TEXT NOT NULL,
            transformed_sha256 TEXT NOT NULL,
            reference_sha256 TEXT NOT NULL,
            status TEXT NOT NULL,
            confidence REAL,
            thresholds_json TEXT,
            request_id TEXT,
            time_used INTEGER,
            attempts INTEGER NOT NULL,
            http_status INTEGER,
            error_code TEXT,
            error_message TEXT,
            credential_label TEXT,
            response_json TEXT,
            updated_utc TEXT NOT NULL
        )
        """
    )
    connection.commit()
    return connection


def cache_key(endpoint, method, transformed_hash, reference_hash):
    payload = "\0".join(
        [endpoint, method, SCENARIO, transformed_hash, reference_hash]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def get_cached(connection, key):
    row = connection.execute(
        "SELECT * FROM responses WHERE cache_key = ?", (key,)
    ).fetchone()
    return dict(row) if row is not None else None


def store_cached(connection, result):
    connection.execute(
        """
        INSERT OR REPLACE INTO responses (
            cache_key, endpoint, method, transformed_sha256,
            reference_sha256, status, confidence, thresholds_json,
            request_id, time_used, attempts, http_status, error_code,
            error_message, credential_label, response_json, updated_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            result["cache_key"],
            result["endpoint"],
            result["method"],
            result["transformed_sha256"],
            result["reference_sha256"],
            result["status"],
            result.get("confidence"),
            json.dumps(result.get("thresholds", {}), sort_keys=True),
            result.get("request_id"),
            result.get("time_used"),
            result.get("attempts", 0),
            result.get("http_status"),
            result.get("error_code"),
            result.get("error_message"),
            result.get("credential_label"),
            json.dumps(result.get("response", {}), sort_keys=True),
            utc_now(),
        ),
    )
    connection.commit()


def normalize_cached(row):
    output = dict(row)
    try:
        output["thresholds"] = json.loads(output.get("thresholds_json") or "{}")
    except Exception:
        output["thresholds"] = {}
    try:
        output["response"] = json.loads(output.get("response_json") or "{}")
    except Exception:
        output["response"] = {}
    output["cache_hit"] = 1
    return output


class CredentialPool(object):
    def __init__(self, credentials):
        self.credentials = credentials
        self.disabled = set()
        self.position = 0

    def next(self):
        if len(self.disabled) == len(self.credentials):
            raise RuntimeError("All Face++ credentials are disabled")
        for _ in range(len(self.credentials)):
            index = self.position % len(self.credentials)
            self.position += 1
            if index not in self.disabled:
                return index, self.credentials[index]
        raise RuntimeError("No active Face++ credential")

    def disable(self, index, reason):
        self.disabled.add(index)
        print(
            "[WARN] Disabled Face++ credential {!r}: {}".format(
                self.credentials[index]["name"], reason
            ),
            flush=True,
        )


def classify_error(http_status, error_message):
    upper = (error_message or "").upper()
    if http_status == 429 or (http_status is not None and http_status >= 500):
        return "transient"
    if any(token in upper for token in DISABLE_CREDENTIAL_TOKENS):
        return "disable_credential"
    if any(token in upper for token in TRANSIENT_ERROR_TOKENS):
        return "transient"
    return "permanent"


def threshold_value(thresholds, key):
    if not isinstance(thresholds, dict):
        return None
    value = thresholds.get(key)
    if value is None:
        value = thresholds.get(key.replace("-", "_"))
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def facepp_compare(
    session,
    pool,
    args,
    method,
    transformed_path,
    reference_path,
    transformed_hash,
    reference_hash,
):
    key = cache_key(args.endpoint, method, transformed_hash, reference_hash)
    last_error = "Face++ request did not run"
    last_http = None
    last_code = ""
    total_started = time.monotonic()

    for attempt in range(1, args.max_attempts + 1):
        credential_index, credential = pool.next()
        response_payload = {}
        http_status = None
        started = time.monotonic()
        try:
            with transformed_path.open("rb") as transformed_handle, reference_path.open(
                "rb"
            ) as reference_handle:
                response = session.post(
                    args.endpoint,
                    data={
                        "api_key": credential["api_key"],
                        "api_secret": credential["api_secret"],
                    },
                    files={
                        "image_file1": transformed_handle,
                        "image_file2": reference_handle,
                    },
                    timeout=args.timeout,
                )
            http_status = response.status_code
            try:
                response_payload = response.json()
                if not isinstance(response_payload, dict):
                    response_payload = {"raw_json": response_payload}
            except Exception:
                response_payload = {"raw_text": response.text[:1000]}
        except (requests.Timeout, requests.ConnectionError) as error:
            last_error = "{}: {}".format(type(error).__name__, error)
            last_http = None
            last_code = type(error).__name__
            outcome = "transient"
        except requests.RequestException as error:
            last_error = "{}: {}".format(type(error).__name__, error)
            last_http = None
            last_code = type(error).__name__
            outcome = "transient"
        else:
            confidence = response_payload.get("confidence")
            if http_status == 200 and confidence is not None:
                try:
                    confidence = float(confidence)
                except (TypeError, ValueError):
                    confidence = None
            if http_status == 200 and confidence is not None:
                elapsed = time.monotonic() - started
                if args.min_interval > elapsed:
                    time.sleep(args.min_interval - elapsed)
                return {
                    "cache_key": key,
                    "endpoint": args.endpoint,
                    "method": method,
                    "transformed_sha256": transformed_hash,
                    "reference_sha256": reference_hash,
                    "status": "ok",
                    "confidence": confidence,
                    "thresholds": response_payload.get("thresholds", {}) or {},
                    "request_id": response_payload.get("request_id", ""),
                    "time_used": response_payload.get("time_used"),
                    "attempts": attempt,
                    "http_status": http_status,
                    "error_code": "",
                    "error_message": "",
                    "credential_label": credential["name"],
                    "response": response_payload,
                    "cache_hit": 0,
                }

            last_error = str(
                response_payload.get("error_message")
                or response_payload.get("raw_text")
                or "Face++ response has no confidence"
            )
            last_http = http_status
            last_code = str(response_payload.get("error_message", ""))
            outcome = classify_error(http_status, last_error)
            if outcome == "disable_credential":
                pool.disable(credential_index, last_error)
                if len(pool.disabled) == len(pool.credentials):
                    raise RuntimeError("All Face++ credentials failed authentication/quota")
                continue
            if outcome == "permanent":
                elapsed = time.monotonic() - started
                if args.min_interval > elapsed:
                    time.sleep(args.min_interval - elapsed)
                return {
                    "cache_key": key,
                    "endpoint": args.endpoint,
                    "method": method,
                    "transformed_sha256": transformed_hash,
                    "reference_sha256": reference_hash,
                    "status": "permanent_error",
                    "confidence": None,
                    "thresholds": response_payload.get("thresholds", {}) or {},
                    "request_id": response_payload.get("request_id", ""),
                    "time_used": response_payload.get("time_used"),
                    "attempts": attempt,
                    "http_status": http_status,
                    "error_code": last_code,
                    "error_message": last_error,
                    "credential_label": credential["name"],
                    "response": response_payload,
                    "cache_hit": 0,
                }

        if attempt < args.max_attempts:
            delay = min(
                args.backoff_cap,
                args.backoff_base * (2 ** (attempt - 1)),
            )
            delay += random.uniform(0.0, min(1.0, 0.2 * delay))
            print(
                "[WARN] transient Face++ failure (attempt {}/{}): {}; "
                "retrying in {:.1f}s".format(
                    attempt, args.max_attempts, last_error, delay
                ),
                flush=True,
            )
            time.sleep(delay)

    return {
        "cache_key": key,
        "endpoint": args.endpoint,
        "method": method,
        "transformed_sha256": transformed_hash,
        "reference_sha256": reference_hash,
        "status": "transient_error",
        "confidence": None,
        "thresholds": {},
        "request_id": "",
        "time_used": int(1000 * (time.monotonic() - total_started)),
        "attempts": args.max_attempts,
        "http_status": last_http,
        "error_code": last_code,
        "error_message": last_error,
        "credential_label": "",
        "response": {},
        "cache_hit": 0,
    }


def apply_result(pair, result, threshold):
    pair["status"] = result.get("status", "transient_error")
    pair["confidence"] = result.get("confidence")
    pair["thresholds"] = result.get("thresholds", {}) or {}
    pair["request_id"] = result.get("request_id", "")
    pair["time_used"] = result.get("time_used")
    pair["attempts"] = result.get("attempts", 0)
    pair["http_status"] = result.get("http_status")
    pair["error_code"] = result.get("error_code", "")
    pair["error_message"] = result.get("error_message", "")
    pair["credential_label"] = result.get("credential_label", "")
    pair["cache_hit"] = result.get("cache_hit", 0)
    pair["transformed_sha256"] = result.get("transformed_sha256", "")
    pair["reference_sha256"] = result.get("reference_sha256", "")
    if pair["status"] == "ok" and pair["confidence"] is not None:
        pair["osr_indicator"] = int(float(pair["confidence"]) < threshold)
        pair["verification_indicator"] = int(float(pair["confidence"]) >= threshold)
    else:
        pair["osr_indicator"] = None
        pair["verification_indicator"] = None


def atomic_csv(path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(str(temporary), str(path))


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(str(temporary), str(path))


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def confidence_statistics(values):
    values = [float(value) for value in values]
    if not values:
        return {
            "confidence_mean": None,
            "confidence_median": None,
            "confidence_std": None,
            "confidence_min": None,
            "confidence_q25": None,
            "confidence_q75": None,
            "confidence_max": None,
        }
    return {
        "confidence_mean": statistics.mean(values),
        "confidence_median": statistics.median(values),
        "confidence_std": statistics.pstdev(values) if len(values) > 1 else 0.0,
        "confidence_min": min(values),
        "confidence_q25": percentile(values, 0.25),
        "confidence_q75": percentile(values, 0.75),
        "confidence_max": max(values),
    }


def summarize(pairs, methods):
    per_demo_rows = []
    dataset_rows = []
    paper_rows = []
    for method in methods:
        method_pairs = [pair for pair in pairs if pair["method"] == method]
        demo_osrs = []
        paper_row = {"method": method}
        for demographic in DEMOGRAPHICS:
            subset = [
                pair
                for pair in method_pairs
                if pair["demographic"] == demographic
            ]
            matched = [pair for pair in subset if pair["transformed_path"] is not None]
            valid = [pair for pair in subset if pair.get("status") == "ok"]
            failures = [
                pair
                for pair in matched
                if pair.get("status") not in {"ok", "pending"}
            ]
            successes = sum(int(pair.get("osr_indicator") or 0) for pair in valid)
            osr = 100.0 * successes / len(valid) if valid else None
            if osr is not None:
                demo_osrs.append(osr)
            paper_row[DEMO_ABBREVIATIONS[demographic]] = osr
            row = {
                "method": method,
                "scenario": SCENARIO,
                "demographic": demographic,
                "abbreviation": DEMO_ABBREVIATIONS[demographic],
                "intended_pairs": len(subset),
                "matched_outputs": len(matched),
                "missing_outputs": len(subset) - len(matched),
                "valid_comparisons": len(valid),
                "api_failures": len(failures),
                "path_coverage_percent": 100.0 * len(matched) / len(subset),
                "valid_coverage_percent": 100.0 * len(valid) / len(subset),
                "osr_successes": successes,
                "osr_percent": osr,
            }
            row.update(
                confidence_statistics([pair["confidence"] for pair in valid])
            )
            per_demo_rows.append(row)

        matched = [pair for pair in method_pairs if pair["transformed_path"] is not None]
        valid = [pair for pair in method_pairs if pair.get("status") == "ok"]
        failures = [
            pair
            for pair in matched
            if pair.get("status") not in {"ok", "pending"}
        ]
        successes = sum(int(pair.get("osr_indicator") or 0) for pair in valid)
        micro = 100.0 * successes / len(valid) if valid else None
        macro = statistics.mean(demo_osrs) if demo_osrs else None
        dataset_row = {
            "method": method,
            "scenario": SCENARIO,
            "intended_pairs": len(method_pairs),
            "matched_outputs": len(matched),
            "missing_outputs": len(method_pairs) - len(matched),
            "valid_comparisons": len(valid),
            "api_failures": len(failures),
            "path_coverage_percent": (
                100.0 * len(matched) / len(method_pairs) if method_pairs else None
            ),
            "valid_coverage_percent": (
                100.0 * len(valid) / len(method_pairs) if method_pairs else None
            ),
            "osr_successes": successes,
            "macro_osr_percent": macro,
            "micro_osr_percent": micro,
        }
        dataset_row.update(
            confidence_statistics([pair["confidence"] for pair in valid])
        )
        dataset_rows.append(dataset_row)
        paper_row.update(
            {
                "macro_osr_percent": macro,
                "micro_osr_percent": micro,
                "path_coverage_percent": dataset_row["path_coverage_percent"],
                "valid_coverage_percent": dataset_row["valid_coverage_percent"],
                "valid_comparisons": len(valid),
            }
        )
        paper_rows.append(paper_row)
    return per_demo_rows, dataset_rows, paper_rows


PAIR_FIELDS = [
    "method",
    "scenario",
    "demographic",
    "identity",
    "direction",
    "source_original_relpath",
    "transformed_relpath",
    "reference_original_relpath",
    "status",
    "confidence",
    "fixed_threshold",
    "osr_indicator",
    "verification_indicator",
    "api_threshold_1e-3",
    "api_threshold_1e-4",
    "api_threshold_1e-5",
    "request_id",
    "time_used",
    "attempts",
    "http_status",
    "error_code",
    "error_message",
    "credential_label",
    "cache_hit",
    "transformed_sha256",
    "reference_sha256",
]


def export_reports(args, pairs, methods, inventory, unexpected_rows):
    export_pairs = []
    for pair in pairs:
        thresholds = pair.get("thresholds", {}) or {}
        row = dict(pair)
        row["fixed_threshold"] = args.threshold
        row["api_threshold_1e-3"] = threshold_value(thresholds, "1e-3")
        row["api_threshold_1e-4"] = threshold_value(thresholds, "1e-4")
        row["api_threshold_1e-5"] = threshold_value(thresholds, "1e-5")
        export_pairs.append(row)

    atomic_csv(args.output_dir / "facepp_s2_pairs.csv", PAIR_FIELDS, export_pairs)
    failures = [row for row in export_pairs if row.get("status") != "ok"]
    atomic_csv(args.output_dir / "facepp_s2_failures.csv", PAIR_FIELDS, failures)
    inventory_fields = [
        "method",
        "method_root",
        "root_exists",
        "intended_pairs",
        "matched_outputs",
        "missing_outputs",
        "unexpected_outputs",
        "path_coverage_percent",
    ]
    atomic_csv(
        args.output_dir / "facepp_s2_inventory.csv", inventory_fields, inventory
    )
    atomic_csv(
        args.output_dir / "facepp_s2_unexpected_outputs.csv",
        ["method", "method_root", "relative_path", "absolute_path"],
        unexpected_rows,
    )

    per_demo, datasets, paper = summarize(pairs, methods)
    per_demo_fields = list(per_demo[0].keys()) if per_demo else []
    dataset_fields = list(datasets[0].keys()) if datasets else []
    paper_fields = (
        ["method"]
        + list(DEMO_ABBREVIATIONS.values())
        + [
            "macro_osr_percent",
            "micro_osr_percent",
            "path_coverage_percent",
            "valid_coverage_percent",
            "valid_comparisons",
        ]
    )
    atomic_csv(
        args.output_dir / "facepp_s2_osr_by_demographic.csv",
        per_demo_fields,
        per_demo,
    )
    atomic_csv(
        args.output_dir / "facepp_s2_dataset_summary.csv",
        dataset_fields,
        datasets,
    )
    atomic_csv(
        args.output_dir / "facepp_s2_paper_table.csv", paper_fields, paper
    )

    lines = [
        "BFW FACE++ CROSS-PHOTO (S2) SUMMARY",
        "=" * 72,
        "Fixed confidence threshold: {:.4f}".format(args.threshold),
        "OSR success rule: confidence < threshold",
        "",
    ]
    for row in datasets:
        lines.extend(
            [
                row["method"],
                "-" * len(row["method"]),
                "Intended comparisons: {}".format(row["intended_pairs"]),
                "Matched outputs: {} ({:.4f}% path coverage)".format(
                    row["matched_outputs"], row["path_coverage_percent"]
                ),
                "Valid Face++ comparisons: {} ({:.4f}% coverage)".format(
                    row["valid_comparisons"], row["valid_coverage_percent"]
                ),
                "API failures: {}".format(row["api_failures"]),
                "Macro OSR: {}".format(
                    "NA"
                    if row["macro_osr_percent"] is None
                    else "{:.4f}%".format(row["macro_osr_percent"])
                ),
                "Pooled micro OSR: {}".format(
                    "NA"
                    if row["micro_osr_percent"] is None
                    else "{:.4f}%".format(row["micro_osr_percent"])
                ),
                "Mean/median confidence: {} / {}".format(
                    "NA"
                    if row["confidence_mean"] is None
                    else "{:.6f}".format(row["confidence_mean"]),
                    "NA"
                    if row["confidence_median"] is None
                    else "{:.6f}".format(row["confidence_median"]),
                ),
                "",
            ]
        )
    summary_path = args.output_dir / "facepp_s2_summary.txt"
    temporary = summary_path.with_name("." + summary_path.name + ".tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(str(temporary), str(summary_path))


def main():
    global requests
    args = parse_args()
    methods = resolve_methods(args)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    original_pairs, original_index = build_original_pairs(args.original_root)
    pairs, inventory, unexpected_rows = build_inventory(
        original_pairs, original_index, methods
    )

    print("BFW FACE++ S2 INVENTORY")
    print("Original directed comparisons per method: {}".format(len(original_pairs)))
    for row in inventory:
        print(
            "  {:<22} matched={:4d}/{:4d} missing={:3d} unexpected={:3d}"
            .format(
                row["method"],
                row["matched_outputs"],
                row["intended_pairs"],
                row["missing_outputs"],
                row["unexpected_outputs"],
            )
        )
    potential_calls = sum(row["matched_outputs"] for row in inventory)
    print("Potential Face++ comparisons: {}".format(potential_calls))

    metadata = {
        "script_version": SCRIPT_VERSION,
        "scenario": SCENARIO,
        "scenario_definition": (
            "transformed A vs original B and transformed B vs original A"
        ),
        "dataset_root": str(args.dataset_root),
        "original_root": str(args.original_root),
        "methods": {name: str(path) for name, path in methods.items()},
        "fixed_threshold": args.threshold,
        "osr_rule": "confidence < fixed_threshold",
        "endpoint": args.endpoint,
        "started_utc": utc_now(),
        "validate_only": bool(args.validate_only),
        "credential_source": (
            str(args.credentials_file)
            if args.credentials_file is not None
            else "FACEPP_API_KEY/FACEPP_API_SECRET"
        ),
    }
    atomic_json(args.output_dir / "facepp_s2_metadata.json", metadata)

    if args.validate_only:
        export_reports(args, pairs, methods, inventory, unexpected_rows)
        print("[DONE] Validation only; no Face++ requests were sent.")
        return

    try:
        import requests as requests_module
    except ImportError as error:
        raise RuntimeError(
            "The requests package is required for Face++ calls. Install it in "
            "the environment used for this collector."
        ) from error
    requests = requests_module

    credentials = load_credentials(args)
    metadata["credential_labels"] = [row["name"] for row in credentials]
    metadata["credential_count"] = len(credentials)
    atomic_json(args.output_dir / "facepp_s2_metadata.json", metadata)

    database_path = args.output_dir / "facepp_s2_cache.sqlite3"
    connection = open_database(database_path)
    session = requests.Session()
    session.headers.update(
        {"User-Agent": "bfw-facepp-s2-collector/{}".format(SCRIPT_VERSION)}
    )
    pool = CredentialPool(credentials)
    hash_cache = {}
    completed = 0
    cache_hits = 0

    try:
        for pair in pairs:
            if pair["transformed_path"] is None:
                continue
            transformed_hash = sha256_file(pair["transformed_path"], hash_cache)
            reference_hash = sha256_file(
                pair["reference_original_path"], hash_cache
            )
            key = cache_key(
                args.endpoint, pair["method"], transformed_hash, reference_hash
            )
            cached = get_cached(connection, key)
            if cached is not None and (
                cached["status"] == "ok"
                or (cached["status"] == "permanent_error" and not args.retry_failures)
            ):
                result = normalize_cached(cached)
                cache_hits += 1
            else:
                result = facepp_compare(
                    session=session,
                    pool=pool,
                    args=args,
                    method=pair["method"],
                    transformed_path=pair["transformed_path"],
                    reference_path=pair["reference_original_path"],
                    transformed_hash=transformed_hash,
                    reference_hash=reference_hash,
                )
                store_cached(connection, result)
            apply_result(pair, result, args.threshold)
            completed += 1
            if completed % 25 == 0 or completed == potential_calls:
                print(
                    "[{}/{}] Face++ comparisons complete ({} cache hits)"
                    .format(completed, potential_calls, cache_hits),
                    flush=True,
                )
            if completed % 100 == 0:
                export_reports(args, pairs, methods, inventory, unexpected_rows)
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted; exporting resumable partial results.")
        export_reports(args, pairs, methods, inventory, unexpected_rows)
        raise
    except Exception:
        print("\n[INFO] Error encountered; exporting resumable partial results.")
        export_reports(args, pairs, methods, inventory, unexpected_rows)
        raise
    finally:
        session.close()
        connection.close()

    export_reports(args, pairs, methods, inventory, unexpected_rows)
    metadata["completed_utc"] = utc_now()
    metadata["potential_calls"] = potential_calls
    metadata["completed_comparisons"] = completed
    metadata["cache_hits"] = cache_hits
    atomic_json(args.output_dir / "facepp_s2_metadata.json", metadata)
    print("[DONE] Results: {}".format(args.output_dir))


if __name__ == "__main__":
    main()
