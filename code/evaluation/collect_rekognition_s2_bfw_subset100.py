#!/usr/bin/env python3
"""Collect Amazon Rekognition cross-photo (S2) scores for BFW/Subset100.

For each identity with original images A and B, this script evaluates the same
directed cross-photo pairs as S2: transformed A against original B and
transformed B against original A.  Because Rekognition is asymmetric, the
clean cross-photo original is supplied as SourceImage and the transformed image
as TargetImage; this lets Rekognition search every face returned in the
transformed output instead of silently selecting only its largest face.  The API is queried with
SimilarityThreshold=0 and QualityFilter=NONE so that raw similarities can be
re-thresholded locally.  The primary paper threshold is 80, with a configurable
threshold sweep for sensitivity analysis.

Running this script without --execute performs inventory validation and writes
no billable requests.  Execution additionally requires --max-api-requests.
Successful and permanent results are stored in SQLite, making interrupted runs
safe to resume without repeating already completed comparisons.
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
import time
from collections import OrderedDict, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


SCRIPT_VERSION = "1.1"
CACHE_SCHEMA_VERSION = "1"
SCENARIO = "S2"
PROVIDER = "Amazon Rekognition"
OPERATION = "CompareFaces"
MAX_IMAGE_BYTES = 5 * 1024 * 1024
DISCOVERABLE_IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}

DEFAULT_OUTPUT_DIR = Path(
    "/home/sadegh/Demographic_Preserving/"
    "results_rekognition_s2_bfw_subset100"
)
DEFAULT_BFW_ROOT = Path(
    "/home/sadegh/Demographic_Preserving/"
    "BFWsubset_balanced_82x2_after_human"
)
DEFAULT_SUBSET100_ORIGINAL = Path(
    "/home/sadegh/stylegan2-ada-pytorch/Subset100_data/Subset100"
)
DEFAULT_DEMOGRAPHIC_ROOT = Path("/home/sadegh/Demographic_Preserving")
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

EXPECTED_IDENTITIES = {"BFW": 82, "Subset100": 100}

TRANSIENT_ERROR_CODES = {
    "InternalServerError",
    "InternalServerErrorException",
    "LimitExceededException",
    "ProvisionedThroughputExceededException",
    "RequestTimeout",
    "RequestTimeoutException",
    "ServiceUnavailable",
    "ServiceUnavailableException",
    "Throttling",
    "ThrottlingException",
    "TooManyRequestsException",
}
FATAL_AUTH_CODES = {
    "AccessDenied",
    "AccessDeniedException",
    "AuthFailure",
    "ExpiredToken",
    "ExpiredTokenException",
    "IncompleteSignature",
    "InvalidClientTokenId",
    "InvalidSignatureException",
    "MissingAuthenticationToken",
    "OptInRequired",
    "SignatureDoesNotMatch",
    "UnrecognizedClientException",
}


class FatalAwsError(RuntimeError):
    """The run cannot continue until credentials/permissions are fixed."""


class RequestBudgetExhausted(RuntimeError):
    """The explicit maximum number of billable API attempts was reached."""


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def normalize_token(value):
    return "_".join(
        part for part in str(value).strip().lower().replace("-", "_").split("_")
        if part
    )


DEMO_ALIASES = {normalize_token(value): value for value in DEMOGRAPHICS}


def parse_assignment(value, option, expected_separator="="):
    if expected_separator not in value:
        raise ValueError(
            "{} must contain {!r}: {!r}".format(
                option, expected_separator, value
            )
        )
    left, right = value.split(expected_separator, 1)
    left, right = left.strip(), right.strip()
    if not left or not right:
        raise ValueError("{} has an empty component: {!r}".format(option, value))
    return left, right


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Validate or execute Amazon Rekognition S2 comparisons for the "
            "same seven methods on BFW and Subset100."
        )
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--original-root",
        action="append",
        default=[],
        metavar="DATASET=PATH",
        help="Override an original root; may be repeated.",
    )
    parser.add_argument(
        "--method-root",
        action="append",
        default=[],
        metavar="DATASET:METHOD=PATH",
        help="Override or add a method root; may be repeated.",
    )
    parser.add_argument(
        "--subset100-c1-only",
        action="store_true",
        help=(
            "Restrict Subset100 to its three C1 edits. By default, Subset100 "
            "uses the same seven-method matrix as BFW."
        ),
    )
    parser.add_argument(
        "--only-dataset",
        action="append",
        choices=["BFW", "Subset100"],
        default=[],
        help="Restrict evaluation to one dataset; may be repeated.",
    )
    parser.add_argument(
        "--only-method",
        action="append",
        default=[],
        help="Restrict evaluation to a method label; may be repeated.",
    )
    parser.add_argument(
        "--primary-threshold",
        type=float,
        default=80.0,
        help="Primary local OSR threshold (similarity below this succeeds).",
    )
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[70.0, 80.0, 90.0, 95.0, 99.0],
        help="Local thresholds used for the sensitivity table.",
    )
    parser.add_argument(
        "--api-threshold",
        type=float,
        default=0.0,
        help="Must remain 0 to collect unfiltered Rekognition similarities.",
    )
    parser.add_argument(
        "--quality-filter",
        choices=["NONE", "AUTO", "LOW", "MEDIUM", "HIGH"],
        default="NONE",
        help="Must remain NONE for the declared paper protocol.",
    )
    parser.add_argument(
        "--region",
        default=None,
        help="AWS region. If omitted, use the normal boto3 configuration chain.",
    )
    parser.add_argument(
        "--aws-profile",
        default=None,
        help="Optional AWS shared-config profile; credentials are never logged.",
    )
    parser.add_argument(
        "--endpoint-url",
        default=None,
        help="Optional custom Rekognition endpoint, primarily for testing.",
    )
    parser.add_argument("--connect-timeout", type=float, default=10.0)
    parser.add_argument("--read-timeout", type=float, default=60.0)
    parser.add_argument("--max-attempts", type=int, default=7)
    parser.add_argument("--backoff-base", type=float, default=1.0)
    parser.add_argument("--backoff-cap", type=float, default=30.0)
    parser.add_argument("--min-interval", type=float, default=0.0)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument(
        "--retry-failures",
        action="store_true",
        help="Retry cached permanent/no-score results as well as transient ones.",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Send Rekognition requests. Omit for validation-only mode.",
    )
    parser.add_argument(
        "--max-api-requests",
        type=int,
        default=None,
        help=(
            "Required with --execute. Counts every CompareFaces attempt, "
            "including retries; cached comparisons do not count."
        ),
    )
    args = parser.parse_args()

    args.output_dir = args.output_dir.expanduser().resolve()
    if not math.isfinite(args.primary_threshold):
        parser.error("--primary-threshold must be finite")
    thresholds = list(args.thresholds) + [args.primary_threshold]
    if any(not math.isfinite(value) or value < 0 or value > 100 for value in thresholds):
        parser.error("all thresholds must be finite values in [0, 100]")
    args.thresholds = sorted(set(float(value) for value in thresholds))
    if args.api_threshold != 0.0:
        parser.error("--api-threshold must be 0 for an unfiltered score collection")
    if args.quality_filter != "NONE":
        parser.error("--quality-filter must be NONE for this declared protocol")
    if args.connect_timeout <= 0 or args.read_timeout <= 0:
        parser.error("timeouts must be positive")
    if args.max_attempts < 1:
        parser.error("--max-attempts must be positive")
    if args.backoff_base <= 0 or args.backoff_cap <= 0:
        parser.error("backoff values must be positive")
    if args.min_interval < 0:
        parser.error("--min-interval cannot be negative")
    if args.checkpoint_every < 1:
        parser.error("--checkpoint-every must be positive")
    if args.execute and (
        args.max_api_requests is None or args.max_api_requests < 1
    ):
        parser.error("--execute requires a positive --max-api-requests guard")
    if args.max_api_requests is not None and args.max_api_requests < 1:
        parser.error("--max-api-requests must be positive")
    return args


def default_dataset_specs(include_full_subset100=True):
    bfw_methods = OrderedDict(
        [
            ("DP2", DEFAULT_BFW_ROOT / "BFW_DP2"),
            ("CIAGAN", DEFAULT_BFW_ROOT / "BFW_CIAGAN"),
            (
                "C1_delta28",
                DEFAULT_BFW_ROOT / "BFW_C_race_black_svm_c1_delta28",
            ),
            (
                "C1_delta32",
                DEFAULT_BFW_ROOT / "BFW_C_race_black_svm_c1_delta32",
            ),
            (
                "C1_delta32_vpush4",
                DEFAULT_BFW_ROOT / "BFW_C_race_black_svm_c1_delta32_vpush4",
            ),
            ("StyleGAN0-3", DEFAULT_BFW_ROOT / "BFW_StyleGAN03"),
            ("StyleGAN0-4", DEFAULT_BFW_ROOT / "BFW_StyleGAN04"),
        ]
    )
    subset_methods = OrderedDict(
        [
            (
                "C1_delta28",
                DEFAULT_DEMOGRAPHIC_ROOT
                / "Subset100_C_race_black_svm_c1_delta28",
            ),
            (
                "C1_delta32",
                DEFAULT_DEMOGRAPHIC_ROOT
                / "Subset100_C_race_black_svm_c1_delta32",
            ),
            (
                "C1_delta32_vpush4",
                DEFAULT_DEMOGRAPHIC_ROOT
                / "Subset100_C_race_black_svm_c1_delta32_vpush4",
            ),
        ]
    )
    if include_full_subset100:
        subset_methods = OrderedDict(
            [
                ("DP2", DEFAULT_DEMOGRAPHIC_ROOT / "Subset100_DP2"),
                ("CIAGAN", DEFAULT_DEMOGRAPHIC_ROOT / "Subset100_CIAGAN"),
            ]
            + list(subset_methods.items())
            + [
                (
                    "StyleGAN0-3",
                    DEFAULT_DEMOGRAPHIC_ROOT / "Subset100_StyleGAN03",
                ),
                (
                    "StyleGAN0-4",
                    DEFAULT_DEMOGRAPHIC_ROOT / "Subset100_StyleGAN04",
                ),
            ]
        )
    return OrderedDict(
        [
            (
                "BFW",
                {
                    "original_root": DEFAULT_BFW_ROOT / "BFW",
                    "expected_identities": 82,
                    "methods": bfw_methods,
                },
            ),
            (
                "Subset100",
                {
                    "original_root": DEFAULT_SUBSET100_ORIGINAL,
                    "expected_identities": 100,
                    "methods": subset_methods,
                },
            ),
        ]
    )


def resolve_dataset_specs(args):
    specs = default_dataset_specs(not args.subset100_c1_only)
    for value in args.original_root:
        dataset, path_text = parse_assignment(value, "--original-root")
        if dataset not in specs:
            raise ValueError("Unknown dataset in --original-root: {}".format(dataset))
        specs[dataset]["original_root"] = Path(path_text).expanduser().resolve()
    for value in args.method_root:
        left, path_text = parse_assignment(value, "--method-root")
        if ":" not in left:
            raise ValueError(
                "--method-root must be DATASET:METHOD=PATH: {!r}".format(value)
            )
        dataset, method = left.split(":", 1)
        dataset, method = dataset.strip(), method.strip()
        if dataset not in specs or not method:
            raise ValueError("Invalid dataset/method in --method-root: {!r}".format(value))
        specs[dataset]["methods"][method] = Path(path_text).expanduser().resolve()

    if args.only_dataset:
        wanted = set(args.only_dataset)
        specs = OrderedDict((key, value) for key, value in specs.items() if key in wanted)
    if args.only_method:
        wanted_methods = set(args.only_method)
        known_methods = {
            method for spec in specs.values() for method in spec["methods"]
        }
        unknown = wanted_methods - known_methods
        if unknown:
            raise ValueError("Unknown --only-method values: {}".format(sorted(unknown)))
        for spec in specs.values():
            spec["methods"] = OrderedDict(
                (name, path)
                for name, path in spec["methods"].items()
                if name in wanted_methods
            )
        specs = OrderedDict(
            (name, spec) for name, spec in specs.items() if spec["methods"]
        )
    if not specs:
        raise ValueError("No datasets/methods remain after filtering")
    return specs


def posix_relative(path, root):
    return PurePosixPath(*path.relative_to(root).parts).as_posix()


def canonical_image_key(relative):
    parts = PurePosixPath(relative).parts
    demo_positions = [
        (index, DEMO_ALIASES[normalize_token(part)])
        for index, part in enumerate(parts)
        if normalize_token(part) in DEMO_ALIASES
    ]
    if len(demo_positions) != 1:
        raise ValueError(
            "Expected exactly one demographic folder in {!r}; found {}".format(
                relative, len(demo_positions)
            )
        )
    demo_index, demographic = demo_positions[0]
    if len(parts) < demo_index + 3:
        raise ValueError(
            "Expected demographic/identity/image within {!r}".format(relative)
        )
    identity = parts[demo_index + 1]
    image_stem = Path(parts[-1]).stem
    return (demographic, identity.casefold(), image_stem.casefold())


def image_index(root):
    if not root.is_dir():
        raise FileNotFoundError("Image root not found: {}".format(root))
    index = {}
    non_jpg = []
    for path in sorted(root.rglob("*"), key=lambda value: value.as_posix().casefold()):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in DISCOVERABLE_IMAGE_EXTENSIONS:
            continue
        if path.suffix != ".jpg":
            non_jpg.append(posix_relative(path, root))
            continue
        relative = posix_relative(path, root)
        key = canonical_image_key(relative)
        if key in index:
            raise ValueError(
                "Ambiguous canonical image key under {}: {} and {}".format(
                    root, index[key][0], path
                )
            )
        index[key] = (path, relative)
    if non_jpg:
        raise ValueError(
            "Image tree must contain lowercase .jpg files only: {} has {} "
            "other image file(s), e.g. {}".format(
                root, len(non_jpg), non_jpg[:5]
            )
        )
    if not index:
        raise ValueError("No lowercase .jpg images found under {}".format(root))
    return index


def local_image_error(path):
    suffix = path.suffix.lower()
    if path.suffix != ".jpg":
        return "unsupported_extension:{}".format(suffix or "none")
    try:
        size = path.stat().st_size
    except OSError as error:
        return "stat_error:{}".format(error)
    if size <= 0:
        return "empty_file"
    if size > MAX_IMAGE_BYTES:
        return "file_exceeds_5MiB:{}".format(size)
    return ""


def build_original_pairs(dataset, root, expected_identities):
    originals = image_index(root)
    by_identity = defaultdict(list)
    for key, (path, relative) in originals.items():
        demographic, identity_key, _stem = key
        parts = PurePosixPath(relative).parts
        demo_index = next(
            index
            for index, part in enumerate(parts)
            if normalize_token(part) in DEMO_ALIASES
        )
        identity_display = parts[demo_index + 1]
        by_identity[(demographic, identity_key, identity_display)].append(
            (key, path, relative)
        )

    found_demos = sorted({key[0] for key in by_identity})
    if found_demos != sorted(DEMOGRAPHICS):
        raise ValueError(
            "{} expected demographics {}, found {}".format(
                dataset, sorted(DEMOGRAPHICS), found_demos
            )
        )
    for demographic in DEMOGRAPHICS:
        identities = [key for key in by_identity if key[0] == demographic]
        if len(identities) != expected_identities:
            raise ValueError(
                "{} {} has {} identities; expected {}".format(
                    dataset, demographic, len(identities), expected_identities
                )
            )

    rows = []
    for (demographic, _identity_key, identity), images in sorted(by_identity.items()):
        images = sorted(images, key=lambda value: value[2].casefold())
        if len(images) != 2:
            raise ValueError(
                "{} {}/{} has {} originals; expected exactly 2".format(
                    dataset, demographic, identity, len(images)
                )
            )
        for index in range(2):
            source_key, source_path, source_relative = images[index]
            _reference_key, reference_path, reference_relative = images[1 - index]
            source_error = local_image_error(source_path)
            reference_error = local_image_error(reference_path)
            if source_error or reference_error:
                raise ValueError(
                    "Invalid original image for Rekognition: {} {}".format(
                        source_path if source_error else reference_path,
                        source_error or reference_error,
                    )
                )
            rows.append(
                {
                    "dataset": dataset,
                    "demographic": demographic,
                    "identity": identity,
                    "source_key": source_key,
                    "source_original_path": source_path,
                    "source_original_relpath": source_relative,
                    "reference_original_path": reference_path,
                    "reference_original_relpath": reference_relative,
                    "crossphoto_pair": "transformed({}) vs original({})".format(
                        PurePosixPath(source_relative).stem,
                        PurePosixPath(reference_relative).stem,
                    ),
                    "api_direction": "original({})->transformed({})".format(
                        PurePosixPath(reference_relative).stem,
                        PurePosixPath(source_relative).stem,
                    ),
                }
            )
    expected = 8 * expected_identities * 2
    if len(rows) != expected:
        raise ValueError(
            "{} expected {} directed comparisons, found {}".format(
                dataset, expected, len(rows)
            )
        )
    return rows, originals


def build_inventory(specs):
    all_rows = []
    inventory_rows = []
    unexpected_rows = []
    selected_methods = OrderedDict()
    for dataset, spec in specs.items():
        original_pairs, original_index = build_original_pairs(
            dataset,
            spec["original_root"],
            spec["expected_identities"],
        )
        original_keys = set(original_index)
        selected_methods[dataset] = list(spec["methods"])
        for method, method_root in spec["methods"].items():
            transformed = image_index(method_root)
            transformed_keys = set(transformed)
            unexpected = sorted(transformed_keys - original_keys)
            for key in unexpected:
                path, relative = transformed[key]
                unexpected_rows.append(
                    {
                        "dataset": dataset,
                        "method": method,
                        "method_root": str(method_root),
                        "relative_path": relative,
                        "absolute_path": str(path),
                    }
                )

            matched, local_rejected = 0, 0
            for original in original_pairs:
                row = dict(original)
                row.update(
                    {
                        "method": method,
                        "method_root": str(method_root),
                        "scenario": SCENARIO,
                        "transformed_path": None,
                        "transformed_relpath": "",
                        "local_error": "",
                        "status": "missing_output",
                    }
                )
                match = transformed.get(original["source_key"])
                if match is not None:
                    matched += 1
                    row["transformed_path"] = match[0]
                    row["transformed_relpath"] = match[1]
                    row["local_error"] = local_image_error(match[0])
                    if row["local_error"]:
                        local_rejected += 1
                        row["status"] = "local_error"
                    else:
                        row["status"] = "pending"
                all_rows.append(row)
            inventory_rows.append(
                {
                    "dataset": dataset,
                    "method": method,
                    "original_root": str(spec["original_root"]),
                    "method_root": str(method_root),
                    "intended_pairs": len(original_pairs),
                    "matched_outputs": matched,
                    "missing_outputs": len(original_pairs) - matched,
                    "local_rejected": local_rejected,
                    "billable_candidates": matched - local_rejected,
                    "unexpected_outputs": len(unexpected),
                    "path_coverage_percent": 100.0 * matched / len(original_pairs),
                }
            )
    return all_rows, inventory_rows, unexpected_rows, selected_methods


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
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    os.replace(str(temporary), str(path))


def atomic_text(path, text_value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(text_value, encoding="utf-8")
    os.replace(str(temporary), str(path))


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
            provider TEXT NOT NULL,
            operation TEXT NOT NULL,
            region TEXT NOT NULL,
            endpoint_url TEXT,
            api_threshold REAL NOT NULL,
            quality_filter TEXT NOT NULL,
            transformed_sha256 TEXT NOT NULL,
            reference_sha256 TEXT NOT NULL,
            status TEXT NOT NULL,
            similarity REAL,
            match_count INTEGER,
            invalid_similarity_count INTEGER,
            unmatched_count INTEGER,
            target_face_count INTEGER,
            source_face_confidence REAL,
            target_face_confidence REAL,
            source_bounding_box_json TEXT,
            target_bounding_box_json TEXT,
            target_quality_json TEXT,
            target_pose_json TEXT,
            request_id TEXT,
            http_status INTEGER,
            attempts INTEGER NOT NULL,
            latency_ms INTEGER,
            error_code TEXT,
            error_message TEXT,
            response_json TEXT,
            updated_utc TEXT NOT NULL
        )
        """
    )
    connection.commit()
    return connection


def make_cache_key(args, region, transformed_hash, reference_hash):
    payload = "\0".join(
        [
            CACHE_SCHEMA_VERSION,
            PROVIDER,
            OPERATION,
            region,
            args.endpoint_url or "",
            str(args.api_threshold),
            args.quality_filter,
            reference_hash,
            transformed_hash,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def get_cached(connection, cache_key_value):
    row = connection.execute(
        "SELECT * FROM responses WHERE cache_key = ?", (cache_key_value,)
    ).fetchone()
    return dict(row) if row is not None else None


def json_or_empty(value):
    if not value:
        return {}
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return {}


def normalize_cached(row):
    output = dict(row)
    for field in [
        "source_bounding_box",
        "target_bounding_box",
        "target_quality",
        "target_pose",
        "response",
    ]:
        output[field] = json_or_empty(output.get(field + "_json"))
    output["cache_hit"] = 1
    return output


def store_cached(connection, result):
    connection.execute(
        """
        INSERT OR REPLACE INTO responses (
            cache_key, provider, operation, region, endpoint_url,
            api_threshold, quality_filter, transformed_sha256,
            reference_sha256, status, similarity, match_count,
            invalid_similarity_count, unmatched_count, target_face_count, source_face_confidence,
            target_face_confidence, source_bounding_box_json,
            target_bounding_box_json, target_quality_json,
            target_pose_json, request_id, http_status,
            attempts, latency_ms, error_code, error_message, response_json,
            updated_utc
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                  ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            result["cache_key"],
            PROVIDER,
            OPERATION,
            result["region"],
            result.get("endpoint_url"),
            result["api_threshold"],
            result["quality_filter"],
            result["transformed_sha256"],
            result["reference_sha256"],
            result["status"],
            result.get("similarity"),
            result.get("match_count"),
            result.get("invalid_similarity_count"),
            result.get("unmatched_count"),
            result.get("target_face_count"),
            result.get("source_face_confidence"),
            result.get("target_face_confidence"),
            json.dumps(result.get("source_bounding_box", {}), sort_keys=True),
            json.dumps(result.get("target_bounding_box", {}), sort_keys=True),
            json.dumps(result.get("target_quality", {}), sort_keys=True),
            json.dumps(result.get("target_pose", {}), sort_keys=True),
            result.get("request_id"),
            result.get("http_status"),
            result.get("attempts", 0),
            result.get("latency_ms"),
            result.get("error_code"),
            result.get("error_message"),
            json.dumps(result.get("response", {}), sort_keys=True, default=str),
            result.get("updated_utc") or utc_now(),
        ),
    )
    connection.commit()


class ApiBudget(object):
    def __init__(self, maximum):
        self.maximum = maximum
        self.used = 0

    def consume(self):
        if self.maximum is not None and self.used >= self.maximum:
            raise RequestBudgetExhausted(
                "Maximum API request count ({}) reached".format(self.maximum)
            )
        self.used += 1


def safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def error_result(
    args,
    region,
    cache_key_value,
    transformed_hash,
    reference_hash,
    status,
    attempts,
    started,
    error_code,
    error_message,
    http_status=None,
    request_id="",
):
    return {
        "cache_key": cache_key_value,
        "region": region,
        "endpoint_url": args.endpoint_url,
        "api_threshold": args.api_threshold,
        "quality_filter": args.quality_filter,
        "transformed_sha256": transformed_hash,
        "reference_sha256": reference_hash,
        "status": status,
        "similarity": None,
        "match_count": None,
        "invalid_similarity_count": None,
        "unmatched_count": None,
        "target_face_count": None,
        "source_face_confidence": None,
        "target_face_confidence": None,
        "request_id": request_id,
        "http_status": http_status,
        "attempts": attempts,
        "latency_ms": int(1000 * (time.monotonic() - started)),
        "error_code": error_code,
        "error_message": error_message,
        "response": {},
        "cache_hit": 0,
        "updated_utc": utc_now(),
    }


def rekognition_compare(
    client,
    client_error_class,
    boto_core_error_class,
    fatal_boto_error_classes,
    args,
    region,
    transformed_path,
    reference_path,
    transformed_hash,
    reference_hash,
    cache_key_value,
    budget,
):
    total_started = time.monotonic()
    transformed_bytes = transformed_path.read_bytes()
    reference_bytes = reference_path.read_bytes()
    last_code, last_message, last_http, last_request_id = "", "", None, ""

    for attempt in range(1, args.max_attempts + 1):
        budget.consume()
        started = time.monotonic()
        try:
            response = client.compare_faces(
                SourceImage={"Bytes": reference_bytes},
                TargetImage={"Bytes": transformed_bytes},
                SimilarityThreshold=args.api_threshold,
                QualityFilter=args.quality_filter,
            )
            metadata = response.get("ResponseMetadata", {}) or {}
            matches = response.get("FaceMatches", []) or []
            unmatched = response.get("UnmatchedFaces", []) or []
            source_face = response.get("SourceImageFace", {}) or {}
            valid_matches = []
            invalid_similarity_count = 0
            for match in matches:
                similarity = safe_float(match.get("Similarity"))
                if (
                    similarity is None
                    or not math.isfinite(similarity)
                    or similarity < 0.0
                    or similarity > 100.0
                ):
                    invalid_similarity_count += 1
                else:
                    valid_matches.append((similarity, match))
            best_similarity, best_match = (
                max(valid_matches, key=lambda item: item[0])
                if valid_matches
                else (None, None)
            )
            best_face = (best_match or {}).get("Face", {}) or {}
            status = "ok" if best_match is not None else "no_match_score"
            result = {
                "cache_key": cache_key_value,
                "region": region,
                "endpoint_url": args.endpoint_url,
                "api_threshold": args.api_threshold,
                "quality_filter": args.quality_filter,
                "transformed_sha256": transformed_hash,
                "reference_sha256": reference_hash,
                "status": status,
                "similarity": best_similarity,
                "match_count": len(matches),
                "invalid_similarity_count": invalid_similarity_count,
                "unmatched_count": len(unmatched),
                "target_face_count": len(matches) + len(unmatched),
                "source_face_confidence": safe_float(source_face.get("Confidence")),
                "target_face_confidence": safe_float(best_face.get("Confidence")),
                "source_bounding_box": source_face.get("BoundingBox", {}) or {},
                "target_bounding_box": best_face.get("BoundingBox", {}) or {},
                "target_quality": best_face.get("Quality", {}) or {},
                "target_pose": best_face.get("Pose", {}) or {},
                "request_id": metadata.get("RequestId", ""),
                "http_status": metadata.get("HTTPStatusCode"),
                "attempts": attempt,
                "latency_ms": int(1000 * (time.monotonic() - total_started)),
                "error_code": "" if status == "ok" else "NO_MATCH_SCORE",
                "error_message": (
                    "" if status == "ok" else "CompareFaces returned no similarity"
                ),
                "response": response,
                "cache_hit": 0,
                "updated_utc": utc_now(),
            }
            elapsed = time.monotonic() - started
            if args.min_interval > elapsed:
                time.sleep(args.min_interval - elapsed)
            return result
        except fatal_boto_error_classes as error:
            raise FatalAwsError(
                "AWS credentials could not be resolved: {}".format(error)
            ) from error
        except client_error_class as error:
            response = getattr(error, "response", {}) or {}
            error_payload = response.get("Error", {}) or {}
            metadata = response.get("ResponseMetadata", {}) or {}
            last_code = str(error_payload.get("Code", type(error).__name__))
            last_message = str(error_payload.get("Message", error))
            last_http = metadata.get("HTTPStatusCode")
            request_id = metadata.get("RequestId", "")
            last_request_id = request_id
            if last_code in FATAL_AUTH_CODES:
                raise FatalAwsError(
                    "AWS authentication/authorization failed ({}): {}".format(
                        last_code, last_message
                    )
                ) from error
            transient = (
                last_code in TRANSIENT_ERROR_CODES
                or last_http == 429
                or (last_http is not None and int(last_http) >= 500)
            )
            if not transient:
                return error_result(
                    args,
                    region,
                    cache_key_value,
                    transformed_hash,
                    reference_hash,
                    "permanent_error",
                    attempt,
                    total_started,
                    last_code,
                    last_message,
                    last_http,
                    request_id,
                )
        except boto_core_error_class as error:
            last_code = type(error).__name__
            last_message = str(error)
            last_http = None

        if attempt < args.max_attempts:
            delay = min(args.backoff_cap, args.backoff_base * (2 ** (attempt - 1)))
            delay += random.uniform(0.0, min(1.0, delay * 0.2))
            print(
                "[WARN] transient Rekognition failure {}/{} ({}); retrying "
                "in {:.1f}s".format(attempt, args.max_attempts, last_code, delay),
                flush=True,
            )
            time.sleep(delay)

    return error_result(
        args,
        region,
        cache_key_value,
        transformed_hash,
        reference_hash,
        "transient_error",
        args.max_attempts,
        total_started,
        last_code,
        last_message,
        last_http,
        last_request_id,
    )


def apply_result(pair, result, primary_threshold):
    for field in [
        "status",
        "similarity",
        "match_count",
        "invalid_similarity_count",
        "unmatched_count",
        "target_face_count",
        "source_face_confidence",
        "target_face_confidence",
        "request_id",
        "http_status",
        "attempts",
        "latency_ms",
        "error_code",
        "error_message",
        "cache_hit",
        "transformed_sha256",
        "reference_sha256",
        "updated_utc",
    ]:
        pair[field] = result.get(field)
    for field in [
        "source_bounding_box",
        "target_bounding_box",
        "target_quality",
        "target_pose",
    ]:
        pair[field] = result.get(field, {}) or {}
    if pair.get("status") == "ok" and pair.get("similarity") is not None:
        pair["osr_indicator"] = int(float(pair["similarity"]) < primary_threshold)
        pair["verification_indicator"] = int(
            float(pair["similarity"]) >= primary_threshold
        )
    else:
        pair["osr_indicator"] = None
        pair["verification_indicator"] = None


def percentile(values, quantile):
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * quantile
    lower, upper = int(math.floor(position)), int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def similarity_statistics(values):
    values = [float(value) for value in values]
    if not values:
        return {
            "similarity_mean": None,
            "similarity_median": None,
            "similarity_std": None,
            "similarity_min": None,
            "similarity_q25": None,
            "similarity_q75": None,
            "similarity_max": None,
        }
    return {
        "similarity_mean": statistics.mean(values),
        "similarity_median": statistics.median(values),
        "similarity_std": statistics.pstdev(values) if len(values) > 1 else 0.0,
        "similarity_min": min(values),
        "similarity_q25": percentile(values, 0.25),
        "similarity_q75": percentile(values, 0.75),
        "similarity_max": max(values),
    }


def ordered_dataset_methods(selected_methods):
    for dataset, methods in selected_methods.items():
        for method in methods:
            yield dataset, method


def summarize_at_threshold(pairs, selected_methods, threshold):
    per_demo_rows, dataset_rows, paper_rows = [], [], []
    for dataset, method in ordered_dataset_methods(selected_methods):
        method_pairs = [
            row for row in pairs
            if row["dataset"] == dataset and row["method"] == method
        ]
        demo_osrs = []
        paper_row = {"dataset": dataset, "method": method, "threshold": threshold}
        for demographic in DEMOGRAPHICS:
            subset = [row for row in method_pairs if row["demographic"] == demographic]
            matched = [row for row in subset if row.get("transformed_path") is not None]
            valid = [
                row for row in subset
                if row.get("status") == "ok" and row.get("similarity") is not None
            ]
            failures = [
                row for row in matched
                if row.get("status") not in {"ok", "pending"}
            ]
            successes = sum(float(row["similarity"]) < threshold for row in valid)
            osr = 100.0 * successes / len(valid) if valid else None
            if osr is not None:
                demo_osrs.append(osr)
            paper_row[DEMO_ABBREVIATIONS[demographic]] = osr
            result = {
                "dataset": dataset,
                "method": method,
                "scenario": SCENARIO,
                "threshold": threshold,
                "demographic": demographic,
                "abbreviation": DEMO_ABBREVIATIONS[demographic],
                "intended_pairs": len(subset),
                "matched_outputs": len(matched),
                "missing_outputs": len(subset) - len(matched),
                "valid_comparisons": len(valid),
                "comparison_failures": len(failures),
                "path_coverage_percent": 100.0 * len(matched) / len(subset),
                "valid_coverage_percent": 100.0 * len(valid) / len(subset),
                "osr_successes": successes,
                "osr_percent": osr,
                "osr_lower_bound_over_intended_percent": (
                    100.0 * successes / len(subset) if subset else None
                ),
                "pending_comparisons": sum(
                    int(row.get("status") == "pending") for row in subset
                ),
                "multiple_transformed_target_faces": sum(
                    int((row.get("target_face_count") or 0) > 1) for row in valid
                ),
            }
            result.update(similarity_statistics([row["similarity"] for row in valid]))
            per_demo_rows.append(result)

        matched = [row for row in method_pairs if row.get("transformed_path") is not None]
        valid = [
            row for row in method_pairs
            if row.get("status") == "ok" and row.get("similarity") is not None
        ]
        failures = [
            row for row in matched if row.get("status") not in {"ok", "pending"}
        ]
        successes = sum(float(row["similarity"]) < threshold for row in valid)
        micro = 100.0 * successes / len(valid) if valid else None
        macro = statistics.mean(demo_osrs) if len(demo_osrs) == len(DEMOGRAPHICS) else None
        result = {
            "dataset": dataset,
            "method": method,
            "scenario": SCENARIO,
            "threshold": threshold,
            "intended_pairs": len(method_pairs),
            "matched_outputs": len(matched),
            "missing_outputs": len(method_pairs) - len(matched),
            "valid_comparisons": len(valid),
            "comparison_failures": len(failures),
            "path_coverage_percent": (
                100.0 * len(matched) / len(method_pairs) if method_pairs else None
            ),
            "valid_coverage_percent": (
                100.0 * len(valid) / len(method_pairs) if method_pairs else None
            ),
            "osr_successes": successes,
            "demographics_with_valid_scores": len(demo_osrs),
            "pending_comparisons": sum(
                int(row.get("status") == "pending") for row in method_pairs
            ),
            "macro_osr_percent": macro,
            "micro_osr_percent": micro,
            "osr_lower_bound_over_intended_percent": (
                100.0 * successes / len(method_pairs) if method_pairs else None
            ),
            "multiple_transformed_target_faces": sum(
                int((row.get("target_face_count") or 0) > 1) for row in valid
            ),
        }
        result.update(similarity_statistics([row["similarity"] for row in valid]))
        dataset_rows.append(result)
        paper_row.update(
            {
                "macro_osr_percent": macro,
                "micro_osr_percent": micro,
                "path_coverage_percent": result["path_coverage_percent"],
                "valid_coverage_percent": result["valid_coverage_percent"],
                "valid_comparisons": len(valid),
            }
        )
        paper_rows.append(paper_row)
    return per_demo_rows, dataset_rows, paper_rows


PAIR_FIELDS = [
    "dataset",
    "method",
    "scenario",
    "demographic",
    "identity",
    "crossphoto_pair",
    "api_direction",
    "source_original_relpath",
    "transformed_relpath",
    "reference_original_relpath",
    "source_original_path",
    "transformed_path",
    "reference_original_path",
    "status",
    "local_error",
    "similarity",
    "invalid_similarity_count",
    "primary_threshold",
    "osr_indicator",
    "verification_indicator",
    "match_count",
    "unmatched_count",
    "target_face_count",
    "original_source_face_confidence",
    "transformed_target_face_confidence",
    "original_source_bounding_box_json",
    "transformed_target_bounding_box_json",
    "transformed_target_quality_json",
    "transformed_target_pose_json",
    "request_id",
    "http_status",
    "attempts",
    "latency_ms",
    "error_code",
    "error_message",
    "cache_hit",
    "transformed_sha256",
    "reference_sha256",
    "score_updated_utc",
]


def value_or_na(value, precision=4):
    if value is None:
        return "NA"
    return ("{:.%df}" % precision).format(float(value))


def export_reports(args, pairs, inventory, unexpected_rows, selected_methods):
    export_pairs = []
    for pair in pairs:
        row = dict(pair)
        row["primary_threshold"] = args.primary_threshold
        row["score_updated_utc"] = row.get("updated_utc", "")
        row["original_source_face_confidence"] = row.get(
            "source_face_confidence"
        )
        row["transformed_target_face_confidence"] = row.get(
            "target_face_confidence"
        )
        row["original_source_bounding_box_json"] = json.dumps(
            row.get("source_bounding_box", {}), sort_keys=True
        )
        row["transformed_target_bounding_box_json"] = json.dumps(
            row.get("target_bounding_box", {}), sort_keys=True
        )
        row["transformed_target_quality_json"] = json.dumps(
            row.get("target_quality", {}), sort_keys=True
        )
        row["transformed_target_pose_json"] = json.dumps(
            row.get("target_pose", {}), sort_keys=True
        )
        export_pairs.append(row)
    atomic_csv(args.output_dir / "rekognition_s2_pairs.csv", PAIR_FIELDS, export_pairs)
    failure_rows = [
        row for row in export_pairs if row.get("status") not in {"ok", "pending"}
    ]
    atomic_csv(
        args.output_dir / "rekognition_s2_failures.csv", PAIR_FIELDS, failure_rows
    )

    inventory_fields = [
        "dataset",
        "method",
        "original_root",
        "method_root",
        "intended_pairs",
        "matched_outputs",
        "missing_outputs",
        "local_rejected",
        "billable_candidates",
        "unexpected_outputs",
        "path_coverage_percent",
    ]
    atomic_csv(
        args.output_dir / "rekognition_s2_inventory.csv",
        inventory_fields,
        inventory,
    )
    atomic_csv(
        args.output_dir / "rekognition_s2_unexpected_outputs.csv",
        ["dataset", "method", "method_root", "relative_path", "absolute_path"],
        unexpected_rows,
    )

    per_demo, datasets, paper = summarize_at_threshold(
        pairs, selected_methods, args.primary_threshold
    )
    atomic_csv(
        args.output_dir / "rekognition_s2_osr_by_demographic.csv",
        list(per_demo[0]) if per_demo else [],
        per_demo,
    )
    atomic_csv(
        args.output_dir / "rekognition_s2_dataset_summary.csv",
        list(datasets[0]) if datasets else [],
        datasets,
    )
    paper_fields = (
        ["dataset", "method", "threshold"]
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
        args.output_dir / "rekognition_s2_paper_table.csv",
        paper_fields,
        paper,
    )

    sweep_rows = []
    sweep_lookup = {}
    for threshold in args.thresholds:
        _per_demo, threshold_datasets, _paper = summarize_at_threshold(
            pairs, selected_methods, threshold
        )
        for row in threshold_datasets:
            sweep_rows.append(row)
            sweep_lookup[(row["dataset"], row["method"], threshold)] = row
    atomic_csv(
        args.output_dir / "rekognition_s2_threshold_sweep.csv",
        list(sweep_rows[0]) if sweep_rows else [],
        sweep_rows,
    )

    comparison_rows = []
    subset_methods = set(selected_methods.get("Subset100", []))
    shared_methods = [
        method
        for method in selected_methods.get("BFW", [])
        if method in subset_methods
    ]
    for method in shared_methods:
        bfw = sweep_lookup.get(("BFW", method, args.primary_threshold))
        subset = sweep_lookup.get(("Subset100", method, args.primary_threshold))
        if bfw is None or subset is None:
            continue
        bfw_macro, subset_macro = bfw["macro_osr_percent"], subset["macro_osr_percent"]
        bfw_micro, subset_micro = bfw["micro_osr_percent"], subset["micro_osr_percent"]
        comparison_rows.append(
            {
                "method": method,
                "threshold": args.primary_threshold,
                "bfw_macro_osr_percent": bfw_macro,
                "subset100_macro_osr_percent": subset_macro,
                "subset100_minus_bfw_macro_points": (
                    subset_macro - bfw_macro
                    if bfw_macro is not None and subset_macro is not None
                    else None
                ),
                "bfw_micro_osr_percent": bfw_micro,
                "subset100_micro_osr_percent": subset_micro,
                "subset100_minus_bfw_micro_points": (
                    subset_micro - bfw_micro
                    if bfw_micro is not None and subset_micro is not None
                    else None
                ),
                "bfw_valid_coverage_percent": bfw["valid_coverage_percent"],
                "subset100_valid_coverage_percent": subset["valid_coverage_percent"],
            }
        )
    comparison_fields = [
        "method",
        "threshold",
        "bfw_macro_osr_percent",
        "subset100_macro_osr_percent",
        "subset100_minus_bfw_macro_points",
        "bfw_micro_osr_percent",
        "subset100_micro_osr_percent",
        "subset100_minus_bfw_micro_points",
        "bfw_valid_coverage_percent",
        "subset100_valid_coverage_percent",
    ]
    atomic_csv(
        args.output_dir / "rekognition_s2_bfw_subset100_method_comparison.csv",
        comparison_fields,
        comparison_rows,
    )

    lines = [
        "AMAZON REKOGNITION CROSS-PHOTO (S2) SUMMARY",
        "=" * 76,
        "Protocol pairs: transformed A vs original B, and transformed B vs original A",
        "API orientation: cross-photo original is SourceImage; transformed output",
        "                 is TargetImage (all transformed faces are searched)",
        "API SimilarityThreshold: {:.1f}".format(args.api_threshold),
        "API QualityFilter: {}".format(args.quality_filter),
        "Primary OSR threshold: {:.1f}".format(args.primary_threshold),
        "OSR success rule: Rekognition similarity < primary threshold",
        "Macro OSR: unweighted mean across the eight demographic-group OSRs",
        "Failures are excluded from conditional OSR and retained in coverage.",
        "",
    ]
    for row in datasets:
        label = "{} / {}".format(row["dataset"], row["method"])
        lines.extend(
            [
                label,
                "-" * len(label),
                "Intended comparisons: {}".format(row["intended_pairs"]),
                "Matched outputs: {} ({}% path coverage)".format(
                    row["matched_outputs"],
                    value_or_na(row["path_coverage_percent"]),
                ),
                "Valid comparisons: {} ({}% valid coverage)".format(
                    row["valid_comparisons"],
                    value_or_na(row["valid_coverage_percent"]),
                ),
                "Comparison failures: {}".format(row["comparison_failures"]),
                "Pending comparisons: {}".format(row["pending_comparisons"]),
                "Demographic groups with valid scores: {}/8".format(
                    row["demographics_with_valid_scores"]
                ),
                "Macro OSR: {}%".format(value_or_na(row["macro_osr_percent"])),
                "Pooled micro OSR: {}%".format(
                    value_or_na(row["micro_osr_percent"])
                ),
                "Mean / median similarity: {} / {}".format(
                    value_or_na(row["similarity_mean"], 6),
                    value_or_na(row["similarity_median"], 6),
                ),
                "Multiple-face transformed targets: {}".format(
                    row["multiple_transformed_target_faces"]
                ),
                "",
            ]
        )
    atomic_text(
        args.output_dir / "rekognition_s2_summary.txt",
        "\n".join(lines) + "\n",
    )


def print_inventory(inventory):
    print("AMAZON REKOGNITION S2 INVENTORY")
    print("No API requests have been sent at this stage.")
    for row in inventory:
        print(
            "  {:<9} {:<22} matched={:4d}/{:4d} missing={:3d} "
            "local_reject={:3d} unexpected={:3d}".format(
                row["dataset"],
                row["method"],
                row["matched_outputs"],
                row["intended_pairs"],
                row["missing_outputs"],
                row["local_rejected"],
                row["unexpected_outputs"],
            )
        )
    print(
        "Billable candidates before consulting the resume cache: {}".format(
            sum(row["billable_candidates"] for row in inventory)
        )
    )


def make_boto_client(args):
    try:
        import boto3
        from botocore.config import Config
        from botocore.exceptions import (
            BotoCoreError,
            ClientError,
            CredentialRetrievalError,
            NoCredentialsError,
            PartialCredentialsError,
        )
    except ImportError as error:
        raise RuntimeError(
            "boto3/botocore are required only for --execute. Install boto3 in "
            "the environment used for this collector."
        ) from error

    session = boto3.Session(profile_name=args.aws_profile, region_name=args.region)
    region = session.region_name
    if not region:
        raise RuntimeError(
            "No AWS region resolved. Pass --region or configure a default region."
        )
    config = Config(
        connect_timeout=args.connect_timeout,
        read_timeout=args.read_timeout,
        retries={"total_max_attempts": 1, "mode": "standard"},
        user_agent_extra="demographic-preserving-s2/{}".format(SCRIPT_VERSION),
    )
    client = session.client(
        "rekognition", region_name=region, endpoint_url=args.endpoint_url, config=config
    )
    fatal_boto_errors = (
        NoCredentialsError,
        PartialCredentialsError,
        CredentialRetrievalError,
    )
    return client, region, ClientError, BotoCoreError, fatal_boto_errors


@contextmanager
def execution_lock(path):
    """Hold a process lock so concurrent runs cannot duplicate paid calls."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+", encoding="utf-8")
    acquired = False
    try:
        if os.name == "nt":
            import msvcrt

            handle.seek(0, os.SEEK_END)
            if handle.tell() == 0:
                handle.write(" ")
                handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError(
                    "Another Rekognition collector holds {}".format(path)
                ) from error
        else:
            import fcntl

            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                raise RuntimeError(
                    "Another Rekognition collector holds {}".format(path)
                ) from error
        acquired = True
        handle.seek(0)
        handle.truncate()
        handle.write("pid={} started={}\n".format(os.getpid(), utc_now()))
        handle.flush()
        yield
    finally:
        try:
            if acquired:
                handle.seek(0)
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        finally:
            handle.close()


def pair_status_counts(pairs):
    counts = defaultdict(int)
    for pair in pairs:
        counts[pair.get("status", "unknown")] += 1
    return dict(sorted(counts.items()))


def update_execution_metadata(
    args,
    metadata,
    pairs,
    run_state,
    completed,
    cache_hits,
    api_attempts,
    error=None,
):
    payload = dict(metadata)
    payload.update(
        {
            "run_state": run_state,
            "last_updated_utc": utc_now(),
            "processed_comparisons_this_run": completed,
            "cache_hits_this_run": cache_hits,
            "new_api_attempts_this_run": api_attempts,
            "pair_status_counts": pair_status_counts(pairs),
        }
    )
    if run_state == "complete":
        payload["completed_utc"] = utc_now()
    if error is not None:
        payload["last_error_type"] = type(error).__name__
        payload["last_error"] = str(error)
    atomic_json(args.output_dir / "rekognition_s2_metadata.json", payload)


def execute_collection(
    args,
    pairs,
    inventory,
    unexpected_rows,
    selected_methods,
    metadata,
    potential_calls,
):
    with execution_lock(args.output_dir / "rekognition_s2_execution.lock"):
        connection = None
        budget = ApiBudget(args.max_api_requests)
        hash_cache = {}
        completed, cache_hits = 0, 0
        try:
            (
                client,
                region,
                client_error_class,
                boto_core_error_class,
                fatal_boto_error_classes,
            ) = make_boto_client(args)
            metadata["resolved_region"] = region
            update_execution_metadata(
                args, metadata, pairs, "running", completed, cache_hits, budget.used
            )
            connection = open_database(
                args.output_dir
                / "rekognition_s2_cache_v{}.sqlite3".format(CACHE_SCHEMA_VERSION)
            )

            for pair in pairs:
                if pair.get("status") != "pending":
                    continue
                transformed_hash = sha256_file(pair["transformed_path"], hash_cache)
                reference_hash = sha256_file(
                    pair["reference_original_path"], hash_cache
                )
                cache_key_value = make_cache_key(
                    args, region, transformed_hash, reference_hash
                )
                cached = get_cached(connection, cache_key_value)
                reusable_statuses = {"ok"}
                if not args.retry_failures:
                    reusable_statuses.update({"permanent_error", "no_match_score"})
                if cached is not None and cached.get("status") in reusable_statuses:
                    result = normalize_cached(cached)
                    cache_hits += 1
                else:
                    result = rekognition_compare(
                        client,
                        client_error_class,
                        boto_core_error_class,
                        fatal_boto_error_classes,
                        args,
                        region,
                        pair["transformed_path"],
                        pair["reference_original_path"],
                        transformed_hash,
                        reference_hash,
                        cache_key_value,
                        budget,
                    )
                    store_cached(connection, result)
                apply_result(pair, result, args.primary_threshold)
                completed += 1
                if completed % 25 == 0 or completed == potential_calls:
                    print(
                        "[{}/{}] comparisons processed; {} cache hits; {} new "
                        "API attempts".format(
                            completed, potential_calls, cache_hits, budget.used
                        ),
                        flush=True,
                    )
                if completed % args.checkpoint_every == 0:
                    export_reports(
                        args, pairs, inventory, unexpected_rows, selected_methods
                    )
                    update_execution_metadata(
                        args,
                        metadata,
                        pairs,
                        "running",
                        completed,
                        cache_hits,
                        budget.used,
                    )
        except KeyboardInterrupt as error:
            print("\n[INFO] Interrupted; exporting resumable partial results.")
            export_reports(args, pairs, inventory, unexpected_rows, selected_methods)
            update_execution_metadata(
                args,
                metadata,
                pairs,
                "interrupted",
                completed,
                cache_hits,
                budget.used,
                error,
            )
            raise
        except Exception as error:
            print("\n[INFO] Error; exporting resumable partial results.")
            export_reports(args, pairs, inventory, unexpected_rows, selected_methods)
            update_execution_metadata(
                args,
                metadata,
                pairs,
                "failed",
                completed,
                cache_hits,
                budget.used,
                error,
            )
            raise
        finally:
            if connection is not None:
                connection.close()

        export_reports(args, pairs, inventory, unexpected_rows, selected_methods)
        update_execution_metadata(
            args,
            metadata,
            pairs,
            "complete",
            completed,
            cache_hits,
            budget.used,
        )
        print("[DONE] Results: {}".format(args.output_dir))


def main():
    args = parse_args()
    specs = resolve_dataset_specs(args)
    pairs, inventory, unexpected_rows, selected_methods = build_inventory(specs)
    print_inventory(inventory)

    potential_calls = sum(row["billable_candidates"] for row in inventory)
    metadata = {
        "script_version": SCRIPT_VERSION,
        "cache_schema_version": CACHE_SCHEMA_VERSION,
        "provider": PROVIDER,
        "operation": OPERATION,
        "scenario": SCENARIO,
        "scenario_definition": (
            "transformed A vs original B and transformed B vs original A; "
            "for Rekognition, the cross-photo original is SourceImage and "
            "the transformed image is TargetImage"
        ),
        "api_orientation_rationale": (
            "Rekognition uses only the largest SourceImage face but searches "
            "up to 100 TargetImage faces; placing the transformed output in "
            "TargetImage avoids silently selecting an artifact/largest face"
        ),
        "source_face_semantics": "cross-photo original (clean image)",
        "target_face_semantics": "transformed output",
        "target_score_rule": "maximum valid returned FaceMatches similarity",
        "api_similarity_threshold": args.api_threshold,
        "quality_filter": args.quality_filter,
        "primary_osr_threshold": args.primary_threshold,
        "threshold_sweep": args.thresholds,
        "osr_rule": "similarity < local threshold",
        "datasets": {
            dataset: {
                "original_root": str(spec["original_root"]),
                "expected_identities_per_demographic": spec["expected_identities"],
                "methods": {name: str(path) for name, path in spec["methods"].items()},
            }
            for dataset, spec in specs.items()
        },
        "aws_profile": args.aws_profile,
        "requested_region": args.region,
        "endpoint_url": args.endpoint_url,
        "execute": bool(args.execute),
        "potential_comparisons": potential_calls,
        "max_api_requests": args.max_api_requests,
        "started_utc": utc_now(),
    }

    if not args.execute:
        preflight_args = argparse.Namespace(**vars(args))
        preflight_args.output_dir = args.output_dir / "preflight"
        preflight_args.output_dir.mkdir(parents=True, exist_ok=True)
        metadata["run_state"] = "validation_only"
        metadata["pair_status_counts"] = pair_status_counts(pairs)
        atomic_json(
            preflight_args.output_dir / "rekognition_s2_metadata.json", metadata
        )
        export_reports(
            preflight_args, pairs, inventory, unexpected_rows, selected_methods
        )
        print("[DONE] Validation only; no Amazon Rekognition requests were sent.")
        print("[DONE] Preflight reports: {}".format(preflight_args.output_dir))
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    execute_collection(
        args,
        pairs,
        inventory,
        unexpected_rows,
        selected_methods,
        metadata,
        potential_calls,
    )


if __name__ == "__main__":
    main()
