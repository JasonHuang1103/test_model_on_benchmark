#!/usr/bin/env python3
"""
Compute per-category accuracy for a benchmark JSON result file.

Example:
    python compute_category_accuracy.py \
        results_mmar.json \
        modality \
        --category-location meta \
        -o results_mmar.with_modality_metrics.json
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Any, Optional, Tuple, Hashable


def normalize_to_hashable(value: Any) -> Hashable:
    """
    Convert a value to a hashable type for use as a dictionary key.
    
    - Lists and dicts are converted to JSON strings
    - None becomes "None"
    - Other hashable types (str, int, float, tuple) are returned as-is
    """
    if value is None:
        return "None"
    elif isinstance(value, (list, dict)):
        # Convert to JSON string for consistent representation
        return json.dumps(value, sort_keys=True)
    elif isinstance(value, (str, int, float, tuple)):
        return value
    else:
        # For other types, convert to string
        return str(value)


def compute_category_accuracy(
    results: list,
    category_key: str,
    category_location: Optional[str] = "meta",
) -> Dict[str, float]:
    """
    Compute accuracy for each unique value of `category_key`.

    Assumes:
      - Each element in `results` is a dict with a boolean-like "correct" field.
      - The category field lives in either:
            item[category_key]                 if category_location is None
        or
            item[category_location][category_key]

    Returns:
        A dict: {category_value: accuracy_float}
    """
    # stats[value] = (total_count, correct_count)
    stats: Dict[str, Tuple[int, int]] = {}

    for item in results:
        # Locate the container where the category key lives
        container: Dict[str, Any]
        if category_location is None:
            container = item
        else:
            container = item.get(category_location, {})

        value = container.get(category_key)
        if value is None:
            # Skip items that don't have this category
            continue

        # Normalize value to a hashable type (handles lists, dicts, etc.)
        hashable_value = normalize_to_hashable(value)

        # Interpret "correct" as boolean; defaults to False if missing
        is_correct = bool(item.get("correct", False))

        total, num_correct = stats.get(hashable_value, (0, 0))
        total += 1
        if is_correct:
            num_correct += 1
        stats[hashable_value] = (total, num_correct)

    # Convert counts to accuracies
    accuracies: Dict[str, float] = {}
    for hashable_value, (total, num_correct) in stats.items():
        # Convert hashable value to string for output (handles int, float, tuple, etc.)
        key_str = str(hashable_value)
        if total > 0:
            accuracies[key_str] = num_correct / total
        else:
            # Shouldn't happen (we only store if total > 0), but keep it safe
            accuracies[key_str] = 0.0

    return accuracies


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compute per-category accuracy for a benchmark JSON and "
            "store it under metrics[<category_key>]."
        )
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input JSON file (benchmark run result).",
    )
    parser.add_argument(
        "--category-key",
        type=str,
        help=(
            "Name of the category key (e.g. 'modality', 'category', "
            "'sub-category'). This becomes the key under 'metrics'."
        ),
    )
    parser.add_argument(
        "-L",
        "--category-location",
        type=str,
        default="meta",
        help=(
            "Where the category_key is located in each result item. "
            "Default: 'meta' (i.e., item['meta'][category_key]). "
            "Use an empty string or 'root' to indicate the top-level item dict."
        ),
    )
    parser.add_argument(
        "-o",
        "--output",
        type=str,
        default=None,
        help=(
            "Output JSON path. If omitted, appends "
            "'.with_<category_key>_metrics.json' to the input stem."
        ),
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    category_key = args.category_key
    category_location = args.category_location

    if category_location in ("", "root", "none", "None"):
        category_location = None  # treat as top-level in each result item

    # Load JSON
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    results = data.get("results", [])
    if not isinstance(results, list):
        raise ValueError("Expected 'results' to be a list in the input JSON.")

    # Compute per-category accuracy
    per_category_accuracy = compute_category_accuracy(
        results, category_key=category_key, category_location=category_location
    )

    # Ensure metrics exists
    metrics: Dict[str, Any] = data.get("metrics", {})
    if not isinstance(metrics, dict):
        metrics = {}
    data["metrics"] = metrics

    # Attach the new metric under metrics[category_key]
    # Example:
    # "metrics": {
    #     "total": 1000,
    #     "accuracy": 0.715,
    #     "modality": {
    #         "speech": 0.723,
    #         "mix-sound-speech": 0.701,
    #         ...
    #     }
    # }
    metrics[category_key] = per_category_accuracy

    # Determine output path
    if args.output is not None:
        output_path = Path(args.output)
    else:
        output_path = input_path.with_name(
            f"{input_path.stem}.with_{category_key}_metrics.json"
        )

    # Save modified JSON
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Written updated JSON with per-{category_key} metrics to: {output_path}")


if __name__ == "__main__":
    main()
