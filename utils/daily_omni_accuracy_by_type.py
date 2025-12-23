#!/usr/bin/env python3
"""
Script to compute accuracy by type from JSON results.
Groups results by Type (from meta field) and calculates metrics per type.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path


def compute_accuracy_by_type(json_file_path):
    """
    Compute accuracy metrics by type and add to metrics section.

    Args:
        json_file_path: Path to the input JSON file
    """
    # Read the JSON file
    with open(json_file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Initialize counters for each type
    type_stats = defaultdict(
        lambda: {"total": 0, "completed": 0, "failed": 0, "correct": 0, "incorrect": 0}
    )

    # Initialize counters for each video duration
    duration_stats = defaultdict(
        lambda: {"total": 0, "completed": 0, "failed": 0, "correct": 0, "incorrect": 0}
    )

    # Process each result
    results = data.get("results", [])
    for result in results:
        # Get the Type from meta field
        meta = result.get("meta", {})
        type_name = meta.get("Type", "Unknown")

        # Get the video_duration from meta field
        video_duration = meta.get("video_duration", "Unknown")
        # Map to subset name
        if video_duration == "30s":
            duration_name = "30s Subset"
        elif video_duration == "60s":
            duration_name = "60s Subset"
        else:
            duration_name = None

        # Update counters for type
        type_stats[type_name]["total"] += 1

        if result.get("completed", False):
            type_stats[type_name]["completed"] += 1
        else:
            type_stats[type_name]["failed"] += 1

        # Check if correct (match between gold and response_clean)
        gold = result.get("gold", "")
        response_clean = result.get("response_clean", "")

        if gold and response_clean:
            if gold == response_clean:
                type_stats[type_name]["correct"] += 1
            else:
                type_stats[type_name]["incorrect"] += 1

        # Update counters for duration
        if duration_name:
            duration_stats[duration_name]["total"] += 1

            if result.get("completed", False):
                duration_stats[duration_name]["completed"] += 1
            else:
                duration_stats[duration_name]["failed"] += 1

            if gold and response_clean:
                if gold == response_clean:
                    duration_stats[duration_name]["correct"] += 1
                else:
                    duration_stats[duration_name]["incorrect"] += 1

    # Calculate accuracy for each type
    type_metrics = {}
    for type_name, stats in type_stats.items():
        completed = stats["completed"]
        if completed > 0:
            accuracy = stats["correct"] / completed
        else:
            accuracy = 0.0

        type_metrics[type_name] = {
            "total": stats["total"],
            "completed": stats["completed"],
            "failed": stats["failed"],
            "correct": stats["correct"],
            "incorrect": stats["incorrect"],
            "accuracy": accuracy,
        }

    # Calculate accuracy for each duration subset
    duration_metrics = {}
    for duration_name, stats in duration_stats.items():
        completed = stats["completed"]
        if completed > 0:
            accuracy = stats["correct"] / completed
        else:
            accuracy = 0.0

        duration_metrics[duration_name] = {
            "total": stats["total"],
            "completed": stats["completed"],
            "failed": stats["failed"],
            "correct": stats["correct"],
            "incorrect": stats["incorrect"],
            "accuracy": accuracy,
        }

    # Add to metrics section
    if "metrics" not in data:
        data["metrics"] = {}

    # Add type-specific metrics as direct keys in metrics
    for type_name, metrics in type_metrics.items():
        data["metrics"][type_name] = metrics

    # Add duration-specific metrics as direct keys in metrics
    for duration_name, metrics in duration_metrics.items():
        data["metrics"][duration_name] = metrics

    # Save as a copy
    input_path = Path(json_file_path)
    output_path = (
        input_path.parent / f"{input_path.stem}_acc_by_type{input_path.suffix}"
    )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    print(f"Processed {len(results)} results")
    print(f"Found {len(type_metrics)} types:")
    for type_name, metrics in sorted(type_metrics.items()):
        print(
            f"  {type_name}: {metrics['correct']}/{metrics['completed']} = {metrics['accuracy']:.4f}"
        )
    print(f"\nFound {len(duration_metrics)} duration subsets:")
    for duration_name, metrics in sorted(duration_metrics.items()):
        print(
            f"  {duration_name}: {metrics['correct']}/{metrics['completed']} = {metrics['accuracy']:.4f}"
        )
    print(f"\nOutput saved to: {output_path}")

    return output_path


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 daily_omni_accuracy_by_type.py <json_file_path>")
        sys.exit(1)

    json_file_path = sys.argv[1]
    compute_accuracy_by_type(json_file_path)
