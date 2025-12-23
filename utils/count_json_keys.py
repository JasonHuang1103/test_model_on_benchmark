#!/usr/bin/env python3
"""
Script to count unique values or calculate averages of each specified key in a JSON file.
Assumes the JSON is a list of dictionaries.

Modes:
  - count: Count the number of each unique value for each specified key
  - calc: Calculate the average value associated with each specified key
"""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

# Predefined list of keys to count (default is empty)
KEYS_TO_COUNT = ["modality", "category", "sub-category"]


def count_keys(json_file_path, keys_to_count=None):
    """
    Count the number of each unique value for each specified key in the JSON file.
    
    Args:
        json_file_path: Path to the JSON file
        keys_to_count: List of keys to count (defaults to KEYS_TO_COUNT)
        
    Returns:
        Tuple of (key_value_counts dictionary, total_dict_count)
        key_value_counts is a nested dict: {key: {value: count, ...}, ...}
    """
    if keys_to_count is None:
        keys_to_count = KEYS_TO_COUNT
    
    # Convert to set for faster lookup
    keys_set = set(keys_to_count)
    
    # Read and parse JSON file
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Verify it's a list
    if not isinstance(data, list):
        raise ValueError("JSON must be a list of dictionaries")
    
    # Count unique values for each specified key
    key_value_counts = defaultdict(lambda: defaultdict(int))
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("All items in the list must be dictionaries")
        # Only process keys that are in the predefined list
        for key in keys_set:
            if key in item:
                value = item[key]
                # Convert value to string for consistent counting (handles None, lists, etc.)
                if value is None:
                    value_str = "None"
                elif isinstance(value, (list, dict)):
                    value_str = json.dumps(value, sort_keys=True)
                else:
                    value_str = str(value)
                key_value_counts[key][value_str] += 1
    
    # Convert nested defaultdicts to regular dicts
    result = {key: dict(value_counts) for key, value_counts in key_value_counts.items()}
    
    return result, len(data)


def calc_averages(json_file_path, keys_to_count=None):
    """
    Calculate the average value for each specified key in the JSON file.
    
    Args:
        json_file_path: Path to the JSON file
        keys_to_count: List of keys to calculate averages for (defaults to KEYS_TO_COUNT)
        
    Returns:
        Tuple of (averages dictionary, total_dict_count)
    """
    if keys_to_count is None:
        keys_to_count = KEYS_TO_COUNT
    
    # Convert to set for faster lookup
    keys_set = set(keys_to_count)
    
    # Read and parse JSON file
    with open(json_file_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # Verify it's a list
    if not isinstance(data, list):
        raise ValueError("JSON must be a list of dictionaries")
    
    # Collect values for each key and calculate averages
    key_values = defaultdict(list)
    for item in data:
        if not isinstance(item, dict):
            raise ValueError("All items in the list must be dictionaries")
        # Only process keys that are in the predefined list
        for key in keys_set:
            if key in item:
                value = item[key]
                # Try to convert to float if it's numeric
                try:
                    if isinstance(value, (int, float)):
                        key_values[key].append(float(value))
                    elif isinstance(value, str):
                        # Try to convert string to float
                        key_values[key].append(float(value))
                    else:
                        # Skip non-numeric values
                        continue
                except (ValueError, TypeError):
                    # Skip values that can't be converted to float
                    continue
    
    # Calculate averages
    averages = {}
    for key, values in key_values.items():
        if values:
            averages[key] = sum(values) / len(values)
    
    return averages, len(data)


def main():
    if len(sys.argv) < 3:
        print("Usage: python count_json_keys.py <mode> <path_to_json_file>", file=sys.stderr)
        print("  mode: 'count' or 'calc'", file=sys.stderr)
        print("    count: Count unique values for each specified key", file=sys.stderr)
        print("    calc: Calculate average value for each specified key", file=sys.stderr)
        sys.exit(1)
    
    mode = sys.argv[1].lower()
    json_path = sys.argv[2]
    
    # Validate mode
    if mode not in ['count', 'calc']:
        print(f"Error: Invalid mode '{mode}'. Must be 'count' or 'calc'", file=sys.stderr)
        sys.exit(1)
    
    # Check if file exists
    if not Path(json_path).exists():
        print(f"Error: File '{json_path}' not found", file=sys.stderr)
        sys.exit(1)
    
    try:
        if mode == 'count':
            key_value_counts, total_dicts = count_keys(json_path, KEYS_TO_COUNT)
            
            # Print results sorted by key name
            print(f"Unique value counts for: {json_path}")
            if KEYS_TO_COUNT:
                print(f"Counting unique values for keys: {', '.join(KEYS_TO_COUNT)}")
            else:
                print("No keys specified to count (KEYS_TO_COUNT is empty)")
            print("-" * 50)
            
            if key_value_counts:
                for key in sorted(key_value_counts.keys()):
                    print(f"{key}:")
                    value_counts = key_value_counts[key]
                    # Sort by count (descending), then by value name
                    sorted_values = sorted(value_counts.items(), key=lambda x: (-x[1], x[0]))
                    for value, count in sorted_values:
                        print(f"  {value}: {count}")
            else:
                print("No matching keys found.")
            
            print("-" * 50)
            print(f"Total dictionaries: {total_dicts}")
            print(f"Keys processed: {len(key_value_counts)}")
            
        elif mode == 'calc':
            averages, total_dicts = calc_averages(json_path, KEYS_TO_COUNT)
            
            # Print results sorted by key name
            print(f"Average values for: {json_path}")
            if KEYS_TO_COUNT:
                print(f"Calculating averages for keys: {', '.join(KEYS_TO_COUNT)}")
            else:
                print("No keys specified to calculate (KEYS_TO_COUNT is empty)")
            print("-" * 50)
            
            if averages:
                for key in sorted(averages.keys()):
                    print(f"{key}: {averages[key]}")
                
                # Save results to JSON file
                output_path = Path(json_path).with_suffix('.averages.json')
                with open(output_path, 'w', encoding='utf-8') as f:
                    json.dump(averages, f, indent=2)
                print("-" * 50)
                print(f"Results saved to: {output_path}")
            else:
                print("No numeric values found for specified keys.")
            
            print("-" * 50)
            print(f"Total dictionaries: {total_dicts}")
            print(f"Keys with averages: {len(averages)}")
        
    except json.JSONDecodeError as e:
        print(f"Error: Invalid JSON file - {e}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

