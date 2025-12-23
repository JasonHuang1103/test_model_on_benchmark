#!/usr/bin/env python3
"""
Script to move all MP4 files from a source directory to a destination directory.
"""

import os
import shutil
from pathlib import Path


def move_mp4_files(source_dir, dest_dir):
    """
    Move all MP4 files from source_dir to dest_dir.

    Args:
        source_dir: Source directory path
        dest_dir: Destination directory path
    """
    source_path = Path(source_dir)
    dest_path = Path(dest_dir)

    # Check if source directory exists
    if not source_path.exists():
        print(f"Error: Source directory '{source_dir}' does not exist.")
        return

    # Create destination directory if it doesn't exist
    dest_path.mkdir(parents=True, exist_ok=True)
    print(f"Destination directory: {dest_path.absolute()}")

    # Find all MP4 files in source directory
    mp4_files = list(source_path.glob("*.srt"))

    if not mp4_files:
        print(f"No MP4 files found in '{source_dir}'")
        return

    print(f"Found {len(mp4_files)} MP4 file(s) to move.")

    # Move each MP4 file
    moved_count = 0
    failed_count = 0

    for mp4_file in mp4_files:
        try:
            dest_file = dest_path / mp4_file.name
            shutil.move(str(mp4_file), str(dest_file))
            moved_count += 1
            if moved_count % 100 == 0:
                print(f"Moved {moved_count} files...")
        except Exception as e:
            print(f"Error moving '{mp4_file.name}': {e}")
            failed_count += 1

    print(f"\nCompleted: {moved_count} file(s) moved successfully.")
    if failed_count > 0:
        print(f"Failed: {failed_count} file(s) could not be moved.")


if __name__ == "__main__":
    source = "./benchmarks/WorldSense/videos"
    destination = "./benchmarks/WorldSense/videos_description"

    move_mp4_files(source, destination)
