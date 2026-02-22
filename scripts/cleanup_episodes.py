"""
Cleanup script: delete data/video files not listed in meta/episodes.jsonl.

Usage:
  # Dry-run (default): show files to be deleted without deleting
  python scripts/cleanup_episodes.py

  # Actually delete
  python scripts/cleanup_episodes.py --delete

  # Specify a different dataset path
  python scripts/cleanup_episodes.py --dataset-path /path/to/datasets --delete
"""

import argparse
import json
import os
import re


def load_valid_indices(dataset_path: str) -> set[int]:
    episodes_path = os.path.join(dataset_path, "meta", "episodes.jsonl")
    valid = set()
    with open(episodes_path) as f:
        for line in f:
            if line.strip():
                valid.add(json.loads(line)["episode_index"])
    return valid


def collect_targets(dataset_path: str, valid_indices: set[int]) -> list[str]:
    pattern = re.compile(r"episode_(\d+)\.(parquet|mp4)$")
    targets = []

    # data/chunk-*/episode_*.parquet
    data_dir = os.path.join(dataset_path, "data")
    if os.path.isdir(data_dir):
        for chunk in os.listdir(data_dir):
            chunk_path = os.path.join(data_dir, chunk)
            if not os.path.isdir(chunk_path):
                continue
            for fname in os.listdir(chunk_path):
                m = pattern.match(fname)
                if m and int(m.group(1)) not in valid_indices:
                    targets.append(os.path.join(chunk_path, fname))

    # videos/chunk-*/observation.image.*/episode_*.mp4
    videos_dir = os.path.join(dataset_path, "videos")
    if os.path.isdir(videos_dir):
        for chunk in os.listdir(videos_dir):
            chunk_path = os.path.join(videos_dir, chunk)
            if not os.path.isdir(chunk_path):
                continue
            for cam in os.listdir(chunk_path):
                cam_path = os.path.join(chunk_path, cam)
                if not os.path.isdir(cam_path):
                    continue
                for fname in os.listdir(cam_path):
                    m = pattern.match(fname)
                    if m and int(m.group(1)) not in valid_indices:
                        targets.append(os.path.join(cam_path, fname))

    return sorted(targets)


def main():
    parser = argparse.ArgumentParser(description="Delete episode files not listed in episodes.jsonl")
    parser.add_argument(
        "--dataset-path",
        default="datasets",
        help="Root path of the RLDS dataset (default: datasets)",
    )
    parser.add_argument(
        "--delete",
        action="store_true",
        help="Actually delete files (default: dry-run only)",
    )
    args = parser.parse_args()

    dataset_path = args.dataset_path

    valid_indices = load_valid_indices(dataset_path)
    print(f"Valid episodes in episodes.jsonl: {len(valid_indices)}")

    targets = collect_targets(dataset_path, valid_indices)
    print(f"Files to delete: {len(targets)}")
    for f in targets:
        print(f"  {f}")

    if not args.delete:
        print("\n[DRY-RUN] No files deleted. Run with --delete to actually delete.")
        return

    print("\nDeleting...")
    for fpath in targets:
        os.remove(fpath)
        print(f"  Deleted: {fpath}")
    print(f"\nDone. {len(targets)} files deleted.")


if __name__ == "__main__":
    main()
