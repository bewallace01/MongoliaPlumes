import json
from pathlib import Path
import sys
from datetime import datetime


def merge_label_exports(export_files, output_file="all_labels.json"):
    """
    Merge multiple Label Studio export files into a single JSON file.

    Args:
        export_files: List of paths to Label Studio export JSON files.
        output_file: Path for the merged output file.
    """
    merged = []
    seen_ids = set()

    for export_path in export_files:
        export_path = Path(export_path)
        if not export_path.exists():
            print(f"Warning: {export_path} not found. Skipping.")
            continue

        with open(export_path, "r") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError as e:
                print(f"Error reading {export_path}: {e}")
                continue

        if isinstance(data, dict) and "tasks" in data:
            # Some versions wrap tasks inside {"tasks": [...]}
            data = data["tasks"]

        if not isinstance(data, list):
            print(f"Warning: Unexpected format in {export_path}. Skipping.")
            continue

        for item in data:
            task_id = item.get("id")
            if task_id is not None:
                if task_id in seen_ids:
                    continue
                seen_ids.add(task_id)
            merged.append(item)

    if not merged:
        print("No labels merged. Please check the input files.")
        return None

    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        json.dump(merged, f, indent=2)

    print("=" * 60)
    print("LABEL EXPORTS MERGED")
    print("=" * 60)
    print(f"Input files: {len(export_files)}")
    print(f"Total merged tasks: {len(merged)}")
    print(f"Merged file saved to: {output_path.absolute()}")
    print("=" * 60)

    return output_path


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python scripts/merge_label_exports.py output_file.json export1.json export2.json [export3.json ...]")
        print("Example:")
        print("  python scripts/merge_label_exports.py all_labels.json project1.json project2.json project3.json")
        sys.exit(1)

    output = sys.argv[1]
    inputs = sys.argv[2:]

    merge_label_exports(inputs, output)

