"""Write the metadata CSV the data pipeline reads, for an ImageNet-style folder of class directories.

Columns: `videoid` = image path relative to --data_dir, `name` = class index (class directories in sorted order,
the standard ImageNet mapping).

    python tools/create_imagenet_csv.py --data_dir /data --split_dir imagenet/train --output_csv /data/imagenet_train.csv
"""
import argparse
import csv
import os


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data_dir", required=True, help="Root that `videoid` paths are relative to")
    parser.add_argument("--split_dir", required=True, help="Folder of class directories, relative to --data_dir")
    parser.add_argument("--output_csv", required=True)
    args = parser.parse_args()

    split = os.path.join(args.data_dir, args.split_dir)
    classes = sorted(d for d in os.listdir(split) if os.path.isdir(os.path.join(split, d)))
    rows = []
    for class_idx, class_dir in enumerate(classes):
        for name in sorted(os.listdir(os.path.join(split, class_dir))):
            if name.lower().endswith((".jpg", ".jpeg", ".png")):
                rows.append([f"{args.split_dir}/{class_dir}/{name}", class_idx])

    with open(args.output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["videoid", "name"])
        writer.writerows(rows)
    print(f"{args.output_csv}: {len(rows)} images, {len(classes)} classes")


if __name__ == "__main__":
    main()
