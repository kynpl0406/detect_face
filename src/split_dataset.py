import argparse
import os
import random
import shutil
from pathlib import Path
from typing import List


def list_images(folder: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    return [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in exts]


def copy_or_link(src: Path, dst: Path, use_hardlink: bool) -> None:
    if use_hardlink:
        try:
            if dst.exists():
                dst.unlink()
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def main() -> None:
    parser = argparse.ArgumentParser(description="Split processed_data into train/test folders.")
    parser.add_argument("--input_dir", type=str, default="data/processed_data")
    parser.add_argument("--output_dir", type=str, default="data/split_data")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean", action="store_true", help="Remove output dir before splitting.")
    parser.add_argument("--hardlink", action="store_true", help="Use hardlinks for much faster split.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    train_dir = output_dir / "train"
    test_dir = output_dir / "test"

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    if args.clean and output_dir.exists():
        shutil.rmtree(output_dir)

    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)

    classes = sorted([d for d in input_dir.iterdir() if d.is_dir()])
    total_train = 0
    total_test = 0

    for class_dir in classes:
        images = list_images(class_dir)
        if not images:
            continue

        rng.shuffle(images)
        n_test = max(1, int(len(images) * args.test_size))
        test_images = images[:n_test]
        train_images = images[n_test:]

        out_train_class = train_dir / class_dir.name
        out_test_class = test_dir / class_dir.name
        out_train_class.mkdir(parents=True, exist_ok=True)
        out_test_class.mkdir(parents=True, exist_ok=True)

        for img in train_images:
            copy_or_link(img, out_train_class / img.name, args.hardlink)
        for img in test_images:
            copy_or_link(img, out_test_class / img.name, args.hardlink)

        total_train += len(train_images)
        total_test += len(test_images)
        print(f"{class_dir.name}: train={len(train_images)}, test={len(test_images)}", flush=True)

    print(f"TOTAL train={total_train}, test={total_test}, all={total_train + total_test}", flush=True)


if __name__ == "__main__":
    main()
