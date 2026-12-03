"""Build ONE training dataset for our object model from several YOLO datasets (Stage 4).

Public datasets all name their classes differently ("phone", "Phone", "cell phone"; "belt",
"seatbelt") and number them differently (phone is class 1 in one, class 0 in another), and
they bring classes we do not want ("face", "drowsiness"). This tool reads each source,
translates every box to OUR classes - the order of DMS_LABELS: 0 phone, 1 cigarette,
2 seatbelt - drops the rest, and writes one dataset in the layout Ultralytics trains on:

    datasets/dms_objects/
        images/train/  images/val/     the pictures (copied, renamed "<source>_<split>_<name>")
        labels/train/  labels/val/     one .txt per picture: "class cx cy w h" per box (0 to 1)
        calib/                         pictures for the Hailo compiler's calibration (Part 8)
        preview/                       a few pictures WITH their boxes drawn: look at them!
        data.yaml                      where the splits are, and the class names
        report.txt                     what was kept and dropped, per source and class

Three source layouts are understood - the ones Roboflow, Ultralytics and Label Studio write:

    Roboflow     SOURCE/train/images, SOURCE/train/labels, SOURCE/valid/..., SOURCE/test/...
    Ultralytics  SOURCE/images/train, SOURCE/labels/train, ...
    flat         SOURCE/images, SOURCE/labels            (no split: 15 % go to val by name)

Class names come from SOURCE/data.yaml (`names:`) or SOURCE/classes.txt (one per line).

    python -m dms.build_dataset --out datasets/dms_objects datasets/sources/*
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
from PIL import Image

from dms.object_labels import DMS_LABELS

IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_NAMES = {"train": "train", "valid": "val", "val": "val", "test": "val"}
# Names used in public datasets -> our class. Compared after normalising: lower case, with
# "_" and "-" read as spaces ("Seat-Belt" -> "seat belt").
ALIASES = {
    "phone": "phone",
    "cell phone": "phone",
    "cellphone": "phone",
    "mobile phone": "phone",
    "mobile": "phone",
    "smartphone": "phone",
    "cigarette": "cigarette",
    "cig": "cigarette",
    "seatbelt": "seatbelt",
    "seat belt": "seatbelt",
    "belt": "seatbelt",
}
DROP = "drop"
MIN_BOXES_WARNING = 1500  # Ultralytics' advice: about 1500 images and more per class


class DatasetError(RuntimeError):
    """A source cannot be read. The message says which file and why."""


# ---------------------------------------------------------------------------------------
# Reading a source
# ---------------------------------------------------------------------------------------


def normalise(name: str) -> str:
    """'  Seat-Belt ' -> 'seat belt': the form names are compared in."""
    return " ".join(re.sub(r"[_\-]", " ", name).lower().split())


def read_class_names(source: Path) -> list[str]:
    """The source's class names, in class-number order, from data.yaml or classes.txt."""
    yaml_file, txt_file = source / "data.yaml", source / "classes.txt"
    if yaml_file.is_file():
        return parse_yaml_names(yaml_file.read_text(encoding="utf-8"), yaml_file)
    if txt_file.is_file():
        lines = txt_file.read_text(encoding="utf-8").splitlines()
        return [line.strip() for line in lines if line.strip()]
    raise DatasetError(f"{source}: no data.yaml or classes.txt - which classes are these?")


def parse_yaml_names(text: str, where: Path) -> list[str]:
    """The `names:` entry of a YOLO data.yaml - just enough YAML for the three usual forms:

    names: ['face', 'phone']        names:              names:
                                      - face              0: face
                                      - phone             1: phone
    """
    lines = text.splitlines()
    for number, line in enumerate(lines):
        if not line.startswith("names:"):
            continue
        rest = line[len("names:") :].strip()
        if rest.startswith("["):  # flow list, possibly over several lines
            flow = rest
            while "]" not in flow and number + 1 < len(lines):
                number += 1
                flow += " " + lines[number].strip()
            inside = flow[1 : flow.index("]")]
            return [_unquote(item) for item in inside.split(",") if item.strip()]
        names: dict[int, str] = {}
        for item in lines[number + 1 :]:
            if not item.startswith((" ", "\t")) or not item.strip():
                break  # the indented block has ended
            entry = item.strip()
            if entry.startswith("- "):
                names[len(names)] = _unquote(entry[2:])
            elif ":" in entry:
                key, value = entry.split(":", 1)
                names[int(key)] = _unquote(value)
        if sorted(names) != list(range(len(names))) or not names:
            raise DatasetError(f"{where}: could not read the names: entry")
        return [names[i] for i in range(len(names))]
    raise DatasetError(f"{where}: has no names: entry")


def _unquote(text: str) -> str:
    return text.split(" #")[0].strip().strip("'\"")


@dataclass(frozen=True)
class SplitFolder:
    name: str  # the source's own name for it: "train", "valid", "test" ... or "all"
    split: str | None  # where it goes: "train" / "val", or None = decide per picture
    images: Path
    labels: Path


def find_splits(source: Path) -> list[SplitFolder]:
    """Every (images, labels) folder pair of a source, in any of the three layouts."""
    found = []
    for name, split in SPLIT_NAMES.items():
        for images, labels in (
            (source / name / "images", source / name / "labels"),  # Roboflow
            (source / "images" / name, source / "labels" / name),  # Ultralytics
        ):
            if images.is_dir():
                found.append(SplitFolder(name, split, images, labels))
    if not found and (source / "images").is_dir():
        found.append(SplitFolder("all", None, source / "images", source / "labels"))  # flat
    if not found:
        raise DatasetError(f"{source}: no images folder in any known layout")
    return found


def parse_label_line(line: str) -> tuple[int, float, float, float, float] | None:
    """One label line -> (class, cx, cy, w, h), or None if it is not usable.

    Detection labels have 5 numbers. Polygon labels (from a segmentation export) have a
    class and then x y pairs: they are turned into the box around the polygon.
    """
    parts = line.split()
    if not parts:
        return None
    try:
        class_id, numbers = int(parts[0]), [float(p) for p in parts[1:]]
    except ValueError:
        return None
    if len(numbers) == 4:
        cx, cy, w, h = numbers
    elif len(numbers) >= 6 and len(numbers) % 2 == 0:
        xs, ys = numbers[0::2], numbers[1::2]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        w, h = max(xs) - min(xs), max(ys) - min(ys)
    else:
        return None
    inside = all(-0.01 <= v <= 1.01 for v in (cx, cy, w, h))
    if not inside or w <= 0 or h <= 0:
        return None
    return class_id, cx, cy, w, h


# ---------------------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------------------


@dataclass
class SourceReport:
    name: str
    mapping: dict[str, str]  # source class name -> our class name, or "drop"
    images: Counter = field(default_factory=Counter)  # split -> pictures
    sizes: Counter = field(default_factory=Counter)  # "640x640" -> pictures of that size
    kept: Counter = field(default_factory=Counter)  # our class -> boxes
    dropped: int = 0  # boxes of classes we do not use
    bad_lines: int = 0  # label lines that could not be read
    bad_pictures: int = 0  # picture files that could not be opened (skipped)


def class_mapping(names: list[str], overrides: dict[str, str]) -> dict[str, str]:
    """Each source class name -> one of DMS_LABELS, or "drop"."""
    mapping = {}
    for name in names:
        key = normalise(name)
        mapping[name] = overrides.get(key, ALIASES.get(key, DROP))
    return mapping


def split_by_name(name: str, val_percent: int) -> str:
    """A fixed split for a picture without one: the same name always lands the same way."""
    number = int(hashlib.sha1(name.encode()).hexdigest(), 16) % 100
    return "val" if number < val_percent else "train"


def add_source(
    source: Path, out: Path, overrides: dict[str, str], val_percent: int
) -> SourceReport:
    """Copy one source's pictures into `out`, with their labels translated to our classes."""
    names = read_class_names(source)
    mapping = class_mapping(names, overrides)
    report = SourceReport(source.name, mapping)
    target = {name: DMS_LABELS.index(ours) for name, ours in mapping.items() if ours != DROP}
    for folder in find_splits(source):
        for image in sorted(folder.images.iterdir()):
            if image.suffix.lower() not in IMAGE_TYPES:
                continue
            try:
                with Image.open(image) as opened:  # reads only the header, not the pixels
                    size = "{}x{}".format(*opened.size)
            except OSError:  # a broken or half-downloaded file: skip it, but count it
                report.bad_pictures += 1
                continue
            report.sizes[size] += 1
            split = folder.split or split_by_name(image.name, val_percent)
            stem = f"{source.name}_{folder.name}_{image.stem}"  # unique across sources
            lines = []
            label_file = folder.labels / f"{image.stem}.txt"
            raw_lines = label_file.read_text().splitlines() if label_file.is_file() else []
            for raw in raw_lines:
                if not raw.strip():
                    continue
                parsed = parse_label_line(raw)
                if parsed is None or not 0 <= parsed[0] < len(names):
                    report.bad_lines += 1
                    continue
                class_id, cx, cy, w, h = parsed
                name = names[class_id]
                if name not in target:
                    report.dropped += 1
                    continue
                report.kept[mapping[name]] += 1
                lines.append(f"{target[name]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            shutil.copy2(image, out / "images" / split / f"{stem}{image.suffix.lower()}")
            (out / "labels" / split / f"{stem}.txt").write_text("".join(f"{x}\n" for x in lines))
            report.images[split] += 1
    return report


def pick_calibration(out: Path, count: int) -> int:
    """Copy `count` training pictures to out/calib, chosen by a fixed shuffle of their names."""
    pictures = sorted(
        (out / "images" / "train").iterdir(),
        key=lambda p: hashlib.sha1(p.name.encode()).hexdigest(),
    )
    chosen = pictures[:count]
    for picture in chosen:
        shutil.copy2(picture, out / "calib" / picture.name)
    return len(chosen)


PREVIEW_COLOURS = {0: (0, 140, 255), 1: (200, 60, 160), 2: (255, 120, 0)}  # BGR per class


def draw_previews(out: Path, count: int) -> int:
    """Draw the boxes onto `count` training pictures, saved in out/preview.

    Numbers in a report cannot show a box that is shifted, a belt labelled as a phone, or a
    picture squeezed out of shape. Looking at the pictures can - always look at your data.
    """
    pictures = sorted(
        (out / "images" / "train").iterdir(),
        key=lambda p: hashlib.sha1(b"preview" + p.name.encode()).hexdigest(),
    )[:count]
    (out / "preview").mkdir(exist_ok=True)
    for picture in pictures:
        image = cv2.imread(str(picture))
        if image is None:
            continue
        height, width = image.shape[:2]
        label_file = out / "labels" / "train" / f"{picture.stem}.txt"
        for line in label_file.read_text().splitlines():
            parsed = parse_label_line(line)
            if parsed is None:
                continue
            class_id, cx, cy, w, h = parsed
            x1, y1 = round((cx - w / 2) * width), round((cy - h / 2) * height)
            x2, y2 = round((cx + w / 2) * width), round((cy + h / 2) * height)
            colour = PREVIEW_COLOURS[class_id]
            cv2.rectangle(image, (x1, y1), (x2, y2), colour, 2)
            cv2.putText(image, DMS_LABELS[class_id], (x1, max(12, y1 - 4)), 0, 0.5, colour, 2)
        cv2.imwrite(str(out / "preview" / f"{picture.stem}.jpg"), image)
    return len(pictures)


def count_boxes(out: Path) -> dict[str, Counter]:
    """Per split: pictures, empty pictures, and boxes per class - read back from disk."""
    totals = {}
    for split in ("train", "val"):
        counter: Counter = Counter()
        for label_file in (out / "labels" / split).glob("*.txt"):
            counter["pictures"] += 1
            classes = [int(line.split()[0]) for line in label_file.read_text().splitlines()]
            if not classes:
                counter["empty"] += 1
            for class_id in classes:
                counter[DMS_LABELS[class_id]] += 1
        totals[split] = counter
    return totals


def write_data_yaml(out: Path, sources: list[Path]) -> None:
    names = "\n".join(f"  {i}: {name}" for i, name in enumerate(DMS_LABELS))
    (out / "data.yaml").write_text(
        f"# Built by dms.build_dataset on {datetime.now():%Y-%m-%d %H:%M}\n"
        f"# from: {', '.join(s.name for s in sources)}\n"
        f"path: {out.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        f"names:\n{names}\n",
        encoding="utf-8",
    )


def format_report(reports: list[SourceReport], totals: dict[str, Counter], calib: int) -> str:
    lines = []
    for r in reports:
        used = ", ".join(f"{k} -> {v}" for k, v in r.mapping.items() if v != DROP) or "none"
        dropped = ", ".join(k for k, v in r.mapping.items() if v == DROP) or "none"
        images = ", ".join(f"{split} {n}" for split, n in sorted(r.images.items()))
        kept = ", ".join(f"{name} {r.kept[name]}" for name in DMS_LABELS)
        sizes = ", ".join(f"{size} ({n})" for size, n in r.sizes.most_common(3))
        lines += [
            f"Source {r.name}",
            f"  classes used    : {used}",
            f"  classes dropped : {dropped}",
            f"  pictures        : {images}",
            f"  picture sizes   : {sizes or 'none'}   (unreadable files {r.bad_pictures})",
            f"  boxes kept      : {kept}   (dropped {r.dropped}, unreadable {r.bad_lines})",
        ]
    header = f"{'split':<6}{'pictures':>10}{'empty':>8}" + "".join(f"{n:>11}" for n in DMS_LABELS)
    lines += ["", header]
    for split, c in totals.items():
        lines.append(
            f"{split:<6}{c['pictures']:>10}{c['empty']:>8}"
            + "".join(f"{c[name]:>11}" for name in DMS_LABELS)
        )
    lines.append(f"\nCalibration pictures: {calib} (in calib/)")
    for name in DMS_LABELS:
        if totals["train"][name] < MIN_BOXES_WARNING:
            lines.append(
                f"NOTE: {totals['train'][name]} {name} boxes in train - fewer than "
                f"{MIN_BOXES_WARNING}: expect weaker {name} detection (add your own pictures)"
            )
    return "\n".join(lines)


def build(
    sources: list[Path],
    out: Path,
    overrides: dict[str, str] | None = None,
    val_percent: int = 15,
    calib: int = 1024,
    preview: int = 30,
) -> str:
    """Build the dataset and return the report text (also saved as out/report.txt)."""
    if out.exists() and any(out.iterdir()):
        raise DatasetError(f"{out} already exists and is not empty - delete it first: rm -r {out}")
    for folder in ("images/train", "images/val", "labels/train", "labels/val", "calib", "preview"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    reports = [add_source(s, out, overrides or {}, val_percent) for s in sources]
    write_data_yaml(out, sources)
    text = format_report(reports, count_boxes(out), pick_calibration(out, calib))
    text += f"\nPreview pictures with boxes: {draw_previews(out, preview)} (in preview/)"
    (out / "report.txt").write_text(text + "\n", encoding="utf-8")
    return text


# ---------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------


def parse_override(text: str) -> tuple[str, str]:
    """'Mobile=phone' -> ('mobile', 'phone'). The target must be one of ours, or drop."""
    if "=" not in text:
        raise argparse.ArgumentTypeError(f"expected NAME=CLASS, got {text!r}")
    name, target = (part.strip() for part in text.split("=", 1))
    if target not in (*DMS_LABELS, DROP):
        choices = ", ".join((*DMS_LABELS, DROP))
        raise argparse.ArgumentTypeError(f"{target!r} must be one of: {choices}")
    return normalise(name), target


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Merge YOLO datasets into the DMS dataset.")
    parser.add_argument("sources", nargs="+", type=Path, help="source dataset folders")
    parser.add_argument("--out", type=Path, required=True, help="the new dataset folder")
    parser.add_argument(
        "--map",
        type=parse_override,
        action="append",
        default=[],
        metavar="NAME=CLASS",
        help="translate a source class name, e.g. --map Mobile=phone, or --map belt=drop",
    )
    parser.add_argument("--val-percent", type=int, default=15, help="val share of flat sources")
    parser.add_argument("--calib", type=int, default=1024, help="calibration pictures (1024)")
    parser.add_argument("--preview", type=int, default=30, help="pictures drawn with boxes (30)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = build(
            args.sources, args.out, dict(args.map), args.val_percent, args.calib, args.preview
        )
        print(report)
    except DatasetError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(f"\nDataset written to {args.out}/ - next: pack it (guide, Part 6)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
