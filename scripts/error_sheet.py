"""Build a thumbnail contact sheet of up to 30 misclassified Stage 5 test images."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path, PurePosixPath

from PIL import Image, ImageDraw, ImageFont

THUMB_SIZE = 128
COLS = 5
CELL_PAD_X = 16
CELL_PAD_TOP = 8
CAPTION_H = 38


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Build a contact sheet of misclassified test images."
    )
    parser.add_argument("--errors", default="reports/stage5/test_errors.csv")
    parser.add_argument("--img-dir", default="data/plantvillage")
    parser.add_argument("--out", default="reports/stage5/errors_sheet.png")
    parser.add_argument("--max-items", type=int, default=30)
    return parser.parse_args(argv)


def _short_name(label: str) -> str:
    """Compact class name for thumbnail captions."""
    if "___" in label:
        crop, disease = label.split("___", 1)
        return f"{crop.split('_', 1)[0]}:{disease.replace('_', ' ')[:16]}"
    return label.replace("_", " ")[:22]


def main(argv: list[str] | None = None) -> None:
    """Render up to --max-items misclassified test images into a contact sheet PNG."""
    args = parse_args(argv)

    with Path(args.errors).open("r", encoding="utf-8", newline="") as f:
        error_rows = list(csv.DictReader(f))[: args.max_items]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default()

    if not error_rows:
        sheet = Image.new("RGB", (480, 80), color=(255, 255, 255))
        draw = ImageDraw.Draw(sheet)
        draw.text((16, 30), "No test misclassifications found.", fill=(0, 0, 0), font=font)
        sheet.save(out_path)
        print(f"0 errors; wrote placeholder {out_path}")
        return

    n_items = len(error_rows)
    cols = min(COLS, n_items)
    rows_grid = math.ceil(n_items / cols)
    cell_w = THUMB_SIZE + 2 * CELL_PAD_X
    cell_h = THUMB_SIZE + CELL_PAD_TOP + CAPTION_H

    sheet = Image.new("RGB", (cols * cell_w, rows_grid * cell_h), color=(250, 250, 250))
    draw = ImageDraw.Draw(sheet)
    img_dir = Path(args.img_dir)

    for idx, row in enumerate(error_rows):
        r_idx = idx // cols
        c_idx = idx % cols
        x0 = c_idx * cell_w
        y0 = r_idx * cell_h

        img_path = img_dir.joinpath(*PurePosixPath(row["path"]).parts)
        with Image.open(img_path) as im:
            thumb = im.convert("RGB").resize((THUMB_SIZE, THUMB_SIZE))
        sheet.paste(thumb, (x0 + CELL_PAD_X, y0 + CELL_PAD_TOP))

        true_s = _short_name(row["true_label"])
        pred_s = _short_name(row["pred_label"])
        conf_val = float(row["confidence"])
        line1 = f"{true_s} ->"
        line2 = f"{pred_s} ({conf_val:.2f})"
        text_y = y0 + CELL_PAD_TOP + THUMB_SIZE + 4
        draw.text((x0 + 6, text_y), line1, fill=(20, 20, 20), font=font)
        draw.text((x0 + 6, text_y + 14), line2, fill=(180, 30, 30), font=font)

    sheet.save(out_path)
    print(f"Wrote {n_items} error thumbnails to {out_path}")


if __name__ == "__main__":
    main()
