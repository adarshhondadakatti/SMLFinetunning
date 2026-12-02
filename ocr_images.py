"""OCR a folder of invoice images into .txt files the rest of the repo can read.

The model, real_invoices.py and demo_app.py all read text only, so images must be
OCR'd first. Writes one <name>.txt next to each image (EasyOCR, GPU if available).

    pip install easyocr
    python ocr_images.py data/real            # data/real/*.jpg|png|tif -> *.txt
    python real_invoices.py template data/real
    #   label each .label.json by hand, then:
    python real_invoices.py check data/real
    python evaluate.py --finetuned gemma3-270m-gst

Quick qualitative look instead of labelling: OCR, then paste a .txt into demo_app.py.
"""
import argparse
import glob
import os

import numpy as np
import torch
from PIL import Image, ImageOps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default="data/real")
    ap.add_argument("--langs", default="en", help="EasyOCR languages, comma-separated (e.g. en,hi,kn)")
    ap.add_argument("--force", action="store_true", help="re-OCR even if a .txt already exists")
    ap.add_argument("--cpu", action="store_true", help="force CPU even if CUDA is available")
    ap.add_argument("--canvas", type=int, default=2560, help="detector canvas_size (px); 0 = EasyOCR default")
    ap.add_argument("--mag", type=float, default=1.0, help="mag_ratio; 1.0 = no upscaling")
    ap.add_argument("--rotate", default="0", help="extra clockwise rotation (deg), or 'auto' to try 0/90/180/270 and keep the most text")
    args = ap.parse_args()

    import easyocr
    gpu = torch.cuda.is_available() and not args.cpu
    reader = easyocr.Reader([s.strip() for s in args.langs.split(",")], gpu=gpu)
    read_kwargs = {} if not args.canvas else {"canvas_size": args.canvas, "mag_ratio": args.mag}

    exts = ("*.jpg", "*.jpeg", "*.png", "*.tif", "*.tiff", "*.bmp")
    images = sorted({p for e in exts for p in glob.glob(os.path.join(args.folder, e))})
    if not images:
        raise SystemExit(f"no images found in {args.folder}")

    print(f"OCR {len(images)} images (gpu={gpu}) -> .txt in {args.folder}")
    done = skipped = 0
    for i, img in enumerate(images, 1):
        out = os.path.splitext(img)[0] + ".txt"
        if os.path.exists(out) and not args.force:
            skipped += 1
            continue
        # PIL decode + RGB convert: cv2.imread returns None / empty crops on CMYK or alpha JPEGs.
        # exif_transpose first: phone photos carry orientation 6/8 (90/270 deg) and
        # convert() drops that tag, so EasyOCR would otherwise read the page sideways.
        with Image.open(img) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        # ponytail: brute-force 4 rotations, pick the longest output — 4x OCR cost,
        # upgrade to a real orientation classifier if that becomes the bottleneck.
        rots = (0, 90, 180, 270) if args.rotate == "auto" else (float(args.rotate),)
        best = ""
        for r in rots:
            page = im.rotate(-r, expand=True) if r % 360 else im
            lines = reader.readtext(np.asarray(page), detail=0, paragraph=False, **read_kwargs)
            if len("\n".join(lines)) > len(best):
                best = "\n".join(lines)
        with open(out, "w", encoding="utf-8") as f:
            f.write(best)
        done += 1
        print(f"[{i}/{len(images)}] {os.path.basename(out)} ({len(lines)} lines)", flush=True)

    print(f"\n{done} written, {skipped} skipped (already had .txt). Next: real_invoices.py template {args.folder}")


if __name__ == "__main__":
    main()