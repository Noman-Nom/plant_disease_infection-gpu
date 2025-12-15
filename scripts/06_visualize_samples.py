"""
Visualize sample images with mask overlays.

Saves overlay PNGs to outputs/visualizations/sample_overlays/ and prints paths.
"""
import json
import random
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np


PROJECT_ROOT = Path(__file__).parent.parent
OUT_DIR = PROJECT_ROOT / 'outputs' / 'visualizations' / 'sample_overlays'
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_coco(split='train'):
    ann_file = PROJECT_ROOT / 'data' / 'raw' / f'annotation_{split}.json'
    with open(ann_file, 'r') as f:
        return json.load(f)


def overlay_image_mask(img_path, mask_path, out_path, alpha=0.5):
    img = Image.open(img_path).convert('RGBA')
    mask = Image.open(mask_path).convert('L')

    # create color mask (red)
    color = Image.new('RGBA', img.size, (255, 0, 0, 0))
    mask_resized = mask.resize(img.size, resample=Image.NEAREST)
    mask_arr = np.array(mask_resized)
    alpha_mask = (mask_arr > 0).astype(np.uint8) * int(255 * alpha)
    overlay = Image.new('RGBA', img.size, (255, 0, 0, 0))
    overlay.putalpha(Image.fromarray(alpha_mask))

    composite = Image.alpha_composite(img, overlay)
    composite.save(out_path)


def main():
    coco = load_coco('train')
    images = {im['id']: im for im in coco['images']}
    ann_by_image = {}
    for ann in coco['annotations']:
        ann_by_image.setdefault(ann['image_id'], []).append(ann)

    cat_id_to_name = {cat['id']: cat.get('name', str(cat['id'])) for cat in coco.get('categories', [])}

    # compute class counts
    counts = {}
    for ann in coco['annotations']:
        counts[ann['category_id']] = counts.get(ann['category_id'], 0) + 1

    # pick top 5 classes
    top_classes = sorted(counts.items(), key=lambda x: x[1], reverse=True)[:5]
    samples = []
    for class_id, _ in top_classes:
        # find an image that has this class_id
        for img_id, anns in ann_by_image.items():
            if any(a['category_id'] == class_id for a in anns):
                samples.append((class_id, img_id))
                break

    # also pick 5 random images
    rand_imgs = random.sample(list(images.keys()), min(5, len(images)))
    for img_id in rand_imgs:
        samples.append((None, img_id))

    saved = []
    for idx, (class_id, img_id) in enumerate(samples, 1):
        info = images[img_id]
        img_path = PROJECT_ROOT / 'data' / 'raw' / 'images' / 'train' / info['file_name']

        # try to find corresponding mask file(s) in annotations/train
        mask_dir = PROJECT_ROOT / 'data' / 'raw' / 'annotations' / 'train'
        # assume mask filename pattern matches image filename replace extension
        mask_name = Path(info['file_name']).with_suffix('.png').name
        mask_path = mask_dir / mask_name

        out_name = f"sample_{idx:02d}_{img_path.stem}.png"
        out_path = OUT_DIR / out_name

        if img_path.exists() and mask_path.exists():
            overlay_image_mask(img_path, mask_path, out_path)
            label = cat_id_to_name.get(class_id, 'random') if class_id is not None else 'random'
            print(f"Saved overlay for image {info['file_name']} (label={label}) -> {out_path}")
            saved.append(out_path)
        else:
            print(f"Skipping {info['file_name']}: image or mask missing (image: {img_path.exists()}, mask: {mask_path.exists()})")

    if not saved:
        print("No sample overlays saved. Check whether image/mask files exist in data/raw/images/train and data/raw/annotations/train.")
    else:
        print('\nSample overlays saved to:')
        for p in saved:
            print(f'  {p}')


if __name__ == '__main__':
    main()
