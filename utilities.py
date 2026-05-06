import torch
from torch.utils.data import Dataset
from PIL import Image
from collections import defaultdict
from pathlib import Path
import json
import shutil


class COCODetectionDataset(Dataset):
    def __init__(self, images_dir, annotations, image_ids=None, transforms=None):
        self.images_dir = Path(images_dir)
        if isinstance(annotations, (str, Path)):
            with open(annotations, "r") as f:
                self.coco = json.load(f)
        elif isinstance(annotations, dict):
            self.coco = annotations
        else:
            raise TypeError("annotations must be a COCO dict or path to a COCO json file.")

        self.transforms = transforms

        self.img_id_to_info = {img["id"]: img for img in self.coco["images"]}
        if image_ids is None:
            self.image_ids = [img["id"] for img in self.coco["images"]]
        else:
            self.image_ids = image_ids

        missing_ids = [img_id for img_id in self.image_ids if img_id not in self.img_id_to_info]
        if missing_ids:
            raise ValueError(f"Found image ids not present in annotations: {missing_ids[:10]}")

        self.cat_ids = sorted([c["id"] for c in self.coco["categories"]])

        # Map original COCO category IDs to contiguous labels starting at 1
        self.cat_id_to_label = {cat_id: i for i, cat_id in enumerate(self.cat_ids)}
        self.label_to_cat_id = {v: k for k, v in self.cat_id_to_label.items()}

        self.anns_by_img = defaultdict(list)
        
        for ann in self.coco["annotations"]:
            self.anns_by_img[ann["image_id"]].append(ann)

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        img_info = self.img_id_to_info[image_id]
        img_path = self.images_dir / img_info["file_name"]

        image = Image.open(img_path).convert("RGB")
        anns = self.anns_by_img[image_id]

        boxes = []
        labels = []
        areas = []
        iscrowd = []

        for ann in anns:
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0:
                continue

            boxes.append([x, y, x + w, y + h])
            labels.append(self.cat_id_to_label[ann["category_id"]])
            areas.append(ann.get("area", w * h))
            iscrowd.append(ann.get("iscrowd", 0))

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        areas = torch.as_tensor(areas, dtype=torch.float32)
        iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([image_id]),
            "area": areas,
            "iscrowd": iscrowd,
        }

        image = torch.from_numpy(
            __import__("numpy").array(image)
        ).permute(2, 0, 1).float() / 255.0

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target


def _build_split_coco(coco_dict, split_image_ids):
    split_image_id_set = set(split_image_ids)
    split_images = [img for img in coco_dict["images"] if img["id"] in split_image_id_set]
    split_annotations = [
        ann for ann in coco_dict["annotations"] if ann["image_id"] in split_image_id_set
    ]

    split_coco = {
        "images": split_images,
        "annotations": split_annotations,
        "categories": coco_dict["categories"],
    }

    if "info" in coco_dict:
        split_coco["info"] = coco_dict["info"]
    if "licenses" in coco_dict:
        split_coco["licenses"] = coco_dict["licenses"]

    return split_coco


def create_split_sample_dataset(
    source_train_dir,
    source_annotations_file,
    splits,
    output_root="seaships_sample",
):
    source_train_dir = Path(source_train_dir)
    source_annotations_file = Path(source_annotations_file)
    output_root = Path(output_root)

    with open(source_annotations_file, "r") as f:
        coco = json.load(f)

    img_id_to_info = {img["id"]: img for img in coco["images"]}

    for split_name in ("train", "val", "test"):
        if split_name not in splits:
            raise ValueError(f"Missing split '{split_name}' in splits dictionary.")

    for split_name, split_image_ids in splits.items():
        split_dir = output_root / split_name
        if split_dir.exists():
            shutil.rmtree(split_dir)
        split_dir.mkdir(parents=True, exist_ok=True)

        for image_id in split_image_ids:
            if image_id not in img_id_to_info:
                raise ValueError(f"Image id {image_id} not found in source COCO file.")

            file_name = img_id_to_info[image_id]["file_name"]
            src_img = source_train_dir / file_name
            dst_img = split_dir / file_name

            if not src_img.exists():
                raise FileNotFoundError(f"Source image not found: {src_img}")

            shutil.copy2(src_img, dst_img)

        split_coco = _build_split_coco(coco, split_image_ids)
        split_ann_path = split_dir / "_annotations.coco.json"
        with open(split_ann_path, "w") as f:
            json.dump(split_coco, f, indent=2)

    return output_root