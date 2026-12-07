"""One loader for every dataset: a split CSV in configs/splits/ (columns split,label,image,mask,crop).

  split  train | test
  label  good | defect
  image  path relative to the data root
  mask   path relative to the data root, or empty (good image, or a defect with an image label only)
  crop   0, or N = centre crop N x N px before resizing (ISP-AD)

Images: resize to H x W (bilinear), ImageNet normalisation. Masks: train bilinear, test nearest (as the
SuperSimpleNet evaluation), then binarised at 0.5. W never reads the masks, only the label.
"""
import csv
import os

import PIL.Image
import torch
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
SPLIT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs", "splits")


class CSVDataset(torch.utils.data.Dataset):
    def __init__(self, data_root, split_name, split, size, include_defects):
        """split_name: CSV file name without .csv; split: "train" | "test"; size: (H, W);
        include_defects: keep the training defect images (F and W; U trains on good images only)."""
        super().__init__()
        self.img_h, self.img_w = size
        self.imagesize = (3, self.img_h, self.img_w)
        self.transform_img = transforms.Compose([
            transforms.Resize((self.img_h, self.img_w)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])
        interp = transforms.InterpolationMode.NEAREST if split == "test" else transforms.InterpolationMode.BILINEAR
        self.transform_mask = transforms.Compose([
            transforms.Resize((self.img_h, self.img_w), interpolation=interp),
            transforms.ToTensor(),
        ])
        self.rows = []
        with open(os.path.join(SPLIT_DIR, f"{split_name}.csv")) as fh:
            for r in csv.DictReader(fh):
                if r["split"] != split:
                    continue
                if split == "train" and r["label"] != "good" and not include_defects:
                    continue
                self.rows.append((r["label"], os.path.join(data_root, r["image"]),
                                  os.path.join(data_root, r["mask"]) if r["mask"] else None, int(r["crop"] or 0)))
        n_good = sum(1 for x in self.rows if x[0] == "good")
        n_mask = sum(1 for x in self.rows if x[0] != "good" and x[2])
        print(f"{split_name}/{split}: {n_good} good + {len(self.rows) - n_good} defect ({n_mask} with masks), "
              f"input {self.img_h}x{self.img_w}")

    @staticmethod
    def _crop(im, n):
        if not n:
            return im
        w, h = im.size
        left, top = (w - n) // 2, (h - n) // 2
        return im.crop((left, top, left + n, top + n))

    def __getitem__(self, idx):
        label, image_path, mask_path, crop = self.rows[idx]
        image = self.transform_img(self._crop(PIL.Image.open(image_path).convert("RGB"), crop))
        if mask_path is not None:
            mask = self._crop(PIL.Image.open(mask_path).convert("L"), crop)
            mask = (self.transform_mask(mask) > 0.5).float()
        else:
            mask = torch.zeros(1, self.img_h, self.img_w)
        return {"image": image, "mask": mask, "is_anomaly": int(label != "good")}

    def __len__(self):
        return len(self.rows)
