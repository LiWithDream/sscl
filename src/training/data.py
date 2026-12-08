import json
import hashlib
import logging
import math
import os
import random
from dataclasses import dataclass
from functools import lru_cache
from multiprocessing import Value
from typing import List, Tuple, Optional, Mapping, Sequence
import numpy as np
from training.misc import get_tokenizer
from training.utils import mask2box
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader, RandomSampler, Sampler
from torch.utils.data.distributed import DistributedSampler
from open_clip.transform import FixedSizeCrop, _convert_to_rgb, det_image_transform, get_scale, image_transform
from pycocotools.coco import COCO
from training.coco_api import COCOPanoptic
from panopticapi import utils
from torchvision.transforms import Normalize
from torchvision.transforms import Normalize, Compose, RandomResizedCrop, InterpolationMode, ToTensor, Resize, \
    CenterCrop
import torchvision.transforms.functional as TVF
# import mmcv
import io
# from mmengine.fileio import get
try:
    from petrel_client.client import Client
except:
    Client = None
from open_clip.transform import ResizeLongest


CF_SYNCLIP_MAX_CATEGORIES = 4
CISC_CF_SYNCLIP_MAX_CATEGORIES = 8
CF_SYNCLIP_EXPECTED_IMAGE_KEYS = 118_287
CF_SYNCLIP_EXPECTED_UNIQUE_LABELS = 1_232
CF_SYNCLIP_EXPECTED_LABEL_PRESENCES = 628_567
CF_SYNCLIP_EXPECTED_EMPTY_IMAGES = 381
CF_SYNCLIP_SIDECAR_SHA256 = (
    "33b79625d62f5597507a55590781f91a02258511f21e0cd3b9493d51511961af"
)
CF_SYNCLIP_VOCAB_SHA256 = (
    "0862e547817e4434e531198e20ba5968a1552dea11be4975ae919702ca022899"
)
CF_SYNCLIP_RAW_VOCABULARY_SHA256 = (
    "8dfd5d3d7662538a44d7c3dddc6dcdc52140fa23874e8807ccf7038d37023035"
)
CF_SYNCLIP_PROMPT_TABLE_SHA256 = (
    "3f7636203ece5bf2f798b2f1331a1a8115c11c75d16c8d700e0287f75b41ff27"
)
CF_SYNCLIP_PROMPT_TEMPLATE = "a photo of {}"
def _paired_full_data_protocol_enabled(args):
    return bool(getattr(args, "cisc_paired_runtime_guard", False)) and str(
        getattr(args, "training_method", "")
    ) in {"declip", "sscl"}


def _paired_full_generator(args, stream):
    generator = torch.Generator()
    seed = (
        int(getattr(args, "seed", 0))
        + 1_000_003 * int(getattr(args, "rank", 0))
        + 1_000_000_007 * int(stream)
    )
    generator.manual_seed(seed)
    return generator


def _seed_paired_full_worker(_worker_id):
    # DataLoader derives this seed from its explicitly frozen generator.  Make
    # every RNG used by the inherited crop path follow that same arm-independent
    # worker seed.
    seed = int(torch.initial_seed()) % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


@dataclass(frozen=True)
class CFSynCLIPUnionPresence:
    """Validated released SynCLIP image-presence table and exact raw vocabulary.

    This interface intentionally has no access to COCO instance or panoptic
    annotations.  It is separate from ``_sample_semantic_categories`` because
    the production CF-SGSR contract keys sampling only by the experiment seed
    and COCO image id, never by rank, worker, epoch, or augmentation RNG state.
    """

    sidecar_path: str
    vocab_path: str
    presence: Mapping[str, Tuple[str, ...]]
    vocabulary: Tuple[str, ...]
    label_to_index: Mapping[str, int]


def _cf_sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _cf_canonical_json_sha256(value):
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _cf_resolve_path(path, default):
    value = str(path or default)
    return os.path.abspath(os.path.expanduser(value))


@lru_cache(maxsize=4)
def _load_cf_synclip_union_presence_cached(sidecar_path, vocab_path):
    """Load the two frozen artifacts and fail closed on bytes and schema."""
    if not os.path.isfile(sidecar_path):
        raise FileNotFoundError(
            f"CF-SGSR SynCLIP union sidecar not found: {sidecar_path}"
        )
    if not os.path.isfile(vocab_path):
        raise FileNotFoundError(
            f"CF-SGSR checked union vocabulary not found: {vocab_path}"
        )
    observed_sidecar_sha = _cf_sha256_file(sidecar_path)
    if observed_sidecar_sha != CF_SYNCLIP_SIDECAR_SHA256:
        raise ValueError(
            "CF-SGSR SynCLIP sidecar SHA-256 mismatch: expected "
            f"{CF_SYNCLIP_SIDECAR_SHA256}, got {observed_sidecar_sha}."
        )
    observed_vocab_sha = _cf_sha256_file(vocab_path)
    if observed_vocab_sha != CF_SYNCLIP_VOCAB_SHA256:
        raise ValueError(
            "CF-SGSR checked vocabulary SHA-256 mismatch: expected "
            f"{CF_SYNCLIP_VOCAB_SHA256}, got {observed_vocab_sha}."
        )

    with open(sidecar_path, "r", encoding="utf-8") as handle:
        raw_presence = json.load(handle)
    with open(vocab_path, "r", encoding="utf-8") as handle:
        raw_vocab = json.load(handle)
    if type(raw_presence) is not dict or len(raw_presence) != CF_SYNCLIP_EXPECTED_IMAGE_KEYS:
        raise ValueError(
            "CF-SGSR SynCLIP sidecar must contain exactly "
            f"{CF_SYNCLIP_EXPECTED_IMAGE_KEYS} image keys."
        )
    categories = raw_vocab.get("categories") if type(raw_vocab) is dict else None
    if type(categories) is not list or len(categories) != CF_SYNCLIP_EXPECTED_UNIQUE_LABELS:
        raise ValueError(
            "CF-SGSR checked vocabulary must contain exactly "
            f"{CF_SYNCLIP_EXPECTED_UNIQUE_LABELS} categories."
        )
    expected_source = raw_vocab.get("source", {})
    if expected_source.get("sha256") != CF_SYNCLIP_SIDECAR_SHA256:
        raise ValueError("CF-SGSR vocabulary does not identify the frozen sidecar.")
    expected_audit = {
        "image_keys": CF_SYNCLIP_EXPECTED_IMAGE_KEYS,
        "unique_labels": CF_SYNCLIP_EXPECTED_UNIQUE_LABELS,
        "label_presences": CF_SYNCLIP_EXPECTED_LABEL_PRESENCES,
        "empty_images": CF_SYNCLIP_EXPECTED_EMPTY_IMAGES,
    }
    if raw_vocab.get("source_audit") != expected_audit:
        raise ValueError("CF-SGSR vocabulary source audit differs from the frozen audit.")
    protocol = raw_vocab.get("protocol", {})
    if protocol.get("prompt_template") != CF_SYNCLIP_PROMPT_TEMPLATE:
        raise ValueError("CF-SGSR vocabulary canonical prompt contract changed.")

    vocabulary = []
    for expected_id, category in enumerate(categories, start=1):
        if type(category) is not dict or set(category) != {"id", "raw_label"}:
            raise ValueError(f"CF-SGSR vocabulary category {expected_id} has invalid fields.")
        if category["id"] != expected_id:
            raise ValueError("CF-SGSR vocabulary ids must be contiguous from one.")
        raw_label = category["raw_label"]
        if type(raw_label) is not str or not raw_label:
            raise ValueError(f"CF-SGSR vocabulary category {expected_id} has invalid text.")
        vocabulary.append(raw_label)
    if vocabulary != sorted(vocabulary) or len(vocabulary) != len(set(vocabulary)):
        raise ValueError("CF-SGSR raw vocabulary must be unique and Unicode sorted.")
    if _cf_canonical_json_sha256(vocabulary) != CF_SYNCLIP_RAW_VOCABULARY_SHA256:
        raise ValueError("CF-SGSR raw vocabulary table hash mismatch.")
    canonical_prompts = [CF_SYNCLIP_PROMPT_TEMPLATE.format(label) for label in vocabulary]
    if _cf_canonical_json_sha256(canonical_prompts) != CF_SYNCLIP_PROMPT_TABLE_SHA256:
        raise ValueError("CF-SGSR canonical prompt table hash mismatch.")

    vocabulary_set = set(vocabulary)
    presence = {}
    label_presences = 0
    empty_images = 0
    for filename, raw_labels in raw_presence.items():
        if type(filename) is not str or not filename or type(raw_labels) is not list:
            raise ValueError("CF-SGSR sidecar entries must map filenames to raw-label lists.")
        if any(type(label) is not str or not label for label in raw_labels):
            raise ValueError(f"CF-SGSR sidecar has invalid raw labels for {filename!r}.")
        labels = tuple(sorted(set(raw_labels)))
        if len(labels) != len(raw_labels):
            raise ValueError(f"CF-SGSR sidecar has duplicate labels for {filename!r}.")
        unknown = [label for label in labels if label not in vocabulary_set]
        if unknown:
            raise ValueError(
                f"CF-SGSR sidecar has labels absent from checked vocabulary: {unknown[:3]}."
            )
        presence[filename] = labels
        label_presences += len(labels)
        empty_images += int(not labels)
    if label_presences != CF_SYNCLIP_EXPECTED_LABEL_PRESENCES:
        raise ValueError("CF-SGSR sidecar label-presence count mismatch.")
    if empty_images != CF_SYNCLIP_EXPECTED_EMPTY_IMAGES:
        raise ValueError("CF-SGSR sidecar empty-image count mismatch.")

    frozen_vocabulary = tuple(vocabulary)
    return CFSynCLIPUnionPresence(
        sidecar_path=sidecar_path,
        vocab_path=vocab_path,
        presence=presence,
        vocabulary=frozen_vocabulary,
        label_to_index={label: index for index, label in enumerate(frozen_vocabulary)},
    )


def load_cf_synclip_union_presence(sidecar_path="", vocab_path=""):
    """Load optional external union-vocabulary presence sidecar when explicitly provided."""
    if not str(sidecar_path).strip():
        raise FileNotFoundError(
            "External union sidecar path must be explicitly provided via --cf-synclip-sidecar."
        )
    resolved_sidecar = _cf_resolve_path(sidecar_path, "")
    resolved_vocab = _cf_resolve_path(vocab_path, "")
    return _load_cf_synclip_union_presence_cached(resolved_sidecar, resolved_vocab)


def sample_cf_synclip_union_labels(
    labels: Sequence[str], *, image_id: int, experiment_seed: int,
    max_categories: int = CF_SYNCLIP_MAX_CATEGORIES,
):
    """Apply the image-stable CF category sampling rule."""
    max_categories = int(max_categories)
    if max_categories <= 0:
        raise ValueError("CF-SGSR category count must be positive.")
    values = sorted(set(labels))
    if len(values) <= max_categories:
        return values
    selected = random.Random(int(experiment_seed) + int(image_id)).sample(
        values, max_categories
    )
    return sorted(selected)


def cf_synclip_union_category_fields(
    table, *, filename, image_id, experiment_seed,
    max_categories=CF_SYNCLIP_MAX_CATEGORIES,
):
    """Encode one image's exact released-union labels as padded row ids."""
    key = os.path.basename(str(filename))
    if key not in table.presence:
        raise KeyError(
            f"COCO image {image_id} / {key!r} is absent from the frozen SynCLIP sidecar."
        )
    selected = sample_cf_synclip_union_labels(
        table.presence[key],
        image_id=int(image_id),
        experiment_seed=int(experiment_seed),
        max_categories=int(max_categories),
    )
    indices = torch.zeros(int(max_categories), dtype=torch.long)
    valid = torch.zeros(int(max_categories), dtype=torch.float32)
    for slot, label in enumerate(selected):
        try:
            indices[slot] = int(table.label_to_index[label])
        except KeyError as exc:
            raise ValueError(f"Unknown CF-SGSR raw union label: {label!r}.") from exc
        valid[slot] = 1.0
    return indices, valid


def _sample_semantic_categories(values, max_categories, image_id):
    """Subsample labels without perturbing the augmentation RNG stream.

    SGSR needs at most ``max_categories`` labels, while the matched DeCLIP
    control does not sample labels at all.  Using the module-level ``random``
    generator here would therefore change the next image's random grid/crops
    only in the SGSR arm.  A worker-seed/image-id keyed local generator keeps
    label sampling reproducible and independent of spatial augmentation.
    """
    values = list(values)
    if len(values) <= int(max_categories):
        return values
    worker_seed = int(torch.initial_seed())
    sample_seed = (
        worker_seed ^ (int(image_id) * 0x9E3779B97F4A7C15)
    ) & ((1 << 64) - 1)
    selected = random.Random(sample_seed).sample(values, int(max_categories))
    return sorted(selected)


def _longest_resize_semantic_token_mask(
    *, image_hw, grid_hw, canvas_sizes
):
    """Return tokens whose centres are non-padding in every ResizeLongest view.

    ``GridDistillDataset`` builds the student image and the VFM proxy with the
    same right/bottom-padding geometry at different square resolutions. The
    shared semantic graph must exclude a token if its centre falls outside the
    resized image in either view. This mirrors ``ResizeLongest``'s rounded
    dimensions exactly and is independent of normalized padding pixel values.
    """
    image_h, image_w = (int(image_hw[0]), int(image_hw[1]))
    grid_h, grid_w = (int(grid_hw[0]), int(grid_hw[1]))
    if min(image_h, image_w, grid_h, grid_w) <= 0:
        raise ValueError(
            f"Invalid semantic mask geometry image={image_hw}, grid={grid_hw}."
        )
    valid = torch.ones(grid_h, grid_w, dtype=torch.bool)
    longest = float(max(image_h, image_w))
    for raw_canvas in canvas_sizes:
        canvas = int(raw_canvas)
        if canvas <= 0:
            raise ValueError(f"Semantic mask canvas must be positive, got {canvas}.")
        resized_h = round(image_h * canvas / longest)
        resized_w = round(image_w * canvas / longest)
        y_centres = (torch.arange(grid_h, dtype=torch.float64) + 0.5) * (
            float(canvas) / float(grid_h)
        )
        x_centres = (torch.arange(grid_w, dtype=torch.float64) + 0.5) * (
            float(canvas) / float(grid_w)
        )
        valid &= (y_centres[:, None] < float(resized_h))
        valid &= (x_centres[None, :] < float(resized_w))
    return valid.flatten().to(dtype=torch.float32)



class ProposalDistillDataset(Dataset):
    def __init__(self, input_filename, transforms, image_root,
                 crop_size=224,
                 tokenizer=None, args=None):
        logging.debug(f'Loading coco style data from {input_filename}.')
        self.coco = COCO(input_filename)
        logging.debug('Done loading data.')
        self.transforms = transforms
        self.tokenize = tokenizer
        self.image_root = image_root
        self.image_ids = list(self.coco.imgs.keys())
        self.max_anns = 20
        if not isinstance(crop_size, (tuple, list)):
            crop_size = [crop_size, crop_size]
        self.crop_size = crop_size
        self.args = args
        self.min_size = args.min_size
        self.max_size = args.max_size
        self.ceph_root = args.train_ceph_root
        self.use_ceph = (self.ceph_root != "")
        self.FILE_CLIENT = None
        L = args.det_image_size//args.downsample_factor
        if args.use_vfm == "dino-B-8":  # patch 8
            proxy_resolution = L * 8 
        elif args.use_vfm in ["dinov2-L","dinov2-B"]: # patch 14
            proxy_resolution = L* 14
        elif args.use_vfm.startswith("dinov3") or args.use_vfm in ["sam-B","sam-L","dino-B-16"]: # patch 16
            proxy_resolution = L* 16
        else:
            raise NotImplementedError(f"Proxy type '{args.use_vfm}' is not implemented.")
        self.proxy_transform = det_image_transform(
                proxy_resolution,
                is_train=False,
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )

    def read_image(self, image_name):
        if self.use_ceph:
            image_path = os.path.join(self.ceph_root, image_name)
            if self.FILE_CLIENT is None:
                self.FILE_CLIENT = Client()
            try:
                img_bytes = self.FILE_CLIENT.get(image_path)
                buff = io.BytesIO(img_bytes)
                image = Image.open(buff)
            except:
                print(f"Cannot load {image_path}", flush=True)
                return None
        else:
            image_path = os.path.join(self.image_root, image_name)
            try:
                image = Image.open(image_path)
            except:
                print(f"Cannot load {image_path}", flush=True)
                return None
        width, height = image.size
        if width < 10 or height < 10:
            print(f"Invalid image, size {image.size}", flush=True)
            return None

        return image

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_info = self.coco.imgs[image_id]
        if 'file_name' in image_info:
            image_name = image_info['file_name']
        else:
            assert 'coco_url' in image_info
            coco_url = image_info['coco_url'].split('/')
            image_name = os.path.join(coco_url[-2], coco_url[-1])

        old_image = self.read_image(image_name)
        proxy_image=self.proxy_transform(old_image)
        if old_image is None:
            next_id = random.choice(range(self.__len__()))
            return self.__getitem__(next_id)
        img_w, img_h = old_image.width, old_image.height
        new_image = self.transforms[0](old_image)
        scale = get_scale(old_image, new_image)
        anns = self.coco.imgToAnns[image_id]
        boxes_template = torch.zeros(self.max_anns, 4 + 1)    # xyxy s
        texts=[]
        image_crops = torch.zeros(self.max_anns, 3, *self.crop_size)
        indices = list(range(len(anns)))
        random.shuffle(indices)
        num_valid_boxes = 0
        for i, ann_id in enumerate(indices[:self.max_anns]):
            ann = anns[ann_id]
            x, y, w, h = ann['bbox']
            if w*h < (self.min_size ** 2) or w*h > (self.max_size ** 2):
                continue
            num_valid_boxes += 1
            cx, cy = x + w*0.5, y + h*0.5
            x0, y0, x1, y1 = \
                max(cx - w*0.75, 0), max(cy - h*0.75, 0), min(cx + w*0.75, img_w), min(cy + h*0.75, img_h)
            image_crops[i] = self.transforms[1](old_image.crop((x0, y0, x1, y1)))   # image crops
            box_info = torch.tensor([x, y, x + w, y + h, 1.0])    # x, y, x + w, y + h
            boxes_template[i] = box_info

        if num_valid_boxes == 0:
            boxes_template[0] = torch.tensor([0, 0, img_w / 4, img_h / 4, 1.0])    # avoid empty
            image_crops[0] = self.transforms[1](old_image.crop((0, 0, img_w // 4, img_h // 4)))

        _, h, w = new_image.shape

        boxes_template[:, :4] *= scale
        boxes_template[:, [0, 2]] /= w
        boxes_template[:, [1, 3]] /= h
        return new_image, boxes_template, image_crops,proxy_image
    

class _LightweightCOCOIndex:
    """Memory-compact drop-in replacement for pycocotools.COCO without polygon masks (~45MB vs ~2.6GB)."""

    def __init__(self, imgs, cats, img_to_anns):
        self.imgs = imgs
        self.cats = cats
        self.imgToAnns = img_to_anns


def _load_compact_coco_for_distill(input_filename: str):
    import ctypes
    import gc
    import pickle

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    cache_name = f"compact_coco_{os.path.basename(input_filename)}.pkl"
    cache_path = os.path.join(repo_root, "metadata", cache_name)
    if os.path.isfile(cache_path):
        with open(cache_path, "rb") as f:
            payload = pickle.load(f)
        return _LightweightCOCOIndex(payload["imgs"], payload["cats"], payload["imgToAnns"])

    coco = COCO(input_filename)
    imgs = {
        img_id: {
            k: info[k]
            for k in ("id", "file_name", "coco_url", "height", "width")
            if k in info
        }
        for img_id, info in coco.imgs.items()
    }
    cats = {cat_id: dict(cat) for cat_id, cat in coco.cats.items()}
    img_to_anns = {
        img_id: [
            {
                "category_id": int(a["category_id"]),
                "bbox": tuple(float(x) for x in a["bbox"]),
            }
            if "bbox" in a
            else {"category_id": int(a["category_id"])}
            for a in anns
            if "category_id" in a
        ]
        for img_id, anns in coco.imgToAnns.items()
    }
    del coco
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    return _LightweightCOCOIndex(imgs, cats, img_to_anns)


class GridDistillDataset(Dataset):
    def __init__(self,
                 input_filename,
                 transforms,
                 image_root,
                 max_split=16,
                 crop_size=224,
                 pre_transforms=False,
                 ceph_root="",
                 args=None):
        if os.path.basename(input_filename) in ['lvis_v1_train.json', 'instances_train2017.json']:
            # coco style distillation
            logging.debug(f'Loading coco style data from {input_filename}.')
            self.coco = _load_compact_coco_for_distill(input_filename)
            logging.debug('Done loading data.')
            image_ids = list(self.coco.imgs.keys())
            self.style="coco"
        elif os.path.basename(input_filename) in ['chat.json','mixed_data.json','llava_v1_5_mix624k.json']:
            # llava style distillation
            with open(input_filename, 'r') as file:
                data = json.load(file)
            image_ids = [item["image"] for item in data]
            self.style="llava"
        else:
            raise ValueError(f"Unsupported file format or style for {input_filename}.")
        self._init_choices(max_split)
        self.transforms = transforms
        self.image_root = image_root
        self.args = args
        train_ratio = args.train_ratio
        if train_ratio < 1.0:
            num_images = int(len(image_ids) * train_ratio)
            random.shuffle(image_ids)
            image_ids = image_ids[:num_images]
        self.image_ids = image_ids
        self.max_anns = args.max_boxes
        if not isinstance(crop_size, (tuple, list)):
            crop_size = [crop_size, crop_size]
        self.crop_size = crop_size
        self._init_boxes()
        self.ceph_root = ceph_root
        self.use_ceph = (ceph_root != "")
        self.FILE_CLIENT = None
        L = args.det_image_size//args.downsample_factor
        if args.use_vfm:
            if args.use_vfm == "dino-B-8":  # patch 8
                proxy_resolution = L * 8 
            elif args.use_vfm in ["dinov2-L","dinov2-B"]: # patch 14
                proxy_resolution = L* 14
            elif args.use_vfm.startswith("dinov3") or args.use_vfm in ["sam-B","sam-L","dino-B-16"]: # patch 16
                proxy_resolution = L* 16
            else:
                raise NotImplementedError(f"Proxy type '{args.use_vfm}' is not implemented.")
            self.proxy_transform = det_image_transform(
                    proxy_resolution,
                    is_train=False,
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225])
            self.proxy_resolution = int(proxy_resolution)
        else:
            self.proxy_transform=None
            self.proxy_resolution = 0
        self.sgsr_max_categories = int(getattr(args, "sgsr_max_categories", 0))
        self.text_vfm_max_categories = int(getattr(args, "text_vfm_max_categories", 0))
        self.cf_sgsr_active = False
        self.cf_synclip_union = None
        self.semantic_max_categories = max(
            self.sgsr_max_categories,
            self.text_vfm_max_categories,
        )
        self.category_id_to_text_index = {}
        self.semantic_excluded_category_ids = set()
        if self.style == "coco" and hasattr(self, "coco"):
            sorted_cat_ids = sorted(int(cat_id) for cat_id in self.coco.cats.keys())
            self.category_id_to_text_index = {
                cat_id: text_index for text_index, cat_id in enumerate(sorted_cat_ids)
            }
            sgsr_active = float(getattr(args, "loss_sgsr_weight", 0.0)) > 0.0
            legacy_text_active = float(
                getattr(args, "loss_text_vfm_diffusion_weight", 0.0)
            ) > 0.0
            if sgsr_active:
                exclude_names = getattr(args, "sgsr_exclude_category_names", [])
                raw_exclude_ids = getattr(args, "sgsr_exclude_category_ids", [])
            elif legacy_text_active:
                exclude_names = getattr(args, "text_vfm_exclude_category_names", ["person"])
                raw_exclude_ids = getattr(args, "text_vfm_exclude_category_ids", [])
            else:
                exclude_names = []
                raw_exclude_ids = []
            if isinstance(exclude_names, str):
                exclude_names = [exclude_names]
            exclude_names = {
                str(name).strip().lower()
                for name in exclude_names
                if str(name).strip()
            }
            exclude_ids = {int(cat_id) for cat_id in raw_exclude_ids}
            for cat_id, category in self.coco.cats.items():
                cat_id = int(cat_id)
                category_name = str(category.get("name", "")).strip().lower()
                if cat_id in exclude_ids or category_name in exclude_names:
                    self.semantic_excluded_category_ids.add(cat_id)

    def read_image(self, image_name):
        if self.use_ceph:
            image_path = os.path.join(self.ceph_root, image_name)
            if self.FILE_CLIENT is None:
                self.FILE_CLIENT = Client()
            try:
                img_bytes = self.FILE_CLIENT.get(image_path)
                buff = io.BytesIO(img_bytes)
                image = Image.open(buff)
            except:
                print(f"Cannot load {image_path}", flush=True)
                return None
        else:
            image_path = os.path.join(self.image_root, image_name)
            try:
                image = Image.open(image_path)
            except:
                print(f"Cannot load {image_path}", flush=True)
                return None

        width, height = image.size
        if width < 10 or height < 10:
            print(f"Invalid image, size {image.size}", flush=True)
            return None
        return image

    def _init_choices(self, M=16):
        choices = []
        for m in range(1, M+1):
            for n in range((m + 1)//2, min(m*2 + 1, M+1)):
                choices.append((m, n))
        self.choices = choices

    def __len__(self):
        return len(self.image_ids)

    def _init_boxes(self, ):
        box_templates = {}
        for choice in self.choices:
            M, N = choice
            grid_x, grid_y = torch.meshgrid(torch.linspace(0, 1, N + 1), torch.linspace(0, 1, M + 1),
                                            indexing='xy')
            x0y0s = torch.stack([grid_x[:M, :N], grid_y[:M, :N]], dim=-1)
            x1y1s = torch.stack([grid_x[1:, 1:], grid_y[1:, 1:]], dim=-1)
            pseudo_boxes = torch.cat([x0y0s, x1y1s],dim=-1).view(-1, 4)

            assert pseudo_boxes.shape[0] == M*N
            box_templates[choice] = pseudo_boxes

        self.box_templates = box_templates

    def _obtain_image_crops(self, image, choice):
        image_crops = []
        img_w, img_h = image.size
        normed_boxes = self.box_templates[choice]
        indices = list(range(len(normed_boxes)))
        random.shuffle(indices)
        indices = indices[:self.max_anns]
        boxes = normed_boxes * torch.tensor([img_w, img_h, img_w, img_h])
        for idx in indices:
            box = boxes[idx]
            x0, y0, x1, y1 = box.tolist()    # todo expand
            if self.args.crop_scale > 1.0:
                box_w, box_h = x1 - x0, y1 - y0
                cx, cy = (x1 + x0)/2, (y1 + y0)/2
                delta_factor = 0.5 * self.args.crop_scale
                x0, y0, x1, y1 = max(cx - box_w * delta_factor, 0), max(cy - box_h * delta_factor, 0), \
                    min(cx + box_w * delta_factor, img_w), min(cy + box_h * delta_factor, img_h)
            vanilla_view=self.transforms[1](image.crop((x0, y0, x1, y1)))
            image_crops.append(vanilla_view)
        return torch.stack(image_crops), boxes[indices]
    
    def _load_target(self, id: int):
        return self.coco.loadAnns(self.coco.getAnnIds(id))

    def _sample_image_category_indices(self, image_id):
        max_categories = int(self.semantic_max_categories)
        if max_categories <= 0:
            return None
        if self.cf_sgsr_active:
            if self.style != "coco" or not hasattr(self, "coco"):
                raise ValueError("CF-SGSR requires the COCO grid dataset image index.")
            image_info = self.coco.imgs[int(image_id)]
            if "file_name" in image_info:
                filename = image_info["file_name"]
            elif "coco_url" in image_info:
                filename = image_info["coco_url"].rsplit("/", 1)[-1]
            else:
                raise KeyError(f"COCO image {image_id} has no filename for CF-SGSR.")
            return cf_synclip_union_category_fields(
                self.cf_synclip_union,
                filename=filename,
                image_id=int(image_id),
                experiment_seed=int(getattr(self.args, "seed", 0)),
                max_categories=max_categories,
            )
        indices = torch.zeros(max_categories, dtype=torch.long)
        valid = torch.zeros(max_categories, dtype=torch.float32)
        if str(getattr(self.args, "sgsr_vocab_mode", "gt_coco")).strip().lower() == "open_lexicon":
            return indices, valid
        if self.style != "coco" or not hasattr(self, "coco"):
            return indices, valid
        category_ids = sorted({
            int(annotation.get("category_id", -1))
            for annotation in self.coco.imgToAnns.get(image_id, [])
            if int(annotation.get("category_id", -1)) in self.category_id_to_text_index
            and int(annotation.get("category_id", -1)) not in self.semantic_excluded_category_ids
        })
        text_indices = [self.category_id_to_text_index[cat_id] for cat_id in category_ids]
        text_indices = _sample_semantic_categories(
            text_indices,
            max_categories,
            image_id,
        )
        if text_indices:
            count = len(text_indices)
            indices[:count] = torch.tensor(text_indices, dtype=torch.long)
            valid[:count] = 1.0
        return indices, valid
    
    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        if self.style=="coco":
            image_info = self.coco.imgs[image_id]
            if 'file_name' in image_info:
                image_name = image_info['file_name']
            else:
                assert 'coco_url' in image_info
                coco_url = image_info['coco_url'].split('/')
                image_name = os.path.join(coco_url[-2], coco_url[-1])
        else:
            image_name=image_id
        old_image = self.read_image(image_name)
        if self.proxy_transform:
            proxy_image=self.proxy_transform(old_image)
        else:
            proxy_image = torch.empty(0)
        if old_image is None:
            next_id = random.choice(range(self.__len__()))
            return self.__getitem__(next_id)
        new_image = self.transforms[0](old_image)
        scale = get_scale(old_image, new_image)
        boxes_template = torch.zeros(self.max_anns, 4 + 1)   
        image_crops_template = torch.zeros(self.max_anns, 3, *self.crop_size)
        image_crops, boxes = self._obtain_image_crops(old_image,random.choice(self.choices))
        assert image_crops.shape[0] == boxes.shape[0]
        _, h, w = new_image.shape
        boxes[:, :4] *= scale
        boxes[:, [0, 2]] /= w
        boxes[:, [1, 3]] /= h
        boxes_template[:boxes.shape[0], :4] = boxes
        boxes_template[:boxes.shape[0], 4] = 1.0
        image_crops_template[:boxes.shape[0]] = image_crops
        if self.args.precompute_knn:
            return new_image, boxes_template, image_crops_template, proxy_image, image_id
        else:
            output = new_image, boxes_template, image_crops_template, proxy_image
            category_fields = self._sample_image_category_indices(image_id)
            if category_fields is not None:
                downsample = int(getattr(self.args, "downsample_factor", 0))
                if downsample <= 0 or h % downsample or w % downsample:
                    raise ValueError(
                        "Semantic grid requires transformed image dimensions divisible "
                        f"by --downsample-factor, got {(h, w)} and {downsample}."
                    )
                if h != w:
                    raise ValueError(
                        "Semantic grid expects the square ResizeLongest canvas used "
                        f"by this recipe, got transformed shape {(h, w)}."
                    )
                canvas_sizes = [int(h)]
                if proxy_image.numel() > 0:
                    proxy_h, proxy_w = map(int, proxy_image.shape[-2:])
                    if proxy_h != proxy_w:
                        raise ValueError(
                            "Semantic VFM proxy must use a square ResizeLongest canvas, "
                            f"got {(proxy_h, proxy_w)}."
                        )
                    canvas_sizes.append(proxy_h)
                semantic_token_valid = _longest_resize_semantic_token_mask(
                    image_hw=(old_image.height, old_image.width),
                    grid_hw=(h // downsample, w // downsample),
                    canvas_sizes=canvas_sizes,
                )
                output = output + category_fields + (semantic_token_valid,)
            return output
        

class SquareGridContextDistillDataset(Dataset):
    def __init__(
        self,
        input_filename,
        transforms,
        image_root,
        crop_size=224,
        ceph_root="",
        args=None,
    ):
        if os.path.basename(input_filename) in ['lvis_v1_train.json', 'instances_train2017.json']:
            logging.debug(f'Loading coco style data from {input_filename}.')
            self.coco = _load_compact_coco_for_distill(input_filename)
            logging.debug('Done loading data.')
            image_ids = list(self.coco.imgs.keys())
            self.style = "coco"
        elif os.path.basename(input_filename) in ['chat.json', 'mixed_data.json', 'llava_v1_5_mix624k.json']:
            with open(input_filename, 'r') as file:
                data = json.load(file)
            image_ids = [item["image"] for item in data]
            self.style = "llava"
        else:
            raise ValueError(f"Unsupported file format or style for {input_filename}.")

        self.transforms = transforms
        self.image_root = image_root
        self.args = args
        self.paired_formal_mode = _paired_full_data_protocol_enabled(args)
        train_ratio = args.train_ratio
        if train_ratio < 1.0:
            num_images = int(len(image_ids) * train_ratio)
            random.shuffle(image_ids)
            image_ids = image_ids[:num_images]
        self.image_ids = image_ids
        self.shared_epoch = None

        self.max_anns = args.max_boxes
        if not isinstance(crop_size, (tuple, list)):
            crop_size = [crop_size, crop_size]
        self.crop_size = crop_size
        patch_stride = int(getattr(args, "downsample_factor", 16))
        if (
            patch_stride <= 0
            or int(self.crop_size[0]) != int(self.crop_size[1])
            or int(self.crop_size[0]) % patch_stride != 0
        ):
            raise ValueError(
                "Square-grid crop size must be square and divisible by the "
                "visual patch stride."
            )
        self.crop_token_side = int(self.crop_size[0]) // patch_stride
        self.ctx_image_size = int(getattr(args, "ctx_image_size", 336))
        if self.ctx_image_size <= 0:
            self.ctx_image_size = int(self.crop_size[0])
        self.ctx_core_size = int(self.crop_size[0])
        if self.ctx_core_size <= 0:
            self.ctx_core_size = 224
        if self.ctx_core_size > self.ctx_image_size:
            self.ctx_core_size = self.ctx_image_size
        self.det_image_size = int(getattr(args, "det_image_size", 560))
        if self.det_image_size <= 0:
            self.det_image_size = 560
        self.square_grid_geometry = str(
            getattr(args, "square_grid_geometry", "square_crop")
        ).strip().lower()
        if self.square_grid_geometry not in {
            "square_crop", "aspect_kk_affine", "padded_square_kk",
            "independent_token_overlap",
        }:
            raise ValueError(
                "--square-grid-geometry must be square_crop, aspect_kk_affine, "
                "padded_square_kk, or independent_token_overlap."
            )
        # Independent CISC anchors decouple content-teacher crop resolution from
        # context-view resolution when using independent_token_overlap.
        self.anchor_token_side = self.crop_token_side
        if self.square_grid_geometry == "independent_token_overlap":
            self.ctx_core_size = 224
            self.anchor_token_side = 14

        mean, std = self._extract_norm_stats(self.transforms[1])
        self.anchor_transform = image_transform(
            self.ctx_core_size,
            is_train=False,
            mean=mean,
            std=std,
            resize_longest_max=True,
        )
        self.context_transform = image_transform(
            self.ctx_image_size,
            is_train=False,
            mean=mean,
            std=std,
            resize_longest_max=True,
        )
        global_mean, global_std = self._extract_norm_stats(self.transforms[0])
        if global_mean is None or global_std is None:
            global_mean, global_std = mean, std
        self.global_tensor_transform = Compose([
            _convert_to_rgb,
            ToTensor(),
            Normalize(mean=global_mean, std=global_std),
        ])

        grid_choices = getattr(args, "square_grid_choices", [2, 3, 4])
        self.square_grid_choices = [k for k in grid_choices if k > 0]
        if not self.square_grid_choices:
            self.square_grid_choices = [2, 3, 4]
        self.square_box_templates = self._init_square_box_templates(self.square_grid_choices)
        self.declip_content_choices = self._init_declip_content_choices(
            int(getattr(args, "max_split", 6))
        )
        self.declip_content_box_templates = self._init_declip_content_box_templates(
            self.declip_content_choices
        )

        self.square_crop_max_offset_ratio = float(getattr(args, "square_crop_max_offset_ratio", 0.4))
        self.square_crop_sigma_ratio = float(getattr(args, "square_crop_sigma_ratio", 0.2))

        self.ctx_views = int(getattr(args, "ctx_views", 2))
        self.ctx_max_boxes = int(getattr(args, "ctx_max_boxes", 6))
        self.ctx_canvas_ratio_min = float(getattr(args, "ctx_canvas_ratio_min", 2.0))
        self.ctx_canvas_ratio_max = float(getattr(args, "ctx_canvas_ratio_max", 3.0))
        self.ctx_blend_px = int(getattr(args, "ctx_blend_px", 6))
        raw_ctx_canvas_sizes = getattr(args, "ctx_canvas_size_choices", None)
        if raw_ctx_canvas_sizes is None:
            raw_ctx_canvas_sizes = []
        self.ctx_canvas_size_choices = []
        for v in raw_ctx_canvas_sizes:
            try:
                sv = int(v)
            except (TypeError, ValueError):
                continue
            if sv > 0:
                self.ctx_canvas_size_choices.append(max(self.ctx_core_size, sv))
        if not self.ctx_canvas_size_choices:
            self.ctx_canvas_size_choices = [self.ctx_image_size]

        raw_ctx_positions = getattr(args, "ctx_position_choices", None)
        if raw_ctx_positions is None:
            raw_ctx_positions = []
        alias_map = {
            "center": "center",
            "c": "center",
            "top_left": "top_left",
            "tl": "top_left",
            "top_right": "top_right",
            "tr": "top_right",
            "bottom_left": "bottom_left",
            "bl": "bottom_left",
            "bottom_right": "bottom_right",
            "br": "bottom_right",
        }
        self.ctx_position_choices = []
        for p in raw_ctx_positions:
            key = str(p).strip().lower()
            if key in alias_map:
                self.ctx_position_choices.append(alias_map[key])
        if not self.ctx_position_choices:
            self.ctx_position_choices = ["center"]
        self.ctx_sampling_mode = str(getattr(args, "ctx_sampling_mode", "paste")).strip().lower()
        if self.ctx_sampling_mode not in {"paste", "patch_aligned_overlap"}:
            self.ctx_sampling_mode = "paste"
        self.ctx_patch_stride = int(getattr(args, "downsample_factor", 16))
        if self.ctx_patch_stride <= 0:
            self.ctx_patch_stride = 16
        self.ctx_overlap_min_distance_patches = int(
            getattr(args, "ctx_overlap_min_distance_patches", 2)
        )
        self.ctx_overlap_topk = int(getattr(args, "ctx_overlap_topk", 8))
        self.ctx_overlap_edge_bias = float(getattr(args, "ctx_overlap_edge_bias", 0.35))
        self.ctx_overlap_iou_weight = float(getattr(args, "ctx_overlap_iou_weight", 1.0))
        self.ctx_overlap_max_iou = float(getattr(args, "ctx_overlap_max_iou", 1.0))
        self.ctx_overlap_pad_penalty = float(getattr(args, "ctx_overlap_pad_penalty", 0.5))
        self.ctx_overlap_max_pad_ratio = float(getattr(args, "ctx_overlap_max_pad_ratio", 1.0))
        default_overlap_scale = float(self.ctx_image_size) / float(max(self.ctx_core_size, 1))
        min_overlap_scale = getattr(args, "ctx_overlap_min_view_scale", None)
        max_overlap_scale = getattr(args, "ctx_overlap_max_view_scale", None)
        self.ctx_overlap_min_view_scale = (
            default_overlap_scale if min_overlap_scale is None else float(min_overlap_scale)
        )
        self.ctx_overlap_max_view_scale = (
            self.ctx_overlap_min_view_scale if max_overlap_scale is None else float(max_overlap_scale)
        )
        if self.ctx_overlap_min_view_scale < 1.0:
            self.ctx_overlap_min_view_scale = 1.0
        if self.ctx_overlap_max_view_scale < self.ctx_overlap_min_view_scale:
            self.ctx_overlap_max_view_scale = self.ctx_overlap_min_view_scale
        self.ctx_overlap_scale_sampling = str(
            getattr(args, "ctx_overlap_scale_sampling", "linspace")
        ).strip().lower()
        if self.ctx_overlap_scale_sampling not in {"linspace", "random", "stratified_random"}:
            self.ctx_overlap_scale_sampling = "linspace"
        self.sgsr_max_categories = int(getattr(args, "sgsr_max_categories", 0))
        self.text_vfm_max_categories = int(getattr(args, "text_vfm_max_categories", 0))
        self.cf_sgsr_active = False
        self.cf_synclip_union = None
        self.semantic_max_categories = max(
            self.sgsr_max_categories,
            self.text_vfm_max_categories,
        )
        self.category_id_to_text_index = {}
        self.text_vfm_excluded_category_ids = set()
        if self.style == "coco" and hasattr(self, "coco"):
            sorted_cat_ids = sorted(int(cat_id) for cat_id in self.coco.cats.keys())
            self.category_id_to_text_index = {cat_id: idx for idx, cat_id in enumerate(sorted_cat_ids)}
            sgsr_active = float(getattr(args, "loss_sgsr_weight", 0.0)) > 0.0
            legacy_text_active = float(
                getattr(args, "loss_text_vfm_diffusion_weight", 0.0)
            ) > 0.0
            if sgsr_active:
                exclude_names = getattr(args, "sgsr_exclude_category_names", [])
                raw_exclude_ids = getattr(args, "sgsr_exclude_category_ids", [])
            elif legacy_text_active:
                exclude_names = getattr(args, "text_vfm_exclude_category_names", ["person"])
                raw_exclude_ids = getattr(args, "text_vfm_exclude_category_ids", [])
            else:
                exclude_names = []
                raw_exclude_ids = []
            if isinstance(exclude_names, str):
                exclude_names = [exclude_names]
            exclude_names = {str(name).strip().lower() for name in exclude_names if str(name).strip()}
            exclude_ids = {
                int(cat_id)
                for cat_id in raw_exclude_ids
            }
            for cat_id, cat in self.coco.cats.items():
                cat_id = int(cat_id)
                cat_name = str(cat.get("name", "")).strip().lower()
                if cat_id in exclude_ids or cat_name in exclude_names:
                    self.text_vfm_excluded_category_ids.add(cat_id)

        self.ceph_root = ceph_root
        self.use_ceph = (ceph_root != "")
        self.FILE_CLIENT = None

        L = args.det_image_size // args.downsample_factor
        if args.use_vfm:
            if args.use_vfm == "dino-B-8":
                proxy_resolution = L * 8
            elif args.use_vfm in ["dinov2-L", "dinov2-B"]:
                proxy_resolution = L * 14
            elif args.use_vfm.startswith("dinov3") or args.use_vfm in ["sam-B", "sam-L", "dino-B-16"]:
                proxy_resolution = L * 16
            else:
                raise NotImplementedError(f"Proxy type '{args.use_vfm}' is not implemented.")
            self.proxy_transform = det_image_transform(
                proxy_resolution,
                is_train=False,
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            )
        else:
            self.proxy_transform = None

    def __len__(self):
        return len(self.image_ids)

    def _resolve_image_name(self, image_id):
        if self.style == "coco":
            image_info = self.coco.imgs[image_id]
            if 'file_name' in image_info:
                return image_info['file_name']
            assert 'coco_url' in image_info
            coco_url = image_info['coco_url'].split('/')
            return os.path.join(coco_url[-2], coco_url[-1])
        return image_id

    def read_image(self, image_name):
        if self.use_ceph:
            image_path = os.path.join(self.ceph_root, image_name)
            if self.FILE_CLIENT is None:
                self.FILE_CLIENT = Client()
            try:
                img_bytes = self.FILE_CLIENT.get(image_path)
                buff = io.BytesIO(img_bytes)
                image = Image.open(buff)
            except:
                print(f"Cannot load {image_path}", flush=True)
                return None
        else:
            image_path = os.path.join(self.image_root, image_name)
            try:
                image = Image.open(image_path)
            except:
                print(f"Cannot load {image_path}", flush=True)
                return None

        width, height = image.size
        if width < 10 or height < 10:
            print(f"Invalid image, size {image.size}", flush=True)
            return None
        return image

    @staticmethod
    def _init_square_box_templates(grid_choices):
        box_templates = {}
        for k in grid_choices:
            step = 1.0 / float(k)
            boxes = []
            for i in range(k):
                for j in range(k):
                    x0 = j * step
                    y0 = i * step
                    x1 = (j + 1) * step
                    y1 = (i + 1) * step
                    boxes.append([x0, y0, x1, y1])
            box_templates[k] = torch.tensor(boxes, dtype=torch.float32)
        return box_templates

    @staticmethod
    def _init_declip_content_choices(max_split):
        choices = []
        max_split = max(1, int(max_split))
        for rows in range(1, max_split + 1):
            for cols in range(
                (rows + 1) // 2,
                min(rows * 2 + 1, max_split + 1),
            ):
                choices.append((rows, cols))
        return choices

    @staticmethod
    def _init_declip_content_box_templates(choices):
        templates = {}
        for rows, cols in choices:
            boxes = []
            for row in range(rows):
                for col in range(cols):
                    boxes.append([
                        float(col) / float(cols),
                        float(row) / float(rows),
                        float(col + 1) / float(cols),
                        float(row + 1) / float(rows),
                    ])
            templates[(rows, cols)] = torch.tensor(boxes, dtype=torch.float32)
        return templates

    @staticmethod
    def _extract_norm_stats(transform):
        if hasattr(transform, "transforms"):
            for op in transform.transforms:
                if isinstance(op, Normalize):
                    mean = tuple(float(v) for v in op.mean)
                    std = tuple(float(v) for v in op.std)
                    return mean, std
        return None, None

    def _sample_square_crop(self, image: Image.Image) -> Image.Image:
        image = image.convert("RGB")
        width, height = image.size
        side = min(width, height)
        if width == height:
            return image

        if width > height:
            delta = width - side
            center = delta * 0.5
            sigma = max(1.0, self.square_crop_sigma_ratio * delta)
            max_offset = self.square_crop_max_offset_ratio * delta
            raw = random.gauss(center, sigma)
            low, high = center - max_offset, center + max_offset
            x0 = int(round(min(max(raw, low), high)))
            x0 = int(min(max(x0, 0), delta))
            y0 = 0
        else:
            delta = height - side
            center = delta * 0.5
            sigma = max(1.0, self.square_crop_sigma_ratio * delta)
            max_offset = self.square_crop_max_offset_ratio * delta
            raw = random.gauss(center, sigma)
            low, high = center - max_offset, center + max_offset
            y0 = int(round(min(max(raw, low), high)))
            y0 = int(min(max(y0, 0), delta))
            x0 = 0

        return image.crop((x0, y0, x0 + side, y0 + side))

    @staticmethod
    def _clip_box(x0, y0, x1, y1, side):
        x0c = min(max(float(x0), 0.0), float(side))
        y0c = min(max(float(y0), 0.0), float(side))
        x1c = min(max(float(x1), 0.0), float(side))
        y1c = min(max(float(y1), 0.0), float(side))
        if x1c <= x0c or y1c <= y0c:
            return None
        return [x0c, y0c, x1c, y1c]

    @staticmethod
    def _intersect_box(a, b):
        x0 = max(a[0], b[0])
        y0 = max(a[1], b[1])
        x1 = min(a[2], b[2])
        y1 = min(a[3], b[3])
        if x1 <= x0 or y1 <= y0:
            return None
        return [x0, y0, x1, y1]

    def _resize_square_for_grid(self, square_image: Image.Image) -> Image.Image:
        side = square_image.size[0]
        if side == self.det_image_size:
            return square_image
        return square_image.resize((self.det_image_size, self.det_image_size), Image.BICUBIC)

    def _resize_longest_padded_canvas(self, image: Image.Image):
        """Mirror the global right/bottom ResizeLongest geometry in PIL space."""
        image = image.convert("RGB")
        width, height = image.size
        longest = float(max(width, height))
        resized_height = round(height * self.det_image_size / longest)
        resized_width = round(width * self.det_image_size / longest)
        resized = TVF.resize(
            image,
            [resized_height, resized_width],
            interpolation=InterpolationMode.BICUBIC,
            antialias=None,
        )
        canvas = Image.new("RGB", (self.det_image_size, self.det_image_size), color=0)
        canvas.paste(resized, (0, 0))
        return canvas, resized_height, resized_width

    @staticmethod
    def _cell_token_valid_mask(box, valid_height, valid_width, token_side):
        """Patch-centre mask after mapping one square canvas cell to token_side²."""
        x0, y0, x1, y1 = [float(value) for value in box]
        xs = x0 + (torch.arange(token_side, dtype=torch.float64) + 0.5) * (
            (x1 - x0) / float(token_side)
        )
        ys = y0 + (torch.arange(token_side, dtype=torch.float64) + 0.5) * (
            (y1 - y0) / float(token_side)
        )
        return (
            (ys[:, None] < float(valid_height))
            & (xs[None, :] < float(valid_width))
        ).to(dtype=torch.float32)

    def _obtain_padded_square_grid_crops(
        self, square_image: Image.Image, grid_k: int, valid_height: int, valid_width: int
    ):
        """Select nonempty square cells and retain their exact 15x15 validity."""
        side = int(square_image.size[0])
        normed_boxes = self.square_box_templates[grid_k]
        canvas_boxes = normed_boxes * torch.tensor(
            [side, side, side, side], dtype=torch.float32
        )
        eligible = []
        for index, box in enumerate(canvas_boxes):
            token_valid = self._cell_token_valid_mask(
                box,
                valid_height=valid_height,
                valid_width=valid_width,
                token_side=self.crop_token_side,
            )
            if bool(token_valid.any().item()):
                eligible.append((index, token_valid))
        random.shuffle(eligible)
        eligible = eligible[: min(self.max_anns, len(eligible))]
        if not eligible:
            raise RuntimeError(
                "padded_square_kk found no non-padding grid cell; image geometry is invalid."
            )
        indices = [item[0] for item in eligible]
        boxes = canvas_boxes[indices]
        masks = torch.stack([item[1] for item in eligible], dim=0)
        crops = []
        for box in boxes:
            x0, y0, x1, y1 = box.tolist()
            crop = square_image.crop((x0, y0, x1, y1)).convert("RGB")
            crops.append(self.transforms[1](crop))
        return torch.stack(crops), boxes, masks

    def _obtain_grid_crops(self, square_image: Image.Image, grid_k: int):
        image_crops = []
        side = square_image.size[0]
        normed_boxes = self.square_box_templates[grid_k]
        indices = list(range(len(normed_boxes)))
        random.shuffle(indices)
        indices = indices[:min(self.max_anns, len(indices))]
        boxes = normed_boxes[indices] * torch.tensor([side, side, side, side], dtype=torch.float32)

        for box in boxes:
            x0, y0, x1, y1 = box.tolist()
            if self.args.crop_scale > 1.0:
                box_w, box_h = x1 - x0, y1 - y0
                cx, cy = (x1 + x0) * 0.5, (y1 + y0) * 0.5
                delta_factor = 0.5 * self.args.crop_scale
                x0 = max(cx - box_w * delta_factor, 0.0)
                y0 = max(cy - box_h * delta_factor, 0.0)
                x1 = min(cx + box_w * delta_factor, float(side))
                y1 = min(cy + box_h * delta_factor, float(side))
            crop = self.transforms[1](square_image.crop((x0, y0, x1, y1)))
            image_crops.append(crop)

        return torch.stack(image_crops), boxes

    def _obtain_aspect_grid_crops(self, source_image: Image.Image, grid_k: int):
        """Directly map full-aspect KxK source cells to square teacher crops."""
        source_width, source_height = source_image.size
        normed_boxes = self.square_box_templates[grid_k]
        indices = list(range(len(normed_boxes)))
        random.shuffle(indices)
        indices = indices[:min(self.max_anns, len(indices))]
        normed = normed_boxes[indices]
        scale = torch.tensor(
            [source_width, source_height, source_width, source_height],
            dtype=torch.float32,
        )
        source_boxes = normed * scale
        crops = []
        for box in source_boxes:
            x0, y0, x1, y1 = box.tolist()
            crop = source_image.crop((x0, y0, x1, y1)).convert("RGB").resize(
                (int(self.crop_size[1]), int(self.crop_size[0])), Image.BICUBIC
            )
            crops.append(self.global_tensor_transform(crop))
        return torch.stack(crops), source_boxes, normed

    @staticmethod
    def _independent_stream_rng(experiment_seed, image_id, stream):
        # This sampler must not consume the module-level RNG used by DeCLIP's
        # content grid or spatial augmentations.
        mask = (1 << 64) - 1
        seed = (
            int(experiment_seed)
            ^ ((int(image_id) * 0x9E3779B97F4A7C15) & mask)
            ^ ((int(stream) * 0xD1B54A32D192ED03) & mask)
        ) & mask
        return random.Random(seed)

    def _obtain_declip_content_crops(self, source_image: Image.Image, choice):
        """Original DeCLIP MxN cells, each independently ResizeMaxSize-padded."""
        width, height = source_image.size
        normed = self.declip_content_box_templates[choice]
        indices = list(range(int(normed.shape[0])))
        random.shuffle(indices)
        indices = indices[: min(self.max_anns, len(indices))]
        selected = normed[indices]
        scale = torch.tensor([width, height, width, height], dtype=torch.float32)
        boxes = selected * scale
        crops = []
        for box in boxes:
            x0, y0, x1, y1 = box.tolist()
            crops.append(
                self.transforms[1](
                    source_image.crop((x0, y0, x1, y1)).convert("RGB")
                )
            )
        return torch.stack(crops), boxes, selected

    @staticmethod
    def _sample_stratified_anchor_origins(width, height, side, rng, count=4):
        """Sample no-padding square anchors with 2x2 spatial stratification."""
        maximum_x = max(int(width) - int(side), 0)
        maximum_y = max(int(height) - int(side), 0)
        origins = []
        strata = ((0, 0), (1, 0), (0, 1), (1, 1))
        for sx, sy in strata[: int(count)]:
            center_x_low = float(sx) * float(width) / 2.0
            center_x_high = float(sx + 1) * float(width) / 2.0
            center_y_low = float(sy) * float(height) / 2.0
            center_y_high = float(sy + 1) * float(height) / 2.0
            low_x = max(0, int(math.ceil(center_x_low - 0.5 * side)))
            high_x = min(maximum_x, int(math.floor(center_x_high - 0.5 * side)))
            low_y = max(0, int(math.ceil(center_y_low - 0.5 * side)))
            high_y = min(maximum_y, int(math.floor(center_y_high - 0.5 * side)))
            if high_x < low_x:
                low_x, high_x = 0, maximum_x
            if high_y < low_y:
                low_y, high_y = 0, maximum_y
            origins.append((rng.randint(low_x, high_x), rng.randint(low_y, high_y)))
        return origins

    @staticmethod
    def _farthest_token_positions(anchor_tokens, view_tokens, num_views, rng):
        maximum = int(view_tokens) - int(anchor_tokens)
        if maximum < 0:
            raise ValueError("CISC view token side must be at least the anchor side.")
        candidates = [(x, y) for y in range(maximum + 1) for x in range(maximum + 1)]
        if not candidates:
            return []
        first = candidates[rng.randrange(len(candidates))]
        selected = [first]
        while len(selected) < min(int(num_views), len(candidates)):
            scored = []
            for candidate in candidates:
                if candidate in selected:
                    continue
                distance = min(
                    (candidate[0] - chosen[0]) ** 2
                    + (candidate[1] - chosen[1]) ** 2
                    for chosen in selected
                )
                scored.append((distance, rng.random(), candidate))
            scored.sort(reverse=True)
            selected.append(scored[0][2])
        return selected

    def _load_independent_donor(self, rng, source_image_id):
        for _ in range(8):
            donor_id = self.image_ids[rng.randrange(len(self.image_ids))]
            if donor_id == source_image_id and len(self.image_ids) > 1:
                continue
            donor = self.read_image(self._resolve_image_name(donor_id))
            if donor is not None:
                return donor.convert("RGB")
            if self.paired_formal_mode:
                raise RuntimeError(
                    "Paired full6 donor image read failed; random fallback is forbidden."
                )
        if self.paired_formal_mode:
            raise RuntimeError(
                "Paired full6 could not materialize the frozen donor draw."
            )
        return Image.new("RGB", (self.ctx_image_size, self.ctx_image_size), (114, 114, 114))

    @staticmethod
    def _prepare_donor_for_side(donor, side):
        donor = donor.convert("RGB")
        width, height = donor.size
        if min(width, height) >= side:
            return donor
        factor = float(side) / float(min(width, height))
        width = max(side, int(round(width * factor)))
        height = max(side, int(round(height * factor)))
        return donor.resize((width, height), Image.BICUBIC)

    @staticmethod
    def _random_square_from_donor(donor, side, rng):
        donor = donor.convert("RGB")
        width, height = donor.size
        if min(width, height) < side:
            raise ValueError("Independent CISC donor was not prepared for the view side.")
        x0 = 0 if width == side else rng.randint(0, width - side)
        y0 = 0 if height == side else rng.randint(0, height - side)
        return donor.crop((x0, y0, x0 + side, y0 + side))

    def _render_token_native_context(
        self,
        source_image,
        donor,
        anchor_origin,
        source_quantum,
        token_position,
        rng,
    ):
        anchor_tokens = int(self.anchor_token_side)
        view_tokens = int(self.ctx_image_size // self.ctx_patch_stride)
        source_side = int(view_tokens * source_quantum)
        anchor_x, anchor_y = map(int, anchor_origin)
        pos_x, pos_y = map(int, token_position)
        crop_x0 = anchor_x - pos_x * int(source_quantum)
        crop_y0 = anchor_y - pos_y * int(source_quantum)
        crop_x1 = crop_x0 + source_side
        crop_y1 = crop_y0 + source_side

        # Compose at the original-image integer scale, then resize exactly once.
        canvas = self._random_square_from_donor(donor, source_side, rng)
        width, height = source_image.size
        if min(width, height) < self.anchor_token_side:
            raise ValueError("Source image is too small for a no-padding 14-token anchor.")
        inside_x0 = max(crop_x0, 0)
        inside_y0 = max(crop_y0, 0)
        inside_x1 = min(crop_x1, width)
        inside_y1 = min(crop_y1, height)
        if inside_x1 > inside_x0 and inside_y1 > inside_y0:
            visible = source_image.crop(
                (inside_x0, inside_y0, inside_x1, inside_y1)
            ).convert("RGB")
            canvas.paste(visible, (inside_x0 - crop_x0, inside_y0 - crop_y0))
        view = canvas.resize(
            (self.ctx_image_size, self.ctx_image_size), Image.BICUBIC
        )
        # Store integer token coordinates directly.  The loss extractor treats
        # boxes with coordinates >1 as token-native and performs no float
        # normalization round-trip or ROIAlign fallback.
        norm_box = torch.tensor(
            [pos_x, pos_y, pos_x + anchor_tokens, pos_y + anchor_tokens],
            dtype=torch.float32,
        )
        return view, norm_box

    def _sample_independent_token_context(
        self,
        source_image,
        image_id,
        sample_epoch=0,
        draw_nonce=0,
    ):
        if self.ctx_patch_stride != 16:
            raise ValueError("Independent token overlap is frozen to ViT-B/16.")
        if self.ctx_core_size != 224 or self.ctx_image_size != 336:
            raise ValueError(
                "Independent token overlap requires 224 anchor and 336 context."
            )
        if self.ctx_max_boxes != 4 or self.ctx_views not in {4, 6}:
            raise ValueError(
                "Independent token overlap requires A4 with an audited V4 or V6."
            )
        width, height = source_image.size
        rng = self._independent_stream_rng(
            getattr(self.args, "seed", 0),
            image_id,
            stream=(
                31
                + 1_000_003 * int(sample_epoch)
                + 1_000_000_007 * int(draw_nonce)
            ),
        )
        grid_scale = self.square_grid_choices[rng.randrange(len(self.square_grid_choices))]
        source_quantum = max(
            1,
            min(width, height) // (int(grid_scale) * self.anchor_token_side),
        )
        anchor_side = int(self.anchor_token_side * source_quantum)
        origins = self._sample_stratified_anchor_origins(
            width, height, anchor_side, rng, count=self.ctx_max_boxes
        )
        donor = self._load_independent_donor(rng, source_image_id=image_id)
        donor = self._prepare_donor_for_side(
            donor,
            (self.ctx_image_size // self.ctx_patch_stride) * source_quantum,
        )

        anchor_crops = torch.zeros(
            self.ctx_max_boxes, 3, self.ctx_core_size, self.ctx_core_size,
            dtype=torch.float32,
        )
        context_views = torch.zeros(
            self.ctx_max_boxes, self.ctx_views, 3,
            self.ctx_image_size, self.ctx_image_size, dtype=torch.float32,
        )
        context_core_boxes = torch.zeros(
            self.ctx_max_boxes, self.ctx_views, 4, dtype=torch.float32
        )
        context_box_indices = torch.arange(self.ctx_max_boxes, dtype=torch.long)
        context_valid = torch.ones(self.ctx_max_boxes, dtype=torch.float32)
        anchor_token_valid = torch.ones(
            self.ctx_max_boxes, self.anchor_token_side, self.anchor_token_side,
            dtype=torch.float32,
        )
        for anchor_index, origin in enumerate(origins):
            x0, y0 = origin
            anchor = source_image.crop(
                (x0, y0, x0 + anchor_side, y0 + anchor_side)
            ).convert("RGB")
            anchor_crops[anchor_index] = self.anchor_transform(anchor)
            positions = self._farthest_token_positions(
                self.anchor_token_side,
                self.ctx_image_size // self.ctx_patch_stride,
                self.ctx_views,
                rng,
            )
            for view_index, position in enumerate(positions):
                view, box = self._render_token_native_context(
                    source_image=source_image,
                    donor=donor,
                    anchor_origin=origin,
                    source_quantum=source_quantum,
                    token_position=position,
                    rng=rng,
                )
                context_views[anchor_index, view_index] = self.context_transform(view)
                context_core_boxes[anchor_index, view_index] = box
        return (
            anchor_crops,
            context_views,
            context_core_boxes,
            context_box_indices,
            context_valid,
            anchor_token_valid,
        )

    def _aspect_anchor_positions(self):
        """Patch-aligned square core placements used by the audited aspect arm."""
        anchor = int(
            round(
                (float(self.ctx_image_size) / self.ctx_overlap_min_view_scale)
                / self.ctx_patch_stride
            )
        ) * self.ctx_patch_stride
        anchor = max(self.ctx_patch_stride, min(self.ctx_image_size, anchor))
        maximum = self.ctx_image_size - anchor
        xs = list(range(0, maximum + 1, self.ctx_patch_stride)) or [0]
        ys = list(range(0, maximum + 1, self.ctx_patch_stride)) or [0]
        candidates = [(x, y) for y in ys for x in xs]
        selected = []
        for _ in range(self.ctx_views):
            scored = []
            for x, y in candidates:
                cx, cy = x + 0.5 * anchor, y + 0.5 * anchor
                if selected:
                    distance = min(
                        ((cx - (px + 0.5 * anchor)) ** 2
                         + (cy - (py + 0.5 * anchor)) ** 2) ** 0.5
                        for px, py in selected
                    )
                else:
                    distance = (
                        (cx - 0.5 * self.ctx_image_size) ** 2
                        + (cy - 0.5 * self.ctx_image_size) ** 2
                    ) ** 0.5
                edge = (
                    abs(cx - 0.5 * self.ctx_image_size)
                    + abs(cy - 0.5 * self.ctx_image_size)
                )
                scored.append((distance + self.ctx_overlap_edge_bias * edge,
                               random.random(), x, y))
            scored.sort(reverse=True)
            _, _, x, y = random.choice(
                scored[:min(self.ctx_overlap_topk, len(scored))]
            )
            selected.append((x, y))
        return [(x, y, anchor) for x, y in selected]

    def _render_aspect_affine_context(self, source_image, crop_box):
        """Map one rectangular source window to a square donor-backed canvas."""
        donor = self._sample_donor_canvas(self.ctx_image_size).convert("RGB")
        x0, y0, x1, y1 = [float(v) for v in crop_box]
        crop_w, crop_h = x1 - x0, y1 - y0
        if min(crop_w, crop_h) <= 0:
            return donor
        source_w, source_h = source_image.size
        ix0, iy0 = max(x0, 0.0), max(y0, 0.0)
        ix1, iy1 = min(x1, float(source_w)), min(y1, float(source_h))
        if ix1 <= ix0 or iy1 <= iy0:
            return donor
        visible = source_image.crop((ix0, iy0, ix1, iy1)).convert("RGB")
        dx0 = max(0, min(self.ctx_image_size, int(round(
            (ix0 - x0) / crop_w * self.ctx_image_size
        ))))
        dy0 = max(0, min(self.ctx_image_size, int(round(
            (iy0 - y0) / crop_h * self.ctx_image_size
        ))))
        dx1 = max(dx0 + 1, min(self.ctx_image_size, int(round(
            (ix1 - x0) / crop_w * self.ctx_image_size
        ))))
        dy1 = max(dy0 + 1, min(self.ctx_image_size, int(round(
            (iy1 - y0) / crop_h * self.ctx_image_size
        ))))
        visible = visible.resize((dx1 - dx0, dy1 - dy0), Image.BICUBIC)
        donor.paste(visible, (dx0, dy0))
        return donor

    def _populate_aspect_context_tensors(self, source_image, source_boxes, num_boxes):
        capacity = min(self.ctx_max_boxes, self.max_anns)
        views = torch.zeros(
            capacity, self.ctx_views, 3, self.ctx_image_size,
            self.ctx_image_size, dtype=torch.float32
        )
        core_boxes = torch.zeros(
            capacity, self.ctx_views, 4, dtype=torch.float32
        )
        indices = torch.full((capacity,), -1, dtype=torch.long)
        valid = torch.zeros(capacity, dtype=torch.float32)
        candidates = list(range(num_boxes))
        random.shuffle(candidates)
        for out_index, box_index in enumerate(candidates[:capacity]):
            x0, y0, x1, y1 = [float(v) for v in source_boxes[box_index]]
            core_w, core_h = x1 - x0, y1 - y0
            if min(core_w, core_h) <= 0:
                continue
            indices[out_index] = int(box_index)
            valid[out_index] = 1.0
            placements = self._aspect_anchor_positions()
            for view_index, (anchor_x, anchor_y, anchor_size) in enumerate(placements):
                source_per_x = core_w / float(anchor_size)
                source_per_y = core_h / float(anchor_size)
                crop_x0 = x0 - anchor_x * source_per_x
                crop_y0 = y0 - anchor_y * source_per_y
                crop_box = (
                    crop_x0,
                    crop_y0,
                    crop_x0 + self.ctx_image_size * source_per_x,
                    crop_y0 + self.ctx_image_size * source_per_y,
                )
                view = self._render_aspect_affine_context(source_image, crop_box)
                views[out_index, view_index] = self.context_transform(view)
                core_boxes[out_index, view_index] = torch.tensor(
                    [
                        anchor_x / self.ctx_image_size,
                        anchor_y / self.ctx_image_size,
                        (anchor_x + anchor_size) / self.ctx_image_size,
                        (anchor_y + anchor_size) / self.ctx_image_size,
                    ],
                    dtype=torch.float32,
                )
        return views, core_boxes, indices, valid

    def _sample_donor_canvas(self, canvas_size: int):
        for _ in range(8):
            donor_id = random.choice(self.image_ids)
            donor_name = self._resolve_image_name(donor_id)
            donor = self.read_image(donor_name)
            if donor is None:
                continue
            donor = donor.convert("RGB")
            w, h = donor.size
            min_side = min(w, h)
            if min_side < canvas_size:
                scale = float(canvas_size) / float(min_side)
                new_w = max(canvas_size, int(round(w * scale)))
                new_h = max(canvas_size, int(round(h * scale)))
                donor = donor.resize((new_w, new_h), Image.BICUBIC)
                w, h = donor.size
            if w == canvas_size and h == canvas_size:
                return donor
            x0 = 0 if w == canvas_size else random.randint(0, w - canvas_size)
            y0 = 0 if h == canvas_size else random.randint(0, h - canvas_size)
            return donor.crop((x0, y0, x0 + canvas_size, y0 + canvas_size))
        return Image.new("RGB", (canvas_size, canvas_size), color=(114, 114, 114))

    @staticmethod
    def _blend_alpha(core_size: int, blend_px: int):
        if blend_px <= 0:
            return np.ones((core_size, core_size), dtype=np.float32)
        coords = np.arange(core_size, dtype=np.float32)
        yy, xx = np.meshgrid(coords, coords, indexing='ij')
        dist = np.minimum(
            np.minimum(xx, float(core_size - 1) - xx),
            np.minimum(yy, float(core_size - 1) - yy)
        )
        return np.clip(dist / float(blend_px), 0.0, 1.0)

    @staticmethod
    def _sample_context_anchor(canvas_size: int, core_size: int, position: str):
        if canvas_size <= core_size:
            return 0, 0
        if position == "top_left":
            return 0, 0
        if position == "top_right":
            return canvas_size - core_size, 0
        if position == "bottom_left":
            return 0, canvas_size - core_size
        if position == "bottom_right":
            return canvas_size - core_size, canvas_size - core_size
        # default: center
        return (canvas_size - core_size) // 2, (canvas_size - core_size) // 2

    def _paste_core(self, canvas: Image.Image, core: Image.Image):
        canvas_np = np.asarray(canvas, dtype=np.float32)
        core_np = np.asarray(core, dtype=np.float32)
        c = canvas_np.shape[0]
        s = core_np.shape[0]
        if c <= s:
            return core, [0.0, 0.0, 1.0, 1.0]

        anchor = random.choice(self.ctx_position_choices)
        x0, y0 = self._sample_context_anchor(c, s, anchor)
        roi = canvas_np[y0:y0 + s, x0:x0 + s]
        alpha = self._blend_alpha(s, self.ctx_blend_px)[..., None]
        roi = core_np * alpha + roi * (1.0 - alpha)
        canvas_np[y0:y0 + s, x0:x0 + s] = roi
        pasted = Image.fromarray(canvas_np.clip(0, 255).astype(np.uint8))
        norm_box = [x0 / c, y0 / c, (x0 + s) / c, (y0 + s) / c]
        return pasted, norm_box

    def _make_context_view(self, core_patch: Image.Image):
        core_patch = core_patch.convert("RGB")
        if core_patch.size[0] != self.ctx_core_size or core_patch.size[1] != self.ctx_core_size:
            core_patch = core_patch.resize((self.ctx_core_size, self.ctx_core_size), Image.BICUBIC)
        canvas_size = random.choice(self.ctx_canvas_size_choices)
        donor_canvas = self._sample_donor_canvas(canvas_size)
        return self._paste_core(donor_canvas, core_patch)

    def _overlap_view_scales(self):
        num_views = max(1, int(self.ctx_views))
        min_scale = float(self.ctx_overlap_min_view_scale)
        max_scale = float(self.ctx_overlap_max_view_scale)
        if num_views == 1 or abs(max_scale - min_scale) < 1e-6:
            return [0.5 * (min_scale + max_scale)] * num_views
        if self.ctx_overlap_scale_sampling == "stratified_random":
            step = (max_scale - min_scale) / float(num_views)
            scales = []
            for i in range(num_views):
                low = min_scale + step * float(i)
                high = min_scale + step * float(i + 1)
                scales.append(random.uniform(low, high))
            return scales
        if self.ctx_overlap_scale_sampling == "random":
            return sorted(random.uniform(min_scale, max_scale) for _ in range(num_views))
        step = (max_scale - min_scale) / float(num_views - 1)
        return [min_scale + step * float(i) for i in range(num_views)]

    def _quantize_overlap_anchor_size(self, target_scale: float):
        max_units = max(1, self.ctx_image_size // max(1, self.ctx_patch_stride))
        raw_anchor_size = float(self.ctx_image_size) / max(float(target_scale), 1e-6)
        units = int(round(raw_anchor_size / float(self.ctx_patch_stride)))
        units = max(1, min(units, max_units))
        anchor_size = int(units * self.ctx_patch_stride)
        return float(self.ctx_image_size) / float(anchor_size), anchor_size

    def _legal_overlap_anchor_positions(self, anchor_size):
        max_offset = self.ctx_image_size - int(anchor_size)
        if max_offset < 0:
            return [(0, 0)]
        xs = list(range(0, max_offset + 1, self.ctx_patch_stride))
        ys = list(range(0, max_offset + 1, self.ctx_patch_stride))
        positions = [(x, y) for y in ys for x in xs]
        if not positions:
            positions = [(0, 0)]
        return positions

    @staticmethod
    def _pairwise_pos_distance(a, b):
        dx = float(a[0] - b[0])
        dy = float(a[1] - b[1])
        return (dx * dx + dy * dy) ** 0.5

    @staticmethod
    def _box_iou(a, b):
        ax0, ay0, ax1, ay1 = [float(v) for v in a]
        bx0, by0, bx1, by1 = [float(v) for v in b]
        ix0 = max(ax0, bx0)
        iy0 = max(ay0, by0)
        ix1 = min(ax1, bx1)
        iy1 = min(ay1, by1)
        inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        area_a = max(0.0, ax1 - ax0) * max(0.0, ay1 - ay0)
        area_b = max(0.0, bx1 - bx0) * max(0.0, by1 - by0)
        union = area_a + area_b - inter
        if union <= 1e-6:
            return 0.0
        return inter / union

    @staticmethod
    def _pad_ratio_for_box(box, side):
        x0, y0, x1, y1 = [float(v) for v in box]
        area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
        if area <= 1e-6:
            return 1.0
        ix0 = max(x0, 0.0)
        iy0 = max(y0, 0.0)
        ix1 = min(x1, float(side))
        iy1 = min(y1, float(side))
        visible = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
        return max(0.0, min(1.0, 1.0 - visible / area))

    @staticmethod
    def _position_edge_score(position, max_offset):
        center = 0.5 * float(max_offset)
        return abs(float(position[0]) - center) + abs(float(position[1]) - center)

    def _sample_one_overlap_anchor_position(
        self,
        anchor_size,
        selected,
        core_x0,
        core_y0,
        crop_side,
        source_per_ctx_px,
        source_side,
    ):
        positions = self._legal_overlap_anchor_positions(anchor_size)
        if not positions:
            return (0, 0)

        max_offset = max(self.ctx_image_size - int(anchor_size), 0)
        topk = max(1, min(self.ctx_overlap_topk, len(positions)))
        min_dist = max(0, self.ctx_overlap_min_distance_patches) * self.ctx_patch_stride

        max_iou = max(0.0, min(1.0, float(self.ctx_overlap_max_iou)))
        max_pad = max(0.0, min(1.0, float(self.ctx_overlap_max_pad_ratio)))
        edge_den = max(float(max_offset), 1.0)
        center_den = max(float(self.ctx_image_size), 1.0)

        scored = []
        for pos in positions:
            x0 = float(pos[0])
            y0 = float(pos[1])
            roi_box = (x0, y0, x0 + float(anchor_size), y0 + float(anchor_size))
            center = (x0 + 0.5 * float(anchor_size), y0 + 0.5 * float(anchor_size))
            source_x0 = float(core_x0) - x0 * float(source_per_ctx_px)
            source_y0 = float(core_y0) - y0 * float(source_per_ctx_px)
            source_box = (source_x0, source_y0, source_x0 + float(crop_side), source_y0 + float(crop_side))
            pad_ratio = self._pad_ratio_for_box(source_box, source_side)

            if selected:
                pairwise = [self._pairwise_pos_distance(center, item["center"]) for item in selected]
                min_pair = min(pairwise)
                max_pair_iou = max(self._box_iou(roi_box, item["box"]) for item in selected)
            else:
                min_pair = 0.0
                max_pair_iou = 0.0

            center_score = min_pair / center_den
            edge_score = self._position_edge_score(pos, max_offset) / edge_den
            score = (
                center_score
                - float(self.ctx_overlap_iou_weight) * max_pair_iou
                + float(self.ctx_overlap_edge_bias) * edge_score
                - float(self.ctx_overlap_pad_penalty) * pad_ratio
            )
            scored.append((score, min_pair, max_pair_iou, pad_ratio, pos))

        feasible = [
            item
            for item in scored
            if (not selected or item[1] >= min_dist) and item[2] <= max_iou and item[3] <= max_pad
        ]
        active = feasible if feasible else scored
        active.sort(key=lambda item: (item[0], random.random()), reverse=True)
        return random.choice(active[: min(topk, len(active))])[4]

    def _sample_overlap_anchor_positions(self, core_x0, core_y0, core_side, source_side):
        selected = []
        samples = []
        for target_scale in self._overlap_view_scales():
            view_scale, anchor_size = self._quantize_overlap_anchor_size(target_scale)
            source_per_ctx_px = float(core_side) * float(view_scale) / float(self.ctx_image_size)
            crop_side = float(core_side) * float(view_scale)
            pos = self._sample_one_overlap_anchor_position(
                anchor_size=anchor_size,
                selected=selected,
                core_x0=core_x0,
                core_y0=core_y0,
                crop_side=crop_side,
                source_per_ctx_px=source_per_ctx_px,
                source_side=source_side,
            )
            x0 = float(pos[0])
            y0 = float(pos[1])
            selected.append({
                "box": (x0, y0, x0 + float(anchor_size), y0 + float(anchor_size)),
                "center": (x0 + 0.5 * float(anchor_size), y0 + 0.5 * float(anchor_size)),
            })
            samples.append((pos[0], pos[1], anchor_size, view_scale))
        return samples[: self.ctx_views]

    def _render_overlap_context_view(self, square_image: Image.Image, crop_box):
        crop_x0, crop_y0, crop_x1, crop_y1 = [float(v) for v in crop_box]
        crop_side = max(crop_x1 - crop_x0, 1e-6)
        side = float(square_image.size[0])
        inside_x0 = max(crop_x0, 0.0)
        inside_y0 = max(crop_y0, 0.0)
        inside_x1 = min(crop_x1, side)
        inside_y1 = min(crop_y1, side)

        if inside_x0 <= crop_x0 and inside_y0 <= crop_y0 and inside_x1 >= crop_x1 and inside_y1 >= crop_y1:
            return square_image.crop((crop_x0, crop_y0, crop_x1, crop_y1)).resize(
                (self.ctx_image_size, self.ctx_image_size),
                Image.BICUBIC,
            )

        canvas = self._sample_donor_canvas(self.ctx_image_size)
        if inside_x1 <= inside_x0 or inside_y1 <= inside_y0:
            return canvas

        visible = square_image.crop((inside_x0, inside_y0, inside_x1, inside_y1))
        dst_x0 = int(round((inside_x0 - crop_x0) / crop_side * self.ctx_image_size))
        dst_y0 = int(round((inside_y0 - crop_y0) / crop_side * self.ctx_image_size))
        dst_x1 = int(round((inside_x1 - crop_x0) / crop_side * self.ctx_image_size))
        dst_y1 = int(round((inside_y1 - crop_y0) / crop_side * self.ctx_image_size))
        dst_x0 = max(0, min(dst_x0, self.ctx_image_size))
        dst_y0 = max(0, min(dst_y0, self.ctx_image_size))
        dst_x1 = max(dst_x0 + 1, min(dst_x1, self.ctx_image_size))
        dst_y1 = max(dst_y0 + 1, min(dst_y1, self.ctx_image_size))
        visible = visible.resize((dst_x1 - dst_x0, dst_y1 - dst_y0), Image.BICUBIC)
        canvas.paste(visible, (dst_x0, dst_y0))
        return canvas

    def _make_overlap_context_views(self, square_image: Image.Image, core_box):
        x0, y0, x1, y1 = [float(v) for v in core_box]
        core_side = max(x1 - x0, y1 - y0)
        if core_side < 2.0:
            return []

        samples = self._sample_overlap_anchor_positions(
            core_x0=x0,
            core_y0=y0,
            core_side=core_side,
            source_side=square_image.size[0],
        )
        outputs = []
        for pos_x, pos_y, anchor_size, view_scale in samples:
            source_per_ctx_px = core_side * float(view_scale) / float(self.ctx_image_size)
            crop_side = core_side * float(view_scale)
            crop_x0 = x0 - float(pos_x) * source_per_ctx_px
            crop_y0 = y0 - float(pos_y) * source_per_ctx_px
            crop_box = (crop_x0, crop_y0, crop_x0 + crop_side, crop_y0 + crop_side)
            view = self._render_overlap_context_view(square_image, crop_box)
            norm_box = [
                float(pos_x) / float(self.ctx_image_size),
                float(pos_y) / float(self.ctx_image_size),
                float(pos_x + anchor_size) / float(self.ctx_image_size),
                float(pos_y + anchor_size) / float(self.ctx_image_size),
            ]
            outputs.append((view, norm_box))
        return outputs

    def _populate_context_tensors(self, square_image: Image.Image, selected_boxes, num_boxes):
        ctx_capacity = min(self.ctx_max_boxes, self.max_anns)
        context_views = torch.zeros(
            ctx_capacity, self.ctx_views, 3, self.ctx_image_size, self.ctx_image_size, dtype=torch.float32
        )
        context_core_boxes = torch.zeros(ctx_capacity, self.ctx_views, 4, dtype=torch.float32)
        context_box_indices = torch.full((ctx_capacity,), -1, dtype=torch.long)
        context_valid = torch.zeros(ctx_capacity, dtype=torch.float32)

        if num_boxes <= 0 or ctx_capacity <= 0:
            return context_views, context_core_boxes, context_box_indices, context_valid

        candidate_indices = list(range(num_boxes))
        random.shuffle(candidate_indices)
        candidate_indices = candidate_indices[:ctx_capacity]

        side = float(square_image.size[0])
        for out_idx, box_idx in enumerate(candidate_indices):
            box_tensor = selected_boxes[box_idx]
            if isinstance(box_tensor, torch.Tensor):
                box_vals = box_tensor.tolist()
            else:
                box_vals = list(box_tensor)
            box = self._clip_box(box_vals[0], box_vals[1], box_vals[2], box_vals[3], side)
            if box is None:
                continue

            if self.ctx_sampling_mode == "patch_aligned_overlap":
                views = self._make_overlap_context_views(square_image, box)
            else:
                core_patch = square_image.crop((box[0], box[1], box[2], box[3])).convert("RGB")
                core_w, core_h = core_patch.size
                core_side = min(core_w, core_h)
                if core_side < 8:
                    continue
                if core_w != core_h:
                    core_patch = core_patch.crop((0, 0, core_side, core_side))
                views = [self._make_context_view(core_patch) for _ in range(self.ctx_views)]

            if not views:
                continue
            context_box_indices[out_idx] = int(box_idx)
            context_valid[out_idx] = 1.0
            for view_idx, (view_image, norm_box) in enumerate(views[: self.ctx_views]):
                context_views[out_idx, view_idx] = self.context_transform(view_image)
                context_core_boxes[out_idx, view_idx] = torch.tensor(norm_box, dtype=torch.float32)

        return context_views, context_core_boxes, context_box_indices, context_valid

    def _sample_image_category_indices(self, image_id):
        max_categories = int(getattr(self, "semantic_max_categories", 0))
        if max_categories <= 0:
            return None

        if self.cf_sgsr_active:
            if self.style != "coco" or not hasattr(self, "coco"):
                raise ValueError("CISC+CF-SGSR requires the COCO square-grid image index.")
            filename = self._resolve_image_name(image_id)
            return cf_synclip_union_category_fields(
                self.cf_synclip_union,
                filename=filename,
                image_id=int(image_id),
                experiment_seed=int(getattr(self.args, "seed", 0)),
                max_categories=max_categories,
            )

        category_indices = torch.zeros(max_categories, dtype=torch.long)
        category_valid = torch.zeros(max_categories, dtype=torch.float32)
        if str(getattr(self.args, "sgsr_vocab_mode", "gt_coco")).strip().lower() == "open_lexicon":
            return category_indices, category_valid
        if self.style != "coco" or not hasattr(self, "coco"):
            return category_indices, category_valid

        ann_categories = sorted({
            int(ann.get("category_id", -1))
            for ann in self.coco.imgToAnns.get(image_id, [])
            if int(ann.get("category_id", -1)) in self.category_id_to_text_index
            and int(ann.get("category_id", -1)) not in self.text_vfm_excluded_category_ids
        })
        text_indices = [self.category_id_to_text_index[cat_id] for cat_id in ann_categories]
        text_indices = _sample_semantic_categories(
            text_indices,
            max_categories,
            image_id,
        )

        if text_indices:
            n = len(text_indices)
            category_indices[:n] = torch.tensor(text_indices, dtype=torch.long)
            category_valid[:n] = 1.0
        return category_indices, category_valid

    def __getitem__(self, idx):
        # The formal loader supplies (dataset_index, epoch, global draw nonce).
        # Keeping the draw identity in the sampler, rather than a worker-local
        # counter, makes prefetch/worker scheduling irrelevant while ensuring
        # that repeated visits to one image within an epoch receive fresh CISC
        # anchors, view locations, scales, and donor regions.
        sample_epoch = (
            int(self.shared_epoch.get_value())
            if self.shared_epoch is not None else 0
        )
        draw_nonce = 0
        if isinstance(idx, (tuple, list)):
            if len(idx) != 3:
                raise ValueError(
                    "CISC draw-aware sampler indices must be (index, epoch, nonce)."
                )
            idx, sample_epoch, draw_nonce = map(int, idx)
        image_id = self.image_ids[idx]
        image_name = self._resolve_image_name(image_id)
        old_image = self.read_image(image_name)
        if old_image is None:
            if self.paired_formal_mode:
                raise RuntimeError(
                    "Paired full6 source image read failed; replacement sampling is forbidden."
                )
            next_id = random.choice(range(self.__len__()))
            return self.__getitem__((next_id, sample_epoch, draw_nonce))

        old_image = old_image.convert("RGB")
        aspect_geometry = self.square_grid_geometry == "aspect_kk_affine"
        padded_square_geometry = self.square_grid_geometry == "padded_square_kk"
        independent_geometry = (
            self.square_grid_geometry == "independent_token_overlap"
        )
        if aspect_geometry or independent_geometry:
            # The global student/DINO graph retains all source content with
            # ResizeLongest padding.  Local CISC geometry is constructed below
            # without changing this global path.
            source_width, source_height = old_image.size
            square_image = None
            proxy_image = (
                self.proxy_transform(old_image)
                if self.proxy_transform else torch.empty(0)
            )
            new_image = self.transforms[0](old_image)
        elif padded_square_geometry:
            source_width, source_height = old_image.size
            square_image, resized_height, resized_width = (
                self._resize_longest_padded_canvas(old_image)
            )
            proxy_image = (
                self.proxy_transform(old_image)
                if self.proxy_transform else torch.empty(0)
            )
            # Keep the global EVA path byte-for-byte on the established
            # ResizeLongest transform; square_image is only the CISC crop canvas.
            new_image = self.transforms[0](old_image)
        else:
            square_image = self._sample_square_crop(old_image)
            square_image = self._resize_square_for_grid(square_image)
            proxy_image = (
                self.proxy_transform(square_image)
                if self.proxy_transform else torch.empty(0)
            )
            new_image = self.global_tensor_transform(square_image)
        _, h, w = new_image.shape

        boxes_template = torch.zeros(self.max_anns, 5, dtype=torch.float32)
        image_crops_template = torch.zeros(self.max_anns, 3, *self.crop_size, dtype=torch.float32)
        crop_token_valid_template = torch.zeros(
            self.max_anns,
            self.crop_token_side,
            self.crop_token_side,
            dtype=torch.float32,
        )

        if independent_geometry:
            image_crops, source_boxes, boxes = self._obtain_declip_content_crops(
                old_image, random.choice(self.declip_content_choices)
            )
            boxes_square = source_boxes.clone()
            crop_token_valid = torch.ones(
                image_crops.shape[0],
                self.crop_token_side,
                self.crop_token_side,
                dtype=torch.float32,
            )
        elif aspect_geometry:
            grid_k = random.choice(self.square_grid_choices)
            image_crops, source_boxes, boxes = self._obtain_aspect_grid_crops(
                old_image, grid_k
            )
            boxes_square = source_boxes.clone()
            crop_token_valid = torch.ones(
                image_crops.shape[0],
                self.crop_token_side,
                self.crop_token_side,
                dtype=torch.float32,
            )
        elif padded_square_geometry:
            grid_k = random.choice(self.square_grid_choices)
            image_crops, boxes, crop_token_valid = (
                self._obtain_padded_square_grid_crops(
                    square_image,
                    grid_k,
                    valid_height=resized_height,
                    valid_width=resized_width,
                )
            )
            boxes_square = boxes.clone()
        else:
            grid_k = random.choice(self.square_grid_choices)
            image_crops, boxes = self._obtain_grid_crops(square_image, grid_k)
            boxes_square = boxes.clone()
            crop_token_valid = torch.ones(
                image_crops.shape[0],
                self.crop_token_side,
                self.crop_token_side,
                dtype=torch.float32,
            )
        num_boxes = boxes.shape[0]

        if aspect_geometry or independent_geometry:
            longest = float(max(source_width, source_height))
            resized_width = round(source_width * self.det_image_size / longest)
            resized_height = round(source_height * self.det_image_size / longest)
            boxes[:, [0, 2]] *= float(resized_width) / float(self.det_image_size)
            boxes[:, [1, 3]] *= float(resized_height) / float(self.det_image_size)
        else:
            boxes[:, [0, 2]] /= w
            boxes[:, [1, 3]] /= h
        boxes_template[:num_boxes, :4] = boxes
        boxes_template[:num_boxes, 4] = 1.0
        image_crops_template[:num_boxes] = image_crops
        crop_token_valid_template[:num_boxes] = crop_token_valid
        anchor_crops = None
        anchor_token_valid = None
        if independent_geometry:
            (
                anchor_crops,
                context_views,
                context_core_boxes,
                context_box_indices,
                context_valid,
                anchor_token_valid,
            ) = self._sample_independent_token_context(
                old_image,
                image_id,
                sample_epoch=sample_epoch,
                draw_nonce=draw_nonce,
            )
        elif aspect_geometry:
            context_views, context_core_boxes, context_box_indices, context_valid = (
                self._populate_aspect_context_tensors(
                    old_image, boxes_square[:num_boxes], num_boxes
                )
            )
        else:
            context_views, context_core_boxes, context_box_indices, context_valid = self._populate_context_tensors(
                square_image=square_image,
                selected_boxes=boxes_square[:num_boxes],
                num_boxes=num_boxes,
            )

        output = (
            new_image,
            boxes_template,
            image_crops_template,
            proxy_image,
            context_views,
            context_core_boxes,
            context_box_indices,
            context_valid,
        )
        category_fields = self._sample_image_category_indices(image_id)
        if category_fields is not None:
            output = output + category_fields
        if aspect_geometry or independent_geometry:
            grid_side = self.det_image_size // int(self.args.downsample_factor)
            proxy_canvas = (
                int(self.det_image_size // self.args.downsample_factor) * 14
                if str(getattr(self.args, "use_vfm", "")) == "dinov2-B"
                else self.det_image_size
            )
            semantic_token_valid = _longest_resize_semantic_token_mask(
                image_hw=(source_height, source_width),
                grid_hw=(grid_side, grid_side),
                canvas_sizes=(self.det_image_size, proxy_canvas),
            )
            output = output + (semantic_token_valid,)
        elif padded_square_geometry:
            grid_side = self.det_image_size // int(self.args.downsample_factor)
            proxy_canvas = (
                int(self.det_image_size // self.args.downsample_factor) * 14
                if str(getattr(self.args, "use_vfm", "")) == "dinov2-B"
                else self.det_image_size
            )
            semantic_token_valid = _longest_resize_semantic_token_mask(
                image_hw=(source_height, source_width),
                grid_hw=(grid_side, grid_side),
                canvas_sizes=(self.det_image_size, proxy_canvas),
            )
            output = output + (semantic_token_valid, crop_token_valid_template)
        if independent_geometry:
            output = output + (
                crop_token_valid_template,
                anchor_crops,
                anchor_token_valid,
            )
        return output


def _load_compact_proposals_by_image_id(proposal_filename: str):
    """Load pre-indexed per-image proposals from fast compact pickle or raw JSON."""
    import pickle
    from collections import defaultdict

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    cache_name = f"compact_proposals_{os.path.basename(proposal_filename)}.pkl"
    cache_path = os.path.join(repo_root, "metadata", cache_name)
    if os.path.isfile(cache_path):
        logging.info(f"Loading compact proposals cache from {cache_path}.")
        with open(cache_path, "rb") as f:
            payload = pickle.load(f)
        return payload["imgToAnns"]

    if not os.path.isfile(proposal_filename):
        raise FileNotFoundError(f"Proposal file not found: {proposal_filename}")

    logging.info(f"Loading raw proposals JSON from {proposal_filename}.")
    with open(proposal_filename, "r", encoding="utf-8") as f:
        prop_data = json.load(f)

    annotations = prop_data["annotations"] if isinstance(prop_data, dict) else prop_data
    grouped = defaultdict(list)
    for ann in annotations:
        if "bbox" not in ann or "image_id" not in ann:
            continue
        bbox = ann["bbox"]
        grouped[int(ann["image_id"])].append(
            {
                "bbox": (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])),
                "score": float(ann.get("score", 1.0)),
            }
        )

    compact = {}
    for img_id, anns in grouped.items():
        anns.sort(key=lambda item: item["score"], reverse=True)
        compact[int(img_id)] = anns
    return compact


class ProposalSquareGridContextDistillDataset(SquareGridContextDistillDataset):
    """Proposal-aware variant of square-grid context distillation.

    This class keeps the output protocol identical to SquareGridContextDistillDataset,
    while adding proposal/hybrid core sampling without altering the original class.
    """

    def __init__(
        self,
        input_filename,
        transforms,
        image_root,
        crop_size=224,
        ceph_root="",
        args=None,
    ):
        super().__init__(
            input_filename=input_filename,
            transforms=transforms,
            image_root=image_root,
            crop_size=crop_size,
            ceph_root=ceph_root,
            args=args,
        )
        self.ctx_core_source = str(getattr(args, "ctx_core_source", "grid")).lower()
        if self.ctx_core_source not in {"grid", "proposal", "hybrid"}:
            self.ctx_core_source = "grid"
        self.ctx_proposal_ratio = float(getattr(args, "ctx_proposal_ratio", 0.5))
        self.ctx_proposal_ratio = min(max(self.ctx_proposal_ratio, 0.0), 1.0)
        self.ctx_proposal_square_scale = float(getattr(args, "ctx_proposal_square_scale", 1.0))
        self.ctx_proposal_square_scale = max(self.ctx_proposal_square_scale, 1.0)
        self.ctx_proposal_min_area_ratio = float(getattr(args, "ctx_proposal_min_area_ratio", 0.005))
        self.ctx_proposal_max_area_ratio = float(getattr(args, "ctx_proposal_max_area_ratio", 0.6))
        self.ctx_proposal_max_aspect_ratio = float(getattr(args, "ctx_proposal_max_aspect_ratio", 5.0))
        self.ctx_proposal_max_zero_pad_ratio = float(getattr(args, "ctx_proposal_max_zero_pad_ratio", 0.35))
        self.ctx_proposal_min_visible_ratio = float(getattr(args, "ctx_proposal_min_visible_ratio", 0.3))
        self.ctx_proposal_resample_tries = int(getattr(args, "ctx_proposal_resample_tries", 4))
        self.ctx_proposal_resample_tries = max(1, self.ctx_proposal_resample_tries)
        self.ctx_proposal_file = str(getattr(args, "ctx_proposal_file", "") or "").strip()
        if self.ctx_core_source != "grid":
            if not self.ctx_proposal_file:
                if os.environ.get("SSCL_ALLOW_GT_BBOX_PROPOSALS", "0") != "1":
                    raise ValueError(
                        "Proposal/hybrid mode requires --ctx-proposal-file (e.g. coco_proposals.json) "
                        "to prevent accidental GT bbox leakage from instances_train2017.json."
                    )
                self.proposal_img_to_anns = None
            else:
                self.proposal_img_to_anns = _load_compact_proposals_by_image_id(self.ctx_proposal_file)
                if (
                    str(getattr(args, "sgsr_vocab_mode", "gt_coco")).strip().lower() == "open_lexicon"
                    and hasattr(self, "coco")
                ):
                    # Wipe GT instance annotations in memory when open_lexicon is active.
                    self.coco.imgToAnns = {}
        else:
            self.proposal_img_to_anns = None

    def _sample_square_crop_with_meta(self, image: Image.Image):
        image = image.convert("RGB")
        width, height = image.size
        side = min(width, height)
        if width == height:
            return image, (0, 0, side)

        if width > height:
            delta = width - side
            center = delta * 0.5
            sigma = max(1.0, self.square_crop_sigma_ratio * delta)
            max_offset = self.square_crop_max_offset_ratio * delta
            raw = random.gauss(center, sigma)
            low, high = center - max_offset, center + max_offset
            x0 = int(round(min(max(raw, low), high)))
            x0 = int(min(max(x0, 0), delta))
            y0 = 0
        else:
            delta = height - side
            center = delta * 0.5
            sigma = max(1.0, self.square_crop_sigma_ratio * delta)
            max_offset = self.square_crop_max_offset_ratio * delta
            raw = random.gauss(center, sigma)
            low, high = center - max_offset, center + max_offset
            y0 = int(round(min(max(raw, low), high)))
            y0 = int(min(max(y0, 0), delta))
            x0 = 0
        return image.crop((x0, y0, x0 + side, y0 + side)), (x0, y0, side)

    @staticmethod
    def _clip_box(x0, y0, x1, y1, side):
        x0c = min(max(float(x0), 0.0), float(side))
        y0c = min(max(float(y0), 0.0), float(side))
        x1c = min(max(float(x1), 0.0), float(side))
        y1c = min(max(float(y1), 0.0), float(side))
        if x1c <= x0c or y1c <= y0c:
            return None
        return [x0c, y0c, x1c, y1c]

    @staticmethod
    def _intersect_box(a, b):
        x0 = max(a[0], b[0])
        y0 = max(a[1], b[1])
        x1 = min(a[2], b[2])
        y1 = min(a[3], b[3])
        if x1 <= x0 or y1 <= y0:
            return None
        return [x0, y0, x1, y1]

    def _collect_grid_candidates(self, square_image: Image.Image, grid_k: int):
        side = float(square_image.size[0])
        normed_boxes = self.square_box_templates[grid_k]
        indices = list(range(len(normed_boxes)))
        random.shuffle(indices)
        candidates = []
        for idx in indices:
            x0, y0, x1, y1 = (normed_boxes[idx] * side).tolist()
            if self.args.crop_scale > 1.0:
                bw, bh = x1 - x0, y1 - y0
                cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
                delta = 0.5 * self.args.crop_scale
                x0 = max(cx - bw * delta, 0.0)
                y0 = max(cy - bh * delta, 0.0)
                x1 = min(cx + bw * delta, side)
                y1 = min(cy + bh * delta, side)
            box = self._clip_box(x0, y0, x1, y1, side)
            if box is None:
                continue
            patch = square_image.crop((box[0], box[1], box[2], box[3])).convert("RGB")
            candidates.append({
                "box": torch.tensor(box, dtype=torch.float32),
                "patch": patch,
                "score": (box[2] - box[0]) * (box[3] - box[1]),
                "source": "grid",
            })
        return candidates

    def _collect_proposal_candidates(
        self,
        image_id,
        square_image: Image.Image,
        crop_meta,
        original_image_size: Tuple[int, int],
    ):
        if self.style != "coco" or not hasattr(self, "coco"):
            return []
        if self.ctx_core_source == "grid":
            return []

        img_w, img_h = original_image_size
        img_area = float(max(img_w * img_h, 1))
        crop_x0, crop_y0, crop_side = crop_meta
        crop_rect = [float(crop_x0), float(crop_y0), float(crop_x0 + crop_side), float(crop_y0 + crop_side)]
        det_side = float(square_image.size[0])
        scale = det_side / float(crop_side)

        if self.proposal_img_to_anns is not None:
            anns = self.proposal_img_to_anns.get(int(image_id), [])
        else:
            anns = self.coco.imgToAnns.get(image_id, [])
        candidates = []
        for ann in anns:
            if "bbox" not in ann:
                continue
            x, y, w, h = [float(v) for v in ann["bbox"]]
            if w <= 1.0 or h <= 1.0:
                continue
            aspect = max(w / max(h, 1e-6), h / max(w, 1e-6))
            if aspect > self.ctx_proposal_max_aspect_ratio:
                continue
            area_ratio = (w * h) / img_area
            if area_ratio < self.ctx_proposal_min_area_ratio or area_ratio > self.ctx_proposal_max_area_ratio:
                continue

            ann_rect = [x, y, x + w, y + h]
            inter = self._intersect_box(ann_rect, crop_rect)
            if inter is None:
                continue
            inter_area = (inter[2] - inter[0]) * (inter[3] - inter[1])
            if inter_area <= 0:
                continue
            visible_ratio = inter_area / max(w * h, 1e-6)
            if visible_ratio < self.ctx_proposal_min_visible_ratio:
                continue

            mx0 = (inter[0] - crop_x0) * scale
            my0 = (inter[1] - crop_y0) * scale
            mx1 = (inter[2] - crop_x0) * scale
            my1 = (inter[3] - crop_y0) * scale
            mw = max(mx1 - mx0, 1e-6)
            mh = max(my1 - my0, 1e-6)
            core_side = max(mw, mh) * self.ctx_proposal_square_scale
            if core_side < 2.0:
                continue
            cx, cy = 0.5 * (mx0 + mx1), 0.5 * (my0 + my1)
            sx0 = cx - 0.5 * core_side
            sy0 = cy - 0.5 * core_side
            sx1 = cx + 0.5 * core_side
            sy1 = cy + 0.5 * core_side

            inside_x0 = max(sx0, 0.0)
            inside_y0 = max(sy0, 0.0)
            inside_x1 = min(sx1, det_side)
            inside_y1 = min(sy1, det_side)
            inside_w = max(inside_x1 - inside_x0, 0.0)
            inside_h = max(inside_y1 - inside_y0, 0.0)
            total_area = max(core_side * core_side, 1e-6)
            inside_area = inside_w * inside_h
            zero_pad_ratio = 1.0 - inside_area / total_area
            if zero_pad_ratio > self.ctx_proposal_max_zero_pad_ratio:
                continue

            clipped = self._clip_box(sx0, sy0, sx1, sy1, det_side)
            if clipped is None:
                continue
            patch = square_image.crop((sx0, sy0, sx1, sy1)).convert("RGB")
            candidates.append({
                "box": torch.tensor(clipped, dtype=torch.float32),
                "patch": patch,
                "score": inter_area,
                "source": "proposal",
            })

        random.shuffle(candidates)
        return candidates

    def _sample_square_with_proposals(self, old_image: Image.Image, image_id):
        if self.ctx_core_source == "grid" or self.style != "coco":
            square_raw, crop_meta = self._sample_square_crop_with_meta(old_image)
            square_image = self._resize_square_for_grid(square_raw)
            return square_image, crop_meta, []

        best_square = None
        best_meta = None
        best_props = []
        best_count = -1
        for _ in range(self.ctx_proposal_resample_tries):
            square_raw, crop_meta = self._sample_square_crop_with_meta(old_image)
            square_image = self._resize_square_for_grid(square_raw)
            props = self._collect_proposal_candidates(image_id, square_image, crop_meta, old_image.size)
            if len(props) > best_count:
                best_square, best_meta, best_props = square_image, crop_meta, props
                best_count = len(props)
            if len(props) > 0:
                break
        if best_square is None:
            square_raw, crop_meta = self._sample_square_crop_with_meta(old_image)
            best_square = self._resize_square_for_grid(square_raw)
            best_meta = crop_meta
            best_props = []
        return best_square, best_meta, best_props

    def _select_core_candidates(self, proposal_candidates, grid_candidates):
        random.shuffle(grid_candidates)
        random.shuffle(proposal_candidates)

        if self.ctx_core_source == "grid":
            selected = grid_candidates[: self.max_anns]
        elif self.ctx_core_source == "proposal":
            selected = proposal_candidates[: self.max_anns]
            if len(selected) == 0:
                selected = grid_candidates[: self.max_anns]
        else:  # hybrid
            target_prop = int(round(float(self.max_anns) * self.ctx_proposal_ratio))
            target_prop = min(max(target_prop, 0), self.max_anns)
            prop_take = min(len(proposal_candidates), target_prop)
            selected = []
            selected.extend(proposal_candidates[:prop_take])
            selected.extend(grid_candidates[: max(self.max_anns - prop_take, 0)])
            selected = selected[: self.max_anns]
            if len(selected) == 0:
                selected = grid_candidates[: self.max_anns]

        random.shuffle(selected)
        return selected

    def __getitem__(self, idx):
        if isinstance(idx, (tuple, list)):
            idx = int(idx[0])
        image_id = self.image_ids[idx]
        image_name = self._resolve_image_name(image_id)
        old_image = self.read_image(image_name)
        if old_image is None:
            next_id = random.choice(range(self.__len__()))
            return self.__getitem__(next_id)

        square_image, crop_meta, proposal_candidates = self._sample_square_with_proposals(old_image, image_id)
        proxy_image = self.proxy_transform(square_image) if self.proxy_transform else torch.empty(0)

        new_image = self.global_tensor_transform(square_image)
        _, h, w = new_image.shape

        grid_k = random.choice(self.square_grid_choices)
        grid_candidates = self._collect_grid_candidates(square_image, grid_k)
        if self.ctx_core_source != "grid" and len(proposal_candidates) == 0:
            proposal_candidates = self._collect_proposal_candidates(image_id, square_image, crop_meta, old_image.size)
        selected_candidates = self._select_core_candidates(proposal_candidates, grid_candidates)
        num_boxes = min(len(selected_candidates), self.max_anns)

        boxes_template = torch.zeros(self.max_anns, 5, dtype=torch.float32)
        image_crops_template = torch.zeros(self.max_anns, 3, *self.crop_size, dtype=torch.float32)
        for i in range(num_boxes):
            cand = selected_candidates[i]
            box = cand["box"].clone()
            norm_box = box.clone()
            norm_box[[0, 2]] /= float(w)
            norm_box[[1, 3]] /= float(h)
            boxes_template[i, :4] = norm_box
            boxes_template[i, 4] = 1.0
            patch = cand["patch"].convert("RGB")
            image_crops_template[i] = self.transforms[1](patch)
        selected_boxes = [selected_candidates[i]["box"] for i in range(num_boxes)]
        context_views, context_core_boxes, context_box_indices, context_valid = self._populate_context_tensors(
            square_image=square_image,
            selected_boxes=selected_boxes,
            num_boxes=num_boxes,
        )

        output = (
            new_image,
            boxes_template,
            image_crops_template,
            proxy_image,
            context_views,
            context_core_boxes,
            context_box_indices,
            context_valid,
        )
        category_fields = self._sample_image_category_indices(image_id)
        if category_fields is not None:
            output = output + category_fields
        return output


class ContextRefineDataset(ProposalSquareGridContextDistillDataset):
    def __init__(
        self,
        input_filename,
        transforms,
        image_root,
        crop_size=224,
        tokenizer=None,
        ceph_root="",
        args=None,
    ):
        super().__init__(
            input_filename=input_filename,
            transforms=transforms,
            image_root=image_root,
            crop_size=crop_size,
            ceph_root=ceph_root,
            args=args,
        )
        # The standalone context_refine method is proposal-only by design.
        self.ctx_core_source = "proposal"
        self.tokenize = tokenizer if tokenizer is not None else get_tokenizer(args.model)
        self.ctx_text_template = str(getattr(args, "ctx_text_template", "a photo of a {}"))
        self.empty_text_tokens = self.tokenize([""])[0].long()
        self.text_token_length = int(self.empty_text_tokens.shape[0])
        self.category_tokens = {}
        if self.style == "coco" and hasattr(self, "coco"):
            for cat_id, cat in self.coco.cats.items():
                prompt = self.ctx_text_template.format(str(cat["name"]).strip())
                self.category_tokens[int(cat_id)] = self.tokenize([prompt])[0].long()
        self.tokenize = None

    def _collect_proposal_candidates_from_image(self, image_id, image: Image.Image):
        if self.style != "coco" or not hasattr(self, "coco"):
            return []

        img_w, img_h = image.size
        img_area = float(max(img_w * img_h, 1))
        anns = self.coco.imgToAnns.get(image_id, [])
        candidates = []
        fallback = []

        for ann in anns:
            if "bbox" not in ann:
                continue
            x, y, w, h = [float(v) for v in ann["bbox"]]
            if w <= 1.0 or h <= 1.0:
                continue

            category_id = int(ann.get("category_id", -1))
            area = w * h
            aspect = max(w / max(h, 1e-6), h / max(w, 1e-6))
            area_ratio = area / img_area

            passes_filter = (
                aspect <= self.ctx_proposal_max_aspect_ratio
                and self.ctx_proposal_min_area_ratio <= area_ratio <= self.ctx_proposal_max_area_ratio
            )

            core_side = max(w, h) * self.ctx_proposal_square_scale
            if core_side < 2.0:
                continue
            cx, cy = x + 0.5 * w, y + 0.5 * h
            sx0 = cx - 0.5 * core_side
            sy0 = cy - 0.5 * core_side
            sx1 = cx + 0.5 * core_side
            sy1 = cy + 0.5 * core_side

            inside_x0 = max(sx0, 0.0)
            inside_y0 = max(sy0, 0.0)
            inside_x1 = min(sx1, float(img_w))
            inside_y1 = min(sy1, float(img_h))
            inside_w = max(inside_x1 - inside_x0, 0.0)
            inside_h = max(inside_y1 - inside_y0, 0.0)
            total_area = max(core_side * core_side, 1e-6)
            inside_area = inside_w * inside_h
            zero_pad_ratio = 1.0 - inside_area / total_area

            valid_x0 = min(max((inside_x0 - sx0) / core_side, 0.0), 1.0)
            valid_y0 = min(max((inside_y0 - sy0) / core_side, 0.0), 1.0)
            valid_x1 = min(max((inside_x1 - sx0) / core_side, 0.0), 1.0)
            valid_y1 = min(max((inside_y1 - sy0) / core_side, 0.0), 1.0)
            if valid_x1 <= valid_x0 or valid_y1 <= valid_y0:
                continue

            patch = image.crop((sx0, sy0, sx1, sy1)).convert("RGB")
            candidate = {
                "patch": patch,
                "score": area,
                "source": "proposal",
                "category_id": category_id,
                "valid_box": torch.tensor([valid_x0, valid_y0, valid_x1, valid_y1], dtype=torch.float32),
            }

            fallback.append(candidate)
            if passes_filter and zero_pad_ratio <= self.ctx_proposal_max_zero_pad_ratio:
                candidates.append(candidate)

        random.shuffle(candidates)
        if candidates:
            return candidates
        fallback = sorted(fallback, key=lambda x: x["score"], reverse=True)
        return fallback[: self.max_anns]

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_name = self._resolve_image_name(image_id)
        old_image = self.read_image(image_name)
        if old_image is None:
            next_id = random.choice(range(self.__len__()))
            return self.__getitem__(next_id)

        old_image = old_image.convert("RGB")
        proposal_candidates = self._collect_proposal_candidates_from_image(image_id, old_image)
        if not proposal_candidates:
            next_id = random.choice(range(self.__len__()))
            return self.__getitem__(next_id)

        random.shuffle(proposal_candidates)
        selected_candidates = proposal_candidates[: self.max_anns]
        num_boxes = len(selected_candidates)

        # Global image/proxy are placeholders in the standalone proposal-only method.
        new_image = torch.empty(0, dtype=torch.float32)
        proxy_image = torch.empty(0, dtype=torch.float32)
        boxes_template = torch.zeros(self.max_anns, 5, dtype=torch.float32)
        image_crops_template = torch.zeros(self.max_anns, 3, *self.crop_size, dtype=torch.float32)
        context_text_tokens = self.empty_text_tokens.unsqueeze(0).repeat(self.max_anns, 1).clone()
        context_text_valid = torch.zeros(self.max_anns, dtype=torch.float32)
        context_valid_boxes = torch.zeros(self.max_anns, 4, dtype=torch.float32)
        selected_patches = []
        for i in range(num_boxes):
            cand = selected_candidates[i]
            boxes_template[i, :4] = torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.float32)
            boxes_template[i, 4] = 1.0
            patch = cand["patch"].convert("RGB")
            image_crops_template[i] = self.transforms[1](patch)
            selected_patches.append(patch)
            context_valid_boxes[i] = cand.get("valid_box", torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.float32))
            category_id = int(cand.get("category_id", -1))
            if category_id in self.category_tokens:
                context_text_tokens[i] = self.category_tokens[category_id]
                context_text_valid[i] = 1.0

        ctx_capacity = min(self.ctx_max_boxes, self.max_anns)
        context_views = torch.zeros(
            ctx_capacity, self.ctx_views, 3, self.ctx_image_size, self.ctx_image_size, dtype=torch.float32
        )
        context_core_boxes = torch.zeros(ctx_capacity, self.ctx_views, 4, dtype=torch.float32)
        context_box_indices = torch.full((ctx_capacity,), -1, dtype=torch.long)
        context_valid = torch.zeros(ctx_capacity, dtype=torch.float32)

        if num_boxes > 0 and ctx_capacity > 0:
            candidate_indices = list(range(num_boxes))
            random.shuffle(candidate_indices)
            candidate_indices = candidate_indices[:ctx_capacity]

            for out_idx, box_idx in enumerate(candidate_indices):
                core_patch = selected_patches[box_idx]
                core_w, core_h = core_patch.size
                core_side = min(core_w, core_h)
                if core_side < 8:
                    continue
                if core_w != core_h:
                    core_patch = core_patch.crop((0, 0, core_side, core_side))
                context_box_indices[out_idx] = int(box_idx)
                context_valid[out_idx] = 1.0
                for view_idx in range(self.ctx_views):
                    pasted, norm_box = self._make_context_view(core_patch)
                    context_views[out_idx, view_idx] = self.context_transform(pasted)
                    context_core_boxes[out_idx, view_idx] = torch.tensor(norm_box, dtype=torch.float32)

        return (
            new_image,
            boxes_template,
            image_crops_template,
            proxy_image,
            context_views,
            context_core_boxes,
            context_box_indices,
            context_valid,
            context_text_tokens,
            context_text_valid,
            context_valid_boxes,
        )


class COCOPanopticDataset(Dataset):
    def __init__(self, input_filename, transforms, image_root, embed_path,
                 segm_root,
                 crop_size=224,
                 tokenizer=None,
                 downsample_factor=16,
                 min_size=8, 
                 max_size=1024,
                 args=None):
        logging.debug(f'Loading coco caption style data from {input_filename}.')
        self.coco = COCOPanoptic(input_filename)
        logging.debug('Done loading data.')
        self.transforms = transforms
        self.tokenize = tokenizer
        self.image_root = image_root
        self.embeddings = np.load(embed_path)
        self.image_ids = list(self.coco.imgs.keys())
        num_annos = [len(anns) for anns in self.coco.imgToAnns.values()]
        self.max_anns = min(max(num_annos), 100)
        if not isinstance(crop_size, (tuple, list)):
            crop_size = [crop_size, crop_size]
        self.crop_size = crop_size
        self.min_size = 8  # fix for val
        self.max_size = 1024
        self.segm_root = segm_root
        self.downsample_factor = downsample_factor
        self.segm_transform = ResizeLongest(max_size=self.transforms[0].transforms[0].max_size // downsample_factor,
                                            fill=0)       # downsample to the output size of image encoder
        self.args=args
        cat_ids = sorted([cat['id'] for cat in self.coco.cats.values()])
        self.cat_id2label = {cat_id: label for label, cat_id in enumerate(cat_ids)}
        self.label2cat_id = {label: cat_id for cat_id, label in self.cat_id2label.items()}
    def __len__(self):
        return len(self.image_ids)

    @staticmethod
    def _load_segm(segm_path):
        segmentation = np.array(
            Image.open(segm_path),
            dtype=np.uint8
        )
        # img_bytes = get(segm_path)
        # pan_png = mmcv.imfrombytes(
        #     img_bytes, flag='color', channel_order='rgb').squeeze()
        segm_map = utils.rgb2id(segmentation)

        return segm_map

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_info = self.coco.imgs[image_id]
        image_name = image_info['file_name']
        segm_file = image_info['segm_file']
        image_path = os.path.join(self.image_root, image_name)
        segm_path = os.path.join(self.segm_root, segm_file)
        segm_map = self._load_segm(segm_path)
        old_image = Image.open(image_path)
        img_w, img_h = old_image.width, old_image.height
        new_image = self.transforms[0](old_image)
        scale = get_scale(old_image, new_image)
        anns = self.coco.imgToAnns[image_id]
        boxes_template = torch.zeros(self.max_anns, 4 + 2 + 1 + 1)    # xyxy c valid size, isthing
        image_crops = torch.zeros(self.max_anns, 3, *self.crop_size)
        gt_masks = torch.zeros(self.max_anns, self.segm_transform.max_size,self.segm_transform.max_size)
        masked_image_crops = torch.zeros(self.max_anns, 3, *self.crop_size)
        for i, ann in enumerate(anns):
            if i == self.max_anns:
                break
            cat_id = ann['category_id']
            is_thing = self.coco.cats[cat_id]['isthing']
            if is_thing > 0:
                x, y, w, h = ann['bbox']
                cx, cy = x + w*0.5, y + h*0.5
                x0, y0, x1, y1 = \
                    max(cx - w*0.75, 0), max(cy - h*0.75, 0), min(cx + w*0.75, img_w), min(cy + h*0.75, img_h)
            else:
                x0, y0, x1, y1 = mask2box(segm_map == ann['id'])
                x, y, w, h = x0, y0, x1 - x0, y1 - y0
            if w * h < (self.min_size ** 2) or w * h > (self.max_size ** 2):
                continue
            image_crops[i] = self.transforms[1](old_image.crop((x0, y0, x1, y1)))   # image crops
            # masked image crop
            # np.asarray(PIL.Image) may return a read-only view in worker processes.
            np_old_image = np.array(old_image, copy=True)
            np_old_image[segm_map != ann['id']] = 114
            masked_old_image = Image.fromarray(np_old_image)
            masked_image_crops[i] = self.transforms[1](masked_old_image.crop((x0, y0, x1, y1)))   # image crops

            gt_mask = torch.from_numpy(segm_map == ann['id']).float()
            gt_mask = self.segm_transform(gt_mask[None]) > 0.0
            cls_label = self.cat_id2label[cat_id]
            box_info = torch.tensor([x, y, x + w, y + h, cls_label, 1.0, w * h, is_thing])    # x, y, x + w, y + h
            boxes_template[i] = box_info
            gt_masks[i] = gt_mask[0]
        _, h, w = new_image.shape

        boxes_template[:, :4] *= scale
        boxes_template[:, [0, 2]] /= w
        boxes_template[:, [1, 3]] /= h
        return image_name, new_image, boxes_template, image_crops, gt_masks, masked_image_crops


class COCORegionCLIPDataset(Dataset):
    def __init__(self, input_filename, transforms, image_root, args):
        logging.debug(f'Loading coco caption style data from {input_filename}.')
        self.coco = COCO(input_filename)
        logging.debug('Done loading data.')
        self.transforms = transforms
        self.image_root = image_root
        image_ids = list(self.coco.imgToAnns.keys())    # only use images that have anns
        train_ratio = args.train_ratio
        if train_ratio < 1.0:
            num_images = int(len(image_ids) * train_ratio)
            random.shuffle(image_ids)
            image_ids = image_ids[:num_images]
        self.image_ids = image_ids

        num_annos = [len(anns) for anns in self.coco.imgToAnns.values()]
        self.max_anns = min(max(num_annos), 20)
        self.args = args
        self.ceph_root = args.train_ceph_root
        self.use_ceph = (self.ceph_root != "")
        self.FILE_CLIENT = None
        cat_ids = sorted([cat['id'] for cat in self.coco.cats.values()])

        self.cat_id2label = {cat_id: label for label, cat_id in enumerate(cat_ids)}

    def __len__(self):
        return len(self.image_ids)

    def read_image(self, image_name):
        if self.use_ceph:
            image_path = os.path.join(self.ceph_root, image_name)
            if self.FILE_CLIENT is None:
                self.FILE_CLIENT = Client()
            img_bytes = self.FILE_CLIENT.get(image_path)
            buff = io.BytesIO(img_bytes)
            image = Image.open(buff)
        else:
            image_path = os.path.join(self.image_root, image_name)
            image = Image.open(image_path)
        return image

    def __getitem__(self, idx):
        image_id = self.image_ids[idx]
        image_info = self.coco.imgs[image_id]
        image_name = image_info['file_name']
        # image_path = os.path.join(self.image_root, image_name)
        # old_image = Image.open(image_path)
        old_image = self.read_image(image_name)
        new_image = self.transforms[0](old_image)

        scale = get_scale(old_image, new_image)
        anns = self.coco.imgToAnns[image_id]
        boxes_template = torch.zeros(self.max_anns, 4 + 2)    # xyxy cls valid

        for i, ann in enumerate(anns):
            if i == self.max_anns:
                break
            cat_id = ann['category_id']
            x, y, w, h = ann['bbox']
            cls_label = self.cat_id2label[cat_id]
            box_info = torch.tensor([x, y, x + w, y + h, cls_label, 1.0])    # x, y, x + w, y + h
            boxes_template[i] = box_info

        _, h, w = new_image.shape

        boxes_template[:, :4] *= scale
        boxes_template[:, [0, 2]] /= w
        boxes_template[:, [1, 3]] /= h

        return new_image, boxes_template


class COCOCaptionDataset(Dataset):
    def __init__(self, input_filename, transforms, image_root,
                 tokenizer=None, args=None):
        logging.debug(f'Loading coco caption style data from {input_filename}.')
        with open(input_filename, 'r') as f:
            self.images = json.load(f)['images']
        logging.debug('Done loading data.')
        self.transforms = transforms
        self.tokenize = get_tokenizer(args.model)
        self.image_root = image_root
        self.ceph_root = args.train_ceph_root
        self.use_ceph = (self.ceph_root != "")
        self.FILE_CLIENT = None

    def read_image(self, image_name):
        if self.use_ceph:
            image_path = os.path.join(self.ceph_root, image_name)
            if self.FILE_CLIENT is None:
                self.FILE_CLIENT = Client()
            try:
                img_bytes = self.FILE_CLIENT.get(image_path)
                buff = io.BytesIO(img_bytes)
                image = Image.open(buff)
            except:
                print(f"Cannot load {image_path}", flush=True)
                return None
        else:
            image_path = os.path.join(self.image_root, image_name)
            try:
                image = Image.open(image_path)
            except:
                print(f"Cannot load {image_path}", flush=True)
                return None

        width, height = image.size
        if width < 10 or height < 10:
            print(f"Invalid image, size {image.size}", flush=True)
            return None

        return image

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_info = self.images[idx]
        text = random.choice(image_info['captions'])
        image_name = image_info['file_name']
        image = self.read_image(image_name)
        if image is None:
            next_id = random.choice(range(self.__len__()))
            return self.__getitem__(next_id)
        image = self.transforms(image)
        text = self.tokenize([text])[0]
        return image, text


def get_coco_panoptic_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    input_filename = args.train_data if is_train else args.val_data
    if args.image_crop_size>0 :
        image_crop_size=args.image_crop_size
    else:
        if args.model=="EVA02-CLIP-B-16" or args.model=="ViT-B-16" or args.model=="ViT-L-14":
            image_crop_size=224
        elif args.model=="siglip-so400m-patch14-384":
            image_crop_size=384 
        else:
            image_crop_size=336 # ViT-L-14-336 & EVA02-CLIP-L-14-336
    assert input_filename
    dataset = COCOPanopticDataset(
        input_filename,
        preprocess_fn,
        segm_root=args.val_segm_root,
        image_root=args.val_image_root,
        embed_path=args.embed_path,
        tokenizer=tokenizer,
        crop_size=image_crop_size,
        min_size=args.min_size,
        max_size=args.max_size,
        downsample_factor=args.downsample_factor,
        args=args,
    )
    num_samples = len(dataset)
    # TODO: distributed for test
    sampler = DistributedSampler(dataset) if args.distributed else None  #  and is_train else None
    shuffle = is_train and sampler is None
    if is_train:
        batch_size = args.batch_size
    else:
        batch_size = min(args.batch_size, 1)     # only support bs = 1 for inference
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def get_proposal_distill_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    assert is_train
    input_filename = args.train_data  # if is_train else args.val_data
    assert input_filename
    image_crop_size = args.image_crop_size if args.image_crop_size > 0 else args.input_size
    dataset = ProposalDistillDataset(
        input_filename,
        preprocess_fn,
        image_root=args.train_image_root,
        tokenizer=tokenizer,
        crop_size=image_crop_size,
        args=args
    )
    num_samples = len(dataset)
    # TODO: distributed for test
    sampler = DistributedSampler(dataset) if args.distributed else None  #  and is_train else None
    shuffle = is_train and sampler is None
    batch_size = args.batch_size
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def get_grid_distill_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    assert is_train
    input_filename = args.train_data
    assert input_filename
    image_crop_size = args.image_crop_size if args.image_crop_size > 0 else args.input_size
    dataset = GridDistillDataset(
        input_filename=input_filename,
        transforms=preprocess_fn,
        image_root=args.train_image_root,
        crop_size=image_crop_size,
        max_split=args.max_split,
        ceph_root=args.train_ceph_root,
        pre_transforms=args.pre_transforms,
        args=args
    )
    num_samples = len(dataset)
    # TODO: distributed for test
    sampler = DistributedSampler(dataset) if args.distributed else None  #  and is_train else None
    shuffle = is_train and sampler is None
    batch_size = args.batch_size
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def get_square_grid_context_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    assert is_train
    input_filename = args.train_data
    assert input_filename
    image_crop_size = args.image_crop_size if args.image_crop_size > 0 else args.input_size
    core_source = str(getattr(args, "ctx_core_source", "grid")).lower()
    dataset_cls = SquareGridContextDistillDataset if core_source == "grid" else ProposalSquareGridContextDistillDataset
    dataset = dataset_cls(
        input_filename=input_filename,
        transforms=preprocess_fn,
        image_root=args.train_image_root,
        crop_size=image_crop_size,
        ceph_root=args.train_ceph_root,
        args=args
    )
    shared_epoch = SharedEpoch(epoch)
    dataset.shared_epoch = shared_epoch
    num_samples = len(dataset)
    independent_draws = (
        str(getattr(args, "square_grid_geometry", "square_crop")).strip().lower()
        == "independent_token_overlap"
    )
    paired_protocol = _paired_full_data_protocol_enabled(args)
    if independent_draws:
        base_sampler = (
            DistributedSampler(dataset, shuffle=True, seed=int(getattr(args, "seed", 0)))
            if args.distributed
            else RandomSampler(
                dataset,
                generator=(
                    _paired_full_generator(args, stream=2)
                    if paired_protocol else None
                ),
            )
        )
        sampler = EpochDrawSampler(base_sampler, shared_epoch)
        shuffle = False
    else:
        sampler = DistributedSampler(dataset) if args.distributed else None
        shuffle = is_train and sampler is None
    batch_size = args.batch_size
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
        generator=(
            _paired_full_generator(args, stream=1) if paired_protocol else None
        ),
        worker_init_fn=(
            _seed_paired_full_worker if paired_protocol else None
        ),
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler, shared_epoch)


def get_context_refine_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    assert is_train
    input_filename = args.train_data
    assert input_filename
    image_crop_size = args.image_crop_size if args.image_crop_size > 0 else args.input_size
    dataset = ContextRefineDataset(
        input_filename=input_filename,
        transforms=preprocess_fn,
        image_root=args.train_image_root,
        crop_size=image_crop_size,
        tokenizer=tokenizer,
        ceph_root=args.train_ceph_root,
        args=args,
    )
    num_samples = len(dataset)
    sampler = DistributedSampler(dataset) if args.distributed else None
    shuffle = is_train and sampler is None
    batch_size = args.batch_size
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def get_region_clip_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    assert is_train
    input_filename = args.train_data
    assert input_filename
    dataset = COCORegionCLIPDataset(
        input_filename=input_filename,
        transforms=preprocess_fn,
        image_root=args.train_image_root,
        args=args,
    )
    num_samples = len(dataset)
    # TODO: distributed for test
    sampler = DistributedSampler(dataset) if args.distributed else None  #  and is_train else None
    shuffle = is_train and sampler is None
    batch_size = args.batch_size
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


def get_coco_caption_dataset(args, preprocess_fn, is_train, epoch=0, tokenizer=None):
    assert is_train
    input_filename = args.train_data
    assert input_filename
    dataset = COCOCaptionDataset(
        input_filename,
        preprocess_fn,
        image_root=args.train_image_root,
        tokenizer=tokenizer,
        args=args
    )
    num_samples = len(dataset)
    sampler = DistributedSampler(dataset) if args.distributed and is_train else None
    shuffle = is_train and sampler is None

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=True,
        sampler=sampler,
        drop_last=is_train,
    )
    dataloader.num_samples = num_samples
    dataloader.num_batches = len(dataloader)

    return DataInfo(dataloader, sampler)


class SharedEpoch:
    def __init__(self, epoch: int = 0):
        self.shared_epoch = Value('i', epoch)

    def set_value(self, epoch):
        self.shared_epoch.value = epoch

    def get_value(self):
        return self.shared_epoch.value


class EpochDrawSampler(Sampler):
    """Attach reproducible epoch and per-access identities to dataset indices.

    A worker-local counter is deliberately avoided: DataLoader prefetch timing
    must not decide CISC geometry.  Distributed local positions are mapped to a
    unique global draw nonce so duplicate/padded visits on different ranks also
    receive different local augmentations.
    """

    def __init__(self, base_sampler, shared_epoch):
        self.base_sampler = base_sampler
        self.shared_epoch = shared_epoch

    def __iter__(self):
        epoch = int(self.shared_epoch.get_value())
        replicas = int(getattr(self.base_sampler, "num_replicas", 1))
        rank = int(getattr(self.base_sampler, "rank", 0))
        for local_position, index in enumerate(self.base_sampler):
            draw_nonce = int(local_position) * replicas + rank
            yield (int(index), epoch, draw_nonce)

    def __len__(self):
        return len(self.base_sampler)

    def set_epoch(self, epoch):
        self.shared_epoch.set_value(int(epoch))
        set_epoch = getattr(self.base_sampler, "set_epoch", None)
        if set_epoch is not None:
            set_epoch(int(epoch))


@dataclass
class DataInfo:
    dataloader: DataLoader
    sampler: DistributedSampler = None
    shared_epoch: SharedEpoch = None

    def set_epoch(self, epoch):
        if self.shared_epoch is not None:
            self.shared_epoch.set_value(epoch)
        if self.sampler is not None:
            set_epoch = getattr(self.sampler, "set_epoch", None)
            if set_epoch is not None:
                set_epoch(epoch)


def get_dataset_fn(data_path, dataset_type):
    if dataset_type == 'coco_panoptic':
        return get_coco_panoptic_dataset
    elif dataset_type == 'proposals_distill':
        return get_proposal_distill_dataset
    elif dataset_type == 'grid_distill':
        return get_grid_distill_dataset
    elif dataset_type == 'square_grid_ctx_distill':
        return get_square_grid_context_dataset
    elif dataset_type == 'context_refine':
        return get_context_refine_dataset
    elif dataset_type == 'region_clip':
        return get_region_clip_dataset
    elif dataset_type == 'coco_caption':
        return get_coco_caption_dataset
    else:
        raise ValueError(f"Unsupported dataset type: {dataset_type}")


def get_data(args, preprocess_fns, epoch=0, tokenizer=None):
    preprocess_train, preprocess_val = preprocess_fns
    data = {}
    if args.train_data:
        data["train"] = get_dataset_fn(args.train_data, args.dataset_type)(
            args, preprocess_train, is_train=True, epoch=epoch, tokenizer=tokenizer)

    if args.val_data:
        data["val"] = get_dataset_fn(args.val_data, dataset_type=args.test_type)(
            args, preprocess_val, is_train=False, tokenizer=tokenizer)

    return data
