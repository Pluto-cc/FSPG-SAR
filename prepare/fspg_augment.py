#!/usr/bin/env python3
"""Lossless RSDD-SAR geometry augmentation with synchronized HBB/OBB XML.

Defaults: 470 originals -> 500 train (270 original + 230 augmented),
100 original validation, 100 original test. Only Pillow is required.
Original files are copied byte-for-byte; augmented images are lossless PNG.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
OPERATIONS = ("hflip", "vflip", "rot90", "rot180", "rot270")
TRANSPOSE = getattr(Image, "Transpose", Image)
PIL_OPERATIONS = {
    "hflip": TRANSPOSE.FLIP_LEFT_RIGHT,
    "vflip": TRANSPOSE.FLIP_TOP_BOTTOM,
    "rot90": TRANSPOSE.ROTATE_90,
    "rot180": TRANSPOSE.ROTATE_180,
    "rot270": TRANSPOSE.ROTATE_270,
}


@dataclass
class Source:
    image: Path
    xml: Path
    width: int
    height: int
    signature: str
    xml_bytes: bytes

    @property
    def source_id(self):
        return self.image.stem


def file_index(root, suffixes):
    root = Path(root)
    if not root.is_dir():
        raise NotADirectoryError(f"Input directory not found: {root}")
    result = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in suffixes:
            continue
        key = path.stem.casefold()
        if key in result:
            raise ValueError(f"Duplicate stem '{path.stem}': {result[key]} and {path}")
        result[key] = path
    return result


def load_image(path):
    with Image.open(path) as image:
        if image.mode not in ("L", "RGB", "RGBA"):
            raise ValueError(f"{path}: expected 8-bit L/RGB/RGBA imagery, got {image.mode}; no automatic conversion is performed")
        if getattr(image, "n_frames", 1) != 1:
            raise ValueError(f"Multi-frame image is unsupported: {path}")
        if image.getexif().get(274, 1) != 1:
            raise ValueError(f"{path}: resolve EXIF orientation and annotations before augmentation")
        image.load()
        return image.copy()


def image_signature(image):
    digest = hashlib.sha256()
    digest.update(f"{image.mode}:{image.width}:{image.height}:".encode("ascii"))
    digest.update(image.tobytes())
    return digest.hexdigest()


def apply_geometry(image, operation):
    if operation == "identity":
        return image.copy()
    return image.transpose(PIL_OPERATIONS[operation])


def transform_point(x, y, width, height, operation, offset=1.0):
    """Transform a point; offset=1 for pixel centers, 0 for half-open edges.

    PIL ROTATE_90 is visually counterclockwise. In image coordinates (y down),
    its pixel-center mapping is (x,y) -> (y,width-1-x).
    offset=-1 gives one-based inclusive VOC coordinates.
    """
    xmax, ymax = width - offset, height - offset
    if operation == "identity":
        return x, y
    if operation == "hflip":
        return xmax - x, y
    if operation == "vflip":
        return x, ymax - y
    if operation == "rot90":
        return y, xmax - x
    if operation == "rot180":
        return xmax - x, ymax - y
    if operation == "rot270":
        return ymax - y, x
    raise ValueError(f"Unknown operation: {operation}")


def new_size(width, height, operation):
    return (height, width) if operation in ("rot90", "rot270") else (width, height)


def number(node, field, default=None):
    text = node.findtext(field)
    if text is None:
        if default is None:
            raise ValueError(f"Missing XML field {node.tag}/{field}")
        return float(default)
    value = float(text)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite XML field {node.tag}/{field}")
    return value


def set_text(node, field, value):
    child = node.find(field)
    if child is None:
        child = ET.SubElement(node, field)
    child.text = format(value, ".12g") if isinstance(value, (int, float)) else str(value)


def transform_hbb(box, width, height, operation, convention):
    x0, y0, x1, y1 = [number(box, key) for key in ("xmin", "ymin", "xmax", "ymax")]
    lower = 1.0 if convention == "voc1" else 0.0
    upper_x = width if convention in ("half_open", "voc1") else width - 1
    upper_y = height if convention in ("half_open", "voc1") else height - 1
    if x1 < x0 or y1 < y0 or (convention == "half_open" and (x1 == x0 or y1 == y0)):
        raise ValueError(f"Invalid HBB bounds: {(x0,y0,x1,y1)}")
    if min(x0,y0) < lower - 1e-6 or x1 > upper_x + 1e-6 or y1 > upper_y + 1e-6:
        raise ValueError(f"HBB {(x0,y0,x1,y1)} exceeds {width}x{height} under {convention}; check --hbb_convention")
    offset = {"half_open": 0.0, "inclusive": 1.0, "voc1": -1.0}[convention]
    corners = [transform_point(x, y, width, height, operation, offset)
               for x,y in ((x0,y0),(x1,y0),(x1,y1),(x0,y1))]
    xs, ys = zip(*corners)
    for key, value in zip(("xmin","ymin","xmax","ymax"), (min(xs),min(ys),max(xs),max(ys))):
        set_text(box, key, value)


def transform_obb(box, width, height, operation, angle_unit):
    cx, cy, bw, bh = [number(box, key) for key in ("cx","cy","w","h")]
    theta = number(box, "angle", default=0)
    if min(bw,bh) <= 0:
        raise ValueError("OBB w and h must be positive")
    if angle_unit == "degrees":
        theta = math.radians(theta)
    elif abs(theta) > 2 * math.pi + 1e-5:
        raise ValueError("OBB angle exceeds 2*pi; if input angles are degrees, pass --angle_unit degrees")
    cx, cy = transform_point(cx, cy, width, height, operation)
    # Rotate/reflect the width-axis direction. Keep w/h attached to that axis;
    # swapping w/h as well as rotating theta would rotate the rectangle twice.
    vx, vy = math.cos(theta), math.sin(theta)
    vx, vy = {
        "identity": (vx,vy), "hflip": (-vx,vy), "vflip": (vx,-vy),
        "rot90": (vy,-vx), "rot180": (-vx,-vy), "rot270": (-vy,vx),
    }[operation]
    theta = math.atan2(vy, vx) % math.pi
    if abs(theta - math.pi) < 1e-10 or abs(theta) < 1e-10:
        theta = 0.0
    for key,value in (("cx",cx),("cy",cy),("w",bw),("h",bh),("angle",theta)):
        set_text(box, key, value)


def transform_polygon(node, width, height, operation):
    """Also update optional polygons when XML stores both boxes and corners."""
    pairs = []
    for key in list(node):
        if re.fullmatch(r"x\d+", key.tag):
            ykey = "y" + key.tag[1:]
            if node.find(ykey) is None:
                raise ValueError(f"Incomplete polygon pair: {key.tag}/{ykey}")
            pairs.append((node, key.tag, ykey))
    if not pairs:
        for point in list(node):
            if point.tag in ("pt", "point"):
                pairs.append((point, "x", "y"))
    if len(pairs) < 3:
        raise ValueError(f"Unsupported {node.tag} layout; expected x1/y1... or point/pt nodes")
    for parent,xkey,ykey in pairs:
        x,y = transform_point(number(parent,xkey), number(parent,ykey), width,height,operation)
        set_text(parent,xkey,x)
        set_text(parent,ykey,y)


def transform_xml(xml_bytes, width, height, operation, output_image, image_mode,
                  hbb_convention="half_open", angle_unit="radians", provenance=None):
    root = ET.fromstring(xml_bytes)
    size = root.find("size")
    if size is not None:
        for key,expected in (("width",width),("height",height)):
            if size.find(key) is not None and number(size,key) != expected:
                raise ValueError(f"XML {key} differs from image: {number(size,key)} != {expected}")
    else:
        size = ET.SubElement(root,"size")
    for obj in root.findall("object"):
        geometry_count = 0
        for box in obj.findall("bndbox"):
            transform_hbb(box,width,height,operation,hbb_convention)
            geometry_count += 1
        for box in obj.findall("robndbox"):
            transform_obb(box,width,height,operation,angle_unit)
            geometry_count += 1
        for polygon in obj.findall("polygon"):
            transform_polygon(polygon,width,height,operation)
            geometry_count += 1
        unsupported = {"rotated_bndbox", "segmentation", "points"} & {child.tag for child in obj}
        if unsupported:
            raise ValueError(f"Unsupported geometry tags: {sorted(unsupported)}; convert to bndbox/robndbox first")
        if not geometry_count:
            raise ValueError(f"Object '{obj.findtext('name')}' has no supported geometry")
    out_w,out_h = new_size(width,height,operation)
    set_text(size,"width",out_w)
    set_text(size,"height",out_h)
    set_text(size,"depth",{"L":1,"RGB":3,"RGBA":4}[image_mode])
    set_text(root,"filename",Path(output_image).name)
    set_text(root,"path",str(output_image))
    set_text(root,"folder",Path(output_image).parent.name)
    if provenance:
        previous = root.find("fspg_augmentation")
        if previous is not None:
            root.remove(previous)
        metadata = ET.SubElement(root,"fspg_augmentation")
        for key,value in provenance.items():
            set_text(metadata,key,value)
    return ET.tostring(root,encoding="utf-8",xml_declaration=True)


def collect_sources(real_dir, xml_dir, expected, hbb_convention, angle_unit):
    images = file_index(real_dir,IMAGE_SUFFIXES)
    annotations = file_index(xml_dir,{".xml"})
    if len(images) != expected:
        raise ValueError(f"Expected {expected} original images, found {len(images)}. Input must contain originals only; use --expected_originals to change the declared count")
    missing = set(images) - set(annotations)
    if missing:
        raise ValueError(f"Missing XML for {len(missing)} images, e.g. {sorted(missing)[:5]}")
    sources, seen = [], {}
    for key,path in sorted(images.items()):
        if "__aug_" in path.stem.casefold():
            raise ValueError(f"Old augmentation found: {path.name}; supply the original pool")
        image = load_image(path)
        signature = image_signature(image)
        if signature in seen:
            raise ValueError(f"Content-identical originals: {seen[signature]} and {path}; resolve duplicates before splitting")
        seen[signature] = path
        xml = annotations[key]
        xml_bytes = xml.read_bytes()
        if ET.fromstring(xml_bytes).find("fspg_augmentation") is not None:
            raise ValueError(f"Input XML is already marked as augmented/exported: {xml}")
        try:
            transform_xml(xml_bytes,image.width,image.height,"identity",path,image.mode,
                          hbb_convention,angle_unit)
        except Exception as error:
            raise ValueError(f"Invalid annotation {xml}: {error}") from error
        sources.append(Source(path,xml,image.width,image.height,signature,xml_bytes))
    return sources, len(set(annotations)-set(images))


def build_dataset(args):
    dataset_root = Path(args.dataset_root).expanduser().resolve() if args.dataset_root else None
    real_dir = Path(args.real_dir).expanduser().resolve() if args.real_dir else (dataset_root / "realSAR" if dataset_root else None)
    xml_dir = Path(args.xml_dir).expanduser().resolve() if args.xml_dir else (dataset_root / "Annotations" if dataset_root else None)
    if real_dir is None or xml_dir is None:
        raise ValueError("Supply --dataset_root, or both --real_dir and --xml_dir")
    output = Path(args.output_dir).expanduser().resolve()
    for path in (real_dir,xml_dir):
        if output == path or path in output.parents or output in path.parents:
            raise ValueError("Output must be separate from the input image/XML directories")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Output already contains files: {output}; choose a new directory")
    if min(args.expected_originals,args.target_total) <= 0 or min(args.val_count,args.test_count) < 0:
        raise ValueError("Counts must be positive (validation/test counts may be zero)")
    if args.val_count + args.test_count >= args.expected_originals:
        raise ValueError("At least one original must remain in the training group")
    if args.target_total < args.expected_originals:
        raise ValueError("target_total cannot discard original images")
    sources, extra_xml = collect_sources(real_dir,xml_dir,args.expected_originals,
                                         args.hbb_convention,args.angle_unit)
    rng = random.Random(args.seed)
    rng.shuffle(sources)
    groups = {"val":sources[:args.val_count],
              "test":sources[args.val_count:args.val_count+args.test_count],
              "train":sources[args.val_count+args.test_count:]}
    added = args.target_total - len(sources)
    if added > len(groups["train"]) * len(OPERATIONS):
        raise ValueError("Target exceeds the number of unique configured geometric variants of training originals")
    print(f"Originals: {len(sources)}; paired XML: {len(sources)}; extra XML ignored: {extra_xml}")
    print(f"Train: {len(groups['train'])} original + {added} augmented = {len(groups['train'])+added}")
    print(f"Val: {len(groups['val'])} original; Test: {len(groups['test'])} original; Total: {args.target_total}")
    print(f"OBB input: {args.angle_unit}; OBB output: radians; HBB: {args.hbb_convention}")
    print("Operations: hflip/vflip/rot90/rot180/rot270; no resizing, interpolation, or photometric changes")
    if args.dry_run:
        print("Dry run complete; no output dataset was written")
        return None

    output.parent.mkdir(parents=True,exist_ok=True)
    records = []
    seen = {source.signature for source in sources}
    with tempfile.TemporaryDirectory(prefix=output.name+".building-",dir=output.parent) as temporary:
        stage = Path(temporary)/"dataset"
        for split in ("train","val","test"):
            (stage/"realSAR"/split).mkdir(parents=True)
        (stage/"Annotations").mkdir()
        (stage/"ImageSets"/"Main").mkdir(parents=True)

        def write_sample(source, split, operation, image=None):
            original = operation == "identity"
            name = source.image.name if original else f"{source.source_id}__aug_{operation}.png"
            relative = Path("realSAR")/split/name
            image_path = stage/relative
            if original:
                shutil.copy2(source.image,image_path)
                image = load_image(image_path)
            else:
                image.save(image_path,format="PNG")
                reloaded = load_image(image_path)
                if image_signature(reloaded) != image_signature(image):
                    raise RuntimeError(f"PNG pixels changed during export: {name}")
            provenance = {"source_id":source.source_id,"operation":operation,"split":split,
                          "source_image":str(source.image),"obb_angle_unit":"radians",
                          "hbb_convention":args.hbb_convention}
            xml_data = transform_xml(source.xml_bytes,source.width,source.height,operation,
                                      output/relative,image.mode,args.hbb_convention,
                                      args.angle_unit,provenance)
            xml_relative = Path("Annotations")/(Path(name).stem+".xml")
            (stage/xml_relative).write_bytes(xml_data)
            records.append({"sample_id":Path(name).stem,"source_id":source.source_id,
                            "split":split,"operation":operation,"is_augmented":not original,
                            "image":relative.as_posix(),"annotation":xml_relative.as_posix(),
                            "width":image.width,"height":image.height,
                            "source_image":str(source.image),"source_xml":str(source.xml),
                            "pixel_sha256":image_signature(image)})

        for split in ("train","val","test"):
            for source in sorted(groups[split],key=lambda item:item.source_id.casefold()):
                write_sample(source,split,"identity")

        # Round-robin source sampling balances descendants across training originals.
        # Skip symmetric/no-op variants or duplicates rather than counting them twice.
        operation_orders = {source.source_id:rng.sample(list(OPERATIONS),len(OPERATIONS))
                            for source in groups["train"]}
        written = 0
        for round_index in range(len(OPERATIONS)):
            candidates = list(groups["train"])
            rng.shuffle(candidates)
            for source in candidates:
                if written == added:
                    break
                operation = operation_orders[source.source_id][round_index]
                original_image = load_image(source.image)
                image = apply_geometry(original_image,operation)
                signature = image_signature(image)
                if signature in seen:
                    continue
                if image.histogram() != original_image.histogram():
                    raise RuntimeError(f"Intensity histogram changed: {source.image.name}/{operation}")
                seen.add(signature)
                write_sample(source,"train",operation,image)
                written += 1
            if written == added:
                break
        if written != added:
            raise ValueError(f"Only {written}/{added} distinct augmented images available; many originals are geometrically symmetric")

        counts = dict(Counter(record["split"] for record in records))
        lineage = {}
        for record in records:
            lineage.setdefault(record["source_id"],set()).add(record["split"])
        if len(records) != args.target_total or any(len(value)!=1 for value in lineage.values()):
            raise RuntimeError("Output count or source-group disjointness check failed")
        for split in ("train","val","test"):
            split_records = sorted((record for record in records if record["split"]==split),key=lambda item:item["sample_id"])
            (stage/"ImageSets"/"Main"/(split+".txt")).write_text(
                "".join(record["sample_id"]+"\n" for record in split_records),encoding="utf-8")
        with (stage/"augmentation_manifest.csv").open("w",encoding="utf-8",newline="") as handle:
            writer = csv.DictWriter(handle,fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        with (stage/"augmentation_manifest.jsonl").open("w",encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record,ensure_ascii=False)+"\n")
        summary = {"original_count":len(sources),"augmented_count":added,"total":len(records),
                   "split_counts":{split:counts.get(split,0) for split in ("train","val","test")},
                   "seed":args.seed,"operations":dict(Counter(record["operation"] for record in records)),
                   "input_real_dir":str(real_dir),"input_xml_dir":str(xml_dir),
                   "hbb_convention":args.hbb_convention,"obb_input_angle_unit":args.angle_unit,
                   "obb_output_angle_unit":"radians","photometric_augmentation":False,
                   "image_interpolation":False,"source_groups_disjoint":True,
                   "validation_and_test_originals_only":True,
                   "next_step":"Regenerate spatial/frequency priors; fit normalization and GLCM statistics on the new training split only."}
        (stage/"augmentation_summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf-8")
        if output.exists():
            output.rmdir()  # Only an already-verified empty output directory is allowed.
        stage.rename(output)
    print(f"Complete: {output}")
    print(json.dumps(summary["split_counts"],ensure_ascii=False))
    print("Annotations: one XML per image; see augmentation_manifest.csv for source lineage")
    return summary


def parser():
    result = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    result.add_argument("--dataset_root",help="Source root containing realSAR/ and Annotations/; old split subdirectories are searched recursively")
    result.add_argument("--real_dir",help="Override the original RealSAR directory")
    result.add_argument("--xml_dir","--annotation_dir",dest="xml_dir",help="Override the original XML directory")
    result.add_argument("--output_dir",required=True,help="New output dataset root; existing nonempty directories are refused")
    result.add_argument("--expected_originals",type=int,default=470)
    result.add_argument("--target_total",type=int,default=700)
    result.add_argument("--val_count",type=int,default=100)
    result.add_argument("--test_count",type=int,default=100)
    result.add_argument("--seed",type=int,default=2026)
    result.add_argument("--angle_unit",choices=("radians","degrees"),default="radians",
                        help="Input robndbox angle unit; output always uses radians for FSPG-SAR compatibility")
    result.add_argument("--hbb_convention",choices=("half_open","inclusive","voc1"),default="half_open",
                        help="half_open: zero-based [xmin,xmax), matching fspg_prior.py; inclusive: zero-based pixel endpoints; voc1: one-based inclusive")
    result.add_argument("--dry_run",action="store_true",help="Validate all 470 image/XML pairs and print counts without writing a dataset")
    return result


def main():
    try:
        build_dataset(parser().parse_args())
    except (OSError,ValueError,ET.ParseError) as error:
        print(f"ERROR: {error}",file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
