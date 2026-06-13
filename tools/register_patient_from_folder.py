#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import uuid
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.recognizer import FaceRecognizer
from database.face_db import FaceDatabase
from utils.config_loader import ConfigLoader


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
PATIENT_ROLES = {"隔离患者", "出院限制期患者"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Register one patient from a folder of face photos.")
    parser.add_argument("--folder", default="data/import/mine", help="Folder containing face photos.")
    parser.add_argument("--name", default="潘泓仪", help="Registered person name.")
    parser.add_argument("--role", default="隔离患者", choices=sorted(PATIENT_ROLES), help="Patient role.")
    parser.add_argument("--config", default="config.yaml", help="Project config path.")
    parser.add_argument("--quality-threshold", type=float, default=0.42, help="Minimum accepted face quality.")
    parser.add_argument("--det-size", type=int, default=320, help="InsightFace detection input size for import photos.")
    parser.add_argument("--replace-existing", action="store_true", help="Delete existing personnel with the same name first.")
    parser.add_argument("--radionuclide", default=None, help="Radiation profile radionuclide.")
    parser.add_argument("--activity-mbq", type=float, default=None, help="Administered activity in MBq.")
    parser.add_argument("--attenuation-factor", type=float, default=None, help="Dose attenuation factor.")
    return parser.parse_args()


def image_paths(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def copy_samples(paths: list[Path], save_dir: Path, name: str) -> list[str]:
    save_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    prefix = "".join(ch for ch in name if ch.isalnum() or ch in "_-") or "patient"
    for src in paths:
        dst = save_dir / f"{prefix}_{uuid.uuid4().hex}{src.suffix.lower()}"
        shutil.copy2(src, dst)
        copied.append(str(dst))
    return copied


def delete_existing_by_name(db: FaceDatabase, name: str, data_dir: Path) -> list[int]:
    deleted = []
    registered_root = (data_dir / "registered_faces").resolve()
    for person in db.get_all_personnel():
        if person.get("name") != name:
            continue
        person_id = int(person["id"])
        paths = db.get_person_file_paths(person_id)
        db.delete_person(person_id)
        deleted.append(person_id)
        for path in paths:
            try:
                p = Path(path).resolve()
                if registered_root in p.parents and p.exists():
                    p.unlink()
            except OSError:
                pass
    return deleted


def main() -> int:
    args = parse_args()
    config = ConfigLoader(args.config).load()
    data_dir = Path(config["system"].get("data_dir", "data"))
    db = FaceDatabase(str(data_dir / "face_database.db"))

    folder = Path(args.folder)
    if not folder.is_absolute():
        folder = ROOT / folder
    paths = image_paths(folder)
    if not paths:
        print(json.dumps({"success": False, "error": f"没有找到图片: {folder}"}, ensure_ascii=False))
        return 2

    images = []
    valid_paths = []
    for path in paths:
        img = cv2.imread(str(path))
        if img is None:
            print(f"[skip] 无法读取图片: {path}")
            continue
        images.append(img)
        valid_paths.append(path)
    if not images:
        print(json.dumps({"success": False, "error": "图片都无法读取"}, ensure_ascii=False))
        return 2

    if args.replace_existing:
        deleted = delete_existing_by_name(db, args.name, data_dir)
        if deleted:
            print(f"[replace] deleted existing person ids: {deleted}")

    rec_cfg = config.get("recognition", {})
    recognizer = FaceRecognizer(
        model_name=rec_cfg.get("model", "buffalo_l"),
        ctx_id=-1,
        db=db,
        quality_threshold=float(rec_cfg.get("quality_threshold", 0.62)),
        face_size_min=int(rec_cfg.get("face_size_min", 40)),
        det_size=args.det_size,
    )

    copied_paths = copy_samples(valid_paths, data_dir / "registered_faces", args.name)
    radiation_cfg = config.get("radiation", {})
    radiation_profile = {
        "radionuclide": args.radionuclide or radiation_cfg.get("default_radionuclide", "I-131"),
        "administered_activity_mbq": args.activity_mbq
        if args.activity_mbq is not None
        else radiation_cfg.get("default_activity_mbq", 5550),
        "attenuation_factor": args.attenuation_factor
        if args.attenuation_factor is not None
        else radiation_cfg.get("attenuation_factor", 1.0),
        "profile_status": "active",
        "confidence_level": "medium",
        "notes": f"Imported from {folder}",
    }

    result = recognizer.register_faces(
        name=args.name,
        role=args.role,
        images=images,
        photo_paths=copied_paths,
        radiation_profile=radiation_profile,
        quality_threshold=args.quality_threshold,
    )
    if not result.get("success"):
        for path in copied_paths:
            try:
                os.remove(path)
            except OSError:
                pass
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 1

    print(json.dumps({"success": True, "name": args.name, "role": args.role, **result}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
