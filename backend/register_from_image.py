"""Register or update one authorized person from a single image.

Usage:
  python backend/register_from_image.py --name "Rahul Kumar" --id EMP002 --image "C:\path\to\photo.jpg"
"""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import numpy as np

from main import BASE_DIR, build_embedding_from_image, db_conn, ensure_registered_category


REGISTERED_ROOT = BASE_DIR / "database" / "registered_people"


def slugify(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", value.strip())
    cleaned = cleaned.strip("_").lower()
    return cleaned or "person"


def resolve_input_image(raw_path: str) -> Path:
    image_path = Path(raw_path).expanduser()
    if not image_path.is_absolute():
        image_path = (Path.cwd() / image_path).resolve()
    return image_path


def register_person(full_name: str, unique_id: str, image_path: Path) -> tuple[Path, Path, str]:
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    person_dir = REGISTERED_ROOT / f"{slugify(unique_id)}_{slugify(full_name)}"
    person_dir.mkdir(parents=True, exist_ok=True)

    target_image_path = person_dir / image_path.name
    shutil.copy2(image_path, target_image_path)

    embedding = build_embedding_from_image(target_image_path)
    if embedding is None:
        raise ValueError(f"Could not generate embedding from image: {target_image_path}")

    embedding_path = person_dir / "embedding.npy"
    np.save(str(embedding_path), embedding.astype(np.float32))

    conn = db_conn()
    with conn:
        category_id = ensure_registered_category(conn)
        exists = conn.execute(
            "SELECT person_id FROM persons WHERE unique_id = ?",
            (unique_id,),
        ).fetchone()

        if exists:
            if category_id is None:
                conn.execute(
                    """
                    UPDATE persons
                    SET full_name = ?, embedding_path = ?, image_path = ?
                    WHERE unique_id = ?
                    """,
                    (full_name, str(embedding_path), str(target_image_path), unique_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE persons
                    SET full_name = ?, category_id = ?, embedding_path = ?, image_path = ?
                    WHERE unique_id = ?
                    """,
                    (full_name, category_id, str(embedding_path), str(target_image_path), unique_id),
                )
            action = "updated"
        else:
            if category_id is None:
                conn.execute(
                    """
                    INSERT INTO persons (full_name, unique_id, embedding_path, image_path)
                    VALUES (?, ?, ?, ?)
                    """,
                    (full_name, unique_id, str(embedding_path), str(target_image_path)),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO persons (full_name, unique_id, category_id, embedding_path, image_path)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (full_name, unique_id, category_id, str(embedding_path), str(target_image_path)),
                )
            action = "inserted"
    conn.close()

    return target_image_path, embedding_path, action


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Full name for the person")
    parser.add_argument("--id", required=True, help="Unique ID for the person")
    parser.add_argument("--image", required=True, help="Path to the source image")
    args = parser.parse_args()

    full_name = args.name.strip()
    unique_id = args.id.strip()
    image_path = resolve_input_image(args.image)

    target_image_path, embedding_path, action = register_person(full_name, unique_id, image_path)
    print(f"Person {action}: {full_name} ({unique_id})")
    print(f"Saved image: {target_image_path}")
    print(f"Saved embedding: {embedding_path}")


if __name__ == "__main__":
    main()
