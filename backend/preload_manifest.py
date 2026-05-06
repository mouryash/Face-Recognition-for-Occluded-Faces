"""Preload authorized people from a JSON manifest into the current FaceGuard DB.

Usage:
  python backend/preload_manifest.py --manifest database/preload_manifest.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from main import BASE_DIR, DB_PATH, build_embedding_from_image, db_conn, ensure_registered_category


def resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        path = BASE_DIR / path
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, help="Path to preload manifest JSON")
    args = parser.parse_args()

    manifest_path = resolve_path(args.manifest)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    persons = payload.get("persons", [])
    if not persons:
        print("No persons found in manifest.")
        return

    conn = db_conn()
    inserted = 0
    updated = 0
    skipped = 0

    with conn:
        category_id = ensure_registered_category(conn)
        for item in persons:
            full_name = str(item["full_name"]).strip()
            unique_id = str(item["unique_id"]).strip()
            image_path = resolve_path(str(item["image_path"]).strip())
            embedding_path_raw = item.get("embedding_path")
            embedding_path = resolve_path(str(embedding_path_raw).strip()) if embedding_path_raw else image_path.with_name("embedding.npy")

            if not image_path.exists():
                print(f"Skipping '{full_name}': image missing at {image_path}")
                skipped += 1
                continue

            if not embedding_path.exists():
                emb = build_embedding_from_image(image_path)
                if emb is None:
                    print(f"Skipping '{full_name}': could not generate embedding from {image_path}")
                    skipped += 1
                    continue
                embedding_path.parent.mkdir(parents=True, exist_ok=True)
                np.save(str(embedding_path), emb.astype(np.float32))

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
                        (full_name, str(embedding_path), str(image_path), unique_id),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE persons
                        SET full_name = ?, category_id = ?, embedding_path = ?, image_path = ?
                        WHERE unique_id = ?
                        """,
                        (full_name, category_id, str(embedding_path), str(image_path), unique_id),
                    )
                updated += 1
            else:
                if category_id is None:
                    conn.execute(
                        """
                        INSERT INTO persons (full_name, unique_id, embedding_path, image_path)
                        VALUES (?, ?, ?, ?)
                        """,
                        (full_name, unique_id, str(embedding_path), str(image_path)),
                    )
                else:
                    conn.execute(
                        """
                        INSERT INTO persons (full_name, unique_id, category_id, embedding_path, image_path)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (full_name, unique_id, category_id, str(embedding_path), str(image_path)),
                    )
                inserted += 1

    conn.close()
    print(f"Preload complete. Inserted {inserted} new persons, updated {updated}, skipped {skipped}.")


if __name__ == "__main__":
    main()
