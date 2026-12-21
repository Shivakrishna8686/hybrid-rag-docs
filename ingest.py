import json
import os
import re
import sqlite3
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DOCS_DIR = Path("./docs").resolve()
DB_PATH = Path("./data/rag.db").resolve()
EMBED_MODEL = os.environ.get("EMBED_MODEL", "gemini-embedding-2")
CHUNK_SIZE = 400
CHUNK_OVERLAP = 80


def split_markdown(file_name: str, text: str) -> list[dict]:
    """Split markdown by headings, then sliding-window any long section."""
    sections = re.split(r"(?m)^(?=#{1,3}\s+)", text)
    chunks = []
    for sec in sections:
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.splitlines()
        heading = lines[0].lstrip("#").strip() if lines[0].startswith("#") else "General"
        body = sec

        start = 0
        while start < len(body):
            piece = body[start : start + CHUNK_SIZE].strip()
            if len(piece) >= 20:
                chunks.append({
                    "source": file_name,
                    "section": heading,
                    "text": piece,
                })
            if start + CHUNK_SIZE >= len(body):
                break
            start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def init_db(conn: sqlite3.Connection) -> None:
    conn.execute("DROP TABLE IF EXISTS chunks")
    conn.execute(
        """
        CREATE TABLE chunks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source TEXT NOT NULL,
            section TEXT NOT NULL,
            text TEXT NOT NULL,
            embedding_json TEXT NOT NULL
        )
        """
    )


def main():
    client = OpenAI()
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)

    all_chunks = []
    for md in sorted(DOCS_DIR.glob("*.md")):
        content = md.read_text(encoding="utf-8")
        all_chunks.extend(split_markdown(md.name, content))

    print(f"Found {len(all_chunks)} chunks across {DOCS_DIR.name}/")

    with sqlite3.connect(DB_PATH) as conn:
        init_db(conn)
        for i, ch in enumerate(all_chunks, start=1):
            # Embed one chunk at a time to avoid batch indexing quirks on OpenAI-compat endpoints
            resp = client.embeddings.create(
                model=EMBED_MODEL,
                input=ch["text"],
            )
            vec = resp.data[0].embedding
            conn.execute(
                "INSERT INTO chunks (source, section, text, embedding_json) VALUES (?, ?, ?, ?)",
                (ch["source"], ch["section"], ch["text"], json.dumps(vec)),
            )
            print(f"  [{i}/{len(all_chunks)}] embedded {ch['source']} -> {ch['section']} ({len(vec)} dims)")

    print(f"Saved index to {DB_PATH}")


if __name__ == "__main__":
    main()