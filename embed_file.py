"""Make the embeddings somewhere else (another Gemini key, another computer, Colab), then import them.

  1. on the app:      python ingest.py --export chunks.jsonl        (the chunks that still need a vector)
  2. on any machine:  python embed_file.py chunks.jsonl vectors.jsonl   (needs GEMINI_API_KEY, LLM_PROVIDER=gemini, same EMBED_MODEL/EMBED_DIMS)
  3. on the app:      python ingest.py --import vectors.jsonl

embed_file.py paces itself with the same EMBED_* limits as ingest.py and can be stopped and restarted: finished keys are skipped."""
import json
import sys
import time
from pathlib import Path

from config import get_settings
from embeddings import make_embedder
from llm import LLMError


def main() -> int:
    if len(sys.argv) != 3:
        sys.exit("usage: python embed_file.py chunks.jsonl vectors.jsonl")
    s = get_settings()
    if s.provider != "gemini":
        sys.exit("Set LLM_PROVIDER=gemini and GEMINI_API_KEY first (the fake embedder cannot be imported).")
    emb = make_embedder(s)
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    rows = [json.loads(x) for x in src.read_text(encoding="utf-8").splitlines() if x.strip()]
    done = set()
    if dst.exists():
        done = {json.loads(x)["key"] for x in dst.read_text(encoding="utf-8").splitlines() if x.strip()}
    todo = [r for r in rows if r["key"] not in done]
    print(f"{len(rows)} chunks, {len(done)} already done, {len(todo)} to do. Model {emb.name}")
    i = 0
    retries = 0
    while i < len(todo):
        group, tokens = [], 0
        for r in todo[i:i + s.embed_batch_size]:
            t = len(r["text"]) // 3 + 10
            if group and tokens + t > s.embed_batch_tokens:
                break
            group.append(r)
            tokens += t
        try:
            vecs = emb.embed([r["text"] for r in group], "document")
        except LLMError as exc:
            if exc.status == 429 and retries < 3:
                retries += 1
                wait = s.embed_pause_seconds * retries
                print(f"  rate limit: waiting {wait}s then retrying ({retries}/3)", flush=True)
                time.sleep(wait)
                continue
            print(f"STOPPED: {exc}\nRun the same command again later; finished chunks are kept.")
            return 1
        retries = 0
        with open(dst, "a", encoding="utf-8") as f:
            for r, v in zip(group, vecs):
                f.write(json.dumps({"key": r["key"], "model": emb.name, "vec": v}) + "\n")
        i += len(group)
        print(f"  {len(done) + i}/{len(rows)} done", flush=True)
        if i < len(todo):
            time.sleep(s.embed_pause_seconds)
    print("Finished. Now run on the app:  python ingest.py --import " + str(dst))
    return 0


if __name__ == "__main__":
    sys.exit(main())
