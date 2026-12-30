from conftest import SETTINGS, VOCAB, make_store
from embeddings import HashEmbedder
from store import CatalogStore


def fresh(catalog):
    store = CatalogStore(":memory:", HashEmbedder(), VOCAB)
    return store, store.ingest_folder(catalog)


def test_ingest_loads_everything_once():
    store, report = fresh(SETTINGS.catalog_dir)
    assert not report["errors"] and report["embedded"] == store.stats()["chunks"] == store.stats()["vectors"]
    assert store.stats()["products"] == 8 and store.stats()["discontinued"] == 1
    again = store.ingest_folder(SETTINGS.catalog_dir)
    assert not again["added"] and again["embedded"] == 0 and len(again["unchanged"]) == 14


def test_adding_and_editing_one_file_touches_only_that_file(catalog_copy):
    store, _ = fresh(catalog_copy)
    v = store.catalog_version()
    (catalog_copy / "products" / "iron-18.md").write_text(
        "---\nid: iron-18\nname: Iron 18 mg\nstatus: active\nprice_inr: 299\nserving: 1 tablet\naddresses: [iron]\n"
        "diet_suitable: [vegan]\ningredients: [Iron bisglycinate 18 mg]\nintended_use: Iron support\n---\n## Description\nIron tablet.\n",
        encoding="utf-8")
    r = store.ingest_folder(catalog_copy)
    assert list(r["added"]) == ["products/iron-18.md"] and r["embedded"] == r["added"]["products/iron-18.md"]
    assert store.catalog_version() == v + 1 and [p["id"] for p in store.products_addressing("iron")] == ["iron-18"]
    f = catalog_copy / "products" / "zinc-15.md"
    f.write_text(f.read_text(encoding="utf-8").replace("price_inr: 229", "price_inr: 239"), encoding="utf-8")
    assert list(store.ingest_folder(catalog_copy)["added"]) == ["products/zinc-15.md"]
    assert store.get_products(["zinc-15"])[0]["price_inr"] == 239


def test_removed_file_is_forgotten(catalog_copy):
    store, _ = fresh(catalog_copy)
    (catalog_copy / "products" / "zinc-15.md").unlink()
    assert store.ingest_folder(catalog_copy)["removed"] == ["products/zinc-15.md"]
    assert store.products_addressing("zinc") == []


def test_bad_tag_is_rejected_and_old_version_kept(catalog_copy):
    store, _ = fresh(catalog_copy)
    f = catalog_copy / "products" / "b12-500.md"
    f.write_text(f.read_text(encoding="utf-8").replace("diet_suitable: [vegan]", "diet_suitable: [vegan, paleo]"), encoding="utf-8")
    r = store.ingest_folder(catalog_copy)
    assert "paleo" in r["errors"]["products/b12-500.md"] and not r["added"]
    assert store.get_products(["b12-500"])        # old version still there


def test_duplicate_id_and_missing_front_matter(catalog_copy):
    store, _ = fresh(catalog_copy)
    text = (catalog_copy / "products" / "zinc-15.md").read_text(encoding="utf-8")
    (catalog_copy / "products" / "copy.md").write_text(text, encoding="utf-8")
    (catalog_copy / "research" / "broken.md").write_text("no front matter here", encoding="utf-8")
    errors = store.ingest_folder(catalog_copy)["errors"]
    assert "already used" in errors["products/copy.md"] and "front-matter" in errors["research/broken.md"]


def test_discontinued_product_is_never_searchable_or_returned():
    store = make_store()
    assert "old-vitc" not in {p["id"] for p in store.all_active_products()}
    assert all("old-vitc" not in h["product_ids"] for h in store.search_chunks("vitamin c chewable", k=10))


def test_search_finds_relevant_text_and_respects_scope():
    store = make_store()
    top = store.search_chunks("vegan diet vitamin B12", k=3)
    assert "b12-500" in top[0]["product_ids"]
    only_research = store.search_chunks("iron", k=5, kinds=["research"], nutrients=["iron"])
    assert only_research and all(h["kind"] == "research" and "iron" in h["nutrients"] for h in only_research)
    assert store.search_products_by_goal("quantum teleportation", 5, 0.55) == []
    assert "whey-24" in {p["id"] for p in store.search_products_by_goal("build muscle with protein", 5, 0.55)}


def test_changing_embedding_model_re_embeds_everything():
    class Other(HashEmbedder):
        def __init__(self):
            super().__init__()
            self.name = "other-model"
    store = make_store()
    store.embedder = Other()
    assert store._embed_missing()["embedded"] == store.stats()["chunks"]


def test_table_rows_become_products_and_sync():
    store = CatalogStore(":memory:", HashEmbedder(), VOCAB)
    rows = [{"Product ID": "T-1", "Product Name": "Calcium 500", "Active": "yes", "Price": "Rs 1,299",
             "Nutrients": "Calcium; Vitamin D3", "Ingredients": "Calcium carbonate | Vitamin D3", "Description": "Bone support",
             "Allergens": "none", "Diet": "Vegetarian", "Caution": "Kidney Disease", "Min Age": "18"}]
    r = store.ingest_rows(rows)
    assert not r["errors"], r["errors"]
    p = store.all_active_products()[0]
    assert p["id"] == "t-1" and p["addresses"] == ["calcium", "vitamin_d"] and p["price_inr"] == 1299.0
    assert "vegan" not in p["diet_suitable"] and "non_vegetarian" in p["diet_suitable"]
    assert store.ingest_rows(rows)["unchanged"] == ["table/t-1"]
    bad = store.ingest_rows([{**rows[0], "Nutrients": "unobtainium"}])
    assert bad["errors"] and store.all_active_products()           # broken row: previous version kept
    assert store.ingest_rows([])["removed"] == ["table/t-1"]
    assert not store.all_active_products()


class FlakyEmbedder(HashEmbedder):
    """Fails with HTTP 429 for the first `fail` calls, and records how many texts each call got."""
    def __init__(self, fail=0, always=False):
        super().__init__()
        self.fail, self.always, self.calls = fail, always, []

    def embed(self, texts, kind):
        from llm import LLMError
        if self.fail > 0 or self.always:
            self.fail -= 1
            raise LLMError("HTTP 429: quota", 429)
        self.calls.append(len(texts))
        return super().embed(texts, kind)


def paced_store(embedder, **cfg):
    store = CatalogStore(":memory:", embedder, VOCAB)
    store.embed_cfg.update(batch=10, pause=120, budget=None, **cfg)
    store.sleeps = []
    store.sleep = store.sleeps.append               # record the waits instead of really waiting
    store.ingest_folder(SETTINGS.catalog_dir, embed=False)
    return store


def test_embeddings_go_out_in_small_groups_with_a_pause_between_them():
    emb = FlakyEmbedder()
    store = paced_store(emb)
    total = store.pending_embeddings()
    r = store.embed_pending()
    assert r == {"embedded": total, "remaining": 0, "stopped": ""}
    assert max(emb.calls) <= 10 and sum(emb.calls) == total
    assert store.sleeps == [120] * (len(emb.calls) - 1)          # one pause between groups, none after the last


def test_a_429_is_waited_out_and_retried_then_progress_is_kept():
    store = paced_store(FlakyEmbedder(fail=2))
    r = store.embed_pending()
    assert r["remaining"] == 0 and store.sleeps[:2] == [120, 240]  # waited 120s, then 240s, then it worked
    stuck = paced_store(FlakyEmbedder(always=True))
    r = stuck.embed_pending()
    assert r["embedded"] == 0 and r["remaining"] > 0 and "quota" in r["stopped"]
    assert stuck.stats()["chunks"] > 0                             # documents stay loaded; only vectors are missing


def test_interrupted_run_resumes_without_re_embedding_or_duplicates():
    emb = FlakyEmbedder()
    store = paced_store(emb, retries=0)
    total = store.pending_embeddings()
    real = emb.embed
    state = {"n": 0}
    def two_groups_then_429(texts, kind):
        state["n"] += 1
        if state["n"] > 2:
            from llm import LLMError
            raise LLMError("HTTP 429: quota", 429)
        return real(texts, kind)
    emb.embed = two_groups_then_429
    first = store.embed_pending()
    assert first["embedded"] == 20 and first["remaining"] == total - 20
    emb.embed = real
    second = store.embed_pending()
    assert second["embedded"] == total - 20 and second["remaining"] == 0
    assert store.stats()["vectors"] == total == store.db.execute("SELECT COUNT(DISTINCT chunk_id) FROM vectors").fetchone()[0]
    assert store.embed_pending()["embedded"] == 0                    # nothing left: nothing is sent again


def test_daily_budget_stops_cleanly_and_counts_usage():
    store = paced_store(FlakyEmbedder())
    store.embed_cfg["budget"] = 25
    r = store.embed_pending()
    assert r["embedded"] == 20 and r["remaining"] > 0 and "daily" in r["stopped"]   # 2 groups of 10; a third would pass 25
    assert store.embeddings_used_today() == 20


def test_vectors_made_elsewhere_can_be_exported_and_imported(tmp_path):
    import json
    import pytest
    from store import CatalogError
    store = paced_store(FlakyEmbedder())
    total = store.pending_embeddings()
    out = tmp_path / "chunks.jsonl"
    n = store.export_pending(out)
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert n == len(rows) and 0 < n <= total
    other = HashEmbedder()                                   # stands in for the other machine / key
    vec = tmp_path / "vectors.jsonl"
    vec.write_text("".join(json.dumps({"key": r["key"], "model": other.name, "vec": other.embed([r["text"]], "document")[0]}) + "\n"
                           for r in rows))
    r = store.import_vectors(vec)
    assert r["remaining"] == 0 and store.stats()["vectors"] == total
    assert store.export_pending(tmp_path / "again.jsonl") == 0       # nothing left to embed
    wrong = tmp_path / "wrong.jsonl"
    wrong.write_text(json.dumps({"key": "x", "model": "other-model:768", "vec": [0.1]}) + "\n")
    with pytest.raises(CatalogError):
        store.import_vectors(wrong)
