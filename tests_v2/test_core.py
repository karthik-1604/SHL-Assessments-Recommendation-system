import csv

from v2.catalog import load_catalog, load_labels, norm_query, slug
from v2.metrics import ap_at_k, ceiling_recall, recall_at_k
from v2.query_parser import validate
from v2.retrieval import rrf, tokenize


def test_slug_ignores_host_path_variants():
    a = "https://www.shl.com/solutions/products/product-catalog/view/java-8-new/"
    b = "https://www.shl.com/products/product-catalog/view/java-8-new"
    assert slug(a) == slug(b) == "java-8-new"


def test_labels_multiline_queries_and_dedup(tmp_path):
    p = tmp_path / "labels.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["Query", "Assessment_url"])
        w.writerow(["Line one\nline  two", "https://x.com/view/a/"])
        w.writerow(["Line one\nline  two", "https://x.com/solutions/view/a"])
        w.writerow(["Line one\nline  two", "https://x.com/view/b/"])
    labels = load_labels(p)
    assert labels == {norm_query("Line one line two"): ["a", "b"]}


def test_metrics():
    gold = ["a", "b", "c", "d"]
    assert recall_at_k(["a", "x", "c"], gold) == 0.5
    assert recall_at_k(["a"] * 3, gold) == 0.25
    assert abs(ap_at_k(["a", "x", "c"], gold) - (1 + 2 / 3) / 4) < 1e-9
    assert ceiling_recall(gold, {"a", "b", "c"}) == 0.75


def test_rrf_prefers_items_in_many_lists():
    assert rrf([["a", "b"], ["b", "c"], ["b"]])[0] == "b"


def test_tokenize_keeps_cpp_and_drops_stopwords():
    assert tokenize("Hiring a C++ developer for the team") == ["c++", "developer", "team"]


def test_validate_cleans_llm_output():
    out = validate({"role": "Dev", "job_levels": ["Graduate", "Wizard"], "max_duration_minutes": "40",
                    "needs": [{"what": "Java", "test_type": "k", "priority": 5}, {"what": ""}],
                    "search_queries": []}, ["Graduate", "Manager"])
    assert out["job_levels"] == ["Graduate"]
    assert out["max_duration_minutes"] == 40
    assert out["needs"] == [{"what": "Java", "test_type": "K", "priority": 2}]
    assert out["search_queries"] == ["Java"]


def test_catalog_loads_with_unique_ids():
    cat = load_catalog()
    ids = [c["id"] for c in cat]
    assert len(ids) == len(set(ids)) and len(ids) > 300
