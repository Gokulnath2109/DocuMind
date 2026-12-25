"""P1.2.1 deterministic regression tests for equation-aware keyword tokenization and BM25."""

from app.core.keyword_search import extract_query_terms, score_bm25, tokenize_keywords
from app.core.metadata_retrieval import _meaningful_terms


def test_tokenization_of_suffixed_and_unsuffixed_equations() -> None:
    assert tokenize_keywords("10.16") == ["10.16"]
    assert tokenize_keywords("10.16a") == ["10.16a"]
    assert tokenize_keywords("10.16b") == ["10.16b"]
    assert tokenize_keywords("10.16c") == ["10.16c"]
    assert tokenize_keywords("10.13") == ["10.13"]

    assert extract_query_terms("10.16a 10.16b 10.16c") == ["10.16a", "10.16b", "10.16c"]
    assert _meaningful_terms("Equation (10.16a)") == {"equation", "10.16a"}


def test_stopword_filtering_preserves_equation_suffixes() -> None:
    # 'a' is a stopword, but '10.16a' must stay intact and not be split or dropped
    tokens = tokenize_keywords("Explain a model with (10.16a) in detail")
    assert "a" not in tokens
    assert "10.16a" in tokens
    assert tokens.count("10.16a") == 1


def test_exact_suffix_matching_in_bm25() -> None:
    docs = [
        ("doc-a", "Mean update pi_m = 1/n sum w_i^(m) (10.16a)"),
        ("doc-b", "Mean update mu_m = sum w_i^(m) x_i (10.16b)"),
        ("doc-c", "Covariance update Sigma_m = sum w_i^(m) (10.16c)"),
    ]
    scores_b = score_bm25(tokenize_keywords("Equation (10.16b)"), docs)
    assert "doc-b" in scores_b
    assert scores_b["doc-b"] > scores_b.get("doc-a", 0.0)
    assert scores_b["doc-b"] > scores_b.get("doc-c", 0.0)

    # Pure suffix-only query must not match other suffixes
    scores_only_b = score_bm25(tokenize_keywords("10.16b"), docs)
    assert set(scores_only_b.keys()) == {"doc-b"}

    scores_only_a = score_bm25(tokenize_keywords("10.16a"), docs)
    assert set(scores_only_a.keys()) == {"doc-a"}


def test_unsuffixed_identifier_compatibility_in_bm25() -> None:
    docs = [
        ("doc-a", "Update equation (10.16a) for weights"),
        ("doc-b", "Update equation (10.16b) for means"),
        ("doc-other", "Unrelated section on linear regression"),
    ]
    scores = score_bm25(tokenize_keywords("10.16"), docs)
    assert "doc-a" in scores
    assert "doc-b" in scores
    assert "doc-other" not in scores


def test_multiple_equation_identifiers_in_one_query() -> None:
    q = "Explain Equations (10.13), (10.14), (10.15), (10.16a), (10.16b), and (10.16c)."
    tokens = tokenize_keywords(q)
    for ident in ("10.13", "10.14", "10.15", "10.16a", "10.16b", "10.16c"):
        assert ident in tokens
        assert tokens.count(ident) == 1
    assert "a" not in tokens


def test_query_combining_equations_with_method_and_algorithm() -> None:
    q = "Explain Method 10.3, Algorithm 10.3, and Equation (10.16a) in Section 10.2."
    terms = extract_query_terms(q)
    assert terms == [
        "Explain",
        "Method",
        "10.3",
        "Algorithm",
        "10.3",
        "Equation",
        "10.16a",
        "Section",
        "10.2",
    ]
    lower_tokens = tokenize_keywords(q)
    assert lower_tokens == [
        "explain",
        "method",
        "10.3",
        "algorithm",
        "10.3",
        "equation",
        "10.16a",
        "section",
        "10.2",
    ]


def test_ordinary_english_tokenization_unchanged() -> None:
    q = "How does the Expectation-Maximization algorithm work in a Gaussian Mixture Model?"
    assert tokenize_keywords(q) == [
        "how",
        "does",
        "expectation",
        "maximization",
        "algorithm",
        "work",
        "gaussian",
        "mixture",
        "model",
    ]
    # Dotted number adjacent to a word must not swallow the word's leading letter
    assert tokenize_keywords("10.16and") == ["10.16"]


def test_bm25_indexing_and_query_tokenization_compatible_normalization() -> None:
    docs = [
        ("c1", "Equation (10.16A) defines the mixture weights."),
        ("c2", "Equation (10.16B) defines the cluster means."),
    ]
    scores = score_bm25(tokenize_keywords("10.16a"), docs)
    assert set(scores.keys()) == {"c1"}
