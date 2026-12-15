import inspect

import src.phase2_pos_crosswalk_assessment as crosswalk


def test_crosswalk_report_uses_active_audit_and_never_references_inactive_lexicon() -> None:
    source = inspect.getsource(crosswalk)
    assert "URDU_REFERENCE" not in source
    summary = crosswalk.crosswalk_summary(crosswalk.read_audit())
    assert summary["records"] == 48
    assert summary["compatible_rows"] + summary["review_required_rows"] == 48


def test_crosswalk_marks_unsafe_categories_review_required() -> None:
    compatibility = crosswalk.load_compatibility()
    assert compatibility["DET"] == "REVIEW_REQUIRED"
    assert compatibility["OTHER"] == "REVIEW_REQUIRED"
