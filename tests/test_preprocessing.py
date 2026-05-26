from src.preprocessing import clean_text, normalize_label, join_document_text


def test_clean_text_removes_stop_words_and_digits():
    assert clean_text("The Cat 123 is running, and the DOG is here!") == "cat running dog here"


def test_normalize_label_uses_first_valid_tag():
    assert normalize_label(["History", "Books"]) == "history"


def test_join_document_text_handles_none():
    assert join_document_text("Title", None) == "Title."
