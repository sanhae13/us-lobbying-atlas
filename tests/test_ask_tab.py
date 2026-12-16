"""The Ask tab asks the question that is in the box. Search and the API call are stubbed, so this
runs without the index or a key."""
import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402


def _app():
    import sys
    from pathlib import Path

    import pandas as pd
    import streamlit as st

    root = Path.cwd()
    sys.path[:0] = [str(root / "app"), str(root / "src")]
    import ask_tab
    from legmap import load, rag

    asked = st.session_state.setdefault("asked", [])
    rag.available = lambda: True
    ask_tab._warm = lambda: True
    ask_tab._issue_codes = lambda: {}
    load.bill_url = lambda b: ""
    hit = dict(kind="lobby", ref="F1", year=2020, text="A lobbying report.", bill_ids="")
    rag.search = lambda q, **kw: pd.DataFrame([hit])
    rag.expand = lambda hits, **kw: pd.DataFrame(columns=["bill_id", "title", "sponsor", "n_firms", "firms", "url"])

    def answer(q, srcs, api_key, model):
        asked.append(q)
        return dict(text=f"Answer to {q} [S1].", model=model, stop_reason="end_turn",
                    input_tokens=10, output_tokens=5)
    rag.answer = answer
    ask_tab.render_ask()


@pytest.fixture
def restore_modules():
    """_app() replaces functions on these modules in this process; put them back afterwards."""
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "app"), str(root / "src")]
    import ask_tab
    from legmap import load, rag
    saved = [(m, n, getattr(m, n)) for m, names in [
        (rag, ["available", "search", "expand", "answer"]), (ask_tab, ["_warm", "_issue_codes"]),
        (load, ["bill_url"])] for n in names]
    yield
    for m, n, f in saved:
        setattr(m, n, f)


def test_each_edit_asks_the_new_question(restore_modules):
    at = AppTest.from_function(_app, default_timeout=30).run()
    at.text_input[0].input("sk-test")
    for q in ["first question", "second question", "third question"]:
        at.text_area[0].input(q)
        at.button[0].click()
        at.run()
        assert at.text_area[0].value == q
    assert at.session_state["asked"] == ["first question", "second question", "third question"]
