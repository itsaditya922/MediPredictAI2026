import streamlit as st
import common


def test_live_doctor_panel_is_hidden_before_login(monkeypatch):
    st.session_state["logged_in"] = False
    captured = {}

    def fake_markdown(html, unsafe_allow_html=False):
        captured["html"] = html

    monkeypatch.setattr(common.st, "markdown", fake_markdown)
    common.render_live_doctor_panel()

    assert captured == {}


def test_live_doctor_panel_is_rendered_after_login(monkeypatch):
    st.session_state["logged_in"] = True
    captured = {}

    def fake_markdown(html, unsafe_allow_html=False):
        captured["html"] = html

    monkeypatch.setattr(common.st, "markdown", fake_markdown)
    common.render_live_doctor_panel()

    assert "Dr. Aditya Kushwaha" in captured["html"]
    assert "Clinical availability" in captured["html"]
