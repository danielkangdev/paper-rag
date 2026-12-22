"""Gradio front end over the shared service layer.

This is a tool for the person running the index, like ``scirag ask --user <id>``: it
lists the local users and lets you ask as any of them, without their keys. For that
reason ``run`` only listens on this machine and has no option to change that. Remote
clients use the REST API or MCP, where identity comes from an API key.
"""

from __future__ import annotations

import gradio as gr

from .. import auth, runtime, service
from ..retrieval import modes
from . import views

IFACE = "ui"
HOST = "127.0.0.1"
ANONYMOUS = "anonymous"
ANSWER, SEARCH = "Answer", "Search only"

CSS = """
.gradio-container {width: 100% !important; max-width: 1200px !important; margin: 0 auto !important}
#title h1 {margin: 0; font-size: 26px} #title p {margin: 2px 0 0; color: var(--body-text-color-subdued)}
.pane:not(.pane .pane) {border: 1px solid var(--border-color-primary); border-radius: 10px; padding: 18px 20px !important;
  background: var(--block-background-fill); min-height: 460px}
.pane .pane {padding: 0 !important}
.pane p {margin: 0 0 10px; line-height: 1.6} .pane h4 {margin: 18px 0 8px; font-size: 13px}
.hint, .where, .reach {color: var(--body-text-color-subdued)} .reach {margin: 0; font-size: 13px}
.status {display: flex; gap: 10px; align-items: center; margin-bottom: 14px; font-size: 13px}
.badge {padding: 2px 10px; border-radius: 99px; font-weight: 600; color: #fff}
.badge.ok {background: #1a7f4b} .badge.low {background: #9a6700} .badge.refused {background: #b3403a}
button.cite {min-width: 20px; height: 20px; margin: 0 2px; padding: 0 5px; border-radius: 5px; border: 0;
  background: #257de0; color: #fff; font-size: 12px; font-weight: 600; cursor: pointer; vertical-align: 2px}
button.source {display: flex; gap: 10px; width: 100%; text-align: left; padding: 9px 11px; margin-bottom: 7px;
  border: 1px solid var(--border-color-primary); border-radius: 8px; background: transparent; cursor: pointer;
  color: var(--body-text-color); font-size: 13.5px; line-height: 1.45}
button.source:hover, button.source.open {border-color: #257de0; box-shadow: inset 3px 0 0 #257de0}
button.cite:focus-visible, button.source:focus-visible {outline: 2px solid #257de0; outline-offset: 2px}
.num {font-weight: 600; color: #257de0} .where, .snippet {display: block; font-size: 12.5px}
.status .where {display: inline} #person, #mode {min-height: 0}
.source-head {margin-bottom: 12px; line-height: 1.45} .source-head a {display: inline-block; margin: 0 !important; padding: 0 !important; font-size: 12.5px; color: #257de0}
.page {position: relative; border: 1px solid var(--border-color-primary)} .page img {display: block; width: 100%}
.page i {position: absolute; background: #ffd83d; mix-blend-mode: multiply; opacity: .55}
.pane blockquote {margin: 0; padding: 12px 16px; border-left: 3px solid #ffd83d}
"""

# Both the numbered citations and the source cards open the same viewer.
ON_CLICK = """
element.addEventListener('click', (e) => {
  const b = e.target.closest('[data-chunk]');
  if (!b) return;
  element.querySelectorAll('.source').forEach((s) => s.classList.toggle('open', s.dataset.chunk === b.dataset.chunk));
  trigger('click', {chunk: b.dataset.chunk});
});
"""

EXAMPLES = ["How does Self-RAG decide when to retrieve?",
            "What is the L5 salary band?",
            "What will the weather be in Boston tomorrow?"]


def who_is(name: str) -> auth.Identity:
    """The chosen person's identity. Never the unrestricted operator."""
    return auth.ANONYMOUS if name == ANONYMOUS else auth.identity_for_user(name)


def people() -> list[tuple[str, str]]:
    users = [u for u in runtime.sqlite_store().list_users() if not u["disabled"]]
    return [(ANONYMOUS, ANONYMOUS)] + [
        (f"{u['user_id']} ({', '.join(u['groups']) or 'no groups'})", u["user_id"]) for u in users]


def on_ask(question: str, name: str, mode: str) -> tuple[str, str]:
    question = (question or "").strip()
    if not question:
        return views.EMPTY_ANSWER, views.EMPTY_SOURCE
    who = who_is(name)
    if mode == SEARCH:
        out = views.search_html(service.search(question[:2000], top_k=5, who=who, interface=IFACE), who)
    else:
        out = views.answer_html(service.ask(question[:2000], who=who, interface=IFACE), who)
    return out, views.EMPTY_SOURCE


def on_person(name: str) -> tuple[str, str, str]:
    """Switching person clears the screen, so nothing stays from the previous one."""
    return views.reach_html(who_is(name)), views.EMPTY_ANSWER, views.EMPTY_SOURCE


def on_cite(name: str, evt: gr.EventData) -> str:
    return views.source_html(str(evt.chunk), who_is(name))


def build() -> gr.Blocks:
    with gr.Blocks(title="Paper RAG", analytics_enabled=False, fill_width=True) as demo:
        gr.HTML("<h1>Paper RAG</h1><p>Answers that cite the page, from documents you are allowed to read.</p>",
                elem_id="title")
        with gr.Row(equal_height=True):
            person = gr.Dropdown(people(), value=ANONYMOUS, label="Ask as", scale=2, filterable=False,
                                 elem_id="person")
            mode = gr.Radio([ANSWER, SEARCH], value=ANSWER, label="Mode", scale=1, elem_id="mode")
        reach = gr.HTML(lambda: views.reach_html(auth.ANONYMOUS))
        with gr.Row(equal_height=True):
            question = gr.Textbox(show_label=False, placeholder="Ask about the papers or the internal documents",
                                  max_length=2000, scale=8, elem_id="question", container=False)
            go = gr.Button("Ask", variant="primary", scale=1, elem_id="ask")
        gr.Examples(EXAMPLES, question, label="Examples")
        with gr.Row():
            answer = gr.HTML(views.EMPTY_ANSWER, scale=5, elem_classes="pane", elem_id="answer", js_on_load=ON_CLICK)
            source = gr.HTML(views.EMPTY_SOURCE, scale=6, elem_classes="pane", elem_id="source")

        hidden = {"api_visibility": "private"}
        asked = gr.on([go.click, question.submit], on_ask, [question, person, mode], [answer, source], **hidden)
        opened = answer.click(on_cite, person, source, **hidden)
        person.change(on_person, person, [reach, answer, source], cancels=[asked, opened], **hidden)
    return demo


def run(port: int = 7860, *, block: bool = True):
    """Serve on this machine only (see the module docstring)."""
    theme = gr.themes.Default(primary_hue="blue", font=["system-ui", "Segoe UI", "sans-serif"],
                              font_mono=["ui-monospace", "monospace"])  # system fonts: nothing fetched
    theme = theme.set(body_text_color_subdued="#5b6470", body_text_color_subdued_dark="#a3abb5",
                      button_primary_background_fill="#257de0", button_primary_background_fill_hover="#1d69c0")
    print("Loading the models ...", flush=True)
    modes.search("warm up", principals=auth.PUBLIC_ONLY)  # not logged; the first question is then fast
    return build().launch(server_name=HOST, server_port=port, share=False, ssr_mode=False, footer_links=[],
                          theme=theme, css=CSS, prevent_thread_lock=not block)
