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

# The colors mean the same as in the README figures: yellow is evidence, pink is a refusal.
CSS = """
.gradio-container {--ink: #1b2550; --soft: #5a648a; --rule: #cdd5ea; --desk: #e7edfb; --mark: #ffd93b; --no: #ff86a5; --on-mark: #1b2550; --link: #2f5fe0;
  --serif: Charter, "Bitstream Charter", Georgia, Cambria, "Times New Roman", serif;
  width: 100% !important; max-width: 1280px !important; margin: 0 auto !important; padding: 20px clamp(0px, 4vw - 14px, 28px) !important}
.dark .gradio-container, .gradio-container.dark {--ink: #e9edfb; --soft: #a4aece; --rule: #35405e; --desk: #161f36; --link: #8aa9ff}
#title h1 {margin: 0; font: 700 30px/1.2 var(--serif); letter-spacing: -.01em; color: var(--ink)}
#title p {margin: 4px 0 0; color: var(--soft)}
.gradio-container .html-container {padding: 0 !important}
/* The question sits on a full-width band; the answer below it stays on white. */
#desk {background: var(--desk); box-shadow: 0 0 0 100vmax var(--desk); clip-path: inset(-120px -100vmax 0); padding: 4px 0 22px; gap: 12px}
#desk .gallery-item {background: var(--body-background-fill); border-color: var(--rule)}
#top {align-items: flex-end; margin-bottom: 6px} #top .form {gap: 24px; border: 0; background: none; box-shadow: none}
#person, #mode {min-height: 0; padding: 0 !important; border: 0 !important; background: none !important; overflow: visible}
#question, #question *:not(textarea):not(input) {border: 0 !important; background: none !important; box-shadow: none !important}
.reach {margin: 0; font-size: 13.5px; color: var(--soft)}
#question textarea, #question input {font: 22px/1.4 var(--serif) !important; padding: 12px 2px !important; color: var(--ink);
  background: none !important; border: 0 !important; border-bottom: 3px solid var(--link) !important; border-radius: 0 !important; box-shadow: none !important}
#question textarea:focus, #question input:focus {border-bottom-color: var(--ink) !important}
#ask {align-self: flex-end; border-radius: 3px; font-weight: 700}
.pane {min-height: 460px; border: 0 !important; background: none !important}
#answer.pane:not(.pane .pane) {padding: 22px 12px 22px 0 !important} #source.pane:not(.pane .pane) {padding: 22px !important; background: var(--desk) !important; border-radius: 0 0 6px 6px}
#source.pane:has(.hint):not(.pane .pane) {background: none !important; border-left: 1px solid var(--rule) !important; border-radius: 0}
.pane .pane {padding: 0 !important; background: none !important}
.pane p {margin: 0 0 12px} .pane h4 {margin: 26px 0 4px; font-size: 14px; color: var(--ink)}
.answer {font: 19px/1.62 var(--serif); color: var(--ink)}
.refusal {font: 19px/1.55 var(--serif); color: var(--ink)}
.hint, .where {color: var(--soft)}
.status {display: flex; gap: 12px; align-items: center; margin-bottom: 16px; font-size: 14px}
.badge {padding: 3px 10px; font-weight: 700; color: var(--on-mark); background: var(--mark); border: 1.5px solid var(--mark)}
.badge.low {background: none; color: var(--ink); border-style: dashed} .badge.refused {background: var(--no); border-color: var(--no)}
button.cite {min-width: 21px; height: 21px; margin: 0 1px 0 3px; padding: 0 5px; border: 0; border-radius: 0; background: var(--mark);
  color: var(--on-mark); font: 700 13px/21px system-ui, sans-serif; cursor: pointer; vertical-align: 2px}
button.cite:hover {outline: 2px solid var(--ink)}
button.source {display: grid; grid-template-columns: 21px 1fr; gap: 12px; width: 100%; text-align: left; padding: 12px 8px 12px 0;
  border: 0; border-top: 1px solid var(--rule); border-radius: 0; background: none; cursor: pointer; color: var(--ink); font-size: 14.5px; line-height: 1.45}
button.source:hover b {text-decoration: underline} button.source.open {background: var(--desk); box-shadow: -8px 0 0 var(--desk)}
.num {height: 21px; font: 700 13px/21px system-ui, sans-serif; text-align: center; background: var(--mark); color: var(--on-mark)}
button.cite:focus-visible, button.source:focus-visible {outline: 2px solid var(--link); outline-offset: 2px}
.where, .snippet {display: block; font-size: 13px} .status .where {display: inline; font-size: 14px}
.source-head {margin-bottom: 14px; line-height: 1.45; color: var(--ink)} .source-head b {font: 700 18px/1.35 var(--serif)}
.source-head a {display: inline-block; margin: 4px 0 0 !important; padding: 0 !important; font-size: 13.5px; color: var(--link)}
.page {position: relative; background: #fff} .page img {display: block; width: 100%}
.page i {position: absolute; background: var(--mark); mix-blend-mode: multiply; opacity: .8}
.pane blockquote {margin: 0; padding: 18px 20px; border: 0; background: var(--body-background-fill); color: var(--ink); font: 17px/1.6 var(--serif)}
.pane blockquote p {display: inline; background: var(--mark); color: var(--on-mark); box-decoration-break: clone; -webkit-box-decoration-break: clone}
@media (max-width: 760px) {
  #panes {flex-direction: column} #panes > * {width: 100%; min-width: 0 !important}
  .pane {min-height: 0}
}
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
        with gr.Column(elem_id="desk"):
            with gr.Row(elem_id="top"):
                gr.HTML("<h1>Paper RAG</h1><p>Answers that cite the page, from documents you are allowed to read.</p>",
                        elem_id="title", scale=2)
                person = gr.Dropdown(people(), value=ANONYMOUS, label="Ask as", scale=2, filterable=False,
                                     elem_id="person")
                mode = gr.Radio([ANSWER, SEARCH], value=ANSWER, label="Mode", scale=1, elem_id="mode")
            reach = gr.HTML(lambda: views.reach_html(auth.ANONYMOUS))
            with gr.Row(equal_height=True):
                question = gr.Textbox(show_label=False, placeholder="Ask about the papers or the internal documents",
                                      max_length=2000, scale=8, elem_id="question", container=False)
                go = gr.Button("Ask", variant="primary", scale=1, elem_id="ask")
            gr.Examples(EXAMPLES, question, label="Examples")
        with gr.Row(elem_id="panes"):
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
    theme = theme.set(body_text_color_subdued="#5a648a", body_text_color_subdued_dark="#a4aece",
                      body_background_fill="#ffffff", body_background_fill_dark="#0d1117",
                      button_primary_background_fill="#2f5fe0", button_primary_background_fill_hover="#244dbd",
                      button_primary_background_fill_dark="#8aa9ff", button_primary_background_fill_hover_dark="#adc3ff",
                      input_background_fill_dark="#0d1117", checkbox_label_background_fill_dark="#0d1117",
                      checkbox_label_background_fill_selected_dark="#0d1117", button_primary_text_color="#ffffff", button_primary_text_color_dark="#121a38")
    print("Loading the models ...", flush=True)
    modes.search("warm up", principals=auth.PUBLIC_ONLY)  # not logged; the first question is then fast
    return build().launch(server_name=HOST, server_port=port, share=False, ssr_mode=False, footer_links=[],
                          theme=theme, css=CSS, prevent_thread_lock=not block)
