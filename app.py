"""AgriPrice AI chat interface: Gradio UI with a CLI fallback.
Owner: VISHAL SINGH TOMAR
Flow per message: NLU -> dialogue manager -> (price engine -> response generator).
Clarification and rejection messages are shown directly from the dialogue
decision. The pipeline (and any model inside it) is built once per process;
only the small ChatSession object is per user session.
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass
from typing import Callable

from src.response_generator import DISCLAIMER, generate_response
from src.schemas import DialogueDecision, DialogueState, NLUResult, PriceRecord

logger = logging.getLogger(__name__)

SAMPLE_QUERIES = [
    "What is the price of Grade A tomato in Pune?",
    "Compare Grade A tomato prices in Pune and Nashik",
    "What about Mumbai?",
    "Tomato price",
    "Actually, Grade B onion in Pune",
]
SAFE_ERROR = ("Sorry, something went wrong while processing that request. "
              "Please rephrase it or press Reset.")
INVALID_REQUEST = ("I could not look up prices for those details. Please check "
                   "the crop, grade, market and unit, then try again.")
EMPTY_INPUT = "Please type a question about produce prices."


@dataclass
class Pipeline:
    """The four pipeline stages as plain callables, injected so they can be mocked."""
    nlu: Callable[[str, DialogueState], NLUResult]
    dialogue: Callable[[NLUResult, DialogueState], DialogueDecision]
    price_lookup: Callable[[DialogueState], list[PriceRecord]]
    generate: Callable[[DialogueState, list[PriceRecord]], str] = generate_response


class ChatSession:
    """Per-user conversation: dialogue state plus chat history."""

    def __init__(self, pipeline: Pipeline):
        self.pipeline = pipeline
        self.reset()

    def reset(self) -> None:
        self.state = DialogueState()
        self.history: list[tuple[str, str]] = []

    def handle(self, text: str) -> str:
        text = (text or "").strip()
        if not text:
            return EMPTY_INPUT
        try:
            reply = self._run(text)
        except Exception:  # never show a traceback to the user
            logger.exception("Pipeline failure")
            reply = SAFE_ERROR
        self.history.append((text, reply))
        return reply

    def _run(self, text: str) -> str:
        p = self.pipeline
        nlu_result = p.nlu(text, self.state)
        decision = p.dialogue(nlu_result, self.state)
        self.state = decision.state
        if decision.action in ("clarify", "reject"):
            return decision.message or SAFE_ERROR
        if decision.action == "query":
            try:
                records = p.price_lookup(decision.state)
            except ValueError:  # engine rejects malformed input; show a clear message
                logger.warning("Price engine rejected the query", exc_info=True)
                return INVALID_REQUEST
            return p.generate(decision.state, records)
        logger.error("Unknown dialogue action: %r", decision.action)
        return SAFE_ERROR

    def messages(self) -> list[dict]:
        out: list[dict] = []
        for user, bot in self.history:
            out.append({"role": "user", "content": user})
            out.append({"role": "assistant", "content": bot})
        return out

    def save_transcript(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"state": asdict(self.state), "turns": [
                {"user": u, "assistant": a} for u, a in self.history]},
                fh, indent=2, ensure_ascii=False)


def build_live_pipeline() -> Pipeline:
    """Wire the real modules (needs feature/nlu, dialogue and price-engine merged).

    Each class is created once per process. NLU() loads the Qwen model, so it
    must not be created per message or per session.
    """
    from src.dialogue_manager import DialogueManager
    from src.nlu import NLU
    from src.price_engine import PriceEngine

    nlu = NLU()
    dialogue = DialogueManager()
    engine = PriceEngine()  # verify constructor defaults against the merged code
    return Pipeline(nlu=nlu.parse, dialogue=dialogue.update, price_lookup=engine.query)


def build_mock_pipeline() -> Pipeline:
    from tests.mock_pipeline import mock_dialogue, mock_nlu, mock_price_lookup
    return Pipeline(mock_nlu, mock_dialogue, mock_price_lookup)


def build_gradio_app(pipeline: Pipeline, mock: bool = False):
    import gradio as gr

    banner = f"**{DISCLAIMER}**"
    if mock:
        banner += "\n\n**MOCK MODE: mocked NLU, dialogue and price modules, not live integration.**"

    with gr.Blocks(title="AgriPrice AI") as demo:
        gr.Markdown("# AgriPrice AI: Produce Market Price Assistant")
        gr.Markdown(banner)
        try:
            chatbot = gr.Chatbot(type="messages", height=420)
        except TypeError:  # newer Gradio where messages is the only format
            chatbot = gr.Chatbot(height=420)
        box = gr.Textbox(placeholder="Ask about a produce price...", show_label=False)
        with gr.Row():
            send = gr.Button("Send", variant="primary")
            clear = gr.Button("Reset conversation")
        gr.Examples(examples=SAMPLE_QUERIES, inputs=box, label="Sample queries")
        session = gr.State(lambda: ChatSession(pipeline))

        def on_send(text, sess):
            sess.handle(text)
            return "", sess.messages(), sess

        def on_reset(sess):
            sess.reset()
            return "", [], sess

        box.submit(on_send, [box, session], [box, chatbot, session])
        send.click(on_send, [box, session], [box, chatbot, session])
        clear.click(on_reset, [session], [box, chatbot, session])
    return demo


def run_cli(pipeline: Pipeline, mock: bool = False) -> None:
    print("AgriPrice AI (CLI). Type :reset to clear context, :quit to exit.")
    print(DISCLAIMER)
    if mock:
        print("MOCK MODE: mocked modules, not live integration.")
    session = ChatSession(pipeline)
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text == ":quit":
            break
        if text == ":reset":
            session.reset()
            print("bot> Conversation reset.")
            continue
        print("bot> " + session.handle(text) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="AgriPrice AI chat interface")
    parser.add_argument("--cli", action="store_true", help="use the terminal instead of Gradio")
    parser.add_argument("--mock", action="store_true", help="use mocked pipeline modules")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    pipeline = build_mock_pipeline() if args.mock else build_live_pipeline()

    if not args.cli:
        try:
            demo = build_gradio_app(pipeline, mock=args.mock)
        except ImportError:
            print("Gradio is not installed; falling back to CLI.")
        else:
            # share=False: no public link without course permission.
            demo.launch(server_name="0.0.0.0", server_port=args.port, share=False)
            return
    run_cli(pipeline, mock=args.mock)


if __name__ == "__main__":
    main()