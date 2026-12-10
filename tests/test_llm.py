import base64
import io
import json
import os
import stat
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from PIL import Image

from talk_notes.llm import (
    ADAPTERS,
    AnthropicLLM,
    ClaudeCodeLLM,
    CodexLLM,
    FakeLLM,
    LLMError,
    OllamaLLM,
    OpenAICompatLLM,
    make_llm,
)
from talk_notes.llm import anthropic_api as anthropic_module
from talk_notes.llm import ollama as ollama_module
from talk_notes.llm import openai_compat as openai_module

# --- registry ---------------------------------------------------------------------------------

def test_make_llm_returns_each_registered_backend():
    assert isinstance(make_llm("claude"), ClaudeCodeLLM)
    assert isinstance(make_llm("codex"), CodexLLM)
    assert isinstance(make_llm("ollama", "some-model"), OllamaLLM)
    assert isinstance(make_llm("anthropic"), AnthropicLLM)
    assert isinstance(make_llm("openai", "some-model"), OpenAICompatLLM)
    assert set(ADAPTERS) == {"anthropic", "claude", "codex", "ollama", "openai"}


def test_make_llm_rejects_unknown_backend():
    with pytest.raises(LLMError, match="unknown LLM backend 'gpt'"):
        make_llm("gpt")


# --- fake ---------------------------------------------------------------------------------------

def test_fake_returns_scripted_answers_and_records_calls(tmp_path):
    llm = FakeLLM(["one", LLMError("boom")])
    assert llm.ask("p1", [tmp_path / "a.txt"]) == "one"
    with pytest.raises(LLMError, match="boom"):
        llm.ask("p2")
    with pytest.raises(LLMError, match="no scripted answer"):
        llm.ask("p3")
    assert [c[0] for c in llm.calls] == ["p1", "p2", "p3"]
    assert llm.calls[0][1] == [tmp_path / "a.txt"]


# --- Claude Code ---------------------------------------------------------------------------------

def install_stub_cli(bin_dir: Path, name: str, body: str) -> None:
    """Put a Python script that runs as `name` on PATH: a shebang script on POSIX, a .cmd wrapper on Windows."""
    script = bin_dir / f"{name}.py"
    script.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    if os.name == "nt":
        (bin_dir / f"{name}.cmd").write_text(f'@"{sys.executable}" "{script}" %*\r\n@exit /b %errorlevel%\r\n')
    else:
        script.chmod(script.stat().st_mode | stat.S_IEXEC)
        script.rename(bin_dir / name)


@pytest.fixture
def stub_claude(tmp_path, monkeypatch):
    """A fake `claude` executable first on PATH. It records argv and cwd, then prints $STUB_OUT."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "claude-call.json"
    install_stub_cli(bin_dir, "claude", f"""
import json, os, sys
stdin = sys.stdin.buffer.read().decode("utf-8")
json.dump({{"argv": sys.argv[1:], "cwd": os.getcwd(), "stdin": stdin}}, open({str(log)!r}, "w"))
sys.stderr.write(os.environ.get("STUB_ERR", ""))
sys.stdout.buffer.write(os.environ.get("STUB_OUT", "answer").encode("utf-8"))
sys.exit(int(os.environ.get("STUB_RC", "0")))
""")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return lambda: json.loads(log.read_text())


def test_claude_runs_read_only_in_the_files_common_folder(tmp_path, stub_claude):
    talk = tmp_path / "talk"
    (talk / "slides").mkdir(parents=True)
    files = [talk / "talk.md", talk / "slides" / "slide_001.jpg"]
    for f in files:
        f.write_text("x")

    answer = ClaudeCodeLLM(model="opus").ask("Summarise.", files)

    call = stub_claude()
    assert answer == "answer"
    assert Path(call["cwd"]) == talk.resolve()
    assert call["argv"] == ["-p", "--allowedTools", "Read", "--model", "opus"]
    assert call["stdin"].startswith("Summarise.")
    assert "- talk.md\n- slides/slide_001.jpg" in call["stdin"]


def test_claude_passes_non_ascii_text_as_utf8(stub_claude, monkeypatch):
    monkeypatch.setenv("STUB_OUT", "Grüße → 日本語")
    assert ClaudeCodeLLM().ask("Zusammenfassung: “Ökonomie” – 東京") == "Grüße → 日本語"
    assert stub_claude()["stdin"] == "Zusammenfassung: “Ökonomie” – 東京"


@pytest.mark.parametrize(("env", "message"), [
    ({"STUB_RC": "3", "STUB_ERR": "rate limited"}, "exited with 3: rate limited"),
    ({"STUB_OUT": "  "}, "empty answer"),
])
def test_claude_failures_raise_llm_error(tmp_path, stub_claude, monkeypatch, env, message):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(LLMError, match=message):
        ClaudeCodeLLM().ask("hi")


def test_claude_missing_cli_raises_llm_error():
    with pytest.raises(LLMError, match="not found"):
        ClaudeCodeLLM(executable="claude-does-not-exist").ask("hi")


# --- Codex ---------------------------------------------------------------------------------------

@pytest.fixture
def stub_codex(tmp_path, monkeypatch):
    """A fake `codex` executable first on PATH. It records argv, cwd and stdin, then writes $STUB_OUT
    to the file given with -o (unless $STUB_NO_FILE is set)."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    log = tmp_path / "codex-call.json"
    install_stub_cli(bin_dir, "codex", f"""
import json, os, sys
args = sys.argv[1:]
stdin = sys.stdin.buffer.read().decode("utf-8")
json.dump({{"argv": args, "cwd": os.getcwd(), "stdin": stdin}}, open({str(log)!r}, "w"))
if not os.environ.get("STUB_NO_FILE"):
    open(args[args.index("-o") + 1], "w", encoding="utf-8").write(os.environ.get("STUB_OUT", "answer"))
sys.stderr.write(os.environ.get("STUB_ERR", ""))
sys.stdout.write("progress output that is not the answer")
sys.exit(int(os.environ.get("STUB_RC", "0")))
""")
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    return lambda: json.loads(log.read_text())


def test_codex_runs_read_only_in_the_files_common_folder(tmp_path, stub_codex):
    talk = tmp_path / "talk"
    (talk / "slides").mkdir(parents=True)
    files = [talk / "talk.md", talk / "slides" / "slide_001.jpg"]
    for f in files:
        f.write_text("x")

    answer = CodexLLM(model="gpt-test").ask("Summarise.", files)

    call = stub_codex()
    assert answer == "answer"
    assert Path(call["cwd"]) == talk.resolve()
    argv = call["argv"]
    assert argv[0] == "exec" and argv[-1] == "-"
    assert argv[argv.index("--sandbox") + 1] == "read-only"
    assert argv[argv.index("-C") + 1] == str(talk.resolve())
    assert argv[argv.index("--model") + 1] == "gpt-test"
    assert "--ephemeral" in argv
    assert call["stdin"].startswith("Summarise.")
    assert "- talk.md\n- slides/slide_001.jpg" in call["stdin"]


def test_codex_passes_non_ascii_text_as_utf8(stub_codex, monkeypatch):
    monkeypatch.setenv("STUB_OUT", "Grüße → 日本語")
    assert CodexLLM().ask("Zusammenfassung: “Ökonomie” – 東京") == "Grüße → 日本語"
    assert stub_codex()["stdin"] == "Zusammenfassung: “Ökonomie” – 東京"


@pytest.mark.parametrize(("env", "message"), [
    ({"STUB_RC": "3", "STUB_ERR": "not logged in"}, "exited with 3: not logged in"),
    ({"STUB_OUT": "  "}, "empty answer"),
    ({"STUB_NO_FILE": "1"}, "empty answer"),
])
def test_codex_failures_raise_llm_error(tmp_path, stub_codex, monkeypatch, env, message):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    with pytest.raises(LLMError, match=message):
        CodexLLM().ask("hi")


def test_codex_missing_cli_raises_llm_error():
    with pytest.raises(LLMError, match="not found"):
        CodexLLM(executable="codex-does-not-exist").ask("hi")


# --- Ollama ---------------------------------------------------------------------------------

class _OllamaStub:
    """A local HTTP server answering /api/chat like Ollama; records request bodies."""

    def __init__(self, answer: str = "ok"):
        self.requests: list[dict] = []
        self.done_reason = "stop"
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.requests.append(body)
                content = f"described {len(stub.requests)}" if body["messages"][0].get("images") and \
                    body["messages"][0]["content"] == ollama_module.DESCRIBE_PROMPT else stub.answer
                data = json.dumps({"message": {"content": content}, "done_reason": stub.done_reason}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.answer = answer
        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def ollama_stub():
    stub = _OllamaStub()
    yield stub
    stub.server.shutdown()


def _images(folder: Path, n: int, size=(64, 36)) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i in range(n):
        p = folder / f"slide_{i:03d}.jpg"
        Image.new("RGB", size, (i * 20 % 256, 100, 150)).save(p)
        paths.append(p)
    return paths


def test_ollama_sends_few_images_inline_with_their_names(tmp_path, ollama_stub):
    talk = tmp_path / "talk.md"
    talk.write_text("transcript")
    images = _images(tmp_path / "slides", 2)
    ollama_stub.answer = "<think>hmm</think> the answer"

    answer = OllamaLLM("m", ollama_stub.url).ask("Prompt.", [talk, *images])

    assert answer == "the answer"
    (request,) = ollama_stub.requests
    message = request["messages"][0]
    assert request["model"] == "m" and request["options"]["num_ctx"] == ollama_module.NUM_CTX
    assert message["content"].startswith("Prompt.")
    assert "--- File talk.md ---\ntranscript" in message["content"]
    assert "slides/slide_000.jpg, slides/slide_001.jpg" in message["content"]
    assert len(message["images"]) == 2


def test_ollama_describes_many_images_first_and_caches_descriptions(tmp_path, ollama_stub):
    talk = tmp_path / "talk.md"
    talk.write_text("transcript")
    images = _images(tmp_path / "slides", ollama_module.MAX_INLINE_IMAGES + 1)
    llm = OllamaLLM("m", ollama_stub.url)

    llm.ask("Prompt.", [talk, *images])
    limits = [(r["options"]["num_predict"], r["options"]["num_ctx"]) for r in ollama_stub.requests]
    assert limits == [(ollama_module.MAX_DESCRIPTION_TOKENS, ollama_module.DESCRIBE_NUM_CTX)] * len(images) + \
        [(ollama_module.MAX_ANSWER_TOKENS, ollama_module.NUM_CTX)]
    n_images = len(images)
    final = ollama_stub.requests[-1]["messages"][0]
    assert len(ollama_stub.requests) == n_images + 1
    assert "images" not in final
    assert "--- Image slides/slide_000.jpg (described) ---\ndescribed 1" in final["content"]

    llm.ask("Again.", [talk, *images])
    assert len(ollama_stub.requests) == n_images + 2  # descriptions came from the cache
    assert len(list((tmp_path / ollama_module.CACHE_DIR).glob("*.txt"))) == n_images


@pytest.mark.parametrize("n_images", [0, ollama_module.MAX_INLINE_IMAGES + 1])
def test_ollama_cut_off_answer_raises_llm_error_and_is_not_cached(tmp_path, ollama_stub, n_images):
    ollama_stub.done_reason = "length"
    with pytest.raises(LLMError, match="length limit"):
        OllamaLLM("m", ollama_stub.url).ask("Prompt.", _images(tmp_path / "slides", n_images))
    assert len(ollama_stub.requests) == 1
    assert not list((tmp_path / ollama_module.CACHE_DIR).glob("*.txt"))


def test_ollama_unreachable_raises_llm_error():
    with pytest.raises(LLMError, match="cannot reach Ollama"):
        OllamaLLM(url="http://127.0.0.1:9").ask("hi")


def test_ollama_downscales_large_images(tmp_path, ollama_stub):
    (image,) = _images(tmp_path, 1, size=(1920, 1080))
    OllamaLLM("m", ollama_stub.url).ask("Where are the slides?", [image])
    sent = ollama_stub.requests[0]["messages"][0]["images"][0]
    with Image.open(io.BytesIO(base64.b64decode(sent))) as im:
        assert im.size == (ollama_module.MAX_IMAGE_SIDE, 576)


def test_ollama_unreadable_image_raises_llm_error(tmp_path, ollama_stub):
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"not an image")
    with pytest.raises(LLMError, match="cannot read image"):
        OllamaLLM("m", ollama_stub.url).ask("hi", [bad])


# --- Claude API -----------------------------------------------------------------------------

class _AnthropicStub:
    """A local HTTP server answering /v1/messages with a streamed message; records requests."""

    def __init__(self):
        self.requests: list[dict] = []
        self.answer, self.stop_reason, self.status = "the answer", "end_turn", 200
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.requests.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()},
                                      "body": body})
                if stub.status != 200:
                    data = json.dumps({"type": "error", "error": {"type": "authentication_error",
                                                                 "message": "invalid x-api-key"}}).encode()
                    self.send_response(stub.status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                events = [
                    ("message_start", {"type": "message_start", "message": {
                        "id": "msg_1", "type": "message", "role": "assistant", "model": body["model"], "content": [],
                        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": 1, "output_tokens": 0}}}),
                    ("content_block_start", {"type": "content_block_start", "index": 0,
                                             "content_block": {"type": "text", "text": ""}}),
                    ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                             "delta": {"type": "text_delta", "text": stub.answer}}),
                    ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                    ("message_delta", {"type": "message_delta", "usage": {"output_tokens": 3},
                                       "delta": {"stop_reason": stub.stop_reason, "stop_sequence": None}}),
                    ("message_stop", {"type": "message_stop"}),
                ]
                data = "".join(f"event: {name}\ndata: {json.dumps(event)}\n\n" for name, event in events).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def anthropic_stub(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    stub = _AnthropicStub()
    yield stub
    stub.server.shutdown()


def test_anthropic_sends_files_and_downscaled_images_inline(tmp_path, anthropic_stub):
    talk = tmp_path / "talk.md"
    talk.write_text("# Talk", encoding="utf-8")
    images = _images(tmp_path / "slides", 2, size=(3000, 1500))
    answer = AnthropicLLM("m", base_url=anthropic_stub.url).ask("Prompt.", [talk, *images])

    assert answer == "the answer"
    (request,) = anthropic_stub.requests
    assert request["path"].startswith("/v1/messages")
    assert "test-key" in (request["headers"].get("x-api-key", "") + request["headers"].get("authorization", ""))
    assert anthropic_module.FALLBACK_BETA in request["headers"]["anthropic-beta"]
    body = request["body"]
    assert body["model"] == "m" and body["stream"] is True and body["fallbacks"] == "default"
    content = body["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "--- File talk.md ---\n# Talk"}
    assert content[1]["text"] == "Image slides/slide_000.jpg:"
    image = Image.open(io.BytesIO(base64.b64decode(content[2]["source"]["data"])))
    assert max(image.size) == anthropic_module.MAX_IMAGE_SIDE
    assert content[-1] == {"type": "text", "text": "Prompt."}
    assert body["output_config"] == {"effort": anthropic_module.EFFORT}


def test_anthropic_logs_tokens_and_cost(anthropic_stub, capsys):
    AnthropicLLM(base_url=anthropic_stub.url).ask("Prompt.")
    out = capsys.readouterr()
    assert f"{anthropic_module.DEFAULT_MODEL}, 1 input and 3 output tokens, about $0.00" in out.out + out.err


@pytest.mark.parametrize("stop_reason, message", [("refusal", "declined"), ("max_tokens", "token limit")])
def test_anthropic_unfinished_answer_raises_llm_error(anthropic_stub, stop_reason, message):
    anthropic_stub.stop_reason = stop_reason
    with pytest.raises(LLMError, match=message):
        AnthropicLLM(base_url=anthropic_stub.url).ask("Prompt.")


def test_anthropic_rejected_key_raises_llm_error(anthropic_stub):
    anthropic_stub.status = 401
    with pytest.raises(LLMError, match="ANTHROPIC_API_KEY"):
        AnthropicLLM(base_url=anthropic_stub.url).ask("Prompt.")
    assert len(anthropic_stub.requests) == 1  # no retries for a bad key


def test_anthropic_too_many_images_raises_before_sending(tmp_path, anthropic_stub):
    images = _images(tmp_path / "slides", anthropic_module.MAX_IMAGES + 1)
    with pytest.raises(LLMError, match="at most 100"):
        AnthropicLLM(base_url=anthropic_stub.url).ask("Prompt.", images)
    assert anthropic_stub.requests == []


# --- OpenAI-compatible API --------------------------------------------------------------------

class _OpenAIStub:
    """A local HTTP server answering /v1/chat/completions; records requests."""

    def __init__(self):
        self.requests: list[dict] = []
        self.answer, self.finish_reason, self.status, self.usage = "the answer", "stop", 200, None
        self.error = "Incorrect API key provided"
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.requests.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()},
                                      "body": body})
                if stub.status != 200:
                    data = {"error": {"message": stub.error, "type": "invalid_request_error"}}
                else:
                    data = {"model": body["model"], "choices": [{"index": 0, "finish_reason": stub.finish_reason,
                            "message": {"role": "assistant", "content": stub.answer}}]}
                    if stub.usage:
                        data["usage"] = stub.usage
                raw = json.dumps(data).encode()
                self.send_response(stub.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, *args):
                pass

        self.server = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def openai_stub(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    stub = _OpenAIStub()
    yield stub
    stub.server.shutdown()


def test_openai_sends_files_and_downscaled_images_inline(tmp_path, openai_stub):
    talk = tmp_path / "talk.md"
    talk.write_text("# Talk", encoding="utf-8")
    images = _images(tmp_path / "slides", 2, size=(3000, 1500))
    openai_stub.answer = "<think>hmm</think> the answer"

    answer = OpenAICompatLLM("m", openai_stub.url).ask("Prompt.", [talk, *images])

    assert answer == "the answer"
    (request,) = openai_stub.requests
    assert request["path"] == "/v1/chat/completions"
    assert request["headers"]["authorization"] == "Bearer test-key"
    body = request["body"]
    assert body["model"] == "m"
    content = body["messages"][0]["content"]
    assert content[0] == {"type": "text", "text": "--- File talk.md ---\n# Talk"}
    assert content[1] == {"type": "text", "text": "Image slides/slide_000.jpg:"}
    url = content[2]["image_url"]["url"]
    assert url.startswith("data:image/jpeg;base64,")
    image = Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1])))
    assert max(image.size) == openai_module.MAX_IMAGE_SIDE
    assert content[-1] == {"type": "text", "text": "Prompt."}


def test_openai_takes_the_url_from_the_environment_and_sends_no_key_without_one(openai_stub, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", openai_stub.url + "/")
    monkeypatch.delenv("OPENAI_API_KEY")
    llm = OpenAICompatLLM("m")
    assert llm.ask("Prompt.") == "the answer"
    assert "authorization" not in openai_stub.requests[0]["headers"]
    assert llm.name == "OpenAI-compatible API (m at 127.0.0.1)"


def test_openai_defaults_to_openais_api(monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    assert OpenAICompatLLM("m").url == openai_module.DEFAULT_URL


def test_openai_needs_a_model():
    with pytest.raises(LLMError, match="--llm-model"):
        OpenAICompatLLM()


def test_openai_logs_tokens_and_reported_cost(openai_stub, capsys):
    openai_stub.usage = {"prompt_tokens": 1200, "completion_tokens": 30, "cost": 0.0123}
    OpenAICompatLLM("m", openai_stub.url).ask("Prompt.")
    out = capsys.readouterr()
    assert "127.0.0.1: m, 1,200 input and 30 output tokens, $0.01" in out.out + out.err


@pytest.mark.parametrize("finish_reason, answer, message", [
    ("length", "partial", "output limit"), ("content_filter", "", "declined"), ("stop", "  ", "empty answer")])
def test_openai_unfinished_answer_raises_llm_error(openai_stub, finish_reason, answer, message):
    openai_stub.finish_reason, openai_stub.answer = finish_reason, answer
    with pytest.raises(LLMError, match=message):
        OpenAICompatLLM("m", openai_stub.url).ask("Prompt.")


def test_openai_rejected_key_raises_llm_error_with_the_servers_message(openai_stub):
    openai_stub.status = 401
    with pytest.raises(LLMError, match="OPENAI_API_KEY.*Incorrect API key provided"):
        OpenAICompatLLM("m", openai_stub.url).ask("Prompt.")


def test_openai_request_too_large_for_the_context_raises_context_length_error(openai_stub):
    from talk_notes.llm import ContextLengthError

    openai_stub.finish_reason, openai_stub.answer = "length", "partial"
    with pytest.raises(ContextLengthError, match="output limit"):
        OpenAICompatLLM("m", openai_stub.url).ask("Prompt.")

    openai_stub.status = 400
    openai_stub.error = "request (53303 tokens) exceeds the available context size (32768 tokens), try increasing it"
    with pytest.raises(ContextLengthError, match="53303"):
        OpenAICompatLLM("m", openai_stub.url).ask("Prompt.")


def test_named_providers_come_from_the_environment_with_their_own_keys(openai_stub, monkeypatch):
    from talk_notes.llm import backends, providers

    monkeypatch.setenv("TALK_NOTES_OPENAI_PROVIDERS", f"lemonade={openai_stub.url}/,\n  my-webui=https://ai.example/api")
    monkeypatch.setenv("MY_WEBUI_API_KEY", "webui-key")
    monkeypatch.setenv("LEMONADE_API_KEY", "lemon-key")
    named = providers()
    assert list(named) == ["lemonade", "my-webui"]
    assert named["my-webui"].url == "https://ai.example/api" and named["my-webui"].key == "webui-key"
    assert backends()[-2:] == ["lemonade", "my-webui"]
    llm = make_llm("lemonade", "qwen")
    assert llm.ask("Prompt.") == "the answer"
    assert openai_stub.requests[0]["headers"]["authorization"] == "Bearer lemon-key"
    assert llm.name == "OpenAI-compatible API (qwen at 127.0.0.1)"
    openai_stub.status = 401
    with pytest.raises(LLMError, match="LEMONADE_API_KEY"):
        llm.ask("Prompt.")


@pytest.mark.parametrize("value, message", [("lemonade", "name=http"), ("Lemon!=http://x", "name=http"),
                                            ("a=ftp://x", "name=http"), ("ollama=http://x", "already taken"),
                                            ("a=http://x,a=http://y", "already taken")])
def test_malformed_providers_raise_llm_error(monkeypatch, value, message):
    from talk_notes.llm import providers

    monkeypatch.setenv("TALK_NOTES_OPENAI_PROVIDERS", value)
    with pytest.raises(LLMError, match=message):
        providers()


def test_openai_unreachable_raises_llm_error():
    with pytest.raises(LLMError, match="cannot reach"):
        OpenAICompatLLM("m", "http://127.0.0.1:9/v1", timeout=5).ask("hi")
