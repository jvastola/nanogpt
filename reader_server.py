"""Serve the Nanochat project reader locally, with optional checkpoint drafts."""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading

import torch
from tokenizers import Tokenizer

from model import GPT, GPTConfig, KVCache
from prepare import END, EOT, THINK, TOOL_CALL, SPECIAL_TOKENS, RESERVED_TOKENS
from project_reader import Library, ROOT, PASTE_LIMIT, lookup, evaluate, draft_warning
from reader_tools import run_call
import action_policy
import guide_agent


class Reader:
    def __init__(self, checkpoint, device="cpu", *, agent_head=None):
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
        self.tok = Tokenizer.from_str(ckpt["tokenizer"])
        cfg = GPTConfig(**ckpt["config"])
        if self.tok.get_vocab_size() != cfg.vocab_size:
            raise ValueError("Checkpoint vocabulary differs from tokenizer")
        self.model = GPT(cfg)
        self.model.load_state_dict(ckpt["model"])
        self.model.to(device).eval()
        self.device = device
        self.capacity = cfg.block_size
        self.library = Library.guide()
        self.agent_head = action_policy.load(agent_head, checkpoint) if agent_head else None
        self.lock = threading.Lock()
        self.stop_ids = {self.tok.token_to_id(t) for t in SPECIAL_TOKENS + RESERVED_TOKENS}
        self.nontext_ids = sorted(self.stop_ids - {None, self.tok.token_to_id(END), self.tok.token_to_id(EOT)})
        self.info = dict(sources=sorted(self.library.sources), passages=len(self.library.rows),
                         context=self.capacity, checkpoint=Path(checkpoint).parent.name,
                         iteration=ckpt.get("iter"), parameters=self.model.num_params(),
                         paste_limit=PASTE_LIMIT, device=device, guide_lines=True, agent=self.agent_head is not None)

    def act(self, payload):
        if self.agent_head is None or not isinstance(payload, dict) or set(payload) != {"question"}:
            raise ValueError("Enable a local action head and provide one question.")
        request = guide_agent.extract(payload["question"])
        if request.veto:
            return guide_agent.execute(self.library, request, ("abstain", 0.))
        with self.lock:
            proposal = action_policy.predict(self, self.agent_head, [request])[0]
        routed = guide_agent.checked(request, proposal)
        result = guide_agent.execute(self.library, request, routed, self.agent_head["threshold"])
        if routed != proposal and result["status"] == "abstain":
            result["message"] = "The requested operation was unclear. No tools were used. Try one action at a time."
        return result

    def lines(self, payload):
        """Only a literal phrase or a line number. Never accept tool syntax over HTTP."""
        if not isinstance(payload, dict):
            raise ValueError("Expected guide lookup fields")
        source = payload.get("source", "")
        if not isinstance(source, str) or (source and source not in self.library.sources):
            raise ValueError("Unknown guide")
        if set(payload) == {"source", "line"} and source:
            line = payload["line"]
            if type(line) is not int or not 1 <= line <= 10_000_000:
                raise ValueError("Expected a positive line number")
            call = f"Read\nfile_path: {source}\noffset: {max(1, line - 3)}\nlimit: 12"
        elif set(payload) in ({"pattern"}, {"pattern", "source"}):
            pattern = payload["pattern"]
            if not isinstance(pattern, str) or pattern.splitlines() != [pattern]:
                raise ValueError("Expected a single line of text")
            call = "Grep\npattern: " + pattern + (f"\npath: {source}" if source else "")
        else:
            raise ValueError("Expected a phrase or a guide and line number")
        return run_call(call, docs=self.library.lines)

    @torch.inference_mode()
    def draft(self, prompt, budget, *, text_only=False):
        x = torch.tensor([self.tok.encode(prompt).ids], device=self.device)
        if x.size(1) + budget > self.capacity:
            raise ValueError("Prompt and reply exceed the model window")
        cache = KVCache(self.capacity)
        ids = []
        stop = "limit"
        for _ in range(budget):
            logits = self.model.decode_logits(x, cache)[:, -1, :]
            if not torch.isfinite(logits).all():
                raise ValueError("The checkpoint produced invalid logits")
            if text_only:
                # Offline diagnostic. Keep both legal stops and the same prompt and budget.
                logits[:, self.nontext_ids] = -torch.inf
            x = logits.argmax(-1, keepdim=True)
            token = x.item()
            if token in self.stop_ids:
                stop = {TOOL_CALL: "tool_call", THINK: "think", END: "end", EOT: "eot"}.get(
                    self.tok.id_to_token(token), "control")
                break
            ids.append(token)
        return dict(text=self.tok.decode(ids).strip(), tokens=len(ids), capped=len(ids) == budget, stop=stop)

    def query(self, payload, *, generate=False):
        fields = {"question", "source", "document", "reserve"}
        if not isinstance(payload, dict) or not set(payload) <= fields or "question" not in payload:
            raise ValueError("Expected a question and optional source, document and reply budget.")
        result = lookup(self.library, self.tok, self.capacity, **payload)
        if generate:
            if not any(hit["included"] for hit in result["matches"]):
                raise ValueError("No matching evidence fits. Try a different query or budget.")
            with self.lock:
                draft = self.draft(result["prompt"], result["reserve"])
            warning = draft_warning(draft, result["matches"])
            result["draft"] = {**draft, "warning": warning, "text": "" if warning else draft["text"]}
        return result

    def evaluate(self, cases):
        report = evaluate(self.library, self.tok, self.capacity, cases)
        drafts = dict(attempted=0, withheld=0, expected_phrase_visible=0)
        for case, result in zip(cases, report["details"], strict=True):
            if not case["source"]:
                continue
            payload = {"question": case["question"]}
            if not any(row["included"] for row in self.query(payload)["matches"]):
                continue
            draft = self.query(payload, generate=True)["draft"]
            drafts["attempted"] += 1
            drafts["withheld"] += int(bool(draft["warning"]))
            drafts["expected_phrase_visible"] += int(case["contains"] in " ".join(draft["text"].split()))
            result["draft_warning"] = draft["warning"]
        report["drafts"] = drafts
        return report


class Handler(BaseHTTPRequestHandler):
    """No path-based file server, remote clients, tool execution or question logging."""
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def send_data(self, status, data, content_type="application/json"):
        if isinstance(data, dict):
            data = json.dumps(data, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; object-src 'none'; "
                         "base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(data)

    def allowed(self):
        host = self.headers.get("Host")
        port = self.server.server_port
        return (host in {f"127.0.0.1:{port}", f"localhost:{port}"} and
                self.headers.get("Origin") in (None, f"http://{host}") and
                self.headers.get("Sec-Fetch-Site") in (None, "none", "same-origin"))

    def do_GET(self):
        if not self.allowed():
            return self.send_data(403, {"error": "Local requests only"})
        assets = {"/": ("index.html", "text/html"), "/reader.js": ("reader.js", "text/javascript"),
                  "/reader.css": ("reader.css", "text/css")}
        if self.path in assets:
            filename, mime = assets[self.path]
            return self.send_data(200, (ROOT / "reader" / filename).read_bytes(), mime)
        if self.path == "/api/status":
            return self.send_data(200, self.server.reader.info)
        return self.send_data(404, {"error": "Unknown resource"})

    def do_POST(self):
        if not self.allowed():
            return self.send_data(403, {"error": "Local requests only"})
        if self.path not in ("/api/search", "/api/draft", "/api/lines", "/api/agent"):
            return self.send_data(404, {"error": "Unknown resource"})
        if self.headers.get_content_type() != "application/json" or self.headers.get("Transfer-Encoding"):
            return self.send_data(415, {"error": "Send JSON with a content length"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 1_000_000:
                return self.send_data(413, {"error": "Request size outside allowed range"})
            data = json.loads(self.rfile.read(size).decode("utf-8"))
            # Never accept a raw inference prompt, arbitrary path or client-supplied matches.
            if self.path == "/api/agent":
                result = self.server.reader.act(data)
            elif self.path == "/api/lines":
                result = self.server.reader.lines(data)
            else:
                result = self.server.reader.query(data, generate=self.path == "/api/draft")
        except (UnicodeError, json.JSONDecodeError, RecursionError, OverflowError):
            return self.send_data(400, {"error": "Invalid JSON or text"})
        except ValueError as error:
            return self.send_data(400, {"error": str(error)})
        return self.send_data(200, result)


def serve(reader, port):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.reader = reader
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--agent-head", type=Path, help="Opt in to checked guide actions with a trained head")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument("--evaluate", action="store_true", help="score guide retrieval and draft checks, then exit")
    args = parser.parse_args()
    reader = Reader(args.checkpoint, args.device, agent_head=args.agent_head)
    if args.evaluate:
        cases = json.loads((ROOT / "recipebook/guide_questions.json").read_text())
        report = reader.evaluate(cases)
        print(json.dumps(report, indent=2))
        return
    with serve(reader, args.port) as server:
        print(f"Nanochat project reader at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
