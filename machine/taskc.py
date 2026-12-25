"""Compile a line-oriented task into TSM v1 bytecode. Python is only used at build time."""

import argparse
import ast
import keyword
from pathlib import Path
import re


def varint(n: int) -> bytes:
    out = bytearray()
    while n >= 128:
        out.append(128 | (n & 127))
        n >>= 7
    out.append(n)
    return bytes(out)


def string(s: str) -> bytes:
    raw = s.encode("utf-8")
    if len(raw) > 2048:
        raise ValueError("text exceeds 2048 bytes")
    return varint(len(raw)) + raw


def literal(node) -> bytes:
    neg = isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub)
    leaf = node.operand if neg else node
    if not isinstance(leaf, ast.Constant):
        raise ValueError("expected a literal")
    v = leaf.value
    if type(v) is int:
        v = -v if neg else v
        if not -(1 << 63) <= v < 1 << 63:
            raise ValueError("integer outside signed 64-bit range")
        return b"\x02" + varint((v << 1) ^ (v >> 63))
    if not neg and isinstance(v, bool):
        return bytes([int(v)])
    if not neg and isinstance(v, str):
        return b"\x03" + string(v)
    raise ValueError("expected integer, boolean or text literal")


def lookup(args) -> bytes:
    if not 2 <= len(args) <= 66 or not all(isinstance(x, ast.Constant) for x in args):
        raise ValueError("expected lookup(filename, links, up to 64 exclusions) with literal arguments")
    name, links, *ignored = [x.value for x in args]
    if type(links) is not int or not 0 <= links <= 16:
        raise ValueError("lookup links must be an integer in 0..16")
    for s in [name, *ignored]:
        if (not isinstance(s, str) or len(s) > 96 or ".." in s
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*\.txt", s)):
            raise ValueError("expected a plain .txt filename")
    return b"\x05" + string(name) + varint(links) + varint(len(ignored)) + b"".join(map(string, ignored))


def compile_source(text: str) -> bytes:
    symbols, initial, updates = {}, {}, {}
    emit = None
    count = 0

    def expr(node, depth=1):
        nonlocal count
        count += 1
        if depth > 24 or count > 128:
            raise ValueError("program exceeds depth 24 or 128 nodes")
        if isinstance(node, (ast.Constant, ast.UnaryOp)):
            return literal(node)
        if isinstance(node, ast.Name):
            if node.id not in symbols:
                raise ValueError(f"undeclared variable {node.id}")
            return b"\x04" + varint(symbols[node.id])
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mult)):
            tag = 6 if isinstance(node.op, ast.Add) else 7
            return bytes([tag, 2]) + expr(node.left, depth + 1) + expr(node.right, depth + 1)
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.Eq, ast.Lt)):
            tag = 9 if isinstance(node.ops[0], ast.Eq) else 10
            return bytes([tag]) + expr(node.left, depth + 1) + expr(node.comparators[0], depth + 1)
        if isinstance(node, ast.IfExp):
            return b"\x0b" + b"".join(expr(x, depth + 1) for x in (node.test, node.body, node.orelse))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            if node.func.id == "unchanged":
                keys = [x.id for x in node.args if isinstance(x, ast.Name)]
                if (not 1 <= len(keys) <= 64 or len(set(keys)) != len(node.args)
                        or any(k not in symbols or k in initial for k in keys)):
                    raise ValueError("unchanged needs 1..64 distinct input names")
                return b"\x0c" + varint(len(keys)) + b"".join(varint(symbols[k]) for k in keys)
            if node.func.id == "lookup":
                return lookup(node.args)
            if node.func.id == "join" and node.args:
                return b"\x08" + varint(len(node.args)) + b"".join(expr(x, depth + 1) for x in node.args)
        raise ValueError("unsupported expression")

    # Resolve declarations before encoding, so mutually dependent next rules are legal.
    line = 1
    try:
        for line, raw in enumerate(text.splitlines(), 1):
            raw = raw.strip()
            if not raw or raw.startswith("#"):
                continue
            fields = raw.split(None, 1)
            if len(fields) != 2:
                raise ValueError("expected a declaration or expression")
            statement, body = fields
            if statement == "emit":
                if emit:
                    raise ValueError("duplicate emit")
                emit = line, body
                continue
            if statement == "input":
                names = [s.strip() for s in body.split(",")]
            elif statement in ("state", "next"):
                name, _, rhs = body.partition("=")
                name = name.strip()
                if not rhs.strip():
                    raise ValueError("expected name = expression")
                if statement == "next":
                    if name in updates:
                        raise ValueError(f"duplicate next rule for {name}")
                    updates[name] = line, rhs.strip()
                    continue
                initial[name] = line, rhs.strip()
                names = [name]
            else:
                raise ValueError(f"unknown statement {statement}")
            for name in names:
                if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,95}", name) or keyword.iskeyword(name):
                    raise ValueError(f"invalid name {name!r}")
                if name in symbols or len(symbols) >= 1024:
                    raise ValueError(f"duplicate name or symbol limit reached for {name}")
                symbols[name] = len(symbols)

        if not emit:
            raise ValueError("missing emit")
        out = bytearray(b"TSM\x01" + varint(len(symbols)) + b"".join(map(string, symbols)))
        for group, encode in ((initial, literal), (updates, expr)):
            out.extend(varint(len(group)))
            for name, (line, rhs) in group.items():
                if name not in initial:
                    raise ValueError(f"next requires a state named {name}")
                if name not in updates:
                    raise ValueError(f"missing next rule for {name}")
                out.extend(varint(symbols[name]))
                out.extend(encode(ast.parse(rhs, mode="eval").body))
        line, rhs = emit
        out.extend(expr(ast.parse(rhs, mode="eval").body))
        return bytes(out)
    except (RecursionError, SyntaxError, ValueError) as exc:
        reason = exc.msg if isinstance(exc, SyntaxError) else str(exc)
        raise ValueError(f"line {line}: {reason}") from None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("-o", "--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.output.exists() and args.output.samefile(args.source):
            parser.error("output would overwrite the source file")
        args.output.write_bytes(compile_source(args.source.read_text(encoding="utf-8")))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
