//! A small controlled language for the Nanochat file experiment.
//! Reject unrecognized clauses instead of guessing a target from word order.
use crate::engine::{code, filename, Node, Op};
use serde_json::Value;

enum Request<'a> {
    Copy(&'a str),
    Read(&'a str, u8),
}

pub fn parse(prompt: &str) -> Option<Node> {
    let mut request = None;
    let mut ignore = Vec::new();
    let mut no_tools = false;
    let mut tool_spec = false;
    let prompt = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
    // An appended exclusion can follow an unpunctuated instruction.
    let prompt = prompt
        .replace(". Ignore ", " Ignore ")
        .replace(" Ignore ", ". Ignore ");
    for clause in prompt.strip_suffix('.').unwrap_or(&prompt).split(". ") {
        if let Some(name) = clause.strip_prefix("Ignore ") {
            if !filename(name) || ignore.len() == 64 {
                return None;
            }
            ignore.push(name.to_owned());
            continue;
        }
        match clause {
            "Use no tools" => {
                no_tools = true;
                continue;
            }
            "Tool: exec_command with cmd: cat FILE" => {
                tool_spec = true;
                continue;
            }
            "Reply with its code only" | "Return just the number you find" => continue,
            _ => {}
        }
        if request.is_some() {
            return None;
        }
        request = Some(
            if let Some(n) = clause
                .strip_prefix("Reply with ")
                .and_then(|s| s.strip_suffix(" only"))
                .or_else(|| {
                    clause.strip_prefix("Copy this number without any tools or extra words: ")
                })
                .or_else(|| clause.strip_prefix("Copy "))
            {
                Request::Copy(n)
            } else if let Some(name) = clause.strip_prefix("Read ") {
                match name.strip_suffix(", then the file it names") {
                    Some(index) => Request::Read(index, 1),
                    None => Request::Read(name, 0),
                }
            } else if let Some(name) = clause
                .strip_prefix("Follow ")
                .or_else(|| clause.strip_prefix("Start at the index and follow the link in "))
            {
                Request::Read(name, 1)
            } else {
                Request::Read(clause.strip_prefix("Open ")?, 0)
            },
        );
    }
    match request? {
        Request::Copy(n) if code(n) && !tool_spec => {
            Some(Op::Lit(Value::String(n.to_owned())).into())
        }
        Request::Read(from, links)
            if filename(from) && !no_tools && !ignore.iter().any(|s| s == from) =>
        {
            Some(
                Op::Lookup {
                    from: from.to_owned(),
                    links,
                    ignore,
                }
                .into(),
            )
        }
        _ => None,
    }
}
