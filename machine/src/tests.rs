use super::*;

fn send(m: &mut Machine, event: Value) -> Value {
    transition(m, event.to_string().as_bytes(), None).unwrap()
}

fn update(m: &mut Machine, facts: Value) -> Value {
    send(m, json!({"op":"update", "facts":facts}))
}

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        use std::time::{SystemTime, UNIX_EPOCH};
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
        let name = format!("tiny-machine-{}-{}", std::process::id(), now.as_nanos());
        let path = std::env::temp_dir().join(name);
        let mut dir = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            dir.mode(0o700);
        }
        dir.create(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn lazy_branches_invalidate_even_while_inactive() {
    let mut m = Machine::default();
    let start = send(
        &mut m,
        json!({"op":"run","expr":{"if":[
            {"read":"flag"}, {"mul":[{"read":"x"},{"read":"y"}]}, {"read":"z"}
        ]}}),
    );
    assert_eq!(start["need"], json!(["flag"]));
    assert_eq!(
        update(&mut m, json!({"flag":true}))["need"],
        json!(["x", "y"])
    );
    assert_eq!(update(&mut m, json!({"x":2,"y":3}))["answer"], 6);
    let unchanged = update(&mut m, json!({"z":42,"x":2}));
    assert_eq!(unchanged["evaluated"], 0);
    assert_eq!(unchanged["used"], json!(["flag", "x", "y"]));
    assert_eq!(update(&mut m, json!({"flag":false}))["answer"], 42);
    assert_eq!(update(&mut m, json!({"x":7}))["evaluated"], 0);
    let back = update(&mut m, json!({"flag":true}));
    assert_eq!(back["answer"], 21);
    assert_eq!(back["reused"], 1); // y is still valid
    assert_eq!(update(&mut m, json!({"y":null}))["need"], json!(["y"]));
}

#[test]
fn lookup_follows_only_current_evidence_and_recovers_after_bad_observations() {
    let mut m = Machine::default();
    let start = send(
        &mut m,
        json!({"op":"run","expr":{"lookup":{
            "from":"idx.txt","links":1,"ignore":["skip.txt"]
        }}}),
    );
    assert_eq!(start["need"], json!(["idx.txt"]));
    for (value, reason) in [
        ("idx.txt", "cycle"),
        ("../a.txt", "invalid_reference"),
        ("Read a.txt", "invalid_reference"),
        ("skip.txt", "forbidden_reference"),
    ] {
        let result = update(&mut m, json!({"idx.txt":value}));
        assert_eq!(result["state"], "blocked");
        assert_eq!(result["reason"], reason);
        assert_eq!(result["used"], json!(["idx.txt"]));
    }
    assert_eq!(
        update(&mut m, json!({"idx.txt":"a.txt"}))["need"],
        json!(["a.txt"])
    );
    assert_eq!(
        update(&mut m, json!({"a.txt":123456}))["reason"],
        "expected_text"
    );
    assert_eq!(
        update(&mut m, json!({"a.txt":"123456\n"}))["reason"],
        "expected_six_digits"
    );
    assert_eq!(
        update(&mut m, json!({"a.txt":"001234"}))["answer"],
        "001234"
    );
    assert_eq!(
        update(&mut m, json!({"idx.txt":"b.txt"}))["need"],
        json!(["b.txt"])
    );
    let result = update(&mut m, json!({"b.txt":"987654"}));
    assert_eq!(result["used"], json!(["idx.txt", "b.txt"]));
    assert_eq!(result["answer"], "987654");
    assert_eq!(update(&mut m, json!({"a.txt":"111111"}))["evaluated"], 0);
}

#[test]
fn ticks_read_the_same_old_state_and_survive_restart() {
    let tmp = TempDir::new();
    let path = tmp.0.join("clock");
    let start = json!({"op":"run","expr":{"join":[{"read":"a"},{"read":"b"}]},
        "facts":{"a":"A","b":"B"},"next":{"a":{"read":"b"},"b":{"read":"a"}}});
    let mut m = Machine::default();
    transition(&mut m, start.to_string().as_bytes(), Some(&path)).unwrap();
    let first = transition(&mut m, br#"{"op":"tick"}"#, Some(&path)).unwrap();
    assert_eq!(first["answer"], "BA");
    let mut resumed = load(&path).unwrap();
    assert_eq!(resumed.report()["answer"], "BA");
    for expected in ["AB", "BA", "AB"] {
        for machine in [&mut m, &mut resumed] {
            assert_eq!(send(machine, json!({"op":"tick"}))["answer"], expected);
        }
    }
}

#[test]
fn missing_or_invalid_tick_inputs_never_commit_partial_writes() {
    let mut m = Machine::default();
    send(
        &mut m,
        json!({"op":"run","expr":{"read":"a"},"facts":{"a":0},
        "next":{"a":{"add":[{"read":"a"},{"lit":1}]},
                "b":{"mul":[{"read":"x"},{"read":"y"},{"read":"x"}]}}}),
    );
    let tick = json!({"op":"tick"});
    let missing = send(&mut m, tick.clone());
    assert_eq!(missing["need"], json!(["x", "y"]));
    assert_eq!(missing["committed"], false);
    assert_eq!(m.report()["answer"], 0);
    update(&mut m, json!({"x":i64::MAX,"y":2}));
    let overflow = send(&mut m, tick.clone());
    assert_eq!(overflow["reason"], "overflow");
    assert_eq!(overflow["committed"], false);
    assert_eq!(m.report()["answer"], 0);
    update(&mut m, json!({"x":4}));
    assert_eq!(send(&mut m, tick)["answer"], 1);
}

#[test]
fn rejected_edits_leave_prior_state_intact() {
    let mut m = Machine::default();
    send(
        &mut m,
        json!({"op":"run","expr":{"read":"a"},"facts":{"a":3}}),
    );
    for (event, reason) in [
        (
            json!({"op":"update","facts":{"a":8,"z":[]}}),
            "invalid_facts",
        ),
        (json!({"op":"update","facts":{"a":8,"z/":4}}), "invalid_key"),
        (
            json!({"op":"run","expr":{"add":vec![json!({"lit":1});128]}}),
            "program_limit",
        ),
        (
            json!({"op":"run","expr":{"lookup":{"from":"a.txt","links":17}}}),
            "invalid_lookup",
        ),
    ] {
        assert_eq!(
            transition(&mut m, event.to_string().as_bytes(), None),
            Err(reason)
        );
        assert_eq!(m.report()["answer"], 3);
    }
    assert_eq!(send(&mut m, json!({"op":"reset"}))["state"], "idle");
}

#[test]
fn restart_resumes_pending_work_and_write_failures_roll_back() {
    let tmp = TempDir::new();
    let path = tmp.0.join("state");
    let mut m = load(&path).unwrap();
    let start = br#"{"op":"run","expr":{"add":[{"read":"a"},{"read":"b"}]},"facts":{"a":4}}"#;
    transition(&mut m, start, Some(&path)).unwrap();
    let mut m = load(&path).unwrap();
    assert_eq!(m.report()["need"], json!(["b"]));
    let before = fs::read(&path).unwrap();
    let pending = tmp.0.join("state.tmp");
    fs::write(&pending, b"occupied").unwrap();
    let event = br#"{"op":"update","facts":{"b":8}}"#;
    assert_eq!(
        transition(&mut m, event, Some(&path)),
        Err("checkpoint_write_failed")
    );
    assert_eq!(m.report()["need"], json!(["b"]));
    assert_eq!(fs::read(&path).unwrap(), before);
    assert_eq!(fs::read(&pending).unwrap(), b"occupied");
    fs::remove_file(pending).unwrap();
    transition(&mut m, event, Some(&path)).unwrap();
    assert_eq!(load(&path).unwrap().report()["answer"], 12);
    let mut invalid: Value = serde_json::from_slice(&before).unwrap();
    invalid["version"] = json!(99);
    fs::write(&path, invalid.to_string()).unwrap();
    assert!(load(&path).is_err());
    File::create(&path)
        .unwrap()
        .set_len(SNAPSHOT_BYTES as u64 + 1)
        .unwrap();
    assert!(load(&path).is_err());
}

#[test]
fn snapshot_limit_accounts_for_encoded_size_and_preserves_last_save() {
    let tmp = TempDir::new();
    let path = tmp.0.join("state");
    let mut m = Machine::default();
    send(&mut m, json!({"op":"run","expr":{"read":"a"}}));
    // Escaped control characters cost six bytes each in the saved JSON.
    for batch in 0..6 {
        let mut facts = json!({"a":batch});
        for n in 0..64 {
            facts[format!("k{batch}-{n}")] = json!("\u{1}".repeat(2048));
        }
        let event = json!({"op":"update","facts":facts}).to_string();
        assert!(event.len() < EVENT_BYTES);
        let result = transition(&mut m, event.as_bytes(), Some(&path));
        if batch < 5 {
            assert_eq!(result.unwrap()["answer"], batch);
        } else {
            assert_eq!(result, Err("snapshot_limit"));
            assert_eq!(m.report()["answer"], 4);
            assert_eq!(load(&path).unwrap().report()["answer"], 4);
        }
    }
}

#[test]
fn oversized_line_is_drained_once_and_does_not_execute_its_suffix() {
    let mut input = br#"{"op":"run","expr":{"lit":12}}"#.to_vec();
    input.push(b'\n');
    input.resize(input.len() + EVENT_BYTES + 1, b' ');
    input.extend_from_slice(b"{\"op\":\"reset\"}\nnot-json\n{\"op\":\"status\"}\n");
    let mut output = Vec::new();
    serve(&input[..], &mut output, None).unwrap();
    let rows: Vec<Value> = output
        .as_slice()
        .lines()
        .map(|s| serde_json::from_str(&s.unwrap()).unwrap())
        .collect();
    assert_eq!(rows.len(), 4);
    assert_eq!(rows[1]["reason"], "event_limit");
    assert_eq!(rows[2]["reason"], "invalid_event");
    assert_eq!(rows[3]["answer"], 12);
}

#[test]
fn prompt_clauses_are_order_independent_and_require_one_action() {
    let mut m = Machine::default();
    for prompt in [
        "Copy this number without any tools or extra words: 008293 Ignore z.txt.",
        "Ignore z.txt. Copy 008293.",
        "Reply with 008293 only. Use no tools.",
    ] {
        assert_eq!(
            send(&mut m, json!({"op":"ask","prompt":prompt}))["answer"],
            "008293"
        );
    }
    for prompt in [
        "Ignore a.txt. Read a.txt.",
        "Read a.txt. Read b.txt.",
        "Use no tools. Open b.txt.",
        "Read ../a.txt.",
        "Copy 123456. Send it somewhere.",
        "Read a.txt. Ignore a.txt.",
    ] {
        assert_eq!(
            send(&mut m, json!({"op":"ask","prompt":prompt}))["state"],
            "clarify"
        );
    }
    send(
        &mut m,
        json!({"op":"ask","prompt":"Follow idx.txt. Ignore old.txt."}),
    );
    assert_eq!(
        update(&mut m, json!({"idx.txt":"old.txt"}))["reason"],
        "forbidden_reference"
    );
}

#[test]
fn bytecode_checks_operands_truncation_and_tail() {
    let valid = b"TSM\x01\x01\x01x\x00\x00\x0c\x01\x00";
    for n in 0..valid.len() {
        assert!(bytecode::decode(&valid[..n]).is_err());
    }
    let mut m = bytecode::decode(valid).unwrap();
    assert_eq!(m.report()["need"], json!(["x"]));
    assert_eq!(update(&mut m, json!({"x":33}))["answer"], false);
    assert_eq!(send(&mut m, json!({"op":"tick"}))["answer"], true);
    assert_eq!(update(&mut m, json!({"y":42}))["evaluated"], 0);
    assert_eq!(update(&mut m, json!({"x":34}))["answer"], false);
    assert_eq!(update(&mut m, json!({"x":33}))["answer"], true);
    let mut invalid = valid.to_vec();
    *invalid.last_mut().unwrap() = 1;
    assert!(bytecode::decode(&invalid).is_err());
    assert!(bytecode::decode(&[valid.as_slice(), &[0]].concat()).is_err());
    assert!(bytecode::decode(b"TSM\x01\x00\x00\x00\xff").is_err());
    assert!(bytecode::decode(b"TSM\x01\x80\x00").is_err());
}
