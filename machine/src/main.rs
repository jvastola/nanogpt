//! One event per JSON line. Only an explicit --state path permits persistence.
mod bytecode;
mod engine;
mod prompt;
#[cfg(test)]
mod tests;

use engine::{Event, Machine};
use serde_json::{json, Value};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, Read, Write};
use std::path::{Path, PathBuf};

const EVENT_BYTES: usize = 1 << 20;
const SNAPSHOT_BYTES: usize = 4 << 20;
const BUDGET: u64 = 1_000_000_000;
static BOOT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/boot.tsm"));

fn load(path: &Path) -> io::Result<Machine> {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(Machine::default()),
        Err(e) => return Err(e),
    };
    let mut bytes = Vec::new();
    file.take(SNAPSHOT_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > SNAPSHOT_BYTES {
        return Err(io::Error::other("snapshot exceeds byte limit"));
    }
    let mut m: Machine = serde_json::from_slice(&bytes)?;
    m.validate().map_err(io::Error::other)?;
    Ok(m)
}

fn save(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut name = path.as_os_str().to_owned();
    name.push(".tmp");
    let tmp = PathBuf::from(name);
    let mut options = OpenOptions::new();
    options.create_new(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(&tmp)?;
    let result = (|| {
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(tmp);
    }
    result
}

fn transition(
    machine: &mut Machine,
    input: &[u8],
    path: Option<&Path>,
) -> Result<Value, &'static str> {
    let event = match serde_json::from_slice::<Event>(input).map_err(|_| "invalid_event")? {
        Event::Status {} => return Ok(machine.report()),
        Event::Tick {} => match machine.tick() {
            Ok(changes) => changes,
            Err(report) => return Ok(report),
        },
        event => event,
    };
    let next = machine.apply(event)?;
    let bytes = serde_json::to_vec(&next).map_err(|_| "serialization_failed")?;
    if bytes.len() > SNAPSHOT_BYTES {
        return Err("snapshot_limit");
    }
    if let Some(path) = path {
        save(path, &bytes).map_err(|_| "checkpoint_write_failed")?;
    }
    *machine = next;
    Ok(machine.report())
}

fn serve(input: impl BufRead, output: impl Write, path: Option<&Path>) -> io::Result<()> {
    let machine = path.map(load).transpose()?.unwrap_or_default();
    session(input, output, path, machine)
}

fn session(
    mut input: impl BufRead,
    mut output: impl Write,
    path: Option<&Path>,
    mut machine: Machine,
) -> io::Result<()> {
    let mut line = Vec::new();
    loop {
        line.clear();
        let n = input
            .by_ref()
            .take(EVENT_BYTES as u64 + 1)
            .read_until(b'\n', &mut line)?;
        if n == 0 {
            break;
        }
        let result = if n > EVENT_BYTES {
            if line.last() != Some(&b'\n') {
                input.skip_until(b'\n')?;
            }
            Err("event_limit")
        } else {
            transition(&mut machine, &line, path)
        };
        let report = result.unwrap_or_else(|reason| json!({"state":"error","reason":reason}));
        writeln!(output, "{report}")?;
        output.flush()?;
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let binary = fs::metadata(std::env::current_exe()?)?.len();
    let mut state = None;
    let mut external = Vec::new();
    let mut size = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--size" => size = true,
            "--state" => {
                state = Some(PathBuf::from(
                    args.next()
                        .ok_or_else(|| io::Error::other("missing state path"))?,
                ))
            }
            "--program" => {
                let file = File::open(
                    args.next()
                        .ok_or_else(|| io::Error::other("missing program path"))?,
                )?;
                file.take(bytecode::LIMIT as u64 + 1)
                    .read_to_end(&mut external)?;
                if external.is_empty() || external.len() > bytecode::LIMIT {
                    return Err(io::Error::other("invalid program size"));
                }
            }
            "--help" => {
                println!("tiny-machine [--program FILE.tsm] [--state PATH] [--size]\nSend JSON lines on stdin. Try:");
                println!(r#"{{"op":"ask","prompt":"Ignore other.txt. Read code.txt."}}"#);
                println!(r#"{{"op":"update","facts":{{"code.txt":"012345"}}}}"#);
                return Ok(());
            }
            _ => return Err(io::Error::other("unknown option, use --help")),
        }
    }
    let worst = binary + external.len() as u64 + 2 * SNAPSHOT_BYTES as u64;
    if worst > BUDGET {
        return Err(io::Error::other("program exceeds 1 GB storage budget"));
    }
    let program = if external.is_empty() { BOOT } else { &external };
    let initial = if program.is_empty() {
        None
    } else {
        Some(bytecode::decode(program).map_err(io::Error::other)?)
    };
    if size {
        println!(
            "{}",
            json!({"executable_bytes":binary,"snapshot_limit_bytes":SNAPSHOT_BYTES,
            "embedded_bytes":BOOT.len(),"external_bytes":external.len(),
            "peak_file_bytes":worst,"budget_bytes":BUDGET})
        );
        return Ok(());
    }
    let path = state.as_deref();
    let mut output = io::stdout().lock();
    if let Some(mut machine) = initial {
        if let Some(path) = path {
            if path.try_exists()? {
                if !external.is_empty() {
                    return Err(io::Error::other(
                        "state already exists, resume with --state alone",
                    ));
                }
                machine = load(path)?;
            } else {
                let bytes = serde_json::to_vec(&machine)?;
                if bytes.len() > SNAPSHOT_BYTES {
                    return Err(io::Error::other("snapshot exceeds byte limit"));
                }
                save(path, &bytes)?;
            }
        }
        writeln!(output, "{}", machine.report())?;
        output.flush()?;
        session(io::stdin().lock(), output, path, machine)
    } else {
        serve(io::stdin().lock(), output, path)
    }
}
