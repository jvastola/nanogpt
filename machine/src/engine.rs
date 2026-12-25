//! Pure, demand-driven evaluation. Reads are only requests for named facts.
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

pub type Facts = BTreeMap<String, Value>;
const MAX_VALUE: usize = 2048;
const MAX_NODES: usize = 128;
const MAX_DEPTH: usize = 24;
const MAX_LINKS: u8 = 16;

fn key(s: &str) -> bool {
    (1..=96).contains(&s.len())
        && s.as_bytes()[0].is_ascii_alphanumeric()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b".-_".contains(&b))
        && !s.contains("..")
}

pub fn filename(s: &str) -> bool {
    key(s) && s.ends_with(".txt")
}

pub fn code(s: &str) -> bool {
    s.len() == 6 && s.bytes().all(|c| c.is_ascii_digit())
}

fn scalar(v: &Value) -> bool {
    v.is_boolean() || v.is_i64() || v.as_str().is_some_and(|s| s.len() <= MAX_VALUE)
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Node {
    op: Op,
    // A checkpoint preserves evidence, never a cached conclusion.
    #[serde(skip)]
    cache: Option<(Value, Vec<String>)>,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Op {
    Lit(Value),
    Read(String),
    Unchanged(Vec<String>),
    Lookup {
        from: String,
        #[serde(default)]
        links: u8,
        #[serde(default)]
        ignore: Vec<String>,
    },
    Add(Vec<Node>),
    Mul(Vec<Node>),
    Join(Vec<Node>),
    Eq(Box<[Node; 2]>),
    Lt(Box<[Node; 2]>),
    If(Box<[Node; 3]>),
}

impl From<Op> for Node {
    fn from(op: Op) -> Self {
        Self { op, cache: None }
    }
}

#[derive(Default)]
struct Trace<'a> {
    previous: Option<&'a Facts>,
    reads: Vec<String>,
    need: BTreeSet<String>,
    evaluated: usize,
    reused: usize,
}

type Outcome = Result<Option<Value>, &'static str>;

impl Trace<'_> {
    fn read(&mut self, facts: &Facts, name: &str) -> Option<Value> {
        let value = facts.get(name);
        if value.is_some() {
            self.reads.push(name.to_owned());
        } else {
            self.need.insert(name.to_owned());
        }
        value.cloned()
    }
}

impl Node {
    fn children(&mut self) -> &mut [Node] {
        match &mut self.op {
            Op::Add(xs) | Op::Mul(xs) | Op::Join(xs) => xs,
            Op::If(xs) => xs.as_mut_slice(),
            Op::Eq(xs) | Op::Lt(xs) => xs.as_mut_slice(),
            _ => &mut [],
        }
    }

    fn validate(
        &mut self,
        depth: usize,
        count: &mut usize,
        tracked: &mut BTreeSet<String>,
    ) -> Result<(), &'static str> {
        *count += 1;
        if depth > MAX_DEPTH || *count > MAX_NODES {
            return Err("program_limit");
        }
        match &self.op {
            Op::Lit(v) if !scalar(v) => return Err("invalid_literal"),
            Op::Read(k) if !key(k) => return Err("invalid_key"),
            Op::Unchanged(keys) => {
                if keys.is_empty()
                    || keys.len() > 64
                    || keys.iter().any(|k| !key(k))
                    || keys.iter().collect::<BTreeSet<_>>().len() != keys.len()
                {
                    return Err("invalid_cache_key");
                }
                tracked.extend(keys.iter().cloned());
            }
            Op::Lookup {
                from,
                links,
                ignore,
            } if !filename(from)
                || *links > MAX_LINKS
                || ignore.len() > 64
                || ignore.iter().any(|k| !filename(k)) =>
            {
                return Err("invalid_lookup")
            }
            Op::Add(xs) | Op::Mul(xs) | Op::Join(xs) if xs.is_empty() => {
                return Err("empty_operation")
            }
            _ => {}
        }
        for child in self.children() {
            child.validate(depth + 1, count, tracked)?;
        }
        Ok(())
    }

    fn invalidate(&mut self, changed: &BTreeSet<String>) {
        if self
            .cache
            .as_ref()
            .is_some_and(|(_, keys)| keys.iter().any(|k| changed.contains(k)))
        {
            self.cache = None;
        }
        // An inactive branch can hold a result from an earlier decision.
        for child in self.children() {
            child.invalidate(changed);
        }
    }

    fn eval(&mut self, facts: &Facts, trace: &mut Trace) -> Outcome {
        if let Some((value, reads)) = &self.cache {
            trace.reused += 1;
            trace.reads.extend_from_slice(reads);
            return Ok(Some(value.clone()));
        }
        trace.evaluated += 1;
        let start = trace.reads.len();
        let result = match &mut self.op {
            Op::Lit(v) => Some(v.clone()),
            Op::Read(k) => trace.read(facts, k),
            Op::Unchanged(keys) => {
                let mut equal = true;
                let mut complete = true;
                for k in keys {
                    if let Some(v) = trace.read(facts, k) {
                        equal &= trace.previous.and_then(|old| old.get(k)) == Some(&v);
                    } else {
                        complete = false;
                    }
                }
                complete.then_some(Value::Bool(equal))
            }
            Op::Lookup {
                from,
                links,
                ignore,
            } => {
                let mut name = from.clone();
                let mut seen = BTreeSet::new();
                for step in 0..=*links {
                    if ignore.contains(&name) {
                        return Err("forbidden_reference");
                    }
                    if !seen.insert(name.clone()) {
                        return Err("cycle");
                    }
                    let Some(v) = trace.read(facts, &name) else {
                        return Ok(None);
                    };
                    let s = v.as_str().ok_or("expected_text")?;
                    if step == *links {
                        if seen.contains(s) {
                            return Err("cycle");
                        }
                        if !code(s) {
                            return Err("expected_six_digits");
                        }
                        name = s.to_owned();
                        break;
                    }
                    if !filename(s) {
                        return Err("invalid_reference");
                    }
                    name = s.to_owned();
                }
                Some(Value::String(name))
            }
            Op::If(xs) => match xs[0].eval(facts, trace)? {
                None => None,
                Some(Value::Bool(true)) => xs[1].eval(facts, trace)?,
                Some(Value::Bool(false)) => xs[2].eval(facts, trace)?,
                _ => return Err("expected_boolean"),
            },
            _ => {
                // Collect all independent requests in one transition. No speculative branch reads.
                let mut args = Vec::new();
                let children = self.children();
                for child in children.iter_mut() {
                    if let Some(v) = child.eval(facts, trace)? {
                        args.push(v);
                    }
                }
                if args.len() < children.len() {
                    return Ok(None);
                }
                let number = |v: &Value| v.as_i64().ok_or("expected_integer");
                Some(match &self.op {
                    Op::Add(_) | Op::Mul(_) => {
                        let multiply = matches!(self.op, Op::Mul(_));
                        let mut n = i64::from(multiply);
                        for x in &args {
                            let v = number(x)?;
                            n = if multiply {
                                n.checked_mul(v)
                            } else {
                                n.checked_add(v)
                            }
                            .ok_or("overflow")?;
                        }
                        json!(n)
                    }
                    Op::Join(_) => {
                        let mut out = String::new();
                        for x in &args {
                            out.push_str(x.as_str().ok_or("expected_text")?);
                            if out.len() > MAX_VALUE {
                                return Err("value_limit");
                            }
                        }
                        Value::String(out)
                    }
                    Op::Eq(_) => json!(args[0] == args[1]),
                    Op::Lt(_) => json!(number(&args[0])? < number(&args[1])?),
                    _ => unreachable!(),
                })
            }
        };
        if let Some(value) = &result {
            self.cache = Some((value.clone(), trace.reads[start..].to_vec()));
        }
        Ok(result)
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Machine {
    version: u8,
    goal: Option<Node>,
    facts: Facts,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    next: BTreeMap<String, Node>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    previous: Facts,
    #[serde(skip)]
    tracked: BTreeSet<String>,
    clarify: bool,
}

impl Default for Machine {
    fn default() -> Self {
        Self {
            version: 1,
            goal: None,
            facts: Facts::new(),
            next: BTreeMap::new(),
            previous: Facts::new(),
            tracked: BTreeSet::new(),
            clarify: false,
        }
    }
}

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Event {
    Ask {
        prompt: String,
    },
    Run {
        expr: Node,
        #[serde(default)]
        facts: Facts,
        #[serde(default)]
        next: BTreeMap<String, Node>,
    },
    Tick {},
    Update {
        facts: Facts,
    },
    #[serde(skip)]
    Advance {
        facts: Facts,
    },
    Status {},
    Reset {},
}

impl Machine {
    pub fn validate(&mut self) -> Result<(), &'static str> {
        if self.version != 1
            || self.goal.is_none() && (!self.facts.is_empty() || !self.next.is_empty())
            || self.goal.is_some() && self.clarify
        {
            return Err("invalid_snapshot");
        }
        if self.facts.len() > 1024 || self.facts.iter().any(|(k, v)| !key(k) || !scalar(v)) {
            return Err("invalid_facts");
        }
        let mut count = 0;
        self.tracked.clear();
        if let Some(g) = &mut self.goal {
            g.validate(1, &mut count, &mut self.tracked)?;
        }
        for (k, node) in &mut self.next {
            if !key(k) {
                return Err("invalid_register");
            }
            node.validate(1, &mut count, &mut self.tracked)?;
        }
        if self.tracked.len() > 1024
            || self.tracked.iter().any(|k| self.next.contains_key(k))
            || self
                .previous
                .iter()
                .any(|(k, v)| !self.tracked.contains(k) || !scalar(v))
        {
            return Err("invalid_cache_key");
        }
        Ok(())
    }

    // Synchronous clock. Every rule sees the same pre-tick facts. A missing
    // or invalid input leaves all registers untouched, including on disk.
    pub fn tick(&mut self) -> Result<Event, Value> {
        let mut t = Trace {
            previous: Some(&self.previous),
            ..Trace::default()
        };
        let mut facts = Facts::new();
        if self.next.is_empty() && self.tracked.is_empty() {
            return Err(json!({"state":"error","reason":"no_transition_rules"}));
        }
        for k in &self.tracked {
            if !self.facts.contains_key(k) {
                t.need.insert(k.clone());
            }
        }
        for (k, expr) in &mut self.next {
            match expr.eval(&self.facts, &mut t) {
                Ok(Some(value)) => {
                    facts.insert(k.clone(), value);
                }
                Ok(None) => {}
                Err(reason) => {
                    return Err(json!({"state":"blocked","reason":reason,"committed":false}))
                }
            }
        }
        if !t.need.is_empty() {
            return Err(json!({"state":"waiting","need":t.need,"committed":false}));
        }
        Ok(Event::Advance { facts })
    }

    pub fn apply(&self, event: Event) -> Result<Self, &'static str> {
        let advance = matches!(event, Event::Advance { .. });
        let mut next = match event {
            Event::Reset {} => Self::default(),
            Event::Ask { prompt } => {
                let goal = crate::prompt::parse(&prompt);
                Self {
                    clarify: goal.is_none(),
                    goal,
                    ..Self::default()
                }
            }
            Event::Run { expr, facts, next } => Self {
                goal: Some(expr),
                facts,
                next,
                ..Self::default()
            },
            Event::Update { facts } | Event::Advance { facts } => {
                let mut next = self.clone();
                let goal = next.goal.as_mut().ok_or("no_active_goal")?;
                let mut changed = BTreeSet::new();
                if advance {
                    for k in &self.tracked {
                        let value = self.facts.get(k).ok_or("missing_cache_input")?;
                        if self.previous.get(k) != Some(value) {
                            changed.insert(k.clone());
                            next.previous.insert(k.clone(), value.clone());
                        }
                    }
                }
                for (k, v) in facts {
                    if !advance && self.next.contains_key(&k) {
                        return Err("read_only_register");
                    }
                    if !key(&k) {
                        return Err("invalid_key");
                    }
                    if v.is_null() {
                        if next.facts.remove(&k).is_some() {
                            changed.insert(k);
                        }
                    } else if next.facts.get(&k) != Some(&v) {
                        changed.insert(k.clone());
                        next.facts.insert(k, v);
                    }
                }
                if !changed.is_empty() {
                    goal.invalidate(&changed);
                    for rule in next.next.values_mut() {
                        rule.invalidate(&changed);
                    }
                }
                next
            }
            Event::Status {} | Event::Tick {} => return Err("expected_edit"),
        };
        next.validate()?;
        Ok(next)
    }

    pub fn report(&mut self) -> Value {
        let Some(goal) = &mut self.goal else {
            return if self.clarify {
                json!({"state":"clarify","reason":"expected_one_unambiguous_request"})
            } else {
                json!({"state":"idle"})
            };
        };
        let mut t = Trace {
            previous: Some(&self.previous),
            ..Trace::default()
        };
        let mut out = match goal.eval(&self.facts, &mut t) {
            Ok(Some(answer)) => json!({"state":"done","answer":answer}),
            Ok(None) => json!({"state":"waiting","need":t.need}),
            Err(reason) => json!({"state":"blocked","reason":reason}),
        };
        out["used"] = json!(t.reads);
        out["evaluated"] = json!(t.evaluated);
        out["reused"] = json!(t.reused);
        out
    }
}
