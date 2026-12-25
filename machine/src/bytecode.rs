//! Decode the compact prefix instruction stream once, into the ordinary evaluator.
//! No source, parser, Python interpreter or external compiler is required on the target.
use crate::engine::{Event, Facts, Machine, Node, Op};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

pub const LIMIT: usize = 1 << 20;
type Result<T> = std::result::Result<T, &'static str>;

struct Decoder<'a> {
    bytes: &'a [u8],
    names: Vec<String>,
    remaining: usize,
}

impl Decoder<'_> {
    fn byte(&mut self) -> Result<u8> {
        let (first, rest) = self.bytes.split_first().ok_or("truncated bytecode")?;
        self.bytes = rest;
        Ok(*first)
    }

    fn varint(&mut self) -> Result<u64> {
        let mut n = 0;
        for shift in (0..64).step_by(7) {
            let b = self.byte()?;
            if (shift == 63 && b > 1) || (shift > 0 && b == 0) {
                return Err("invalid varint");
            }
            n |= u64::from(b & 127) << shift;
            if b < 128 {
                return Ok(n);
            }
        }
        Err("invalid varint")
    }

    fn count(&mut self, max: usize) -> Result<usize> {
        let n = self.varint()?;
        if n > max as u64 {
            return Err("bytecode limit");
        }
        Ok(n as usize)
    }

    fn text(&mut self, max: usize) -> Result<String> {
        let n = self.count(max)?;
        let (raw, rest) = self.bytes.split_at_checked(n).ok_or("truncated string")?;
        self.bytes = rest;
        Ok(std::str::from_utf8(raw)
            .map_err(|_| "invalid UTF-8")?
            .to_owned())
    }

    fn symbol(&mut self) -> Result<String> {
        let idx = self.count(1023)?;
        self.names.get(idx).cloned().ok_or("unknown symbol")
    }

    fn literal(&mut self, tag: u8) -> Result<Value> {
        Ok(match tag {
            0 | 1 => Value::Bool(tag != 0),
            2 => {
                let n = self.varint()?;
                Value::from(((n >> 1) as i64) ^ -((n & 1) as i64))
            }
            3 => Value::String(self.text(2048)?),
            _ => return Err("expected literal"),
        })
    }

    fn node(&mut self, depth: usize) -> Result<Node> {
        if depth > 24 || self.remaining == 0 {
            return Err("program limit");
        }
        self.remaining -= 1;
        let d = depth + 1;
        let tag = self.byte()?;
        Ok(match tag {
            0..=3 => Op::Lit(self.literal(tag)?),
            4 => Op::Read(self.symbol()?),
            5 => Op::Lookup {
                from: self.text(96)?,
                links: self.count(16)? as u8,
                ignore: (0..self.count(64)?)
                    .map(|_| self.text(96))
                    .collect::<Result<_>>()?,
            },
            6..=8 => {
                let args = (0..self.count(self.remaining)?)
                    .map(|_| self.node(d))
                    .collect::<Result<_>>()?;
                match tag {
                    6 => Op::Add(args),
                    7 => Op::Mul(args),
                    _ => Op::Join(args),
                }
            }
            9 => Op::Eq(Box::new([self.node(d)?, self.node(d)?])),
            10 => Op::Lt(Box::new([self.node(d)?, self.node(d)?])),
            11 => Op::If(Box::new([self.node(d)?, self.node(d)?, self.node(d)?])),
            12 => Op::Unchanged(
                (0..self.count(64)?)
                    .map(|_| self.symbol())
                    .collect::<Result<_>>()?,
            ),
            _ => return Err("unknown opcode"),
        }
        .into())
    }
}

pub fn decode(data: &[u8]) -> Result<Machine> {
    if data.len() > LIMIT {
        return Err("program too large");
    }
    let bytes = data.strip_prefix(b"TSM\x01").ok_or("bad program header")?;
    let mut d = Decoder {
        bytes,
        names: Vec::new(),
        remaining: 128,
    };
    let mut seen = BTreeSet::new();
    for _ in 0..d.count(1024)? {
        let name = d.text(96)?;
        if !name.starts_with(|c: char| c.is_ascii_alphabetic())
            || !name.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            || !seen.insert(name.clone())
        {
            return Err("invalid or duplicate name");
        }
        d.names.push(name);
    }
    let mut facts = Facts::new();
    for _ in 0..d.count(d.names.len())? {
        let name = d.symbol()?;
        let tag = d.byte()?;
        if facts.insert(name, d.literal(tag)?).is_some() {
            return Err("duplicate state");
        }
    }
    let mut next = BTreeMap::new();
    for _ in 0..d.count(facts.len())? {
        let name = d.symbol()?;
        if !facts.contains_key(&name) || next.insert(name, d.node(1)?).is_some() {
            return Err("invalid next rule");
        }
    }
    if next.len() != facts.len() {
        return Err("missing next rule");
    }
    let expr = d.node(1)?;
    if !d.bytes.is_empty() {
        return Err("trailing bytes");
    }
    Machine::default().apply(Event::Run { expr, facts, next })
}
