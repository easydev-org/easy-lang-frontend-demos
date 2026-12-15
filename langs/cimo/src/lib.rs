//! `cimo` — a **C / C++-like** demo frontend for the easy-lang framework.
//!
//! A *mock* frontend: it models C/C++ *syntax shape + a core behavioural subset* (an `int main`,
//! braces, `int`/`let` decls, assignment, `if`/`else`, `while`, arithmetic/comparison, `print`,
//! `return`) — **not** a full implementation. It proves a C-shaped language lowers onto the
//! canonical `easy-lang-ir` and compiles through the shared pipeline to a real binary — no new IR,
//! no external runtime.
//!
//! source -> tokenize -> parse (via `FnBuilder`) -> `Program::encode()` (postcard) -> host compiles
//! for any backend (native / js / wasm).
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use easy_lang_ir::{BinOp, FnBuilder, ProgramBuilder, SsaError};
use easy_lang_sdk::{easy_lang_plugin, Plugin};

struct Cimo;

impl Plugin for Cimo {
    fn check(&self, src: &str) -> Result<(), &'static str> {
        build(src).map(|_| ()).map_err(|_| "cimo: rejected")
    }
    fn lower(&self, _src: &str) -> Result<&'static str, &'static str> {
        Err("cimo: use lower_program")
    }
    fn lower_program(&self, src: &str) -> Option<Vec<u8>> {
        build(src).ok().and_then(|p| p.encode().ok())
    }
}
easy_lang_plugin!(Cimo);

// ---------------- tokenizer ----------------

#[derive(Clone, Debug, PartialEq)]
enum Tk { Id(String), Num(i64), Op(&'static str), Eof }

fn tokenize(src: &str) -> Result<Vec<Tk>, String> {
    let b = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() { i += 1; continue; }
        if c == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' { i += 1; }
            continue;
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            let s = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
            out.push(Tk::Id(core::str::from_utf8(&b[s..i]).map_err(|_| "utf8")?.to_string()));
            continue;
        }
        if c.is_ascii_digit() {
            let s = i;
            while i < b.len() && b[i].is_ascii_digit() { i += 1; }
            out.push(Tk::Num(core::str::from_utf8(&b[s..i]).map_err(|_| "utf8")?.parse::<i64>().map_err(|_| "int")?));
            continue;
        }
        let two: Option<&'static str> = if i + 1 < b.len() {
            match &b[i..i + 2] {
                b"==" => Some("=="), b"!=" => Some("!="), b"<=" => Some("<="), b">=" => Some(">="),
                b"&&" => Some("&&"), b"||" => Some("||"), b"+=" => Some("+="), b"-=" => Some("-="),
                _ => None,
            }
        } else { None };
        if let Some(s) = two { out.push(Tk::Op(s)); i += 2; continue; }
        let one: &'static str = match c {
            b'+' => "+", b'-' => "-", b'*' => "*", b'/' => "/", b'%' => "%",
            b'<' => "<", b'>' => ">", b'=' => "=", b'(' => "(", b')' => ")",
            b'{' => "{", b'}' => "}", b';' => ";", b',' => ",", b'!' => "!",
            _ => return Err("cimo: unexpected char".to_string()),
        };
        out.push(Tk::Op(one));
        i += 1;
    }
    out.push(Tk::Eof);
    Ok(out)
}

// ---------------- parser ----------------

struct P { t: Vec<Tk>, i: usize }

impl P {
    fn peek(&self) -> &Tk { self.t.get(self.i).unwrap_or(&Tk::Eof) }
    fn bump(&mut self) -> Tk { let x = self.t.get(self.i).cloned().unwrap_or(Tk::Eof); self.i += 1; x }
    fn at_op(&self, s: &str) -> bool { matches!(self.peek(), Tk::Op(o) if *o == s) }
    fn at_kw(&self, s: &str) -> bool { matches!(self.peek(), Tk::Id(w) if w == s) }
    fn eat_op(&mut self, s: &str) -> Result<(), String> {
        if self.at_op(s) { self.i += 1; Ok(()) } else { Err("cimo: expected operator".to_string()) }
    }
    fn ident(&mut self) -> Result<String, String> {
        match self.bump() { Tk::Id(n) => Ok(n), _ => Err("cimo: expected ident".to_string()) }
    }

    // expression precedence: comparison < add < mul < unary < primary
    fn expr(&mut self, f: &mut FnBuilder) -> Result<u32, String> {
        let mut l = self.add(f)?;
        loop {
            let op = if self.at_op("==") { BinOp::Eq } else if self.at_op("!=") { BinOp::Ne }
                else if self.at_op("<=") { BinOp::Le } else if self.at_op(">=") { BinOp::Ge }
                else if self.at_op("<") { BinOp::Lt } else if self.at_op(">") { BinOp::Gt } else { break };
            self.i += 1;
            let r = self.add(f)?;
            l = f.bin(op, l, r);
        }
        Ok(l)
    }
    fn add(&mut self, f: &mut FnBuilder) -> Result<u32, String> {
        let mut l = self.mul(f)?;
        loop {
            let op = if self.at_op("+") { BinOp::Add } else if self.at_op("-") { BinOp::Sub } else { break };
            self.i += 1;
            let r = self.mul(f)?;
            l = f.bin(op, l, r);
        }
        Ok(l)
    }
    fn mul(&mut self, f: &mut FnBuilder) -> Result<u32, String> {
        let mut l = self.unary(f)?;
        loop {
            let op = if self.at_op("*") { BinOp::Mul } else if self.at_op("/") { BinOp::Div }
                else if self.at_op("%") { BinOp::Mod } else { break };
            self.i += 1;
            let r = self.unary(f)?;
            l = f.bin(op, l, r);
        }
        Ok(l)
    }
    fn unary(&mut self, f: &mut FnBuilder) -> Result<u32, String> {
        if self.at_op("-") { self.i += 1; let v = self.unary(f)?; return Ok(f.neg(v)); }
        if self.at_op("!") { self.i += 1; let v = self.unary(f)?; return Ok(f.not(v)); }
        self.primary(f)
    }
    fn primary(&mut self, f: &mut FnBuilder) -> Result<u32, String> {
        match self.bump() {
            Tk::Num(n) => Ok(f.const_i64(n)),
            Tk::Id(w) if w == "true" => Ok(f.const_bool(true)),
            Tk::Id(w) if w == "false" => Ok(f.const_bool(false)),
            Tk::Id(name) => {
                if self.at_op("(") {
                    self.i += 1;
                    let mut args = Vec::new();
                    if !self.at_op(")") {
                        loop { args.push(self.expr(f)?); if self.at_op(",") { self.i += 1; } else { break; } }
                    }
                    self.eat_op(")")?;
                    if name == "print" {
                        if let Some(a) = args.first() { f.print(*a); }
                        return Ok(f.const_i64(0));
                    }
                    return Err("cimo: unknown fn".to_string());
                }
                f.load(&name).map_err(|e| alloc::format!("{}", e))
            }
            Tk::Op("(") => { let v = self.expr(f)?; self.eat_op(")")?; Ok(v) }
            _ => Err("cimo: bad primary".to_string()),
        }
    }

    fn block(&mut self, f: &mut FnBuilder) -> Result<(), String> {
        self.eat_op("{")?;
        while !self.at_op("}") { self.stmt(f)?; }
        self.eat_op("}")?;
        Ok(())
    }

    fn stmt(&mut self, f: &mut FnBuilder) -> Result<(), String> {
        if self.at_op(";") { self.i += 1; return Ok(()); }
        if self.at_kw("int") || self.at_kw("let") || self.at_kw("const") || self.at_kw("auto") {
            self.i += 1;
            let name = self.ident()?;
            self.eat_op("=")?;
            let v = self.expr(f)?;
            self.eat_op(";")?;
            f.define(&name, v);
            return Ok(());
        }
        if self.at_kw("if") {
            self.i += 1;
            self.eat_op("(")?;
            let cond = self.expr(f)?;
            self.eat_op(")")?;
            // capture then-block tokens by parse in a closure over &mut f
            let mut then = Self { t: core::mem::replace(&mut self.t, Vec::new()), i: self.i };
            let r = f.if_else(cond, |b| then.block(b).map_err(|e| SsaError::Msg(e)), |_b| Ok(()));
            self.i = then.i;
            self.t = then.t;
            r.map_err(|e| alloc::format!("{}", e))?;
            if self.at_kw("else") { self.i += 1; let mut els = Self { t: core::mem::replace(&mut self.t, Vec::new()), i: self.i }; els.block(f)?; self.i = els.i; self.t = els.t; }
            return Ok(());
        }
        if self.at_kw("while") {
            self.i += 1;
            self.eat_op("(")?;
            // Capture the condition TOKENS (span between the parens) so the loop condition is
            // re-evaluated every iteration inside `cond_f` — not once outside (which would loop
            // forever if it was true initially).
            let cond_start = self.i;
            let _ = self.expr(f)?; // scan to find the closing paren (throwaway)
            let cond_end = self.i;
            self.eat_op(")")?;
            let cond_toks = self.t[cond_start..cond_end].to_vec();
            let mut body = Self { t: core::mem::replace(&mut self.t, Vec::new()), i: self.i };
            let r = f.while_loop(
                |b| { let mut cp = Self { t: cond_toks.clone(), i: 0 }; cp.expr(b).map_err(|e| SsaError::Msg(e)) },
                |b| body.block(b).map_err(|e| SsaError::Msg(e)),
            );
            self.i = body.i;
            self.t = body.t;
            r.map_err(|e| alloc::format!("{}", e))?;
            return Ok(());
        }
        if self.at_kw("return") {
            self.i += 1;
            let v = if self.at_op(";") { f.const_i64(0) } else { self.expr(f)? };
            self.eat_op(";")?;
            f.ret(v);
            return Ok(());
        }
        // assignment
        if let Tk::Id(name) = self.peek().clone() {
            if matches!(self.t.get(self.i + 1), Some(Tk::Op("=")) | Some(Tk::Op("+=")) | Some(Tk::Op("-="))) {
                let op = match self.t.get(self.i + 1) { Some(Tk::Op(p)) => *p, _ => "=" };
                self.i += 2;
                let rhs = self.expr(f)?;
                self.eat_op(";")?;
                let val = match op {
                    "+=" => { let cur = f.load(&name).map_err(|e| alloc::format!("{}", e))?; f.bin(BinOp::Add, cur, rhs) }
                    "-=" => { let cur = f.load(&name).map_err(|e| alloc::format!("{}", e))?; f.bin(BinOp::Sub, cur, rhs) }
                    _ => rhs,
                };
                f.define(&name, val);
                return Ok(());
            }
        }
        let _ = self.expr(f)?;
        self.eat_op(";")?;
        Ok(())
    }
}

fn build(src: &str) -> Result<easy_lang_ir::Program, String> {
    let toks = tokenize(src)?;
    let mut i = 0;
    if matches!(toks.get(i), Some(Tk::Id(w)) if w == "int" || w == "void") { i += 1; }
    if !matches!(toks.get(i), Some(Tk::Id(w)) if w == "main") { return Err("cimo: expected main".to_string()); }
    i += 1;
    if matches!(toks.get(i), Some(Tk::Op("("))) { i += 1; if matches!(toks.get(i), Some(Tk::Op(")"))) { i += 1; } }
    let mut p = P { t: toks, i };
    let mut f = FnBuilder::new("main", &[]);
    p.block(&mut f)?;
    let z = f.const_i64(0);
    f.ret(z);
    let mut pb = ProgramBuilder::new();
    pb.add(f.finish());
    pb.build()
}
