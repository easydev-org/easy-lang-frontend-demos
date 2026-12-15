//! A real **Pascal parser** — `procedure`/`function name(params): T;`, `begin .. end;` blocks,
//! `;`-separated statements, `:=` assignment, `if c then s else s`, `while c do s`,
//! `for i := a to b do s`, `writeln(x)`. Not the brace parser: `begin/end` + `;` sequencing is a
//! fundamentally different block discipline.
#![allow(dead_code)]

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::{Ast, BinOp, Expr, Func, Stmt, Ty};

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Id(String),
    Num(i64),
    Str(String),
    Op(String),
}

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let b: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i];
        if c.is_whitespace() { i += 1; continue; }
        // comments: { ... } and (* ... *) and // to EOL
        if c == '{' {
            while i < b.len() && b[i] != '}' { i += 1; }
            i += 1;
            continue;
        }
        if c == '/' && i + 1 < b.len() && b[i + 1] == '/' {
            while i < b.len() && b[i] != '\n' { i += 1; }
            continue;
        }
        if c == '\'' {
            i += 1;
            let mut s = String::new();
            while i < b.len() && b[i] != '\'' { s.push(b[i]); i += 1; }
            if i >= b.len() { return Err("pas: unterminated string".into()); }
            i += 1;
            out.push(Tok::Str(s));
            continue;
        }
        if c.is_ascii_digit() {
            let mut s = String::new();
            while i < b.len() && b[i].is_ascii_digit() { s.push(b[i]); i += 1; }
            out.push(Tok::Num(s.parse().map_err(|_| "pas: int")?));
            continue;
        }
        if c.is_alphabetic() || c == '_' {
            let mut s = String::new();
            while i < b.len() && (b[i].is_alphanumeric() || b[i] == '_') { s.push(b[i]); i += 1; }
            out.push(Tok::Id(s));
            continue;
        }
        // operators, two-char first
        let two: String = b[i..core::cmp::min(i + 2, b.len())].iter().collect();
        if matches!(two.as_str(), ":=" | "<=" | ">=" | "<>" | "..") {
            out.push(Tok::Op(two));
            i += 2;
            continue;
        }
        if "+-*/<>=(),;:.".contains(c) {
            out.push(Tok::Op(c.to_string()));
            i += 1;
            continue;
        }
        return Err("pas: unexpected char".into());
    }
    Ok(out)
}

struct P {
    t: Vec<Tok>,
    i: usize,
    /// print builtin spelling for this dialect (writeln/write).
    print: &'static str,
    /// Name of the enclosing `function`, so `f := e` (Pascal's result assignment) lowers to `return e`.
    result_var: Option<String>,
}

impl P {
    fn peek(&self) -> Option<&Tok> { self.t.get(self.i) }
    fn bump(&mut self) -> Option<Tok> { let r = self.t.get(self.i).cloned(); self.i += 1; r }
    fn at_id(&self, s: &str) -> bool { matches!(self.peek(), Some(Tok::Id(x)) if x.eq_ignore_ascii_case(s)) }
    fn at_op(&self, s: &str) -> bool { matches!(self.peek(), Some(Tok::Op(x)) if x == s) }
    fn expect_id(&mut self, s: &str) -> Result<(), String> {
        if self.at_id(s) { self.i += 1; Ok(()) } else { Err("pas: expected keyword".into()) }
    }
    fn expect_op(&mut self, s: &str) -> Result<(), String> {
        if self.at_op(s) { self.i += 1; Ok(()) } else { Err("pas: expected op".into()) }
    }
    fn ident(&mut self) -> Result<String, String> {
        match self.bump() { Some(Tok::Id(n)) => Ok(n), _ => Err("pas: expected ident".into()) }
    }

    /// A `begin ... end` compound statement (the `end` is consumed).
    fn compound(&mut self) -> Result<Vec<Stmt>, String> {
        self.expect_id("begin")?;
        let mut out = Vec::new();
        loop {
            // skip empty statements (`;;`)
            while self.at_op(";") { self.i += 1; }
            if self.at_id("end") { self.i += 1; break; }
            if self.peek().is_none() { return Err("pas: unterminated begin".into()); }
            let s = self.stmt()?;
            out.push(s);
            if self.at_op(";") { self.i += 1; }
        }
        Ok(out)
    }

    fn stmt(&mut self) -> Result<Stmt, String> {
        if self.at_id("begin") {
            return Ok(Stmt::Block(self.compound()?));
        }
        if self.at_id("if") {
            self.i += 1;
            let cond = self.expr()?;
            self.expect_id("then")?;
            let then = self.one_stmt()?;
            let els = if self.at_id("else") {
                self.i += 1;
                alloc::vec![self.one_stmt()?]
            } else { Vec::new() };
            return Ok(Stmt::If(cond, alloc::vec![then], els));
        }
        if self.at_id("while") {
            self.i += 1;
            let cond = self.expr()?;
            self.expect_id("do")?;
            let body = self.one_stmt()?;
            return Ok(Stmt::While(cond, alloc::vec![body]));
        }
        if self.at_id("for") {
            self.i += 1;
            let var = self.ident()?;
            self.expect_op(":=")?;
            let lo = self.expr()?;
            self.expect_id("to")?;
            let hi = self.expr()?;
            self.expect_id("do")?;
            let body = self.one_stmt()?;
            // for i := lo to hi do body  ->  i := lo; while i <= hi do body; i := i+1
            let init = Stmt::Assign(var.clone(), lo);
            let cond = Expr::Bin(BinOp::Le, Box::new(Expr::Var(var.clone())), Box::new(hi));
            let mut b2 = vec_or(body);
            let one = Expr::Bin(BinOp::Add, Box::new(Expr::Var(var.clone())), Box::new(Expr::Int(1)));
            b2.push(Stmt::Assign(var.clone(), one));
            return Ok(Stmt::Block(alloc::vec![init, Stmt::While(cond, b2)]));
        }
        // assignment or call
        let e = self.expr()?;
        if self.at_op(":=") {
            self.i += 1;
            let rhs = self.expr()?;
            if let Expr::Var(name) = e {
                if self.result_var.as_deref() == Some(name.as_str()) {
                    return Ok(Stmt::Return(rhs));
                }
                return Ok(Stmt::Assign(name, rhs));
            }
            return Err("pas: bad assignment target".into());
        }
        Ok(Stmt::ExprStmt(e))
    }

    /// A single statement (possibly a `begin..end` block) used after `then`/`do`/`else`.
    fn one_stmt(&mut self) -> Result<Stmt, String> {
        if self.at_id("begin") { Ok(Stmt::Block(self.compound()?)) } else { self.stmt() }
    }

    // ---- expressions ----
    fn expr(&mut self) -> Result<Expr, String> { self.compare() }
    fn compare(&mut self) -> Result<Expr, String> {
        let mut l = self.addsub()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Op(o)) if matches!(o.as_str(), "=" | "<>" | "<" | ">" | "<=" | ">=") => o.clone(),
                _ => break,
            };
            self.i += 1;
            let r = self.addsub()?;
            let b = match op.as_str() {
                "=" => BinOp::Eq, "<>" => BinOp::Ne, "<" => BinOp::Lt,
                ">" => BinOp::Gt, "<=" => BinOp::Le, ">=" => BinOp::Ge, _ => unreachable!(),
            };
            l = Expr::Bin(b, Box::new(l), Box::new(r));
        }
        Ok(l)
    }
    fn addsub(&mut self) -> Result<Expr, String> {
        let mut l = self.muldiv()?;
        loop {
            let op = match self.peek() { Some(Tok::Op(o)) if o == "+" || o == "-" => o.clone(), _ => break };
            self.i += 1;
            let r = self.muldiv()?;
            l = Expr::Bin(if op == "+" { BinOp::Add } else { BinOp::Sub }, Box::new(l), Box::new(r));
        }
        Ok(l)
    }
    fn muldiv(&mut self) -> Result<Expr, String> {
        let mut l = self.unary()?;
        loop {
            let op = match self.peek() { Some(Tok::Op(o)) if matches!(o.as_str(), "*" | "/" | "div" | "mod") => o.clone(), Some(Tok::Id(w)) if w.eq_ignore_ascii_case("div") || w.eq_ignore_ascii_case("mod") => w.to_lowercase(), _ => break };
            self.i += 1;
            let r = self.unary()?;
            let b = match op.as_str() { "*" => BinOp::Mul, "mod" => BinOp::Mod, _ => BinOp::Div };
            l = Expr::Bin(b, Box::new(l), Box::new(r));
        }
        Ok(l)
    }
    fn unary(&mut self) -> Result<Expr, String> {
        if self.at_op("-") { self.i += 1; return Ok(Expr::Neg(Box::new(self.unary()?))); }
        self.primary()
    }
    fn primary(&mut self) -> Result<Expr, String> {
        match self.bump() {
            Some(Tok::Num(n)) => Ok(Expr::Int(n)),
            Some(Tok::Str(s)) => Ok(Expr::Str(s)),
            Some(Tok::Id(name)) => {
                if name.eq_ignore_ascii_case("true") { return Ok(Expr::Bool(true)); }
                if name.eq_ignore_ascii_case("false") { return Ok(Expr::Bool(false)); }
                let is_print = name.eq_ignore_ascii_case(self.print)
                    || name.eq_ignore_ascii_case("write")
                    || name.eq_ignore_ascii_case("writeln");
                if self.at_op("(") {
                    self.i += 1;
                    let mut args = Vec::new();
                    if !self.at_op(")") {
                        loop {
                            args.push(self.expr()?);
                            if self.at_op(",") { self.i += 1; } else { break; }
                        }
                    }
                    self.expect_op(")")?;
                    let fname = if is_print { "print".to_string() } else { name };
                    return Ok(Expr::Call(fname, args));
                }
                Ok(Expr::Var(name))
            }
            Some(Tok::Op(o)) if o == "(" => {
                let e = self.expr()?;
                self.expect_op(")")?;
                Ok(e)
            }
            _ => Err("pas: bad primary".into()),
        }
    }
}

fn vec_or(s: Stmt) -> Vec<Stmt> {
    match s { Stmt::Block(v) => v, other => alloc::vec![other] }
}

/// Parse a Pascal program: a sequence of `procedure`/`function` declarations, each `begin..end;`.
pub fn parse(src: &str, print: &'static str) -> Result<Ast, String> {
    let toks = tokenize(src)?;
    let mut p = P { t: toks, i: 0, print, result_var: None };
    let mut funcs = Vec::new();
    loop {
        while p.at_op(";") { p.i += 1; }
        if p.peek().is_none() { break; }
        // optional `program name;` header
        if p.at_id("program") {
            p.i += 1;
            let _ = p.ident();
            if p.at_op(";") { p.i += 1; }
            continue;
        }
        let is_proc = p.at_id("procedure");
        let is_func = p.at_id("function");
        if !is_proc && !is_func {
            return Err("pas: expected procedure/function".into());
        }
        p.i += 1;
        let name = p.ident()?;
        let mut params = Vec::new();
        if p.at_op("(") {
            p.i += 1;
            while !p.at_op(")") {
                // Pascal params: `a, b: integer`
                let mut names = Vec::new();
                while let Some(Tok::Id(n)) = p.peek().cloned() {
                    names.push(n);
                    p.i += 1;
                    if p.at_op(",") { p.i += 1; } else { break; }
                }
                if p.at_op(":") {
                    p.i += 1;
                    let _ty = p.ident()?; // type ignored (all I64)
                }
                for n in names { params.push((n, Ty::I64)); }
                if p.at_op(";") { p.i += 1; } else { break; }
            }
            p.expect_op(")")?;
        }
        // optional return type `: T`
        if p.at_op(":") {
            p.i += 1;
            let _ = p.ident()?;
        }
        if p.at_op(";") { p.i += 1; }
        // optional local `var a, b: integer;` section — skip declarations
        if p.at_id("var") {
            p.i += 1;
            // One or more declarations: `name[, name...]: type;` until the body's `begin`.
            while !p.at_id("begin") {
                if p.peek().is_none() { return Err("pas: var section without begin".into()); }
                // names, comma-separated
                if matches!(p.peek(), Some(Tok::Id(_))) {
                    p.i += 1;
                    while p.at_op(",") {
                        p.i += 1;
                        if matches!(p.peek(), Some(Tok::Id(_))) { p.i += 1; }
                    }
                }
                // `: type` (type may be `integer`, `array[..] of T`, etc. — skip to `;`)
                if p.at_op(":") {
                    p.i += 1;
                    while !p.at_op(";") && !p.at_id("begin") && p.peek().is_some() { p.i += 1; }
                }
                if p.at_op(";") { p.i += 1; } else { break; }
            }
        }
        // For a `function`, assignments to its own name are its return value.
        p.result_var = if is_func { Some(name.clone()) } else { None };
        let body = p.compound()?;
        p.result_var = None;
        p.expect_op(";")?;
        funcs.push(Func { name, tparams: Vec::new(), params, ret: Ty::I64, body });
    }
    if funcs.is_empty() { return Err("pas: no procedures".into()); }
    Ok(Ast {
        funcs,
        structs: Vec::new(),
        memory: crate::MemoryModel::Manual,
        types: crate::TypeStrategy::WeakStatic,
        generics: crate::GenericsStrategy::Mono,
    })
}
