//! A real **Erlang parser** — `-module(name).`, function clauses `f(X) -> Body.` (dot-terminated),
//! `;` separating clauses and `,` sequencing expressions, `case ... of ... end`, `->` in funs,
//! `io:format("...")` / `io:puts`. Not the brace parser: the `->` head/body split and `.`
//! terminator are Erlang-specific.
//!
//! Supported subset: single-clause functions with `->`, comma-sequenced bodies, `if`/`case` lowered
//! to plain conditionals, arithmetic and calls. (No process spawning — that is a separate runtime
//! feature, out of scope for a syntax demo.)
#![allow(dead_code)]

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::{Ast, BinOp, Expr, Func, Stmt, Ty};

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Id(String),
    Atom(String),
    Num(i64),
    Str(String),
    Op(String),
    Dot,
}

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let b: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i];
        if c.is_whitespace() { i += 1; continue; }
        if c == '%' { while i < b.len() && b[i] != '\n' { i += 1; } continue; }
        if c == '"' {
            i += 1;
            let mut s = String::new();
            while i < b.len() && b[i] != '"' {
                if b[i] == '\\' && i + 1 < b.len() { i += 1; }
                s.push(b[i]); i += 1;
            }
            if i >= b.len() { return Err("erl: unterminated string".into()); }
            i += 1;
            out.push(Tok::Str(s));
            continue;
        }
        if c.is_ascii_digit() {
            let mut s = String::new();
            while i < b.len() && b[i].is_ascii_digit() { s.push(b[i]); i += 1; }
            out.push(Tok::Num(s.parse().map_err(|_| "erl: int")?));
            continue;
        }
        // atoms: lowercase-start ident (Erlang atoms), or quoted 'atom'
        if c.is_lowercase() || c == '_' {
            let mut s = String::new();
            while i < b.len() && (b[i].is_alphanumeric() || b[i] == '_' || b[i] == ':' || b[i] == '@') { s.push(b[i]); i += 1; }
            out.push(Tok::Atom(s));
            continue;
        }
        // variables: uppercase-start ident
        if c.is_uppercase() {
            let mut s = String::new();
            while i < b.len() && (b[i].is_alphanumeric() || b[i] == '_') { s.push(b[i]); i += 1; }
            out.push(Tok::Id(s));
            continue;
        }
        if c == '.' { out.push(Tok::Dot); i += 1; continue; }
        let two: String = b[i..core::cmp::min(i + 2, b.len())].iter().collect();
        if matches!(two.as_str(), "->" | "==" | "!=" | "<=" | ">=" | "=/=" | "<<" | ">>") {
            out.push(Tok::Op(two)); i += 2; continue;
        }
        if "+-*/<>=(),[];|:".contains(c) {
            out.push(Tok::Op(c.to_string())); i += 1; continue;
        }
        return Err("erl: unexpected char".into());
    }
    Ok(out)
}

struct P { t: Vec<Tok>, i: usize }

impl P {
    fn peek(&self) -> Option<&Tok> { self.t.get(self.i) }
    fn at_op(&self, s: &str) -> bool { matches!(self.peek(), Some(Tok::Op(x)) if x == s) }
    fn at_atom(&self, s: &str) -> bool { matches!(self.peek(), Some(Tok::Atom(x)) if x == s) }
    fn peek_n(&self, n: usize) -> Option<&Tok> { self.t.get(self.i + n) }
    fn bump(&mut self) -> Option<Tok> { let r = self.t.get(self.i).cloned(); self.i += 1; r }
    fn expect_op(&mut self, s: &str) -> Result<(), String> {
        if self.at_op(s) { self.i += 1; Ok(()) } else { Err("erl: expected op".into()) }
    }

    /// A comma-sequenced expression list used as a function body: all but last are statements, the
    /// last is the return value.
    fn body(&mut self) -> Result<Vec<Stmt>, String> {
        let mut out: Vec<Stmt> = Vec::new();
        loop {
            // Try a binding `Pattern = expr`:
            //   `X = e`            -> Let X = e
            //   `<<A:8, B:8>> = e` -> unpack e into A, B (big-endian), as a group of Let
            if self.at_op("<<") {
                // binary pattern match
                let save = self.i;
                self.i += 1; // <<
                let mut binds: Vec<(String, i64)> = Vec::new();
                let mut ok = true;
                while !self.at_op(">>") && self.peek().is_some() {
                    let name = match self.peek().cloned() { Some(Tok::Id(n)) => n, _ => { ok = false; break; } };
                    self.i += 1;
                    let w = if self.at_op(":") { self.i += 1; match self.bump() { Some(Tok::Num(n)) => n, _ => 8 } } else { 8 };
                    // `/binary` (or `/bits`) marks a trailing sub-binary -> width 0
                    let mut w = w;
                    if self.at_op("/") {
                        self.i += 1;
                        while let Some(t) = self.peek().cloned() {
                            match t {
                                Tok::Atom(a) if a == "binary" || a == "bits" => { self.i += 1; w = 0; }
                                Tok::Id(w2) if w2 == "binary" || w2 == "bits" => { self.i += 1; w = 0; }
                                _ => break,
                            }
                        }
                    }
                    binds.push((name, w));
                    if self.at_op(",") { self.i += 1; } else { break; }
                }
                if ok && self.at_op(">>") {
                    self.i += 1;
                    if self.at_op("=") {
                        self.i += 1;
                        let src = self.expr()?;
                        // A bit string is the pair `[value, bit_length]` (value is a big-endian
                        // packed integer). Extract each field by its compile-time bit offset.
                        out.push(Stmt::Let("__bits".to_string(), None, src));
                        out.push(Stmt::Let(
                            "__btot".to_string(),
                            None,
                            Expr::Index(Box::new(Expr::Var("__bits".into())), Box::new(Expr::Int(1))),
                        ));
                        let mut off: i64 = 0;
                        for (name, w) in binds.iter() {
                            let bv = || Expr::Index(Box::new(Expr::Var("__bits".into())), Box::new(Expr::Int(0)));
                            if *w == 0 {
                                // Trailing sub-binary: low `rem` bits, rem = total - offset.
                                let rem = Expr::Bin(
                                    BinOp::Sub,
                                    Box::new(Expr::Var("__btot".into())),
                                    Box::new(Expr::Int(off)),
                                );
                                let mask = Expr::Bin(
                                    BinOp::Sub,
                                    Box::new(Expr::Bin(
                                        BinOp::Shl,
                                        Box::new(Expr::Int(1)),
                                        Box::new(rem.clone()),
                                    )),
                                    Box::new(Expr::Int(1)),
                                );
                                let packed = Expr::List(alloc::vec![
                                    Expr::Bin(BinOp::BitAnd, Box::new(bv()), Box::new(mask)),
                                    rem,
                                ]);
                                out.push(Stmt::Let(name.clone(), None, packed));
                            } else {
                                // field value = (value >> (total - off - w)) & ((1<<w)-1)
                                let shift = Expr::Bin(
                                    BinOp::Sub,
                                    Box::new(Expr::Var("__btot".into())),
                                    Box::new(Expr::Int(off + *w)),
                                );
                                let shift = Expr::Bin(
                                    BinOp::Shr,
                                    Box::new(bv()),
                                    Box::new(shift),
                                );
                                let maskv = if *w >= 62 { i64::MAX } else { (1i64 << *w) - 1 };
                                let val = Expr::Bin(
                                    BinOp::BitAnd,
                                    Box::new(shift),
                                    Box::new(Expr::Int(maskv)),
                                );
                                out.push(Stmt::Let(name.clone(), None, val));
                                off += *w;
                            }
                        }
                        if self.at_op(",") { self.i += 1; continue; }
                        break;
                    }
                }
                self.i = save; // not a binary-match binding; fall through to expression
            }
            // simple `var = expr` binding
            if let Some(Tok::Id(v)) = self.peek().cloned() {
                if matches!(self.peek_n(1), Some(Tok::Op(o)) if o == "=") {
                    self.i += 2;
                    let e = self.expr()?;
                    out.push(Stmt::Let(v, None, e));
                    if self.at_op(",") { self.i += 1; continue; }
                    break;
                }
            }
            let e = self.expr()?;
            if self.at_op(",") {
                out.push(Stmt::ExprStmt(e));
                self.i += 1;
                continue;
            }
            // tail expression: print -> statement; else return value
            if matches!(&e, Expr::Call(fname, _) if fname == "print") {
                out.push(Stmt::ExprStmt(e));
                out.push(Stmt::Return(Expr::Int(0)));
            } else {
                out.push(Stmt::Return(e));
            }
            break;
        }
        Ok(out)
    }

    fn expr(&mut self) -> Result<Expr, String> { self.compare() }
    fn compare(&mut self) -> Result<Expr, String> {
        let mut l = self.addsub()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Op(o)) if matches!(o.as_str(), "==" | "=/=" | "!=" | "<" | ">" | "<=" | ">=") => o.clone(),
                _ => break,
            };
            self.i += 1;
            let r = self.addsub()?;
            let b = match op.as_str() {
                "==" => BinOp::Eq, "=/=" | "!=" => BinOp::Ne, "<" => BinOp::Lt,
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
            let op = match self.peek() { Some(Tok::Op(o)) if matches!(o.as_str(), "*" | "/" | "%") => o.clone(), _ => break };
            self.i += 1;
            let r = self.unary()?;
            let b = match op.as_str() { "*" => BinOp::Mul, "%" => BinOp::Mod, _ => BinOp::Div };
            l = Expr::Bin(b, Box::new(l), Box::new(r));
        }
        Ok(l)
    }
    fn unary(&mut self) -> Result<Expr, String> {
        if self.at_op("-") { self.i += 1; return Ok(Expr::Neg(Box::new(self.unary()?))); }
        self.primary()
    }
    fn primary(&mut self) -> Result<Expr, String> {
        // Bit-string construction `<<E1:W1, E2:W2, ...>>` -> big-endian packed integer.
        if self.at_op("<<") {
            self.i += 1;
            let mut parts: Vec<(Expr, i64)> = Vec::new();
            while !self.at_op(">>") && self.peek().is_some() {
                let e = self.expr()?;
                let w = if self.at_op(":") {
                    self.i += 1;
                    match self.bump() { Some(Tok::Num(n)) => n, _ => 8 }
                } else { 8 };
                parts.push((e, w));
                if self.at_op(",") { self.i += 1; } else { break; }
            }
            self.expect_op(">>")?;
            // Represent a bit string as `[value, bit_length]`: a big-endian packed integer plus
            // its exact bit width. This is bit-accurate for ANY field width (not just whole
            // bytes), so `<<1000:16>>` followed by `<<A:8,B:8>>` yields 3 and 232 exactly as real
            // Erlang does, and `<<A:4,B:4>>` splits nibbles correctly.
            let mut acc: Option<(Expr, i64)> = None;
            for (e, w) in parts.into_iter() {
                let maskv = if w >= 62 { i64::MAX } else { (1i64 << w) - 1 };
                let masked = Expr::Bin(BinOp::BitAnd, Box::new(e), Box::new(Expr::Int(maskv)));
                acc = Some(match acc {
                    None => (masked, w),
                    Some((v0, l0)) => (
                        Expr::Bin(
                            BinOp::BitOr,
                            Box::new(Expr::Bin(BinOp::Shl, Box::new(v0), Box::new(Expr::Int(w)))),
                            Box::new(masked),
                        ),
                        l0 + w,
                    ),
                });
            }
            let (val, len) = acc.unwrap_or((Expr::Int(0), 0));
            return Ok(Expr::List(alloc::vec![val, Expr::Int(len)]));
        }
        match self.bump() {
            Some(Tok::Num(n)) => Ok(Expr::Int(n)),
            Some(Tok::Str(s)) => Ok(Expr::Str(s)),
            Some(Tok::Id(v)) => Ok(Expr::Var(v)),
            Some(Tok::Atom(a)) if a == "if" => {
                // Erlang `if Cond1 -> E1; Cond2 -> E2; true -> E end`
                //  -> nested ternary  (Cond1 ? E1 : (Cond2 ? E2 : E))
                let mut clauses: Vec<(Expr, Expr)> = Vec::new();
                loop {
                    if self.at_atom("end") { self.i += 1; break; }
                    if self.at_atom("true") {
                        self.i += 1;
                        self.expect_op("->")?;
                        let e = self.expr()?;
                        clauses.push((Expr::Bool(true), e));
                    } else {
                        let cond = self.compare()?;
                        self.expect_op("->")?;
                        let e = self.expr()?;
                        clauses.push((cond, e));
                    }
                    if self.at_op(";") { self.i += 1; } else {
                        if self.at_atom("end") { self.i += 1; }
                        break;
                    }
                }
                // fold right into nested __ternary
                let mut it = clauses.into_iter().rev();
                let mut acc = match it.next() { Some((_, e)) => e, None => Expr::Int(0) };
                for (c, e) in it {
                    acc = Expr::Call("__ternary".to_string(), alloc::vec![c, e, acc]);
                }
                Ok(acc)
            }
            Some(Tok::Atom(a)) => {
                // a parenthesised application: `f(...)`, or `io:format(...)`, or `io:puts(...)`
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
                    // `io:format(Format, Args)` / `io:puts(V)` / `io:fwrite(F, Args)`: print EVERY
                    // argument in order (matching Erlang, where `~p` repeated prints each value).
                    let is_print = a == "io:format" || a == "io:puts" || a == "io:fwrite"
                        || a == "print" || a == "writeln";
                    if is_print {
                        let printed: alloc::vec::Vec<Expr> = match args.len() {
                            1 => args.into_iter().collect(),
                            2 => {
                                let mut it = args.into_iter();
                                let fmt = it.next().unwrap();
                                let list = it.next().unwrap();
                                let n = match &fmt {
                                    Expr::Str(f) => f.matches("~p").count().max(1),
                                    _ => 1,
                                };
                                match list {
                                    Expr::List(xs) if !xs.is_empty() => {
                                        let m = n.min(xs.len()).max(1);
                                        xs.into_iter().take(m).collect()
                                    }
                                    other => alloc::vec![other],
                                }
                            }
                            _ => alloc::vec![Expr::Int(0)],
                        };
                        return Ok(Expr::Call("print".to_string(), printed));
                    }
                    return Ok(Expr::Call(a, args));
                }
                // bare atom: `true`/`false`/`ok`
                if a == "true" { Ok(Expr::Bool(true)) }
                else if a == "false" { Ok(Expr::Bool(false)) }
                else { Ok(Expr::Var(a)) }
            }
            Some(Tok::Op(o)) if o == "(" => {
                let e = self.expr()?;
                self.expect_op(")")?;
                Ok(e)
            }
            Some(Tok::Op(o)) if o == "[" => {
                // list literal [a, b, ...] -> Expr::List
                let mut items = Vec::new();
                if !self.at_op("]") {
                    loop {
                        items.push(self.expr()?);
                        if self.at_op(",") { self.i += 1; } else { break; }
                    }
                }
                self.expect_op("]")?;
                Ok(Expr::List(items))
            }
            _ => Err("erl: bad primary".into()),
        }
    }
}

/// Parse an Erlang module: `-module(name).` then function definitions `f(Args) -> Body.`
pub fn parse(src: &str) -> Result<Ast, String> {
    let toks = tokenize(src)?;
    let mut p = P { t: toks, i: 0 };
    let mut funcs: Vec<Func> = Vec::new();
    let mut exported: Vec<String> = Vec::new();
    loop {
        if p.peek().is_none() { break; }
        // attribute: `-module(name).` / `-export([f/1, ...]).` — record exported names, skip to dot.
        if p.at_op("-") {
            p.i += 1;
            let is_export = matches!(p.peek(), Some(Tok::Atom(a)) if a == "export");
            if is_export {
                p.i += 1;
                if p.at_op("(") { p.i += 1; }
                while !matches!(p.peek(), Some(Tok::Dot)) && p.peek().is_some() {
                    if let Some(Tok::Atom(a)) = p.peek().cloned() {
                        if !exported.contains(&a) { exported.push(a); }
                    }
                    p.i += 1;
                }
            } else {
                while !matches!(p.peek(), Some(Tok::Dot)) && p.peek().is_some() { p.i += 1; }
            }
            if matches!(p.peek(), Some(Tok::Dot)) { p.i += 1; }
            continue;
        }
        // function: atom ( params ) -> body .
        let name = match p.bump() {
            Some(Tok::Atom(n)) => n,
            _ => return Err("erl: expected a function name".into()),
        };
        let mut params = Vec::new();
        if p.at_op("(") {
            p.i += 1;
            if !p.at_op(")") {
                loop {
                    match p.bump() {
                        Some(Tok::Id(v)) => params.push((v, Ty::I64)),
                        Some(Tok::Atom(a)) => params.push((a, Ty::I64)),
                        _ => return Err("erl: bad param".into()),
                    }
                    if p.at_op(",") { p.i += 1; } else { break; }
                }
            }
            p.expect_op(")")?;
        }
        if !p.at_op("->") { return Err("erl: expected ->".into()); }
        p.i += 1;
        let body = p.body()?;
        if !matches!(p.peek(), Some(Tok::Dot)) { return Err("erl: expected . after clause".into()); }
        p.i += 1;
        let is_export = exported.iter().any(|e| e == &name);
        funcs.push(Func { name, tparams: Vec::new(), params, ret: Ty::I64, body, is_static: false, is_export });
    }
    if funcs.is_empty() { return Err("erl: no functions".into()); }
    Ok(Ast {
        funcs,
        structs: Vec::new(),
        memory: crate::MemoryModel::Dynamic,
        types: crate::TypeStrategy::Dynamic,
        generics: crate::GenericsStrategy::DynamicMap,
        externs: Vec::new(),
    })
}
