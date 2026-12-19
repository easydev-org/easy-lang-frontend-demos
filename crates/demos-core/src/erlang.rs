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
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::{Ast, BinOp, Expr, Func, Stmt, Ty, LambdaPat};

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
        if matches!(two.as_str(), "->" | "==" | "!=" | "<=" | ">=" | "=/=" | "<<" | ">>" | "++" | "=>") {
            out.push(Tok::Op(two)); i += 2; continue;
        }
        if "+-*/<>=(),[];|:{}#!".contains(c) {
            out.push(Tok::Op(c.to_string())); i += 1; continue;
        }
        return Err("erl: unexpected char".into());
    }
    Ok(out)
}

struct P { t: Vec<Tok>, i: usize, records: alloc::collections::BTreeMap<String, Vec<(String, i64)>> }

impl P {
    fn peek(&self) -> Option<&Tok> { self.t.get(self.i) }
    fn at_op(&self, s: &str) -> bool { matches!(self.peek(), Some(Tok::Op(x)) if x == s) }
    fn at_atom(&self, s: &str) -> bool { matches!(self.peek(), Some(Tok::Atom(x)) if x == s) }
    fn at_kw_or_atom(&self, s: &str) -> bool { self.at_atom(s) || matches!(self.peek(), Some(Tok::Id(x)) if x == s) }
    /// Parse `(...)` clause parameters; returns the parameter list and, for the FIRST
    /// parameter, the pattern (`0` literal, `_` wildcard, `N` binder, `"s"` string literal).
    /// Parse a clause-head argument pattern into `LambdaPat`: variables -> Bind, `_` -> Wild,
    /// atoms/numbers/strings -> Lit, `{...}` tuples -> Tuple (element-wise), `[...]` lists are
    /// approximated as Bind of a fresh name when not a simple head.
    fn parse_arg_pat(&mut self) -> Result<(LambdaPat, Vec<String>), String> {
        let mut binders: Vec<String> = Vec::new();
        if self.at_op("{") {
            self.i += 1;
            let mut subs = Vec::new();
            while !self.at_op("}") && self.peek().is_some() {
                let (p, mut b) = self.parse_arg_pat()?;
                binders.append(&mut b);
                subs.push(p);
                if self.at_op(",") { self.i += 1; } else { break; }
            }
            self.expect_op("}")?;
            return Ok((LambdaPat::Tuple(subs), binders));
        }
        match self.bump() {
            Some(Tok::Id(v)) => {
                if v == "_" { return Ok((LambdaPat::Wild, binders)); }
                binders.push(v.clone());
                Ok((LambdaPat::Bind(v), binders))
            }
            Some(Tok::Atom(a)) => {
                if a == "_" { return Ok((LambdaPat::Wild, binders)); }
                Ok((LambdaPat::Lit(Expr::Str(a)), binders))
            }
            Some(Tok::Num(n)) => Ok((LambdaPat::Lit(Expr::Int(n)), binders)),
            Some(Tok::Str(t)) => Ok((LambdaPat::Lit(Expr::Str(t)), binders)),
            _ => Err("erl: bad arg pattern".into()),
        }
    }

    fn parse_clause_params(&mut self) -> Result<(Vec<(String, Ty)>, Option<LambdaPat>), String> {
        let mut params: Vec<(String, Ty)> = Vec::new();
        let mut pat0: Option<LambdaPat> = None;
        if !self.at_op("(") { return Ok((params, pat0)); }
        self.i += 1;
        if self.at_op(")") { self.i += 1; return Ok((params, pat0)); }
        let mut k = 0usize;
        loop {
            // Bit-string pattern `<<A:8, B:8>>` in a clause head: bind the first 8-bit chunk and
            // the whole packed value (represented as [packed, bitlen]).
            if self.at_op("<<") {
                self.i += 1;
                let mut fields: Vec<String> = Vec::new();
                while !self.at_op(">>") && self.peek().is_some() {
                    if let Some(Tok::Id(v)) = self.peek().cloned() {
                        self.i += 1;
                        fields.push(v);
                        if self.at_op(":") { self.i += 1; if matches!(self.peek(), Some(Tok::Num(_))) { self.i += 1; } }
                    } else { self.i += 1; }
                    if self.at_op(",") { self.i += 1; } else { break; }
                }
                self.expect_op(">>")?;
                if k == 0 { pat0 = Some(LambdaPat::Bind(String::from("__binp"))); }
                // Param name encodes its pattern fields after `#`: `__binp#A,B`.
                let pname = alloc::format!("__binp#{}", fields.join(","));
                params.push((pname, Ty::I64));
                k += 1;
                if self.at_op(",") { self.i += 1; } else { break; }
                continue;
            }
            if self.at_op("{") {
                // Tuple pattern argument: `{add, N}` / `{reply, R, S}` / `{ok, Pid}`. Only the
                // first clause-head parameter selects clauses; later params match positionally
                // and their binders are made available to the body via `__patN`.
                let (p, binders) = self.parse_arg_pat()?;
                if k == 0 {
                    pat0 = Some(p);
                    params.push((String::from("__arg0"), Ty::I64));
                } else {
                    let fresh = alloc::format!("__arg{}", k);
                    // Store the pattern + binders on the param via the special name encoding
                    // `__tuplepat#<binder,...>` so the clause body can unpack from the parameter.
                    let mut bs: Vec<String> = Vec::new();
                    fn collect_bs(p: &LambdaPat, out: &mut Vec<String>) {
                        match p {
                            LambdaPat::Bind(b) => out.push(b.clone()),
                            LambdaPat::Tuple(ps) => for q in ps { collect_bs(q, out); },
                            _ => {}
                        }
                    }
                    collect_bs(&p, &mut bs);
                    // Encode pattern elements so clause-body unpacking can test literals:
                    // `__tuplepat#binder,...` (literal positions use `L:<lit>` tokens).
                    let enc = encode_pat(&p);
                    params.push((alloc::format!("{}#{}#{}", fresh, enc, bs.join(",")), Ty::I64));
                }
                k += 1;
                if self.at_op(",") { self.i += 1; } else { break; }
                continue;
            }
            match self.bump() {
                Some(Tok::Id(v)) => {
                    if k == 0 {
                        pat0 = Some(if v == "_" { LambdaPat::Wild } else { LambdaPat::Bind(v.clone()) });
                    }
                    params.push((v, Ty::I64));
                }
                Some(Tok::Atom(a)) => {
                    if k == 0 { pat0 = Some(if a == "_" { LambdaPat::Wild } else { LambdaPat::Lit(Expr::Str(a.clone())) }); }
                    params.push((a, Ty::I64));
                }
                Some(Tok::Num(n)) => {
                    if k == 0 { pat0 = Some(LambdaPat::Lit(Expr::Int(n))); }
                    params.push((alloc::format!("__lit{}", k), Ty::I64));
                }
                Some(Tok::Str(t)) => {
                    if k == 0 { pat0 = Some(LambdaPat::Lit(Expr::Str(t))); }
                    params.push((alloc::format!("__lit{}", k), Ty::I64));
                }
                _ => return Err("erl: bad param".into()),
            }
            k += 1;
            if self.at_op(",") { self.i += 1; } else { break; }
        }
        self.expect_op(")")?;
        Ok((params, pat0))
    }

    /// `case Expr of P1 -> B1; P2 -> B2 end` — desugar to a single-argument multi-clause lambda
    /// applied to the scrutinee (pattern equality for literal clauses, wildcard for `_`).
    fn parse_case_expr(&mut self) -> Result<Expr, String> {
        self.i += 1; // case
        let scrut = self.expr()?;
        if !self.at_atom("of") { return Err("erl: expected of".into()); }
        self.i += 1;
        let mut cases: Vec<(LambdaPat, Vec<Stmt>)> = Vec::new();
        loop {
            let pat = self.expr()?;
            if !self.at_op("->") { return Err("erl: expected -> in case".into()); }
            self.i += 1;
            let mut body = Vec::new();
            loop {
                let e = self.expr()?;
                if self.at_op(",") { self.i += 1; body.push(Stmt::ExprStmt(e)); continue; }
                body.push(Stmt::Return(e));
                break;
            }
            let p = match &pat {
                Expr::Var(v) if v == "_" => LambdaPat::Wild,
                Expr::Str(a) if a == "_" => LambdaPat::Wild,
                _ => LambdaPat::Lit(pat.clone()),
            };
            cases.push((p, body));
            if self.at_op(";") { self.i += 1; continue; }
            break;
        }
        if !self.at_kw_or_atom("end") { return Err("erl: expected end".into()); }
        self.i += 1;
        Ok(Expr::Call(String::from("__apply"), alloc::vec![Expr::LambdaCases(cases), scrut]))
    }
    /// `receive Pat -> Body; ... end` — pops a message matching the clause tag from the mailbox
    /// (`__recv_tag_once(tag)`), then runs the clause body. (Single-clause receive is the supported
    /// demo form; multiple clauses fall through to the first matching tag when present, otherwise
    /// the first clause body runs.)
    fn parse_receive_expr(&mut self) -> Result<Expr, String> {
        self.i += 1; // receive
        let mut stmts: Vec<Stmt> = Vec::new();
        loop {
            if self.at_kw_or_atom("end") { self.i += 1; break; }
            let (pat, bind): (Expr, Option<String>) = match self.peek().cloned() {
                Some(Tok::Atom(a)) => { self.i += 1; (Expr::Str(a), None) }
                Some(Tok::Id(v)) => { self.i += 1; (Expr::Str(String::from("__any")), Some(v)) }
                _ => { let e = self.expr()?; (e, None) }
            };
            if !self.at_op("->") { return Err("erl: expected -> in receive".into()); }
            self.i += 1;
            // `receive X -> ...`: receive-any and bind X; `receive tag -> ...`: receive that tag.
            let recv_call = match &bind {
                Some(_) => Expr::Call(String::from("__recv_any"), Vec::new()),
                None => Expr::Call(String::from("__recv_tag_once"), alloc::vec![pat.clone()]),
            };
            match bind {
                Some(v) => stmts.push(Stmt::Let(v, None, recv_call)),
                None => stmts.push(Stmt::ExprStmt(recv_call)),
            }
            loop {
                let e = self.expr()?;
                if self.at_op(",") { self.i += 1; stmts.push(Stmt::ExprStmt(e)); continue; }
                stmts.push(Stmt::Return(e));
                break;
            }
            if self.at_op(";") { self.i += 1; continue; }
            if self.at_kw_or_atom("end") { self.i += 1; }
            break;
        }
        let lam = Expr::Lambda(Vec::new(), stmts);
        Ok(Expr::Call(String::from("__apply"), alloc::vec![lam]))
    }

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
            // tuple pattern `{A, B} = Expr` — bind each element of the tuple literal via a
            // synthetic `__tuple_get(i, T)`.
            if self.at_op("{") {
                let save = self.i;
                self.i += 1;
                // Each element is either a binding variable (`Pid`) or a literal atom (`ok`),
                // which matches positionally but binds nothing (`{ok, Pid} = ...`).
                let mut names: Vec<Option<String>> = Vec::new();
                let mut ok = true;
                while !self.at_op("}") && self.peek().is_some() {
                    match self.peek().cloned() {
                        Some(Tok::Id(v)) => { names.push(Some(v)); self.i += 1; }
                        Some(Tok::Atom(_)) => { names.push(None); self.i += 1; }
                        _ => { ok = false; break; }
                    }
                    if self.at_op(",") { self.i += 1; } else { break; }
                }
                if ok && self.at_op("}") {
                    self.i += 1;
                    if matches!(self.peek(), Some(Tok::Op(o)) if o == "=") {
                        self.i += 1;
                        let name = alloc::format!("__tup_{}", self.i);
                        let src = self.expr()?;
                        out.push(Stmt::Let(name.clone(), None, src));
                        for (k, v) in names.iter().enumerate() {
                            if let Some(v) = v {
                                let idx = Expr::Int(k as i64);
                                let get = Expr::Call(String::from("__tuple_get"), alloc::vec![idx, Expr::Var(name.clone())]);
                                out.push(Stmt::Let(v.clone(), None, get));
                            }
                        }
                        if self.at_op(",") { self.i += 1; continue; }
                        break;
                    }
                }
                self.i = save;
            }
            // list pattern `[H|T] = expr` / `[H] = expr` binding: H = hd, T = tl.
            if self.at_op("[") {
                let save = self.i;
                self.i += 1;
                let mut heads: Vec<String> = Vec::new();
                let mut tail: Option<String> = None;
                let mut ok = true;
                loop {
                    match self.peek().cloned() {
                        Some(Tok::Id(v)) => { heads.push(v); self.i += 1; }
                        Some(Tok::Atom(a)) if a == "_" => { heads.push(String::from("_")); self.i += 1; }
                        _ => { ok = false; break; }
                    }
                    if self.at_op("|") {
                        self.i += 1;
                        match self.bump() {
                            Some(Tok::Id(v)) => tail = Some(v),
                            Some(Tok::Atom(a)) if a == "_" => tail = Some(String::from("_")),
                            _ => { ok = false; }
                        }
                        break;
                    }
                    if self.at_op(",") { self.i += 1; continue; }
                    break;
                }
                if ok && self.at_op("]") && matches!(self.peek_n(1), Some(Tok::Op(o)) if o == "=") {
                    self.i += 2;
                    let src = self.expr()?;
                    let mut cur = src;
                    for (k, h) in heads.iter().enumerate() {
                        if h != "_" {
                            let z = Expr::Int(0);
                            let get = Expr::Call(String::from("__tuple_get"), alloc::vec![z, cur.clone()]);
                            out.push(Stmt::Let(h.clone(), None, get));
                        }
                        if k + 1 < heads.len() || tail.is_some() {
                            let one = Expr::Int(1);
                            let len = Expr::Call(String::from("length"), alloc::vec![cur.clone()]);
                            cur = Expr::Call(String::from("__slice"), alloc::vec![cur.clone(), one, len]);
                        }
                    }
                    if let Some(t) = tail {
                        if t != "_" { out.push(Stmt::Let(t, None, cur)); }
                    }
                    if self.at_op(",") { self.i += 1; continue; }
                    break;
                }
                self.i = save;
            }
            // simple `var = expr` binding; also atom match `ok = expr` / `error = expr`
            // (Erlang pattern-match assertion: evaluates expr and fails if it differs; in this
            // subset it evaluates the expression and discards the matched atom).
            if let Some(Tok::Id(v)) = self.peek().cloned() {
                if matches!(self.peek_n(1), Some(Tok::Op(o)) if o == "=") {
                    self.i += 2;
                    let e = self.expr()?;
                    out.push(Stmt::Let(v, None, e));
                    if self.at_op(",") { self.i += 1; continue; }
                    break;
                }
            }
            if matches!(self.peek(), Some(Tok::Atom(_))) && matches!(self.peek_n(1), Some(Tok::Op(o)) if o == "=") {
                self.i += 2;
                let e = self.expr()?;
                out.push(Stmt::ExprStmt(e));
                if self.at_op(",") { self.i += 1; continue; }
                break;
            }
            let e = if self.at_kw_or_atom("case") { self.parse_case_expr()? }
                    else if self.at_kw_or_atom("receive") { self.parse_receive_expr()? }
                    else { self.expr()? };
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

    /// Parse a comma-sequenced fun body that ends at the atom `end` (not a `.`).
    fn body_until_end(&mut self) -> Result<Vec<Stmt>, String> {
        let mut out: Vec<Stmt> = Vec::new();
        loop {
            if matches!(self.peek(), Some(Tok::Atom(a)) if a == "end") { self.i += 1; break; }
            // `Var = expr` binding
            if let Some(Tok::Id(v)) = self.peek().cloned() {
                if matches!(self.peek_n(1), Some(Tok::Op(o)) if o == "=") {
                    self.i += 2;
                    let e = self.expr()?;
                    out.push(Stmt::Let(v, None, e));
                    if self.at_op(",") { self.i += 1; continue; }
                    if matches!(self.peek(), Some(Tok::Atom(a)) if a == "end") { self.i += 1; break; }
                    return Err("erl: expected , or end in fun".into());
                }
            }
            let e = self.expr()?;
            if self.at_op(",") {
                self.i += 1;
                out.push(Stmt::ExprStmt(e));
                continue;
            }
            if matches!(self.peek(), Some(Tok::Atom(a)) if a == "end") {
                self.i += 1;
                out.push(Stmt::Return(e));
                break;
            }
            return Err("erl: expected , or end in fun".into());
        }
        Ok(out)
    }

    /// `begin E1, E2, ... end` — sequence of expressions; value is the last.
    fn parse_begin(&mut self) -> Result<Expr, String> {
        // `begin` was consumed by the caller (primary bumps the token before dispatching).
        let stmts = self.body_until_end()?; // reuses the `end` terminator; `begin` bodies allow `,`
        // `body_until_end` treats the last expr as Return; we need an expression value, so rebuild
        // from the parsed statements: use the `__apply` thunk trick or a lambda call.
        let lam = Expr::Lambda(Vec::new(), stmts);
        Ok(Expr::Call(String::from("__apply"), alloc::vec![lam]))
    }

    fn expr(&mut self) -> Result<Expr, String> { self.compare() }
    fn compare(&mut self) -> Result<Expr, String> {
        let mut l = self.addsub()?;
        // `A ! B` — send message B to A (lowest precedence, right-assoc enough for demo programs).
        while self.at_op("!") {
            self.i += 1;
            let r = self.addsub()?;
            l = Expr::Call(String::from("__send"), alloc::vec![l, r]);
        }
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
            let op = match self.peek() { Some(Tok::Op(o)) if o == "+" || o == "-" || o == "++" => o.clone(), _ => break };
            self.i += 1;
            let r = self.muldiv()?;
            l = Expr::Bin(if op == "+" || op == "++" { BinOp::Add } else { BinOp::Sub }, Box::new(l), Box::new(r));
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
        let mut e = self.primary()?;
        while self.at_op("#") {
            // `R#rec.field` — access field by declaration index; result is `__getrec(R, idx)`.
            self.i += 1;
            let rname = match self.bump() { Some(Tok::Atom(n)) => n, _ => return Err("erl: rec name".into()) };
            // The `.` before a field name is tokenized as `Tok::Dot`.
            if matches!(self.peek(), Some(Tok::Dot)) { self.i += 1; } else { return Err("erl: expected . in record access".into()); }
            let f = match self.bump() { Some(Tok::Atom(n)) => n, _ => return Err("erl: field".into()) };
            let decl = self.records.get(&rname).cloned().unwrap_or_default();
            let idx = decl.iter().position(|(n, _)| n == &f).unwrap_or(0) as i64;
            e = Expr::Call(String::from("__getrec"), alloc::vec![e, Expr::Int(idx)]);
        }
        Ok(e)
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
            Some(Tok::Id(v)) => {
                // A call on a variable holding a fun: `F(A, B)` -> `__apply(F, [A, B])`.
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
                    let mut all = alloc::vec![Expr::Var(v)];
                    all.extend(args);
                    Ok(Expr::Call(String::from("__apply"), all))
                } else {
                    Ok(Expr::Var(v))
                }
            }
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
            Some(Tok::Atom(a)) if a == "self" => {
                if self.at_op("(") { self.i += 1; self.expect_op(")")?; }
                Ok(Expr::Int(0))
            }
            Some(Tok::Atom(a)) if a == "begin" => self.parse_begin(),
            Some(Tok::Atom(a)) if a == "case" => { self.i -= 1; self.parse_case_expr() }
            Some(Tok::Atom(a)) if a == "fun" => {
                // `fun(X) -> Body end` — anonymous function.
                if self.at_op("(") {
                    self.i += 1;
                    let mut params = Vec::new();
                    if !self.at_op(")") {
                        loop {
                            match self.bump() {
                                Some(Tok::Id(v)) => params.push((v, Ty::I64)),
                                Some(Tok::Atom(v)) => params.push((v, Ty::I64)),
                                _ => return Err("erl: bad fun param".into()),
                            }
                            if self.at_op(",") { self.i += 1; } else { break; }
                        }
                    }
                    self.expect_op(")")?;
                    if !self.at_op("->") { return Err("erl: expected -> in fun".into()); }
                    self.i += 1;
                    let body = self.body_until_end()?;
                    Ok(Expr::Lambda(params.into_iter().map(|(v, _)| v).collect(), body))
                } else {
                    Err("erl: unbound fun".into())
                }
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
                    // OTP `gen_server` API: lowered to synchronous behaviour dispatch helpers
                    // (start_link -> init/1, call -> handle_call/3, cast -> handle_cast/2,
                    // stop -> terminate/2); an instance holds its state in a mutable handle.
                    match a.as_str() {
                        "gen_server:start_link" => return Ok(Expr::Call(String::from("__gs_start"), args)),
                        "gen_server:call" => return Ok(Expr::Call(String::from("__gs_call"), args)),
                        "gen_server:cast" => return Ok(Expr::Call(String::from("__gs_cast"), args)),
                        "gen_server:stop" => return Ok(Expr::Call(String::from("__gs_stop"), args)),
                        _ => {}
                    }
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
                                    Expr::Str(f) => {
                                        // Count format directives (`~p`, `~s`, `~w`, `~b`, ...) that
                                        // consume an argument; `~n`/`~~` do not.
                                        let ch: Vec<char> = f.chars().collect();
                                        let mut c = 0usize;
                                        let mut k = 0usize;
                                        while k + 1 < ch.len() {
                                            if ch[k] == '~' {
                                                let d = ch[k + 1];
                                                if d != 'n' && d != '~' { c += 1; }
                                                k += 2;
                                            } else { k += 1; }
                                        }
                                        c.max(1)
                                    }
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
                // bare atom: `true`/`false`/`ok` — in expression position an atom is its own
                // string name (used as message tags, ok, etc.).
                if a == "true" { Ok(Expr::Bool(true)) }
                else if a == "false" { Ok(Expr::Bool(false)) }
                else { Ok(Expr::Str(a)) }
            }
            Some(Tok::Op(o)) if o == "(" => {
                let e = self.expr()?;
                self.expect_op(")")?;
                Ok(e)
            }
            Some(Tok::Op(o)) if o == "#" => {
                // Map literal `#{K => V, ...}`.
                if self.at_op("{") {
                    self.i += 1;
                    let mut kv: Vec<Expr> = Vec::new();
                    while !self.at_op("}") && self.peek().is_some() {
                        let k = self.expr()?;
                        if !self.at_op("=>") { return Err("erl: expected => in map".into()); }
                        self.i += 1;
                        let v = self.expr()?;
                        kv.push(k); kv.push(v);
                        if self.at_op(",") { self.i += 1; } else { break; }
                    }
                    self.expect_op("}")?;
                    return Ok(Expr::Call(String::from("__new_Map"), alloc::vec![Expr::List(kv)]));
                }
                let rname = match self.bump() { Some(Tok::Atom(n)) => n, _ => return Err("erl: record name".into()) };
                if self.at_op("{") {
                    // `#rec{f = v, ...}` — ordered list of field values (declaration order + defaults).
                    self.i += 1;
                    let mut given: Vec<(String, Expr)> = Vec::new();
                    while !self.at_op("}") && self.peek().is_some() {
                        let f = match self.bump() { Some(Tok::Atom(n)) => n, Some(Tok::Id(n)) => n, _ => break };
                        self.expect_op("=")?;
                        let v = self.expr()?;
                        given.push((f, v));
                        if self.at_op(",") { self.i += 1; } else { break; }
                    }
                    self.expect_op("}")?;
                    let decl = self.records.get(&rname).cloned().unwrap_or_default();
                    if decl.is_empty() {
                        // Undeclared record: build an object keyed `<rec>_<field>`.
                        let mut call: Vec<Expr> = alloc::vec![Expr::Str(rname.clone())];
                        for (f, v) in &given {
                            call.push(Expr::Str(alloc::format!("{}_{}", rname, f)));
                            call.push(v.clone());
                        }
                        return Ok(Expr::Call(String::from("__record_new"), call));
                    }
                    let mut vals: Vec<Expr> = Vec::new();
                    for (f, def) in &decl {
                        let v = given.iter().find(|(n, _)| n == f).map(|(_, e)| e.clone()).unwrap_or(Expr::Int(*def));
                        vals.push(v);
                    }
                    return Ok(Expr::Call(alloc::format!("__mkrec_{}", rname), vals));
                } else if matches!(self.peek(), Some(Tok::Dot)) {
                    // `#rec.field(Rec)` — field read; `#rec.field` alone is the field index.
                    self.i += 1;
                    let f = match self.bump() { Some(Tok::Atom(n)) => n, _ => return Err("erl: field".into()) };
                    if self.at_op("(") {
                        self.i += 1;
                        let rec = self.expr()?;
                        self.expect_op(")")?;
                        let decl = self.records.get(&rname).cloned().unwrap_or_default();
                        if decl.is_empty() {
                            return Ok(Expr::Field(Box::new(rec), alloc::format!("{}_{}", rname, f)));
                        }
                        let idx = decl.iter().position(|(n, _)| n == &f).unwrap_or(0) as i64;
                        return Ok(Expr::Call(String::from("__getrec"), alloc::vec![rec, Expr::Int(idx)]));
                    }
                    let decl = self.records.get(&rname).cloned().unwrap_or_default();
                    let idx = decl.iter().position(|(n, _)| n == &f).unwrap_or(0) as i64;
                    return Ok(Expr::Int(idx));
                }
                return Err("erl: bad record syntax".into());
            }
            Some(Tok::Op(o)) if o == "{" => {
                let mut items = Vec::new();
                while !self.at_op("}") && self.peek().is_some() {
                    items.push(self.expr()?);
                    if self.at_op(",") { self.i += 1; } else { break; }
                }
                self.expect_op("}")?;
                Ok(Expr::Call(String::from("__tuple"), items))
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

/// Encode a clause-head tuple pattern as `{a,B,_}`-style text where literals keep their value
/// and wildcards/binders are marked. Used only to match/destructure later parameters.
fn encode_pat(p: &LambdaPat) -> String {
    match p {
        LambdaPat::Wild => String::from("_"),
        LambdaPat::Bind(b) => format!("V{}", b),
        LambdaPat::Lit(Expr::Str(s)) => format!("A{}", s),
        LambdaPat::Lit(Expr::Int(n)) => format!("N{}", n),
        LambdaPat::Tuple(ps) => format!("T({})", ps.iter().map(encode_pat).collect::<Vec<_>>().join(";")),
        _ => String::from("_"),
    }
}

/// Parse an Erlang module: `-module(name).` then function definitions `f(Args) -> Body.`
pub fn parse(src: &str) -> Result<Ast, String> {
    let toks = tokenize(src)?;
    let mut p = P { t: toks, i: 0, records: alloc::collections::BTreeMap::new() };
    let mut funcs: Vec<Func> = Vec::new();
    let mut exported: Vec<String> = Vec::new();
    loop {
        if p.peek().is_none() { break; }
        // attribute: `-module(name).` / `-export([f/1, ...]).` / `-compile(...).`
        if p.at_op("-") {
            p.i += 1;
            let is_export = matches!(p.peek(), Some(Tok::Atom(a)) if a == "export");
            let is_record = matches!(p.peek(), Some(Tok::Atom(a)) if a == "record");
            if is_record {
                p.i += 1;
                if p.at_op("(") { p.i += 1; }
                let rname = match p.bump() { Some(Tok::Atom(n)) => n, _ => return Err("erl: record name".into()) };
                if p.at_op(",") { p.i += 1; }
                if p.at_op("{") { p.i += 1; }
                let mut fields: Vec<(String, i64)> = Vec::new();
                while !p.at_op("}") && !matches!(p.peek(), Some(Tok::Dot)) && p.peek().is_some() {
                    let f = match p.bump() { Some(Tok::Atom(n)) => n, Some(Tok::Id(n)) => n, _ => break };
                    let mut def = 0i64;
                    if p.at_op("=") { p.i += 1; if let Some(Tok::Num(n)) = p.peek().cloned() { def = n; p.i += 1; } }
                    fields.push((f, def));
                    if p.at_op(",") { p.i += 1; } else { break; }
                }
                if p.at_op("}") { p.i += 1; }
                p.records.insert(rname, fields);
                while !matches!(p.peek(), Some(Tok::Dot)) && p.peek().is_some() { p.i += 1; }
                if matches!(p.peek(), Some(Tok::Dot)) { p.i += 1; }
                continue;
            }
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
        // function: atom ( params ) -> body . [ ; same-name clauses ... ]
        let name = match p.bump() {
            Some(Tok::Atom(n)) => n,
            _ => return Err("erl: expected a function name".into()),
        };
        let mut clauses: Vec<(Vec<(String, Ty)>, Option<LambdaPat>, Vec<Stmt>)> = Vec::new();
        loop {
            let (params, pat0) = p.parse_clause_params()?;
            // optional `when Guard` clause guard: turn the clause into `if Guard -> body else` by
            // wrapping it as a guarded lambda body (pattern + guard both checked in the dispatch).
            let mut guard: Option<Expr> = None;
            if p.at_atom("when") {
                p.i += 1;
                guard = Some(p.expr()?);
            }
            if !p.at_op("->") { return Err("erl: expected ->".into()); }
            p.i += 1;
            let mut body = p.body()?;
            // Sequential same-process send/receive peephole: `self() ! E, receive X -> B` becomes
            // `X = E, B` (the message is delivered synchronously in this demo subset).
            {
                let mut out: Vec<Stmt> = Vec::new();
                let mut bi = 0usize;
                while bi < body.len() {
                    let is_self_send = matches!(&body[bi], Stmt::ExprStmt(Expr::Call(n, a)) if n == "__send" && a.len() == 2 && matches!(a[0], Expr::Int(0)));
                    if is_self_send && bi + 1 < body.len() {
                        // The receive may be an expression statement or the tail return.
                        let (ret_tail, apply_call) = match &body[bi + 1] {
                            Stmt::ExprStmt(c) => (false, Some(c.clone())),
                            Stmt::Return(c) => (true, Some(c.clone())),
                            _ => (false, None),
                        };
                        let mut done = false;
                        if let Some(Expr::Call(n2, a2)) = apply_call {
                            if n2 == "__apply" && !a2.is_empty() {
                                if let Expr::Lambda(_, lstmts) = &a2[0] {
                                    if let Some(Stmt::Let(x, None, Expr::Call(rn, ra))) = lstmts.first() {
                                        if rn == "__recv_any" && ra.is_empty() {
                                            let msg = if let Stmt::ExprStmt(Expr::Call(_, a)) = &body[bi] { a[1].clone() } else { Expr::Int(0) };
                                            let mut inner: Vec<Stmt> = alloc::vec![Stmt::Let(x.clone(), None, msg)];
                                            inner.extend(lstmts[1..].iter().cloned());
                                            if ret_tail {
                                                // A tail receive can still be followed by the function's
                                                // implicit end; keep its statements as the block value.
                                                out.push(Stmt::Block(inner));
                                            } else {
                                                out.push(Stmt::Block(inner));
                                            }
                                            bi += 2;
                                            done = true;
                                        }
                                    }
                                }
                            }
                        }
                        if done { continue; }
                    }
                    out.push(body[bi].clone());
                    bi += 1;
                }
                body = out;
            }
            // Bit-string pattern bindings: param `__binp#A,B` -> A = (packed >> (8*(n-1))) & 0xFF.
            // The packed value is `[value, bitlength]`; bind each field to its byte chunk. The
            // body may reference the parameter by its raw name, so alias it to `__binp` first.
            if let Some((pname, rest)) = params.iter().find_map(|(n, _)| n.split_once('#').map(|(a, b)| (a.to_string(), b.to_string()))) {
                let names: Vec<&str> = rest.split(',').filter(|x| !x.is_empty()).collect();
                let nf = names.len() as i64;
                let full = params.iter().find(|(n, _)| n.contains('#')).map(|(n, _)| n.clone()).unwrap_or(pname);
                let mut pre: Vec<Stmt> = alloc::vec![Stmt::Let(String::from("__binp"), None, Expr::Var(full))];
                for (i, fld) in names.iter().enumerate() {
                    let shift = 8 * (nf - 1 - i as i64);
                    let packed = Expr::Index(Box::new(Expr::Var(String::from("__binp"))), Box::new(Expr::Int(0)));
                    let shifted = if shift > 0 { Expr::Bin(BinOp::Shr, Box::new(packed), Box::new(Expr::Int(shift))) } else { packed };
                    let masked = Expr::Bin(BinOp::BitAnd, Box::new(shifted), Box::new(Expr::Int(255)));
                    pre.push(Stmt::Let((*fld).to_string(), None, masked));
                }
                pre.extend(body);
                body = pre;
            }
            if let Some(g) = guard {
                // wrap the clause body in `if g { body } else { false-fallthrough }`
                let mut else_branch: Vec<Stmt> = alloc::vec![Stmt::Return(Expr::Int(0))];
                let body2 = alloc::vec![Stmt::If(g, body, core::mem::take(&mut else_branch))];
                clauses.push((params, pat0, body2));
            } else {
                clauses.push((params, pat0, body));
            }
            if !p.at_op(";") { break; }
            let save = p.i;
            p.i += 1;
            if !matches!(p.peek(), Some(Tok::Atom(n)) if *n == name) { p.i = save; break; }
            p.i += 1;
            if !p.at_op("(") { p.i = save; break; }
        }
        if !matches!(p.peek(), Some(Tok::Dot)) { return Err("erl: expected . after clause".into()); }
        p.i += 1;
        let is_export = exported.iter().any(|e| e == &name);
        let params = clauses[0].0.clone();
        let body = if clauses.len() == 1 {
            let (ps0, pat_opt, mut b0) = clauses.into_iter().next().unwrap();
            let mut pre: Vec<Stmt> = Vec::new();
            if let Some(LambdaPat::Tuple(sub)) = &pat_opt {
                for (i, q) in sub.iter().enumerate() {
                    if let LambdaPat::Bind(name) = q {
                        let idx = Expr::Index(Box::new(Expr::Var(String::from("__arg0"))), Box::new(Expr::Int(i as i64)));
                        pre.push(Stmt::Let(name.clone(), None, idx));
                    }
                }
            }
            for pn in ps0.iter().map(|(n, _)| n.clone()).skip(1) {
                if let Some(rest) = pn.strip_prefix("__arg") {
                    if let Some((_idx, tail)) = rest.split_once('#') {
                        if let Some((enc, _b)) = tail.split_once('#') {
                            fn unpack(enc: &str, value: Expr, binds: &mut Vec<Stmt>) {
                                if let Some(inner) = enc.strip_prefix("T(").and_then(|x| x.strip_suffix(")")) {
                                    let mut parts: Vec<String> = Vec::new();
                                    let mut depth = 0i32;
                                    let mut cur = String::new();
                                    for ch in inner.chars() {
                                        match ch {
                                            '(' => { depth += 1; cur.push(ch); }
                                            ')' => { depth -= 1; cur.push(ch); }
                                            ';' if depth == 0 => { parts.push(core::mem::take(&mut cur)); }
                                            _ => cur.push(ch),
                                        }
                                    }
                                    if !cur.is_empty() { parts.push(cur); }
                                    for (i, part) in parts.iter().enumerate() {
                                        let idx = Expr::Index(Box::new(value.clone()), Box::new(Expr::Int(i as i64)));
                                        unpack(part, idx, binds);
                                    }
                                } else if let Some(name) = enc.strip_prefix('V') {
                                    binds.push(Stmt::Let(name.to_string(), None, value));
                                }
                            }
                            unpack(enc, Expr::Var(pn.clone()), &mut pre);
                        }
                    }
                }
            }
            pre.append(&mut b0);
            pre
        } else {
            let arg0 = params.first().map(|(v, _)| v.clone()).unwrap_or_else(|| String::from("__arg"));
            // Every clause's bodies reference their own parameter names. Bind the extra params
            // (arity>1) from outer names via `let` inside each clause; the first param comes from
            // the lambda argument.
            let mut cases: Vec<(LambdaPat, Vec<Stmt>)> = Vec::new();
            for (ps, pat, b) in clauses.into_iter() {
                let mut binds: Vec<Stmt> = Vec::new();
                for (k, (pn, _)) in ps.iter().enumerate() {
                    if k == 0 {
                        // The tuple/other pattern of the first parameter is matched against
                        // `__arg`; binder variables (for tuple patterns) are assigned here.
                        if let Some(LambdaPat::Tuple(sub)) = &pat {
                            for (i, q) in sub.iter().enumerate() {
                                if let LambdaPat::Bind(name) = q {
                                    let idx = Expr::Index(Box::new(Expr::Var(String::from("__arg"))), Box::new(Expr::Int(i as i64)));
                                    binds.push(Stmt::Let(name.clone(), None, idx));
                                }
                            }
                        } else if !pn.starts_with("__lit") && pn != "_" && pn != "__arg0" {
                            binds.push(Stmt::Let(pn.clone(), None, Expr::Var(String::from("__arg"))));
                        }
                    } else if let Some(rest) = pn.strip_prefix("__arg") {
                        if let Some((_idx, tail)) = rest.split_once('#') {
                            if let Some((enc, _binders)) = tail.split_once('#') {
                                // Unpack tuple pattern from the clause's outer parameter into the
                                // clause body's binder names (nested tuples unpack recursively).
                                fn unpack(enc: &str, value: Expr, binds: &mut Vec<Stmt>) {
                                    if let Some(inner) = enc.strip_prefix("T(").and_then(|x| x.strip_suffix(")")) {
                                        // Split on top-level ';'
                                        let mut parts: Vec<String> = Vec::new();
                                        let mut depth = 0i32;
                                        let mut cur = String::new();
                                        for ch in inner.chars() {
                                            match ch {
                                                '(' => { depth += 1; cur.push(ch); }
                                                ')' => { depth -= 1; cur.push(ch); }
                                                ';' if depth == 0 => { parts.push(core::mem::take(&mut cur)); }
                                                _ => cur.push(ch),
                                            }
                                        }
                                        if !cur.is_empty() { parts.push(cur); }
                                        for (i, part) in parts.iter().enumerate() {
                                            let idx = Expr::Index(Box::new(value.clone()), Box::new(Expr::Int(i as i64)));
                                            unpack(part, idx, binds);
                                        }
                                    } else if let Some(name) = enc.strip_prefix('V') {
                                        binds.push(Stmt::Let(name.to_string(), None, value));
                                    }
                                }
                                unpack(enc, Expr::Var(pn.clone()), &mut binds);
                            }
                        }
                    } else {
                        // Plain extra parameters are ordinary outer variables (captured by the
                        // lifted lambda); no binder needed.
                    }
                }
                let mut body2 = binds;
                body2.extend(b);
                let p = pat.unwrap_or_else(|| LambdaPat::Bind(arg0.clone()));
                cases.push((p, body2));
            }
            let lam = Expr::LambdaCases(cases);
            let call = Expr::Call(String::from("__apply"), alloc::vec![lam, Expr::Var(arg0)]);
            alloc::vec![Stmt::Return(call)]
        };
        funcs.push(Func { name, tparams: Vec::new(), params, ret: Ty::I64, body, is_static: false, is_export, defaults: Vec::new() });
    }
    if funcs.is_empty() { return Err("erl: no functions".into()); }
    Ok(Ast {
        funcs,
        structs: Vec::new(),
        memory: crate::MemoryModel::Dynamic,
        types: crate::TypeStrategy::Dynamic,
        generics: crate::GenericsStrategy::DynamicMap,
        externs: Vec::new(),
        static_init_classes: Vec::new(),
        extern_types: Vec::new(),
        extern_sigs: Vec::new(),
        host_jvm: false,
        host_clr: false,
        host_js: false,
        kotlin: false,
    dart: false,
        enums: Vec::new(),
        consts: Vec::new(),
        sealed_classes: Vec::new(),
        async_funcs: Vec::new(),
    })
}
