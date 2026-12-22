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
        // `_name` (underscore followed by identifier chars) is an Erlang variable (commonly used
        // for intentionally-unused parameters); a lone `_` is the wildcard atom.
        // Names beginning with `__` are internal atoms (`__sup_*`, `__erl_apply`); single-leading
        // underscore identifiers (`_Acc`) follow Erlang variable syntax.
        if c == '_' && i + 1 < b.len() && b[i + 1] != '_' && (b[i + 1].is_alphanumeric()) {
            let mut s = String::new();
            while i < b.len() && (b[i].is_alphanumeric() || b[i] == '_') { s.push(b[i]); i += 1; }
            out.push(Tok::Id(s));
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
        let three: String = b[i..core::cmp::min(i + 3, b.len())].iter().collect();
        if three == "=/=" { out.push(Tok::Op(three)); i += 3; continue; }
        let two: String = b[i..core::cmp::min(i + 2, b.len())].iter().collect();
        if matches!(two.as_str(), "->" | "==" | "!=" | "<=" | ">=" | "/=" | "<<" | ">>" | "++" | "=>" | "||" | "<-") {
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
                    // A literal atom in a clause head is a pattern, not a variable: name the
                    // parameter slot `__lita:<atom>` (or `_`) so it never collides with code that
                    // refers to the atom as a value, while the dispatcher can still test it.
                    if a == "_" {
                        if k == 0 { pat0 = Some(LambdaPat::Wild); }
                        params.push((String::from("_"), Ty::I64));
                    } else {
                        if k == 0 { pat0 = Some(LambdaPat::Lit(Expr::Str(a.clone()))); }
                        params.push((alloc::format!("__lita:{}", a), Ty::I64));
                    }
                }
                Some(Tok::Num(n)) => {
                    if k == 0 { pat0 = Some(LambdaPat::Lit(Expr::Int(n))); params.push((alloc::format!("__lit{}", k), Ty::I64)); }
                    else { params.push((alloc::format!("__litn:{}", n), Ty::I64)); }
                }
                Some(Tok::Str(t)) => {
                    if k == 0 { pat0 = Some(LambdaPat::Lit(Expr::Str(t))); params.push((alloc::format!("__lit{}", k), Ty::I64)); }
                    else { params.push((alloc::format!("__lits:{}", t), Ty::I64)); }
                }
                _ => return Err("erl: bad param".into()),
            }
            k += 1;
            if self.at_op(",") { self.i += 1; } else { break; }
        }
        self.expect_op(")")?;
        Ok((params, pat0))
    }

    /// Parse the body of a `case` / `receive` clause: a comma-sequenced list of expressions
    /// terminated by `;` or `end`. Supports variable binding `X = expr`, tuple destructuring
    /// `{A, B} = expr`, and nested `case`/`receive` expressions.
    fn parse_clause_body(&mut self) -> Result<Vec<Stmt>, String> {
        let mut body: Vec<Stmt> = Vec::new();
        loop {
            let stmt: Stmt = if let Some(Tok::Id(v)) = self.peek().cloned() {
                if matches!(self.peek_n(1), Some(Tok::Op(o)) if o == "=") {
                    self.i += 2;
                    let e = self.parse_clause_expr()?;
                    Stmt::Let(v, None, e)
                } else {
                    Stmt::ExprStmt(self.parse_clause_expr()?)
                }
            } else if self.at_op("{") {
                // Tuple destructuring `{A, B} = expr` or a bare tuple expression.
                let save = self.i;
                if let Ok((pat, binders)) = self.parse_arg_pat() {
                    if self.at_op("=") && !binders.is_empty() {
                        self.i += 1;
                        let e = self.parse_clause_expr()?;
                        let tmp = alloc::format!("__destr_{}", self.i);
                        body.push(Stmt::Let(tmp.clone(), None, e));
                        fn unpack(pat: &LambdaPat, access: Expr, out: &mut Vec<Stmt>) {
                            match pat {
                                LambdaPat::Bind(b) => out.push(Stmt::Let(b.clone(), None, access)),
                                LambdaPat::Tuple(ps) => {
                                    for (i, q) in ps.iter().enumerate() {
                                        let idx = Expr::Index(Box::new(access.clone()), Box::new(Expr::Int(i as i64)));
                                        unpack(q, idx, out);
                                    }
                                }
                                LambdaPat::Lit(lit) => out.push(Stmt::ExprStmt(Expr::Bin(BinOp::Eq, Box::new(access), Box::new(lit.clone())))),
                                LambdaPat::Wild => {}
                            }
                        }
                        let mut binds = Vec::new();
                        unpack(&pat, Expr::Var(tmp), &mut binds);
                        body.extend(binds);
                        if self.at_op(",") { self.i += 1; continue; }
                        break;
                    }
                }
                self.i = save;
                Stmt::ExprStmt(self.parse_clause_expr()?)
            } else {
                Stmt::ExprStmt(self.parse_clause_expr()?)
            };
            body.push(stmt);
            if self.at_op(",") { self.i += 1; continue; }
            break;
        }
        // The last statement is the clause's value: turn it into a Return.
        if let Some(last) = body.pop() {
            let ret = match last {
                Stmt::ExprStmt(e) => Stmt::Return(e),
                Stmt::Let(n, _, e) => { body.push(Stmt::Let(n.clone(), None, e)); Stmt::Return(Expr::Var(n)) }
                other => { body.push(other); Stmt::Return(Expr::Int(0)) }
            };
            body.push(ret);
        }
        Ok(body)
    }

    fn parse_clause_expr(&mut self) -> Result<Expr, String> {
        if self.at_kw_or_atom("case") { return self.parse_case_expr(); }
        if self.at_kw_or_atom("receive") { return self.parse_receive_expr(); }
        if self.at_kw_or_atom("begin") { return self.parse_begin_expr(); }
        self.expr()
    }

    /// `begin E1, E2, ... end` — sequence of expressions; value is the last.
    fn parse_begin_expr(&mut self) -> Result<Expr, String> {
        self.i += 1; // begin
        let mut stmts = self.parse_clause_body()?;
        if !self.at_kw_or_atom("end") { return Err("erl: expected end after begin".into()); }
        self.i += 1;
        // Value of the begin block is its final Return expression; wrap as a zero-arg lambda call.
        let last = match stmts.pop() {
            Some(Stmt::Return(e)) => e,
            _ => Expr::Int(0),
        };
        let lam = Expr::Lambda(Vec::new(), { stmts.push(Stmt::Return(last)); stmts });
        Ok(Expr::Call(String::from("__apply"), alloc::vec![lam]))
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
            // Clause patterns are full Erlang patterns: tuples `{ok, N}` (binding variables),
            // atoms, numbers, strings, wildcard `_`, or a bare variable binder.
            let (pat, _binders) = if self.at_op("{") {
                self.parse_arg_pat()?
            } else if matches!(self.peek(), Some(Tok::Num(_)) | Some(Tok::Str(_)) | Some(Tok::Atom(_))) {
                // A literal pattern. Atoms that are not literals (e.g. `true`/`false`) are fine
                // as string equality; variables are parsed below.
                let lit = self.expr()?;
                let p = match &lit {
                    Expr::Str(a) if a == "_" => LambdaPat::Wild,
                    _ => LambdaPat::Lit(lit),
                };
                (p, Vec::new())
            } else if matches!(self.peek(), Some(Tok::Id(_))) {
                self.i += 1;
                match self.t.get(self.i - 1).cloned() {
                    Some(Tok::Id(v)) if v == "_" => (LambdaPat::Wild, Vec::new()),
                    Some(Tok::Id(v)) => (LambdaPat::Bind(v), Vec::new()),
                    _ => (LambdaPat::Wild, Vec::new()),
                }
            } else if matches!(self.peek(), Some(Tok::Op(o)) if o == "[") {
                // List pattern clause `[X2 | Acc] -> ...` (return a list from case/if branches).
                let mut sub = Vec::new();
                self.i += 1;
                loop {
                    match self.peek().cloned() {
                        Some(Tok::Id(v)) => { sub.push(LambdaPat::Bind(v)); self.i += 1; }
                        Some(Tok::Op(o)) if o == "_" => { sub.push(LambdaPat::Wild); self.i += 1; }
                        Some(Tok::Num(n)) => { sub.push(LambdaPat::Lit(Expr::Int(n))); self.i += 1; }
                        Some(Tok::Atom(a)) if a == "true" => { sub.push(LambdaPat::Lit(Expr::Bool(true))); self.i += 1; }
                        Some(Tok::Atom(a)) if a == "false" => { sub.push(LambdaPat::Lit(Expr::Bool(false))); self.i += 1; }
                        _ => break,
                    }
                    if self.at_op("|") {
                        self.i += 1;
                        if matches!(self.peek(), Some(Tok::Id(_))) {
                            let v = match self.bump() { Some(Tok::Id(v)) => v, _ => unreachable!() };
                            sub.push(if v == "_" { LambdaPat::Wild } else { LambdaPat::Bind(v) });
                        }
                        break;
                    }
                    if self.at_op(",") { self.i += 1; continue; }
                    break;
                }
                if !self.at_op("]") { return Err("erl: bad list pattern in case".into()); }
                self.i += 1;
                (LambdaPat::Tuple(sub), Vec::new())
            } else {
                let lit = self.expr()?;
                (LambdaPat::Lit(lit), Vec::new())
            };
            if !self.at_op("->") { return Err("erl: expected -> in case".into()); }
            self.i += 1;
            let body = self.parse_clause_body()?;
            cases.push((pat, body));
            if self.at_op(";") { self.i += 1; continue; }
            break;
        }
        if !self.at_kw_or_atom("end") { return Err("erl: expected end".into()); }
        self.i += 1;
        Ok(Expr::Call(String::from("__apply"), alloc::vec![Expr::LambdaCases(cases), scrut]))
    }
    /// `receive Pat1 -> Body1; Pat2 -> Body2; ... end` — selective receive: scan this process's
    /// mailbox in FIFO order for the first message matching ANY clause pattern (leaving
    /// non-matching messages queued), blocking until one arrives; then dispatch to the first
    /// matching clause and run its body.
    fn parse_receive_expr(&mut self) -> Result<Expr, String> {
        self.i += 1; // receive
        let mut clauses: Vec<(LambdaPat, Vec<Stmt>)> = Vec::new();
        loop {
            if self.at_kw_or_atom("end") { self.i += 1; break; }
            let (pat, _binders) = self.parse_arg_pat()?;
            if !self.at_op("->") { return Err("erl: expected -> in receive".into()); }
            self.i += 1;
            let body = self.parse_clause_body()?;
            clauses.push((pat, body));
            if self.at_op(";") { self.i += 1; continue; }
            if self.at_kw_or_atom("end") { self.i += 1; }
            break;
        }
        // Predicate closure: returns 1 if the message matches any clause pattern, else 0.
        let arg = Expr::Var(String::from("__m"));
        let mut any_cond: Option<Expr> = None;
        for (pat, _) in &clauses {
            let c = pat_match_cond(pat, &arg);
            any_cond = Some(match any_cond {
                None => c,
                Some(prev) => Expr::Bin(BinOp::Or, Box::new(prev), Box::new(c)),
            });
        }
        let cond = any_cond.unwrap_or(Expr::Bool(true));
        let pred = Expr::Lambda(
            alloc::vec![String::from("__m")],
            alloc::vec![Stmt::Return(Expr::Call(
                String::from("__ternary"),
                alloc::vec![cond, Expr::Int(1), Expr::Int(0)],
            ))],
        );
        let dispatch = Expr::LambdaCases(clauses);
        Ok(Expr::Call(String::from("__receive"), alloc::vec![pred, dispatch]))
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
                // Tuple elements inside a list pattern (`[{tr, T1, _, _}] = ...`) are encoded as
                // `T(...)` via `encode_pat` and unpacked below.
                let mut tuple_heads: Vec<Option<LambdaPat>> = Vec::new();
                let mut tail: Option<String> = None;
                let mut ok = true;
                loop {
                    match self.peek().cloned() {
                        Some(Tok::Id(v)) => { heads.push(v); tuple_heads.push(None); self.i += 1; }
                        Some(Tok::Atom(a)) if a == "_" => { heads.push(String::from("_")); tuple_heads.push(None); self.i += 1; }
                        Some(Tok::Op(o)) if o == "{" => {
                            if let Ok((pat, _)) = self.parse_arg_pat() {
                                heads.push(String::new());
                                tuple_heads.push(Some(pat));
                            } else { ok = false; break; }
                        }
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
                        if let Some(tp) = tuple_heads.get(k).and_then(|x| x.clone()) {
                            let z = Expr::Int(0);
                            let elem = Expr::Call(String::from("__tuple_get"), alloc::vec![z, cur.clone()]);
                            let tmp = alloc::format!("__hd_{}", self.i);
                            out.push(Stmt::Let(tmp.clone(), None, elem));
                            fn unpack(pat: &LambdaPat, value: Expr, out: &mut Vec<Stmt>) {
                                match pat {
                                    LambdaPat::Bind(b) => out.push(Stmt::Let(b.clone(), None, value)),
                                    LambdaPat::Tuple(ps) => {
                                        for (i, q) in ps.iter().enumerate() {
                                            let idx = Expr::Index(Box::new(value.clone()), Box::new(Expr::Int(i as i64)));
                                            unpack(q, idx, out);
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            unpack(&tp, Expr::Var(tmp), &mut out);
                        } else if h != "_" {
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
        // Reuse the clause-body grammar (bindings, tuple destructuring, nested case/receive/if).
        let body = self.parse_clause_body()?;
        if !matches!(self.peek(), Some(Tok::Atom(a)) if a == "end") { return Err("erl: expected end in fun".into()); }
        self.i += 1;
        Ok(body)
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

    fn expr(&mut self) -> Result<Expr, String> {
        // `andalso` / `orelse` (short-circuit boolean operators), looser than comparisons.
        let mut l = self.compare()?;
        loop {
            if self.at_atom("andalso") {
                self.i += 1;
                let r = self.compare()?;
                l = Expr::Call(String::from("__andalso"), alloc::vec![l, r]);
            } else if self.at_atom("orelse") {
                self.i += 1;
                let r = self.compare()?;
                l = Expr::Call(String::from("__orelse"), alloc::vec![l, r]);
            } else { break; }
        }
        Ok(l)
    }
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
                Some(Tok::Op(o)) if matches!(o.as_str(), "==" | "=/=" | "/=" | "!=" | "<" | ">" | "<=" | ">=") => o.clone(),
                _ => break,
            };
            self.i += 1;
            let r = self.addsub()?;
            let b = match op.as_str() {
                "==" => BinOp::Eq, "=/=" | "/=" | "!=" => BinOp::Ne, "<" => BinOp::Lt,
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
            // `++` concatenates both lists and strings: BinOp::Add concatenates strings in the
            // dynamic runtime and produces a fresh mutable list when both sides are lists.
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
                // Erlang `if Cond1 -> Body1; Cond2 -> Body2; true -> Body end` — each branch
                // body may bind variables and sequence expressions; represent each body as a
                // zero-arg lambda applied via `__apply`, selected by nested `__ternary`.
                let mut clauses: Vec<(Expr, Expr)> = Vec::new();
                loop {
                    if self.at_atom("end") { self.i += 1; break; }
                    let cond = if self.at_atom("true") {
                        self.i += 1;
                        Expr::Bool(true)
                    } else {
                        self.compare()?
                    };
                    self.expect_op("->")?;
                    let body = self.parse_clause_body()?;
                    let body_expr = Expr::Call(String::from("__apply"), alloc::vec![Expr::Lambda(Vec::new(), body)]);
                    clauses.push((cond, body_expr));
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
                Ok(Expr::Call(String::from("__proc_self"), Vec::new()))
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
                    // OTP `supervisor` behaviour API (init/1 -> {ok, {Flags, ChildSpecs}} with
                    // one_for_one/one_for_all/rest_for_one strategies; child spawn/restart/
                    // terminate/delete; which_children/count_children; stop via gen_server:stop).
                    match a.as_str() {
                        "supervisor:start_link" => return Ok(Expr::Call(String::from("__sup_start"), args)),
                        "supervisor:start_child" => return Ok(Expr::Call(String::from("__sup_start_child"), args)),
                        "supervisor:which_children" => return Ok(Expr::Call(String::from("__sup_which_children"), args)),
                        "supervisor:count_children" => return Ok(Expr::Call(String::from("__sup_count_children"), args)),
                        "supervisor:terminate_child" => return Ok(Expr::Call(String::from("__sup_terminate_child"), args)),
                        "supervisor:restart_child" => return Ok(Expr::Call(String::from("__sup_restart_child"), args)),
                        "supervisor:delete_child" => return Ok(Expr::Call(String::from("__sup_delete_child"), args)),
                        "supervisor:get_callback_module" => return Ok(Expr::Call(String::from("__sup_get_callback_module"), args)),
                        "supervisor:stop" => return Ok(Expr::Call(String::from("__sup_stop"), args)),
                        _ => {}
                    }
                    // `erlang:system_flag(schedulers_online, N)` / `erlang:system_info(schedulers_online)`:
                    // query/configure the number of Erlang schedulers. Setting >1 switches the
                    // runtime to real OS-thread parallel execution of lightweight processes.
                    if a == "erlang:system_flag" && args.len() == 2 {
                        let is_sched = matches!(&args[0], Expr::Str(s) if s == "schedulers_online");
                        if is_sched {
                            return Ok(Expr::Call(String::from("__erl_schedulers"), alloc::vec![Expr::Int(0), args[1].clone()]));
                        }
                        return Ok(Expr::Str(String::from("ok")));
                    }
                    if a == "erlang:system_info" && args.len() == 1 {
                        let is_sched = matches!(&args[0], Expr::Str(s) if s == "schedulers_online");
                        if is_sched {
                            return Ok(Expr::Call(String::from("__erl_schedulers"), alloc::vec![Expr::Int(1), Expr::Int(0)]));
                        }
                        return Ok(Expr::Int(0));
                    }
                    // `proplists:get_value(Key, List)` — key/value property list lookup.
                    if a == "proplists:get_value" && args.len() == 2 {
                        return Ok(Expr::Call(String::from("__proplists_get_value"), args));
                    }
                    // `lists:sort` / `lists:keyfind` / `lists:keymember` on keyed tuples.
                    if (a == "lists:keyfind" || a == "lists:keymember") && args.len() == 3 {
                        return Ok(Expr::Call(alloc::format!("__{}", a.replace(':', "_")), args));
                    }
                    // `is_pid/1` etc. keep as-is.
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
                    if a == "timer:sleep" && args.len() == 1 {
                        return Ok(Expr::Call(String::from("__erl_sleep"), args));
                    }
                    if a == "apply" && args.len() == 3 {
                        // Dynamic MFA call `apply(Mod, Fun, Args)` — Fun is a function-name atom
                        // (string here); dispatch is synthesized over this module's functions.
                        return Ok(Expr::Call(String::from("__erl_apply"), alloc::vec![args[1].clone(), args[2].clone()]));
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
                // List literal `[a, b, ...]` or list comprehension `[Expr || Pat <- List, Cond, ...]`.
                if self.at_op("]") { self.i += 1; return Ok(Expr::List(Vec::new())); }
                let first = self.expr()?;
                if self.at_op("||") {
                    self.i += 1; // ||
                    enum LC { Gen(LambdaPat, Expr), Filter(Expr) }
                    let mut items: Vec<LC> = Vec::new();
                    loop {
                        let save = self.i;
                        let is_gen = self.at_op("{") || matches!(self.peek(), Some(Tok::Id(_)));
                        if is_gen {
                            let pat = if self.at_op("{") {
                                self.parse_arg_pat()?.0
                            } else {
                                let v = match self.bump() { Some(Tok::Id(v)) => v, _ => String::new() };
                                if v == "_" { LambdaPat::Wild } else { LambdaPat::Bind(v) }
                            };
                            if self.at_op("<-") {
                                self.i += 1;
                                let list = self.expr()?;
                                items.push(LC::Gen(pat, list));
                                if self.at_op(",") { self.i += 1; continue; }
                                break;
                            }
                            self.i = save;
                        }
                        let cond = self.expr()?;
                        items.push(LC::Filter(cond));
                        if self.at_op(",") { self.i += 1; continue; }
                        break;
                    }
                    self.expect_op("]")?;
                    fn build(items: &[LC], expr: Expr) -> Expr {
                        let last_gen = items.iter().rposition(|it| matches!(it, LC::Gen(..)));
                        let Some(g) = last_gen else { return expr; };
                        let (pat, list) = match &items[g] { LC::Gen(p, l) => (p.clone(), l.clone()), _ => unreachable!() };
                        let next_gen = items[g + 1..].iter().position(|it| matches!(it, LC::Gen(..))).map(|k| g + 1 + k);
                        let end = next_gen.unwrap_or(items.len());
                        let mut stream = list;
                        // A generator pattern that is not a plain variable filters out non-matching
                        // elements (Erlang list-comprehension generator semantics).
                        if !matches!(pat, LambdaPat::Bind(_) | LambdaPat::Wild) {
                            let probe = Expr::Var(String::from("__m"));
                            let cond = pat_match_cond(&pat, &probe);
                            let pred = Expr::Lambda(alloc::vec![String::from("__m")], alloc::vec![Stmt::Return(cond)]);
                            stream = Expr::Call(String::from("lists:filter"), alloc::vec![pred, stream]);
                        }
                        for it in &items[g + 1..end] {
                            if let LC::Filter(c) = it {
                                let lam = Expr::LambdaCases(alloc::vec![(pat.clone(), alloc::vec![Stmt::Return(c.clone())])]);
                                stream = Expr::Call(String::from("lists:filter"), alloc::vec![lam, stream]);
                            }
                        }
                        let body = build(&items[end..], expr);
                        let map_lam = Expr::LambdaCases(alloc::vec![(pat, alloc::vec![Stmt::Return(body)])]);
                        Expr::Call(String::from("lists:map"), alloc::vec![map_lam, stream])
                    }
                    return Ok(build(&items, first));
                }
                // Cons cell `[Head | Tail]` -> `[Head] ++ Tail` (list concat).
                if self.at_op("|") {
                    self.i += 1;
                    let tail = self.expr()?;
                    self.expect_op("]")?;
                    let head = Expr::List(alloc::vec![first]);
                    return Ok(Expr::Bin(BinOp::Add, Box::new(head), Box::new(tail)));
                }
                let mut items = alloc::vec![first];
                while self.at_op(",") {
                    self.i += 1;
                    items.push(self.expr()?);
                }
                self.expect_op("]")?;
                Ok(Expr::List(items))
            }
            _ => Err("erl: bad primary".into()),
        }
    }
}

/// Build a boolean expression testing whether `arg` matches `pat` (used by the receive
/// predicate closure; binders don't matter for matching).
fn pat_match_cond(pat: &LambdaPat, arg: &Expr) -> Expr {
    match pat {
        LambdaPat::Wild | LambdaPat::Bind(_) => Expr::Bool(true),
        LambdaPat::Lit(lit) => Expr::Bin(BinOp::Eq, Box::new(arg.clone()), Box::new(lit.clone())),
        LambdaPat::Tuple(ps) => {
            let len = Expr::Call(String::from("len"), alloc::vec![arg.clone()]);
            let mut cond = Expr::Bin(BinOp::Eq, Box::new(len), Box::new(Expr::Int(ps.len() as i64)));
            for (i, q) in ps.iter().enumerate() {
                let elem = Expr::Index(Box::new(arg.clone()), Box::new(Expr::Int(i as i64)));
                let sub = pat_match_cond(q, &elem);
                cond = Expr::Bin(BinOp::And, Box::new(cond), Box::new(sub));
            }
            cond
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

/// Embedded OTP `supervisor` runtime (written in the same Erlang subset and parsed by this
/// parser): the `supervisor:*` behaviour API over a mutable map handle holding child specs
/// (start MFA, restart strategy, live pids) and real spawned child processes.
const SUPERVISOR_RUNTIME: &str = "%% OTP `supervisor` behaviour runtime (parsed by the eramo Erlang parser).\n%% A supervisor is a real lightweight process running `__sup_loop/1`; its state is a map\n%% `#{mod, orig, specs, restarts, stopped}`. Child specs are `#{id, pid, type, restart, start,\n%% modules}` (start = `{Mod, Fun, Args}`). `which_children/1` returns children in OTP's reverse\n%% declaration order with `undefined` for stopped pids; `count_children/1` reports\n%% `{specs, active, supervisors, workers}`.\n__sup_start(Mod, Args) ->\n  InitRes = init(Args),\n  InitBody = element(2, InitRes),\n  Flags = element(1, InitBody),\n  Specs = element(2, InitBody),\n  case maps:get(strategy, Flags) of\n    simple_one_for_one ->\n      %% one template child spec; children are added dynamically via start_child(Sup, Args)\n      Templ = __sup_make_child(hd(Specs)),\n      Sup = spawn(fun() -> __sup_boot_sof(Mod, Flags, Templ) end),\n      {ok, Sup};\n    _ ->\n      Sup = spawn(fun() -> __sup_boot(Mod, Flags, Specs) end),\n      {ok, Sup}\n  end.\n__sup_boot_sof(Mod, Flags, Templ) ->\n  State = #{mod => Mod, strategy => simple_one_for_one, intensity => maps:get(intensity, Flags),\n            restarts => 0, stopped => false, specs => [], tmpl => Templ},\n  __sup_loop(State).\n__sup_limit(Mod, Args, _Opts) ->\n  __sup_start(Mod, Args).\n__sup_boot(Mod, Flags, Specs) ->\n  State = #{mod => Mod, strategy => maps:get(strategy, Flags), intensity => maps:get(intensity, Flags),\n            restarts => 0, stopped => false, specs => []},\n  State2 = lists:foldl(fun(Spec, Acc) -> __sup_add_child(Acc, Spec) end, State, Specs),\n  __sup_loop(State2).\n__sup_loop(State) ->\n  receive\n    {supreq, Op, Arg, From} ->\n      {Reply, State2} = __sup_handle(Op, Arg, __sup_refresh(State)),\n      From ! {suprep, From, Reply},\n      case maps:get(stopped, State2) of\n        true -> ok;\n        false -> __sup_loop(State2)\n      end\n  end.\n__sup_call1(Sup, Op) -> __sup_call(Sup, Op, null).\n__sup_call(Sup, Op, Arg) ->\n  Me = self(),\n  Sup ! {supreq, Op, Arg, Me},\n  receive {suprep, Me, R} -> R end.\n__sup_make_child(Spec) ->\n  Start = maps:get(start, Spec),\n  Mod = element(1, Start),\n  Type = maps:get(type, Spec, worker),\n  Modules = maps:get(modules, Spec, [Mod]),\n  #{id => maps:get(id, Spec), pid => 0, type => Type, restart => maps:get(restart, Spec),\n    start => Start, mod => Mod, modules => Modules}.\n__sup_launch(Child) ->\n  Start = maps:get(start, Child),\n  Res = apply(element(1, Start), element(2, Start), element(3, Start)),\n  maps:put(pid, element(2, Res), Child).\n__sup_add_child(State, Spec) ->\n  Child = __sup_launch(__sup_make_child(Spec)),\n  %% OTP lists children newest-first (reverse declaration order).\n  maps:put(specs, lists:append([Child], maps:get(specs, State)), State).\n__sup_find(Specs, Id) ->\n  lists:foldl(fun(C, Acc) -> __sup_pick(C, Id, Acc) end, notfound, Specs).\n__sup_pick(C, Id, Acc) ->\n  if maps:get(id, C) == Id -> C; true -> Acc end.\n__sup_replace(Specs, C) ->\n  Id = maps:get(id, C),\n  lists:map(fun(X) -> if maps:get(id, X) == Id -> C; true -> X end end, Specs).\n__sup_replace_pid(Specs, OldPid, C) ->\n  lists:map(fun(X) -> if maps:get(pid, X) == OldPid -> C; true -> X end end, Specs).\n__sup_refresh(State) ->\n  %% Iterate by child id and re-resolve each child in the current state: a one_for_all /\n  %% rest_for_one restart replaces several children at once, so a stale snapshot of pids would\n  %% misclassify freshly-relaunched siblings as dead.\n  Ids = [maps:get(id, C) || C <- maps:get(specs, State)],\n  lists:foldl(fun(Id, Acc) -> __sup_check_id(Acc, Id) end, State, Ids).\n__sup_check_id(State, Id) ->\n  C = __sup_find(maps:get(specs, State), Id),\n  case C of\n    notfound -> State;\n    _ ->\n      Pid = maps:get(pid, C),\n      if is_process_alive(Pid) -> State;\n         Pid == 0 -> State;\n         true -> __sup_child_down(State, C)\n      end\n  end.\n__sup_child_down(State, C) ->\n  Kind = exit_kind(maps:get(pid, C)),\n  case maps:get(restart, C) of\n    temporary ->\n      %% temporary children are removed once they terminate (match by pid: simple_one_for_one\n      %% children all share the id `undefined`)\n      Pid = maps:get(pid, C),\n      Rest = lists:filter(fun(X) -> maps:get(pid, X) /= Pid end, maps:get(specs, State)),\n      maps:put(specs, Rest, State);\n    transient ->\n      if Kind == 1 ->\n           %% normal exit: keep the spec, pid=0, do not restart\n           OldPid = maps:get(pid, C),\n           C0 = maps:put(pid, 0, C),\n           maps:put(specs, __sup_replace_pid(maps:get(specs, State), OldPid, C0), State);\n         true -> __sup_restart_for(State, C)\n      end;\n    _ -> __sup_restart_for(State, C)\n  end.\n%% A child died and must be restarted. Count the restart against `intensity` and apply the\n%% configured strategy:\n%%   * one_for_one   - restart only the failed child;\n%%   * one_for_all   - terminate and restart every other child (temporary specs are removed);\n%%   * rest_for_one  - terminate and restart the children started after the failed one\n%%                     (temporary specs among them are removed; older children are untouched).\n__sup_restart_for(State, C) ->\n  N = maps:get(restarts, State),\n  Limit = maps:get(intensity, State),\n  if N >= Limit ->\n       __sup_shutdown(State);\n     true ->\n       S1 = maps:put(restarts, N + 1, State),\n       case maps:get(strategy, S1) of\n         one_for_all -> __sup_restart_all(S1, C);\n         rest_for_one -> __sup_restart_after(S1, C);\n         _ -> __sup_restart_one(S1, C)\n       end\n  end.\n__sup_restart_one(State, C) ->\n  OldPid = maps:get(pid, C),\n  C2 = __sup_launch(C),\n  Specs2 = case maps:get(id, C) of\n    undefined -> __sup_replace_pid(maps:get(specs, State), OldPid, C2);\n    _ -> __sup_replace(maps:get(specs, State), C2)\n  end,\n  maps:put(specs, Specs2, State).\n__sup_restart_all(State, _C) ->\n  Specs = maps:get(specs, State),\n  SpecsOut = lists:foldl(fun(X, Acc) -> __sup_all_step(Acc, X) end, [], Specs),\n  maps:put(specs, lists:reverse(SpecsOut), State).\n__sup_all_step(Acc, X) ->\n  case maps:get(restart, X) of\n    temporary -> Acc;\n    _ ->\n      Pid = maps:get(pid, X),\n      __sup_kill(Pid),\n      X2 = __sup_launch(X),\n      [X2 | Acc]\n  end.\n__sup_kill(Pid) ->\n  if is_pid(Pid) -> __sup_kill_live(Pid); true -> ok end.\n__sup_kill_live(Pid) ->\n  if is_process_alive(Pid) -> exit(Pid, shutdown); true -> ok end.\n__sup_restart_after(State, C) ->\n  Id = maps:get(id, C),\n  Specs = maps:get(specs, State),\n  St = lists:foldl(fun(X, Acc) -> __sup_after_step(Acc, Id, X) end, {before, []}, Specs),\n  {_, Rev} = St,\n  maps:put(specs, lists:reverse(Rev), State).\n%% Specs are newest-first; a rest_for_one restart relaunches the failed child and every child\n%% newer than it (temporary newer children are removed), leaving older children untouched.\n__sup_after_step({after, Out}, _Id, X) ->\n  {after, [X | Out]};\n__sup_after_step({before, Out}, Id, X) ->\n  Xid = maps:get(id, X),\n  if Xid == Id ->\n       X2 = __sup_launch(X),\n       {after, [X2 | Out]};\n     true ->\n       case maps:get(restart, X) of\n         temporary -> {before, Out};\n         _ ->\n           Pid = maps:get(pid, X),\n           __sup_kill(Pid),\n           X2 = __sup_launch(X),\n           {before, [X2 | Out]}\n       end\n  end.\n__sup_shutdown(State) ->\n  lists:map(fun(C) -> exit(maps:get(pid, C), shutdown) end, maps:get(specs, State)),\n  maps:put(specs, [], maps:put(stopped, true, State)).\n__sup_child_info(C) ->\n  Pid = maps:get(pid, C),\n  P1 = if is_process_alive(Pid) -> Pid; true -> undefined end,\n  {maps:get(id, C), P1, maps:get(type, C), maps:get(modules, C)}.\n__sup_sof_count(State) ->\n  Specs = maps:get(specs, State),\n  Active = length(lists:filter(fun(C) -> is_process_alive(maps:get(pid, C)) end, Specs)),\n  T = maps:get(tmpl, State),\n  Workers = if maps:get(type, T) == worker -> Active; true -> 0 end,\n  [{specs, 1}, {active, Active}, {supervisors, Active - Workers}, {workers, Workers}].\n__sup_handle(which, _Arg, State) ->\n  {lists:map(fun(C) -> __sup_child_info(C) end, maps:get(specs, State)), State};\n__sup_handle(count, _Arg, State) ->\n  case maps:get(strategy, State) of\n    simple_one_for_one -> {__sup_sof_count(State), State};\n    _ ->\n      Specs = maps:get(specs, State),\n      N = length(Specs),\n      Active = length(lists:filter(fun(C) -> is_process_alive(maps:get(pid, C)) end, Specs)),\n      Workers = length(lists:filter(fun(C) -> maps:get(type, C) == worker end, Specs)),\n      {[{specs, N}, {active, Active}, {supervisors, N - Workers}, {workers, Workers}], State}\n  end;\n__sup_handle(terminate, Id, State) ->\n  case maps:get(strategy, State) of\n    simple_one_for_one ->\n      Found = __sup_find_pid(maps:get(specs, State), Id),\n      __sup_handle_terminate_sof(State, Found);\n    _ ->\n      Found = __sup_find(maps:get(specs, State), Id),\n      __sup_handle_terminate(State, Found)\n  end;\n__sup_handle(restart, Id, State) ->\n  Found = __sup_find(maps:get(specs, State), Id),\n  __sup_handle_restart(State, Found);\n__sup_handle(delete, Id, State) ->\n  Found = __sup_find(maps:get(specs, State), Id),\n  __sup_handle_delete(State, Found);\n__sup_handle(start, Spec, State) ->\n  case maps:get(strategy, State) of\n    simple_one_for_one ->\n      %% Spec is the extra argument list for the template MFA.\n      T = maps:get(tmpl, State),\n      Start = maps:get(start, T),\n      Full = {element(1, Start), element(2, Start), element(3, Start) ++ Spec},\n      Child0 = maps:put(start, Full, T),\n      Child1 = maps:put(id, undefined, Child0),\n      Child2 = __sup_launch(Child1),\n      S2 = maps:put(specs, lists:append([Child2], maps:get(specs, State)), State),\n      {{ok, maps:get(pid, Child2)}, S2};\n    _ ->\n      Id = maps:get(id, Spec),\n      Found = __sup_find(maps:get(specs, State), Id),\n      __sup_handle_start(State, Spec, Found)\n  end;\n__sup_handle(getmod, _Arg, State) ->\n  {maps:get(mod, State), State};\n__sup_handle(stop, _Arg, State) ->\n  lists:map(fun(C) -> exit(maps:get(pid, C), shutdown) end, maps:get(specs, State)),\n  {ok, maps:put(stopped, true, State)};\n__sup_handle(_, _Arg, State) ->\n  {ok, State}.\n__sup_handle_terminate(State, notfound) ->\n  {{error, not_found}, State};\n__sup_handle_terminate(State, C) ->\n  exit(maps:get(pid, C), shutdown),\n  case maps:get(restart, C) of\n    temporary ->\n      Pid = maps:get(pid, C),\n      Rest = lists:filter(fun(X) -> maps:get(pid, X) /= Pid end, maps:get(specs, State)),\n      {ok, maps:put(specs, Rest, State)};\n    _ ->\n      C2 = maps:put(pid, 0, C),\n      {ok, maps:put(specs, __sup_replace(maps:get(specs, State), C2), State)}\n  end.\n__sup_find_pid(Specs, Pid) ->\n  lists:foldl(fun(C, Acc) -> __sup_pick_pid(C, Pid, Acc) end, notfound, Specs).\n__sup_pick_pid(C, Pid, Acc) ->\n  if maps:get(pid, C) == Pid -> C; true -> Acc end.\n__sup_handle_terminate_sof(State, notfound) ->\n  {{error, simple_one_for_one}, State};\n__sup_handle_terminate_sof(State, C) ->\n  Pid = maps:get(pid, C),\n  __sup_kill(Pid),\n  Rest = lists:filter(fun(X) -> maps:get(pid, X) /= Pid end, maps:get(specs, State)),\n  {ok, maps:put(specs, Rest, State)}.\n__sup_handle_restart(State, notfound) ->\n  case maps:get(strategy, State) of\n    simple_one_for_one -> {{error, simple_one_for_one}, State};\n    _ -> {{error, not_found}, State}\n  end;\n__sup_handle_restart(State, C) ->\n  case maps:get(strategy, State) of\n    simple_one_for_one -> {{error, simple_one_for_one}, State};\n    _ -> __sup_handle_restart_running(State, C)\n  end.\n__sup_handle_restart_running(State, C) ->\n  Pid = maps:get(pid, C),\n  if is_process_alive(Pid) -> {{error, running}, State};\n     true ->\n       C2 = __sup_launch(C),\n       {{ok, maps:get(pid, C2)}, maps:put(specs, __sup_replace(maps:get(specs, State), C2), State)}\n  end.\n__sup_handle_delete(State, notfound) ->\n  case maps:get(strategy, State) of\n    simple_one_for_one -> {{error, simple_one_for_one}, State};\n    _ -> {{error, not_found}, State}\n  end;\n__sup_handle_delete(State, C) ->\n  case maps:get(strategy, State) of\n    simple_one_for_one -> {{error, simple_one_for_one}, State};\n    _ -> __sup_handle_delete_running(State, C)\n  end.\n__sup_handle_delete_running(State, C) ->\n  Pid = maps:get(pid, C),\n  if is_process_alive(Pid) -> {{error, running}, State};\n     true ->\n       Id = maps:get(id, C),\n       Rest = lists:filter(fun(X) -> maps:get(id, X) /= Id end, maps:get(specs, State)),\n       {ok, maps:put(specs, Rest, State)}\n  end.\n__sup_handle_start(State, Spec, notfound) ->\n  S2 = __sup_add_child(State, Spec),\n  C2 = __sup_find(maps:get(specs, S2), maps:get(id, Spec)),\n  {{ok, maps:get(pid, C2)}, S2};\n__sup_handle_start(State, _Spec, _Found) ->\n  {{error, already_present}, State}.\n__sup_start_child(Sup, Spec) -> __sup_call(Sup, start, Spec).\n__sup_which_children(Sup) -> __sup_call(Sup, which, null).\n__sup_count_children(Sup) -> __sup_call(Sup, count, null).\n__sup_terminate_child(Sup, Id) -> __sup_call(Sup, terminate, Id).\n__sup_restart_child(Sup, Id) -> __sup_call(Sup, restart, Id).\n__sup_delete_child(Sup, Id) -> __sup_call(Sup, delete, Id).\n__sup_get_callback_module(Sup) -> __sup_call(Sup, getmod, null).\n__sup_stop(Sup) -> __sup_call(Sup, stop, null).\n";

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
            // Multi-clause function: dispatch on ALL parameters. Build a nested if-chain testing
            // each clause's parameter patterns in order (literals, tuple patterns, variable
            // binders); the first matching clause binds its variables and runs its body.
            let arg0 = params.first().map(|(v, _)| v.clone()).unwrap_or_else(|| String::from("__arg"));
            fn unpack_enc(enc: &str, value: Expr, binds: &mut Vec<Stmt>) {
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
                        unpack_enc(part, idx, binds);
                    }
                } else if let Some(name) = enc.strip_prefix('V') {
                    binds.push(Stmt::Let(name.to_string(), None, value));
                }
            }
            // Each clause -> (conds, binds, body). Outer param names are the first clause's
            // parameter list; later clauses refer to their own names bound inside the branch.
            let mut branches: Vec<(Vec<Expr>, Vec<Stmt>, Vec<Stmt>)> = Vec::new();
            for (ps, pat, b) in clauses.into_iter() {
                let mut conds: Vec<Expr> = Vec::new();
                let mut binds: Vec<Stmt> = Vec::new();
                for (k, (pn, _)) in ps.iter().enumerate() {
                    let outer_val = || Expr::Var(params.get(k).map(|(n, _)| n.clone()).unwrap_or_else(|| arg0.clone()));
                    if k == 0 {
                        match &pat {
                            Some(LambdaPat::Lit(lit)) => {
                                conds.push(Expr::Bin(BinOp::Eq, Box::new(outer_val()), Box::new(lit.clone())));
                            }
                            Some(LambdaPat::Tuple(_)) => {
                                if let Some(p) = &pat { conds.push(pat_match_cond(p, &outer_val())); }
                                if let Some(LambdaPat::Tuple(sub)) = &pat {
                                    for (i, q) in sub.iter().enumerate() {
                                        let idx = Expr::Index(Box::new(outer_val()), Box::new(Expr::Int(i as i64)));
                                        if let LambdaPat::Bind(name) = q {
                                            binds.push(Stmt::Let(name.clone(), None, idx));
                                        } else if let LambdaPat::Lit(lit) = q {
                                            conds.push(Expr::Bin(BinOp::Eq, Box::new(idx), Box::new(lit.clone())));
                                        }
                                    }
                                }
                            }
                            Some(LambdaPat::Bind(name)) => {
                                // Bind from outer value (name may differ from outer param name).
                                if Some(name) != params.get(0).map(|(n, _)| n).or(if pn != "_" && pn != "__arg0" { Some(pn) } else { None }) {
                                    binds.push(Stmt::Let(name.clone(), None, outer_val()));
                                }
                            }
                            _ => {}
                        }
                    } else if let Some(rest) = pn.strip_prefix("__lita:") {
                        conds.push(Expr::Bin(BinOp::Eq, Box::new(outer_val()), Box::new(Expr::Str(rest.to_string()))));
                    } else if let Some(rest) = pn.strip_prefix("__litn:") {
                        if let Ok(n) = rest.parse::<i64>() {
                            conds.push(Expr::Bin(BinOp::Eq, Box::new(outer_val()), Box::new(Expr::Int(n))));
                        }
                    } else if let Some(rest) = pn.strip_prefix("__lits:") {
                        conds.push(Expr::Bin(BinOp::Eq, Box::new(outer_val()), Box::new(Expr::Str(rest.to_string()))));
                    } else if let Some(rest) = pn.strip_prefix("__arg") {
                        if let Some((_idx, tail)) = rest.split_once('#') {
                            if let Some((enc, _binders)) = tail.split_once('#') {
                                // Tuple pattern arg: test literal positions and unpack binders.
                                // Pattern is encoded as T(...) with A<atom>/N<num>/V<var>/_ parts.
                                fn enc_cond(enc: &str, value: &Expr, conds: &mut Vec<Expr>, binds: &mut Vec<Stmt>) {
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
                                        conds.push(Expr::Bin(BinOp::Eq,
                                            Box::new(Expr::Call(String::from("len"), alloc::vec![value.clone()])),
                                            Box::new(Expr::Int(parts.len() as i64))));
                                        for (i, part) in parts.iter().enumerate() {
                                            let idx = Expr::Index(Box::new(value.clone()), Box::new(Expr::Int(i as i64)));
                                            enc_cond(part, &idx, conds, binds);
                                        }
                                    } else if let Some(a) = enc.strip_prefix('A') {
                                        conds.push(Expr::Bin(BinOp::Eq, Box::new(value.clone()), Box::new(Expr::Str(a.to_string()))));
                                    } else if let Some(n) = enc.strip_prefix('N') {
                                        if let Ok(nv) = n.parse::<i64>() {
                                            conds.push(Expr::Bin(BinOp::Eq, Box::new(value.clone()), Box::new(Expr::Int(nv))));
                                        }
                                    } else if let Some(v) = enc.strip_prefix('V') {
                                        binds.push(Stmt::Let(v.to_string(), None, value.clone()));
                                    }
                                }
                                enc_cond(enc, &outer_val(), &mut conds, &mut binds);
                            }
                        }
                    } else if pn != "_" && !pn.starts_with("__lit") {
                        if let Some((outer, _)) = params.get(k) {
                            if outer != pn {
                                binds.push(Stmt::Let(pn.clone(), None, Expr::Var(outer.clone())));
                            }
                        }
                    }
                }
                let mut body2 = binds;
                body2.extend(b);
                branches.push((conds, body2, Vec::new()));
            }
            // Fold from last to first into nested ifs.
            let mut else_branch: Vec<Stmt> = alloc::vec![Stmt::Return(Expr::Int(0))];
            for (conds, body2, _) in branches.into_iter().rev() {
                let cond = conds.into_iter().reduce(|a, b| Expr::Bin(BinOp::And, Box::new(a), Box::new(b)));
                else_branch = match cond {
                    Some(c) => alloc::vec![Stmt::If(c, body2, core::mem::take(&mut else_branch))],
                    None => body2,
                };
            }
            else_branch
        };
        funcs.push(Func { name, tparams: Vec::new(), params, ret: Ty::I64, body, is_static: false, is_export, defaults: Vec::new() });
    }
    // `apply(Fun, Args)` dynamic dispatch: synthesize a dispatcher over all user functions
    // (arity 0..3) so OTP child specs `{Mod, Fun, Args}` can start children dynamically.
    if (src.contains("apply(") || src.contains("supervisor:")) && !funcs.iter().any(|f| f.name == "__erl_apply") {
        let fns: Vec<(String, usize)> = funcs.iter().filter(|f| !f.name.starts_with("__")) .map(|f| (f.name.clone(), f.params.len())).collect();
        let mut chain: Vec<Stmt> = Vec::new();
        // Build: case Fun of "name" -> call; ... ; _ -> 0 end, guarded by arity.
        let mut cases: Vec<(LambdaPat, Vec<Stmt>)> = Vec::new();
        for (fname, arity) in &fns {
            if *arity > 3 { continue; }
            let mut args: Vec<Expr> = Vec::new();
            for k in 0..*arity {
                args.push(Expr::Call(String::from("__tuple_get"), alloc::vec![Expr::Int(k as i64), Expr::Var(String::from("__a"))]));
            }
            let len = Expr::Call(String::from("length"), alloc::vec![Expr::Var(String::from("__a"))]);
            let cond = Expr::Bin(BinOp::And,
                Box::new(Expr::Bin(BinOp::Eq, Box::new(Expr::Var(String::from("__f"))), Box::new(Expr::Str(fname.clone())))),
                Box::new(Expr::Bin(BinOp::Eq, Box::new(len), Box::new(Expr::Int(*arity as i64)))));
            cases.push((LambdaPat::Wild, alloc::vec![Stmt::If(cond, alloc::vec![Stmt::Return(Expr::Call(fname.clone(), args))], Vec::new())]));
        }
        let _ = &mut chain;
        let mut body: Vec<Stmt> = Vec::new();
        // Emit simple if-chain in a single function body using a multi-clause lambda dispatch on __f.
        for (fname, arity) in &fns {
            if *arity > 3 { continue; }
            let mut args: Vec<Expr> = Vec::new();
            for k in 0..*arity {
                args.push(Expr::Call(String::from("__tuple_get"), alloc::vec![Expr::Int(k as i64), Expr::Var(String::from("__a"))]));
            }
            let len = Expr::Call(String::from("length"), alloc::vec![Expr::Var(String::from("__a"))]);
            let cond = Expr::Bin(BinOp::And,
                Box::new(Expr::Bin(BinOp::Eq, Box::new(Expr::Var(String::from("__f"))), Box::new(Expr::Str(fname.clone())))),
                Box::new(Expr::Bin(BinOp::Eq, Box::new(len), Box::new(Expr::Int(*arity as i64)))));
            body.push(Stmt::If(cond, alloc::vec![Stmt::Return(Expr::Call(fname.clone(), args))], Vec::new()));
        }
        body.push(Stmt::Return(Expr::Int(0)));
        funcs.push(Func {
            name: String::from("__erl_apply"), tparams: Vec::new(),
            params: alloc::vec![(String::from("__f"), Ty::I64), (String::from("__a"), Ty::I64)],
            ret: Ty::I64, body, is_static: false, is_export: false, defaults: Vec::new(),
        });
    }
    // OTP `supervisor` behaviour: inject the embedded supervisor runtime (same Erlang subset,
    // parsed by this parser) when the module uses the `supervisor:` API. Runtime functions are
    // prefixed `__sup_` and never clash with user functions.
    if src.contains("supervisor:") && !funcs.iter().any(|f| f.name == "__sup_start") {
        let rt_ast = parse(SUPERVISOR_RUNTIME)?;
        for f in rt_ast.funcs {
            if !funcs.iter().any(|x| x.name == f.name) { funcs.push(f); }
        }
    }
    // Cooperative `timer:sleep/1`: enqueue a tick to ourselves and selectively receive it, so
    // the process scheduler runs other runnable processes before continuing.
    if src.contains("timer:sleep") && !funcs.iter().any(|f| f.name == "__erl_sleep") {
        let rt_ast = parse("__erl_sleep(_Ms) -> __erl_yield(), ok.\n__erl_yield() -> yield_now().")?;
        for f in rt_ast.funcs { if !funcs.iter().any(|x| x.name == f.name) { funcs.push(f); } }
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
        annotations: Vec::new(),
        annotation_uses: Vec::new(),
        struct_field_classes: alloc::collections::BTreeMap::new(),
        dart_typedefs: alloc::collections::BTreeMap::new(),
        declared_var_types: alloc::collections::BTreeMap::new(),
        iface_method_rets: alloc::collections::BTreeMap::new(),
        dart_structs: alloc::collections::BTreeMap::new(),
    })
}
