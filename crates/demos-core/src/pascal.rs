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
        if "+-*/<>=(),;:.[]".contains(c) {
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
        // repeat <stmts> until <cond>  — a do-while: run body, then loop while cond is FALSE.
        if self.at_id("repeat") {
            self.i += 1;
            let mut body = Vec::new();
            loop {
                while self.at_op(";") { self.i += 1; }
                if self.at_id("until") { self.i += 1; break; }
                if self.peek().is_none() { return Err("pas: unterminated repeat".into()); }
                body.push(self.stmt()?);
                if self.at_op(";") { self.i += 1; }
            }
            let cond = self.expr()?;
            // run body once, then while (not cond) run again:  body; while (not cond) body
            let not_cond = Expr::Not(Box::new(cond));
            return Ok(Stmt::Block(alloc::vec![
                Stmt::Block(body.clone()),
                Stmt::While(not_cond, body),
            ]));
        }
        if self.at_id("case") {
            return self.parse_case();
        }
        if self.at_id("for") {
            self.i += 1;
            let var = self.ident()?;
            self.expect_op(":=")?;
            let lo = self.expr()?;
            let down = self.at_id("downto");
            if down { self.i += 1; } else { self.expect_id("to")?; }
            let hi = self.expr()?;
            self.expect_id("do")?;
            let body = self.one_stmt()?;
            // ascending: i:=lo; while i<=hi do body; i:=i+1
            // descending: i:=lo; while i>=hi do body; i:=i-1
            let init = Stmt::Assign(var.clone(), lo);
            let cond = if down {
                Expr::Bin(BinOp::Ge, Box::new(Expr::Var(var.clone())), Box::new(hi))
            } else {
                Expr::Bin(BinOp::Le, Box::new(Expr::Var(var.clone())), Box::new(hi))
            };
            let mut b2 = vec_or(body);
            let step = Expr::Bin(
                if down { BinOp::Sub } else { BinOp::Add },
                Box::new(Expr::Var(var.clone())),
                Box::new(Expr::Int(1)),
            );
            b2.push(Stmt::Assign(var.clone(), step));
            return Ok(Stmt::Block(alloc::vec![init, Stmt::While(cond, b2)]));
        }
        // assignment or call
        let e = self.expr()?;
        if self.at_op(":=") {
            self.i += 1;
            let rhs = self.expr()?;
            match e {
                Expr::Var(name) => {
                    if self.result_var.as_deref() == Some(name.as_str()) {
                        return Ok(Stmt::Return(rhs));
                    }
                    return Ok(Stmt::Assign(name, rhs));
                }
                Expr::Field(b, f) => return Ok(Stmt::FieldAssign(*b, f, rhs)),
                Expr::Index(a, i) => return Ok(Stmt::IndexAssign(*a, *i, rhs)),
                _ => return Err("pas: bad assignment target".into()),
            }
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
        self.postfix()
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

    /// Is the token after the current identifier an `=`?  (detects `TName = class`.)
    fn at_op_next_eq(&self) -> bool { matches!(self.t.get(self.i + 1), Some(Tok::Op(o)) if o == "=") }

    /// Parse `TName = class|record <fields/methods> end`.  Methods are collected as Func with a
    /// `__cls__`-free name; fields become StructDecl.fields.  Returns None for non-class decls.
    fn parse_type_decl(&mut self) -> Result<Option<crate::StructDecl>, String> {
        let name = self.ident()?;
        if !self.at_op("=") { return Ok(None); }
        self.i += 1;
        let is_class = self.at_id("class") || self.at_id("record") || self.at_id("object");
        if !is_class {
            // `TName = integer;` etc. — skip a simple type alias.
            while !self.at_op(";") && self.peek().is_some() { self.i += 1; }
            return Ok(None);
        }
        self.i += 1; // class/record/object
        let mut fields = alloc::vec::Vec::new();
        let mut methods = alloc::vec::Vec::new();
        // optional `(TBase)` inheritance — skip
        if self.at_op("(") { while !self.at_op(")") && self.peek().is_some() { self.i += 1; } if self.at_op(")") { self.i += 1; } }
        while !self.at_id("end") && self.peek().is_some() {
            while self.at_op(";") { self.i += 1; }
            if self.at_id("end") { self.i += 1; break; }
            if self.at_id("private") || self.at_id("public") || self.at_id("protected") || self.at_id("published") {
                self.i += 1; continue;
            }
            if self.at_id("procedure") || self.at_id("function") {
                self.i += 1;
                let mname = self.ident()?;
                // params
                let mut params = alloc::vec::Vec::new();
                if self.at_op("(") {
                    self.i += 1;
                    while !self.at_op(")") && self.peek().is_some() {
                        let mut names = alloc::vec::Vec::new();
                        while let Some(Tok::Id(n)) = self.peek().cloned() {
                            names.push(n); self.i += 1;
                            if self.at_op(",") { self.i += 1; } else { break; }
                        }
                        if self.at_op(":") { self.i += 1; let _ = self.ident()?; }
                        for n in names { params.push((n, Ty::I64)); }
                        if self.at_op(";") { self.i += 1; } else { break; }
                    }
                    if self.at_op(")") { self.i += 1; }
                }
                if self.at_op(":") { self.i += 1; let _ = self.ident()?; }
                if self.at_op(";") { self.i += 1; }
                // forward decl (`procedure X;` in interface) has no body; skip until `begin` or `end`
                if !self.at_id("begin") {
                    // This is a forward declaration (common in Delphi interface sections).
                    methods.push(crate::Func { name: mname, tparams: alloc::vec::Vec::new(), params, ret: Ty::I64, body: alloc::vec::Vec::new(), is_static: false, is_export: false, defaults: Vec::new() });
                    continue;
                }
                // inline method body (rare) — parse it
                let saved = self.result_var.take();
                self.result_var = Some(mname.clone());
                let body = self.compound()?;
                self.result_var = saved;
                if self.at_op(";") { self.i += 1; }
                methods.push(crate::Func { name: mname, tparams: alloc::vec::Vec::new(), params, ret: Ty::I64, body, is_static: false, is_export: false, defaults: Vec::new() });
                continue;
            }
            // variant-record part: `case [tag:] TagType of 0: (w: integer); 1: (h: integer);`
            if self.at_id("case") {
                // skip `case [tagname :] tagtype of`
                self.i += 1;
                while !self.at_id("of") && self.peek().is_some() { self.i += 1; }
                if self.at_id("of") { self.i += 1; }
                // parse variant arms: `const[: (fields)] ;`  — collect the `(fields)` groups
                while !self.at_id("end") && self.peek().is_some() {
                    // skip the case label up to '(' or ';'
                    while !self.at_op("(") && !self.at_op(";") && !self.at_id("end") && self.peek().is_some() { self.i += 1; }
                    if self.at_id("end") { break; }
                    if self.at_op("(") {
                        self.i += 1;
                        // fields inside `(a, b: T; ...)` until ')'
                        while !self.at_op(")") && self.peek().is_some() {
                            if self.at_op(";") { self.i += 1; continue; }
                            let mut names = alloc::vec::Vec::new();
                            while let Some(Tok::Id(n)) = self.peek().cloned() {
                                names.push(n); self.i += 1;
                                if self.at_op(",") { self.i += 1; } else { break; }
                            }
                            if self.at_op(":") { self.i += 1; while !self.at_op(";") && !self.at_op(")") && self.peek().is_some() { self.i += 1; } }
                            for n in names { fields.push((n, Ty::I64)); }
                        }
                        if self.at_op(")") { self.i += 1; }
                    }
                    if self.at_op(";") { self.i += 1; }
                }
                continue;
            }
            // field declaration: `x, y: integer;`
            let mut names = alloc::vec::Vec::new();
            while let Some(Tok::Id(n)) = self.peek().cloned() {
                names.push(n); self.i += 1;
                if self.at_op(",") { self.i += 1; } else { break; }
            }
            if self.at_op(":") {
                self.i += 1;
                while !self.at_op(";") && !self.at_id("end") && self.peek().is_some() { self.i += 1; }
            }
            for n in names { fields.push((n, Ty::I64)); }
            if self.at_op(";") { self.i += 1; }
        }
        Ok(Some(crate::StructDecl { name, tparams: alloc::vec::Vec::new(), base: None, ifaces: Vec::new(), fields, methods }))
    }

    /// postfix: `o.f` field access and `a[i]` indexing (Object Pascal records/arrays).
    fn postfix(&mut self) -> Result<Expr, String> {
        let mut e = self.primary()?;
        loop {
            if self.at_op(".") {
                self.i += 1;
                let f = self.ident()?;
                if self.at_op("(") {
                    // method call `o.m(args)` -> Call("m", [o, args..])
                    self.i += 1;
                    let mut args = alloc::vec![e];
                    if !self.at_op(")") {
                        loop { args.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } }
                    }
                    self.expect_op(")")?;
                    e = Expr::Call(f, args);
                } else {
                    e = Expr::Field(Box::new(e), f);
                }
            } else if self.at_op("[") {
                self.i += 1;
                let idx = self.expr()?;
                self.expect_op("]")?;
                e = Expr::Index(Box::new(e), Box::new(idx));
            } else { break; }
        }
        Ok(e)
    }

    /// `case x of v1: s; v2, v3: s; else s end` — desugar to nested if-else on `x = v`.
    fn parse_case(&mut self) -> Result<Stmt, String> {
        self.i += 1; // case
        let scrut = self.expr()?;
        self.expect_id("of")?;
        let mut arms: alloc::vec::Vec<(alloc::vec::Vec<Expr>, alloc::vec::Vec<Stmt>)> = alloc::vec::Vec::new();
        let mut else_branch: alloc::vec::Vec<Stmt> = alloc::vec::Vec::new();
        loop {
            while self.at_op(";") { self.i += 1; }
            if self.at_id("end") { self.i += 1; break; }
            if self.at_id("else") {
                self.i += 1;
                let mut eb = alloc::vec::Vec::new();
                loop {
                    while self.at_op(";") { self.i += 1; }
                    if self.at_id("end") { self.i += 1; break; }
                    if self.peek().is_none() { return Err("pas: unterminated case else".into()); }
                    eb.push(self.stmt()?);
                    if self.at_op(";") { self.i += 1; }
                }
                else_branch = eb;
                break;
            }
            // labels: v1, v2: stmt
            let mut labels = alloc::vec::Vec::new();
            loop {
                labels.push(self.expr()?);
                if self.at_op(",") { self.i += 1; } else { break; }
            }
            self.expect_op(":")?;
            let stmt = self.one_stmt()?;
            arms.push((labels, vec_or(stmt)));
            if self.at_op(";") { self.i += 1; }
        }
        // fold arms into if-else
        let mut branch = else_branch;
        for (labels, body) in arms.into_iter().rev() {
            let mut cond: Option<Expr> = None;
            for l in labels {
                let cmp = Expr::Bin(BinOp::Eq, Box::new(scrut.clone()), Box::new(l));
                cond = Some(match cond { None => cmp, Some(c) => Expr::Bin(BinOp::Or, Box::new(c), Box::new(cmp)) });
            }
            if let Some(c) = cond {
                branch = alloc::vec![Stmt::If(c, body, branch)];
            }
        }
        Ok(Stmt::Block(branch))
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
    let mut structs = Vec::new();
    loop {
        while p.at_op(";") { p.i += 1; }
        if p.peek().is_none() { break; }
        // `program name;` — the rest is a main program: optional var/type decls then begin..end.
        if p.at_id("program") {
            p.i += 1;
            let _ = p.ident();
            if p.at_op(";") { p.i += 1; }
            // optional `type` section (before var): parse record/class type decls.
            if p.at_id("type") {
                p.i += 1;
                while !p.at_id("var") && !p.at_id("begin") && p.peek().is_some() {
                    if p.at_op(";") { p.i += 1; continue; }
                    if matches!(p.peek(), Some(Tok::Id(_))) && p.at_op_next_eq() {
                        if let Some(sd) = p.parse_type_decl()? { structs.push(sd); }
                        if p.at_op(";") { p.i += 1; }
                    } else {
                        p.i += 1;
                    }
                }
            }
            // optional `var` section before the main begin. Array vars `a: array[lo..hi] of T`
            // are initialised to a zeroed List so `a[i] := v` / `a[i]` / for-iteration work.
            let mut prologue: Vec<Stmt> = Vec::new();
            if p.at_id("var") {
                p.i += 1;
                while !p.at_id("begin") && p.peek().is_some() {
                    let mut names: Vec<String> = Vec::new();
                    while matches!(p.peek(), Some(Tok::Id(_))) {
                        if let Some(Tok::Id(n)) = p.peek().cloned() { names.push(n); }
                        p.i += 1;
                        if p.at_op(",") { p.i += 1; } else { break; }
                    }
                    if p.at_op(":") {
                        p.i += 1;
                        // `array [ lo .. hi ] of T` ?
                        if p.at_id("array") {
                            p.i += 1;
                            if p.at_op("[") { p.i += 1; }
                            let lo = match p.peek().cloned() { Some(Tok::Num(n)) => { p.i += 1; n } _ => 1 };
                            if p.at_op("..") { p.i += 1; }
                            let hi = match p.peek().cloned() { Some(Tok::Num(n)) => { p.i += 1; n } _ => lo };
                            while !p.at_op("]") && p.peek().is_some() { p.i += 1; }
                            if p.at_op("]") { p.i += 1; }
                            // `of T`
                            while !p.at_op(";") && !p.at_id("begin") && p.peek().is_some() { p.i += 1; }
                            let len = if hi >= lo { (hi - lo + 1) as usize } else { 0 };
                            for n in &names {
                                prologue.push(Stmt::Let(n.clone(), None, Expr::List(alloc::vec![Expr::Int(0); len])));
                            }
                        } else if let Some(Tok::Id(tyname)) = p.peek().cloned() {
                            p.i += 1;
                            let is_record = structs.iter().any(|sd| sd.name.eq_ignore_ascii_case(&tyname));
                            let is_builtin = matches!(tyname.to_ascii_lowercase().as_str(),
                                "integer"|"int"|"longint"|"shortint"|"byte"|"word"|"cardinal"
                                |"real"|"double"|"single"|"boolean"|"char"|"string"|"ansistring");
                            while !p.at_op(";") && p.peek().is_some() { p.i += 1; }
                            if is_record && !is_builtin {
                                for n in &names {
                                    prologue.push(Stmt::Let(n.clone(), None, Expr::Call(alloc::format!("__new_{}", tyname), alloc::vec::Vec::new())));
                                }
                            }
                        } else {
                            while !p.at_op(";") && p.peek().is_some() { p.i += 1; }
                        }
                    }
                    if p.at_op(";") { p.i += 1; } else { break; }
                }
            }
            let mut body = p.compound()?;
            if !prologue.is_empty() { prologue.append(&mut body); body = prologue; }
            // trailing `.` (program terminator)
            if p.at_op(".") { p.i += 1; }
            funcs.push(crate::Func { name: alloc::string::String::from("main"), tparams: alloc::vec::Vec::new(), params: alloc::vec::Vec::new(), ret: Ty::I64, body, is_static: false, is_export: false, defaults: Vec::new() });
            continue;
        }
        // `type` section: `TName = class ... end;` / `= record ... end;`
        if p.at_id("type") { p.i += 1; continue; }
        // `TName = class|record <members> end ;`  (TName is a type identifier)
        if matches!(p.peek(), Some(Tok::Id(_))) && p.at_op_next_eq() {
            if let Some(sd) = p.parse_type_decl()? { structs.push(sd); }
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
        funcs.push(Func { name, tparams: Vec::new(), params, ret: Ty::I64, body, is_static: false, is_export: false, defaults: Vec::new() });
    }
    if funcs.is_empty() { return Err("pas: no procedures".into()); }
    Ok(Ast {
        funcs,
        structs,
        memory: crate::MemoryModel::Manual,
        types: crate::TypeStrategy::WeakStatic,
        generics: crate::GenericsStrategy::Mono,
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
