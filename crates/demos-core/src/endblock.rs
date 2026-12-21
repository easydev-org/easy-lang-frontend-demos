//! A real **`end`-terminated block parser** for the Ruby / Lua / Julia / Elixir family.
//!
//! These languages share a shape a brace parser cannot model: blocks open with `def`/`function`/
//! `if`/`while`/`for` and close with a bare `end` (Julia/Lua/Elixir), or `end`/`end`-word. A
//! `Dialect` descriptor carries the per-language keywords and small syntactic differences, the way
//! a real frontend would specialise its grammar; the block *structure* is genuinely end-delimited.
//!
//! Produces the shared `demos_core::Ast`; AST→IR and semantics are reused.
#![allow(dead_code)]

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::format;
use alloc::vec::Vec;

use crate::{Ast, BinOp, Expr, Func, Stmt, Ty};

/// Per-language surface knobs for the `end`-block family.
/// Crystal/Ruby/Julia/Elixir: the last expression of a body (and of each `if` branch) is the
/// function's value. Convert a trailing `ExprStmt` into `Return`, recursing into `If` arms.
fn implicit_return_body(body: &mut alloc::vec::Vec<Stmt>) {
    // Recurse into If branches first so `if ...; 2; elsif ...; 1; else; 0; end` yields return 2/1/0.
    for st in body.iter_mut() {
        if let Stmt::If(_, then, els) = st {
            implicit_return_body(then);
            implicit_return_body(els);
        }
    }
    if matches!(body.last(), Some(Stmt::ExprStmt(_))) {
        if let Some(Stmt::ExprStmt(e)) = body.pop() {
            body.push(Stmt::Return(e));
        }
    }
}

pub struct Dialect {
    /// `def` (Ruby/Elixir), `function` (Lua/Julia).
    pub fn_kw: &'static str,
    /// `if` keyword (all of them use `if`).
    pub if_kw: &'static str,
    /// `elif`/`elseif` spelling, if any (Elixir: `else`; Ruby: `elsif`; Lua: `elseif`; Julia: `elseif`).
    pub elif_kw: &'static str,
    /// `else` keyword.
    pub else_kw: &'static str,
    /// `end` keyword.
    pub end_kw: &'static str,
    /// `while` keyword (Lua: `while`; Ruby: `while`; Julia: `while`).
    pub while_kw: &'static str,
    /// `for` keyword.
    pub for_kw: &'static str,
    /// `in`/`=` spelling for the loop header, and whether `range`/`in` style is used.
    pub for_in: &'static str,
    /// `return` keyword.
    pub ret_kw: &'static str,
    /// Print builtin spelling.
    pub print: &'static str,
    /// Does the language use `&` for "block/closure" or a pipe for chaining? (Elixir `|>`).
    pub pipe: bool,
    /// Crystal/Ruby/Julia: the last expression of a function (and each branch) is its value.
    pub implicit_return: bool,
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Id(String),
    Num(i64),
    Float(f64),
    Str(String),
    Op(String),
    Newline,
}

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let b: Vec<char> = src.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i];
        match c {
            '\n' => { out.push(Tok::Newline); i += 1; }
            ' ' | '\t' | '\r' => { i += 1; }
            '#' => { while i < b.len() && b[i] != '\n' { i += 1; } }
            '"' | '\'' => {
                let q = c; i += 1;
                let mut s = String::new();
                while i < b.len() && b[i] != q {
                    if b[i] == '\\' && i + 1 < b.len() { i += 1; }
                    s.push(b[i]); i += 1;
                }
                if i >= b.len() { return Err("end: unterminated string".into()); }
                i += 1;
                out.push(Tok::Str(s));
            }
            c if c.is_ascii_digit() => {
                let mut s = String::new();
                while i < b.len() && b[i].is_ascii_digit() { s.push(b[i]); i += 1; }
                // Floating-point literal: digits '.' digits (but not `..` range).
                if i + 1 < b.len() && b[i] == '.' && b[i + 1].is_ascii_digit() {
                    s.push('.'); i += 1;
                    while i < b.len() && b[i].is_ascii_digit() { s.push(b[i]); i += 1; }
                    out.push(Tok::Float(s.parse().map_err(|_| "end: float")?));
                } else {
                    out.push(Tok::Num(s.parse().map_err(|_| "end: int")?));
                }
            }
            c if c.is_alphabetic() || c == '_' => {
                let mut s = String::new();
                // module-qualified names (Elixir `IO.puts`) keep the dot in the identifier.
                while i < b.len() && (b[i].is_alphanumeric() || b[i] == '_' || b[i] == '.') {
                    s.push(b[i]);
                    i += 1;
                }
                out.push(Tok::Id(s));
            }
            _ => {
                let two: String = b[i..core::cmp::min(i + 2, b.len())].iter().collect();
                if matches!(two.as_str(), "==" | "!=" | "<=" | ">=" | "+=" | "-=" | "*=" | "/=" | "->" | "|>" | "..") {
                    out.push(Tok::Op(two)); i += 2; continue;
                }
                if "+-*/%<>=(),[]|:{}.;".contains(c) {
                    out.push(Tok::Op(c.to_string())); i += 1; continue;
                }
                return Err("end: unexpected char".into());
            }
        }
    }
    Ok(out)
}

struct P {
    /// Lifted anonymous functions (Crystal `->(x){..}`): name -> Func, appended to the AST.
    lambdas: alloc::vec::Vec<crate::Func>,
    t: Vec<Tok>,
    i: usize,
    d: &'static Dialect,
    /// Collected top-level functions.
    funcs: Vec<Func>,
}

impl P {
    fn peek(&self) -> Option<&Tok> { self.t.get(self.i) }
    fn bump(&mut self) -> Option<Tok> { let r = self.t.get(self.i).cloned(); self.i += 1; r }
    fn at_id(&self, s: &str) -> bool { matches!(self.peek(), Some(Tok::Id(x)) if x == s) }
    fn skip_newlines(&mut self) { while matches!(self.peek(), Some(Tok::Newline)) { self.i += 1; } }

    /// Parse statements until we hit `end` (consumed by caller) or EOF.
    fn block(&mut self) -> Result<Vec<Stmt>, String> {
        let mut out = Vec::new();
        loop {
            self.skip_newlines();
            let Some(tok) = self.peek() else { break };
            if let Tok::Id(w) = tok {
                if w == self.d.end_kw || w == self.d.else_kw || w == self.d.elif_kw || w == "rescue" { break; }
            }
            // a new `def`/`function` at statement level is actually a top-level function only in the
            // outer parse; inside a block it's unsupported.
            let st = self.stmt()?;
            out.push(st);
        }
        Ok(out)
    }

    /// Some dialects spell the block opener: Lua `if c then` / `while c do` / `for ... do`.
    /// Skip an optional `then`/`do` token before parsing the body.
    fn skip_then_do(&mut self) {
        if self.at_id("then") || self.at_id("do") { self.i += 1; }
    }

    fn expect_end(&mut self) -> Result<(), String> {
        self.skip_newlines();
        if self.at_id(self.d.end_kw) { self.i += 1; Ok(()) } else { Err("end: expected end".into()) }
    }

    fn stmt(&mut self) -> Result<Stmt, String> {
        self.skip_newlines();
        let tok = self.peek().cloned().ok_or("end: eof")?;
        if let Tok::Id(w) = &tok {
            match w.as_str() {
                x if x == self.d.if_kw => return self.if_stmt(),
                x if x == self.d.while_kw => return self.while_stmt(),
                x if x == self.d.for_kw => return self.for_stmt(),
                "begin" => {
                    // Crystal/Ruby `begin ... rescue e ... end` -> Stmt::Try.
                    self.i += 1;
                    let body = self.block()?;
                    let mut cvar: Option<String> = None;
                    let mut handler: Vec<Stmt> = Vec::new();
                    self.skip_newlines();
                    if self.at_id("rescue") {
                        self.i += 1;
                        if matches!(self.peek(), Some(Tok::Id(_))) { if let Some(Tok::Id(n)) = self.peek().cloned() { cvar = Some(n); self.i += 1; } }
                        self.skip_newlines();
                        handler = self.block()?;
                    }
                    self.expect_end()?;
                    self.eat_newline();
                    return Ok(Stmt::Try(body, cvar, None, handler, alloc::vec::Vec::new()));
                }
                "raise" => {
                    self.i += 1;
                    let e = self.expr()?;
                    self.eat_newline();
                    return Ok(Stmt::Throw(e));
                }
                x if x == self.d.ret_kw => {
                    self.i += 1;
                    let e = self.expr()?;
                    self.eat_newline();
                    return Ok(Stmt::Return(e));
                }
                _ => {}
            }
        }
        // declaration keyword: `local x = e` (Lua), `var/let x = e` — treat as a Let.
        if matches!(&tok, Tok::Id(w) if w == "local" || w == "var" || w == "let" || w == "val") {
            self.i += 1;
            let name = match self.bump() { Some(Tok::Id(n)) => n, _ => return Err("end: decl name".into()) };
            // optional `: Type` annotation (Julia/Elixir/Kotlin)
            if matches!(self.peek(), Some(Tok::Op(o)) if o == ":") { self.i += 1; let _ = self.bump(); }
            let e = if matches!(self.peek(), Some(Tok::Op(o)) if o == "=") {
                self.i += 1;
                self.expr()?
            } else { Expr::Int(0) };
            self.eat_newline();
            return Ok(Stmt::Let(name, None, e));
        }
        // Crystal/Ruby block iteration: `xs.each { |x| body }` (or `xs.each do |x| .. end`).
        if let Tok::Id(n) = tok.clone() {
            if let Some(recv) = n.strip_suffix(".each") {
                let save = self.i;
                self.i += 1;
                if matches!(self.peek(), Some(Tok::Op(o)) if o == "{") {
                    self.i += 1;
                    // optional `|x|` block param
                    let mut var = String::from("_");
                    if matches!(self.peek(), Some(Tok::Op(o)) if o == "|") {
                        self.i += 1;
                        if let Some(Tok::Id(pn)) = self.peek().cloned() { var = pn; self.i += 1; }
                        while !matches!(self.peek(), Some(Tok::Op(o)) if o == "|") && self.peek().is_some() { self.i += 1; }
                        if matches!(self.peek(), Some(Tok::Op(o)) if o == "|") { self.i += 1; }
                    }
                    let mut body: alloc::vec::Vec<Stmt> = alloc::vec::Vec::new();
                    loop {
                        self.skip_newlines();
                        if matches!(self.peek(), Some(Tok::Op(o)) if o == "}") { self.i += 1; break; }
                        if self.peek().is_none() { return Err("end: unterminated block".into()); }
                        if matches!(self.peek(), Some(Tok::Op(o)) if o == ";") { self.i += 1; continue; }
                        body.push(self.stmt()?);
                    }
                    self.eat_newline();
                    return Ok(Stmt::ForEach(var, Expr::Var(recv.to_string()), body));
                }
                self.i = save;
            }
        }
        // expression statement or assignment
        let e = self.expr()?;
        // assignment if next is `=`
        if let (Expr::Var(name), Some(Tok::Op(op))) = (&e, self.peek()) {
            if op == "=" {
                self.i += 1;
                let rhs = self.expr()?;
                self.eat_newline();
                return Ok(Stmt::Assign(name.clone(), rhs));
            }
        }
        self.eat_newline();
        Ok(Stmt::ExprStmt(e))
    }

    fn eat_newline(&mut self) {
        // consume a trailing newline if present; semicolons/`;` too
        while matches!(self.peek(), Some(Tok::Newline)) || matches!(self.peek(), Some(Tok::Op(o)) if o == ";") {
            self.i += 1;
        }
    }

    fn if_stmt(&mut self) -> Result<Stmt, String> {
        self.i += 1; // if
        let cond = self.expr()?;
        self.skip_then_do();
        self.eat_newline();
        let then = self.block()?;
        self.skip_newlines();
        let mut els = Vec::new();
        if self.at_id(self.d.elif_kw) {
            // treat as nested if in else branch
            let sub = self.if_stmt()?; // consumes its own end
            els = alloc::vec![sub];
            return Ok(Stmt::If(cond, then, els));
        }
        if self.at_id(self.d.else_kw) {
            self.i += 1;
            self.eat_newline();
            els = self.block()?;
            self.skip_newlines();
        }
        self.expect_end()?;
        Ok(Stmt::If(cond, then, els))
    }

    fn while_stmt(&mut self) -> Result<Stmt, String> {
        self.i += 1;
        let cond = self.expr()?;
        self.skip_then_do();
        self.eat_newline();
        let body = self.block()?;
        self.expect_end()?;
        Ok(Stmt::While(cond, body))
    }

    fn for_stmt(&mut self) -> Result<Stmt, String> {
        // for x in range(e)  /  for i = a, b  (Lua numeric for)  /  for x in list
        self.i += 1;
        let var = match self.bump() { Some(Tok::Id(v)) => v, _ => return Err("end: for var".into()) };
        // skip `in` or `=`
        if self.at_id("in") { self.i += 1; }
        else if matches!(self.peek(), Some(Tok::Op(o)) if o == "=") { self.i += 1; }
        // Lua numeric for: `for i = a, b do` — we support the `range(n)` / `in <expr>` forms here.
        let hi = if self.at_id("range") {
            self.i += 1;
            self.expect_op("(")?;
            let e = self.expr()?;
            self.expect_op(")")?;
            e
        } else {
            self.expr()?
        };
        // optional `do` (Lua)
        if self.at_id("do") { self.i += 1; }
        self.eat_newline();
        let body = self.block()?;
        self.expect_end()?;
        // desugar into index loop
        let zero = Stmt::Let(var.clone(), None, Expr::Int(0));
        let cond = Expr::Bin(BinOp::Lt, Box::new(Expr::Var(var.clone())), Box::new(hi));
        let mut b2 = body;
        let one = Expr::Bin(BinOp::Add, Box::new(Expr::Var(var.clone())), Box::new(Expr::Int(1)));
        b2.push(Stmt::Assign(var.clone(), one));
        Ok(Stmt::Block(alloc::vec![zero, Stmt::While(cond, b2)]))
    }

    fn expect_op(&mut self, s: &str) -> Result<(), String> {
        if matches!(self.peek(), Some(Tok::Op(o)) if o == s) { self.i += 1; Ok(()) }
        else { Err("end: expected op".into()) }
    }

    // ---- expressions ----
    fn expr(&mut self) -> Result<Expr, String> { self.compare() }
    fn compare(&mut self) -> Result<Expr, String> {
        let mut l = self.addsub()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Op(o)) if matches!(o.as_str(), "==" | "!=" | "<" | ">" | "<=" | ">=") => o.clone(),
                Some(Tok::Id(w)) if w == "and" || w == "or" => format!("kw:{}", w),
                _ => break,
            };
            self.i += 1;
            let r = self.addsub()?;
            let b = match op.as_str() {
                "==" => BinOp::Eq, "!=" => BinOp::Ne, "<" => BinOp::Lt, ">" => BinOp::Gt,
                "<=" => BinOp::Le, ">=" => BinOp::Ge, "kw:and" => BinOp::And, "kw:or" => BinOp::Or,
                _ => unreachable!(),
            };
            l = Expr::Bin(b, Box::new(l), Box::new(r));
        }
        Ok(l)
    }
    fn addsub(&mut self) -> Result<Expr, String> {
        let mut l = self.muldiv()?;
        loop {
            let op = match self.peek() { Some(Tok::Op(o)) if o == "+" || o == "-" || o == ".." => o.clone(), _ => break };
            self.i += 1;
            let r = self.muldiv()?;
            // `..` is Lua string concatenation -> Add (runtime concatenates strings).
            l = Expr::Bin(if op == "-" { BinOp::Sub } else { BinOp::Add }, Box::new(l), Box::new(r));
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
        if matches!(self.peek(), Some(Tok::Op(o)) if o == "-") { self.i += 1; return Ok(Expr::Neg(Box::new(self.unary()?))); }
        self.primary()
    }
    fn primary(&mut self) -> Result<Expr, String> {
        match self.bump() {
            Some(Tok::Num(n)) => Ok(Expr::Int(n)),
            Some(Tok::Float(f)) => Ok(Expr::Float(f)),
            Some(Tok::Str(s)) => Ok(Expr::Str(s)),
            Some(Tok::Id(name)) => {
                // Elixir anonymous function: `fn params -> body end` (single clause).
                if name == "fn" {
                    // One or more clauses `pat -> body` separated by `;`, closed by `end`.
                    // Single simple clause (all binders) -> Expr::Lambda; otherwise LambdaCases.
                    let mut clauses: alloc::vec::Vec<(crate::LambdaPat, alloc::vec::Vec<Stmt>)> = alloc::vec::Vec::new();
                    loop {
                        self.skip_newlines();
                        // Parse one pattern head (a literal, a binder, or `_`), no commas yet.
                        let pat = match self.peek().cloned() {
                            Some(Tok::Op(o)) if o == "_" => { self.i += 1; crate::LambdaPat::Wild }
                            Some(Tok::Num(n)) => { self.i += 1; crate::LambdaPat::Lit(Expr::Int(n)) }
                            Some(Tok::Float(f)) => { self.i += 1; crate::LambdaPat::Lit(Expr::Float(f)) }
                            Some(Tok::Str(t)) => { self.i += 1; crate::LambdaPat::Lit(Expr::Str(t)) }
                            Some(Tok::Id(w)) if w == "true" || w == "True" => { self.i += 1; crate::LambdaPat::Lit(Expr::Bool(true)) }
                            Some(Tok::Id(w)) if w == "false" || w == "False" => { self.i += 1; crate::LambdaPat::Lit(Expr::Bool(false)) }
                            Some(Tok::Id(w)) => { self.i += 1; crate::LambdaPat::Bind(w) }
                            _ => return Err("end: bad fn pattern".into()),
                        };
                        // consume any extra params (multi-arg not modelled by LambdaCases) up to ->
                        while !matches!(self.peek(), Some(Tok::Op(o)) if o == "->") {
                            match self.peek().cloned() {
                                Some(Tok::Op(o)) if o == "," => self.i += 1,
                                Some(Tok::Id(_)) | Some(Tok::Num(_)) => self.i += 1,
                                None => return Err("end: bad fn params".into()),
                                _ => break,
                            }
                        }
                        self.expect_op("->")?;
                        self.skip_newlines();
                        let mut bodyv = alloc::vec![self.stmt()?];
                        if self.d.implicit_return { implicit_return_body(&mut bodyv); }
                        clauses.push((pat, bodyv));
                        self.skip_newlines();
                        // `eat_newline` may already have consumed the `;`; a following clause is
                        // present iff the next token is not `end` / EOF.
                        if matches!(self.peek(), Some(Tok::Op(o)) if o == ";") { self.i += 1; }
                        self.skip_newlines();
                        let at_end = matches!(self.peek(), Some(Tok::Id(w)) if w == "end") || self.peek().is_none();
                        if at_end { break; } else { continue; }
                    }
                    // consume trailing `end`
                    loop {
                        self.skip_newlines();
                        match self.peek() {
                            Some(Tok::Id(w)) if w == "end" => { self.i += 1; break; }
                            None => break,
                            _ => { self.i += 1; }
                        }
                    }
                    // Single all-binder clause -> plain Lambda (no case dispatch needed).
                    if clauses.len() == 1 {
                        if let (crate::LambdaPat::Bind(p), body) = &clauses[0] {
                            return Ok(Expr::Lambda(alloc::vec![p.clone()], body.clone()));
                        }
                    }
                    return Ok(Expr::LambdaCases(clauses));
                }
                if name == "true" || name == "True" { return Ok(Expr::Bool(true)); }
                if name == "false" || name == "False" { return Ok(Expr::Bool(false)); }
                let is_print = name == self.d.print;
                if self.peek() == Some(&Tok::Op("(".to_string())) {
                    self.i += 1;
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Tok::Op(p)) if p == ")") {
                        loop {
                            args.push(self.expr()?);
                            if matches!(self.peek(), Some(Tok::Op(c)) if c == ",") { self.i += 1; } else { break; }
                        }
                    }
                    self.expect_op(")")?;
                    let fname = if is_print { "print".to_string() } else { name };
                    return Ok(Expr::Call(fname, args));
                }
                // Ruby method call without parens `puts x` -> print
                if is_print {
                    // treat a following expression as its argument
                    if matches!(self.peek(), Some(Tok::Id(_)) | Some(Tok::Str(_)) | Some(Tok::Num(_)) | Some(Tok::Float(_))) {
                        let a = self.expr()?;
                        return Ok(Expr::Call("print".to_string(), alloc::vec![a]));
                    }
                }
                // `f.call(args)` where `f` is a variable holding a function value -> indirect call.
                if matches!(self.peek(), Some(Tok::Op(o)) if o == ".") {
                    let save = self.i;
                    self.i += 1;
                    let is_call = matches!(self.peek(), Some(Tok::Id(m)) if m == "call");
                    if is_call {
                        self.i += 1;
                        if self.expect_op("(").is_ok() {
                            let mut args = alloc::vec::Vec::new();
                            if !matches!(self.peek(), Some(Tok::Op(o)) if o == ")") {
                                loop { args.push(self.expr()?); if matches!(self.peek(), Some(Tok::Op(o)) if o == ",") { self.i += 1; } else { break; } }
                            }
                            let _ = self.expect_op(")");
                            return Ok(Expr::Call(name, args));
                        }
                    }
                    self.i = save;
                }
                // Postfix index `name[idx]` (and chained `a[i][j]`): Elixir access via Access.
                let mut var = Expr::Var(name);
                while matches!(self.peek(), Some(Tok::Op(o)) if o == "[") {
                    self.i += 1;
                    let idx = self.expr()?;
                    self.expect_op("]")?;
                    var = Expr::Index(alloc::boxed::Box::new(var), alloc::boxed::Box::new(idx));
                }
                Ok(var)
            }
            Some(Tok::Op(o)) if o == "[" => {
                let mut xs = alloc::vec::Vec::new();
                while !matches!(self.peek(), Some(Tok::Op(o)) if o == "]") {
                    xs.push(self.expr()?);
                    if matches!(self.peek(), Some(Tok::Op(o)) if o == ",") { self.i += 1; } else { break; }
                }
                self.expect_op("]")?;
                Ok(Expr::List(xs))
            }
            Some(Tok::Op(o)) if o == "(" => {
                let e = self.expr()?;
                self.expect_op(")")?;
                // `(expr).call(args)` — invoking a parenthesised function value.
                if matches!(self.peek(), Some(Tok::Op(o)) if o == ".") {
                    let save = self.i;
                    self.i += 1;
                    if matches!(self.peek(), Some(Tok::Id(m)) if m == "call") {
                        self.i += 1;
                        if self.expect_op("(").is_ok() {
                            let mut args = alloc::vec::Vec::new();
                            if !matches!(self.peek(), Some(Tok::Op(o)) if o == ")") {
                                loop { args.push(self.expr()?); if matches!(self.peek(), Some(Tok::Op(o)) if o == ",") { self.i += 1; } else { break; } }
                            }
                            let _ = self.expect_op(")");
                            // e is a Lambda literal, or a FnRef/Var naming a function value.
                            if matches!(e, Expr::Lambda(..)) {
                                let mut all = alloc::vec![e];
                                all.extend(args);
                                return Ok(Expr::Call(alloc::format!("__apply"), all));
                            }
                            if let Expr::FnRef(nm) | Expr::Var(nm) = e { return Ok(Expr::Call(nm, args)); }
                            return Ok(e);
                        }
                    }
                    self.i = save;
                }
                Ok(e)
            }
            Some(Tok::Op(o)) if o == "->" => {
                // Crystal lambda `->(x, y) { body }` -> lift to a top-level `__lambda_N`.
                let mut params = alloc::vec::Vec::new();
                self.expect_op("(")?;
                while !matches!(self.peek(), Some(Tok::Op(o)) if o == ")") {
                    match self.bump() { Some(Tok::Id(pn)) => params.push((pn, Ty::I64)), Some(Tok::Op(c)) if c == "," => {}, _ => break }
                }
                self.expect_op(")")?;
                self.expect_op("{")?;
                // body: statements separated by `;` or newlines until `}`
                let mut body: alloc::vec::Vec<Stmt> = alloc::vec::Vec::new();
                loop {
                    self.skip_newlines();
                    if matches!(self.peek(), Some(Tok::Op(o)) if o == "}") { self.i += 1; break; }
                    if self.peek().is_none() { return Err("end: unterminated lambda".into()); }
                    if matches!(self.peek(), Some(Tok::Op(o)) if o == ";") { self.i += 1; continue; }
                    let st = self.stmt()?;
                    body.push(st);
                }
                if self.d.implicit_return { implicit_return_body(&mut body); }
                // Produce a shared Lambda node so the common lift pass handles captures.
                let param_names: alloc::vec::Vec<String> = params.iter().map(|(n, _)| n.clone()).collect();
                let _ = self.lambdas.len();
                let lam = Expr::Lambda(param_names, body);
                // Immediate invocation `.call(args)` / `.(args)` / `(args)` on the lambda literal:
                // wrap into `__apply(lam, args)` which the emitter resolves to an indirect call.
                if matches!(self.peek(), Some(Tok::Op(o)) if o == ".") {
                    self.i += 1;
                    if let Some(Tok::Id(m)) = self.peek().cloned() { if m == "call" { self.i += 1; } }
                    if self.expect_op("(").is_ok() {
                        let mut args = alloc::vec![lam];
                        if !matches!(self.peek(), Some(Tok::Op(o)) if o == ")") {
                            loop { args.push(self.expr()?); if matches!(self.peek(), Some(Tok::Op(o)) if o == ",") { self.i += 1; } else { break; } }
                        }
                        let _ = self.expect_op(")");
                        return Ok(Expr::Call(alloc::format!("__apply"), args));
                    }
                }
                Ok(lam)
            }
            _ => Err("end: bad primary".into()),
        }
    }
}

/// Parse a program with the given dialect; the `main` function is the entry.
pub fn parse(src: &str, d: &'static Dialect) -> Result<Ast, String> {
    let toks = tokenize(src)?;
    let mut p = P { t: toks, i: 0, d, funcs: Vec::new(), lambdas: Vec::new() };
    // Top level: sequences of `def`/`function name(params) ... end`.
    loop {
        p.skip_newlines();
        if p.peek().is_none() { break; }
        let Some(Tok::Id(w)) = p.peek().cloned() else { return Err("end: top-level must be a function".into()) };
        if w != d.fn_kw {
            // allow top-level `main` body without a fn keyword? no — require fn_kw.
            return Err("end: expected a function definition".into());
        }
        p.i += 1;
        let name = match p.bump() { Some(Tok::Id(n)) => n, _ => return Err("end: fn name".into()) };
        let mut params = Vec::new();
        // optional `(params)` ; Ruby allows `def f(x)` or `def f x`
        if matches!(p.peek(), Some(Tok::Op(o)) if o == "(") {
            p.i += 1;
            while !matches!(p.peek(), Some(Tok::Op(o)) if o == ")") {
                match p.peek().cloned() {
                    Some(Tok::Id(param)) => { params.push((param, Ty::I64)); p.i += 1; }
                    Some(Tok::Op(o)) if o == "," => { p.i += 1; }
                    _ => break,
                }
            }
            p.expect_op(")")?;
        } else {
            // Ruby `def f a, b`
            while let Some(Tok::Id(param)) = p.peek().cloned() {
                // stop at newline
                params.push((param, Ty::I64));
                p.i += 1;
                if matches!(p.peek(), Some(Tok::Op(o)) if o == ",") { p.i += 1; } else { break; }
            }
        }
        p.eat_newline();
        let mut body = p.block()?;
        if d.implicit_return { implicit_return_body(&mut body); }
        p.expect_end()?;
        p.funcs.push(Func { name, tparams: Vec::new(), params, ret: Ty::I64, body, is_static: false, is_export: false, defaults: Vec::new() });
    }
    if p.funcs.is_empty() { return Err("end: no functions".into()); }
    let mut all = p.funcs;
    all.extend(p.lambdas);
    Ok(Ast {
        funcs: all,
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

// ---- dialect definitions ----

pub static RUBY: Dialect = Dialect {
    fn_kw: "def", if_kw: "if", elif_kw: "elsif", else_kw: "else", end_kw: "end",
    while_kw: "while", for_kw: "for", for_in: "in", ret_kw: "return", print: "puts", pipe: false, implicit_return: true,
};
pub static LUA: Dialect = Dialect {
    fn_kw: "function", if_kw: "if", elif_kw: "elseif", else_kw: "else", end_kw: "end",
    while_kw: "while", for_kw: "for", for_in: "=", ret_kw: "return", print: "print", pipe: false, implicit_return: true,
};
pub static JULIA: Dialect = Dialect {
    fn_kw: "function", if_kw: "if", elif_kw: "elseif", else_kw: "else", end_kw: "end",
    while_kw: "while", for_kw: "for", for_in: "in", ret_kw: "return", print: "println", pipe: false, implicit_return: true,
};
pub static CRYSTAL: Dialect = Dialect {
    fn_kw: "def", if_kw: "if", elif_kw: "elsif", else_kw: "else", end_kw: "end",
    while_kw: "while", for_kw: "for", for_in: "in", ret_kw: "return", print: "puts", pipe: false, implicit_return: true,
};
pub static ELIXIR: Dialect = Dialect {
    fn_kw: "def", if_kw: "if", elif_kw: "elseif", else_kw: "else", end_kw: "end",
    while_kw: "while", for_kw: "for", for_in: "in", ret_kw: "return", print: "IO.puts", pipe: true, implicit_return: true,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(src: &str, d: &'static Dialect) -> Ast {
        parse(src, d).unwrap_or_else(|e| panic!("parse failed: {}", e))
    }

    #[test]
    fn ruby_real_syntax() {
        let src = "def add(a, b)\n  return a + b\nend\ndef main\n  puts add(20, 22)\nend\n";
        let a = ok(src, &RUBY);
        assert_eq!(a.funcs.len(), 2);
        assert_eq!(a.funcs[0].name, "add");
        assert_eq!(a.funcs[0].params.len(), 2);
    }

    #[test]
    fn ruby_if_elsif_else() {
        let src = "def f(n)\n  if n < 0\n    return 0\n  elsif n < 2\n    return 1\n  else\n    return 2\n  end\nend\n";
        let a = ok(src, &RUBY);
        assert_eq!(a.funcs[0].name, "f");
    }

    #[test]
    fn julia_function_end() {
        let src = "function add(a, b)\n  return a + b\nend\nfunction main()\n  println(add(40, 2))\nend\n";
        let a = ok(src, &JULIA);
        assert_eq!(a.funcs.len(), 2);
    }

    #[test]
    fn while_loop() {
        let src = "def sum(n)\n  let s = 0\n  let i = 1\n  while i <= n\n    s = s + i\n    i = i + 1\n  end\n  return s\nend\n";
        let a = ok(src, &RUBY);
        assert_eq!(a.funcs[0].name, "sum");
    }

    #[test]
    fn for_in_range() {
        let src = "def sum(n)\n  let s = 0\n  for i in range(n)\n    s = s + i\n  end\n  return s\nend\n";
        let a = ok(src, &RUBY);
        assert_eq!(a.funcs[0].name, "sum");
    }
}

#[cfg(test)]
mod tests_lua {
    use super::*;
    #[test]
    fn lua_real_syntax_with_then_do() {
        let src = "function fib(n)\n  if n < 2 then\n    return n\n  end\n  return fib(n-1) + fib(n-2)\nend\nfunction main()\n  print(fib(10))\nend\n";
        let a = parse(src, &LUA).expect("lua parse");
        assert_eq!(a.funcs.len(), 2);
    }
}
