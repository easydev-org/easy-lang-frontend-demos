//! A **real Python parser** — indentation-based blocks, `def name(x):`, `if/elif/else:`, `while:`,
//! `for x in range(n):`, `=` assignment, `+ - * / % // ` operators. Not the brace parser: Python's
//! block structure is *indentation*, which a token-stream brace parser cannot represent.
//!
//! Produces the shared `demos_core::Ast`; AST→IR and semantics are reused.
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
    Newline,
    Indent,
    Dedent,
}

#[derive(Clone)]
struct Line {
    indent: usize,
    toks: Vec<Tok>,
}

fn tokenize_line(text: &str) -> Result<Vec<Tok>, String> {
    let b: Vec<char> = text.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i];
        if c == ' ' || c == '\t' || c == '\r' { i += 1; continue; }
        if c == '#' { break; }
        if c == '"' || c == '\'' {
            let q = c;
            i += 1;
            let mut s = String::new();
            while i < b.len() && b[i] != q {
                if b[i] == '\\' && i + 1 < b.len() { i += 1; }
                s.push(b[i]);
                i += 1;
            }
            if i >= b.len() { return Err("py: unterminated string".to_string()); }
            i += 1;
            out.push(Tok::Str(s));
            continue;
        }
        if c.is_ascii_digit() {
            let mut s = String::new();
            while i < b.len() && b[i].is_ascii_digit() { s.push(b[i]); i += 1; }
            out.push(Tok::Num(s.parse().map_err(|_| "py: big int")?));
            continue;
        }
        if c.is_alphabetic() || c == '_' {
            let mut s = String::new();
            while i < b.len() && (b[i].is_alphanumeric() || b[i] == '_') { s.push(b[i]); i += 1; }
            out.push(Tok::Id(s));
            continue;
        }
        // operators (two-char first)
        let two: String = b[i..core::cmp::min(i + 2, b.len())].iter().collect();
        if matches!(two.as_str(), "==" | "!=" | "<=" | ">=" | "//" | "**" | "+=" | "-=" | "*=" | "/=") {
            out.push(Tok::Op(two));
            i += 2;
            continue;
        }
        if "+-*/%<>=(),:[]{}&.".contains(c) {
            out.push(Tok::Op(c.to_string()));
            i += 1;
            continue;
        }
        return Err("py: unexpected char".to_string());
    }
    Ok(out)
}

/// Split source into indentation-aware lines (skip blank / comment-only).
fn lines_of(src: &str) -> Result<Vec<Line>, String> {
    let mut out = Vec::new();
    for raw in src.split('\n') {
        let indent = raw.len() - raw.trim_start_matches([' ', '\t']).len();
        let toks = tokenize_line(raw)?;
        if toks.is_empty() { continue; }
        out.push(Line { indent, toks });
    }
    Ok(out)
}

struct P {
    lines: Vec<Line>,
    pos: usize,
    print: &'static str,
}

impl P {
    /// The indentation of the block body that follows the current line: the next line's indent,
    /// which MUST be greater than `parent`. (Python indentation is arbitrary, not a fixed +1.)
    fn body_indent(&self, parent: usize) -> Result<usize, String> {
        match self.cur() {
            Some(l) if l.indent > parent => Ok(l.indent),
            Some(_) => Err("py: expected an indented block".to_string()),
            None => Err("py: expected a block, hit EOF".to_string()),
        }
    }

    fn cur(&self) -> Option<&Line> { self.lines.get(self.pos) }

    /// Parse a block of statements that all share `indent`. Stops when a line's indent < `indent`.
    fn block(&mut self, indent: usize) -> Result<Vec<Stmt>, String> {
        let mut out = Vec::new();
        while let Some(line) = self.cur() {
            if line.indent < indent { break; }
            if line.indent > indent { return Err("py: unexpected indent".to_string()); }
            let stmt = self.stmt(indent)?;
            out.push(stmt);
        }
        Ok(out)
    }

    fn stmt(&mut self, indent: usize) -> Result<Stmt, String> {
        let line = self.cur().cloned().ok_or("py: eof")?;
        let toks = line.toks.clone();
        let first = match toks.first() {
            Some(Tok::Id(n)) => n.clone(),
            _ => return self.simple_stmt(&toks),
        };
        match first.as_str() {
            "def" => {
                // def name(params):
                self.pos += 1;
                let name = match toks.get(1) { Some(Tok::Id(n)) => n.clone(), _ => return Err("py: def name".into()) };
                // params between ( )
                let mut params = Vec::new();
                let mut k = 3; // after def, name, (
                while k < toks.len() {
                    match &toks[k] {
                        Tok::Op(s) if s == ")" => break,
                        Tok::Id(p) => { params.push((p.clone(), Ty::I64)); }
                        Tok::Op(s) if s == "," => {}
                        _ => {}
                    }
                    k += 1;
                }
                // expect trailing ':'
                if !toks.iter().any(|t| matches!(t, Tok::Op(o) if o == ":")) {
                    return Err("py: def needs :".into());
                }
                let bi = self.body_indent(indent)?;
                let body = self.block(bi)?;
                // The Python "main" entry: a function named main. Wrap into a Func — but block()
                // returns Stmts, and a Func needs to be collected. We instead RETURN a marker via
                // a sentinel: nested defs are handled in `parse` (top level only).
                // For simplicity: def inside a body is unsupported (documented subset).
                let _ = (name, params, body);
                return Err("py: nested def unsupported".to_string());
            }
            "try" => {
                self.pos += 1;
                let bi = self.body_indent(indent)?;
                let body = self.block(bi)?;
                // One or more `except [Type] [as name]:` clauses; chain them like nested trys.
                let mut stmt = Stmt::Try(body, None, None, Vec::new(), Vec::new());
                loop {
                    let except_hdr = match self.cur() {
                        Some(l) if l.indent == indent && matches!(l.toks.first(), Some(Tok::Id(w)) if w == "except") => l.toks.clone(),
                        _ => break,
                    };
                    self.pos += 1;
                    // `except [Type] [as name] [:]` — Type is the first Id after `except`.
                    let mut ctype: Option<String> = None;
                    let mut cvar: Option<String> = None;
                    let mut rest: Vec<Tok> = except_hdr.into_iter().skip(1).collect();
                    // drop trailing ':'
                    rest.retain(|t| !matches!(t, Tok::Op(o) if o == ":"));
                    if let Some(Tok::Id(tname)) = rest.first().cloned() {
                        ctype = Some(tname);
                    }
                    if let Some(i) = rest.iter().position(|t| matches!(t, Tok::Id(x) if x == "as")) {
                        if let Some(Tok::Id(n)) = rest.get(i + 1) { cvar = Some(n.clone()); }
                    }
                    let hbi = self.body_indent(indent)?;
                    let hbody = self.block(hbi)?;
                    stmt = Stmt::Try(alloc::vec![stmt], cvar, ctype, hbody, Vec::new());
                }
                let is_finally = self.cur().map_or(false, |l| l.indent == indent
                    && matches!(l.toks.first(), Some(Tok::Id(w)) if w == "finally"));
                let mut fin = Vec::new();
                if is_finally { self.pos += 1; let fbi = self.body_indent(indent)?; fin = self.block(fbi)?; }
                if let Stmt::Try(_, _, _, _, ref mut f) = stmt { *f = fin; }
                return Ok(stmt);
            }
            "raise" => {
                self.pos += 1;
                let rest = &toks[1..];
                // `raise ClassName` / `raise ClassName(...)` — the exception's type name is its
                // tag (so `except Base` catches a raised `Sub`). A string literal is used as-is.
                let e = match rest.first() {
                    Some(Tok::Id(n)) if rest.len() == 1 => Expr::Str(n.clone()),
                    Some(Tok::Id(n)) if matches!(rest.get(1), Some(Tok::Op(o)) if o == "(") => Expr::Str(n.clone()),
                    _ if !rest.is_empty() => self.expr_tokens(rest)?,
                    _ => Expr::Int(1),
                };
                return Ok(Stmt::Throw(e));
            }
            "if" | "elif" => {
                self.pos += 1;
                let cond = self.expr_until_colon(&toks[1..])?;
                let bi = self.body_indent(indent)?;
                let then = self.block(bi)?;
                let mut els = Vec::new();
                if let Some(l) = self.cur() {
                    if l.indent == indent {
                        if let Some(Tok::Id(w)) = l.toks.first() {
                            if w == "else" || w == "elif" {
                                // treat elif as else-if
                                if w == "else" {
                                    self.pos += 1;
                                    let ei = self.body_indent(indent)?;
                                    els = self.block(ei)?;
                                } else {
                                    let sub = self.stmt(indent)?;
                                    els = alloc::vec![sub];
                                }
                            }
                        }
                    }
                }
                Ok(Stmt::If(cond, then, els))
            }
            "while" => {
                self.pos += 1;
                let cond = self.expr_until_colon(&toks[1..])?;
                let bi = self.body_indent(indent)?;
                let body = self.block(bi)?;
                Ok(Stmt::While(cond, body))
            }
            "for" => {
                // for x in range(e):  -> counted loop
                // for x in coll:      -> ForEach over a list
                self.pos += 1;
                let var = match toks.get(1) { Some(Tok::Id(n)) => n.clone(), _ => return Err("py: for var".into()) };
                // If the iterable is NOT `range(...)`, it is a collection: `for x in coll:`.
                let is_range = toks.iter().any(|t| matches!(t, Tok::Id(w) if w == "range"));
                let has_in = toks.get(2).map_or(false, |t| matches!(t, Tok::Id(w) if w == "in"));
                if has_in && !is_range {
                    // collect tokens between `in` and the trailing `:`
                    let mut coll_toks: Vec<Tok> = Vec::new();
                    for t in toks.iter().skip(3) {
                        if matches!(t, Tok::Op(o) if o == ":") { break; }
                        coll_toks.push(t.clone());
                    }
                    let coll = self.expr_tokens(&coll_toks)?;
                    let bi = self.body_indent(indent)?;
                    let body = self.block(bi)?;
                    return Ok(Stmt::ForEach(var, coll, body));
                }
                // expect 'in' 'range' '(' e ')'
                let mut it = toks.iter().skip(2);
                // skip to '('
                let mut args: Vec<Tok> = Vec::new();
                let mut seen_paren = false;
                for t in it.by_ref() {
                    match t {
                        Tok::Op(s) if s == "(" => seen_paren = true,
                        Tok::Op(s) if s == ")" => break,
                        _ => if seen_paren { args.push(t.clone()); },
                    }
                }
                // args holds the range() argument tokens
                let hi = self.expr_tokens(&args)?;
                let bi = self.body_indent(indent)?;
                let body = self.block(bi)?;
                let zero = Stmt::Let(var.clone(), None, Expr::Int(0));
                let cond = Expr::Bin(BinOp::Lt, Box::new(Expr::Var(var.clone())), Box::new(hi));
                let mut b2 = body;
                let one = Expr::Bin(BinOp::Add, Box::new(Expr::Var(var.clone())), Box::new(Expr::Int(1)));
                b2.push(Stmt::Assign(var.clone(), one));
                Ok(Stmt::Block(alloc::vec![zero, Stmt::While(cond, b2)]))
            }
            "return" => {
                self.pos += 1;
                let e = self.expr_tokens(&toks[1..])?;
                Ok(Stmt::Return(e))
            }
            _ => self.simple_stmt(&toks),
        }
    }

    /// `expr :` -> expr from tokens before the colon.
    fn expr_until_colon(&self, toks: &[Tok]) -> Result<Expr, String> {
        let end = toks.iter().position(|t| matches!(t, Tok::Op(o) if o == ":")).unwrap_or(toks.len());
        self.expr_tokens(&toks[..end])
    }

    fn simple_stmt(&mut self, toks: &[Tok]) -> Result<Stmt, String> {
        self.pos += 1;
        // local `import x` — no-op (module funcs resolve by qualified name).
        if matches!(toks.first(), Some(Tok::Id(w)) if w == "import" || w == "from") {
            return Ok(Stmt::ExprStmt(Expr::Int(0)));
        }
        // Nim/declaration: `var x = e` / `let x = e` / `const x = e` — strip the keyword.
        if let Some(Tok::Id(kw)) = toks.first() {
            if matches!(kw.as_str(), "var" | "let" | "const")
                && matches!(toks.get(1), Some(Tok::Id(_)))
            {
                let name = match &toks[1] { Tok::Id(n) => n.clone(), _ => unreachable!() };
                // optional `: Type`
                let mut k = 2;
                if matches!(toks.get(k), Some(Tok::Op(o)) if o == ":") {
                    k += 1;
                    while matches!(toks.get(k), Some(Tok::Id(_))) { k += 1; }
                }
                let e = if matches!(toks.get(k), Some(Tok::Op(o)) if o == "=") {
                    self.expr_tokens(&toks[k+1..])?
                } else { Expr::Int(0) };
                return Ok(Stmt::Let(name, None, e));
            }
        }
        // index assignment: ID [ idx ] = expr  -> Stmt::IndexAssign
        if matches!(toks.first(), Some(Tok::Id(_))) && matches!(toks.get(1), Some(Tok::Op(o)) if o == "[") {
            // find the matching `]` at depth 1
            let mut d = 0i32;
            let mut close = None;
            for (i, t) in toks.iter().enumerate().skip(1) {
                if matches!(t, Tok::Op(o) if o == "[") { d += 1; }
                else if matches!(t, Tok::Op(o) if o == "]") { d -= 1; if d == 0 { close = Some(i); break; } }
            }
            if let Some(c) = close {
                if matches!(toks.get(c + 1), Some(Tok::Op(o)) if o == "=") {
                    let base = Expr::Var(match &toks[0] { Tok::Id(n) => n.clone(), _ => unreachable!() });
                    let idx = self.expr_tokens(&toks[2..c])?;
                    let val = self.expr_tokens(&toks[c + 2..])?;
                    return Ok(Stmt::IndexAssign(base, idx, val));
                }
            }
        }
        // assignment: ID = expr  (or += etc.)
        if let (Some(Tok::Id(name)), Some(Tok::Op(op))) = (toks.first(), toks.get(1)) {
            if op == "=" {
                let e = self.expr_tokens(&toks[2..])?;
                return Ok(Stmt::Let(name.clone(), None, e));
            }
            if let Some(base) = compound(op) {
                let e = self.expr_tokens(&toks[2..])?;
                let cur = Expr::Var(name.clone());
                return Ok(Stmt::Assign(name.clone(), Expr::Bin(base, Box::new(cur), Box::new(e))));
            }
        }
        let e = self.expr_tokens(toks)?;
        Ok(Stmt::ExprStmt(e))
    }

    fn expr_tokens(&self, toks: &[Tok]) -> Result<Expr, String> {
        let mut p = EP { t: toks, i: 0, print: self.print };
        let e = p.expr()?;
        Ok(e)
    }
}

fn compound(op: &str) -> Option<BinOp> {
    Some(match op {
        "+=" => BinOp::Add,
        "-=" => BinOp::Sub,
        "*=" => BinOp::Mul,
        "/=" => BinOp::Div,
        _ => return None,
    })
}

struct EP<'a> { t: &'a [Tok], i: usize, print: &'static str }

impl<'a> EP<'a> {
    fn peek(&self) -> Option<&Tok> { self.t.get(self.i) }
    fn bump(&mut self) -> Option<&Tok> { let r = self.t.get(self.i); self.i += 1; r }

    fn expr(&mut self) -> Result<Expr, String> {
        self.compare()
    }
    fn compare(&mut self) -> Result<Expr, String> {
        let mut l = self.addsub()?;
        loop {
            let op = match self.peek() {
                Some(Tok::Op(o)) if matches!(o.as_str(), "==" | "!=" | "<" | ">" | "<=" | ">=") => o.clone(),
                _ => break,
            };
            self.i += 1;
            let r = self.addsub()?;
            let b = match op.as_str() {
                "==" => BinOp::Eq, "!=" => BinOp::Ne, "<" => BinOp::Lt,
                ">" => BinOp::Gt, "<=" => BinOp::Le, ">=" => BinOp::Ge, _ => unreachable!(),
            };
            l = Expr::Bin(b, Box::new(l), Box::new(r));
        }
        Ok(l)
    }
    fn addsub(&mut self) -> Result<Expr, String> {
        let mut l = self.muldiv()?;
        loop {
            let op = match self.peek() { Some(Tok::Op(o)) if o == "+" || o == "-" || o == "&" => o.clone(), _ => break };
            self.i += 1;
            let r = self.muldiv()?;
            // Nim `&` is string concatenation -> Add (runtime concatenates strings).
            let b = if op == "-" { BinOp::Sub } else { BinOp::Add };
            l = Expr::Bin(b, Box::new(l), Box::new(r));
        }
        Ok(l)
    }
    fn muldiv(&mut self) -> Result<Expr, String> {
        let mut l = self.factor()?;
        loop {
            let op = match self.peek() { Some(Tok::Op(o)) if matches!(o.as_str(), "*" | "/" | "%" | "//") => o.clone(), _ => break };
            self.i += 1;
            let r = self.factor()?;
            // `//` is FLOOR division (Python/Nim), distinct from true `/`; `%` is modulo.
            if op == "//" {
                l = Expr::Call("__floordiv".into(), alloc::vec![l, r]);
            } else {
                let b = match op.as_str() { "*" => BinOp::Mul, "%" => BinOp::Mod, _ => BinOp::Div };
                l = Expr::Bin(b, Box::new(l), Box::new(r));
            }
        }
        Ok(l)
    }

    /// Python's `factor`: a run of unary `+`/`-` in front of a `power`. Because the operand of
    /// unary minus is itself a `factor`, `-2 ** 2` parses as `-(2 ** 2) == -4`, matching Python.
    fn factor(&mut self) -> Result<Expr, String> {
        if let Some(Tok::Op(o)) = self.peek().cloned() {
            if o == "-" { self.i += 1; return Ok(Expr::Neg(Box::new(self.factor()?))); }
            if o == "+" { self.i += 1; return self.factor(); }
        }
        self.power()
    }

    /// `power: postfix ['**' factor]` — right-associative exponentiation.
    fn power(&mut self) -> Result<Expr, String> {
        let base = self.postfix()?;
        if matches!(self.peek(), Some(Tok::Op(o)) if o == "**") {
            self.i += 1;
            let exp = self.factor()?;
            return Ok(Expr::Call("__pow".into(), alloc::vec![base, exp]));
        }
        Ok(base)
    }

    /// A primary followed by any number of `[i]` index and `.name(args)` method suffixes.
    fn postfix(&mut self) -> Result<Expr, String> {
        let mut e = self.primary()?;
        loop {
            // postfix index: `e[i]`
            if matches!(self.peek(), Some(Tok::Op(o)) if o == "[") {
                self.i += 1;
                let idx = self.expr()?;
                if matches!(self.peek(), Some(Tok::Op(p)) if p == "]") { self.i += 1; }
                e = Expr::Index(Box::new(e), Box::new(idx));
                continue;
            }
            // postfix method call: `e.name(args)` -> Call(name, [e, args..])
            if matches!(self.peek(), Some(Tok::Op(o)) if o == ".") {
                let save = self.i;
                self.i += 1;
                if let Some(Tok::Id(m)) = self.peek().cloned() {
                    self.i += 1;
                    if matches!(self.peek(), Some(Tok::Op(o)) if o == "(") {
                        self.i += 1;
                        let mut args = Vec::new();
                        if !matches!(self.peek(), Some(Tok::Op(o)) if o == ")") {
                            loop { args.push(self.expr()?); if matches!(self.peek(), Some(Tok::Op(o)) if o == ",") { self.i += 1; } else { break; } }
                        }
                        if matches!(self.peek(), Some(Tok::Op(o)) if o == ")") { self.i += 1; }
                        e = Expr::Method(Box::new(e), m, args);
                        continue;
                    }
                }
                self.i = save;
                break;
            }
            break;
        }
        Ok(e)
    }

    fn primary(&mut self) -> Result<Expr, String> {
        match self.bump() {
            Some(Tok::Num(n)) => Ok(Expr::Int(*n)),
            Some(Tok::Str(s)) => Ok(Expr::Str(s.clone())),
            Some(Tok::Id(name)) => {
                let name = name.clone();
                if name == "True" { return Ok(Expr::Bool(true)); }
                if name == "False" { return Ok(Expr::Bool(false)); }
                if name == self.print { return self.call("print"); }
                if self.peek() == Some(&Tok::Op("(".to_string())) {
                    return self.call(&name);
                }
                Ok(Expr::Var(name))
            }
            Some(Tok::Op(o)) if o == "(" => {
                let e = self.expr()?;
                if matches!(self.peek(), Some(Tok::Op(p)) if p == ")") { self.i += 1; }
                Ok(e)
            }
            Some(Tok::Op(o)) if o == "{" => {
                // dict literal `{k: v, ...}` — real hash-map (arbitrary key/value exprs).
                let mut kvs: Vec<(Expr, Expr)> = Vec::new();
                if !matches!(self.peek(), Some(Tok::Op(p)) if p == "}") {
                    loop {
                        // key: a string literal, a variable name (as a bare key -> string), or an expr
                        let key = match self.peek() {
                            Some(Tok::Str(_)) | Some(Tok::Num(_)) => {
                                // Str/Num as an expression
                                self.primary()?
                            }
                            Some(Tok::Id(_)) => {
                                // `{x: 1}` — bare identifier key is a *string* key "x" in Python only
                                // if it is a literal; here treat as variable lookup (true Python dict).
                                self.primary()?
                            }
                            _ => self.expr()?,
                        };
                        if matches!(self.peek(), Some(Tok::Op(c)) if c == ":") { self.i += 1; }
                        let v = self.expr()?;
                        kvs.push((key, v));
                        if matches!(self.peek(), Some(Tok::Op(c)) if c == ",") { self.i += 1; } else { break; }
                    }
                }
                if matches!(self.peek(), Some(Tok::Op(p)) if p == "}") { self.i += 1; }
                Ok(Expr::Dict(kvs))
            }
            Some(Tok::Op(o)) if o == "[" => {
                let mut items = Vec::new();
                if !matches!(self.peek(), Some(Tok::Op(p)) if p == "]") {
                    loop {
                        items.push(self.expr()?);
                        if matches!(self.peek(), Some(Tok::Op(c)) if c == ",") { self.i += 1; } else { break; }
                    }
                }
                if matches!(self.peek(), Some(Tok::Op(p)) if p == "]") { self.i += 1; }
                Ok(Expr::List(items))
            }
            _ => Err("py: bad expression".to_string()),
        }
    }
    fn call(&mut self, name: &str) -> Result<Expr, String> {
        // consume '('
        if self.peek() == Some(&Tok::Op("(".to_string())) { self.i += 1; }
        let mut args = Vec::new();
        if !matches!(self.peek(), Some(Tok::Op(p)) if p == ")") {
            loop {
                args.push(self.expr()?);
                match self.peek() {
                    Some(Tok::Op(c)) if c == "," => { self.i += 1; }
                    _ => break,
                }
            }
        }
        if matches!(self.peek(), Some(Tok::Op(p)) if p == ")") { self.i += 1; }
        Ok(Expr::Call(name.to_string(), args))
    }
}

/// Parse a whole Python program.
/// Surface knobs for an indentation-based dialect.
pub struct IndentDialect {
    /// Function-declaration keywords (`def` for Python; `proc`/`func`/`method`/`template` for Nim).
    pub fn_kws: &'static [&'static str],
    /// `true` if the signature ends with `:` (Python) vs `=` (Nim `proc f(x) =`).
    pub colon_sig: bool,
    /// Print builtin spelling.
    pub print: &'static str,
    /// Whether `var x = e` / `let x = e` declarations are used (Nim) vs bare `x = e` (Python).
    pub decl_kws: &'static [&'static str],
    pub memory: crate::MemoryModel,
    pub types: crate::TypeStrategy,
    pub generics: crate::GenericsStrategy,
}

pub static PYTHON: IndentDialect = IndentDialect {
    fn_kws: &["def"], colon_sig: true, print: "print", decl_kws: &[],
    memory: crate::MemoryModel::Dynamic, types: crate::TypeStrategy::Dynamic,
    generics: crate::GenericsStrategy::DynamicMap,
};
pub static NIM: IndentDialect = IndentDialect {
    fn_kws: &["proc", "func", "method", "template"], colon_sig: false, print: "echo",
    decl_kws: &["var", "let", "const"],
    memory: crate::MemoryModel::Manual, types: crate::TypeStrategy::StaticStrong,
    generics: crate::GenericsStrategy::Mono,
};

pub fn parse(src: &str) -> Result<Ast, String> {
    parse_dialect(src, &PYTHON)
}

pub fn parse_dialect(src: &str, d: &'static IndentDialect) -> Result<Ast, String> {
    let lines = lines_of(src)?;
    // Top level: collect `def` functions; the entry is `main`.
    let mut p = P { lines, pos: 0, print: d.print };
    let base_indent = p.cur().map(|l| l.indent).unwrap_or(0);
    let mut funcs = Vec::new();
    let mut structs: Vec<crate::StructDecl> = Vec::new();
    while let Some(line) = p.cur() {
        let indent = line.indent;
        let toks = line.toks.clone();
        // `import module` / `from module import x` at top level: modules resolve by qualified
        // name at emit; nothing to generate.
        if matches!(toks.first(), Some(Tok::Id(w)) if w == "import" || w == "from") {
            p.pos += 1;
            continue;
        }
        // `class Name:` / `class Name(Base[, ...]):` — a class declaration. Body may be `pass`,
        // methods, or fields; we record the base so exception subtype matching works.
        if matches!(toks.first(), Some(Tok::Id(n)) if n == "class") {
            p.pos += 1;
            let name = match toks.get(1) { Some(Tok::Id(n)) => n.clone(), _ => return Err("py: class name".into()) };
            let mut base: Option<String> = None;
            // optional `(Base, ...)` — keep the first as the base (single inheritance).
            if let Some(Tok::Op(lp)) = toks.iter().find(|t| matches!(t, Tok::Op(o) if o == "(")) {
                let _ = lp;
                if let Some(i) = toks.iter().position(|t| matches!(t, Tok::Op(o) if o == "(")) {
                    if let Some(Tok::Id(b)) = toks.get(i + 1) { base = Some(b.clone()); }
                }
            }
            // Body: either `pass` (no members) or indented methods/fields.
            let mut fields = Vec::new();
            let mut methods = Vec::new();
            let bi = p.body_indent(indent)?;
            // skip leading `pass` if present
            if let Some(l) = p.cur() {
                if matches!(l.toks.first(), Some(Tok::Id(w)) if w == "pass") { p.pos += 1; }
            }
            while let Some(l) = p.cur() {
                if l.indent != bi { break; }
                let lt = l.toks.clone();
                if matches!(lt.first(), Some(Tok::Id(w)) if w == "def") {
                    p.pos += 1;
                    let mname = match lt.get(1) { Some(Tok::Id(n)) => n.clone(), _ => return Err("py: method name".into()) };
                    let mut params = Vec::new();
                    let mut k = 2;
                    while k < lt.len() && !matches!(&lt[k], Tok::Op(s) if s == "(") { k += 1; }
                    k += 1;
                    let mut want = true;
                    while k < lt.len() {
                        match &lt[k] {
                            Tok::Op(s) if s == ")" => break,
                            Tok::Op(s) if s == "," => want = true,
                            Tok::Op(s) if s == ":" => want = false,
                            Tok::Id(pn) if want => { if pn != "self" { params.push((pn.clone(), Ty::I64)); } want = false; }
                            _ => {}
                        }
                        k += 1;
                    }
                    let mbi = p.body_indent(bi)?;
                    let body = p.block(mbi)?;
                    methods.push(Func { name: mname, tparams: Vec::new(), params, ret: Ty::I64, body, is_static: false, is_export: false, defaults: Vec::new() });
                } else if matches!(lt.first(), Some(Tok::Id(w)) if w == "pass") {
                    p.pos += 1;
                } else {
                    // `name = value` field or `name: Type` — record a field.
                    if let Some(Tok::Id(fname)) = lt.first().cloned() { fields.push((fname, Ty::I64)); }
                    p.pos += 1;
                }
            }
            structs.push(crate::StructDecl { name, tparams: Vec::new(), base, ifaces: Vec::new(), fields, methods });
            continue;
        }
        let is_def = matches!(toks.first(), Some(Tok::Id(n)) if d.fn_kws.contains(&n.as_str()));
        if !is_def {
            return Err("indent: top level must be a function".to_string());
        }
        p.pos += 1;
        let name = match toks.get(1) { Some(Tok::Id(n)) => n.clone(), _ => return Err("py: def name".into()) };
        let mut params = Vec::new();
        {
            let mut k = 2;
            // skip to '(' (Nim's `proc f(...)` has the name at 1; skip the keyword and name)
            while k < toks.len() && !matches!(&toks[k], Tok::Op(s) if s == "(") { k += 1; }
            k += 1;
            // Collect comma-separated parameter names; skip `: Type` annotations. Handles both
            // Python `def f(a, b)` and Nim `proc f(a, b: int)`.
            let mut want_name = true;
            while k < toks.len() {
                match &toks[k] {
                    Tok::Op(s) if s == ")" => break,
                    Tok::Op(s) if s == "," => { want_name = true; }
                    Tok::Op(s) if s == ":" => { want_name = false; } // skip the type
                    Tok::Id(p) if want_name => { params.push((p.clone(), Ty::I64)); want_name = false; }
                    _ => {}
                }
                k += 1;
            }
        }
        let bi = p.body_indent(indent)?;
        let body = p.block(bi)?;
        funcs.push(Func { name, tparams: Vec::new(), params, ret: Ty::I64, body, is_static: false, is_export: false, defaults: Vec::new() });
        let _ = base_indent;
    }
    if funcs.is_empty() { return Err("indent: no functions".to_string()); }
    Ok(Ast {
        funcs,
        structs,
        memory: d.memory,
        types: d.types,
        generics: d.generics,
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
