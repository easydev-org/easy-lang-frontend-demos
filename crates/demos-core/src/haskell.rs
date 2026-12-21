//! A real **Haskell parser** (layout-aware subset). Haskell has no braces for `where`/`let`: blocks
//! are defined by **indentation** (the layout rule). This parser respects that — a definition is
//! `name args = expr`, and `where`/`let` bodies are the following more-indented lines. Also supports
//! `if c then a else b` and `|` guards, which are core Haskell surface.
//!
//! No type classes / monads / laziness semantics (those are runtime features); the *surface* —
//! function equations, application by juxtaposition, guards, `where` — is genuine Haskell.
#![allow(dead_code)]

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::{Ast, BinOp, Expr, Func, Stmt, Ty};

/// Print builtin names across the ML family (Haskell/F#/OCaml); all map to the IR `print`.
const ALL_PRINTS: &[&str] = &["print", "putStrLn", "printfn", "printf", "print_int", "print_string", "print_endline"];

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Id(String),      // identifiers & operator symbols that start lower
    Con(String),     // uppercase constructor
    Num(i64),
    Str(String),
    Op(String),      // symbolic operators: + - * / == /= < > <= >= && || ++ : $ .
    LParen,
    RParen,
    Comma,
    Eq,              // `=`
    Pipe,            // `|`
    Backslash,       // `\` lambda (unsupported; error)
    Arrow,           // `->`
}

fn tokenize_line(text: &str) -> Result<Vec<Tok>, String> {
    let b: Vec<char> = text.chars().collect();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i];
        if c == ' ' || c == '\t' || c == '\r' { i += 1; continue; }
        if c == '-' && i + 1 < b.len() && b[i + 1] == '-' { break; } // line comment
        if c == '"' {
            i += 1;
            let mut s = String::new();
            while i < b.len() && b[i] != '"' {
                if b[i] == '\\' && i + 1 < b.len() { i += 1; }
                s.push(b[i]); i += 1;
            }
            if i >= b.len() { return Err("hs: unterminated string".into()); }
            i += 1;
            out.push(Tok::Str(s));
            continue;
        }
        if c.is_ascii_digit() {
            let mut s = String::new();
            while i < b.len() && b[i].is_ascii_digit() { s.push(b[i]); i += 1; }
            out.push(Tok::Num(s.parse().map_err(|_| "hs: int")?));
            continue;
        }
        if c.is_alphabetic() || c == '_' {
            let mut s = String::new();
            while i < b.len() && (b[i].is_alphanumeric() || b[i] == '_' || b[i] == '\'') { s.push(b[i]); i += 1; }
            let first = s.chars().next().unwrap();
            if first.is_uppercase() { out.push(Tok::Con(s)); } else { out.push(Tok::Id(s)); }
            continue;
        }
        match c {
            '(' => { out.push(Tok::LParen); i += 1; }
            ')' => { out.push(Tok::RParen); i += 1; }
            ',' => { out.push(Tok::Comma); i += 1; }
            '|' => { out.push(Tok::Pipe); i += 1; }
            '\\' => { out.push(Tok::Backslash); i += 1; }
            '=' => { out.push(Tok::Eq); i += 1; }
            _ => {
                // symbolic operators
                let two: String = b[i..core::cmp::min(i + 2, b.len())].iter().collect();
                if two == "->" { out.push(Tok::Arrow); i += 2; continue; }
                if "=<>/!&+-*:.$@#%^~".contains(c) {
                    let mut s = String::new();
                    while i < b.len() && "=<>/!&+-*:.$@#%^~".contains(b[i]) {
                        // stop `==`/`/=`/etc handled as a unit but also avoid consuming `=`
                        s.push(b[i]); i += 1;
                    }
                    // a lone `=` was handled above; here s has 1+ symbols
                    if s == "=" { out.push(Tok::Eq); } else { out.push(Tok::Op(s)); }
                    continue;
                }
                return Err("hs: unexpected char".into());
            }
        }
    }
    Ok(out)
}

struct Line { indent: usize, toks: Vec<Tok> }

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

struct P { lines: Vec<Line>, pos: usize }

impl P {
    fn cur(&self) -> Option<&Line> { self.lines.get(self.pos) }

    /// parse an expression from a token slice (no layout needed inside one line).
    fn expr_slice(&self, t: &[Tok]) -> Result<Expr, String> {
        let mut e = Ex { t, i: 0, prints: ALL_PRINTS };
        let r = e.expr()?;
        Ok(r)
    }
}

struct Ex<'a> { t: &'a [Tok], i: usize, prints: &'static [&'static str] }
impl<'a> Ex<'a> {
    fn peek(&self) -> Option<&Tok> { self.t.get(self.i) }
    fn at_op(&self, s: &str) -> bool { matches!(self.peek(), Some(Tok::Op(o)) if o == s) }
    fn bump(&mut self) -> Option<Tok> { let r = self.t.get(self.i).cloned(); self.i += 1; r }

    fn expr(&mut self) -> Result<Expr, String> { self.opexpr(0) }

    // Precedence-climbing over symbolic operators + function application (juxtaposition).
    fn opexpr(&mut self, min_prec: u8) -> Result<Expr, String> {
        let mut lhs = self.application()?;
        loop {
            let (op, prec, right_assoc) = match self.peek() {
                Some(Tok::Op(o)) => {
                    let (p, ra) = op_prec(o);
                    (o.clone(), p, ra)
                }
                Some(Tok::Id(w)) if w == "mod" => ("mod".to_string(), 7, false),
                _ => break,
            };
            if prec < min_prec { break; }
            self.i += 1;
            let next_min = if right_assoc { prec } else { prec + 1 };
            let rhs = self.opexpr(next_min)?;
            lhs = bin_from_op(&op, lhs, rhs);
        }
        Ok(lhs)
    }

    // Function application binds tightest: `f x y`. A run of primary args becomes nested calls.
    fn application(&mut self) -> Result<Expr, String> {
        let head = self.atom()?;
        // collect primary atoms as arguments (juxtaposition)
        let mut args = Vec::new();
        while self.starts_atom() {
            args.push(self.atom()?);
        }
        if args.is_empty() {
            return Ok(head);
        }
        match head {
            Expr::Var(f) => {
                // `printfn "fmt" x` / `printf "%d" x`: drop the leading string-literal format arg.
                if f == "print" && args.len() >= 2 {
                    if let Expr::Str(_) = &args[0] {
                        let mut rest = args;
                        rest.remove(0);
                        return Ok(Expr::Call(f, rest));
                    }
                }
                Ok(Expr::Call(f, args))
            }
            other => Err(alloc::format!("hs: application of non-function {:?}", other)),
        }
    }

    fn starts_atom(&self) -> bool {
        // Juxtaposition continues on a literal, name, constructor, or a parenthesised group — but
        // NOT on the layout keywords `then`/`else`/`in`/`of`, which delimit an expression.
        match self.peek() {
            Some(Tok::Id(w)) if matches!(w.as_str(), "then" | "else" | "in" | "of" | "where" | "do" | "with") => false,
            Some(Tok::Num(_)) | Some(Tok::Str(_)) | Some(Tok::Id(_))
            | Some(Tok::Con(_)) | Some(Tok::LParen) => true,
            _ => false,
        }
    }

    fn atom(&mut self) -> Result<Expr, String> {
        match self.bump() {
            Some(Tok::Num(n)) => Ok(Expr::Int(n)),
            Some(Tok::Str(s)) => Ok(Expr::Str(s)),
            Some(Tok::Id(name)) if name == "if" => {
                let cond = self.expr()?;
                // expect `then`
                if matches!(self.peek(), Some(Tok::Id(w)) if w == "then") { self.i += 1; }
                let a = self.expr()?;
                if matches!(self.peek(), Some(Tok::Id(w)) if w == "else") { self.i += 1; }
                let b = self.expr()?;
                Ok(Expr::Call(alloc::string::String::from("__ternary"), alloc::vec![cond, a, b]))
            }
            // OCaml `try e with P1 -> e1 | P2 -> e2` — an expression-level handler.
            Some(Tok::Id(name)) if name == "try" => {
                let body = self.expr()?;
                if !matches!(self.peek(), Some(Tok::Id(w)) if w == "with") {
                    return Err("hs: expected `with` after try body".into());
                }
                self.i += 1;
                let mut arms: Vec<(String, Option<String>, Expr)> = Vec::new();
                loop {
                    // Pattern: a constructor/identifier name, optionally followed by a binder.
                    let pat = match self.bump() {
                        Some(Tok::Con(c)) => c,
                        Some(Tok::Id(n)) => n,
                        _ => return Err("hs: bad try-with pattern".into()),
                    };
                    // Optional binder: `Pattern x` -> the next token is an identifier before `->`.
                    let mut binder = None;
                    if let Some(Tok::Id(v)) = self.peek().cloned() {
                        // Only if the token after it is the arrow (so it's a binder, not a call).
                        self.i += 1;
                        if matches!(self.peek(), Some(Tok::Arrow)) {
                            binder = Some(v);
                        } else {
                            self.i -= 1;
                        }
                    }
                    if matches!(self.peek(), Some(Tok::Arrow)) { self.i += 1; }
                    let handler = self.expr()?;
                    arms.push((pat, binder, handler));
                    // A `|` starts the next arm — but `|` is also our Pipe token used for
                    // alternatives; only consume it if another arm really follows.
                    if matches!(self.peek(), Some(Tok::Pipe)) {
                        // Peek: a valid arm starts with a Con or Id followed eventually by `->`.
                        self.i += 1;
                    } else {
                        break;
                    }
                }
                Ok(Expr::TryWith(alloc::boxed::Box::new(body), arms))
            }
            // OCaml `raise E` — raise exception `E` (optionally `raise (E arg)`).
            Some(Tok::Id(name)) if name == "raise" => {
                let tag = match self.bump() {
                    Some(Tok::Con(c)) => c,
                    Some(Tok::Id(n)) => n,
                    Some(Tok::LParen) => match self.bump() {
                        Some(Tok::Con(c)) => c,
                        Some(Tok::Id(n)) => n,
                        _ => return Err("hs: bad raise".into()),
                    },
                    _ => return Err("hs: bad raise".into()),
                };
                Ok(Expr::Raise(tag))
            }
            Some(Tok::Id(name)) => {
                if self.prints.contains(&name.as_str()) {
                    return Ok(Expr::Var("print".to_string()));
                }
                if name == "True" { return Ok(Expr::Bool(true)); }
                if name == "False" { return Ok(Expr::Bool(false)); }
                Ok(Expr::Var(name))
            }
            Some(Tok::Con(c)) => Ok(Expr::Var(c)),
            Some(Tok::Op(o)) if o == "-" => {
                let inner = self.atom()?;
                Ok(Expr::Neg(Box::new(inner)))
            }
            Some(Tok::LParen) => {
                let e = self.expr()?;
                if matches!(self.peek(), Some(Tok::RParen)) { self.i += 1; }
                Ok(e)
            }
            _ => Err("hs: bad atom".into()),
        }
    }
}

fn op_prec(o: &str) -> (u8, bool) {
    match o {
        "$" => (0, true),
        "||" => (2, false),
        "&&" => (3, false),
        "==" | "/=" | "<" | ">" | "<=" | ">=" => (4, false),
        ":" | "++" => (5, true),
        "+" | "-" => (6, false),
        "*" | "/" => (7, false),
        _ => (9, false),
    }
}

fn bin_from_op(op: &str, l: Expr, r: Expr) -> Expr {
    let b = match op {
        "+" => BinOp::Add, "-" => BinOp::Sub, "*" => BinOp::Mul, "/" => BinOp::Div,
        "mod" => BinOp::Mod, "==" => BinOp::Eq, "/=" => BinOp::Ne,
        "<" => BinOp::Lt, ">" => BinOp::Gt, "<=" => BinOp::Le, ">=" => BinOp::Ge,
        "&&" => BinOp::And, "||" => BinOp::Or,
        // `$` is application: `f $ x` == f x ; `++`/`:` we approximate as add for demos
        _ => BinOp::Add,
    };
    match op {
        "$" => {
            // f $ x  => f x ; if l is a Var, call it
            if let Expr::Var(f) = l { Expr::Call(f, alloc::vec![r]) } else { Expr::Bin(BinOp::Add, Box::new(l), Box::new(r)) }
        }
        _ => Expr::Bin(b, Box::new(l), Box::new(r)),
    }
}

/// Surface knobs for an ML-family dialect (Haskell / F# / OCaml).
pub struct MlDialect {
    /// A leading keyword before a definition (`let` for F#/OCaml, `` for Haskell).
    pub def_leading: &'static str,
    /// Print builtin names (e.g. `printfn`, `print_int`, `print`).
    pub prints: &'static [&'static str],
    pub memory: crate::MemoryModel,
    pub types: crate::TypeStrategy,
    pub generics: crate::GenericsStrategy,
}

pub static HASKELL: MlDialect = MlDialect {
    def_leading: "", prints: &["print", "putStrLn"],
    memory: crate::MemoryModel::Manual, types: crate::TypeStrategy::StaticStrong,
    generics: crate::GenericsStrategy::Dictionary,
};
pub static FSHARP: MlDialect = MlDialect {
    def_leading: "let", prints: &["printfn", "printf", "print"],
    memory: crate::MemoryModel::Tracing, types: crate::TypeStrategy::StaticStrong,
    generics: crate::GenericsStrategy::Mono,
};
pub static OCAML: MlDialect = MlDialect {
    def_leading: "let", prints: &["print_int", "print_string", "print", "print_endline"],
    memory: crate::MemoryModel::Tracing, types: crate::TypeStrategy::StaticStrong,
    generics: crate::GenericsStrategy::Mono,
};

pub fn parse(src: &str) -> Result<Ast, String> {
    parse_dialect(src, &HASKELL)
}

/// Rewrite OCaml modules into flat definitions (single-file namespacing):
///   `module M = struct` ... `end`  keeps the body but renames each inner `let f` to `M__f`;
///   `open M` is dropped; `M.f` references become `M__f`. This lets a module's functions be
/// called both qualified (`M.f`) and unqualified after `open M`, verified against real ocaml.
fn flatten_modules(src: &str) -> String {
    let mut out = String::new();
    let mut module_stack: Vec<String> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    // (module name) -> its function names, and which modules are `open`ed.
    let mut mod_fns: alloc::collections::BTreeMap<String, alloc::vec::Vec<String>> = alloc::collections::BTreeMap::new();
    let mut opened: alloc::vec::Vec<String> = alloc::vec::Vec::new();
    for raw in src.lines() {
        let line = raw.trim();
        if line.starts_with("module ") && line.contains("struct") {
            let name = line["module ".len()..]
                .split(|c: char| c.is_whitespace() || c == '=')
                .find(|w| !w.is_empty())
                .unwrap_or("")
                .to_string();
            if !name.is_empty() { names.push(name.clone()); }
            module_stack.push(name);
            continue;
        }
        if line == "end" && !module_stack.is_empty() {
            module_stack.pop();
            continue;
        }
        if line.starts_with("open ") {
            let m = line["open ".len()..].trim().to_string();
            opened.push(m);
            continue;
        }
        let mut l = raw.to_string();
        if let Some(m) = module_stack.last() {
            let t = line;
            if t.starts_with("let ") {
                let rest = &t[4..];
                let rest2 = rest.strip_prefix("rec ").unwrap_or(rest);
                let name: String = rest2
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect();
                if !name.is_empty() {
                    mod_fns.entry(m.clone()).or_default().push(name.clone());
                    let old_head = alloc::format!("let {}", &rest[..name.len() + (rest.len() - rest2.len())]);
                    let new_head = alloc::format!("let {}__{}", m.to_lowercase(), name);
                    l = l.replacen(&old_head, &new_head, 1);
                }
            }
        }
        out.push_str(&l);
        out.push('\n');
    }
    let mut res = out;
    // Protect string literals: replace "..." with placeholders so the rename below can't touch
    // words inside strings, then restore them afterwards.
    let mut strs: alloc::vec::Vec<String> = alloc::vec::Vec::new();
    let mut proto = String::new();
    {
        let bs = res.clone();
        let bytes = bs.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b'"' {
                let st = i;
                i += 1;
                while i < bytes.len() && bytes[i] != b'"' {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() { i += 1; }
                    i += 1;
                }
                if i < bytes.len() { i += 1; }
                strs.push(bs[st..i].to_string());
                proto.push_str(&alloc::format!("\u{1}{}\u{1}", strs.len() - 1));
            } else {
                proto.push(bytes[i] as char);
                i += 1;
            }
        }
    }
    res = proto;
    for n in &names {
        res = res.replace(&alloc::format!("{}.", n), &alloc::format!("{}__", n.to_lowercase()));
    }
    // `open M` makes M's functions available unqualified: rewrite bare `f` calls to `m__f`.
    for m in &opened {
        if let Some(fns) = mod_fns.get(m) {
            for f in fns {
                // Replace whole-word `f` with `m__f` (avoid touching `m__f` or `M.f` already rewritten).
                let prefix = alloc::format!("{}__", m.to_lowercase());
                let mut out2 = String::new();
                let bytes = res.as_bytes();
                let mut i = 0;
                while i < bytes.len() {
                    let c = bytes[i] as char;
                    if c.is_alphanumeric() || c == '_' {
                        let st = i;
                        while i < bytes.len() && ((bytes[i] as char).is_alphanumeric() || bytes[i] == b'_') { i += 1; }
                        let word = &res[st..i];
                        if word == f { out2.push_str(&alloc::format!("{}{}", prefix, f)); }
                        else { out2.push_str(word); }
                    } else {
                        out2.push(c);
                        i += 1;
                    }
                }
                res = out2;
            }
        }
    }
    // Restore protected string literals.
    for (idx, lit) in strs.iter().enumerate() {
        res = res.replace(&alloc::format!("\u{1}{}\u{1}", idx), lit);
    }
    res
}

pub fn parse_dialect(src: &str, d: &'static MlDialect) -> Result<Ast, String> {
    let owned;
    let src = if d.def_leading == "let" && src.contains("module ") && src.contains("struct") {
        owned = flatten_modules(src);
        owned.as_str()
    } else {
        src
    };
    let lines = lines_of(src)?;
    let mut funcs: Vec<Func> = Vec::new();
    let mut toplevel: Vec<(String, Expr)> = Vec::new();
    let mut pos = 0usize;
    while pos < lines.len() {
        let mut line_toks = lines[pos].toks.clone();
        let indent = lines[pos].indent;
        if indent != 0 {
            return Err("hs: top-level definition must start at column 0".into());
        }
        // Strip a leading definition keyword (`let` for F#/OCaml).
        if !d.def_leading.is_empty() {
            if let Some(Tok::Id(w)) = line_toks.first() {
                if w == d.def_leading {
                    line_toks.remove(0);
                    // OCaml/F#  — drop the  keyword.
                    if matches!(line_toks.first(), Some(Tok::Id(r)) if r == "rec") { line_toks.remove(0); }
                }
            }
        }
        // A `let () = ...` / `let main () = ...` OCaml entry: drop the `()` unit param pattern.
        let line = &Line { indent, toks: line_toks };
        // `name args = rhs` — split at the `=` token.
        let eq = line.toks.iter().position(|t| matches!(t, Tok::Eq));
        let Some(eq) = eq else {
            return Err("hs: expected a definition `name args = expr`".into());
        };
        let head = &line.toks[..eq];
        let rhs_toks = &line.toks[eq + 1..];
        // head: name then argument names. OCaml entry points use `let () = ...` (unit pattern) and
        // `let main () = ...`; the leading `()` names the function `main` implicitly.
        let name = match head.first() {
            Some(Tok::Id(n)) => n.clone(),
            Some(Tok::LParen) => "main".to_string(), // `let () = ...`  => entry `main`
            _ => return Err("hs: definition must start with a lowercase name".into()),
        };
        let mut params = Vec::new();
        for t in &head[1..] {
            // skip `()` unit-pattern params; take plain parameter names
            if let Tok::Id(a) = t { params.push((a.clone(), Ty::I64)); }
        }
        pos += 1;
        // body: this line's RHS, plus any following lines MORE indented (where-block, guards).
        let mut body: Vec<Stmt> = Vec::new();
        // Guards on following `| cond = expr` lines:
        let mut guard_arms: Vec<(Expr, Expr)> = Vec::new();
        let mut where_stmts: Vec<Stmt> = Vec::new();
        while pos < lines.len() {
            let l = &lines[pos];
            if l.indent <= indent { break; }
            if matches!(l.toks.first(), Some(Tok::Pipe)) {
                // guard: | cond = expr
                let e2 = l.toks.iter().position(|t| matches!(t, Tok::Eq));
                if let Some(e2) = e2 {
                    let cond = parse_expr(&l.toks[1..e2])?;
                    let val = parse_expr(&l.toks[e2 + 1..])?;
                    guard_arms.push((cond, val));
                }
                pos += 1;
            } else if matches!(l.toks.first(), Some(Tok::Id(w)) if w == "where") {
                // where-block: following lines more indented than `where`, each `x = e`
                pos += 1;
                let wind = if pos < lines.len() { lines[pos].indent } else { l.indent + 1 };
                while pos < lines.len() && lines[pos].indent >= wind {
                    let wl = &lines[pos];
                    if let Some(we) = wl.toks.iter().position(|t| matches!(t, Tok::Eq)) {
                        let wn = match wl.toks.first().and_then(|t| if let Tok::Id(n) = t { Some(n.clone()) } else { None }) { Some(n) => n, None => { pos += 1; continue; } };
                        let wv = parse_expr(&wl.toks[we + 1..])?;
                        where_stmts.push(Stmt::Let(wn, None, wv));
                    }
                    pos += 1;
                }
            } else {
                break;
            }
        }
        // Assemble body: where-bindings first, then the expression / guards.
        body.extend(where_stmts);
        if !guard_arms.is_empty() {
            // if-with-guards: chain into nested If; default fallthrough returns 0
            let rhs_expr = parse_expr(rhs_toks)?;
            let _ = rhs_expr;
            let mut cur = Stmt::Return(Expr::Int(0));
            for (cond, val) in guard_arms.into_iter().rev() {
                cur = Stmt::If(cond, alloc::vec![Stmt::Return(val)], alloc::vec![cur]);
            }
            body.push(cur);
        } else {
            let rhs = parse_expr(rhs_toks)?;
            // `if c then a else b` in body position must be a real branch (both arms evaluated by
            // the arithmetic ternary would break recursion). Lower to an If statement with returns.
            let ternary = match &rhs {
                Expr::Call(f, a) if f == "__ternary" && a.len() == 3 => Some((a[0].clone(), a[1].clone(), a[2].clone())),
                _ => None,
            };
            if let Some((cond, ta, eb)) = ternary {
                body.push(Stmt::If(cond, alloc::vec![Stmt::Return(ta)], alloc::vec![Stmt::Return(eb)]));
            } else if matches!(&rhs, Expr::Call(f, _) if f == "print") {
                body.push(Stmt::ExprStmt(rhs));
                body.push(Stmt::Return(Expr::Int(0)));
            } else {
                body.push(Stmt::Return(rhs));
            }
        }
        // A zero-parameter binding `let x = expr` (not `main`) is a top-level value evaluated at
        // program start — store it and inject into `main`'s prologue (OCaml top-level `let`).
        if params.is_empty() && name != "main" && !d.def_leading.is_empty() {
            if let Some(Stmt::Return(e)) = body.last().cloned() {
                toplevel.push((name, e));
                continue;
            }
        }
        if let Some(existing) = funcs.iter_mut().find(|f| f.name == name) {
            existing.body = body;
        } else {
            funcs.push(Func { name, tparams: Vec::new(), params, ret: Ty::I64, body, is_static: false, is_export: false, defaults: Vec::new() });
        }
    }
    if !toplevel.is_empty() {
        if let Some(mainf) = funcs.iter_mut().find(|f| f.name == "main") {
            let mut prologue: alloc::vec::Vec<Stmt> = toplevel.into_iter().map(|(n, e)| Stmt::Let(n, None, e)).collect();
            prologue.extend(core::mem::take(&mut mainf.body));
            mainf.body = prologue;
        }
    }
    if funcs.is_empty() { return Err("hs: no definitions".into()); }
    Ok(Ast {
        funcs,
        structs: Vec::new(),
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

fn parse_expr(t: &[Tok]) -> Result<Expr, String> {
    let mut e = Ex { t, i: 0, prints: ALL_PRINTS };
    e.expr()
}
