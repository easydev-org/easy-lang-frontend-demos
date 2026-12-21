//! A **real S-expression parser** for the Racket/Clojure family — parentheses, prefix operators,
//! `(define (f x) body)`, `(if c a b)`, `(let ((x 1)) body)`, lambda-free subset. This is NOT the
//! shared brace parser: the surface syntax (s-expressions) is fundamentally different, which is the
//! whole point of a per-language frontend.
//!
//! It produces the shared `demos_core::Ast`, so the AST→IR emitter, type checker and memory model
//! are reused — only the *surface* is language-specific.
#![allow(dead_code)]

use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::{Ast, BinOp, Expr, Func, Stmt, Ty};

/// A token in an S-expression source.
#[derive(Clone, Debug, PartialEq)]
enum Tok {
    LParen,
    RParen,
    /// `[` / `]` — Clojure uses brackets for binding vectors.
    LBracket,
    RBracket,
    Atom(String),
    Str(String),
    Num(i64),
    Bool(bool),
}

fn tokenize(src: &str) -> Result<Vec<Tok>, String> {
    let b: Vec<char> = src.chars().collect();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i];
        match c {
            '(' => { out.push(Tok::LParen); i += 1; }
            ')' => { out.push(Tok::RParen); i += 1; }
            '[' => { out.push(Tok::LBracket); i += 1; }
            ']' => { out.push(Tok::RBracket); i += 1; }
            ';' => {
                // line comment to end of line
                while i < b.len() && b[i] != '\n' { i += 1; }
            }
            '"' => {
                i += 1;
                let mut s = String::new();
                while i < b.len() && b[i] != '"' {
                    if b[i] == '\\' && i + 1 < b.len() { i += 1; }
                    s.push(b[i]);
                    i += 1;
                }
                if i >= b.len() { return Err("sx: unterminated string".to_string()); }
                i += 1; // closing quote
                out.push(Tok::Str(s));
            }
            c if c.is_whitespace() => { i += 1; }
            _ => {
                let mut s = String::new();
                while i < b.len()
                    && !matches!(b[i], '(' | ')' | '[' | ']' | '"' | ';')
                    && !b[i].is_whitespace()
                {
                    s.push(b[i]);
                    i += 1;
                }
                if s == "true" { out.push(Tok::Bool(true)); }
                else if s == "false" { out.push(Tok::Bool(false)); }
                else if let Ok(n) = s.parse::<i64>() { out.push(Tok::Num(n)); }
                else if s.starts_with('#') {
                    // `#t` / `#f` booleans
                    if s == "#t" { out.push(Tok::Bool(true)); }
                    else if s == "#f" { out.push(Tok::Bool(false)); }
                    else { return Err("sx: bad # literal".to_string()); }
                } else { out.push(Tok::Atom(s)); }
            }
        }
    }
    Ok(out)
}

/// A parsed S-expression datum.
#[derive(Clone, Debug)]
enum Sexp {
    Atom(String),
    Str(String),
    Num(i64),
    Bool(bool),
    List(Vec<Sexp>),
    /// `[...]` vector (Clojure binding list).
    Vec(Vec<Sexp>),
}

fn parse_all(toks: &[Tok]) -> Result<Vec<Sexp>, String> {
    let mut pos = 0usize;
    let mut out = Vec::new();
    while pos < toks.len() {
        out.push(parse_one(toks, &mut pos)?);
    }
    Ok(out)
}

fn parse_one(toks: &[Tok], pos: &mut usize) -> Result<Sexp, String> {
    if *pos >= toks.len() { return Err("sx: unexpected end".to_string()); }
    let t = &toks[*pos];
    *pos += 1;
    match t {
        Tok::Num(n) => Ok(Sexp::Num(*n)),
        Tok::Str(s) => Ok(Sexp::Str(s.clone())),
        Tok::Bool(b) => Ok(Sexp::Bool(*b)),
        Tok::Atom(a) => Ok(Sexp::Atom(a.clone())),
        Tok::LParen => {
            let mut items = Vec::new();
            loop {
                if *pos >= toks.len() { return Err("sx: unterminated (".to_string()); }
                if toks[*pos] == Tok::RParen { *pos += 1; break; }
                items.push(parse_one(toks, pos)?);
            }
            Ok(Sexp::List(items))
        }
        Tok::LBracket => {
            let mut items = Vec::new();
            loop {
                if *pos >= toks.len() { return Err("sx: unterminated [".to_string()); }
                if toks[*pos] == Tok::RBracket { *pos += 1; break; }
                items.push(parse_one(toks, pos)?);
            }
            Ok(Sexp::Vec(items))
        }
        Tok::RParen => Err("sx: unexpected )".to_string()),
        Tok::RBracket => Err("sx: unexpected ]".to_string()),
    }
}

/// Operator atoms -> BinOp.
fn binop_of(name: &str) -> Option<BinOp> {
    Some(match name {
        "+" => BinOp::Add,
        "-" => BinOp::Sub,
        "*" => BinOp::Mul,
        "/" => BinOp::Div,
        "mod" | "modulo" | "rem" => BinOp::Mod,
        "=" | "==" => BinOp::Eq,
        "not=" | "!=" => BinOp::Ne,
        "<" => BinOp::Lt,
        ">" => BinOp::Gt,
        "<=" => BinOp::Le,
        ">=" => BinOp::Ge,
        "and" => BinOp::And,
        "or" => BinOp::Or,
        _ => return None,
    })
}

struct Cx {
    /// Print builtin name in this dialect.
    print: &'static str,
    /// Whether `(if c a b)` needs an else (Racket: 2-arm allowed; Clojure: 2-arm allowed).
    _two_arm_ok: bool,
}

/// Compile one S-expression into an expression.
fn sexpr_expr(s: &Sexp, cx: &Cx) -> Result<Expr, String> {
    match s {
        Sexp::Num(n) => Ok(Expr::Int(*n)),
        Sexp::Str(t) => Ok(Expr::Str(t.clone())),
        Sexp::Bool(b) => Ok(Expr::Bool(*b)),
        Sexp::Atom(a) => Ok(Expr::Var(a.clone())),
        Sexp::Vec(_) => Err("sx: vector is only valid in a binding position".to_string()),
        Sexp::List(items) => {
            if items.is_empty() { return Err("sx: () is not an expression".to_string()); }
            // (op a b)
            if let Sexp::Atom(head) = &items[0] {
                if let Some(op) = binop_of(head) {
                    if items.len() != 3 { return Err("sx: binary op wants 2 args".to_string()); }
                    let a = sexpr_expr(&items[1], cx)?;
                    let b = sexpr_expr(&items[2], cx)?;
                    return Ok(Expr::Bin(op, Box::new(a), Box::new(b)));
                }
                if head == "not" {
                    if items.len() != 2 { return Err("sx: not wants 1 arg".to_string()); }
                    return Ok(Expr::Not(Box::new(sexpr_expr(&items[1], cx)?)));
                }
                if head == "-" && items.len() == 2 {
                    return Ok(Expr::Neg(Box::new(sexpr_expr(&items[1], cx)?)));
                }
                // (if c a b) as an expression
                if head == "if" {
                    return Err("sx: if must appear in statement position".to_string());
                }
                // (f a b ...) function call; special-case the print builtin name
                let fname = if head == cx.print { "print".to_string() } else { head.clone() };
                let mut args = Vec::new();
                for it in &items[1..] { args.push(sexpr_expr(it, cx)?); }
                return Ok(Expr::Call(fname, args));
            }
            Err("sx: bad application head".to_string())
        }
    }
}

/// Compile a body: a sequence of S-expressions, the last of which is the return value.
fn sexpr_body(body: &[Sexp], cx: &Cx) -> Result<Vec<Stmt>, String> {
    let mut out = Vec::new();
    if body.is_empty() {
        out.push(Stmt::Return(Expr::Int(0)));
        return Ok(out);
    }
    for (i, s) in body.iter().enumerate() {
        let last = i + 1 == body.len();
        sexpr_stmt(s, cx, last, &mut out)?;
    }
    Ok(out)
}

fn is_special(s: &Sexp, name: &str) -> bool {
    if let Sexp::List(items) = s {
        if let Some(Sexp::Atom(h)) = items.first() { return h == name; }
    }
    false
}

fn sexpr_stmt(s: &Sexp, cx: &Cx, last: bool, out: &mut Vec<Stmt>) -> Result<(), String> {
    // (define (f params) body...) handled at top level, not here.
    // (define x e) -> let
    if is_special(s, "define") || is_special(s, "def") {
        if let Sexp::List(items) = s {
            if items.len() < 3 { return Err("sx: define wants (define name value)".to_string()); }
            if let Sexp::Atom(name) = &items[1] {
                let v = sexpr_expr(&items[2], cx)?;
                out.push(Stmt::Let(name.clone(), None, v));
                if last { out.push(Stmt::Return(Expr::Var(name.clone()))); }
                return Ok(());
            }
            return Err("sx: function define must be top-level".to_string());
        }
    }
    // (let ((a 1) (b 2)) body) or (let [a 1 b 2] body)
    if is_special(s, "let") || is_special(s, "let*") {
        if let Sexp::List(items) = s {
            let binds: Vec<(String, Expr)> = match items.get(1) {
                Some(Sexp::List(bs)) => {
                    let mut v = Vec::new();
                    for b in bs {
                        if let Sexp::List(pair) = b {
                            if pair.len() != 2 { return Err("sx: bad binding".to_string()); }
                            if let Sexp::Atom(n) = &pair[0] {
                                v.push((n.clone(), sexpr_expr(&pair[1], cx)?));
                            } else { return Err("sx: binding name".to_string()); }
                        } else { return Err("sx: bad binding form".to_string()); }
                    }
                    v
                }
                Some(Sexp::Vec(bs)) => {
                    let mut v = Vec::new();
                    let mut k = 0;
                    while k + 1 < bs.len() {
                        if let Sexp::Atom(n) = &bs[k] {
                            v.push((n.clone(), sexpr_expr(&bs[k + 1], cx)?));
                        } else { return Err("sx: binding name".to_string()); }
                        k += 2;
                    }
                    v
                }
                _ => return Err("sx: let wants a binding list".to_string()),
            };
            for (n, e) in binds { out.push(Stmt::Let(n, None, e)); }
            let body = &items[2..];
            let inner = sexpr_body(body, cx)?;
            out.extend(inner);
            return Ok(());
        }
    }
    // (if c then else...) as a statement
    if is_special(s, "if") || is_special(s, "when") || is_special(s, "cond") {
        if let Sexp::List(items) = s {
            if items.len() < 3 { return Err("sx: if wants cond + then".to_string()); }
            let cond = sexpr_expr(&items[1], cx)?;
            let then = sexpr_body(&items[2..3], cx)?;
            let els = if items.len() >= 4 { sexpr_body(&items[3..4], cx)? } else { Vec::new() };
            out.push(Stmt::If(cond, then, els));
            if last {
                // `if` in tail position returns 0 for simplicity (dialects differ); demos print.
            }
            return Ok(());
        }
    }
    // (while c body...) / (loop ...) — Racket doesn't have while; use for demos.
    if is_special(s, "while") {
        if let Sexp::List(items) = s {
            let cond = sexpr_expr(&items[1], cx)?;
            // Loop body: every form is a statement (no implicit return), so `(define x e)` inside
            // becomes a `Let` and a bare expression becomes an `ExprStmt`.
            let mut body = Vec::new();
            for form in &items[2..] {
                sexpr_stmt(form, cx, false, &mut body)?;
            }
            out.push(Stmt::While(cond, body));
            return Ok(());
        }
    }
    // (print x) as a statement
    let e = sexpr_expr(s, cx)?;
    // A call in tail position: `(print x)` is a side-effecting statement (its value is unused), so
    // treat it as ExprStmt and return 0; any other tail expression is the function's value.
    let is_call_head_print = matches!(&e, Expr::Call(n, _) if n == "print");
    if last && !is_call_head_print {
        out.push(Stmt::Return(e));
    } else {
        out.push(Stmt::ExprStmt(e));
        if last {
            out.push(Stmt::Return(Expr::Int(0)));
        }
    }
    Ok(())
}

/// Parse a whole program: a sequence of `(define (f ...) body)` and `(define x v)` forms (Racket),
/// or `(defn f [x] body)` (Clojure).
pub fn parse(src: &str, print_name: &'static str, clojure: bool) -> Result<Ast, String> {
    let toks = tokenize(src)?;
    let forms = parse_all(&toks)?;
    let cx = Cx { print: print_name, _two_arm_ok: true };
    let mut funcs: Vec<Func> = Vec::new();
    // Racket `(define (f x) body)`: the main entry is a func named `main`.
    for f in &forms {
        if let Sexp::List(items) = f {
            let head = match items.first() {
                Some(Sexp::Atom(h)) => h.as_str(),
                _ => continue,
            };
            let is_defn = if clojure { head == "defn" } else { head == "define" };
            let is_defvar = if clojure { head == "def" } else { head == "define" };
            if is_defn {
                // (defn f [x y] body...)   or   (define (f x y) body...)
                if clojure {
                    // Clojure style: (defn name [params] body...)
                    let name = match items.get(1) {
                        Some(Sexp::Atom(n)) => n.clone(),
                        _ => return Err("sx: defn needs a name".to_string()),
                    };
                    let params = match items.get(2) {
                        Some(Sexp::Vec(ps)) => {
                            let mut v = Vec::new();
                            for p in ps {
                                if let Sexp::Atom(pn) = p { v.push((pn.clone(), Ty::I64)); }
                                else { return Err("sx: param name".to_string()); }
                            }
                            v
                        }
                        _ => return Err("sx: defn needs [params]".to_string()),
                    };
                    let body = sexpr_body(&items[3..], &cx)?;
                    funcs.push(Func { name, tparams: Vec::new(), params, ret: Ty::I64, body, is_static: false, is_export: false, defaults: Vec::new() });
                } else {
                    // Racket style: (define (f x y) body...)
                    let sig = match items.get(1) {
                        Some(Sexp::List(sig)) => sig,
                        _ => {
                            // (define name value) — a top-level variable, treat as 0-arg func? no.
                            continue;
                        }
                    };
                    let name = match sig.first() {
                        Some(Sexp::Atom(n)) => n.clone(),
                        _ => return Err("sx: define needs a function head".to_string()),
                    };
                    let mut params = Vec::new();
                    for p in &sig[1..] {
                        if let Sexp::Atom(pn) = p { params.push((pn.clone(), Ty::I64)); }
                        else { return Err("sx: param name".to_string()); }
                    }
                    let body = sexpr_body(&items[2..], &cx)?;
                    funcs.push(Func { name, tparams: Vec::new(), params, ret: Ty::I64, body, is_static: false, is_export: false, defaults: Vec::new() });
                }
            } else if is_defvar && items.len() == 3 {
                // top-level constant: ignore for execution, but keep the symbol available.
            }
        }
    }
    if funcs.is_empty() {
        return Err("sx: no definitions".to_string());
    }
    let memory = crate::MemoryModel::Tracing;
    Ok(Ast {
        funcs,
        structs: Vec::new(),
        memory,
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
