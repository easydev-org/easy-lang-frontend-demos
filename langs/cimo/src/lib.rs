//! `cimo` — a **C / C++-like** demo frontend for the easy-lang framework.
//!
//! A *mock* frontend modelling C/C++ syntax shape + a core behavioural subset, **not** a full
//! implementation. It parses into the shared `demos_core::Ast` and lets `demos_core::emit_program`
//! lower to the canonical `easy-lang-ir`. C++ **templates** are done by compile-time instantiation
//! (frontend monomorphization — exactly what C++ itself does; no new IR, no runtime cost).
//!
//! Modelled:
//!   - C core: `int main() { ... }`, `int x = e;`, assignment, `if/else`, `while`, arithmetic,
//!     comparison, `print(x)`, `return`.
//!   - C++: `struct`/`class` with fields + methods; `template<typename T> T f(T a) {...}` and
//!     explicit instantiation calls `f<i64>(...)` (mangled + emitted by demos-core).
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use demos_core::{Ast, Expr, Func, MemoryModel, Stmt, StructDecl};
use easy_lang_ir::{BinOp, Ty};
use easy_lang_sdk::{easy_lang_plugin, Plugin};

struct Cimo;

impl Plugin for Cimo {
    fn check(&self, src: &str) -> Result<(), &'static str> {
        parse_ok(src).map(|_| ()).map_err(|_| "cimo: rejected")
    }
    fn lower(&self, _src: &str) -> Result<&'static str, &'static str> {
        Err("cimo: use lower_program")
    }
    fn lower_program(&self, src: &str) -> Option<Vec<u8>> {
        let ast = match parse_ok(src) { Ok(a) => a, Err(_) => return None };
        // C++ code with classes uses ARC objects; pure C uses manual/stack values.
        demos_core::emit_program(&ast).ok().and_then(|p| p.encode().ok())
    }
}
easy_lang_plugin!(Cimo);

pub fn parse_ok(src: &str) -> Result<Ast, String> {
    // Preprocessor directives (`#include <...>`, `#define ...`) are line-oriented: strip them.
    // Object-like macros `#define NAME VALUE` are expanded textually in the remaining lines
    // (identifier boundaries only, so `N` does not rewrite `NAME` or `snake_case`).
    let mut macros: Vec<(String, String)> = Vec::new();
    let mut fmacros: Vec<(String, Vec<String>, String)> = Vec::new();
    let mut body_lines: Vec<&str> = Vec::new();
    for l in src.lines() {
        let t = l.trim_start();
        if t.starts_with('#') {
            if let Some(rest) = t.strip_prefix("#define") {
                let rest = rest.trim();
                // Function-like macro `#define NAME(a, b) body` — record params + body; expansion
                // happens by textual substitution of the argument expressions at each call site.
                if let Some(lp) = rest.find('(') {
                    let name = rest[..lp].trim();
                    if !name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
                        if let Some(rp) = rest[lp..].find(')') {
                            let params: Vec<String> = rest[lp + 1..lp + rp].split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect();
                            let body = rest[lp + rp + 1..].trim().to_string();
                            fmacros.push((name.to_string(), params, body));
                            body_lines.push("");
                            continue;
                        }
                    }
                }
                let mut parts = rest.splitn(2, |c: char| c.is_whitespace());
                if let Some(name) = parts.next() {
                    let val = parts.next().unwrap_or("").trim().to_string();
                    if !name.is_empty() && !name.contains('(') {
                        macros.push((name.to_string(), val));
                    }
                }
            }
            body_lines.push("");
        } else {
            body_lines.push(l);
        }
    }
    let cleaned: String = if macros.is_empty() && fmacros.is_empty() {
        body_lines.join("\n")
    } else {
        body_lines.join("\n").split('\n').map(|line| {
            let mut cur = line.to_string();
            // Function-like macro expansion: find `NAME(`, parse balanced args, substitute params.
            for (name, params, body) in &fmacros {
                let pat = alloc::format!("{}(", name);
                while let Some(pos) = cur.find(&pat) {
                    let before_ok = pos == 0 || !(cur.as_bytes()[pos - 1] as char).is_ascii_alphanumeric() && cur.as_bytes()[pos - 1] != b'_';
                    if !before_ok { break; }
                    let arg_start = pos + pat.len();
                    let mut depth = 0i32;
                    let mut i = arg_start;
                    let mut arg_end = None;
                    while i < cur.len() {
                        match cur.as_bytes()[i] {
                            b'(' => depth += 1,
                            b')' => { if depth == 0 { arg_end = Some(i); break; } depth -= 1; }
                            _ => {}
                        }
                        i += 1;
                    }
                    let Some(end) = arg_end else { break; };
                    let args: Vec<String> = cur[arg_start..end].split(',').map(|x| x.trim().to_string()).collect();
                    let mut expanded = body.clone();
                    // Stringize `#param` -> `"arg"` before normal substitution (skip the `##`
                    // token-paste operator, where the `#` is preceded by another `#`).
                    for (p, a) in params.iter().zip(args.iter()) {
                        let needle = alloc::format!("#{}", p);
                        let mut out = String::new();
                        let mut rest = expanded.as_str();
                        while let Some(pos) = rest.find(&needle) {
                            let prev_is_hash = pos > 0 && rest.as_bytes()[pos - 1] == b'#';
                            if prev_is_hash {
                                out.push_str(&rest[..pos + 1]);
                                rest = &rest[pos + 1..];
                            } else {
                                out.push_str(&rest[..pos]);
                                out.push('"');
                                out.push_str(a.trim_matches('"'));
                                out.push('"');
                                rest = &rest[pos + needle.len()..];
                            }
                        }
                        out.push_str(rest);
                        expanded = out;
                    }
                    for (p, a) in params.iter().zip(args.iter()) {
                        // word-boundary replace of param p with arg a
                        let mut out = String::new();
                        let b = expanded.as_bytes();
                        let mut k = 0usize;
                        while k < b.len() {
                            if b[k].is_ascii_alphabetic() || b[k] == b'_' {
                                let s0 = k;
                                while k < b.len() && (b[k].is_ascii_alphanumeric() || b[k] == b'_') { k += 1; }
                                let id = &expanded[s0..k];
                                if id == p.as_str() { out.push_str(a); } else { out.push_str(id); }
                            } else {
                                out.push(b[k] as char);
                                k += 1;
                            }
                        }
                        expanded = out;
                    }
                    // Token paste `a ## b` first (concatenate the two operands' text).
                    while let Some(hp) = expanded.find("##") {
                        let left_end = expanded[..hp].trim_end().len();
                        let right_start = expanded[hp + 2..].find(|c: char| !c.is_whitespace()).map(|k| hp + 2 + k).unwrap_or(expanded.len());
                        let left_start = expanded[..left_end].rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).map(|k| k + 1).unwrap_or(0);
                        let right_end = expanded[right_start..].find(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).map(|k| right_start + k).unwrap_or(expanded.len());
                        let joined = alloc::format!("{}{}", &expanded[left_start..left_end], &expanded[right_start..right_end]);
                        expanded = alloc::format!("{}{}{}", &expanded[..left_start], joined, &expanded[right_end..]);
                    }
                    cur = alloc::format!("{}{}{}", &cur[..pos], expanded, &cur[end + 1..]);
                }
            }
            for (name, val) in &macros {
                let mut out = String::new();
                let bytes = cur.as_bytes();
                let mut i = 0usize;
                while i < bytes.len() {
                    let is_id = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
                    if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                        let start = i;
                        while i < bytes.len() && is_id(bytes[i]) { i += 1; }
                        let ident = &cur[start..i];
                        if ident == name.as_str() { out.push_str(val); } else { out.push_str(ident); }
                    } else {
                        out.push(bytes[i] as char);
                        i += 1;
                    }
                }
                cur = out;
            }
            cur
        }).collect::<Vec<_>>().join("\n")
    };
    let toks = tokenize(&cleaned)?;
    let mut p = P { t: toks, i: 0, cur_fields: Vec::new(), cur_locals: Vec::new(), enums: Vec::new() };
    let mut ast = Ast::new().with_memory(MemoryModel::Arc); // C++ objects => ARC
    while !matches!(p.peek(), Tk::Eof) {
        // `using namespace std;` / `using std::cout;`
        if p.at_kw("using") {
            while !p.at_op(";") && !matches!(p.peek(), Tk::Eof) { p.i += 1; }
            if p.at_op(";") { p.i += 1; }
            continue;
        }
        // `namespace ns { ... }` — inline the body (names inside are callable directly; `ns::f`
        // calls resolve at emit via the last `::` segment).
        if p.at_kw("namespace") {
            p.i += 1;
            let _name = p.ident()?;
            p.eat_op("{")?;
            while !p.at_op("}") && !matches!(p.peek(), Tk::Eof) {
                if p.at_kw("struct") || p.at_kw("class") { ast.structs.push(p.parse_struct()?); }
                else if p.at_kw("template") { let f = p.parse_template_func()?; ast.funcs.push(f); }
                else { ast.funcs.push(p.parse_func()?); }
            }
            p.eat_op("}")?;
            continue;
        }
        // `enum Name { A, B = 5, C };` — constants in declaration order (starting at 0).
        if p.at_kw("enum") {
            p.i += 1;
            if matches!(p.peek(), Tk::Id(_)) && !p.at_op("{") { let _ = p.ident()?; }
            p.eat_op("{")?;
            let mut val: i64 = 0;
            while !p.at_op("}") && !matches!(p.peek(), Tk::Eof) {
                let en = p.ident()?;
                if p.at_op("=") { p.i += 1; if let Tk::Num(n) = p.bump() { val = n; } }
                p.enums.push((en, val));
                val += 1;
                if p.at_op(",") { p.i += 1; } else { break; }
            }
            p.eat_op("}")?;
            if p.at_op(";") { p.i += 1; }
            continue;
        }
        // Class full specialization `template<> class Box<int> { ... }`: parse the generic body
        // and register it under the generic name (methods are dispatchable by static receiver
        // type; first-declared concrete class of a name wins). Partial class specialization in
        // this subset is handled by the generic class body when type args are erased.
        if p.at_kw("template") && matches!(p.peek_n(1), Tk::Op("<")) && matches!(p.peek_n(2), Tk::Op(">")) {
            let mut j = p.i + 3;
            if matches!(p.t.get(j), Some(Tk::Id(w)) if w == "class" || w == "struct") {
                p.i = j;
                let sd = p.parse_struct()?;
                ast.structs.push(sd);
                continue;
            }
        }
        if p.at_kw("struct") || p.at_kw("class") { ast.structs.push(p.parse_struct()?); }
        else if p.at_kw("template") {
            // `template<typename T> class Box { ... }` vs `template<typename T> T f(T a)`.
            let mut j = p.i + 1;
            let mut depth = 0i32;
            while j < p.t.len() {
                match &p.t[j] {
                    Tk::Op("<") => depth += 1,
                    Tk::Op(">") => { depth -= 1; if depth == 0 { j += 1; break; } }
                    _ => {}
                }
                j += 1;
            }
            // Collect template parameter names before parsing the class.
            let mut tps: Vec<String> = Vec::new();
            if p.at_op("<") {
                let mut k = p.i + 1;
                while k < j.saturating_sub(1) {
                    if let Tk::Id(w) = &p.t[k] {
                        if matches!(w.as_str(), "typename" | "class" | "int" | "size_t" | "long" | "bool") {
                            if let Some(Tk::Id(n)) = p.t.get(k + 1) { tps.push(n.clone()); k += 2; continue; }
                        }
                    }
                    k += 1;
                }
            }
            if matches!(p.t.get(j), Some(Tk::Id(w)) if w == "class" || w == "struct") {
                p.i = j;
                let mut sd = p.parse_struct()?;
                if sd.tparams.is_empty() { sd.tparams = tps; }
                ast.structs.push(sd);
            } else { let f = p.parse_template_func()?; ast.funcs.push(f); }
        }
        else if p.at_kw("extern") {
            // `extern int name(int a, int b) from "ext/<target>/...";`
            p.i += 1;
            let _ret = p.ty()?;
            let name = p.ident()?;
            if p.at_op("(") {
                let mut depth = 0i32;
                loop {
                    if p.at_op("(") { depth += 1; }
                    else if p.at_op(")") { depth -= 1; if depth == 0 { p.i += 1; break; } }
                    if matches!(p.peek(), Tk::Eof) { break; }
                    p.i += 1;
                }
            }
            let mut sym = String::new();
            if p.at_kw("from") { p.i += 1; if let Tk::Str(x) = p.peek().clone() { sym = x; p.i += 1; } }
            while !p.at_op(";") && !matches!(p.peek(), Tk::Eof) { p.i += 1; }
            if p.at_op(";") { p.i += 1; }
            if !sym.is_empty() { ast.externs.push((name, sym)); }
        }
        else {
            let mut exp = false;
            while p.at_kw("export") { exp = true; p.i += 1; }
            let mut f = p.parse_func()?;
            f.is_export = exp;
            ast.funcs.push(f);
        }
    }
    Ok(ast)
}

// ---------------- tokenizer ----------------

#[derive(Clone, Debug, PartialEq)]
enum Tk { Id(String), Num(i64), Str(String), Op(&'static str), Eof }

fn tokenize(src: &str) -> Result<Vec<Tk>, String> {
    let b = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() { i += 1; continue; }
        if c == b'/' && i + 1 < b.len() && b[i + 1] == b'/' { while i < b.len() && b[i] != b'\n' { i += 1; } continue; }
        if c.is_ascii_alphabetic() || c == b'_' {
            let s = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
            out.push(Tk::Id(core::str::from_utf8(&b[s..i]).map_err(|_| "utf8")?.to_string()));
            continue;
        }
        if c.is_ascii_digit() {
            let s = i;
            while i < b.len() && b[i].is_ascii_digit() { i += 1; }
            // floating literal: digits '.' digits -> encode as `#f<value>` string token
            if i < b.len() && b[i] == b'.' && i + 1 < b.len() && b[i + 1].is_ascii_digit() {
                i += 1;
                while i < b.len() && b[i].is_ascii_digit() { i += 1; }
                let txt = core::str::from_utf8(&b[s..i]).map_err(|_| "utf8")?.to_string();
                out.push(Tk::Str(alloc::format!("#f{}", txt)));
                continue;
            }
            out.push(Tk::Num(core::str::from_utf8(&b[s..i]).map_err(|_| "utf8")?.parse::<i64>().map_err(|_| "int")?));
            continue;
        }
        if c == b'\'' {
            // C++ char literal 'x' -> "#c<code>\u{1}<char>".
            i += 1;
            if i >= b.len() { return Err("cimo: unterminated char".into()); }
            let ch = if b[i] == b'\\' && i + 1 < b.len() { i += 1; b[i] } else { b[i] };
            i += 1;
            if i >= b.len() || b[i] != b'\'' { return Err("cimo: unterminated char".into()); }
            i += 1;
            out.push(Tk::Str(alloc::format!("#c{}\u{1}{}", ch as u32, ch as char)));
            continue;
        }
        if c == b'"' {
            i += 1;
            let mut st = String::new();
            while i < b.len() && b[i] != b'"' {
                if b[i] == b'\\' && i + 1 < b.len() { i += 1; st.push(match b[i] { b'n' => '\n', b't' => '\t', x => x as char }); }
                else { st.push(b[i] as char); }
                i += 1;
            }
            i += 1;
            out.push(Tk::Str(st));
            continue;
        }
        let two: Option<&'static str> = if i + 1 < b.len() {
            match &b[i..i + 2] {
                b"==" => Some("=="), b"!=" => Some("!="), b"<=" => Some("<="), b">=" => Some(">="),
                b"&&" => Some("&&"), b"||" => Some("||"), b"+=" => Some("+="), b"-=" => Some("-="),
                b"->" => Some("->"), b"<<" => Some("<<"), b">>" => Some(">>"), b"::" => Some("::"),
                b"++" => Some("++"), b"--" => Some("--"), b"*=" => Some("*="), b"/=" => Some("/="),
                _ => None,
            }
        } else { None };
        if let Some(s) = two { out.push(Tk::Op(s)); i += 2; continue; }
        let one: &'static str = match c {
            b'+' => "+", b'-' => "-", b'/' => "/", b'%' => "%",
            b'<' => "<", b'>' => ">", b'=' => "=", b'(' => "(", b')' => ")",
            b'{' => "{", b'}' => "}", b';' => ";", b',' => ",", b'!' => "!",
            b'.' => ".", b'&' => "&", b'*' => "*", b':' => ":", b'?' => "?",
            b'[' => "[", b']' => "]",
            _ => return Err("cimo: unexpected char".to_string()),
        };
        out.push(Tk::Op(one));
        i += 1;
    }
    out.push(Tk::Eof);
    Ok(out)
}

// ---------------- parser ----------------

fn is_builtin_kw(w: &str) -> bool {
    matches!(w, "int"|"let"|"const"|"auto"|"var"|"float"|"double"|"bool"|"void"|"if"|"else"|"while"|"return"|"print"|"new"|"this"|"true"|"false"|"struct"|"class"|"template")
}

fn is_c_keyword(w: &str) -> bool {
    matches!(w, "int"|"let"|"const"|"auto"|"var"|"float"|"double"|"bool"|"void"|"if"|"else"|"while"|"for"|"return"|"print"|"new"|"this"|"true"|"false"|"struct"|"class"|"template"|"std"|"using"|"namespace"|"switch"|"case"|"default"|"break"|"continue"|"cout"|"printf"|"sizeof")
}

struct P { t: Vec<Tk>, i: usize, cur_fields: Vec<String>, cur_locals: Vec<String>, enums: Vec<(String, i64)> }

impl P {
    fn peek(&self) -> &Tk { self.t.get(self.i).unwrap_or(&Tk::Eof) }
    fn peek_n(&self, n: usize) -> &Tk { self.t.get(self.i + n).unwrap_or(&Tk::Eof) }
    fn bump(&mut self) -> Tk { let x = self.t.get(self.i).cloned().unwrap_or(Tk::Eof); self.i += 1; x }
    fn at_op(&self, s: &str) -> bool { matches!(self.peek(), Tk::Op(o) if *o == s) }
    fn at_kw(&self, s: &str) -> bool { matches!(self.peek(), Tk::Id(w) if w == s) }
    fn eat_op(&mut self, s: &str) -> Result<(), String> {
        if self.at_op(s) { self.i += 1; Ok(()) } else { Err("cimo: expected operator".to_string()) }
    }
    fn ident(&mut self) -> Result<String, String> {
        match self.bump() { Tk::Id(n) => Ok(n), _ => Err("cimo: expected ident".to_string()) }
    }

    fn ty(&mut self) -> Result<Ty, String> {
        match self.bump() {
            Tk::Id(w) if w == "int" || w == "i64" || w == "long" => Ok(Ty::I64),
            Tk::Id(w) if w == "float" || w == "double" => Ok(Ty::F64),
            Tk::Id(w) if w == "bool" => Ok(Ty::Bool),
            Tk::Id(w) if w == "String" || w == "string" => Ok(Ty::Str),
            Tk::Id(w) if w == "void" => Ok(Ty::Unit),
            Tk::Id(_) => Ok(Ty::I64), // unknown => i64 (template type param, aliases)
            _ => Err("cimo: expected type".to_string()),
        }
    }

    fn parse_func(&mut self) -> Result<Func, String> {
        let ret = self.ty()?;
        let name = self.ident()?;
        let params = self.parse_params()?;
        self.eat_op("{")?;
        let body = self.parse_block_body()?;
        Ok(Func { name, tparams: Vec::new(), params, ret, body, is_static: false, is_export: false, defaults: Vec::new() })
    }

    fn parse_template_func(&mut self) -> Result<Func, String> {
        let template_kw = match self.peek() { Tk::Id(w) => w.clone(), _ => String::new() };
        self.i += 1; // template
        // Full specialization: `template<> T name<int>(...) { ... }` — no template params; the
        // call name gets the explicit specialization args (e.g. `name<int>` -> `name__int`).
        let mut is_spec = false;
        if self.at_op("<") && matches!(self.peek_n(1), Tk::Op(">")) {
            self.i += 2;
            is_spec = true;
        }
        // Template parameter list: `typename T` / `class T` / `int N` / `size_t N` / bare `T`.
        let mut tparams = Vec::new();
        let mut tparam_is_value: Vec<bool> = Vec::new();
        if !is_spec {
            self.eat_op("<")?;
            while !self.at_op(">") {
                let is_ty = self.at_kw("typename") || self.at_kw("class");
                let is_val = self.at_kw("int") || self.at_kw("size_t") || self.at_kw("long") || self.at_kw("bool");
                if is_ty || is_val { self.i += 1; }
                tparams.push(self.ident()?);
                tparam_is_value.push(is_val);
                if self.at_op(",") { self.i += 1; } else { break; }
            }
            self.eat_op(">")?;
        }
        let ret = self.ty()?;
        let mut name = self.ident()?;
        // Explicit specialization argument list after the name: `name<int>` (full) or
        // `name<T, int>` / `name<T*, int>` (partial).
        let mut spec_args: Vec<String> = Vec::new();
        if self.at_op("<") {
            self.i += 1;
            while !self.at_op(">") && !matches!(self.peek(), Tk::Eof) {
                let mut arg = self.ident()?;
                // pointer/reference suffix: `T*` / `T&` -> pattern wildcard placeholder
                if self.at_op("*") || self.at_op("&") { self.i += 1; arg.push('*'); }
                // Value-parameter declaration `int N` / `typename U` / `size_t N` — only when a
                // placeholder identifier follows. A bare `int` right before `>` or `,` is a
                // concrete type argument.
                let is_decl_head = is_builtin_kw(&arg) || matches!(arg.as_str(), "typename" | "class" | "size_t");
                if is_decl_head && matches!(self.peek(), Tk::Id(_)) {
                    arg = self.ident()?;
                    if self.at_op("*") || self.at_op("&") { self.i += 1; arg.push('*'); }
                }
                spec_args.push(arg);
                if self.at_op(",") { self.i += 1; } else { break; }
            }
            self.eat_op(">")?;
        }
        let params = self.parse_params()?;
        self.eat_op("{")?;
        let body = self.parse_block_body()?;
        if !spec_args.is_empty() && is_spec {
            // Full specialization: register under `name__<args>`.
            name = alloc::format!("{}__{}", name, spec_args.join("_"));
            return Ok(Func { name, tparams: Vec::new(), params, ret, body, is_static: false, is_export: false, defaults: Vec::new() });
        }
        if !spec_args.is_empty() && !is_spec {
            // Partial specialization: pattern = spec_args with template-parameter placeholders as
            // markers, concrete type arguments as literals. It is stored under the mangled
            // partial name `name__partial__<sig>`; demos-core picks the most specialized match.
            let mut pattern: Vec<String> = Vec::new();
            for a in &spec_args {
                let stem = a.trim_end_matches('*');
                let is_placeholder = tparams.iter().any(|tp| tp == stem);
                if is_placeholder && a.ends_with('*') {
                    pattern.push(String::from("*ptr"));
                } else if is_placeholder {
                    pattern.push(String::from("*"));
                } else {
                    // Normalize concrete type tokens to the names used by call-site type args.
                    let norm = match a.as_str() {
                        "int" | "long" | "i64" => "i64",
                        "string" | "String" | "str" => "str",
                        "double" | "float" | "f64" => "f64",
                        "bool" => "bool",
                        other => other,
                    };
                    pattern.push(String::from(norm));
                }
            }
            let pname = alloc::format!("{}__partial__{}", name, pattern.join("_"));
            let mut f = Func { name: pname, tparams, params, ret, body, is_static: false, is_export: false, defaults: Vec::new() };
            // Remember the original base/pattern in `defaults`? Keep in name; demos-core parses.
            let _ = &mut f;
            return Ok(f);
        }
        Ok(Func { name, tparams, params, ret, body, is_static: false, is_export: false, defaults: Vec::new() })
    }

    fn parse_params(&mut self) -> Result<Vec<(String, Ty)>, String> {
        self.eat_op("(")?;
        let mut ps = Vec::new();
        if self.at_op(")") { self.i += 1; return Ok(ps); }
        loop {
            // Annotation keywords in C++ parameter list (`const`, `struct`, `class`) are skipped.
            while self.at_kw("const") || self.at_kw("struct") || self.at_kw("class") { self.i += 1; }
            let t = self.ty()?;
            // C array parameter suffix: `int xs[]` (also `int xs[N]`) — a list reference.
            let mut t = t;
            if self.at_op("[") {
                self.i += 1;
                while !self.at_op("]") && !matches!(self.peek(), Tk::Eof) { self.i += 1; }
                if self.at_op("]") { self.i += 1; }
                t = Ty::Unit;
            }
            while self.at_op("*") || self.at_op("&") { self.i += 1; }
            let n = self.ident()?;
            ps.push((n, t));
            if self.at_op(",") { self.i += 1; } else { break; }
        }
        self.eat_op(")")?;
        Ok(ps)
    }

    fn parse_struct(&mut self) -> Result<StructDecl, String> {
        self.i += 1; // struct/class
        let base_name = self.ident()?;
        let mut name = base_name.clone();
        // generic `class Box<T>` -> tparams; specialization `Box<int>` -> name Box<int>.
        let mut tparams = Vec::new();
        if self.at_op("<") {
            self.i += 1;
            while !self.at_op(">") {
                let mut a = self.ident()?;
                if self.at_op("*") || self.at_op("&") { self.i += 1; a.push('*'); }
                tparams.push(a);
                if self.at_op(",") { self.i += 1; } else { break; }
            }
            self.eat_op(">")?;
            // A specialization pattern `<int>` / `<T*>` / `<T, int>` (as opposed to a generic
            // class declaration `Box<T>`). A single bare placeholder (`<T>`) is generic.
            let is_specialization = !(tparams.len() == 1 && !tparams[0].ends_with('*') && !matches!(tparams[0].as_str(), "int" | "i64" | "long" | "string" | "String" | "str" | "double" | "float" | "f64" | "bool")) || tparams.iter().any(|t| t.ends_with('*') || matches!(t.as_str(), "int" | "i64" | "long" | "string" | "String" | "str" | "double" | "float" | "f64" | "bool"));
            if is_specialization {
                // Build pattern key: concrete types normalized; type placeholders `*`; `T*` -> `*ptr`.
                let pats: Vec<String> = tparams.iter().map(|t| {
                    if t.ends_with('*') {
                        let stem = t.trim_end_matches('*');
                        if matches!(stem, "int" | "i64" | "long") { String::from("int*") }
                        else if matches!(stem, "string" | "String" | "str") { String::from("string*") }
                        else if matches!(stem, "double" | "float" | "f64") { String::from("double*") }
                        else { String::from("*ptr") }
                    } else {
                        match t.as_str() {
                            "long" | "i64" | "int" => String::from("int"),
                            "string" | "String" | "str" => String::from("string"),
                            "double" | "float" | "f64" => String::from("double"),
                            "bool" => String::from("bool"),
                            other => { let _ = other; String::from("*") }
                        }
                    }
                }).collect();
                name = alloc::format!("{}<{}>", name, pats.join(","));
            }
            tparams.clear(); // specialization: no template parameters remain
        }
        // C++ inheritance: `class B : public A { ... }` (access specifiers skipped).
        let mut base: Option<String> = None;
        let mut extra_bases: Vec<String> = Vec::new();
        if self.at_op(":") {
            self.i += 1;
            loop {
                while self.at_kw("public") || self.at_kw("protected") || self.at_kw("private") || self.at_kw("virtual") { self.i += 1; }
                if let Tk::Id(b) = self.peek().clone() {
                    self.i += 1;
                    if base.is_none() { base = Some(b); } else { extra_bases.push(b); }
                } else { break; }
                if self.at_op(",") { self.i += 1; continue; } else { break; }
            }
        }
        self.eat_op("{")?;
        let mut fields = Vec::new();
        let mut methods = Vec::new();
        // Pre-scan field names so method bodies can resolve implicit member access
        // (`x` inside a method means `this.x`, like C++). A field looks like `Type name ;`
        // at depth 0 of this class body.
        {
            let mut j = self.i;
            let mut depth = 0i32;
            while j < self.t.len() {
                match &self.t[j] {
                    Tk::Op("{") => depth += 1,
                    Tk::Op("}") => { if depth == 0 { break; } depth -= 1; }
                    Tk::Id(_) if depth == 0 => {
                        // Pattern: Id(Type) Id(name) ';'  -> field name
                        if let (Some(Tk::Id(fname)), Some(Tk::Op(";"))) = (self.t.get(j + 1), self.t.get(j + 2)) {
                            // ensure the token before j was a type (Id) and j is not preceded by '.'
                            let prev_ok = j == 0 || !matches!(self.t.get(j - 1), Some(Tk::Op(".")) | Some(Tk::Op("(")));
                            if prev_ok {
                                fields.push((fname.clone(), Ty::I64));
                            }
                        }
                    }
                    _ => {}
                }
                j += 1;
            }
        }
        let prev_fields = core::mem::replace(&mut self.cur_fields, fields.iter().map(|(n, _)| n.clone()).collect());
        while !self.at_op("}") {
            // A member is a method if it looks like `Type name(` (has a following '(' after name)
            // else `Type name;`  (field). Access modifiers `public:`/`private:` are skipped.
            if self.at_kw("public") || self.at_kw("private") || self.at_kw("protected") || self.at_kw("virtual") || self.at_kw("override") || self.at_kw("static") || self.at_kw("inline") {
                self.i += 1;
                if self.at_op(":") { self.i += 1; }
                continue;
            }
            if self.at_kw("virtual") || self.at_kw("override") || self.at_kw("inline") { self.i += 1; continue; }
            let save = self.i;
            // C++ constructor `P(int x) : x(x) {}` (name == class name, no return type).
            if matches!(self.peek(), Tk::Id(w) if w == base_name.as_str() || w == name.as_str()) && matches!(self.peek_n(1), Tk::Op("(")) {
                let _ = self.ident()?;
                let params = self.parse_params()?;
                // initializer list `: x(x), y(y)` or `: x(x) {}`
                let mut inits: Vec<(String, Expr)> = Vec::new();
                if self.at_op(":") {
                    self.i += 1;
                    let prev_loc = core::mem::replace(&mut self.cur_locals, params.iter().map(|(n, _)| n.clone()).collect());
                    loop {
                        let fld = self.ident()?;
                        self.eat_op("(")?;
                        let val = self.expr()?;
                        self.eat_op(")")?;
                        inits.push((fld, val));
                        if self.at_op(",") { self.i += 1; } else { break; }
                    }
                    self.cur_locals = prev_loc;
                }
                let body = if self.at_op("{") { self.i += 1; self.parse_block_body()? } else { self.eat_op(";")?; Vec::new() };
                let mut body2: Vec<Stmt> = inits.into_iter().map(|(f, v)| Stmt::FieldAssign(Expr::Var(String::from("this")), f, v)).collect();
                body2.extend(body);
                methods.push(Func { name: String::from("__ctor"), tparams: Vec::new(), params, ret: Ty::Unit, body: body2, is_static: false, is_export: false, defaults: Vec::new() });
                continue;
            }
            let mt = self.ty()?;
            // Pointer/reference member type suffix (`T* v;` / `T& v;`).
            while self.at_op("*") || self.at_op("&") { self.i += 1; }
            let mname = self.ident()?;
            if self.at_op("(") {
                let params = self.parse_params()?;
                while self.at_kw("override") || self.at_kw("virtual") || self.at_kw("const") || self.at_kw("final") || self.at_kw("noexcept") { self.i += 1; }
                let prev_loc = core::mem::replace(&mut self.cur_locals, params.iter().map(|(n, _)| n.clone()).collect());
                let body = if self.at_op("{") { self.i += 1; self.parse_block_body()? } else { self.eat_op(";")?; Vec::new() };
                self.cur_locals = prev_loc;
                methods.push(Func { name: mname, tparams: Vec::new(), params, ret: mt, body, is_static: false, is_export: false, defaults: Vec::new() });
            } else {
                self.eat_op(";")?;
                fields.push((mname, mt));
                let _ = save;
            }
        }
        self.eat_op("}")?;
        if self.at_op(";") { self.i += 1; }
        self.cur_fields = prev_fields;
        // de-duplicate fields (prescan may have added them before the real pass)
        let mut seen = alloc::collections::BTreeSet::new();
        fields.retain(|(n, _)| seen.insert(n.clone()));
        Ok(StructDecl { name, tparams, base, ifaces: extra_bases, fields, methods })
    }

    /// parse statements until the matching `}` (consumes it).
    fn parse_block_body(&mut self) -> Result<Vec<Stmt>, String> {
        let mut out = Vec::new();
        while !self.at_op("}") { out.push(self.parse_stmt()?); }
        self.eat_op("}")?;
        Ok(out)
    }

    /// Parse a simple statement (declaration or assignment) WITHOUT consuming a trailing ';'
    /// — used inside a C-style for header.
    fn parse_simple_nosemi(&mut self) -> Result<Stmt, String> {
        if self.at_kw("int") || self.at_kw("let") || self.at_kw("var") || self.at_kw("auto")
            || self.at_kw("bool") || self.at_kw("float") || self.at_kw("double") || self.at_kw("const") {
            self.i += 1;
            let name = self.ident()?;
            if self.at_op("=") {
                self.i += 1;
                let e = self.expr()?;
                return Ok(Stmt::Let(name, Some(Ty::I64), e));
            }
            return Ok(Stmt::Let(name, Some(Ty::I64), Expr::Int(0)));
        }
        // `i = e` / `i += e` / `i++` / `i--`
        let name = self.ident()?;
        if self.at_op("++") || self.at_op("--") {
            let op = if self.at_op("++") { BinOp::Add } else { BinOp::Sub };
            self.i += 1;
            let v = Expr::Var(name.clone()); return Ok(Stmt::Assign(name, Expr::Bin(op, alloc::boxed::Box::new(v), alloc::boxed::Box::new(Expr::Int(1)))));
        }
        let compound = if self.at_op("+=") { Some(BinOp::Add) } else if self.at_op("-=") { Some(BinOp::Sub) }
            else if self.at_op("*=") { Some(BinOp::Mul) } else { None };
        if self.at_op("=") || compound.is_some() {
            self.i += 1;
            let rhs = self.expr()?;
            let rhs = match compound {
                Some(op) => Expr::Bin(op, alloc::boxed::Box::new(Expr::Var(name.clone())), alloc::boxed::Box::new(rhs)),
                None => rhs,
            };
            return Ok(Stmt::Assign(name, rhs));
        }
        Ok(Stmt::ExprStmt(Expr::Var(name)))
    }

    fn parse_block_as_stmts(&mut self) -> Result<Vec<Stmt>, String> {
        if self.at_op("{") {
            self.i += 1;
            return self.parse_block_body();
        }
        // C allows a single unbraced statement as a control-flow body.
        Ok(alloc::vec![self.parse_stmt()?])
    }

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        if self.at_op(";") { self.i += 1; return Ok(Stmt::ExprStmt(Expr::Int(0))); }
        // User-type pointer/reference declaration `A *p = new B();` / `A &r = x;`.
        if matches!(self.peek(), Tk::Id(w) if !is_c_keyword(w)) {
            let after_ptr = matches!(self.peek_n(1), Tk::Op("*") | Tk::Op("&"));
            let name_after = (after_ptr && matches!(self.peek_n(2), Tk::Id(_)))
                || (matches!(self.peek_n(1), Tk::Id(_)) && matches!(self.peek_n(2), Tk::Op("=") | Tk::Op(";")));
            if name_after {
                let _ty = self.ident()?;
                while self.at_op("*") || self.at_op("&") { self.i += 1; }
                let n = self.ident()?;
                let e = if self.at_op("=") { self.i += 1; self.expr()? } else { Expr::Int(0) };
                self.eat_op(";")?;
                return Ok(Stmt::Let(n, None, e));
            }
        }
        if self.at_kw("int") || self.at_kw("let") || self.at_kw("const") || self.at_kw("auto")
            || self.at_kw("var") || self.at_kw("float") || self.at_kw("double") || self.at_kw("bool")
            || self.at_kw("String") || self.at_kw("string") || self.at_kw("char") || self.at_kw("void") {
            let kw = match self.peek() { Tk::Id(k) => k.clone(), _ => String::new() };
            self.i += 1;
            while self.at_op("*") || self.at_op("&") { self.i += 1; }
            // `int[] a` — array type suffix before the name.
            let mut arr_type = false;
            while self.at_op("[") {
                self.i += 1;
                while !self.at_op("]") && !matches!(self.peek(), Tk::Eof) { self.i += 1; }
                if self.at_op("]") { self.i += 1; }
                arr_type = true;
            }
            let name = self.ident()?;
            if arr_type {
                let e = if self.at_op("=") { self.i += 1; let e = self.expr()?; self.eat_op(";")?; e }
                        else { self.eat_op(";")?; Expr::List(Vec::new()) };
                return Ok(Stmt::Let(name, Some(Ty::Unit), e));
            }
            // Array declaration: `int a[N];` or `int a[N] = [..];`
            if self.at_op("[") {
                self.i += 1;
                // skip the size expression up to `]`
                while !self.at_op("]") && !matches!(self.peek(), Tk::Eof) { self.i += 1; }
                self.eat_op("]")?;
                let e = if self.at_op("=") {
                    self.i += 1;
                    let e = self.expr()?;
                    self.eat_op(";")?;
                    e
                } else {
                    self.eat_op(";")?;
                    Expr::List(Vec::new())
                };
                return Ok(Stmt::Let(name, None, e));
            }
            self.eat_op("=")?;
            let e = self.expr()?;
            self.eat_op(";")?;
            let dt = match kw.as_str() {
                "int" | "bool" => Some(Ty::I32),
                "double" | "float" => Some(Ty::F64),
                "String" | "string" => Some(Ty::Str),
                _ => None,
            };
            return Ok(Stmt::Let(name, dt, e));
        }
        // Template-class declaration `Box<int> b(42);` / `Box<int> b;` — type args erased.
        if matches!(self.peek(), Tk::Id(w) if w != "std" && w != "vector") && matches!(self.peek_n(1), Tk::Op("<")) {
            let save = self.i;
            let base_tname = self.ident()?;
            let mut targs: Vec<String> = Vec::new();
            let mut depth = 0i32;
            while !matches!(self.peek(), Tk::Eof) {
                if self.at_op("<") { depth += 1; if depth == 1 { self.i += 1; continue; } }
                else if self.at_op(">") { depth -= 1; if depth == 0 { self.i += 1; break; } }
                else if depth == 1 {
                    if let Tk::Id(t) = self.peek().clone() {
                        let mut t = t;
                        if matches!(self.peek_n(1), Tk::Op("*") | Tk::Op("&")) {
                            // pointer type argument `Box<int*>`
                            self.i += 1;
                            t.push('*');
                        }
                        targs.push(t);
                    }
                }
                self.i += 1;
            }
            let tname = if targs.is_empty() { base_tname } else { alloc::format!("{}<{}>", base_tname, targs.join(",")) };
            if matches!(self.peek(), Tk::Id(_)) {
                let vname = self.ident()?;
                let args = if self.at_op("(") {
                    self.i += 1;
                    let mut a = Vec::new();
                    if !self.at_op(")") { loop { a.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } } }
                    self.eat_op(")")?;
                    a
                } else {
                    if self.at_op(";") { self.i += 1; return Ok(Stmt::Let(vname, None, Expr::Call(alloc::format!("__new_{}", tname), Vec::new()))); }
                    Vec::new()
                };
                self.eat_op(";")?;
                return Ok(Stmt::Let(vname, None, Expr::Call(alloc::format!("__new_{}", tname), args)));
            }
            self.i = save;
        }
        // `vector<T> name;` / `vector<T> name = ...` / `std::vector<T> name` — a growable list.
        // (`std::` is tokenized as `std :: vector`.)
        {
            let is_vec = self.at_kw("vector")
                || (self.at_kw("std") && matches!(self.peek_n(1), Tk::Op("::"))
                    && matches!(self.peek_n(2), Tk::Id(w) if w == "vector"));
            if is_vec {
                // advance past `vector`
                while !self.at_kw("vector") && !matches!(self.peek(), Tk::Eof) { self.i += 1; }
                self.i += 1; // vector
                if self.at_op("<") {
                    let mut depth = 0i32;
                    while !matches!(self.peek(), Tk::Eof) {
                        if self.at_op("<") { depth += 1; }
                        else if self.at_op(">") { depth -= 1; if depth == 0 { self.i += 1; break; } }
                        self.i += 1;
                    }
                }
                let name = self.ident()?;
                let e = if self.at_op("=") {
                    self.i += 1;
                    let e = self.expr()?;
                    e
                } else {
                    Expr::List(Vec::new())
                };
                self.eat_op(";")?;
                return Ok(Stmt::Let(name, None, e));
            }
        }
        // `std::pair<A,B> p(a, b);` -> record with `first`/`second` fields (order preserved).
        if self.at_kw("std") && matches!(self.peek_n(1), Tk::Op("::"))
            && matches!(self.peek_n(2), Tk::Id(w) if w == "pair") {
            self.i += 3;
            if self.at_op("<") {
                let mut depth = 0i32;
                while !matches!(self.peek(), Tk::Eof) {
                    if self.at_op("<") { depth += 1; } else if self.at_op(">") { depth -= 1; if depth == 0 { self.i += 1; break; } }
                    self.i += 1;
                }
            }
            let name = self.ident()?;
            let mut args = Vec::new();
            if self.at_op("(") {
                self.i += 1;
                while !self.at_op(")") && !matches!(self.peek(), Tk::Eof) {
                    args.push(self.expr()?);
                    if self.at_op(",") { self.i += 1; } else { break; }
                }
                self.eat_op(")")?;
            } else if self.at_op("=") {
                self.i += 1;
                let _ = self.expr()?;
            }
            self.eat_op(";")?;
            let a = args.first().cloned().unwrap_or(Expr::Int(0));
            let b2 = args.get(1).cloned().unwrap_or(Expr::Int(0));
            let rec = Expr::Record(alloc::vec![(String::from("first"), a), (String::from("second"), b2)]);
            return Ok(Stmt::Let(name, None, rec));
        }
        // `std::map<K,V> m;` / `std::set<T> s;` -> dict / list (set semantics via append+contains).
        if self.at_kw("std") && matches!(self.peek_n(1), Tk::Op("::"))
            && matches!(self.peek_n(2), Tk::Id(w) if w == "map" || w == "set" || w == "unordered_map" || w == "unordered_set") {
            let kind = match self.peek_n(2) { Tk::Id(k) => k.clone(), _ => String::new() };
            self.i += 3;
            if self.at_op("<") {
                let mut depth = 0i32;
                while !matches!(self.peek(), Tk::Eof) {
                    if self.at_op("<") { depth += 1; } else if self.at_op(">") { depth -= 1; if depth == 0 { self.i += 1; break; } }
                    self.i += 1;
                }
            }
            let name = self.ident()?;
            let e = if self.at_op("=") { self.i += 1; self.expr()? } else {
                if kind.contains("map") { Expr::Call(String::from("__new_Map"), Vec::new()) } else { Expr::List(Vec::new()) }
            };
            self.eat_op(";")?;
            return Ok(Stmt::Let(name, None, e));
        }
        // `std::string s = "hi";`
        if self.at_kw("std") && matches!(self.peek_n(1), Tk::Op("::")) && matches!(self.peek_n(2), Tk::Id(w) if w == "string" || w == "cout") {
            if matches!(self.peek_n(2), Tk::Id(w) if w == "string") {
                self.i += 3;
                let name = self.ident()?;
                let e = if self.at_op("=") { self.i += 1; self.expr()? } else { Expr::Str(String::new()) };
                self.eat_op(";")?;
                return Ok(Stmt::Let(name, Some(Ty::Str), e));
            }
        }
        // `struct P p;` / `class P p;` — optional struct/class keyword, then `Type name`.
        if self.at_kw("struct") || self.at_kw("class") {
            self.i += 1;
            let ty = self.ident()?;
            let varname = self.ident()?;
            let e = if self.at_op("=") { self.i += 1; self.expr()? }
                    else { Expr::Call(alloc::format!("__new_{}", ty), Vec::new()) };
            self.eat_op(";")?;
            return Ok(Stmt::Let(varname, None, e));
        }
        // C++ declaration with a user-defined / class type: `Box b = expr;` or `Box b;`  (Id Id)
        if let (Tk::Id(tyname), Tk::Id(varname)) = (self.peek().clone(), self.peek_n(1).clone()) {
            if !is_builtin_kw(&tyname) {
                if matches!(self.peek_n(2), Tk::Op("=")) {
                    self.i += 3;
                    let e = self.expr()?;
                    self.eat_op(";")?;
                    return Ok(Stmt::Let(varname, None, e));
                }
                if matches!(self.peek_n(2), Tk::Op(";")) {
                    let ty = tyname.clone();
                    self.i += 3; // Type name ;
                    return Ok(Stmt::Let(varname, None, Expr::Call(alloc::format!("__new_{}", ty), Vec::new())));
                }
                // C++ direct-init `P p(21);` -> `__new_P(21)`.
                if matches!(self.peek_n(2), Tk::Op("(")) {
                    let ty = tyname.clone();
                    self.i += 3; // Type name (
                    let mut args = Vec::new();
                    if !self.at_op(")") {
                        loop { args.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } }
                    }
                    self.eat_op(")")?;
                    self.eat_op(";")?;
                    return Ok(Stmt::Let(varname, None, Expr::Call(alloc::format!("__new_{}", ty), args)));
                }
            }
        }
        // C++ `switch (x) { case v: stmts; break; default: stmts }` -> if/else chain.
        if self.at_kw("switch") {
            self.i += 1;
            self.eat_op("(")?;
            let scrut = self.expr()?;
            self.eat_op(")")?;
            self.eat_op("{")?;
            let mut arms: Vec<(Option<Expr>, Vec<Stmt>)> = Vec::new();
            while !self.at_op("}") && !matches!(self.peek(), Tk::Eof) {
                let pat = if self.at_kw("case") {
                    self.i += 1;
                    let e = self.expr()?;
                    self.eat_op(":")?;
                    Some(e)
                } else if self.at_kw("default") {
                    self.i += 1;
                    self.eat_op(":")?;
                    None
                } else { break };
                let mut body: Vec<Stmt> = Vec::new();
                while !self.at_op("}") && !self.at_kw("case") && !self.at_kw("default") && !matches!(self.peek(), Tk::Eof) {
                    let st = self.parse_stmt()?;
                    if matches!(st, Stmt::Break) { break; }
                    body.push(st);
                }
                arms.push((pat, body));
            }
            self.eat_op("}")?;
            let mut else_branch: Vec<Stmt> = Vec::new();
            for (pat, body) in arms.into_iter().rev() {
                match pat {
                    None => else_branch = body,
                    Some(p) => {
                        let cond = Expr::Bin(BinOp::Eq, alloc::boxed::Box::new(scrut.clone()), alloc::boxed::Box::new(p));
                        else_branch = alloc::vec![Stmt::If(cond, body, else_branch)];
                    }
                }
            }
            return Ok(Stmt::Block(else_branch));
        }
        if self.at_kw("break") { self.i += 1; self.eat_op(";")?; return Ok(Stmt::Break); }
        if self.at_kw("continue") { self.i += 1; self.eat_op(";")?; return Ok(Stmt::Continue); }
        if self.at_kw("if") {
            self.i += 1;
            self.eat_op("(")?;
            let c = self.expr()?;
            self.eat_op(")")?;
            let then = self.parse_block_as_stmts()?;
            let els = if self.at_kw("else") { self.i += 1; if self.at_kw("if") { alloc::vec![self.parse_stmt()?] } else { self.parse_block_as_stmts()? } } else { Vec::new() };
            return Ok(Stmt::If(c, then, els));
        }
        if self.at_kw("for") {
            // Detect C-style `for (init; cond; post)` (has a top-level ';' in the header).
            let has_semi = {
                let mut j = self.i + 1;
                let mut depth = 0i32;
                let mut found = false;
                while j < self.t.len() {
                    match &self.t[j] {
                        Tk::Op("(") => depth += 1,
                        Tk::Op(")") => { if depth == 0 { break; } depth -= 1; }
                        Tk::Op(";") if depth == 1 => { found = true; break; }
                        Tk::Op("{") if depth == 0 => break,
                        _ => {}
                    }
                    j += 1;
                }
                found
            };
            if has_semi {
                self.i += 1; // for
                self.eat_op("(")?;
                // init: `int i = 0` / `i = 0` / empty
                let init = if self.at_op(";") {
                    self.i += 1;
                    Stmt::ExprStmt(Expr::Int(0))
                } else {
                    // reuse declaration/assignment parsing up to ';'
                    let st = self.parse_simple_nosemi()?;
                    self.eat_op(";")?;
                    st
                };
                let cond = if self.at_op(";") { Expr::Bool(true) } else { self.expr()? };
                self.eat_op(";")?;
                let post = if self.at_op(")") { None } else { Some(self.parse_simple_nosemi()?) };
                self.eat_op(")")?;
                let mut body = self.parse_block_as_stmts()?;
                if let Some(p) = post { demos_core::inject_post_into_continue(&mut body, &p); body.push(p); }
                return Ok(Stmt::Block(alloc::vec![init, Stmt::While(cond, body)]));
            }
            // `for (T x : coll) body` — range-based for (C++11).
            self.i += 1;
            self.eat_op("(")?;
            // optional type: if two Ids in a row, first is the type.
            let mut var = String::new();
            if matches!(self.peek(), Tk::Id(_)) && (matches!(self.peek_n(1), Tk::Id(_)) || matches!(self.peek_n(1), Tk::Op("&")) || matches!(self.peek_n(1), Tk::Op("*"))) {
                self.i += 1; // type
                while self.at_op("&") || self.at_op("*") { self.i += 1; }
                var = self.ident()?;
            } else {
                var = self.ident()?;
            }
            self.eat_op(":")?;
            let coll = self.expr()?;
            self.eat_op(")")?;
            let body = self.parse_block_as_stmts()?;
            return Ok(Stmt::ForEach(var, coll, body));
        }
        if self.at_kw("while") {
            self.i += 1;
            self.eat_op("(")?;
            let c = self.expr()?;
            self.eat_op(")")?;
            let body = self.parse_block_as_stmts()?;
            return Ok(Stmt::While(c, body));
        }
        if self.at_kw("return") {
            self.i += 1;
            let e = if self.at_op(";") { Expr::Int(0) } else { self.expr()? };
            self.eat_op(";")?;
            return Ok(Stmt::Return(e));
        }
        // `printf("fmt", args...)` — print the format with `%d`/`%s` filled from args (a simple
        // C-style printf: each `%d` / `%s` / `%%` consumes one argument).
        if self.at_kw("printf") {
            self.i += 1;
            self.eat_op("(")?;
            let mut args = Vec::new();
            if !self.at_op(")") {
                loop { args.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } }
            }
            self.eat_op(")")?;
            self.eat_op(";")?;
            if args.is_empty() { return Ok(Stmt::ExprStmt(Expr::Call(String::from("print"), Vec::new()))); }
            let fmt = args.remove(0);
            let mut parts: Vec<Expr> = Vec::new();
            if let Expr::Str(s) = &fmt {
                let mut lit = String::new();
                let mut ai = 0usize;
                let ch: Vec<char> = s.chars().collect();
                let mut k = 0usize;
                while k < ch.len() {
                    if ch[k] == '%' && k + 1 < ch.len() {
                        let spec = ch[k + 1];
                        if spec == '%' { lit.push('%'); k += 2; continue; }
                        if spec == 'd' || spec == 's' || spec == 'i' || spec == 'u' || spec == 'x' {
                            if !lit.is_empty() { parts.push(Expr::Str(core::mem::take(&mut lit))); }
                            if ai < args.len() { parts.push(args[ai].clone()); ai += 1; }
                            k += 2; continue;
                        }
                    }
                    lit.push(ch[k]); k += 1;
                }
                if !lit.is_empty() { parts.push(Expr::Str(lit)); }
            } else {
                parts.push(fmt);
            }
            let call = if parts.is_empty() {
                Expr::Call(String::from("print"), Vec::new())
            } else if parts.len() == 1 {
                let p0 = parts.remove(0);
                if matches!(p0, Expr::Str(ref s) if s.ends_with('\n')) {
                    // print adds its own newline; strip the format's trailing newline.
                    if let Expr::Str(mut s) = p0 { if s.ends_with('\n') { s.pop(); } Expr::Call(String::from("print"), alloc::vec![Expr::Str(s)]) }
                    else { unreachable!() }
                } else { Expr::Call(String::from("print"), alloc::vec![p0]) }
            } else {
                // Coerce each non-string part to a string via `str(x)` so concatenation is a real
                // string concatenation (`Str + Str`), not dynamic `ValToStr`.
                let parts: Vec<Expr> = parts.into_iter().map(|x| match x {
                    Expr::Str(_) => x,
                    other => Expr::Call(String::from("str"), alloc::vec![other]),
                }).collect();
                let mut acc = parts[0].clone();
                for x in parts.into_iter().skip(1) { acc = Expr::Bin(BinOp::Add, alloc::boxed::Box::new(acc), alloc::boxed::Box::new(x)); }
                Expr::Call(String::from("print"), alloc::vec![acc])
            };
            return Ok(Stmt::ExprStmt(call));
        }
        // `std::cout << a << "x" << std::endl;` (or bare `cout`/`endl` after `using namespace std;`).
        let is_cout = (self.at_kw("std") && matches!(self.peek_n(1), Tk::Op("::")) && matches!(self.peek_n(2), Tk::Id(w) if w == "cout"))
            || (self.at_kw("cout") && matches!(self.peek_n(1), Tk::Op("<<")));
        if is_cout {
            if self.at_kw("std") { self.i += 3; } else { self.i += 1; }
            let mut acc: Option<Expr> = None;
            loop {
                self.eat_op("<<")?;
                let is_endl = (self.at_kw("std") && matches!(self.peek_n(1), Tk::Op("::")) && matches!(self.peek_n(2), Tk::Id(w) if w == "endl"))
                    || self.at_kw("endl");
                if is_endl {
                    if self.at_kw("std") { self.i += 3; } else { self.i += 1; }
                    break;
                }
                if self.at_op(";") { break; }
                let x = self.expr()?;
                acc = Some(match acc {
                    None => x,
                    Some(p) => Expr::Bin(BinOp::Add, alloc::boxed::Box::new(p), alloc::boxed::Box::new(x)),
                });
                if self.at_op(";") { break; }
            }
            self.eat_op(";")?;
            let call = match acc { Some(a) => Expr::Call(String::from("print"), alloc::vec![a]), None => Expr::Call(String::from("print"), Vec::new()) };
            return Ok(Stmt::ExprStmt(call));
        }
        // assignment / field / index / expr  (`=`, `+=`, `-=`)
        let e = self.expr()?;
        let compound = if self.at_op("+=") { Some(BinOp::Add) } else if self.at_op("-=") { Some(BinOp::Sub) }
            else if self.at_op("*=") { Some(BinOp::Mul) } else if self.at_op("/=") { Some(BinOp::Div) } else { None };
        if self.at_op("=") || compound.is_some() {
            self.i += 1;
            let rhs = self.expr()?;
            let rhs = match compound {
                Some(op) => Expr::Bin(op, alloc::boxed::Box::new(e.clone()), alloc::boxed::Box::new(rhs)),
                None => rhs,
            };
            self.eat_op(";")?;
            return Ok(match e {
                Expr::Var(n) => Stmt::Assign(n, rhs),
                Expr::Field(base, f) => Stmt::FieldAssign(*base, f, rhs),
                Expr::Index(a, i) => Stmt::IndexAssign(*a, *i, rhs),
                _ => return Err("cimo: bad assignment target".to_string()),
            });
        }
        self.eat_op(";")?;
        Ok(Stmt::ExprStmt(e))
    }

    // expression precedence (comparison < add < mul < unary < postfix < primary)
    fn expr(&mut self) -> Result<Expr, String> {
        let cond = self.expr_cmp()?;
        if self.at_op("?") {
            self.i += 1;
            let a = self.expr()?;
            self.eat_op(":")?;
            let b = self.expr()?;
            return Ok(Expr::Call(alloc::string::String::from("__ternary"), alloc::vec![cond, a, b]));
        }
        Ok(cond)
    }
    fn expr_cmp(&mut self) -> Result<Expr, String> {
        let mut l = self.add()?;
        loop {
            let op = if self.at_op("==") { BinOp::Eq } else if self.at_op("!=") { BinOp::Ne }
                else if self.at_op("<=") { BinOp::Le } else if self.at_op(">=") { BinOp::Ge }
                else if self.at_op("<") { BinOp::Lt } else if self.at_op(">") { BinOp::Gt }
                else if self.at_op("&&") { BinOp::And } else if self.at_op("||") { BinOp::Or }
                else { break };
            self.i += 1;
            let r = self.add()?;
            l = Expr::Bin(op, alloc::boxed::Box::new(l), alloc::boxed::Box::new(r));
        }
        Ok(l)
    }
    fn add(&mut self) -> Result<Expr, String> {
        let mut l = self.mul()?;
        loop {
            let op = if self.at_op("+") { BinOp::Add } else if self.at_op("-") { BinOp::Sub } else { break };
            self.i += 1;
            let r = self.mul()?;
            l = Expr::Bin(op, alloc::boxed::Box::new(l), alloc::boxed::Box::new(r));
        }
        Ok(l)
    }
    fn mul(&mut self) -> Result<Expr, String> {
        let mut l = self.unary()?;
        loop {
            let op = if self.at_op("*") { BinOp::Mul } else if self.at_op("/") { BinOp::Div }
                else if self.at_op("%") { BinOp::Mod } else { break };
            self.i += 1;
            let r = self.unary()?;
            l = Expr::Bin(op, alloc::boxed::Box::new(l), alloc::boxed::Box::new(r));
        }
        Ok(l)
    }
    fn unary(&mut self) -> Result<Expr, String> {
        if self.at_op("-") { self.i += 1; return Ok(Expr::Neg(alloc::boxed::Box::new(self.unary()?))); }
        if self.at_op("!") { self.i += 1; return Ok(Expr::Not(alloc::boxed::Box::new(self.unary()?))); }
        if self.at_op("*") { self.i += 1; let inner = self.unary()?; return Ok(Expr::Call(String::from("__deref"), alloc::vec![inner])); }
        if self.at_op("&") { self.i += 1; let inner = self.unary()?; return Ok(Expr::Call(String::from("__addr_of"), alloc::vec![inner])); } // address-of marker for template deduction
        self.postfix()
    }
    fn postfix(&mut self) -> Result<Expr, String> {
        let mut e = self.primary()?;
        loop {
            if self.at_op(".") || self.at_op("->") {
                self.i += 1;
                let f = self.ident()?;
                if self.at_op("(") {
                    // method call `recv.m(args)` -> Call("m", [recv, args...])
                    self.i += 1;
                    let mut args = alloc::vec![e];
                    if !self.at_op(")") {
                        loop { args.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } }
                    }
                    self.eat_op(")")?;
                    e = Expr::Call(f, args);
                } else {
                    e = Expr::Field(alloc::boxed::Box::new(e), f);
                }
            } else if self.at_op("[") {
                self.i += 1;
                let idx = self.expr()?;
                self.eat_op("]")?;
                e = Expr::Index(alloc::boxed::Box::new(e), alloc::boxed::Box::new(idx));
            } else { break; }
        }
        Ok(e)
    }
    fn primary(&mut self) -> Result<Expr, String> {
        match self.bump() {
            Tk::Num(n) => Ok(Expr::Int(n)),
            Tk::Str(st) => if let Some(f) = st.strip_prefix("#f") { Ok(Expr::Float(f.parse::<f64>().map_err(|_| "float")?)) }
                else if let Some(rest) = st.strip_prefix("#c") {
                    let code: i64 = rest.split_once('\u{1}').map(|(c, _)| c).unwrap_or(rest).parse().unwrap_or(0);
                    Ok(Expr::Int(code))
                } else { Ok(Expr::Str(st)) },
            Tk::Id(w) if w == "true" => Ok(Expr::Bool(true)),
            Tk::Id(w) if w == "false" => Ok(Expr::Bool(false)),
            Tk::Id(w) if w == "nullptr" || w == "NULL" => Ok(Expr::Int(0)),
            Tk::Id(w) if w == "this" => { self.finish_call(String::from("this")) }
            Tk::Id(w) if w == "new" => {
                // `new Type` / `new Type(args)` -> a record of that type. Template class
                // `new Box<int>(args)` keeps its type arguments so monomorphization can pick the
                // right specialization.
                let mut tyname = self.ident()?;
                if self.at_op("<") {
                    let mut targs: Vec<String> = Vec::new();
                    self.i += 1;
                    let mut ok = true;
                    while !self.at_op(">") && !matches!(self.peek(), Tk::Eof) {
                        if let Tk::Id(t) = self.peek().clone() {
                            self.i += 1;
                            let mut t = t;
                            if self.at_op("*") || self.at_op("&") { self.i += 1; t.push('*'); }
                            targs.push(t);
                        } else { ok = false; break; }
                        if self.at_op(",") { self.i += 1; } else { break; }
                    }
                    if ok && self.at_op(">") {
                        self.i += 1;
                        tyname = alloc::format!("{}<{}>", tyname, targs.join(","));
                    }
                }
                let mut args = Vec::new();
                if self.at_op("(") {
                    self.i += 1;
                    if !self.at_op(")") { loop { args.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } } }
                    self.eat_op(")")?;
                }
                Ok(Expr::Call(alloc::format!("__new_{}", tyname), args))
            }
            Tk::Id(name) => {
                // `ns::name` — qualified call: resolve by the unqualified name (namespaces are inlined).
                if self.at_op("::") && matches!(self.peek_n(1), Tk::Id(_)) {
                    let mut n2 = name.clone();
                    while self.at_op("::") && matches!(self.peek_n(1), Tk::Id(_)) {
                        self.i += 1;
                        n2 = self.ident()?;
                    }
                    if n2 == "npos" { return Ok(Expr::Int(-1)); }
                    // `std::to_string(x)` / `to_string(x)` -> str(x)
                    if n2 == "to_string" { return self.finish_call(String::from("to_string")); }
                    // `std::greater<int>()` / `std::less<int>()`: template args then call.
                    if self.at_op("<") {
                        let mut depth = 0i32;
                        while !matches!(self.peek(), Tk::Eof) {
                            if self.at_op("<") { depth += 1; }
                            else if self.at_op(">") { depth -= 1; if depth == 0 { self.i += 1; break; } }
                            self.i += 1;
                        }
                        let mut full = n2.clone();
                        // Keep the template name for comparator detection (`greater<int>`).
                        if matches!(n2.as_str(), "greater" | "less") { full = alloc::format!("{}<>", n2); }
                        // Any template args consumed; call or bare value.
                        return self.finish_call(full);
                    }
                    return self.finish_call(n2);
                }
                // Enum constant: a bare identifier declared by an earlier `enum` becomes its value.
                if let Some((_, v)) = self.enums.iter().find(|(n, _)| *n == name) {
                    return Ok(Expr::Int(*v));
                }
                if self.at_op("<") {
                    // template call `f<T>(...)`: consume `<...>` into the name `f<T>`.
                    let save = self.i;
                    self.i += 1;
                    let mut args = Vec::new();
                    let mut ok = true;
                    while !self.at_op(">") {
                        match self.bump() { Tk::Id(t) => { let mut t = t; if self.at_op("*") || self.at_op("&") { self.i += 1; t.push('*'); } args.push(t) }, _ => { ok = false; break; } }
                        if self.at_op(",") { self.i += 1; } else { break; }
                    }
                    if ok && self.at_op(">") {
                        self.i += 1;
                        let mut callee = name;
                        callee.push('<');
                        callee.push_str(&args.join(","));
                        callee.push('>');
                        return self.finish_call(callee);
                    }
                    self.i = save; // not a template call; rewind
                }
                // Implicit member access: a bare field name inside a method means `this.field`
                // (C++ semantics), unless it is immediately called (`f(...)`) or templated.
                if self.cur_fields.iter().any(|f| f == &name)
                    && !self.cur_locals.iter().any(|l| l == &name)
                    && !matches!(self.peek(), Tk::Op("(") | Tk::Op("<"))
                {
                    return Ok(Expr::Field(alloc::boxed::Box::new(Expr::Var(alloc::string::String::from("this"))), name));
                }
                self.finish_call(name)
            }
            Tk::Op("[") => {
                // C++ lambda `[](int x) { return x * 2; }` (capture list skipped): only when the
                // matching `]` is followed by `(` or `{`; otherwise a brace-less array literal.
                let is_lambda = {
                    let mut j = self.i;
                    let mut d = 1i32;
                    while j < self.t.len() {
                        match &self.t[j] {
                            Tk::Op("[") => d += 1,
                            Tk::Op("]") => { d -= 1; if d == 0 { j += 1; break; } }
                            _ => {}
                        }
                        j += 1;
                    }
                    matches!(self.t.get(j), Some(Tk::Op("(")) | Some(Tk::Op("{")))
                };
                if is_lambda && self.at_op("]") {
                    self.i += 1;
                    let mut params: Vec<String> = Vec::new();
                    if self.at_op("(") {
                        self.i += 1;
                        while !self.at_op(")") && !matches!(self.peek(), Tk::Eof) {
                            // optional `Type name`
                            if matches!(self.peek(), Tk::Id(_)) && matches!(self.peek_n(1), Tk::Id(_)) { self.i += 1; }
                            params.push(self.ident()?);
                            if self.at_op(",") { self.i += 1; } else { break; }
                        }
                        self.eat_op(")")?;
                    }
                    self.eat_op("{")?;
                    let prev = core::mem::replace(&mut self.cur_fields, Vec::new());
                    let body = self.parse_block_body()?;
                    self.cur_fields = prev;
                    return Ok(Expr::Lambda(params, body));
                }
                // Brace-less array literal `[10, 20, 30]`.
                let mut xs = Vec::new();
                while !self.at_op("]") && !matches!(self.peek(), Tk::Eof) {
                    xs.push(self.expr()?);
                    if self.at_op(",") { self.i += 1; } else { break; }
                }
                self.eat_op("]")?;
                return Ok(Expr::List(xs));
            }
            Tk::Op("(") => { let e = self.expr()?; self.eat_op(")")?; Ok(e) }
            Tk::Op("{") => {
                // `{ a: 1, b: 2 }` record literal vs `{ 1, 2, 3 }` brace initializer list.
                let is_record = matches!(self.peek(), Tk::Id(_)) && matches!(self.peek_n(1), Tk::Op(":"));
                if !is_record {
                    let mut xs = Vec::new();
                    while !self.at_op("}") {
                        xs.push(self.expr()?);
                        if self.at_op(",") { self.i += 1; } else { break; }
                    }
                    self.eat_op("}")?;
                    return Ok(Expr::List(xs));
                }
                let mut fields = Vec::new();
                while !self.at_op("}") {
                    let n = self.ident()?;
                    self.eat_op(":")?;
                    let v = self.expr()?;
                    fields.push((n, v));
                    if self.at_op(",") { self.i += 1; } else { break; }
                }
                self.eat_op("}")?;
                Ok(Expr::Record(fields))
            }
            Tk::Op("[") => {
                let mut xs = Vec::new();
                while !self.at_op("]") { xs.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } }
                self.eat_op("]")?;
                Ok(Expr::List(xs))
            }
            _ => Err("cimo: bad primary".to_string()),
        }
    }
    fn finish_call(&mut self, name: String) -> Result<Expr, String> {
        if self.at_op("(") {
            self.i += 1;
            let mut args = Vec::new();
            if !self.at_op(")") {
                loop { args.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } }
            }
            self.eat_op(")")?;
            Ok(Expr::Call(name, args))
        } else {
            Ok(Expr::Var(name))
        }
    }
}

// Bind `:` key in record literal — tokenizer doesn't emit ":" yet. Add it.
// (kept minimal: we add ':' to the single-char operator table by extending tokenize above.)

// ---------------- tests (host build runs them) ----------------

#[cfg(test)]
mod tests {
    use super::*;

    fn ok(src: &str) -> usize {
        let ast = parse_ok(src).expect("parse");
        let p = demos_core::emit_program(&ast).expect("emit");
        let bytes = p.encode().expect("encode");
        easy_lang_ir::Program::decode(&bytes).expect("decode").funcs.len()
    }

    #[test]
    fn parses_c_and_cpp() {
        let cases = [
            ("c_func", "int add(int a, int b) { return a + b; }\nint main() { print(add(20, 22)); return 0; }"),
            ("cpp_template", "template<typename T> T twice(T a) { return a + a; }\nint main() { print(twice<i64>(21)); return 0; }"),
            ("cpp_class", "class Box { int v; int get() { return 7; } }\nint main() { return 0; }"),
        ];
        for (n, src) in cases {
            let nfuncs = ok(src);
            assert!(nfuncs >= 1, "{} produced no functions", n);
        }
    }
}









