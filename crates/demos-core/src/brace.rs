//! A **configurable brace-language parser** shared by the C-family demos.
//!
//! Most demo languages (`chamo`, `jamo`, `gomo`, `rumo`, `simo`, `scamo`, ...) share C-family
//! *expression* syntax; they differ mainly in **declaration/statement keywords** and a few block
//! forms. Instead of writing a 450-line parser per language, a demo supplies a [`Syntax`] descriptor
//! and calls [`parse`]. Everything below lowers into `demos_core::{Ast, ...}` and then the shared
//! `emit_program`.
//!
//! Deliberately **not** modelled (edge features we consciously drop): `++`/`--` operators, `friend`,
//! operator overloading, standard libraries, complex generics beyond simple instantiation.
use alloc::boxed::Box;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use easy_lang_ir::{BinOp, Ty};

use crate::{Ast, Expr, Func, GenericsStrategy, MemoryModel, Stmt, StructDecl, TypeStrategy};

/// Map a surface type keyword to an IR `Ty`, or `None` if it is not a recognized scalar type
/// (user class name / type parameter / a generic `let`/`var`/`val`).
fn type_of_keyword(w: &str) -> Option<Ty> {
    Some(match w {
        // `int` is tagged I32 so the emitter can wrap its assignments to 32 bits (Java/C# wrap);
        // the register still occupies an i64 slot. `long`/`i64` are true 64-bit.
        "int"|"i32"|"Integer"|"Int" => Ty::I32,
        "i64"|"long"|"uint"|"byte"|"short"|"isize"|"usize"|"num"|"number" => Ty::I64,
        "float"|"double"|"f32"|"f64"|"real"|"Float"|"Double" => Ty::F64,
        "bool"|"boolean"|"Bool" => Ty::Bool,
        "str"|"string"|"String" => Ty::Str,
        "char" => Ty::I32,
        _ => return None,
    })
}

/// Per-language surface configuration for the brace parser.
#[derive(Clone)]
pub struct Syntax {
    /// Keywords that introduce a declaration (`int`, `let`, `var`, `def`, ...). The token right
    /// after is the variable (or function) name.
    pub decl_keywords: &'static [&'static str],
    /// Function-declaration keyword (`func`, `fn`, `fun`, `def`, `proc`, ...) or `""` for C-style
    /// `Type name(...)`.
    pub func_keyword: &'static str,
    /// Keyword for the class/struct/module declaration (`class`, `struct`, `type`), or `""`.
    pub class_keyword: &'static str,
    /// `true` if statements are newline-terminated (no `;` required). `;` is still accepted.
    pub semicolon_optional: bool,
    /// Name of the print builtin (`print`, `println`, `puts`, `console.log`, ...).
    pub print_builtin: &'static str,
    /// The memory model this language models.
    pub memory: MemoryModel,
    /// The type system this language models (static/strong vs dynamic vs weak).
    pub types: TypeStrategy,
    /// How generics are handled (mono/erasure/dictionary/dynamic).
    pub generics: GenericsStrategy,
    /// If true, the last expression of a function body is its implicit return value
    /// (Groovy / Scala / Ruby style). Off for C-family languages that require `return`.
    pub implicit_return: bool,
    /// Hosted-JVM language (jamo): standard-library types (`StringBuilder`, `HashMap`,
    /// `Arrays`, `String.format`, ...) lower to `ext/jvm/...` hosted calls instead of
    /// engine-internal simulations.
    pub host_jvm: bool,
    /// Hosted-CLR language (chamo): standard-library types (`StringBuilder`, `Dictionary`,
    /// `String.Format`, `Array.Sort`, ...) lower to `ext/clr/...` hosted calls to real .NET.
    pub host_clr: bool,
    /// Hosted-JS language (jsomo): standard-library types (`Map`, `Set`, `Array` methods) lower
    /// to `ext/js/...` calls executed by the real JS runtime.
    pub host_js: bool,
    /// Kotlin-style surface features: `$x` string templates, trailing-lambda calls
    /// `xs.map { it * 2 }`, expression-bodied functions `fun f() = expr`, `1..5` ranges,
    /// `?.` safe calls, extension functions `fun T.m()`, `companion object`.
    pub kotlin: bool,
    /// Dart-style surface features: `=> expr` arrow function bodies, `ClassName(this.field)`
    /// constructor field initializers, `"$x"` string interpolation.
    pub dart: bool,
}

impl Syntax {
    fn is_decl_kw(&self, w: &str) -> bool { self.decl_keywords.contains(&w) }
}

// ---------------------------------------------------------------------------------------------
#[derive(Clone, Debug, PartialEq)]
pub enum Tk { Id(String), Num(i64), Str(String), Op(&'static str), Eof }

fn tokenize(src: &str) -> Result<Vec<Tk>, String> { tokenize_with(src, false, false) }

/// Tokenize; when `interp` is true, double-quoted strings support Kotlin/Dart `$name` / `${expr}`
/// interpolation, desugaring to a `+`-joined sequence with `str(...)`.
fn tokenize_with(src: &str, interp: bool, dart_single: bool) -> Result<Vec<Tk>, String> {
    let b = src.as_bytes();
    let mut i = 0;
    let mut out = Vec::new();
    while i < b.len() {
        let c = b[i];
        if c == b'\n' || c == b'\r' || c == b' ' || c == b'\t' { i += 1; continue; }
        // Dart symbol literal `#foo` / `#foo.bar` (identifier right after `#`).
        if c == b'#' && i + 1 < b.len() && (b[i + 1].is_ascii_alphabetic() || b[i + 1] == b'_') {
            let s0 = i + 1;
            let mut j = s0;
            while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_') { j += 1; }
            let name = core::str::from_utf8(&b[s0..j]).map_err(|_| "utf8")?.to_string();
            out.push(Tk::Id(String::from("__symbol_lit")));
            out.push(Tk::Op("("));
            out.push(Tk::Str(name));
            out.push(Tk::Op(")"));
            i = j;
            continue;
        }
        // line comments: // # -- ; block: /* */
        if (c == b'/' && i + 1 < b.len() && b[i + 1] == b'/') || c == b'#' {
            while i < b.len() && b[i] != b'\n' { i += 1; }
            continue;
        }
        if c == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') { i += 1; }
            i += 2;
            continue;
        }
        // C# interpolated string `$"v={x}"` — desugar to `"v=" + str(x)`.
        if c == b'$' && i + 1 < b.len() && b[i + 1] == b'"' {
            i += 2;
            let mut parts: Vec<Tk> = Vec::new();
            let mut lit = String::new();
            let mut started = false;
            macro_rules! join { () => { if started { parts.push(Tk::Op("+")); } started = true; } }
            macro_rules! flush { () => { if !lit.is_empty() { join!(); parts.push(Tk::Str(core::mem::take(&mut lit))); } } }
            let mut templ = false;
            loop {
                if i >= b.len() { return Err("demo: unterminated string".to_string()); }
                if b[i] == b'"' { i += 1; break; }
                if b[i] == b'\\' && i + 1 < b.len() { i += 1; lit.push(match b[i] { b'n' => '\n', b't' => '\t', x => x as char }); i += 1; continue; }
                if b[i] == b'{' {
                    flush!();
                    templ = true;
                    i += 1;
                    let st = i;
                    let mut depth = 1i32;
                    while i < b.len() && depth > 0 {
                        if b[i] == b'{' { depth += 1; } else if b[i] == b'}' { depth -= 1; if depth == 0 { break; } }
                        i += 1;
                    }
                    let inner = core::str::from_utf8(&b[st..i]).map_err(|_| "utf8")?.to_string();
                    i += 1;
                    join!();
                    parts.push(Tk::Id(String::from("str"))); parts.push(Tk::Op("("));
                    for t in tokenize_with(&inner, interp, dart_single)? { if !matches!(t, Tk::Eof) { parts.push(t); } }
                    parts.push(Tk::Op(")"));
                    continue;
                }
                lit.push(b[i] as char);
                i += 1;
            }
            if !lit.is_empty() || !templ { flush!(); }
            out.extend(parts);
            continue;
        }
        // Dart raw strings `r'...'` / `r"..."`: no escape processing.
        if c == b'r' && i + 1 < b.len() && (b[i + 1] == b'\'' || b[i + 1] == b'"') {
            let quote = b[i + 1];
            i += 2;
            let mut st = String::new();
            while i < b.len() && b[i] != quote {
                st.push(b[i] as char);
                i += 1;
            }
            i += 1;
            out.push(Tk::Str(st));
            continue;
        }
        if c.is_ascii_alphabetic() || c == b'_' || c == b'$' {
            let s = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_' || b[i] == b'$') { i += 1; }
            out.push(Tk::Id(core::str::from_utf8(&b[s..i]).map_err(|_| "utf8")?.to_string()));
            continue;
        }
        if c.is_ascii_digit() {
            let s = i;
            while i < b.len() && b[i].is_ascii_digit() { i += 1; }
            let mut real = false;
            if i < b.len() && b[i] == b'.' && i + 1 < b.len() && b[i + 1].is_ascii_digit() { real = true; i += 1; while i < b.len() && b[i].is_ascii_digit() { i += 1; } }
            let txt = core::str::from_utf8(&b[s..i]).map_err(|_| "utf8")?;
            // Java/C# numeric suffixes: long `L`/`l`, float `f`/`F`, double `d`/`D`.
            if i < b.len() && matches!(b[i], b'L' | b'l' | b'f' | b'F' | b'd' | b'D') && !real {
                if matches!(b[i], b'f' | b'F' | b'd' | b'D') {
                    let txt2 = alloc::format!("{}.0", txt);
                    i += 1;
                    out.push(Tk::Str(alloc::format!("#f{}", txt2)));
                    continue;
                }
                let t = alloc::format!("{}", txt.parse::<i64>().map_err(|_| "int")?);
                i += 1;
                out.push(Tk::Num(t.parse::<i64>().map_err(|_| "int")?));
                continue;
            }
            if real { out.push(Tk::Str(alloc::format!("#f{}", txt))); } else { out.push(Tk::Num(txt.parse::<i64>().map_err(|_| "int")?)); }
            continue;
        }
        if c == b'`' {
            // Template string: `a${e}b` -> ("a" + str(e) + "b").
            i += 1;
            let mut parts: Vec<Tk> = Vec::new(); // built as a `+`-joined token sequence
            let mut lit = String::new();
            let mut pending_lit = true; // whether the next literal chunk should be emitted
            let mut started = false;
            macro_rules! join { () => { if started { parts.push(Tk::Op("+")); } started = true; } }
            loop {
                if i >= b.len() { return Err("demo: unterminated template".to_string()); }
                if b[i] == b'`' { i += 1; break; }
                if b[i] == b'$' && i + 1 < b.len() && b[i + 1] == b'{' {
                    if pending_lit && !lit.is_empty() {
                        join!(); parts.push(Tk::Str(core::mem::take(&mut lit)));
                    }
                    pending_lit = true;
                    i += 2;
                    let st = i;
                    let mut depth = 1i32;
                    while i < b.len() && depth > 0 {
                        if b[i] == b'{' { depth += 1; }
                        else if b[i] == b'}' { depth -= 1; if depth == 0 { break; } }
                        i += 1;
                    }
                    let inner = core::str::from_utf8(&b[st..i]).map_err(|_| "utf8")?.to_string();
                    i += 1;
                    join!();
                    parts.push(Tk::Id(String::from("str")));
                    parts.push(Tk::Op("("));
                    for t in tokenize(&inner)? { if !matches!(t, Tk::Eof) { parts.push(t); } }
                    parts.push(Tk::Op(")"));
                    continue;
                }
                lit.push(b[i] as char);
                i += 1;
            }
            if !lit.is_empty() || !started {
                join!(); parts.push(Tk::Str(lit));
            }
            let _ = pending_lit;
            out.extend(parts);
            continue;
        }
        if c == b'"' || c == b'\'' {
            let quote = c;
            i += 1;
            // Kotlin/Dart string templates: `"a$name b${expr}"` -> `"a" + str(name) + " b" + str(expr)`.
            // Dart also interpolates single-quoted strings; Kotlin single quotes are char literals.
            if interp && (quote == b'"' || dart_single) {
                let mut parts: Vec<Tk> = Vec::new();
                let mut lit: Vec<u8> = Vec::new();
                let mut started = false;
                macro_rules! join { () => { if started { parts.push(Tk::Op("+")); } started = true; } }
                macro_rules! flush { () => { if !lit.is_empty() { join!(); parts.push(Tk::Str(String::from_utf8_lossy(&lit).into_owned())); lit.clear(); } } }
                let mut templ = false;
                loop {
                    if i >= b.len() { return Err("demo: unterminated string".to_string()); }
                    if b[i] == quote { i += 1; break; }
                    if b[i] == b'\\' && i + 1 < b.len() {
                        i += 1;
                        match b[i] {
                            b'n' => lit.push(b'\n'), b't' => lit.push(b'\t'), b'r' => lit.push(b'\r'),
                            x => lit.push(x),
                        }
                        i += 1;
                        continue;
                    }
                    if b[i] == b'$' && i + 1 < b.len() {
                        if b[i + 1] == b'{' {
                            flush!();
                            templ = true;
                            i += 2;
                            let st = i;
                            let mut depth = 1i32;
                            while i < b.len() && depth > 0 {
                                if b[i] == b'{' { depth += 1; } else if b[i] == b'}' { depth -= 1; if depth == 0 { break; } }
                                i += 1;
                            }
                            let inner = core::str::from_utf8(&b[st..i]).map_err(|_| "utf8")?.to_string();
                            i += 1;
                            join!();
                            parts.push(Tk::Id(String::from("str"))); parts.push(Tk::Op("("));
                            for t in tokenize_with(&inner, interp, dart_single)? { if !matches!(t, Tk::Eof) { parts.push(t); } }
                            parts.push(Tk::Op(")"));
                            continue;
                        }
                        if b[i + 1].is_ascii_alphabetic() || b[i + 1] == b'_' {
                            flush!();
                            templ = true;
                            i += 1;
                            let st = i;
                            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
                            let name = core::str::from_utf8(&b[st..i]).map_err(|_| "utf8")?.to_string();
                            join!();
                            parts.push(Tk::Id(String::from("str"))); parts.push(Tk::Op("("));
                            parts.push(Tk::Id(name));
                            parts.push(Tk::Op(")"));
                            continue;
                        }
                    }
                    lit.push(b[i]);
                    i += 1;
                }
                if !lit.is_empty() || !templ {
                    // Empty string literal `''`/`""` still needs a (possibly empty) string token.
                    if !started && lit.is_empty() { parts.push(Tk::Str(String::new())); }
                    flush!();
                }
                // Kotlin single-quoted literals are char literals: encode the code point.
                if quote == b'\'' && !dart_single && parts.len() == 1 {
                    if let Tk::Str(s) = &parts[0] {
                        let cp = s.chars().next().unwrap_or('\0') as i64;
                        out.push(Tk::Str(alloc::format!("#c{}\u{1}{}", cp, s)));
                        continue;
                    }
                }
                out.extend(parts);
                continue;
            }
            let mut raw: Vec<u8> = Vec::new();
            while i < b.len() && b[i] != quote {
                if b[i] == b'\\' && i + 1 < b.len() {
                    i += 1;
                    match b[i] { b'n' => raw.push(b'\n'), b't' => raw.push(b'\t'), b'r' => raw.push(b'\r'), x => raw.push(x) }
                } else { raw.push(b[i]); }
                i += 1;
            }
            let s = String::from_utf8_lossy(&raw).into_owned();
            i += 1;
            if quote == b'\'' {
                // Single-quoted literal: char code point in static languages, plain string in
                // dynamic languages (JS/Python). Encode both for the parser to choose.
                let cp = s.chars().next().unwrap_or('\0') as i64;
                out.push(Tk::Str(alloc::format!("#c{}\u{1}{}", cp, s)));
            } else {
                out.push(Tk::Str(s));
            }
            continue;
        }
        // Three-character JavaScript operators: `===` / `!==` are strict equality (same codegen
        // as `==` / `!=` in the demo subset).
        if i + 2 < b.len() {
            match &b[i..i + 3] {
                b"===" => { out.push(Tk::Op("==")); i += 3; continue; }
                b"!==" => { out.push(Tk::Op("!=")); i += 3; continue; }
                b"..." => { out.push(Tk::Op("...")); i += 3; continue; }
                _ => {}
            }
        }
        let two: Option<&'static str> = if i + 1 < b.len() {
            match &b[i..i + 2] {
                b"==" => Some("=="), b"!=" => Some("!="), b"<=" => Some("<="), b">=" => Some(">="),
                b"&&" => Some("&&"), b"||" => Some("||"), b"+=" => Some("+="), b"-=" => Some("-="),
                b"++" => Some("++"), b"--" => Some("--"), b"*=" => Some("*="), b"/=" => Some("/="),
                b"->" => Some("->"), b"=>" => Some("=>"), b"<-" => Some("<-"), b"::" => Some("::"), b".." => Some(".."),
                b":=" => Some(":="), b"?." => Some("?."), b"?:" => Some("?:"), b"??" => Some("??"), b"!!" => Some("!!"),
                b"~/" => Some("~/"),
                _ => None,
            }
        } else { None };
        if let Some(s) = two { out.push(Tk::Op(s)); i += 2; continue; }
        let one: &'static str = match c {
            b'+' => "+", b'-' => "-", b'*' => "*", b'/' => "/", b'%' => "%",
            b'<' => "<", b'>' => ">", b'=' => "=", b'(' => "(", b')' => ")",
            b'{' => "{", b'}' => "}", b';' => ";", b',' => ",", b'!' => "!",
            b'.' => ".", b'[' => "[", b']' => "]", b':' => ":", b'&' => "&", b'|' => "|", b'^' => "^", b'~' => "~", b'?' => "?", b'@' => "@",
            _ => return Err("demo: unexpected char".to_string()),
        };
        out.push(Tk::Op(one));
        i += 1;
    }
    out.push(Tk::Eof);
    Ok(out)
}

/// Parse `src` with the given surface `Syntax` into a `demos_core::Ast`.
pub fn parse(src: &str, syn: &Syntax) -> Result<Ast, String> {
    let toks = tokenize_with(src, syn.kotlin || syn.dart, syn.dart)?;
    let mut p = P { t: toks, i: 0, syn: syn.clone(), in_method: false, no_brace_lit: false, cur_fields: Vec::new(), cur_locals: Vec::new(), enums: Vec::new(), cur_class: String::new(), static_fields: Vec::new(), const_names: Vec::new(), cur_defaults: Vec::new(), mixins: alloc::collections::BTreeMap::new(), pending_mixins: Vec::new(), fn_names: alloc::collections::BTreeSet::new(), proto_methods: Vec::new(), pending_structs: Vec::new(), sealed_names: Vec::new(), sealed_whens: Vec::new(), declared_var_types: alloc::collections::BTreeMap::new(), async_names: Vec::new(), dart_typedefs: alloc::collections::BTreeMap::new(), class_tparams: alloc::collections::BTreeMap::new(), cur_tparams: Vec::new(), ann_decls: Vec::new(), ann_uses: Vec::new(), pending_anns: Vec::new(), dart_struct_current: None, dart_struct_union: false, dart_struct_fields: Vec::new(), dart_structs: alloc::collections::BTreeMap::new() };
    let mut ast = Ast::new().with_memory(syn.memory).with_types(syn.types).with_generics(syn.generics);
    ast.host_jvm = syn.host_jvm;
    ast.host_clr = syn.host_clr;
    ast.host_js = syn.host_js;
    ast.kotlin = syn.kotlin;
    ast.dart = syn.dart;
    while !matches!(p.peek(), Tk::Eof) {
        // C# `using ...;` directive — skip the statement (names resolve by qualified name at emit).
        // JS `export const N = 42;` / `export default function f() {}` / `export function f() {}`:
        // the export wrapper is stripped (single-module demo subset).
        if p.at_kw("export") && matches!(p.peek_n(1), Tk::Id(w) if matches!(w.as_str(), "const" | "let" | "var" | "default")) {
            p.i += 1;
            if p.at_kw("default") { p.i += 1; }
        }
        // JS `async function f() {}` — the demo subset executes it synchronously.
        if p.at_kw("async") && matches!(p.peek_n(1), Tk::Id(w) if w == syn.func_keyword || w == "function") {
            p.i += 1;
        }
        // Top-level expression statement (JS script: `main();`).
        if p.at_kw("main") && matches!(p.peek_n(1), Tk::Op("(")) && matches!(p.peek_n(2), Tk::Op(")")) && matches!(p.peek_n(3), Tk::Op(";")) {
            p.i += 4;
            continue;
        }
        if p.at_kw("using") {
            while !p.at_op(";") && !matches!(p.peek(), Tk::Eof) { p.i += 1; }
            if p.at_op(";") { p.i += 1; }
            continue;
        }
        // Java package/import declarations: `package a.b;` / `import java.util.List;` — skip the
        // whole statement (names resolve by qualified name at emit; nothing to generate).
        if p.at_kw("package") || p.at_kw("import") {
            while !p.at_op(";") && !matches!(p.peek(), Tk::Eof) {
                // Kotlin/Swift imports are newline-terminated (no `;`): stop at the next
                // declaration keyword.
                if syn.kotlin && matches!(p.peek(), Tk::Id(w) if matches!(w.as_str(), "fun" | "class" | "interface" | "object" | "val" | "var" | "enum" | "data" | "sealed" | "const" | "typealias")) { break; }
                if p.at_op("@") { break; }
                p.i += 1;
            }
            if p.at_op(";") { p.i += 1; }
            continue;
        }
        // Java/Kotlin annotations before a declaration: `@Name` / `@Name(args)`.
        // `@interface Info { ... }` declares an annotation type; other annotations are recorded
        // against the following class/field/method declaration (Java metadata, read via
        // `Class.getAnnotation` etc. in the jamo subset).
        if p.at_op("@") {
            let anns = p.parse_ann_uses();
            if p.at_op("@") && matches!(p.peek_n(1), Tk::Id(w) if w == "interface") {
                p.i += 2;
                let aname = p.ident()?;
                // Annotations that preceded this declaration (e.g. `@Inherited`, `@Target`) apply to
                // the annotation type itself.
                let mut anns = anns;
                anns.extend(p.pending_anns.drain(..));
                let mut members: Vec<(String, String, Option<crate::AnnValue>)> = Vec::new();
                if p.at_op("{") {
                    p.i += 1;
                    while !p.at_op("}") && !matches!(p.peek(), Tk::Eof) {
                        if p.at_op(";") { p.i += 1; continue; }
                        // `Type name() [default value];`
                        let tstart = p.i;
                        let _t = p.ty()?;
                        let tend = p.i;
                        let mut ttext = alloc::string::String::new();
                        for tk in &p.t[tstart..tend] {
                            if let Tk::Id(w) = tk { ttext.push_str(w); }
                        }
                        let mname = p.ident()?;
                        if p.at_op("(") {
                            let mut depth = 0i32;
                            while !matches!(p.peek(), Tk::Eof) {
                                if p.at_op("(") { depth += 1; }
                                else if p.at_op(")") { depth -= 1; if depth == 0 { p.i += 1; break; } }
                                p.i += 1;
                            }
                        }
                        let mut def: Option<crate::AnnValue> = None;
                        if p.at_kw("default") {
                            p.i += 1;
                            def = Some(p.parse_ann_value());
                        }
                        if p.at_op(";") { p.i += 1; }
                        members.push((mname, ttext, def));
                    }
                    if p.at_op("}") { p.i += 1; }
                }
                let runtime = anns.iter().any(|(n, vals)| n == "Retention" && vals.iter().any(|(_, v)| matches!(v, crate::AnnValue::Raw(r) if r.ends_with("RUNTIME"))));
                for (an, vals) in anns {
                    p.ann_uses.push(crate::AnnUse { target: alloc::format!("class:{}", aname), name: an, values: vals });
                }
                p.ann_decls.push(crate::AnnDecl { name: aname, members, runtime });
                continue;
            }
            if !anns.is_empty() {
                // Keep pending annotations: they attach to the next class or top-level function.
                p.pending_anns.extend(anns);
                continue;
            }
        }
        // Skip top-level modifiers (`export`, `open class`, `abstract class`, `sealed class`,
        // `final class`, `public`, `private`, `internal`).
        let mut top_export = false;
        let mut top_sealed = false;
        while p.at_kw("export") || p.at_kw("open") || p.at_kw("abstract") || p.at_kw("sealed") || p.at_kw("final")
            || p.at_kw("public") || p.at_kw("private") || p.at_kw("internal") || p.at_kw("default") {
            if p.at_kw("export") { top_export = true; }
            if p.at_kw("sealed") { top_sealed = true; }
            p.i += 1;
        }
        if top_sealed && matches!(p.peek(), Tk::Id(_)) {
            if let Some(Tk::Id(n)) = p.t.get(p.i + 1) {
                let next = p.t.get(p.i).cloned();
                if matches!(next, Some(Tk::Id(w)) if matches!(w.as_str(), "class" | "interface" | "data")) {
                    p.sealed_names.push(n.clone());
                }
            }
        }
        // Foreign declaration: `extern int name(int a, int b) from "ext/<target>/...";`
        if p.at_kw("extern") {
            p.i += 1;
            let _ret = p.ty()?;
            let name = p.ident()?;
            if p.at_op("(") {
                // skip the parameter list
                let mut depth = 0i32;
                loop {
                    if p.at_op("(") { depth += 1; }
                    else if p.at_op(")") { depth -= 1; if depth == 0 { p.i += 1; break; } }
                    if matches!(p.peek(), Tk::Eof) { break; }
                    p.i += 1;
                }
            }
            let mut sym = alloc::string::String::new();
            if p.at_kw("from") || p.at_op("=") {
                p.i += 1;
                if let Tk::Str(x) = p.peek().clone() { sym = x; p.i += 1; }
            }
            while !p.at_op(";") && !matches!(p.peek(), Tk::Eof) { p.i += 1; }
            if p.at_op(";") { p.i += 1; }
            if !sym.is_empty() { ast.externs.push((name, sym)); }
            continue;
        }
        // Dart FFI typedef: `typedef AbsNative = Int32 Function(Int32);`
        if p.syn.dart && p.at_kw("typedef") {
            p.i += 1;
            let name = p.ident()?;
            if p.at_op("=") { p.i += 1; }
            let mut ret = String::new();
            while let Tk::Id(w) = p.peek().clone() {
                ret.push_str(&w);
                p.i += 1;
                if p.at_op("<") {
                    let mut depth = 0i32;
                    while !matches!(p.peek(), Tk::Eof) {
                        if p.at_op("<") { depth += 1; ret.push('<'); p.i += 1; }
                        else if p.at_op(">") { depth -= 1; ret.push('>'); p.i += 1; if depth == 0 { break; } }
                        else { if let Tk::Id(x) = p.peek().clone() { ret.push_str(&x); } p.i += 1; }
                    }
                }
                break;
            }
            if p.at_kw("Function") { p.i += 1; }
            let mut params: Vec<String> = Vec::new();
            if p.at_op("(") {
                p.i += 1;
                let mut cur = String::new();
                let mut depth = 0i32;
                while !matches!(p.peek(), Tk::Eof) {
                    if p.at_op("(") { depth += 1; p.i += 1; continue; }
                    if p.at_op(")") { if depth == 0 { p.i += 1; break; } depth -= 1; p.i += 1; continue; }
                    if p.at_op(",") && depth == 0 { params.push(cur.trim().to_string()); cur.clear(); p.i += 1; continue; }
                    match p.peek().clone() {
                        Tk::Id(w) => {
                            cur.push_str(&w);
                            // Dart FFI variadic tuple `VarArgs<(Int32, Int32)>`: flatten into
                            // `...Int32` parameter entries (the first marks the variadic start).
                            if w == "VarArgs" && matches!(p.peek_n(1), Tk::Op("<")) {
                                p.i += 1;
                                let mut d = 0i32;
                                let mut inner: Vec<Tk> = Vec::new();
                                loop {
                                    if p.at_op("<") { d += 1; if d > 1 { inner.push(Tk::Op("<")); } p.i += 1; continue; }
                                    if p.at_op(">") { d -= 1; p.i += 1; if d == 0 { break; } inner.push(Tk::Op(">")); continue; }
                                    if matches!(p.peek(), Tk::Eof) { break; }
                                    // Parentheses of the tuple `(Int32, Int32)` are structural only.
                                    if p.at_op("(") || p.at_op(")") { p.i += 1; continue; }
                                    inner.push(p.peek().clone());
                                    p.i += 1;
                                }
                                let mut parts: Vec<String> = Vec::new();
                                let mut c2 = String::new();
                                let mut dd = 0i32;
                                for tk in &inner {
                                    match tk {
                                        Tk::Op("(") => dd += 1,
                                        Tk::Op(")") => { if dd > 0 { dd -= 1; } }
                                        Tk::Op(",") if dd == 0 => { parts.push(core::mem::take(&mut c2)); }
                                        Tk::Id(x) => c2.push_str(x),
                                        Tk::Op(o) => c2.push_str(o),
                                        _ => {}
                                    }
                                }
                                if !c2.is_empty() { parts.push(c2); }
                                for (k, part) in parts.iter().enumerate() {
                                    let t = part.trim();
                                    if t.is_empty() { continue; }
                                    params.push(if k == 0 { alloc::format!("...{}", t) } else { t.to_string() });
                                }
                                cur.clear();
                                continue;
                            }
                        }
                        Tk::Op(o) => { cur.push_str(o); }
                        _ => {}
                    }
                    p.i += 1;
                }
                if !cur.trim().is_empty() { params.push(cur.trim().to_string()); }
            }
            p.dart_typedefs.insert(name, (ret, params));
            while !p.at_op(";") && !matches!(p.peek(), Tk::Eof) && !matches!(p.peek(), Tk::Id(w) if w == "typedef") { p.i += 1; }
            if p.at_op(";") { p.i += 1; }
            continue;
        }
        // Go: `type X struct { f T; ... }`
        if p.at_kw("type") && matches!(p.peek_n(1), Tk::Id(_)) && matches!(p.peek_n(2), Tk::Id(t) if t == "struct") {
            ast.structs.push(p.parse_go_struct()?);
            continue;
        }
        // Kotlin: `data class X(val a: T, ...)` / `class X(...)` — primary-constructor form.
        if p.at_kw("data") && matches!(p.peek_n(1), Tk::Id(k) if k == "class") {
            ast.structs.push(p.parse_kotlin_data_class()?);
            continue;
        }
        // Kotlin `object Name { ... }` singleton: a class whose members are static (no instance
        // state needed for the demo subset).
        if p.syn.kotlin && p.at_kw("object") && matches!(p.peek_n(1), Tk::Id(_)) {
            let sd = p.parse_class()?;
            let mut sd = sd;
            for m in sd.methods.iter_mut() { m.is_static = true; }
            // Mark the declaration as a Kotlin `object` singleton so the emitter can treat a
            // bare reference to its name as the singleton instance (context key / marker).
            sd.methods.push(Func { name: String::from("__object_marker"), tparams: Vec::new(), params: Vec::new(), ret: Ty::I64, body: alloc::vec![Stmt::Return(Expr::Int(0))], is_static: true, is_export: false, defaults: Vec::new() });
            ast.structs.push(sd);
            continue;
        }
        // Kotlin `class X(val a: T) { fun m() {..} }` (primary ctor, no `data`)
        if p.at_kw("class") && matches!(p.peek_n(1), Tk::Id(_)) && matches!(p.peek_n(2), Tk::Op("(")) {
            ast.structs.push(p.parse_kotlin_data_class()?);
            continue;
        }
        // Java enum: `enum Color { RED, GREEN; int code() { ... } }` — parsed as a struct with an
        // Dart `mixin M { ... }` — methods are copied into classes that use `with M`.
        if p.syn.dart && p.at_kw("mixin") && matches!(p.peek_n(1), Tk::Id(_)) {
            p.i += 1;
            let name = p.ident()?;
            p.eat_op("{")?;
            let mut ms: Vec<Func> = Vec::new();
            while !p.at_op("}") && !matches!(p.peek(), Tk::Eof) {
                let mt = p.ty()?;
                let mn = p.ident()?;
                let (params, ret) = p.parse_sig()?;
                let mut body = Vec::new();
                if p.at_op("=>") { p.i += 1; let e = p.expr()?; p.end_stmt()?; body = alloc::vec![Stmt::Return(e)]; }
                else if p.at_op("{") { p.i += 1; body = p.parse_block_body()?; }
                ms.push(Func { name: mn, tparams: Vec::new(), params, ret: if ret == Ty::Unit { mt } else { ret }, body, is_static: false, is_export: false, defaults: Vec::new() });
            }
            p.eat_op("}")?;
            p.mixins.insert(name.clone(), ms);
            continue;
        }
        // Dart `extension on T { ... }` — methods become functions `__ext__<name>(this, args...)`.
        if p.syn.dart && p.at_kw("extension") {
            p.i += 1;
            if p.at_kw("on") { p.i += 1; let _ = p.ty()?; }
            if matches!(p.peek(), Tk::Id(_)) { p.i += 1; }
            p.eat_op("{")?;
            while !p.at_op("}") && !matches!(p.peek(), Tk::Eof) {
                let mt = p.ty()?;
                let mn = p.ident()?;
                let (mut params, ret) = p.parse_sig()?;
                params.insert(0, (String::from("this"), Ty::I64));
                let mut body = Vec::new();
                if p.at_op("=>") { p.i += 1; let e = p.expr()?; p.end_stmt()?; body = alloc::vec![Stmt::Return(e)]; }
                else if p.at_op("{") { p.i += 1; body = p.parse_block_body()?; }
                ast.funcs.push(Func { name: alloc::format!("__ext__{}", mn), tparams: Vec::new(), params, ret: if ret == Ty::Unit { mt } else { ret }, body, is_static: false, is_export: false, defaults: Vec::new() });
            }
            p.eat_op("}")?;
            continue;
        }
        // `ord` field; constants become instances (`__new_Color(idx)`), `ordinal()` yields ord.
        if p.at_kw("enum") && matches!(p.peek_n(1), Tk::Id(_)) {
            ast.structs.push(p.parse_java_enum()?);
            continue;
        }
        // Kotlin `enum class Color { RED, GREEN }`.
        if p.syn.kotlin && p.at_kw("enum") && matches!(p.peek_n(1), Tk::Id(w) if w == "class") {
            p.i += 1;
            ast.structs.push(p.parse_java_enum()?);
            continue;
        }
        // Java record: `record P(int x, int y) { int sum() { return x + y; } }` — fields +
        // canonical constructor + accessor methods.
        if p.at_kw("record") && matches!(p.peek_n(1), Tk::Id(_)) && matches!(p.peek_n(2), Tk::Op("(")) {
            ast.structs.push(p.parse_java_record()?);
            continue;
        }
        // JS/TS top-level `const N = 42;` / `let N = ...` (e.g. `export const N = 42;`): a 0-arg
        // getter function registered as a constant. A function-valued binding
        // (`const f = (x) => ...` / `const f = function (x) {...}`) becomes a normal top-level
        // function `f` so calls resolve directly and first-class references still work.
        if p.syn.func_keyword == "function" && matches!(p.peek(), Tk::Id(w) if matches!(w.as_str(), "const" | "let" | "var"))
            && matches!(p.peek_n(1), Tk::Id(_)) && matches!(p.peek_n(2), Tk::Op("=")) {
            p.i += 1;
            let n = p.ident()?;
            p.eat_op("=")?;
            let e = p.expr()?;
            p.end_stmt()?;
            let fn_val: Option<(Vec<String>, Vec<Stmt>)> = match &e {
                Expr::Lambda(params, body) => Some((params.clone(), body.clone())),
                Expr::NamedLambda(_, params, body) => Some((params.clone(), body.clone())),
                _ => None,
            };
            if let Some((params, body)) = fn_val {
                ast.funcs.push(Func {
                    name: n.clone(), tparams: Vec::new(),
                    params: params.into_iter().map(|x| (x, Ty::I64)).collect(),
                    ret: Ty::I64, body, is_static: false, is_export: false, defaults: Vec::new(),
                });
                p.fn_names.insert(n.clone());
            } else {
                ast.funcs.push(Func { name: n.clone(), tparams: Vec::new(), params: Vec::new(), ret: Ty::I64, body: alloc::vec![Stmt::Return(e)], is_static: true, is_export: false, defaults: Vec::new() });
                p.const_names.push(n);
            }
            continue;
        }
        // Dart top-level `const int N = 42;` / `final int N = 42;` — desugar to a 0-arg function.
        if p.syn.dart && p.at_kw("const") && matches!(p.peek_n(1), Tk::Id(_)) && !matches!(p.peek_n(1), Tk::Id(w) if w == "val" || w == "var") {
            p.i += 1;
            let _ = p.ty()?;
            let n = p.ident()?;
            p.eat_op("=")?;
            let e = p.expr()?;
            p.end_stmt()?;
            p.const_names.push(n.clone());
            ast.funcs.push(Func { name: n, tparams: Vec::new(), params: Vec::new(), ret: Ty::I64, body: alloc::vec![Stmt::Return(e)], is_static: true, is_export: false, defaults: Vec::new() });
            continue;
        }
        // Dart top-level `const int N = 42;` — desugar to a 0-arg function.
        if p.syn.dart && p.at_kw("const") && matches!(p.peek_n(1), Tk::Id(_)) && !matches!(p.peek_n(1), Tk::Id(w) if w == "val" || w == "var") {
            p.i += 1;
            let _ = p.ty()?;
            let n = p.ident()?;
            p.eat_op("=")?;
            let e = p.expr()?;
            p.end_stmt()?;
            p.const_names.push(n.clone());
            ast.funcs.push(Func { name: n, tparams: Vec::new(), params: Vec::new(), ret: Ty::I64, body: alloc::vec![Stmt::Return(e)], is_static: true, is_export: false, defaults: Vec::new() });
            continue;
        }
        // Kotlin top-level constant `const val N = 42` — desugar to a zero-arg function returning the value.
        if p.at_kw("const") && matches!(p.peek_n(1), Tk::Id(w) if w == "val" || w == "var") {
            p.i += 2;
            let n = p.ident()?;
            if p.at_op(":") { p.i += 1; let _ = p.ty()?; }
            p.eat_op("=")?;
            let e = p.expr()?;
            p.end_stmt()?;
            ast.funcs.push(Func { name: n, tparams: Vec::new(), params: Vec::new(), ret: Ty::I64, body: alloc::vec![Stmt::Return(e)], is_static: true, is_export: false, defaults: Vec::new() });
            continue;
        }
        if p.at_kw("interface") || (p.at_kw("struct") && matches!(p.peek_n(1), Tk::Id(_))) || (syn.class_keyword != "" && p.at_kw(syn.class_keyword)) {
            let sd = p.parse_class()?;
            let cname = sd.name.clone();
            for (an, vals) in p.pending_anns.drain(..) {
                p.ann_uses.push(crate::AnnUse { target: alloc::format!("class:{}", cname), name: an, values: vals });
            }
            ast.structs.push(sd);
        }
        else {
            let mut f = p.parse_func()?;
            if top_export { f.is_export = true; }
            let fname = f.name.clone();
            for (an, vals) in p.pending_anns.drain(..) {
                p.ann_uses.push(crate::AnnUse { target: alloc::format!("func:{}", fname), name: an, values: vals });
            }
            p.fn_names.insert(f.name.clone());
            ast.funcs.push(f);
        }
    }
    // Static field / initializer lowering: each class with `static { ... }` becomes a one-instance
    // pseudo-object created once at entry; static field reads/writes inside static methods and
    // `__static_init` are rewritten to that instance's fields (via a global `__staticinit_<Class>`
    // variable in the emitter).
    for sd in p.pending_structs.drain(..) {
        if !ast.structs.iter().any(|s| s.name == sd.name) { ast.structs.push(sd); }
    }
    // Attach JS prototype methods `P.prototype.f = function(...) {...}` to their classes; if the
    // constructor was a plain `function P() {}` (not a class), create a struct for it.
    for (cls, mname, e) in p.proto_methods.drain(..) {
        let lam = match e {
            Expr::Lambda(params, body) => Some((params, body)),
            Expr::FnRef(f) => ast.funcs.iter().find(|f2| f2.name == f).map(|f2| (f2.params.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>(), f2.body.clone())),
            _ => None,
        };
        let Some((params, body)) = lam else { continue; };
        if !ast.structs.iter().any(|s| s.name == cls) {
            ast.structs.push(StructDecl { name: cls.clone(), tparams: Vec::new(), base: None, ifaces: Vec::new(), fields: Vec::new(), methods: Vec::new() });
        }
        if let Some(sd) = ast.structs.iter_mut().find(|s| s.name == cls) {
            if !sd.methods.iter().any(|m| m.name == mname) {
                sd.methods.push(Func { name: mname, tparams: Vec::new(), params: params.into_iter().map(|p| (p, Ty::I64)).collect(), ret: Ty::I64, body, is_static: false, is_export: false, defaults: Vec::new() });
            }
        }
    }
    ast.enums = p.enums.clone();
    ast.declared_var_types = p.declared_var_types.clone();
    ast.dart_structs = p.dart_structs.clone();
    ast.sealed_classes = p.sealed_names.clone();
    ast.async_funcs = p.async_names.clone();
    ast.dart_typedefs = p.dart_typedefs.clone();
    ast.annotations = p.ann_decls.clone();
    ast.annotation_uses = p.ann_uses.clone();
    // Validate sealed `when` exhaustiveness (Kotlin: a `when` over a sealed type without an
    // `else` branch must cover every direct subclass of the sealed class; a sealed subclass
    // covers its own children).
    if syn.kotlin && !p.sealed_names.is_empty() && !p.sealed_whens.is_empty() {
        let is_sub_of = |child: &str, parent: &str| -> bool {
            let mut cur = ast.structs.iter().find(|s| s.name == child).and_then(|s| s.base.clone());
            let mut guard = 0;
            while let Some(b) = cur {
                if guard > 32 { break; }
                guard += 1;
                if b == parent { return true; }
                cur = ast.structs.iter().find(|s| s.name == b).and_then(|s| s.base.clone());
            }
            false
        };
        for (var, covered) in &p.sealed_whens {
            // Prefer the scrutinee's declared type (`val x: S = ...`) when it is sealed; otherwise
            // infer from the covered `is` types.
            let declared_sealed = p.declared_var_types.get(var).filter(|t| p.sealed_names.contains(t)).cloned();
            let sealed_ty: Option<String> = declared_sealed.or_else(|| {
                let mut found: Option<String> = None;
                for sn in &p.sealed_names {
                    let covers_member = covered.iter().any(|c| c != sn && is_sub_of(c, sn));
                    if covers_member { found = Some(sn.clone()); break; }
                }
                found
            });
            let Some(st) = sealed_ty else { continue; };
            let direct: Vec<String> = ast.structs.iter()
                .filter(|sd| sd.base.as_deref() == Some(st.as_str()))
                .map(|sd| sd.name.clone())
                .collect();
            let missing: Vec<&String> = direct.iter().filter(|d| !covered.iter().any(|c| c == *d)).collect();
            if !missing.is_empty() {
                let list: alloc::vec::Vec<String> = missing.iter().map(|m| alloc::format!("'is {}'", m)).collect();
                return Err(alloc::format!(
                    "`when` expression must be exhaustive, add necessary {} branch or 'else' branch instead",
                    list.join(" or ")
                ));
            }
        }
    }
    ast.consts = p.const_names.clone();
    ast.static_init_classes = p.static_fields.iter().filter(|(c, f)| {
        ast.structs.iter().any(|s| &s.name == c && (s.methods.iter().any(|m| m.name == "__static_init") || s.fields.iter().any(|(fname, _)| fname == f)))
    }).map(|(c, _)| c.clone()).collect();
    ast.static_init_classes.sort(); ast.static_init_classes.dedup();
    Ok(ast)
}

/// Kotlin SAM (functional interface) constructor names: `Runnable { ... }` / `Callable<T> { ... }`.
fn is_kotlin_sam(n: &str) -> bool {
    matches!(n, "Runnable" | "Callable" | "Comparator" | "Function" | "Consumer" | "Supplier" | "Predicate" | "Action" | "OnClickListener")
}

/// Reconstruct the textual path of a receiver expression (for matching dotted print builtins).
/// Is this identifier a type keyword/name (so `A b` means "type A, name b" rather than Go's
/// "name A, type b")? Covers the scalar type names the demos use plus common user type shapes.
fn is_type_keyword(w: &str) -> bool {
    matches!(w,
        "int" | "long" | "short" | "byte" | "char" | "i8" | "i16" | "i32" | "i64" | "u8" | "u16"
        | "u32" | "u64" | "uint" | "usize" | "isize" | "float" | "double" | "f32" | "f64"
        | "bool" | "boolean" | "Boolean" | "real" | "number" | "num" | "Integer" | "Int"
        | "String" | "string" | "str" | "void" | "unit" | "any" | "number" | "Object" | "var" | "T")
}

fn collect_let_names(s: &Stmt, out: &mut Vec<String>) {
    match s {
        Stmt::Let(n, _, _) | Stmt::ForEach(n, _, _) => { if !out.iter().any(|x| x == n) { out.push(n.clone()); } }
        Stmt::Block(b) => for x in b { collect_let_names(x, out); },
        Stmt::If(_, t, e) => { for x in t { collect_let_names(x, out); } for x in e { collect_let_names(x, out); } }
        Stmt::While(_, b) => for x in b { collect_let_names(x, out); },
        _ => {}
    }
}

fn expr_path(e: &Expr) -> alloc::string::String {
    match e {
        Expr::Var(n) => n.clone(),
        Expr::Field(b, f) => alloc::format!("{}.{}", expr_path(b), f),
        _ => alloc::string::String::new(),
    }
}

struct P { t: Vec<Tk>, i: usize, syn: Syntax, in_method: bool, no_brace_lit: bool, cur_fields: Vec<String>, cur_locals: Vec<String>, enums: Vec<(String, Vec<String>)>, cur_class: String, static_fields: Vec<(String, String)>, const_names: Vec<String>, cur_defaults: Vec<Option<Expr>>, mixins: alloc::collections::BTreeMap<String, Vec<Func>>, pending_mixins: Vec<Func>, fn_names: alloc::collections::BTreeSet<String>, proto_methods: Vec<(String, String, Expr)>, pending_structs: Vec<StructDecl>, sealed_names: Vec<String>, sealed_whens: Vec<(String, Vec<String>)>, declared_var_types: alloc::collections::BTreeMap<String, String>, async_names: Vec<String>, dart_typedefs: alloc::collections::BTreeMap<String, (String, Vec<String>)>, class_tparams: alloc::collections::BTreeMap<String, Vec<String>>, cur_tparams: Vec<String>, ann_decls: Vec<crate::AnnDecl>, ann_uses: Vec<crate::AnnUse>, pending_anns: Vec<(String, Vec<(String, crate::AnnValue)>)>, dart_struct_current: Option<String>, dart_struct_union: bool, dart_struct_fields: Vec<(String, String)>, dart_structs: alloc::collections::BTreeMap<String, (bool, Vec<(String, String)>)> }

impl P {
    /// Parse a sequence of `@Name` / `@Name(args...)` annotations at the current position
    /// (Java). Returns `(annotation name, explicit member values)`. `()` for a no-arg annotation
    /// yields an empty value list. Named arguments `value = "x"` are keyed; a single positional
    /// argument is the `value` member.
    fn parse_ann_uses(&mut self) -> Vec<(String, Vec<(String, crate::AnnValue)>)> {
        let mut out = Vec::new();
        while self.at_op("@") {
            // `@interface` introduces an annotation type declaration, not an annotation use.
            if matches!(self.peek_n(1), Tk::Id(w) if w == "interface") { break; }
            self.i += 1;
            let name = match self.peek().clone() {
                Tk::Id(n) => { self.i += 1; n }
                _ => break,
            };
            let mut vals: Vec<(String, crate::AnnValue)> = Vec::new();
            if self.at_op("(") {
                self.i += 1;
                let mut positional: Vec<crate::AnnValue> = Vec::new();
                while !self.at_op(")") && !matches!(self.peek(), Tk::Eof) {
                    // Named member `member = value`?
                    let save = self.i;
                    let mut key: Option<String> = None;
                    if let Tk::Id(k) = self.peek().clone() {
                        if matches!(self.peek_n(1), Tk::Op("=")) {
                            self.i += 2;
                            key = Some(k);
                        }
                    }
                    let val = self.parse_ann_value();
                    match key {
                        Some(k) => vals.push((k, val)),
                        None => positional.push(val),
                    }
                    if self.at_op(",") { self.i += 1; } else { break; }
                    let _ = save;
                }
                if self.at_op(")") { self.i += 1; }
                // Single positional argument is the `value` member; several positional arguments
                // are kept in order for `@Pair("a", "b")`-style markers (stored as v0, v1, ...).
                if positional.len() == 1 { vals.push((String::from("value"), positional.remove(0))); }
                else {
                    for (i, v) in positional.into_iter().enumerate() { vals.push((alloc::format!("v{}", i), v)); }
                }
            }
            out.push((name, vals));
        }
        out
    }

    /// Parse one annotation member value: an integer, string, boolean literal, or a raw token
    /// text (e.g. `RetentionPolicy.RUNTIME`).
    fn parse_ann_value(&mut self) -> crate::AnnValue {
        match self.peek().clone() {
            Tk::Str(s) => { self.i += 1; crate::AnnValue::Str(s) }
            Tk::Num(n) => { self.i += 1; crate::AnnValue::Int(n) }
            Tk::Op("-") if matches!(self.peek_n(1), Tk::Num(_)) => {
                self.i += 1;
                if let Tk::Num(n) = self.bump() { crate::AnnValue::Int(-n) } else { crate::AnnValue::Int(0) }
            }
            Tk::Id(w) if w == "true" => { self.i += 1; crate::AnnValue::Bool(true) }
            Tk::Id(w) if w == "false" => { self.i += 1; crate::AnnValue::Bool(false) }
            _ => {
                let mut raw = alloc::string::String::new();
                let mut depth = 0i32;
                while !matches!(self.peek(), Tk::Eof) {
                    if self.at_op("(") { depth += 1; }
                    else if self.at_op(")") { if depth == 0 { break; } depth -= 1; }
                    else if self.at_op(",") && depth == 0 { break; }
                    match self.peek().clone() {
                        Tk::Id(w) => raw.push_str(&w),
                        Tk::Num(n) => raw.push_str(&alloc::format!("{}", n)),
                        Tk::Str(s) => { raw.push('"'); raw.push_str(&s); raw.push('"'); }
                        Tk::Op(o) => raw.push_str(o),
                        _ => {}
                    }
                    self.i += 1;
                }
                crate::AnnValue::Raw(raw)
            }
        }
    }

    fn peek(&self) -> &Tk { self.t.get(self.i).unwrap_or(&Tk::Eof) }
    fn peek_n(&self, n: usize) -> &Tk { self.t.get(self.i + n).unwrap_or(&Tk::Eof) }
    fn bump(&mut self) -> Tk { let x = self.t.get(self.i).cloned().unwrap_or(Tk::Eof); self.i += 1; x }
    fn at_op(&self, s: &str) -> bool { matches!(self.peek(), Tk::Op(o) if *o == s) }
    fn at_kw(&self, s: &str) -> bool { matches!(self.peek(), Tk::Id(w) if w == s) }
    /// True if the current token is `(` and the next token is `)` (i.e. `()`).
    fn at_op_after_parens(&self) -> bool {
        self.at_op("(") && matches!(self.peek_n(1), Tk::Op(")"))
    }
    fn eat_op(&mut self, s: &str) -> Result<(), String> {
        if self.at_op(s) { self.i += 1; Ok(()) } else { Err(alloc::format!("demo: expected `{}`", s)) }
    }
    /// Reconstruct a type expression's source text from tokens `[from, to)`.
    fn ty_text_range(&self, from: usize, to: usize) -> String {
        let mut out = String::new();
        for tk in &self.t[from.min(self.t.len())..to.min(self.t.len())] {
            match tk {
                Tk::Id(w) => out.push_str(w),
                Tk::Op(o) => {
                    if *o == "," { out.push_str(", "); } else { out.push_str(o); }
                }
                Tk::Str(s) => out.push_str(s),
                Tk::Num(n) => out.push_str(&alloc::format!("{}", n)),
                Tk::Eof => {}
            }
        }
        out
    }

    fn ident(&mut self) -> Result<String, String> {
        match self.bump() { Tk::Id(n) => Ok(n), _ => Err("demo: expected identifier".to_string()) }
    }
    fn ty(&mut self) -> Result<Ty, String> {
        match self.bump() {
            Tk::Id(w) => {
                let t = match w.as_str() {
                    "int"|"i64"|"long"|"i32"|"uint"|"number"|"num"|"Integer"|"Int"|"i"|"isize"|"usize"|"byte"|"short" | "let" => Ty::I64,
                    "float"|"double"|"f64"|"f32"|"real"|"Float"|"Double" => Ty::F64,
                    "bool"|"boolean"|"Bool" => Ty::Bool,
                    "str"|"string"|"String" => Ty::Str,
                    "char" => Ty::I32,
                    "void"|"unit"|"()" => Ty::Unit,
                    // `java.lang.Object` is an untyped reference: any reference/value assignable.
                    "Object" => Ty::Unit,
                    _ => Ty::I64, // user type / type param / unknown -> i64 handle
                };
                // Dart nullable type `T?`.
                if self.syn.dart && self.at_op("?") { self.i += 1; }
                // Kotlin qualified type `CoroutineContext.Key<*>`: consume `.Seg` parts.
                if self.syn.kotlin {
                    while self.at_op(".") && matches!(self.peek_n(1), Tk::Id(_)) { self.i += 1; let _ = self.ident(); }
                }
                // Kotlin nullable type `T?` / generic `List<T>` suffix.
                if self.syn.kotlin {
                    if self.at_op("?") { self.i += 1; }
                    if self.at_op("<") {
                        let mut depth = 0i32;
                        while !matches!(self.peek(), Tk::Eof) {
                            if self.at_op("<") { depth += 1; } else if self.at_op(">") { depth -= 1; if depth == 0 { self.i += 1; break; } }
                            self.i += 1;
                        }
                        if self.at_op("?") { self.i += 1; }
                    }
                }
                Ok(t)
            }
            _ => Err("demo: expected type".to_string()),
        }
    }

    fn parse_func(&mut self) -> Result<Func, String> {
        // Skip visibility/modifier keywords (Rust `pub fn`, Zig `export fn`, `async` etc.).
        // `export` additionally marks the function as a foreign-callable export.
        let mut is_export = false;
        let mut is_async = false;
        let mut is_suspend = false;
        let mut skipped = true;
        while skipped {
            skipped = false;
            for m in ["pub", "export", "extern", "static", "inline", "const", "async", "suspend", "unsafe", "public", "private"] {
                if m != self.syn.func_keyword && self.at_kw(m) {
                    if m == "export" { is_export = true; }
                    if m == "async" { is_async = true; }
                    if m == "suspend" { is_suspend = true; }
                    self.i += 1; skipped = true;
                }
            }
        }
        let top_async = is_async || is_suspend;
        // Forms:  `func name(params) {..}`  (func_keyword set)   or   `Type name(params) {..}`
        let (mut name, mut ret, mut params);
        let mut tparams: Vec<String> = Vec::new();
        let mut defs: Vec<Option<Expr>> = Vec::new();
        if self.syn.func_keyword != "" && self.at_kw(self.syn.func_keyword) {
            self.i += 1;
            // Kotlin generic function `fun <T> id(x: T): T` — skip the type parameter list.
            if self.syn.kotlin && self.at_op("<") {
                self.i += 1;
                while !self.at_op(">") && !matches!(self.peek(), Tk::Eof) {
                    match self.peek().clone() {
                        Tk::Id(t) => { tparams.push(t); self.i += 1; }
                        Tk::Op(",") => { self.i += 1; }
                        Tk::Op(":") => { self.i += 1; let _ = self.ty()?; }
                        _ => break,
                    }
                }
                if self.at_op(">") { self.i += 1; }
            }
            // Go method: `func (recv Type) name(params) ret {}` — receiver becomes a leading param
            // named `this`-like; calls `recv.name(...)` desugar to `name(recv, ...)`.
            let mut recv_param: Option<(String, Ty)> = None;
            // Kotlin extension function `fun Int.twice(): Int` — receiver type becomes leading
            // param named `this`.
            if self.syn.kotlin && !self.at_op("(") && matches!(self.peek(), Tk::Id(_)) && matches!(self.peek_n(1), Tk::Op(".")) {
                let rty_name = self.ident()?;
                self.i += 1; // '.'
                let rty = type_of_keyword(&rty_name).unwrap_or(Ty::I64);
                recv_param = Some((String::from("this"), rty));
            }
            if self.at_op("(") {
                self.i += 1;
                let rname = self.ident()?;      // receiver variable
                let _rty = self.ty()?;          // receiver type
                if self.at_op("*") { self.i += 1; } // pointer receiver `*P`
                self.eat_op(")")?;
                recv_param = Some((rname, Ty::I64));
            }
            name = self.ident()?;
            let (mut p, r) = self.parse_sig()?;
            defs = self.cur_defaults.clone();
            if let Some(rp) = recv_param { p.insert(0, rp); defs.insert(0, None); }
            params = p; ret = r;
            // Kotlin expression-bodied function `fun sq(x: Int): Int = x * x`.
            if self.syn.kotlin && self.at_op("=") {
                self.i += 1;
                let expr = self.expr()?;
                self.end_stmt()?;
                let body = alloc::vec![Stmt::Return(expr)];
                return Ok(Func { name, tparams, params, ret, body, is_static: false, is_export, defaults: defs.clone() });
            }
        } else {
            // Dart generic function `T id<T>(T x) { ... }` / `T id<T>(T x) => ...`: return type
            // is a (possibly type-parameter) identifier, then the name and its `<T, ...>` list.
            if self.syn.dart && matches!(self.peek(), Tk::Id(_)) && matches!(self.peek_n(1), Tk::Id(_)) && matches!(self.peek_n(2), Tk::Op("<")) {
                let rt_name = self.ident()?;
                let gname = self.ident()?;
                let mut gp: Vec<String> = Vec::new();
                if let Some(inner) = self.scan_type_args_text() {
                    for part in inner.split(',') {
                        let p = part.trim();
                        if !p.is_empty() && p != "extends" && p != "super" && !p.contains(' ') { gp.push(String::from(p)); }
                    }
                }
                let (gparams, gret) = self.parse_sig()?;
                defs = self.cur_defaults.clone();
                let mut gbody: Vec<Stmt>;
                if self.syn.dart && self.at_kw("async") {
                    self.i += 1;
                    if self.at_op("*") { self.i += 1; }
                    self.async_names.push(gname.clone());
                }
                if self.syn.dart && self.at_op("=>") {
                    self.i += 1;
                    let expr = self.expr()?;
                    self.end_stmt()?;
                    gbody = alloc::vec![Stmt::Return(expr)];
                } else {
                    if self.at_op("=") { self.i += 1; }
                    self.eat_op("{")?;
                    gbody = self.parse_block_body()?;
                }
                let gty = match rt_name.as_str() {
                    "int"|"double"|"num" => Ty::I64,
                    "String" => Ty::Str,
                    "bool" => Ty::Bool,
                    "void" => Ty::Unit,
                    _ => gret,
                };
                return Ok(Func { name: gname, tparams: gp, params: gparams, ret: gty, body: gbody, is_static: false, is_export, defaults: defs.clone() });
            }
            // Generic method type parameters: `<T> T id(T x)` / `<T, U> ...` — erased, but the
            // list must be skipped before the return type.
            if self.at_op("<") {
                let mut depth = 0i32;
                while !matches!(self.peek(), Tk::Eof) {
                    if self.at_op("<") { depth += 1; }
                    else if self.at_op(">") { depth -= 1; if depth == 0 { self.i += 1; break; } }
                    self.i += 1;
                }
            }
            // C-style: optional return type, then name, then params.
            // Generic return type `Future<int> f(...)` / `List<String> f(...)`.
            if matches!(self.peek(), Tk::Id(_)) && matches!(self.peek_n(1), Tk::Op("<")) {
                let mut j = self.i + 1;
                let mut depth = 0i32;
                while j < self.t.len() {
                    match &self.t[j] {
                        Tk::Op("<") => depth += 1,
                        Tk::Op(">") => { depth -= 1; if depth == 0 { j += 1; break; } }
                        _ => {}
                    }
                    j += 1;
                }
                if matches!(self.t.get(j), Some(Tk::Id(_))) && matches!(self.t.get(j + 1), Some(Tk::Op("("))) {
                    let t = self.ty()?;
                    if self.at_op("<") {
                        let mut d2 = 0i32;
                        while !matches!(self.peek(), Tk::Eof) {
                            if self.at_op("<") { d2 += 1; }
                            else if self.at_op(">") { d2 -= 1; if d2 == 0 { self.i += 1; break; } }
                            self.i += 1;
                        }
                    }
                    let name2 = self.ident()?;
                    let (p2, r2) = self.parse_sig()?;
                    defs = self.cur_defaults.clone();
                    params = p2; ret = t; name = name2;
                    // fall through to the suffix handling below
                    if self.syn.dart && self.at_kw("async") {
                        self.i += 1;
                        if self.at_op("*") { self.i += 1; }
                        self.async_names.push(name.clone());
                    }
                    if self.syn.dart && self.at_op("=>") {
                        self.i += 1;
                        let expr = self.expr()?;
                        self.end_stmt()?;
                        let body = alloc::vec![Stmt::Return(expr)];
                        return Ok(Func { name, tparams, params, ret, body, is_static: false, is_export, defaults: defs.clone() });
                    }
                    if self.at_op("=") { self.i += 1; }
                    self.eat_op("{")?;
                    let body = self.parse_block_body()?;
                    return Ok(Func { name, tparams, params, ret, body, is_static: false, is_export, defaults: defs.clone() });
                }
            }
            let rt = if matches!(self.peek(), Tk::Id(_)) && matches!(self.peek_n(1), Tk::Id(_)) {
                let t = self.ty()?;
                // Generic return type `Future<int>` / `List<String>` — skip the type arguments.
                if self.at_op("<") {
                    let mut depth = 0i32;
                    while !matches!(self.peek(), Tk::Eof) {
                        if self.at_op("<") { depth += 1; }
                        else if self.at_op(">") { depth -= 1; if depth == 0 { self.i += 1; break; } }
                        self.i += 1;
                    }
                }
                Some(t)
            } else { None };
            name = self.ident()?;
            // C#/Java generic method type parameters `id<T>(T x)` — skip `<...>` after the name.
            if self.at_op("<") && matches!(self.peek_n(1), Tk::Id(_)) {
                let mut depth = 0i32;
                let mut j = self.i;
                while j < self.t.len() {
                    match &self.t[j] {
                        Tk::Op("<") => depth += 1,
                        Tk::Op(">") => { depth -= 1; if depth == 0 { j += 1; break; } }
                        _ => {}
                    }
                    j += 1;
                }
                if matches!(self.t.get(j), Some(Tk::Op(o)) if *o == "(") { self.i = j; }
            }
            let (p, r) = self.parse_sig()?;
            defs = self.cur_defaults.clone();
            params = p; ret = rt.unwrap_or(r);
            // C# generic constraint clause `where T : IComparable<T>` — type parameters are erased.
            if self.at_kw("where") {
                self.i += 1;
                while !self.at_op("{") && !self.at_op(";") && !matches!(self.peek(), Tk::Eof) { self.i += 1; }
            }
        }
        // Dart `async` function modifier: mark the function for async lowering (Future result,
        // synchronized-prefix + microtask continuation for `await`).
        if self.syn.dart && self.at_kw("async") {
            self.i += 1;
            if self.at_op("*") { self.i += 1; }
            self.async_names.push(name.clone());
        }
        // Java `throws A, B` clause: skip the exception type list.
        if self.at_kw("throws") {
            self.i += 1;
            while matches!(self.peek(), Tk::Id(_)) || self.at_op(",") || self.at_op(".") { self.i += 1; }
        }
        // Dart arrow function `int add(int a, int b) => a + b;` / `void f() => print(1);`
        if self.syn.dart && self.at_op("=>") {
            self.i += 1;
            let expr = self.expr()?;
            self.end_stmt()?;
            let body = alloc::vec![Stmt::Return(expr)];
            return Ok(Func { name, tparams, params, ret, body, is_static: false, is_export, defaults: defs.clone() });
        }
        // Scala allows `def f(x): T = { body }` — an `=` before the block.
        if self.at_op("=") { self.i += 1; }
        self.eat_op("{")?;
        let mut body = self.parse_block_body()?;
        if self.syn.implicit_return {
            // Groovy/Scala style: the last expression is the function's value. Only convert when the
            // last statement is a bare expression — do NOT pop a non-expression statement (that would
            // silently drop it, e.g. a trailing `if { ... }`).
            if matches!(body.last(), Some(Stmt::ExprStmt(_))) {
                if let Some(Stmt::ExprStmt(last)) = body.pop() {
                    body.push(Stmt::Return(last));
                }
            }
        }
        // Kotlin `fun main() = expr` — direct expr body (non-brace).
        if self.syn.kotlin && self.at_op("=") {
            self.i += 1;
            let expr = self.expr()?;
            self.end_stmt()?;
            let body = alloc::vec![Stmt::Return(expr)];
            return Ok(Func { name, tparams, params, ret, body, is_static: false, is_export, defaults: defs.clone() });
        }
        if top_async { self.async_names.push(name.clone()); }
        Ok(Func { name, tparams, params, ret, body, is_static: false, is_export, defaults: defs.clone() })
    }

    /// Scan a balanced `<...>` type-argument list (current token is `<`). Returns the raw text
    /// inside the brackets (canonicalized: no spaces, nested `<>` kept) and advances past `>`.
    fn scan_type_args_text(&mut self) -> Option<String> {
        if !self.at_op("<") { return None; }
        let mut j = self.i;
        let mut depth = 0i32;
        let start = j + 1;
        while j < self.t.len() {
            match &self.t[j] {
                Tk::Op("<") => depth += 1,
                Tk::Op(">") => {
                    depth -= 1;
                    if depth == 0 { break; }
                }
                Tk::Eof => return None,
                _ => {}
            }
            j += 1;
        }
        if depth != 0 { return None; }
        let mut text = String::new();
        for k in start..j {
            match &self.t[k] {
                Tk::Op(",") => text.push(','),
                Tk::Op("<") => text.push('<'),
                Tk::Op(">") => text.push('>'),
                Tk::Id(w) => { if !text.is_empty() && !text.ends_with(',') && !text.ends_with('<') { text.push(' '); } text.push_str(w); }
                _ => {}
            }
        }
        self.i = j + 1;
        Some(text)
    }

    /// params `(a: T, b)` and optional `-> T` / `: T` return.
    fn parse_sig(&mut self) -> Result<(Vec<(String, Ty)>, Ty), String> {
        self.eat_op("(")?;
        let mut ps = Vec::new();
        self.cur_defaults.clear();
        // Dart named parameters `{int a = 1, int b = 2}`: parsed as ordinary positional params.
        let named_brace = self.syn.dart && self.at_op("{");
        if named_brace { self.i += 1; }
        if !self.at_op(")") && !(named_brace && self.at_op("}")) {
            loop {
                if self.at_op(")") || (named_brace && self.at_op("}")) { break; }
                // Kotlin `vararg xs: Int` — variadic parameter marker (packs trailing args like Java varargs).
                let mut is_vararg = false;
                if self.at_kw("vararg") { self.i += 1; is_vararg = true; }
                // `name: Type` or `Type name` or bare `name`
                let save = self.i;
                let first = self.ident()?;
                // Generic-typed parameter `List<int> xs` (Dart) / `List<T> xs` (Java host_jvm):
                // the type name is followed by `<...>` then the parameter name. Java also allows a
                // qualified generic type `Map.Entry<K,V> e`.
                if (self.syn.dart || self.syn.host_jvm) && (self.at_op("<") || (self.syn.host_jvm && self.at_op("."))) {
                    let save2 = self.i;
                    let mut type_head = first.clone();
                    if self.syn.host_jvm && self.at_op(".") {
                        while self.at_op(".") && matches!(self.peek_n(1), Tk::Id(_)) {
                            self.i += 1;
                            let seg = self.ident().unwrap_or_default();
                            type_head = seg;
                        }
                    }
                    if let Some(targs) = self.scan_type_args_text() {
                        if matches!(self.peek(), Tk::Id(_)) {
                            let pn = self.ident()?;
                            let mut pt = type_of_keyword(&first).unwrap_or(Ty::I64);
                            if matches!(first.as_str(), "List" | "Iterable" | "Set") { pt = Ty::Unit; }
                            // Remember the full declared type text (e.g. `Pointer<Char>`,
                            // `List<int>`) so the Dart emitter can track FFI pointer params.
                            self.declared_var_types.insert(pn.clone(), alloc::format!("{}<{}>", type_head, targs));
                            ps.push((pn, pt));
                            let mut def: Option<Expr> = None;
                            if self.at_op("=") { self.i += 1; def = Some(self.expr()?); }
                            self.cur_defaults.push(def);
                            if self.at_op(",") { self.i += 1; } else { break; }
                            continue;
                        }
                    }
                    self.i = save2;
                }
                if self.syn.dart && self.at_op("<") {
                    let save2 = self.i;
                    if let Some(targs) = self.scan_type_args_text() {
                        if matches!(self.peek(), Tk::Id(_)) {
                            let pn = self.ident()?;
                            let mut pt = type_of_keyword(&first).unwrap_or(Ty::I64);
                            if matches!(first.as_str(), "List" | "Iterable" | "Set") { pt = Ty::Unit; }
                            // Remember the full declared type text (e.g. `Pointer<Char>`,
                            // `List<int>`) so the Dart emitter can track FFI pointer params.
                            self.declared_var_types.insert(pn.clone(), alloc::format!("{}<{}>", first, targs));
                            ps.push((pn, pt));
                        let mut def: Option<Expr> = None;
                            if self.at_op("=") { self.i += 1; def = Some(self.expr()?); }
                            self.cur_defaults.push(def);
                            if self.at_op(",") { self.i += 1; } else { break; }
                            continue;
                        }
                    }
                    self.i = save2;
                }
                // Java varargs `int... xs` / `String... args`: the parameter becomes a list, marked
                // with a `__va` suffix so call sites pack the trailing arguments into a list.
                if is_type_keyword(&first) && (self.at_op("...") || (self.at_op("..") && matches!(self.peek_n(1), Tk::Op(".")))) {
                    if self.at_op("...") { self.i += 1; } else { self.i += 2; }
                    let n = self.ident()?;
                    ps.push((alloc::format!("{}__va", n), Ty::Unit));
                    if self.at_op(",") { self.i += 1; continue; } else { break; }
                }
                // `int[]` array type: a type keyword followed by `[` means this is `Type[] name`.
                if is_type_keyword(&first) && self.at_op("[") {
                    let mut t = Ty::I64;
                    while self.at_op("[") { self.i += 1; if self.at_op("]") { self.i += 1; } t = Ty::Unit; }
                    let n = self.ident()?;
                    ps.push((n, t));
                    if self.at_op(",") { self.i += 1; continue; } else { break; }
                }
                let (pn, pt) = if self.at_op(":") {
                    // `name: Type`
                    self.i += 1; let t = self.ty()?; (first, t)
                } else if matches!(self.peek(), Tk::Id(_)) {
                    // Two identifiers with no colon: could be `Type name` (C/Java) or `name Type`
                    // (Go). Disambiguate by whether the FIRST token is a known type keyword.
                    let first_is_type = is_type_keyword(&first)
                        || (self.syn.dart && matches!(first.chars().next(), Some(c) if c.is_uppercase()) && matches!(self.peek(), Tk::Id(_)))
                        // Java/Hosted C-family `Type name` with a capitalized reference type
                        // (`Method method`, `Class<?> cls`, `InvocationHandler h`).
                        || (self.syn.host_jvm && matches!(first.chars().next(), Some(c) if c.is_uppercase())
                            && matches!(self.peek(), Tk::Id(w) if matches!(w.chars().next(), Some(c) if c.is_lowercase())));
                    if first_is_type {
                        // `Type name` — consume an optional `[]` (array type) after the type.
                        // An array-typed parameter is a list reference (Ty::Unit), not a scalar.
                        let tname = first.clone();
                        self.i -= 1; let mut t = self.ty()?;
                        let mut is_arr = false;
                        while self.at_op("[") { self.i += 1; if self.at_op("]") { self.i += 1; } t = Ty::Unit; is_arr = true; }
                        let n = self.ident()?;
                        if self.syn.host_jvm && tname.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                            self.declared_var_types.insert(n.clone(), if is_arr { alloc::format!("{}[]", tname) } else { tname });
                        } else if self.syn.host_jvm && tname == "Object" {
                            self.declared_var_types.insert(n.clone(), String::from("Object"));
                        }
                        (n, t)
                    } else {
                        // `name Type` (Go): consume the type, name stays.
                        let t = self.ty()?; (first, t)
                    }
                } else { let _ = save; (first, Ty::I64) };
                if is_vararg {
                    ps.push((alloc::format!("{}__va", pn), Ty::Unit));
                } else {
                    ps.push((pn, pt));
                }
                // optional default value `= expr` (Kotlin/Dart default parameters)
                let mut def: Option<Expr> = None;
                if self.at_op("=") { self.i += 1; def = Some(self.expr()?); }
                self.cur_defaults.push(def);
                if self.at_op(",") { self.i += 1; } else { break; }
            }
        }
        if named_brace && self.at_op("}") { self.i += 1; }
        self.eat_op(")")?;
        // C# generic constraint `where T : IComparable<T>` right after the parameter list: it is a
        // clause on the method, not a return type — stop parse_sig before consuming it.
        let ret = if self.at_kw("where") { Ty::Unit } else if self.at_op("->") || self.at_op(":") {
            self.i += 1; self.ty()?
        } else if matches!(self.peek(), Tk::Id(w) if is_type_keyword(w) || w == "Task" || w == "Func" || w == "Action" || w == "Promise" || w == "Future") {
            // Go-style trailing return type: `func f(a int) int {` — and C#/TS generic return
            // types (`Task<int>`, `Promise<number>`, `Func<int,int>`) with `<...>` skipped.
            let t = self.ty()?;
            if self.at_op("<") {
                let mut depth = 0i32;
                while !matches!(self.peek(), Tk::Eof) {
                    if self.at_op("<") { depth += 1; }
                    else if self.at_op(">") { depth -= 1; if depth == 0 { self.i += 1; break; } }
                    self.i += 1;
                }
            }
            t
        } else { Ty::Unit };
        for (n, _) in &ps {
            if !self.cur_locals.iter().any(|l| l == n) { self.cur_locals.push(n.clone()); }
        }
        Ok((ps, ret))
    }

    /// Go `type X struct { f T; g U }`.
    fn parse_go_struct(&mut self) -> Result<StructDecl, String> {
        self.i += 1; // type
        let name = self.ident()?;
        self.i += 1; // struct
        self.eat_op("{")?;
        let mut fields = Vec::new();
        while !self.at_op("}") && !matches!(self.peek(), Tk::Eof) {
            if self.at_op(";") { self.i += 1; continue; }
            // `f T` or `f, g T`
            let mut names = alloc::vec::Vec::new();
            loop {
                let n = self.ident()?;
                // if the token after the name is `,` it is a multi-name field; else it is the type
                if self.at_op(",") { names.push(n); self.i += 1; }
                else { names.push(n); break; }
            }
            // the type follows
            let _t = self.ty()?;
            for n in names { fields.push((n, Ty::I64)); }
            if self.at_op(";") { self.i += 1; }
        }
        self.eat_op("}")?;
        Ok(StructDecl { name, tparams: Vec::new(), base: None, ifaces: Vec::new(), fields, methods: Vec::new() })
    }

    /// Kotlin `data class X(val a: T, val b: T)` — primary constructor becomes fields.
    fn parse_kotlin_data_class(&mut self) -> Result<StructDecl, String> {
        if self.at_kw("data") { self.i += 1; }
        self.i += 1; // class
        let name = self.ident()?;
        // Optional superclass `: Base()` (Kotlin) — after the primary ctor or before the body.
        let mut base: Option<String> = None;
        let mut fields = Vec::new();
        let mut methods = Vec::new();
        if self.at_op(":") && matches!(self.peek_n(1), Tk::Id(_)) {
            self.i += 1;
            base = Some(self.ident()?);
            if self.at_op("<") { let _ = self.scan_type_args_text(); }
            if self.at_op("(") { self.i += 1; if !self.at_op(")") { let _ = self.expr()?; } self.eat_op(")")?; }
        }
        let mut ctor_params: Vec<(String, Ty)> = Vec::new();
        if self.at_op("(") {
            self.i += 1;
            while !self.at_op(")") && !matches!(self.peek(), Tk::Eof) {
                // optional `val`/`var`/`private val`/`override val`
                while self.at_kw("val") || self.at_kw("var") || self.at_kw("private") || self.at_kw("public") || self.at_kw("override") { self.i += 1; }
                let fname = self.ident()?;
                if self.at_op(":") { self.i += 1; let _ = self.ty()?; }
                fields.push((fname.clone(), Ty::I64));
                ctor_params.push((fname, Ty::I64));
                if self.at_op(",") { self.i += 1; } else { break; }
            }
            self.eat_op(")")?;
        }
        // Kotlin superclass after the primary constructor: `class B(n: Int) : A(n) { ... }`.
        if base.is_none() && self.at_op(":") && matches!(self.peek_n(1), Tk::Id(_)) {
            self.i += 1;
            base = Some(self.ident()?);
            if self.at_op("(") { self.i += 1; if !self.at_op(")") { let _ = self.expr()?; } self.eat_op(")")?; }
        }
        // optional body `{ fun m() {..} / fun m() = expr / init { ... } }`
        if self.at_op("{") {
            self.i += 1;
            let mut init_body: Vec<Stmt> = Vec::new();
            while !self.at_op("}") && !matches!(self.peek(), Tk::Eof) {
                if self.at_kw("fun") {
                    self.i += 1;
                    let mname = self.ident()?;
                    let (params, ret) = self.parse_sig()?;
                    let mut body;
                    if self.at_op("=") {
                        self.i += 1;
                        let prev = core::mem::replace(&mut self.cur_fields, fields.iter().map(|(n,_)| n.clone()).collect());
                        let prev_loc = core::mem::replace(&mut self.cur_locals, params.iter().map(|(n,_)| n.clone()).collect());
                        let expr = self.expr()?;
                        self.end_stmt()?;
                        self.cur_fields = prev;
                        self.cur_locals = prev_loc;
                        body = alloc::vec![Stmt::Return(expr)];
                    } else if self.at_op("{") {
                        self.i += 1;
                        let prev = core::mem::replace(&mut self.cur_fields, fields.iter().map(|(n,_)| n.clone()).collect());
                        let prev_loc = core::mem::replace(&mut self.cur_locals, params.iter().map(|(n,_)| n.clone()).collect());
                        body = self.parse_block_body()?;
                        self.cur_fields = prev;
                        self.cur_locals = prev_loc;
                    } else {
                        body = Vec::new();
                    }
                    methods.push(Func { name: mname, tparams: Vec::new(), params, ret, body, is_static: false, is_export: false, defaults: Vec::new() });
                } else if self.at_kw("init") {
                    self.i += 1;
                    self.eat_op("{")?;
                    let prev = core::mem::replace(&mut self.cur_fields, fields.iter().map(|(n,_)| n.clone()).collect());
                    let b = self.parse_block_body()?;
                    self.cur_fields = prev;
                    init_body.extend(b);
                } else { self.i += 1; }
            }
            self.eat_op("}")?;
            if !ctor_params.is_empty() {
                let mut body: Vec<Stmt> = ctor_params.iter().map(|(n, _)| Stmt::FieldAssign(Expr::Var(String::from("this")), n.clone(), Expr::Var(n.clone()))).collect();
                body.extend(init_body);
                methods.push(Func { name: String::from("__ctor"), tparams: Vec::new(), params: ctor_params.clone(), ret: Ty::Unit, body, is_static: false, is_export: false, defaults: Vec::new() });
                // `__dtor()` -> list of component values for `val (a, b) = p` destructuring.
                let comps: Vec<Expr> = fields.iter().map(|(n, _)| Expr::Field(Box::new(Expr::Var(String::from("this"))), n.clone())).collect();
                methods.push(Func { name: String::from("__dtor"), tparams: Vec::new(), params: Vec::new(), ret: Ty::Unit, body: alloc::vec![Stmt::Return(Expr::List(comps))], is_static: false, is_export: false, defaults: Vec::new() });
                // `__copy()` -> shallow copy via constructor call with current field values.
                let mut cargs: Vec<Expr> = Vec::new();
                for (n, _) in &ctor_params {
                    cargs.push(Expr::Field(Box::new(Expr::Var(String::from("this"))), n.clone()));
                }
                methods.push(Func { name: String::from("__copy"), tparams: Vec::new(), params: Vec::new(), ret: Ty::Unit,
                    body: alloc::vec![Stmt::Return(Expr::Call(alloc::format!("__new_{}", name), cargs))], is_static: false, is_export: false, defaults: Vec::new() });
            }
        } else if !ctor_params.is_empty() {
            let body: Vec<Stmt> = ctor_params.iter().map(|(n, _)| Stmt::FieldAssign(Expr::Var(String::from("this")), n.clone(), Expr::Var(n.clone()))).collect();
            methods.push(Func { name: String::from("__ctor"), tparams: Vec::new(), params: ctor_params.clone(), ret: Ty::Unit, body, is_static: false, is_export: false, defaults: Vec::new() });
            let comps: Vec<Expr> = fields.iter().map(|(n, _)| Expr::Field(Box::new(Expr::Var(String::from("this"))), n.clone())).collect();
            methods.push(Func { name: String::from("__dtor"), tparams: Vec::new(), params: Vec::new(), ret: Ty::Unit, body: alloc::vec![Stmt::Return(Expr::List(comps))], is_static: false, is_export: false, defaults: Vec::new() });
            let mut cargs: Vec<Expr> = Vec::new();
            for (n, _) in &ctor_params {
                cargs.push(Expr::Field(Box::new(Expr::Var(String::from("this"))), n.clone()));
            }
            methods.push(Func { name: String::from("__copy"), tparams: Vec::new(), params: Vec::new(), ret: Ty::Unit,
                body: alloc::vec![Stmt::Return(Expr::Call(alloc::format!("__new_{}", name), cargs))], is_static: false, is_export: false, defaults: Vec::new() });
        }
        // Kotlin also allows the superclass after the body-less header, handled above.
        Ok(StructDecl { name, tparams: Vec::new(), base, ifaces: Vec::new(), fields, methods })
    }

    fn parse_class(&mut self) -> Result<StructDecl, String> {
        self.i += 1;
        let name = self.ident()?;
        let prev_class = core::mem::replace(&mut self.cur_class, name.clone());
        let _ = &prev_class;
        // Generic class declaration `class Box<T, U> { ... }` — skip the type parameter list.
        let mut tparams: Vec<String> = Vec::new();
        if self.at_op("<") {
            self.i += 1;
            while !self.at_op(">") && !matches!(self.peek(), Tk::Eof) {
                match self.peek().clone() {
                    Tk::Id(t) => { tparams.push(t); self.i += 1; }
                    Tk::Op(",") => { self.i += 1; }
                    _ => break,
                }
            }
            if self.at_op(">") { self.i += 1; }
        }
        // Dart `class P with M1, M2` — mixin methods are copied into the class.
        if self.syn.dart && self.at_kw("with") {
            self.i += 1;
            while matches!(self.peek(), Tk::Id(_)) {
                let m = self.ident()?;
                if let Some(mx) = self.mixins.get(&m).cloned() {
                    for f in mx { if !self.pending_mixins.iter().any(|x: &Func| x.name == f.name) { self.pending_mixins.push(f); } }
                }
                if self.at_op(",") { self.i += 1; } else { break; }
            }
        }
        // Superclass + interfaces:
        //   `extends A implements I1, I2` (Java/TS), `: A(), I1, I2` (Kotlin), `(A)` (Python/C++).
        let mut base: Option<String> = None;
        let mut ifaces: Vec<String> = Vec::new();
        let mut dart_struct_base: Option<bool> = None;
        if self.at_kw("extends") {
            self.i += 1;
            let bname = self.ident()?;
            if self.syn.dart && (bname == "Struct" || bname == "Union") {
                dart_struct_base = Some(bname == "Union");
            }
            base = Some(bname);
            if self.at_op("(") { self.i += 1; if !self.at_op(")") { let _ = self.expr()?; } self.eat_op(")")?; }
        } else if self.at_kw("implements") {
            // No superclass, only interfaces.
        } else if self.at_op(":") && matches!(self.peek_n(1), Tk::Id(_)) {
            self.i += 1;
            // Kotlin qualified supertype `: CoroutineContext.Key<MyElem>` keeps the last segment.
            let mut bname = self.ident()?;
            while self.syn.kotlin && self.at_op(".") && matches!(self.peek_n(1), Tk::Id(_)) {
                self.i += 1;
                bname = self.ident()?;
            }
            base = Some(bname);
            // Kotlin generic supertype `: ThreadContextElement<String>` / `: CoroutineDispatcher()`.
            if self.syn.kotlin && self.at_op("<") { let _ = self.scan_type_args_text(); }
            if self.at_op("(") { self.i += 1; if !self.at_op(")") { let _ = self.expr()?; } self.eat_op(")")?; }
        }
        // Interface list: `implements I1, I2`, or Kotlin's `, I1, I2` following the base.
        if self.at_kw("implements") { self.i += 1; }
        else if base.is_some() && self.at_op(",") { self.i += 1; }
        while matches!(self.peek(), Tk::Id(w) if !matches!(w.as_str(), "class" | "fun" | "sealed" | "data" | "enum" | "interface" | "object" | "companion" | "open" | "abstract" | "override" | "val" | "var" | "init")) && !self.at_op("{") {
            ifaces.push(self.ident()?);
            if self.at_op("(") { self.i += 1; if !self.at_op(")") { let _ = self.expr()?; } self.eat_op(")")?; }
            if self.at_op(",") { self.i += 1; } else { break; }
        }
        // `sealed class Shape` / marker interface without a body: allow missing `{`.
        if !self.at_op("{") {
            self.cur_class = prev_class;
            return Ok(StructDecl { name, tparams, base, ifaces, fields: Vec::new(), methods: Vec::new() });
        }
        self.eat_op("{")?;
        let prev_dsc = self.dart_struct_current.clone();
        let prev_dsu = self.dart_struct_union;
        let prev_dsf = core::mem::take(&mut self.dart_struct_fields);
        if let Some(is_union) = dart_struct_base {
            self.dart_struct_current = Some(name.clone());
            self.dart_struct_union = is_union;
        }
        let mut fields = Vec::new();
        let mut field_inits: Vec<(String, Expr)> = Vec::new();
        let mut methods = Vec::new();
        let mut static_inits: Vec<(String, Expr)> = Vec::new();
        while !self.at_op("}") {
            // Member annotations `@Name(...)` before a field/method declaration: capture them for
            // the next member (target recorded once the member name is known).
            let member_anns = self.parse_ann_uses();
            // Skip access/qualifier modifiers (public static final ...), then parse the member.
            // Remember whether `static` appeared: a static method has no `this` receiver.
            let mut is_static = false;
            let mut is_async = false;
            let mut is_sync = false;
            let mut skipped = true;
            while skipped {
                skipped = false;
                for m in ["public", "private", "protected", "static", "final", "abstract", "override", "virtual", "internal", "sealed", "open", "async", "event", "delegate", "synchronized"] {
                    if self.at_kw(m) {
                        if m == "static" { is_static = true; }
                        if m == "async" { is_async = true; }
                        if m == "synchronized" { is_sync = true; }
                        self.i += 1; skipped = true;
                    }
                }
                if self.at_op(":") { self.i += 1; skipped = true; }
            }
            if self.at_kw("delegate") {
                while !self.at_op(";") && !matches!(self.peek(), Tk::Eof) { self.i += 1; }
                if self.at_op(";") { self.i += 1; }
                continue;
            }
            if self.at_op(";") { self.i += 1; continue; }
            if self.at_op("}") { break; }
            // Dart FFI Struct/Union field: `@Int32() external int x;` (the annotation was already
            // consumed into `member_anns` above).
            if self.dart_struct_current.is_some() && self.at_kw("external") {
                self.i += 1;
                // type name (possibly `int` / `double` / `Pointer<...>` / `Array<...>`)
                let tyn = self.ident().unwrap_or_default();
                let mut targ = String::new();
                if self.at_op("<") {
                    let mut depth = 0i32;
                    while !matches!(self.peek(), Tk::Eof) {
                        if self.at_op("<") {
                            depth += 1;
                            if depth > 1 { targ.push('<'); }
                        } else if self.at_op(">") {
                            depth -= 1;
                            if depth == 0 { self.i += 1; break; }
                            targ.push('>');
                        } else if depth >= 1 {
                            if let Tk::Id(x) = self.peek().clone() {
                                if depth > 1 || targ.is_empty() || targ.ends_with('<') { targ.push_str(&x); }
                                else { targ.push(' '); targ.push_str(&x); }
                            }
                        }
                        self.i += 1;
                    }
                }
                // field name: may be a keyword token (`external int big;` parsed `big` as ident)
                let fname = self.ident().unwrap_or_default();
                if self.at_op(";") { self.i += 1; }
                let prim = |name: &str| -> Option<&'static str> {
                    Some(match name {
                        "Int8" => "i8", "Uint8" => "u8", "Int16" => "i16", "Uint16" => "u16",
                        "Int32" => "i32", "Uint32" => "u32", "Int64" => "i64", "Uint64" => "u64",
                        "Float" => "f32", "Double" => "f64", _ => return None,
                    })
                };
                // `@Array(N) external Array<T> field;` — fixed-size inline array of T.
                let arr_n: Option<i64> = member_anns.iter().find(|(an, _)| an == "Array").and_then(|(_, vals)| {
                    vals.iter().find_map(|(k, v)| if k == "value" { if let crate::AnnValue::Int(n) = v { Some(*n) } else { None } } else { None })
                });
                let kind = if let Some(n) = arr_n {
                    let ek = if let Some(p) = targ.strip_prefix("Pointer<").and_then(|x| x.strip_suffix('>')) {
                        if p.is_empty() { String::from("ptr") } else { alloc::format!("ptr:{}", p) }
                    } else if let Some(s) = prim(&targ) { s.to_string() } else { alloc::format!("struct:{}", targ) };
                    alloc::format!("array:{}:{}", n.max(0), ek)
                } else if tyn == "Pointer" {
                    // `external Pointer<T> next;` — a native pointer field (8 bytes); remember the
                    // pointee type so `.value` / `.ref` / `.elementAt` resolve through the field.
                    if targ.is_empty() { String::from("ptr") } else { alloc::format!("ptr:{}", targ) }
                } else if let Some(k) = member_anns.iter().find_map(|(an, _)| prim(an)) {
                    k.to_string()
                } else if tyn == "double" {
                    String::from("f64")
                } else if tyn == "int" {
                    String::from("i64")
                } else {
                    // Nested struct field: `external Inner inner;`
                    alloc::format!("struct:{}", tyn)
                };
                self.dart_struct_fields.push((fname.clone(), kind.clone()));
                fields.push((fname.clone(), if kind == "f64" || kind == "f32" { Ty::F64 } else { Ty::I64 }));
                continue;
            }
            // JS/TS class method `name(params) { ... }` (no `function` keyword; not Dart `P(this.x);`).
            if self.syn.memory == MemoryModel::Dynamic && !self.syn.dart && matches!(self.peek(), Tk::Id(_)) && matches!(self.peek_n(1), Tk::Op("(")) {
                let mname = self.ident()?;
                let (params, ret) = self.parse_sig()?;
                self.eat_op("{")?;
                let prev_cf = core::mem::replace(&mut self.cur_fields, fields.iter().map(|(n, _t): &(String, Ty)| n.clone()).collect());
                let prev_loc = core::mem::replace(&mut self.cur_locals, params.iter().map(|(n, _)| n.clone()).collect());
                self.in_method = true;
                let body = self.parse_block_body()?;
                self.in_method = false;
                self.cur_fields = prev_cf;
                self.cur_locals = prev_loc;
                let real_name = if mname == "constructor" { String::from("__ctor") } else { mname.clone() };
                self.fn_names.insert(mname.clone());
                methods.push(Func { name: real_name, tparams: Vec::new(), params, ret, body, is_static, is_export: false, defaults: Vec::new() });
                let _ = ret;
                continue;
            }
            // Kotlin `lateinit var x: T` — strip `lateinit` then fall into the property branch.
            if self.syn.kotlin && self.at_kw("lateinit") {
                self.i += 1;
            }
            // Kotlin class-body property `var x: Int = 0` / `val y: Int` / `lateinit var z: String`,
            // with optional custom `get()` / `set(v)` accessors.
            if self.syn.kotlin && (self.at_kw("val") || self.at_kw("var")) {
                self.i += 1;
                let pname = self.ident()?;
                let mut pty: Option<String> = None;
                if self.at_op(":") {
                    self.i += 1;
                    let ts = self.i;
                    let _ = self.ty()?;
                    // Record the declared property type text (e.g. `ThreadLocal<String>`) so the
                    // emitter can dispatch methods on bare field references.
                    let mut txt = String::new();
                    for tk in &self.t[ts..self.i] {
                        match tk {
                            Tk::Id(w) => { if !txt.is_empty() && !txt.ends_with('<') && !txt.ends_with(',') { txt.push(' '); } txt.push_str(w); }
                            Tk::Op(o) => txt.push_str(o),
                            _ => {}
                        }
                    }
                    if !txt.is_empty() { pty = Some(txt); }
                }
                let init = if self.at_op("=") { self.i += 1; self.expr()? } else { Expr::Int(0) };
                if self.syn.host_jvm && !self.cur_class.is_empty() {
                    let cls_ty = pty.clone().or_else(|| match &init {
                        Expr::Call(n, _) if n.starts_with("__new_") => {
                            Some(n.strip_prefix("__new_").unwrap_or(n).to_string())
                        }
                        Expr::Call(n, _) if n.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) => Some(n.clone()),
                        Expr::Var(v) => self.declared_var_types.get(v).cloned(),
                        _ => None,
                    });
                    if let Some(t) = cls_ty {
                        self.declared_var_types.insert(alloc::format!("field:{}.{}", self.cur_class, pname), t);
                    }
                }
                let mut getter: Option<Vec<Stmt>> = None;
                let mut setter: Option<(String, Vec<Stmt>)> = None;
                loop {
                    if self.at_kw("get") && matches!(self.peek_n(1), Tk::Op("(")) {
                        self.i += 1;
                        self.eat_op("(")?; self.eat_op(")")?;
                        if self.at_op("=") { self.i += 1; let e = self.expr()?; getter = Some(alloc::vec![Stmt::Return(e)]); }
                        else if self.at_op("{") { self.i += 1; getter = Some(self.parse_block_body()?); }
                        let _ = self.end_stmt();
                        continue;
                    }
                    if self.at_kw("set") && matches!(self.peek_n(1), Tk::Op("(")) {
                        self.i += 1;
                        self.eat_op("(")?;
                        let vname = self.ident()?;
                        self.eat_op(")")?;
                        let prev_loc = core::mem::replace(&mut self.cur_locals, alloc::vec![vname.clone()]);
                        if self.at_op("=") { self.i += 1; let e = self.expr()?; setter = Some((vname.clone(), alloc::vec![Stmt::FieldAssign(Expr::Var(String::from("this")), pname.clone(), e)])); }
                        else if self.at_op("{") { self.i += 1; let b = self.parse_block_body()?; setter = Some((vname.clone(), b)); }
                        self.cur_locals = prev_loc;
                        let _ = self.end_stmt();
                        continue;
                    }
                    break;
                }
                let _ = self.end_stmt();
                // Kotlin `field` keyword refers to the backing property.
                fn subst_field(e: &mut Expr, pname: &str) {
                    match e {
                        Expr::Var(n) if n == "field" => { *e = Expr::Field(Box::new(Expr::Var(String::from("this"))), pname.to_string()); }
                        Expr::Bin(_, a, b) => { subst_field(a, pname); subst_field(b, pname); }
                        Expr::Neg(a) | Expr::Not(a) => subst_field(a, pname),
                        Expr::Call(_, a) => for x in a { subst_field(x, pname); },
                        Expr::Method(r, _, a) => { subst_field(r, pname); for x in a { subst_field(x, pname); } }
                        Expr::Index(a, b) => { subst_field(a, pname); subst_field(b, pname); }
                        Expr::Field(a, _) => subst_field(a, pname),
                        _ => {}
                    }
                }
                fn subst_field_stmts(b: &mut Vec<Stmt>, pname: &str) {
                    for st in b.iter_mut() {
                        match st {
                            Stmt::FieldAssign(a, f, v) if f == "field" => { *a = Expr::Var(String::from("this")); subst_field(v, pname); }
                            Stmt::Assign(n, v) if n == "field" => {
                                subst_field(v, pname);
                                let val = core::mem::replace(v, Expr::Int(0));
                                *st = Stmt::FieldAssign(Expr::Var(String::from("this")), pname.to_string(), val);
                            }
                            Stmt::ExprStmt(e) | Stmt::Return(e) => subst_field(e, pname),
                            Stmt::Assign(_, e) => subst_field(e, pname),
                            _ => {}
                        }
                    }
                }
                if let Some(ref mut g) = getter { subst_field_stmts(g, &pname); }
                if let Some((_, ref mut st)) = setter { subst_field_stmts(st, &pname); }
                fields.push((pname.clone(), Ty::I64));
                field_inits.push((pname.clone(), init));
                if let Some(g) = getter {
                    methods.push(Func { name: alloc::format!("__get_{}", pname), tparams: Vec::new(), params: Vec::new(), ret: Ty::I64, body: g, is_static: false, is_export: false, defaults: Vec::new() });
                }
                if let Some((vname, mut stb)) = setter {
                    subst_field_stmts(&mut stb, &pname);
                    methods.push(Func { name: alloc::format!("__set_{}", pname), tparams: Vec::new(), params: alloc::vec![(vname, Ty::I64)], ret: Ty::Unit, body: stb, is_static: false, is_export: false, defaults: Vec::new() });
                    continue;
                }
                continue;
            }
            // Kotlin `init { ... }` instance initializer block.
            if self.syn.kotlin && self.at_kw("init") && matches!(self.peek_n(1), Tk::Op("{")) {
                self.i += 2;
                let prev_cf = core::mem::replace(&mut self.cur_fields, fields.iter().map(|(n, _t): &(String, Ty)| n.clone()).collect());
                let prev_loc = core::mem::replace(&mut self.cur_locals, Vec::new());
                self.in_method = true;
                let b = self.parse_block_body()?;
                self.in_method = false;
                self.cur_fields = prev_cf;
                self.cur_locals = prev_loc;
                methods.push(Func { name: String::from("__init"), tparams: Vec::new(), params: Vec::new(), ret: Ty::Unit, body: b, is_static: false, is_export: false, defaults: Vec::new() });
                continue;
            }
            // Java static initializer block: `static { v = 42; }` — emitted as a static method
            // `__static_init` that the entry function calls before user code.
            if is_static && self.at_op("{") {
                self.i += 1;
                let prev_cf = core::mem::replace(&mut self.cur_fields, fields.iter().map(|(n, _t): &(String, Ty)| n.clone()).collect());
                let body = self.parse_block_body()?;
                self.cur_fields = prev_cf;
                methods.push(Func { name: String::from("__static_init"), tparams: Vec::new(), params: Vec::new(), ret: Ty::Unit, body, is_static: true, is_export: false, defaults: Vec::new() });
                continue;
            }
            // C# property: `Type Name { get { ... } set { ... } }` — expose as a field plus
            // synthetic `get_Name`/`set_Name` methods and rewrite uses to them.
            {
                let save_prop = self.i;
                if matches!(self.peek(), Tk::Id(_)) {
                    // tentative: type ident then ident then `{`
                    let mut j = self.i + 2;
                    if matches!(self.t.get(self.i + 1), Some(Tk::Id(_))) && matches!(self.t.get(j), Some(Tk::Op("{"))) {
                        // look past balanced braces for `get`/`set` accessors
                        let mut depth = 0i32;
                        let mut saw_acc = false;
                        while j < self.t.len() {
                            match &self.t[j] {
                                Tk::Op("{") => depth += 1,
                                Tk::Op("}") => { depth -= 1; if depth == 0 { break; } }
                                Tk::Id(w) if depth == 1 && (w == "get" || w == "set") => saw_acc = true,
                                _ => {}
                            }
                            j += 1;
                        }
                        if saw_acc {
                            let _ty = self.ty()?;
                            let pname = self.ident()?;
                            self.eat_op("{")?;
                            let mut get_body: Option<Vec<Stmt>> = None;
                            let mut set_body: Option<Vec<Stmt>> = None;
                            let mut auto_get = false;
                            let mut auto_set = false;
                            while !self.at_op("}") && !matches!(self.peek(), Tk::Eof) {
                                if self.at_kw("get") || self.at_kw("set") {
                                    let is_get = self.at_kw("get");
                                    self.i += 1;
                                    if self.at_op(";") {
                                        // C# auto-property `get;` / `set;`
                                        self.i += 1;
                                        if is_get { auto_get = true; } else { auto_set = true; }
                                        continue;
                                    }
                                    self.eat_op("{")?;
                                    let prev_cf = core::mem::replace(&mut self.cur_fields, fields.iter().map(|(n, _t): &(String, Ty)| n.clone()).collect());
                                    let b = self.parse_block_body()?;
                                    self.cur_fields = prev_cf;
                                    if is_get { get_body = Some(b); } else { set_body = Some(b); }
                                } else { self.i += 1; }
                            }
                            if auto_get && get_body.is_none() {
                                get_body = Some(alloc::vec![Stmt::Return(Expr::Field(Box::new(Expr::Var(String::from("this"))), pname.clone()))]);
                            }
                            if auto_set && set_body.is_none() {
                                set_body = Some(alloc::vec![Stmt::FieldAssign(Expr::Var(String::from("this")), pname.clone(), Expr::Var(String::from("value")))]);
                            }
                            self.eat_op("}")?;
                            fields.push((pname.clone(), Ty::I64));
                            if let Some(g) = get_body {
                                methods.push(Func { name: alloc::format!("get_{}", pname), tparams: Vec::new(), params: Vec::new(), ret: Ty::I64, body: g, is_static, is_export: false, defaults: Vec::new() });
                            }
                            if let Some(sb) = set_body {
                                methods.push(Func { name: alloc::format!("set_{}", pname), tparams: Vec::new(), params: alloc::vec![(String::from("value"), Ty::I64)], ret: Ty::Unit, body: sb, is_static, is_export: false, defaults: Vec::new() });
                            }
                            continue;
                        }
                    }
                }
                self.i = save_prop;
            }
            // Constructor: `ClassName(params) { body }` — a bare identifier (not a type keyword)
            // immediately followed by `(`, named after the class. Dart also allows
            // `P(this.x, this.y);` / `P(this.x) { ... }` field-initializing parameters.
            if matches!(self.peek(), Tk::Id(w) if (w.as_str() == name.as_str() || w == "constructor") && !is_type_keyword(w))
                && matches!(self.peek_n(1), Tk::Op(o) if &**o == "(") {
                self.i += 1; // class name
                let mut params: Vec<(String, Ty)> = Vec::new();
                let mut this_inits: Vec<String> = Vec::new();
                self.eat_op("(")?;
                if !self.at_op(")") {
                    loop {
                        if self.at_op(")") { break; }
                        if self.at_kw("this") && matches!(self.peek_n(1), Tk::Op(".")) {
                            self.i += 2;
                            let fnm = self.ident()?;
                            this_inits.push(fnm.clone());
                            if !fields.iter().any(|(n, _)| n == &fnm) { fields.push((fnm.clone(), Ty::I64)); }
                            params.push((fnm, Ty::I64));
                        } else {
                            let save = self.i;
                            let first = self.ident()?;
                            let (pn, pt) = if self.at_op(":") {
                                self.i += 1; let t = self.ty()?; (first, t)
                            } else if matches!(self.peek(), Tk::Id(_)) && is_type_keyword(&first) {
                                self.i -= 1; let t = self.ty()?; let n = self.ident()?; (n, t)
                            } else { let _ = save; (first, Ty::I64) };
                            params.push((pn, pt));
                        }
                        if self.at_op(",") { self.i += 1; } else { break; }
                    }
                }
                self.eat_op(")")?;
                // Dart initializer list `: super(args)` — skip (super constructor call).
                if self.at_op(":") {
                    self.i += 1;
                    if self.at_kw("super") { self.i += 1; }
                    if self.at_op("(") { let mut d = 0i32; while !matches!(self.peek(), Tk::Eof) { if self.at_op("(") { d += 1; } else if self.at_op(")") { d -= 1; if d == 0 { self.i += 1; break; } } self.i += 1; } }
                }
                let mut body: Vec<Stmt> = this_inits.iter().map(|f| Stmt::FieldAssign(Expr::Var(String::from("this")), f.clone(), Expr::Var(f.clone()))).collect();
                if self.at_op(";") {
                    self.i += 1;
                } else if self.at_op("{") {
                    self.i += 1;
                    let prev: alloc::vec::Vec<String> = core::mem::replace(&mut self.cur_fields, fields.iter().map(|(n, _t): &(String, Ty)| n.clone()).collect());
                    let prev_loc = core::mem::replace(&mut self.cur_locals, params.iter().map(|(n, _)| n.clone()).collect());
                    let b = self.parse_block_body()?;
                    self.cur_fields = prev;
                    self.cur_locals = prev_loc;
                    body.extend(b);
                }
                // Stored as a method named `__ctor` (distinct from fields/methods).
                methods.push(Func { name: String::from("__ctor"), tparams: Vec::new(), params, ret: Ty::Unit, body, is_static: false, is_export: false, defaults: Vec::new() });
                continue;
            }
            // JS/TS class field: `name = expr;` or `name;` (no leading type keyword), including
            // `this.x = ...` assignments in constructors (handled here as an initializer).
            if matches!(self.peek(), Tk::Id(w) if !is_type_keyword(w))
                && matches!(self.peek_n(1), Tk::Op(o) if &**o == "=" || &**o == ";" || &**o == "(")
            {
                // Could be a JS method `m(...) {}` or a field `x = e;`.
                let nm = self.ident()?;
                if self.at_op("(") {
                    // JS/TS method without return type: `m(params) { body }`
                    let (params, _ret) = self.parse_sig()?;
                    if self.at_op(":") { self.i += 1; let _ = self.ty()?; }
                    self.eat_op("{")?;
                    let prev = core::mem::replace(&mut self.cur_fields, fields.iter().map(|(n, _t): &(String, Ty)| n.clone()).collect());
                    let body = self.parse_block_body()?;
                    self.cur_fields = prev;
                    methods.push(Func { name: nm, tparams: Vec::new(), params, ret: Ty::I64, body, is_static: false, is_export: false, defaults: Vec::new() });
                    continue;
                }
                let mut init = Expr::Int(0);
                if self.at_op("=") {
                    self.i += 1;
                    init = self.expr()?;
                }
                if self.at_op(";") { self.i += 1; }
                // Store as a field plus a synthetic `__fieldinit` method body entry: the class
                // initializer runs at construction. Keep the initializer expression in a field
                // initializer list on the StructDecl (see `field_inits`).
                fields.push((nm.clone(), Ty::I64));
                field_inits.push((nm, init));
                continue;
            }
            // member: Type name ( `(` => method, else field )
            let save = self.i;
            // Generic method type params: `<T> T f(T x)` inside a class — skipped (erased).
            if self.at_op("<") {
                let mut depth = 0i32;
                while !matches!(self.peek(), Tk::Eof) {
                    if self.at_op("<") { depth += 1; }
                    else if self.at_op(">") { depth -= 1; if depth == 0 { self.i += 1; break; } }
                    self.i += 1;
                }
            }
            // Kotlin member function modifiers: `operator fun plus` / `infix fun` / `suspend fun`.
            while self.syn.kotlin && matches!(self.peek(), Tk::Id(w) if matches!(w.as_str(), "operator" | "infix" | "suspend" | "inline" | "tailrec" | "lateinit")) {
                self.i += 1;
            }
            // Kotlin member function `fun m(...) : T { ... }` / `fun m() = expr` inside a class.
            if self.syn.kotlin && self.at_kw("fun") {
                self.i += 1;
                if self.at_op("<") {
                    let mut depth = 0i32;
                    while !matches!(self.peek(), Tk::Eof) {
                        if self.at_op("<") { depth += 1; } else if self.at_op(">") { depth -= 1; if depth == 0 { self.i += 1; break; } }
                        self.i += 1;
                    }
                }
                let mname = self.ident()?;
                let (params, ret) = self.parse_sig()?;
                let mut body = Vec::new();
                if self.at_op("=") {
                    self.i += 1;
                    let prev_cf = core::mem::replace(&mut self.cur_fields, fields.iter().map(|(n, _t): &(String, Ty)| n.clone()).collect());
                    let prev_loc = core::mem::replace(&mut self.cur_locals, params.iter().map(|(n, _)| n.clone()).collect());
                    let expr = self.expr()?;
                    self.end_stmt()?;
                    self.cur_fields = prev_cf;
                    self.cur_locals = prev_loc;
                    body = alloc::vec![Stmt::Return(expr)];
                } else if self.at_op("{") {
                    self.i += 1;
                    let prev_cf = core::mem::replace(&mut self.cur_fields, fields.iter().map(|(n, _t): &(String, Ty)| n.clone()).collect());
                    let prev_loc = core::mem::replace(&mut self.cur_locals, params.iter().map(|(n, _)| n.clone()).collect());
                    body = self.parse_block_body()?;
                    self.cur_fields = prev_cf;
                    self.cur_locals = prev_loc;
                } else {
                    // Abstract/interface declaration: `fun f(): Int` with no body.
                    if self.at_op(";") { self.i += 1; }
                }
                methods.push(Func { name: mname, tparams: Vec::new(), params, ret, body, is_static, is_export: false, defaults: Vec::new() });
                continue;
            }
            // Kotlin `companion object { ... }` — its members become static methods of the class.
            if self.syn.kotlin && self.at_kw("companion") {
                self.i += 1;
                if self.at_kw("object") { self.i += 1; }
                if self.at_op("{") {
                    self.i += 1;
                    let prev_cf = core::mem::replace(&mut self.cur_fields, fields.iter().map(|(n, _t): &(String, Ty)| n.clone()).collect());
                    let mut inner = self.parse_companion_body(&name, &mut fields)?;
                    self.cur_fields = prev_cf;
                    methods.append(&mut inner);
                }
                continue;
            }
            let ty_start = self.i;
            let mt = self.ty()?;
            // Generic return/field type in a member: `Task<int> f()`, `List<String> xs;`
            if self.at_op("<") {
                let mut depth = 0i32;
                while !matches!(self.peek(), Tk::Eof) {
                    if self.at_op("<") { depth += 1; }
                    else if self.at_op(">") {
                        depth -= 1;
                        if depth == 0 { self.i += 1; break; }
                    }
                    self.i += 1;
                }
            }
            // Java/C# array-typed field: `int[] xs;` / `String[][] m;` — skip the `[]` suffix.
            while self.at_op("[") {
                self.i += 1;
                if self.at_op("]") { self.i += 1; }
            }
            let ty_text = self.ty_text_range(ty_start, self.i);
            let mname = self.ident()?;
            if self.at_op("<") && matches!(self.peek_n(1), Tk::Id(_)) {
                let mut depth = 0i32;
                let mut j = self.i;
                while j < self.t.len() {
                    match &self.t[j] {
                        Tk::Op("<") => depth += 1,
                        Tk::Op(">") => { depth -= 1; if depth == 0 { j += 1; break; } }
                        _ => {}
                    }
                    j += 1;
                }
                if matches!(self.t.get(j), Some(Tk::Op(o)) if *o == "(") { self.i = j; }
            }
            if self.at_op("(") {
                if self.syn.host_jvm && !ty_text.is_empty() {
                    self.declared_var_types.insert(alloc::format!("method:{}.{}", name, mname), ty_text.clone());
                }
                let (params, ret) = self.parse_sig()?;
                if is_async { self.async_names.push(alloc::format!("{}__{}", name, mname)); }
                // C# generic constraint clause `where T : IComparable<T>` on a member method.
                if self.at_kw("where") {
                    self.i += 1;
                    while !self.at_op("{") && !self.at_op(";") && !matches!(self.peek(), Tk::Eof) { self.i += 1; }
                }
                // Java `throws A, B` on a member method.
                if self.at_kw("throws") {
                    self.i += 1;
                    while matches!(self.peek(), Tk::Id(_)) || self.at_op(",") || self.at_op(".") { self.i += 1; }
                }
                // Dart arrow member method `int twice() => x * 2;`
                if self.syn.dart && self.at_op("=>") {
                    self.i += 1;
                    let prev_cf = core::mem::replace(&mut self.cur_fields, fields.iter().map(|(n, _t): &(String, Ty)| n.clone()).collect());
                    let prev_loc = core::mem::replace(&mut self.cur_locals, params.iter().map(|(n, _)| n.clone()).collect());
                    let expr = self.expr()?;
                    self.end_stmt()?;
                    self.cur_fields = prev_cf;
                    self.cur_locals = prev_loc;
                    let body = alloc::vec![Stmt::Return(expr)];
                    self.fn_names.insert(mname.clone());
                methods.push(Func { name: mname, tparams: Vec::new(), params, ret: if ret == Ty::Unit { mt } else { ret }, body, is_static, is_export: false, defaults: Vec::new() });
                    continue;
                }
                // Scala member methods: `def f(x): T = { body }` — consume a `=` before `{`.
                if self.at_op("=") { self.i += 1; }
                // Abstract declaration (interface): `Type a();` / `fun a(): T` with no body.
                if !self.at_op("{") {
                    if self.at_op(";") { self.i += 1; }
                    for (an, vals) in member_anns.clone() { self.ann_uses.push(crate::AnnUse { target: alloc::format!("method:{}.{}", name, mname), name: an, values: vals }); }
                    methods.push(Func { name: mname, tparams: Vec::new(), params, ret: if ret == Ty::Unit { mt } else { ret }, body: Vec::new(), is_static, is_export: false, defaults: Vec::new() });
                    continue;
                }
                self.eat_op("{")?;
                self.in_method = true;
                self.cur_locals.clear();
                let prev_cf = core::mem::replace(&mut self.cur_fields, fields.iter().map(|(n, _t): &(String, Ty)| n.clone()).collect());
                let mut body = self.parse_block_body()?;
                self.cur_fields = prev_cf;
                self.in_method = false;
                self.fn_names.insert(mname.clone());
                // Groovy/Scala: a member method's trailing expression is its return value.
                if self.syn.implicit_return && matches!(body.last(), Some(Stmt::ExprStmt(_))) {
                    if let Some(Stmt::ExprStmt(last)) = body.pop() { body.push(Stmt::Return(last)); }
                }
                for (an, vals) in member_anns { self.ann_uses.push(crate::AnnUse { target: alloc::format!("method:{}.{}", name, mname), name: an, values: vals }); }
                // Java `synchronized` method: hold a monitor for the whole body (`this` for an
                // instance method, the per-program class lock for a static method). The body is
                // inlined between monitor-enter and monitor-exit; returns exit first.
                if is_sync {
                    let (enter, exit) = if is_static {
                        (Expr::Call(String::from("__monitor_enter_class"), Vec::new()), Expr::Call(String::from("__monitor_exit_class"), Vec::new()))
                    } else {
                        (Expr::Call(String::from("__monitor_enter"), alloc::vec![Expr::Var(String::from("this"))]),
                         Expr::Call(String::from("__monitor_exit"), alloc::vec![Expr::Var(String::from("this"))]))
                    };
                    let mut inner = sync_rewrite_returns(body, exit.clone());
                    let mut blk = alloc::vec![Stmt::ExprStmt(enter)];
                    blk.append(&mut inner);
                    blk.push(Stmt::ExprStmt(exit));
                    body = alloc::vec![Stmt::Block(blk)];
                }
                methods.push(Func { name: mname, tparams: Vec::new(), params, ret: if ret == Ty::Unit { mt } else { ret }, body, is_static, is_export: false, defaults: Vec::new() });
            } else {
                for (an, vals) in member_anns { self.ann_uses.push(crate::AnnUse { target: alloc::format!("field:{}.{}", name, mname), name: an, values: vals }); }
                fields.push((mname.clone(), mt));
                if self.syn.host_jvm && !ty_text.is_empty() {
                    self.declared_var_types.insert(alloc::format!("field:{}.{}", name, mname), ty_text.clone());
                }
                if is_static { self.static_fields.push((name.clone(), mname.clone())); }
                if self.at_op("=") {
                    self.i += 1;
                    let init = self.expr()?;
                    if is_static { static_inits.push((mname.clone(), init)); } else { field_inits.push((mname.clone(), init)); }
                }
                if self.at_op(";") { self.i += 1; }
                let _ = save;
            }
        }
        self.eat_op("}")?;
        if self.at_op(";") { self.i += 1; }
        if !field_inits.is_empty() {
            // Field initializers run at construction: synthesize a `__fieldinit` method that the
            // emitter calls right after object allocation (before any explicit `__ctor`).
            let body: Vec<Stmt> = field_inits.into_iter().map(|(n, e)| {
                Stmt::FieldAssign(Expr::Var(String::from("this")), n, e)
            }).collect();
            methods.push(Func { name: String::from("__fieldinit"), tparams: Vec::new(), params: Vec::new(), ret: Ty::Unit, body, is_static: false, is_export: false, defaults: Vec::new() });
        }
        if !static_inits.is_empty() {
            let mut body: Vec<Stmt> = methods.iter().find(|m| m.name == "__static_init").map(|m| m.body.clone()).unwrap_or_default();
            for (n, e) in static_inits { body.push(Stmt::FieldAssign(Expr::Var(String::from("this")), n, e)); }
            if let Some(m) = methods.iter_mut().find(|m| m.name == "__static_init") { m.body = body; }
            else { methods.push(Func { name: String::from("__static_init"), tparams: Vec::new(), params: Vec::new(), ret: Ty::Unit, body, is_static: true, is_export: false, defaults: Vec::new() }); }
        }
        // Generic field types (`T v;`): a field declared with a type parameter is a value slot.
        self.cur_class = prev_class;
        if let Some(_) = dart_struct_base {
            let layout = core::mem::take(&mut self.dart_struct_fields);
            self.dart_structs.insert(name.clone(), (self.dart_struct_union, layout));
            // FFI struct fields are accessed only through `.ref`; do not emit them as normal
            // object fields (their memory lives in native buffers).
            fields.retain(|(n, _)| n == "__native_ptr");
            self.dart_struct_fields = prev_dsf;
        }
        self.dart_struct_current = prev_dsc;
        self.dart_struct_union = prev_dsu;
        for f in self.pending_mixins.drain(..) {
            if !methods.iter().any(|x| x.name == f.name) { methods.push(f); }
        }
        Ok(StructDecl { name, tparams, base, ifaces, fields, methods })
    }

    /// Parse the body of a Kotlin `companion object { fun f() ... }`: its functions become static
    /// methods of the enclosing class.
    fn parse_companion_body(&mut self, cls: &str, fields: &mut Vec<(String, Ty)>) -> Result<Vec<Func>, String> {
        let mut out = Vec::new();
        while !self.at_op("}") && !matches!(self.peek(), Tk::Eof) {
            while self.at_kw("public") || self.at_kw("private") || self.at_kw("override") || self.at_kw("open") || self.at_kw("final") { self.i += 1; }
            if self.at_op(";") { self.i += 1; continue; }
            if self.at_kw("fun") {
                self.i += 1;
                let mname = self.ident()?;
                let (params, ret) = self.parse_sig()?;
                let body = if self.at_op("=") {
                    self.i += 1;
                    let expr = self.expr()?;
                    let _ = self.end_stmt();
                    alloc::vec![Stmt::Return(expr)]
                } else if self.at_op("{") {
                    self.i += 1;
                    self.parse_block_body()?
                } else { Vec::new() };
                out.push(Func { name: mname, tparams: Vec::new(), params, ret, body, is_static: true, is_export: false, defaults: Vec::new() });
                continue;
            }
            if self.at_op("}") { break; }
            // Kotlin `const val N = 42` / `val N = 42` inside companion object -> static method N().
            if self.at_kw("const") || self.at_kw("val") || self.at_kw("var") {
                while self.at_kw("const") || self.at_kw("val") || self.at_kw("var") || self.at_kw("private") || self.at_kw("public") { self.i += 1; }
                let nm = self.ident()?;
                if self.at_op(":") { self.i += 1; let _ = self.ty()?; }
                let e = if self.at_op("=") { self.i += 1; self.expr()? } else { Expr::Int(0) };
                let _ = self.end_stmt();
                out.push(Func { name: nm, tparams: Vec::new(), params: Vec::new(), ret: Ty::I64, body: alloc::vec![Stmt::Return(e)], is_static: true, is_export: false, defaults: Vec::new() });
                continue;
            }
            // field / property inside companion: skip for now
            if matches!(self.peek(), Tk::Id(_)) && matches!(self.peek_n(1), Tk::Id(_)) {
                self.i += 1;
                let nm = self.ident()?;
                fields.push((nm.clone(), Ty::I64));
                if self.at_op("=") { self.i += 1; let _ = self.expr()?; }
                let _ = self.end_stmt();
            } else { self.i += 1; }
        }
        self.eat_op("}")?;
        let _ = cls;
        Ok(out)
    }

    /// Java `record P(int x, int y) { ... }`.
    fn parse_java_record(&mut self) -> Result<StructDecl, String> {
        self.i += 1; // record
        let name = self.ident()?;
        self.eat_op("(")?;
        let mut fields: Vec<(String, Ty)> = Vec::new();
        let mut assigns: Vec<Stmt> = Vec::new();
        while !self.at_op(")") && !matches!(self.peek(), Tk::Eof) {
            let t = self.ty()?;
            let fname = self.ident()?;
            fields.push((fname.clone(), t));
            assigns.push(Stmt::FieldAssign(Expr::Var(String::from("this")), fname.clone(), Expr::Var(fname.clone())));
            if self.at_op(",") { self.i += 1; } else { break; }
        }
        self.eat_op(")")?;
        let mut methods: Vec<Func> = Vec::new();
        let ctor_params: Vec<(String, Ty)> = fields.clone();
        methods.push(Func { name: String::from("__ctor"), tparams: Vec::new(), params: ctor_params, ret: Ty::Unit, body: assigns, is_static: false, is_export: false, defaults: Vec::new() });
        // Accessor methods: `int x() { return this.x; }`.
        for (fname, t) in &fields {
            let body = alloc::vec![Stmt::Return(Expr::Field(Box::new(Expr::Var(String::from("this"))), fname.clone()))];
            methods.push(Func { name: fname.clone(), tparams: Vec::new(), params: Vec::new(), ret: *t, body, is_static: false, is_export: false, defaults: Vec::new() });
        }
        let prev = core::mem::replace(&mut self.cur_fields, fields.iter().map(|(n, _)| n.clone()).collect());
        if self.at_op("{") {
            self.i += 1;
            while !self.at_op("}") && !matches!(self.peek(), Tk::Eof) {
                while self.at_kw("public") || self.at_kw("private") || self.at_kw("protected") || self.at_kw("static") || self.at_kw("final") { self.i += 1; }
                let rt = self.ty()?;
                let mname = self.ident()?;
                let (params, _r) = self.parse_sig()?;
                let body = self.parse_block_as_stmts()?;
                methods.push(Func { name: mname, tparams: Vec::new(), params, ret: rt, body, is_static: false, is_export: false, defaults: Vec::new() });
            }
            self.eat_op("}")?;
        }
        self.cur_locals.clear();
        self.cur_fields = prev;
        Ok(StructDecl { name, tparams: Vec::new(), base: None, ifaces: Vec::new(), fields, methods })
    }

    /// Java `enum Color { RED, GREEN; int code() { ... } }`.
    fn parse_java_enum(&mut self) -> Result<StructDecl, String> {
        self.i += 1; // enum
        if self.at_kw("class") { self.i += 1; } // Kotlin `enum class X`
        let name = self.ident()?;
        self.eat_op("{")?;
        let mut consts: Vec<String> = Vec::new();
        while !self.at_op(";") && !self.at_op("}") && !matches!(self.peek(), Tk::Eof) {
            if let Tk::Id(c) = self.peek().clone() {
                consts.push(c);
                self.i += 1;
                if self.at_op("(") { let mut d = 0i32; while !matches!(self.peek(), Tk::Eof) { if self.at_op("(") { d += 1; } else if self.at_op(")") { d -= 1; if d == 0 { self.i += 1; break; } } self.i += 1; } }
            }
            if self.at_op(",") { self.i += 1; } else { break; }
        }
        let fields = alloc::vec![(String::from("ord"), Ty::I64)];
        let mut methods: Vec<Func> = Vec::new();
        let mut ctor_body = alloc::vec![Stmt::FieldAssign(Expr::Var(String::from("this")), String::from("ord"), Expr::Var(String::from("ord")))];
        let _ = &mut ctor_body;
        methods.push(Func { name: String::from("__ctor"), tparams: Vec::new(), params: alloc::vec![(String::from("ord"), Ty::I64)], ret: Ty::Unit, body: ctor_body, is_static: false, is_export: false, defaults: Vec::new() });
        methods.push(Func { name: String::from("ordinal"), tparams: Vec::new(), params: Vec::new(), ret: Ty::I64, body: alloc::vec![Stmt::Return(Expr::Field(Box::new(Expr::Var(String::from("this"))), String::from("ord")))], is_static: false, is_export: false, defaults: Vec::new() });
        // `name()` / `toString()` return the constant name by ordinal.
        if !consts.is_empty() {
            let ord = || Expr::Field(Box::new(Expr::Var(String::from("this"))), String::from("ord"));
            let mut name_body: Vec<Stmt> = Vec::new();
            for (k, c) in consts.iter().enumerate().rev() {
                let cond = Expr::Bin(BinOp::Eq, Box::new(ord()), Box::new(Expr::Int(k as i64)));
                name_body = alloc::vec![Stmt::If(cond, alloc::vec![Stmt::Return(Expr::Str(c.clone()))], name_body)];
            }
            name_body.push(Stmt::Return(Expr::Str(consts[0].clone())));
            methods.push(Func { name: String::from("name"), tparams: Vec::new(), params: Vec::new(), ret: Ty::Str, body: name_body.clone(), is_static: false, is_export: false, defaults: Vec::new() });
            methods.push(Func { name: String::from("toString"), tparams: Vec::new(), params: Vec::new(), ret: Ty::Str, body: name_body, is_static: false, is_export: false, defaults: Vec::new() });
        }
        if self.at_op(";") { self.i += 1; }
        let prev = core::mem::replace(&mut self.cur_fields, fields.iter().map(|(n, _)| n.clone()).collect());
        while !self.at_op("}") && !matches!(self.peek(), Tk::Eof) {
            while self.at_kw("public") || self.at_kw("private") || self.at_kw("protected") || self.at_kw("static") || self.at_kw("final") || self.at_kw("abstract") || self.at_kw("override") || self.at_kw("open") { self.i += 1; }
            if self.at_op(";") || self.at_op(",") { self.i += 1; continue; }
            if self.syn.kotlin && self.at_kw("fun") {
                self.i += 1;
                let mname = self.ident()?;
                let (params, r) = self.parse_sig()?;
                let body = if self.at_op("{") { self.i += 1; self.parse_block_body()? } else { Vec::new() };
                methods.push(Func { name: mname, tparams: Vec::new(), params, ret: r, body, is_static: false, is_export: false, defaults: Vec::new() });
                continue;
            }
            let rt = self.ty()?;
            let mname = self.ident()?;
            let (params, _r) = self.parse_sig()?;
            let body = if self.at_op("{") { self.i += 1; let b = self.parse_block_body()?; b } else { if self.at_op(";") { self.i += 1; } Vec::new() };
            methods.push(Func { name: mname, tparams: Vec::new(), params, ret: rt, body, is_static: false, is_export: false, defaults: Vec::new() });
        }
        self.eat_op("}")?;
        self.cur_locals.clear();
        self.cur_fields = prev;
        self.enums.push((name.clone(), consts));
        Ok(StructDecl { name, tparams: Vec::new(), base: None, ifaces: Vec::new(), fields, methods })
    }

    /// Parse the value of a `when` arm: a braced block becomes a zero-arg thunk `__do(lambda)`
    /// (lazily evaluated only when that arm is selected); otherwise a plain expression.
    fn parse_when_arm_value(&mut self) -> Result<Expr, String> {
        if self.at_op("{") {
            let b = self.parse_block_as_stmts()?;
            return Ok(Expr::Call(alloc::string::String::from("__do"), alloc::vec![Expr::Lambda(Vec::new(), b)]));
        }
        // Always wrap arm expressions in a zero-arg thunk so only the selected arm evaluates
        // (Kotlin `when` arms are lazy: `1 -> println(10)` must not print for other scrutinees).
        let e = self.expr()?;
        Ok(Expr::Call(alloc::string::String::from("__do"), alloc::vec![Expr::Lambda(Vec::new(), alloc::vec![Stmt::Return(e)])]))
    }

    fn parse_block_as_stmts(&mut self) -> Result<Vec<Stmt>, String> {
        // Java/C allow a single unbraced statement as a control-flow body: `for (...) s += x;`.
        if !self.at_op("{") {
            return Ok(alloc::vec![self.parse_stmt()?]);
        }
        self.i += 1;
        self.parse_block_body()
    }
    fn parse_block_body(&mut self) -> Result<Vec<Stmt>, String> {
        let mut out = Vec::new();
        while !self.at_op("}") && !matches!(self.peek(), Tk::Eof) {
            let st = self.parse_stmt()?;
            collect_let_names(&st, &mut self.cur_locals);
            out.push(st);
        }
        self.eat_op("}")?;
        Ok(out)
    }

    /// Replace `this` in a scope lambda body with the actual receiver expression, and rewrite bare
    /// method calls (`append(...)`, `toString()`, ...) into `recv.method(...)`.
    fn subst_receiver(lam: &mut Expr, recv: &Expr) {
        if let Expr::Lambda(params, body) = lam {
            params.clear();
            fn rewrite_expr(e: &mut Expr, recv: &Expr) {
                match e {
                    Expr::Var(n) if n == "this" => { *e = recv.clone(); }
                    Expr::Call(n, args) => {
                        for a in args.iter_mut() { rewrite_expr(a, recv); }
                        if matches!(n.as_str(), "append" | "toString" | "length" | "size" | "add" | "put" | "get" | "remove" | "clear" | "isEmpty" | "contains" | "addAll" | "putAll" | "set" | "insert") {
                            let old = core::mem::replace(e, Expr::Int(0));
                            if let Expr::Call(nm, a) = old {
                                *e = Expr::Method(Box::new(recv.clone()), nm, a);
                            }
                        }
                    }
                    Expr::Bin(_, a, b) => { rewrite_expr(a, recv); rewrite_expr(b, recv); }
                    Expr::Neg(a) | Expr::Not(a) => rewrite_expr(a, recv),
                    Expr::Method(r, _, a) => { rewrite_expr(r, recv); for x in a { rewrite_expr(x, recv); } }
                    Expr::Index(a, b) => { rewrite_expr(a, recv); rewrite_expr(b, recv); }
                    Expr::Field(a, _) => rewrite_expr(a, recv),
                    Expr::List(xs) => for x in xs { rewrite_expr(x, recv); },
                    Expr::Lambda(_, b) => for st in b.iter_mut() { rewrite_stmt(st, recv); },
                    _ => {}
                }
            }
            fn rewrite_stmt(st: &mut Stmt, recv: &Expr) {
                match st {
                    Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => rewrite_expr(e, recv),
                    Stmt::If(c, t, e) => { rewrite_expr(c, recv); for x in t.iter_mut() { rewrite_stmt(x, recv); } for x in e.iter_mut() { rewrite_stmt(x, recv); } }
                    Stmt::While(c, b) | Stmt::ForEach(_, c, b) => { rewrite_expr(c, recv); for x in b.iter_mut() { rewrite_stmt(x, recv); } }
                    Stmt::Block(b) => for x in b.iter_mut() { rewrite_stmt(x, recv); },
                    _ => {}
                }
            }
            for st in body.iter_mut() { rewrite_stmt(st, recv); }
        }
    }

    /// For Kotlin scope functions `with(x) { ... }` / `x.apply { ... }` / `x.run { ... }`, make the
    /// lambda's receiver available as `this` and rewrite bare calls to common receiver methods
    /// (`append`, `toString`, `add`, `put`, ...) into `this.method(...)` so they dispatch on the
    /// receiver's type at emit.
    fn adjust_scope_lambda(f: &str, lam: &mut Expr) {
        if !(f == "with" || f == "apply" || f == "run") { return; }
        if let Expr::Lambda(params, body) = lam {
            if params.is_empty() || (params.len() == 1 && params[0] == "it") {
                *params = alloc::vec![String::from("this")];
            }
            fn rewrite_expr(e: &mut Expr) {
                match e {
                    Expr::Call(n, args) => {
                        for a in args.iter_mut() { rewrite_expr(a); }
                        if matches!(n.as_str(), "append" | "toString" | "length" | "size" | "add" | "put" | "get" | "remove" | "clear" | "isEmpty" | "contains" | "addAll" | "putAll" | "set") {
                            let old = core::mem::replace(e, Expr::Int(0));
                            if let Expr::Call(nm, a) = old {
                                *e = Expr::Method(Box::new(Expr::Var(String::from("this"))), nm, a);
                            }
                        }
                    }
                    Expr::Bin(_, a, b) => { rewrite_expr(a); rewrite_expr(b); }
                    Expr::Neg(a) | Expr::Not(a) => rewrite_expr(a),
                    Expr::Method(r, _, a) => { rewrite_expr(r); for x in a { rewrite_expr(x); } }
                    Expr::Index(a, b) => { rewrite_expr(a); rewrite_expr(b); }
                    Expr::Field(a, _) => rewrite_expr(a),
                    Expr::List(xs) => for x in xs { rewrite_expr(x); },
                    Expr::Lambda(_, b) => for st in b.iter_mut() { rewrite_stmt(st); },
                    _ => {}
                }
            }
            fn rewrite_stmt(st: &mut Stmt) {
                match st {
                    Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => rewrite_expr(e),
                    Stmt::If(c, t, e) => { rewrite_expr(c); for x in t.iter_mut() { rewrite_stmt(x); } for x in e.iter_mut() { rewrite_stmt(x); } }
                    Stmt::While(c, b) | Stmt::ForEach(_, c, b) => { rewrite_expr(c); for x in b.iter_mut() { rewrite_stmt(x); } }
                    Stmt::Block(b) => for x in b.iter_mut() { rewrite_stmt(x); },
                    _ => {}
                }
            }
            for st in body.iter_mut() { rewrite_stmt(st); }
        }
    }

    /// Parse a destructuring pattern `[a, b]` / `{a, b: x, c = default}` / `[a, ...rest]`.
    fn parse_destr_pattern(&mut self) -> Result<Vec<(String, Option<String>, Option<Expr>)>, String> {
        let mut out: Vec<(String, Option<String>, Option<Expr>)> = Vec::new();
        if self.at_op("[") {
            self.i += 1;
            let mut idx = 0usize;
            while !self.at_op("]") && !matches!(self.peek(), Tk::Eof) {
                if self.at_op("...") {
                    self.i += 1;
                    let n = self.ident()?;
                    out.push((alloc::format!("..{}", n), None, None));
                } else if self.at_op(",") {
                    self.i += 1;
                    continue;
                } else {
                    let n = self.ident()?;
                    let mut def = None;
                    if self.at_op("=") { self.i += 1; def = Some(self.expr()?); }
                    out.push((alloc::format!("#{}", idx), Some(n), def));
                    idx += 1;
                }
                if self.at_op(",") { self.i += 1; } else { break; }
            }
            self.eat_op("]")?;
        } else {
            self.eat_op("{")?;
            while !self.at_op("}") && !matches!(self.peek(), Tk::Eof) {
                if self.at_op(",") { self.i += 1; continue; }
                if self.at_op("...") {
                    self.i += 1;
                    let n = self.ident()?;
                    out.push((alloc::format!("..{}", n), None, None));
                } else {
                    let key = self.ident()?;
                    let mut bind = key.clone();
                    if self.at_op(":") { self.i += 1; bind = self.ident()?; }
                    let mut def = None;
                    if self.at_op("=") { self.i += 1; def = Some(self.expr()?); }
                    out.push((key, Some(bind), def));
                }
                if self.at_op(",") { self.i += 1; } else { break; }
            }
            self.eat_op("}")?;
        }
        Ok(out)
    }

    /// Desugar a destructuring bind into a Block of `Let` statements reading from a temp variable.
    fn emit_destr_bind(&mut self, pat: Vec<(String, Option<String>, Option<Expr>)>, init: Expr) -> Result<Stmt, String> {
        let tmp = alloc::format!("__destr_{}", self.i);
        let mut out: Vec<Stmt> = alloc::vec![Stmt::Let(tmp.clone(), None, init)];
        let src = Expr::Var(tmp.clone());
        for (key, bind, def) in pat {
            if let Some(rest) = key.strip_prefix("..") {
                // rest element: slice from current index to end (for arrays); for objects, skip.
                let len = Expr::Call(alloc::string::String::from("len"), alloc::vec![src.clone()]);
                let one = Expr::Int(1);
                let sl = Expr::Call(alloc::string::String::from("__slice"), alloc::vec![src.clone(), one, len]);
                out.push(Stmt::Let(rest.to_string(), None, sl));
                continue;
            }
            let bind = bind.unwrap_or_else(|| key.clone());
            let val = if let Some(idx) = key.strip_prefix('#') {
                let i: i64 = idx.parse().unwrap_or(0);
                Expr::Index(Box::new(src.clone()), Box::new(Expr::Int(i)))
            } else if key.starts_with('#') {
                Expr::Index(Box::new(src.clone()), Box::new(Expr::Int(0)))
            } else {
                Expr::Field(Box::new(src.clone()), key.clone())
            };
            let val = match def {
                Some(d) => {
                    if let Some(idx) = key.strip_prefix('#') {
                        // Array destructuring: a missing element is undefined in JS -> default.
                        let i: i64 = idx.parse().unwrap_or(0);
                        let len = Expr::Call(alloc::string::String::from("len"), alloc::vec![src.clone()]);
                        let present = Expr::Bin(BinOp::Lt, Box::new(Expr::Int(i)), Box::new(len));
                        Expr::Call(alloc::string::String::from("__ternary"), alloc::vec![present, val, d])
                    } else {
                        let z = Expr::Int(0);
                        let isnz = Expr::Bin(BinOp::Ne, Box::new(val.clone()), Box::new(z));
                        Expr::Call(alloc::string::String::from("__ternary"), alloc::vec![isnz, val, d])
                    }
                }
                None => val,
            };
            out.push(Stmt::Let(bind, None, val));
        }
        Ok(Stmt::Block(out))
    }

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        if self.at_op(";") { self.i += 1; return Ok(Stmt::ExprStmt(Expr::Int(0))); }
        // Dotted/qualified user-typed local declaration: `Thread.Builder.OfVirtual b = expr;`,
        // `java.util.List<String> xs = ...;`, `Foo.Bar b;`. Recognised when an identifier path
        // (with optional generic args on the final segment) is followed by a variable name and
        // `=` or `;`.
        if matches!(self.peek(), Tk::Id(_)) && matches!(self.peek_n(1), Tk::Op(".")) && self.syn.host_jvm {
            let save = self.i;
            let mut path = self.ident()?;
            let mut ok = true;
            while self.at_op(".") {
                self.i += 1;
                match self.ident() { Ok(seg) => { path.push('.'); path.push_str(&seg); }, Err(_) => { ok = false; break; } }
            }
            if ok {
                // Optional generic argument list on the type (`List<String>`).
                if self.at_op("<") {
                    let mut depth = 0i32;
                    while !matches!(self.peek(), Tk::Eof) {
                        if self.at_op("<") { depth += 1; } else if self.at_op(">") { depth -= 1; if depth == 0 { self.i += 1; break; } }
                        self.i += 1;
                    }
                }
                if let (Tk::Id(varname), Tk::Op(op)) = (self.peek().clone(), self.peek_n(1).clone()) {
                    if op == "=" || op == ";" {
                        self.i += 2;
                        let init = if op == "=" { self.expr()? } else { Expr::Int(0) };
                        self.end_stmt()?;
                        let simple = path.rsplit('.').next().unwrap_or(&path).to_string();
                        if simple.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                            let mut full = simple;
                            if path.ends_with(".OfVirtual") { full = String::from("Thread.Builder.OfVirtual"); }
                            self.declared_var_types.insert(varname.clone(), full);
                        }
                        return Ok(Stmt::Let(varname, None, init));
                    }
                }
            }
            self.i = save;
        }
        // C#/Java user-typed local `D d = expr;` where D is a delegate/class/interface type.
        if matches!(self.peek(), Tk::Id(w) if !self.syn.is_decl_kw(w) && !is_type_keyword(w)
                && !matches!(w.as_str(), "return" | "if" | "else" | "while" | "for" | "foreach" | "do" | "new" | "this"
                    | "break" | "continue" | "switch" | "case" | "default" | "try" | "catch" | "finally" | "throw"
                    | "print" | "println" | "assert" | "synchronized" | "yield" | "await" | "delete" | "typeof"))
            && matches!(self.peek_n(1), Tk::Id(_)) && matches!(self.peek_n(2), Tk::Op("=") | Tk::Op(";")) {
            let tyn = self.ident()?;
            let n = self.ident()?;
            let init = if self.at_op("=") { self.i += 1; self.expr()? } else { Expr::Int(0) };
            self.end_stmt()?;
            if tyn.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                self.declared_var_types.insert(n.clone(), tyn);
            }
            return Ok(Stmt::Let(n, None, init));
        }
        // Dart nullable-typed local declaration: `P? p = null;` / `P? p;`.
        if self.syn.dart && matches!(self.peek(), Tk::Id(w) if !self.syn.is_decl_kw(w) && w != "return" && w != "if" && w != "for" && w != "while")
            && matches!(self.peek_n(1), Tk::Op("?")) && matches!(self.peek_n(2), Tk::Id(_))
            && matches!(self.peek_n(3), Tk::Op("=") | Tk::Op(";")) {
            self.i += 2; // Type ?
            let n = self.ident()?;
            let init = if self.at_op("=") { self.i += 1; self.expr()? } else { Expr::Int(0) };
            self.end_stmt()?;
            return Ok(Stmt::Let(n, None, init));
        }
        // JS `class P { ... }` declaration inside a function body: hoist to a top-level struct.
        if (self.at_kw("class") || self.at_kw("interface")) && matches!(self.peek_n(1), Tk::Id(_)) {
            let sd = self.parse_class()?;
            self.pending_structs.push(sd);
            return Ok(Stmt::ExprStmt(Expr::Int(0)));
        }
        // JS nested function declaration `function f(a, b) { ... }` inside a block -> closure let.
        if !self.syn.func_keyword.is_empty() && self.at_kw(self.syn.func_keyword) && matches!(self.peek_n(1), Tk::Id(_)) {
            let f = self.parse_func()?;
            let params: Vec<String> = f.params.iter().map(|(n, _)| n.clone()).collect();
            return Ok(Stmt::Let(f.name, None, Expr::Lambda(params, f.body)));
        }
        // Java labeled loop: `outer: for (...) { ... }` / `outer: while (...) { ... }`.
        if let Tk::Id(lbl) = self.peek().clone() {
            if matches!(self.peek_n(1), Tk::Op(":")) && matches!(self.peek_n(2), Tk::Id(w) if matches!(w.as_str(), "for" | "while" | "do")) {
                self.i += 2;
                let inner = self.parse_stmt()?;
                return Ok(Stmt::Labeled(lbl, Box::new(inner)));
            }
        }
        // declaration: <decl_keyword> name = expr;   OR  <decl_keyword> name  (uninit)
        let w0 = if let Tk::Id(w) = self.peek().clone() { Some(w) } else { None };
        if let Some(w) = &w0 {
            if self.syn.is_decl_kw(w) {
                // Kotlin destructuring `val (a, b) = p` — reads p.__dtor() list components.
                if self.syn.kotlin && matches!(self.peek_n(1), Tk::Op("(")) {
                    self.i += 2;
                    let mut names: Vec<String> = Vec::new();
                    while !self.at_op(")") && !matches!(self.peek(), Tk::Eof) {
                        names.push(self.ident()?);
                        if self.at_op(",") { self.i += 1; } else { break; }
                    }
                    self.eat_op(")")?;
                    self.eat_op("=")?;
                    let init = self.expr()?;
                    self.end_stmt()?;
                    let tmp = alloc::format!("__dt_{}", self.i);
                    let mut out: Vec<Stmt> = Vec::new();
                    let comps = Expr::Call(alloc::string::String::from("__dtor"), alloc::vec![init]);
                    out.push(Stmt::Let(tmp.clone(), None, comps));
                    for (k, n) in names.iter().enumerate() {
                        let v = Expr::Index(Box::new(Expr::Var(tmp.clone())), Box::new(Expr::Int(k as i64)));
                        out.push(Stmt::Let(n.clone(), None, v));
                    }
                    return Ok(Stmt::Block(out));
                }
                // JS/TS destructuring declarations: `const [a, b] = expr`, `const {a, b} = expr`,
                // `const {a: x, b = 2} = expr`, `const [a, ...rest] = expr`.
                if matches!(self.peek_n(1), Tk::Op("{"))
                    || (matches!(self.peek_n(1), Tk::Op("[")) && !matches!(self.peek_n(2), Tk::Op("]"))) {
                    self.i += 1; // decl keyword
                    let pat = self.parse_destr_pattern()?;
                    self.eat_op("=")?;
                    let init = self.expr()?;
                    self.end_stmt()?;
                    return self.emit_destr_bind(pat, init);
                }
                // Is the keyword a TYPE keyword (int/bool/...) or a generic one (let/var/val)? For a
                // type keyword, granularly record the declared type; otherwise it is inferred.
                let mut decl_ty = type_of_keyword(w);
                self.i += 1;
                // C# nullable value type `int? x = null` — the `?` suffix is type-only (erased).
                if self.syn.host_clr && self.at_op("?") { self.i += 1; }
                // C/Java array type: `int[] a` — consume `[]` after the type keyword. An array
                // local holds a list reference, so its type is Unit (a reference), not a scalar.
                let mut arr_suffix = false;
                while self.at_op("[") { self.i += 1; if self.at_op("]") { self.i += 1; } decl_ty = Some(Ty::Unit); arr_suffix = true; }
                // nullable type annotation `String? s` (Kotlin/Dart).
                if (self.syn.kotlin || self.syn.dart) && self.at_op("?") { self.i += 1; }
                // `let x: int = ...` optional type annotation
                let name = self.ident()?;
                if self.syn.host_jvm && arr_suffix {
                    self.declared_var_types.insert(name.clone(), alloc::format!("{}[]", w));
                }
                let ann_name = if self.at_op(":") {
                    self.i += 1;
                    // remember the raw type name for sealed `when` exhaustiveness checking
                    if matches!(self.peek(), Tk::Id(_)) { if let Tk::Id(tn) = self.peek().clone() { self.declared_var_types.insert(name.clone(), tn); } }
                    // Kotlin qualified type annotation `val k: CoroutineContext.Key<*> = ...`.
                    if self.syn.kotlin {
                        let save_q = self.i;
                        if let Tk::Id(head) = self.peek().clone() {
                            let mut last = head.clone();
                            self.i += 1;
                            while self.at_op(".") && matches!(self.peek_n(1), Tk::Id(_)) { self.i += 1; last = self.ident().unwrap_or_default(); }
                            if self.at_op("<") {
                                if let Some(targs) = self.scan_type_args_text() {
                                    self.declared_var_types.insert(name.clone(), alloc::format!("{}<{}>", last, targs));
                                    let _ = self.at_op("?");
                                    // parse initializer below
                                    let init = if self.at_op("=") { self.i += 1; self.expr()? } else { Expr::Int(0) };
                                    self.end_stmt()?;
                                    return Ok(Stmt::Let(name, None, init));
                                }
                            }
                            self.i = save_q;
                        }
                    }
                    Some(self.ty()?)
                } else { None };
                let ann = ann_name;
                let dt = ann.or(decl_ty);
                // First declarator.
                let mut decls: Vec<Stmt> = Vec::new();
                let init0 = if self.at_op("=") { self.i += 1; self.expr()? } else { Expr::Int(0) };
                decls.push(Stmt::Let(name, dt, init0));
                // Further declarators after a comma: `, name = expr` / `, name` (C/Java/C# style).
                while self.at_op(",") {
                    self.i += 1;
                    let n2 = self.ident()?;
                    let init = if self.at_op("=") { self.i += 1; self.expr()? } else { Expr::Int(0) };
                    decls.push(Stmt::Let(n2, dt, init));
                }
                self.end_stmt()?;
                if decls.len() == 1 {
                    return Ok(decls.pop().unwrap());
                }
                return Ok(Stmt::Block(decls));
            }
        }
        // Qualified generic declaration: `java.util.List<Integer> xs = ...;`
        if matches!(self.peek(), Tk::Id(_)) {
            let mut j = self.i + 1;
            while matches!(self.t.get(j), Some(Tk::Op("."))) && matches!(self.t.get(j + 1), Some(Tk::Id(_))) { j += 2; }
            if matches!(self.t.get(j), Some(Tk::Op("<"))) {
                let mut depth = 0i32;
                let mut k = j;
                while k < self.t.len() {
                    match &self.t[k] {
                        Tk::Op("<") => depth += 1,
                        Tk::Op(">") => { depth -= 1; if depth == 0 { break; } }
                        _ => {}
                    }
                    k += 1;
                }
                if matches!(self.t.get(k + 1), Some(Tk::Id(_))) {
                    let varname = match self.t.get(k + 1).cloned() { Some(Tk::Id(n)) => n, _ => unreachable!() };
                    let base_ty = match self.t.get(self.i).cloned() { Some(Tk::Id(n)) => n, _ => String::new() };
                    let mut inner = String::new();
                    for q in (j + 1)..k {
                        match &self.t[q] {
                            Tk::Op(",") => inner.push(','),
                            Tk::Op("<") => inner.push('<'),
                            Tk::Op(">") => inner.push('>'),
                            Tk::Op("[") => inner.push('['),
                            Tk::Op("]") => inner.push(']'),
                            Tk::Id(w) => inner.push_str(w),
                            _ => {}
                        }
                    }
                    let full_ty = if self.syn.dart { Some(alloc::format!("{}<{}>", base_ty, inner)) } else { None };
                    self.i = k + 2;
                    let mut init = if self.at_op("=") { self.i += 1; self.expr()? } else {
                        if matches!(base_ty.as_str(), "List" | "Set" | "Iterable") {
                            Expr::Call(String::from("__typed_list"), alloc::vec![Expr::Str(inner.clone()), Expr::List(Vec::new())])
                        } else if base_ty == "Map" {
                            Expr::Call(String::from("__typed_map"), alloc::vec![Expr::Str(inner.clone()), Expr::List(Vec::new())])
                        } else { Expr::List(Vec::new()) }
                    };
                    if self.syn.host_jvm && matches!(base_ty.as_str(), "List" | "Set" | "Map" | "Collection" | "ArrayList" | "HashSet" | "HashMap" | "LinkedList") {
                        init = Expr::Call(String::from("__jvm_typed"), alloc::vec![Expr::Str(alloc::format!("{}<{}>", base_ty, inner)), init]);
                    }
                    self.end_stmt()?;
                    if self.syn.host_jvm {
                        self.declared_var_types.insert(varname.clone(), alloc::format!("{}<{}>", base_ty, inner));
                    }
                    let e = match full_ty { Some(ty) => Expr::Call(String::from("__as_type"), alloc::vec![Expr::Str(ty), init]), None => init };
                    return Ok(Stmt::Let(varname, None, e));
                }
            }
        }
        // Generic type declaration: `ArrayList<Integer> xs = ...` / `List<T> xs;`
        // Pattern: Id '<' ... '>' Id ('=' expr | ';')
        if matches!(self.peek(), Tk::Id(_)) && matches!(self.peek_n(1), Tk::Op("<")) {
            // scan to the matching '>' then expect Id name
            let mut j = self.i + 2;
            let mut depth = 1i32;
            while j < self.t.len() {
                match &self.t[j] {
                    Tk::Op("<") => depth += 1,
                    Tk::Op(">") => { depth -= 1; if depth == 0 { break; } }
                    _ => {}
                }
                j += 1;
            }
            // j is at '>'; next is name
            if matches!(self.t.get(j + 1), Some(Tk::Id(_))) {
                let varname = match self.t.get(j + 1).cloned() { Some(Tk::Id(n)) => n, _ => unreachable!() };
                let base_ty = match self.peek().clone() { Tk::Id(n) => n, _ => String::new() };
                let mut inner = String::new();
                for q in (self.i + 2)..j {
                    match &self.t[q] {
                            Tk::Op(",") => inner.push(','),
                            Tk::Op("<") => inner.push('<'),
                            Tk::Op(">") => inner.push('>'),
                            Tk::Op("[") => inner.push('['),
                            Tk::Op("]") => inner.push(']'),
                            Tk::Id(w) => inner.push_str(w),
                            _ => {}
                        }
                }
                let full_ty = if self.syn.dart { Some(alloc::format!("{}<{}>", base_ty, inner)) } else { None };
                self.i = j + 2; // past '>' and name
                let mut init = if self.at_op("=") {
                    self.i += 1;
                    self.expr()?
                } else if matches!(base_ty.as_str(), "List" | "Set" | "Iterable") {
                    Expr::Call(String::from("__typed_list"), alloc::vec![Expr::Str(inner.clone()), Expr::List(Vec::new())])
                } else if base_ty == "Map" {
                    Expr::Call(String::from("__typed_map"), alloc::vec![Expr::Str(inner.clone()), Expr::List(Vec::new())])
                } else {
                    Expr::Call(alloc::format!("__new_{}<{}>", base_ty, inner), Vec::new())
                };
                // Java/JVM-hosted languages: remember the declared `List<String>`/`Map<K,V>` type
                // so method dispatch on the Java library object picks the JDK owner (a JDK-returned
                // `java.util.List` from `Files.readAllLines` is a host object, not an internal list).
                if self.syn.host_jvm && matches!(base_ty.as_str(), "List" | "Set" | "Map" | "Collection" | "ArrayList" | "HashSet" | "HashMap") {
                    init = Expr::Call(String::from("__jvm_typed"), alloc::vec![Expr::Str(alloc::format!("{}<{}>", base_ty, inner)), init]);
                }
                if self.syn.host_jvm {
                    self.declared_var_types.insert(varname.clone(), alloc::format!("{}<{}>", base_ty, inner));
                }
                self.end_stmt()?;
                let e = match full_ty { Some(ty) => Expr::Call(String::from("__as_type"), alloc::vec![Expr::Str(ty), init]), None => init };
                return Ok(Stmt::Let(varname, None, e));
            }
        }
        // `Type name = expr` / `Type name;` (user/class type declaration): two identifiers, then
        // `=` or `;`. A bare `Type name;` default-constructs (`__new_Type`), so `B b;` works.
        if let (Tk::Id(tn), Tk::Id(_)) = (self.peek().clone(), self.peek_n(1).clone()) {
            if matches!(self.peek_n(2), Tk::Op("=")) {
                let dt = type_of_keyword(&tn); // user class name -> None (i64 handle)
                self.i += 1; // skip type
                let name = self.ident()?;
                if self.syn.host_jvm && tn.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                    self.declared_var_types.insert(name.clone(), tn.clone());
                }
                self.eat_op("=")?;
                let e = self.expr()?;
                self.end_stmt()?;
                return Ok(Stmt::Let(name, dt, e));
            }
            const STMT_KWS: &[&str] = &["return", "break", "continue", "if", "else", "while", "for",
                "when", "match", "switch", "print", "println", "echo", "puts", "do", "end", "then",
                "let", "var", "val", "const", "yield", "throw", "new", "this", "true", "false"];
            if matches!(self.peek_n(2), Tk::Op(";"))
                && !is_type_keyword(&tn)
                && !STMT_KWS.contains(&tn.as_str())
            {
                let name = self.peek_n(1).clone();
                let (tyname, varname) = (tn.clone(), match name { Tk::Id(n) => n, _ => unreachable!() });
                self.i += 2; // type name
                self.end_stmt()?;
                return Ok(Stmt::Let(varname, None, Expr::Call(alloc::format!("__new_{}", tyname), Vec::new())));
            }
        }
        // `when (x) { v -> body; ... else -> body }` (Kotlin) and `match x { v => body, _ => body }`
        // (Rust) and `switch x { case v: body; default: body }` (Go/C) — all desugar to if-else.
        if self.syn.kotlin && self.at_kw("when") {
            // Parse `when` as an expression (supports `in a..b`, subject-less, multi patterns);
            // as a statement, just evaluate it.
            let e = self.expr()?;
            self.end_stmt()?;
            return Ok(Stmt::ExprStmt(e));
        }
        if self.at_kw("when") || self.at_kw("match") || self.at_kw("switch") {
            return self.parse_case_stmt();
        }
        // Java `synchronized (lock) { body }` statement: hold `lock`'s monitor for the block.
        if self.at_kw("synchronized") && self.syn.host_jvm && matches!(self.peek_n(1), Tk::Op("(")) {
            self.i += 2;
            let lock = self.expr()?;
            self.eat_op(")")?;
            let body = self.parse_block_as_stmts()?;
            // Evaluate the lock expression exactly once (e.g. `synchronized (P.class)`).
            let lock_var = alloc::format!("__sync_lock_{}", self.i);
            let enter = Expr::Call(String::from("__monitor_enter"), alloc::vec![Expr::Var(lock_var.clone())]);
            let exit = Expr::Call(String::from("__monitor_exit"), alloc::vec![Expr::Var(lock_var.clone())]);
            let mut inner = sync_rewrite_returns(body, exit.clone());
            let mut blk = alloc::vec![Stmt::Let(lock_var, None, lock), Stmt::ExprStmt(enter)];
            blk.append(&mut inner);
            blk.push(Stmt::ExprStmt(exit));
            return Ok(Stmt::Block(blk));
        }
        if self.at_kw("if") {
            let save = self.i;
            self.i += 1;
            let c = if self.at_op("(") {
                self.i += 1; let c = self.expr()?; self.eat_op(")")?; c
            } else { self.expr()? };
            if self.at_op("{") {
                let then = self.parse_block_as_stmts()?;
                let els = if self.at_kw("else") { self.i += 1; if self.at_kw("if") { alloc::vec![self.parse_stmt()?] } else { self.parse_block_as_stmts()? } } else { Vec::new() };
                return Ok(Stmt::If(c, then, els));
            }
            // `if (c) <single statement>` — Java/C allow an unbraced statement body when it starts
            // with a statement keyword (`break`, `continue`, `return`, `throw`, `if`, ...), or
            // for hosted-JVM (Java, which has no value-if) any statement that is not `else`.
            if matches!(self.peek(), Tk::Id(w) if matches!(w.as_str(), "break" | "continue" | "return" | "throw" | "if" | "for" | "while"))
                || self.at_op(";")
                || (self.syn.host_jvm && !self.at_kw("else")) {
                let then = alloc::vec![self.parse_stmt()?];
                let els = if self.at_kw("else") {
                    self.i += 1;
                    if self.at_kw("if") { alloc::vec![self.parse_stmt()?] } else { self.parse_block_as_stmts()? }
                } else { Vec::new() };
                return Ok(Stmt::If(c, then, els));
            }
            // Value-form `if (c) a else b` as a statement -> return the selected value.
            let a = self.expr()?;
            if self.at_kw("else") {
                self.i += 1;
                let b = self.expr()?;
                self.end_stmt()?;
                // As a statement this is a real branch (short-circuits), so recursion in one arm is
                // safe: return the selected arm's value.
                return Ok(Stmt::If(c, alloc::vec![Stmt::Return(a)], alloc::vec![Stmt::Return(b)]));
            }
            self.i = save; // not a recognized form; fall through
        }
        if self.at_kw("while") {
            self.i += 1;
            let c = if self.at_op("(") {
                self.i += 1; let c = self.expr()?; self.eat_op(")")?; c
            } else { self.expr()? };
            let body = self.parse_block_as_stmts()?;
            return Ok(Stmt::While(c, body));
        }
        // `do { body } while (cond);` — lower to `{ body; while (cond) { body } }` (the first
        // iteration always runs, matching do-while). `break`/`continue` behave as expected.
        if self.at_kw("do") {
            self.i += 1;
            let body = self.parse_block_as_stmts()?;
            let cond = if self.at_kw("while") {
                self.i += 1;
                let c = if self.at_op("(") { self.i += 1; let c = self.expr()?; self.eat_op(")")?; c } else { self.expr()? };
                if self.at_op(";") { self.i += 1; }
                c
            } else { Expr::Bool(true) };
            let mut stmts = body.clone();
            stmts.push(Stmt::While(cond, body));
            return Ok(Stmt::Block(stmts));
        }
        // try { .. } catch (T e) { .. } catch (e: T) { .. } [finally { .. }]
        if self.at_kw("try") {
            self.i += 1;
            let mut resources: Vec<Stmt> = Vec::new();
            if self.at_op("(") {
                self.i += 1;
                while !self.at_op(")") && !matches!(self.peek(), Tk::Eof) {
                    // resource: `var x = expr` / `Type x = expr`
                    if self.at_kw("var") || self.at_kw("final") {
                        self.i += 1;
                        let rn = self.ident()?;
                        let re = if self.at_op("=") { self.i += 1; self.expr()? } else { Expr::Int(0) };
                        resources.push(Stmt::Let(rn, None, re));
                    } else if let (Tk::Id(_), Tk::Id(_)) = (self.peek().clone(), self.peek_n(1).clone()) {
                        let _t = self.ty()?;
                        let rn = self.ident()?;
                        let re = if self.at_op("=") { self.i += 1; self.expr()? } else { Expr::Int(0) };
                        resources.push(Stmt::Let(rn, None, re));
                    } else {
                        let re = self.expr()?;
                        resources.push(Stmt::ExprStmt(re));
                    }
                    if self.at_op(";") { self.i += 1; } else { break; }
                }
                self.eat_op(")")?;
            }
            let body = self.parse_block_as_stmts()?;
            let mut cvar: Option<String> = None;
            let mut ctype: Option<String> = None;
            let mut handler: Vec<Stmt> = Vec::new();
            if self.at_kw("catch") {
                self.i += 1;
                if self.at_op("(") {
                    self.i += 1;
                    // Gather the parameter tokens up to `)`.
                    let mut toks: Vec<Tk> = Vec::new();
                    while !self.at_op(")") && !matches!(self.peek(), Tk::Eof) { toks.push(self.peek().clone()); self.i += 1; }
                    self.eat_op(")")?;
                    // `T e` (Java/C#) or `e: T` (Kotlin) or `e` alone.
                    let ids: Vec<String> = toks.iter().filter_map(|t| if let Tk::Id(n) = t { Some(n.clone()) } else { None }).collect();
                    let has_colon = toks.iter().any(|t| matches!(t, Tk::Op(o) if *o == ":"));
                    if has_colon && ids.len() >= 2 { cvar = Some(ids[0].clone()); ctype = Some(ids[1].clone()); }
                    else if ids.len() >= 2 { ctype = Some(ids[0].clone()); cvar = Some(ids[1].clone()); }
                    else if let Some(n) = ids.first() { cvar = Some(n.clone()); }
                }
                handler = self.parse_block_as_stmts()?;
            }
            // Additional catch clauses nest: `try{..}catch(A){..}catch(B){..}`
            //   => try { try{..} catch(A){..} } catch(B) {..}
            let mut try_stmt = Stmt::Try(body, cvar, ctype, handler, Vec::new());
            let mut saw_finally: Option<Vec<Stmt>> = None;
            loop {
                if self.at_kw("catch") {
                    self.i += 1;
                    let mut cvar2: Option<String> = None;
                    let mut ctype2: Option<String> = None;
                    if self.at_op("(") {
                        self.i += 1;
                        let mut toks: Vec<Tk> = Vec::new();
                        while !self.at_op(")") && !matches!(self.peek(), Tk::Eof) { toks.push(self.peek().clone()); self.i += 1; }
                        self.eat_op(")")?;
                        let ids: Vec<String> = toks.iter().filter_map(|t| if let Tk::Id(n) = t { Some(n.clone()) } else { None }).collect();
                        let has_colon = { let mut c = false; for t in &toks { if let Tk::Op(o) = t { if *o == ":" { c = true; } } } c };
                        if has_colon && ids.len() >= 2 { cvar2 = Some(ids[0].clone()); ctype2 = Some(ids[1].clone()); }
                        else if ids.len() >= 2 { ctype2 = Some(ids[0].clone()); cvar2 = Some(ids[1].clone()); }
                        else if let Some(n) = ids.first() { cvar2 = Some(n.clone()); }
                    }
                    let h2 = self.parse_block_as_stmts()?;
                    try_stmt = Stmt::Try(alloc::vec![try_stmt], cvar2, ctype2, h2, Vec::new());
                } else { break; }
            }
            if self.at_kw("finally") { self.i += 1; saw_finally = Some(self.parse_block_as_stmts()?); }
            // attach finally to the OUTERMOST try
            if let Stmt::Try(_, _, _, _, ref mut fin) = try_stmt { *fin = saw_finally.unwrap_or_default(); }
            if !resources.is_empty() {
                resources.push(try_stmt);
                return Ok(Stmt::Block(resources));
            }
            return Ok(try_stmt);
        }
        if self.at_kw("throw") {
            self.i += 1;
            let e = self.expr()?;
            self.end_stmt()?;
            return Ok(Stmt::Throw(e));
        }
        // C# `using (var d = expr) { body }` resource statement: evaluate/release is a no-op in
        // the demo subset; run the body (binding the declaration name if present).
        if self.at_kw("using") && matches!(self.peek_n(1), Tk::Op("(")) {
            self.i += 2;
            let mut out: Vec<Stmt> = Vec::new();
            if !self.at_op(")") {
                if self.at_kw("var") || self.syn.is_decl_kw(match self.peek() { Tk::Id(w) => w.as_str(), _ => "" }) { self.i += 1; }
                if matches!(self.peek(), Tk::Id(_)) && matches!(self.peek_n(1), Tk::Op("=")) {
                    let n = self.ident()?;
                    self.i += 1;
                    let e = self.expr()?;
                    out.push(Stmt::Let(n, None, e));
                } else {
                    while !self.at_op(")") && !matches!(self.peek(), Tk::Eof) { self.i += 1; }
                }
            }
            self.eat_op(")")?;
            let body = self.parse_block_as_stmts()?;
            out.extend(body);
            return Ok(Stmt::Block(out));
        }
        if self.at_kw("for") || self.at_kw("foreach") { return self.parse_for(); }
        if self.at_kw("return") {
            self.i += 1;
            let e = if self.at_op(";") || self.at_op("}") { Expr::Int(0) } else { self.expr()? };
            self.end_stmt()?;
            return Ok(Stmt::Return(e));
        }
        if self.at_kw("break") {
            self.i += 1;
            let lbl = if let Tk::Id(n) = self.peek().clone() { self.i += 1; Some(n) } else { None };
            self.end_stmt()?;
            return Ok(match lbl { Some(n) => Stmt::BreakLabel(n), None => Stmt::Break });
        }
        if self.at_kw("continue") {
            self.i += 1;
            let lbl = if let Tk::Id(n) = self.peek().clone() { self.i += 1; Some(n) } else { None };
            self.end_stmt()?;
            return Ok(match lbl { Some(n) => Stmt::ContinueLabel(n), None => Stmt::Continue });
        }
        // Go short declaration: `name := expr` (type inferred) — treat as a `let`.
        if let (Tk::Id(name), Tk::Op(op)) = (self.peek().clone(), self.peek_n(1).clone()) {
            if op == ":=" {
                self.i += 2;
                let e = self.expr()?;
                self.end_stmt()?;
                return Ok(Stmt::Let(name, None, e));
            }
        }
        // Bare print statement in paren-less dialects: `echo e`, `puts e`, `println e`. If the
        // statement begins with the print builtin name and is NOT followed by `(`, treat the
        // following expression as its argument.
        if let Tk::Id(w) = self.peek().clone() {
            if w == self.syn.print_builtin && !matches!(self.peek_n(1), Tk::Op("(")) {
                self.i += 1; // consume the print name
                let e = self.expr()?;
                self.end_stmt()?;
                return Ok(Stmt::ExprStmt(Expr::Call(alloc::string::String::from("print"), alloc::vec![e])));
            }
        }
        // JS prototype method assignment `P.prototype.f = function(...) { ... }`: register the
        // function as method `f` of class `P`.
        if matches!(self.peek(), Tk::Id(_)) && matches!(self.peek_n(1), Tk::Op("."))
            && matches!(self.peek_n(2), Tk::Id(w) if w == "prototype")
            && matches!(self.peek_n(3), Tk::Op(".")) && matches!(self.peek_n(4), Tk::Id(_))
            && matches!(self.peek_n(5), Tk::Op("=")) {
            let cls = self.ident()?;
            self.i += 3; // . prototype .
            let mname = self.ident()?;
            self.i += 1; // =
            let e = self.expr()?;
            self.end_stmt()?;
            self.proto_methods.push((cls, mname, e));
            return Ok(Stmt::ExprStmt(Expr::Int(0)));
        }
        // expression / assignment
        let e = self.expr()?;
        let compound = if self.at_op("+=") { Some(BinOp::Add) }
            else if self.at_op("-=") { Some(BinOp::Sub) }
            else if self.at_op("*=") { Some(BinOp::Mul) }
            else if self.at_op("/=") { Some(BinOp::Div) } else { None };
        if self.at_op("=") || compound.is_some() {
            self.i += 1;
            let rhs0 = self.expr()?;
            let rhs = match compound { Some(op) => Expr::Bin(op, Box::new(e.clone()), Box::new(rhs0)), None => rhs0 };
            self.end_stmt()?;
            return Ok(match e {
                Expr::Var(n) => {
                    if self.cur_fields.iter().any(|f| f == &n) && !self.cur_locals.iter().any(|l| l == &n) && self.in_method {
                        Stmt::FieldAssign(Expr::Var(String::from("this")), n, rhs)
                    } else {
                        Stmt::Assign(n, rhs)
                    }
                }
                Expr::Field(b, f) => Stmt::FieldAssign(*b, f, rhs),
                Expr::Index(a, i) => Stmt::IndexAssign(*a, *i, rhs),
                _ => return Err("demo: bad assignment target".to_string()),
            });
        }
        // Postfix increment/decrement as a statement: `x++` / `x--` -> x = x ± 1.
        if self.at_op("++") || self.at_op("--") {
            let op = if self.at_op("++") { BinOp::Add } else { BinOp::Sub };
            self.i += 1;
            self.end_stmt()?;
            let one = || Box::new(Expr::Int(1));
            return Ok(match e {
                Expr::Var(n) => {
                    let read = Expr::Var(n.clone());
                    Stmt::Assign(n, Expr::Bin(op, Box::new(read), one()))
                }
                Expr::Field(b, f) => {
                    let read = Expr::Field(b.clone(), f.clone());
                    Stmt::FieldAssign(*b, f, Expr::Bin(op, Box::new(read), one()))
                }
                _ => return Err("demo: bad ++ target".to_string()),
            });
        }
        self.end_stmt()?;
        Ok(Stmt::ExprStmt(e))
    }

    fn end_stmt(&mut self) -> Result<(), String> {
        if self.at_op(";") { self.i += 1; }
        Ok(()) // newline-tolerant: semicolons optional
    }

    /// `when`/`match`/`switch x { pat => body ... default }` → nested if-else on `x == pat`.
    fn parse_case_stmt(&mut self) -> Result<Stmt, String> {
        let _kw = if let Tk::Id(w) = self.peek().clone() { w } else { return Err("demo: case".into()) };
        self.i += 1; // consume when/match/switch
        let paren = self.at_op("(");
        if paren { self.i += 1; }
        // Parse the scrutinee with the composite-literal `{` disabled, so the arm brace that follows
        // is not mistaken for a Go `P{...}` literal.
        self.no_brace_lit = true;
        let scrut = self.expr();
        self.no_brace_lit = false;
        let scrut = scrut?;
        if paren { self.eat_op(")")?; }
        // Java `switch (enumValue) { case RED: ... }`: switch on the ordinal, and rewrite each
        // enum constant label to its ordinal (resolved from the scrutinee's declared enum type).
        let mut scrut_enum: Option<(String, Vec<String>)> = None;
        if self.syn.host_jvm {
            if let Expr::Var(v) = &scrut {
                if let Some(tn) = self.declared_var_types.get(v).cloned() {
                    if let Some(e) = self.enums.iter().find(|(n, _)| *n == tn) {
                        scrut_enum = Some(e.clone());
                    }
                }
            }
        }
        let scrut = if scrut_enum.is_some() { Expr::Method(Box::new(scrut), String::from("ordinal"), Vec::new()) } else { scrut };
        self.eat_op("{")?;
        let mut arms: Vec<(Option<Expr>, Vec<Stmt>)> = Vec::new();
        while !self.at_op("}") && !matches!(self.peek(), Tk::Eof) {
            if self.at_op(";") || self.at_op(",") { self.i += 1; continue; }
            // default/wildcard arm: `else`, `default:`, `_ ->`
            let is_default = self.at_kw("else") || self.at_kw("default") || self.at_kw("_");
            // Kotlin `when` statement form: compile each arm into a full `__switchv`-style chain.
            // Collect all arms as (pattern-condition, body) and emit nested ifs at the end.
            if self.syn.kotlin && self.at_kw("when") {
                // Handled specially below by falling through to the generic parser after building.
            }
            let pat = if is_default {
                self.i += 1; // consume else/default/_
                None
            } else if self.at_kw("in") {
                // range pattern `in a..b`
                self.i += 1;
                let lo = self.expr()?;
                if self.at_op("..") { self.i += 1; }
                let hi = self.expr()?;
                let cond = Expr::Bin(BinOp::And, Box::new(Expr::Bin(BinOp::Ge, Box::new(scrut.clone()), Box::new(lo))), Box::new(Expr::Bin(BinOp::Le, Box::new(scrut.clone()), Box::new(hi))));
                Some(cond)
            } else {
                if self.at_kw("case") { self.i += 1; } // Go/C `case v:`
                // Arm pattern is a simple literal (int/string/bool) — parse just the atom so we
                // don't consume the following `->`/`=>`/`:` as part of an expression.
                let p = self.primary()?;
                // Enum constant label (`case RED:`) -> ordinal literal.
                let p = if let (Some((_, consts)), Expr::Var(c)) = (&scrut_enum, &p) {
                    if let Some(k) = consts.iter().position(|x| x == c) { Expr::Int(k as i64) } else { p }
                } else { p };
                Some(p)
            };
            // arm separator: `->`, `=>`, or `:`
            if self.at_op("->") || self.at_op("=>") || self.at_op(":") { self.i += 1; }
            // arm body: a braced block, or a run of statements until the next `case`/`default`/`}`.
            let body = if self.at_op("{") {
                self.parse_block_as_stmts()?
            } else {
                let mut b = alloc::vec::Vec::new();
                loop {
                    while self.at_op(";") || self.at_op(",") { self.i += 1; }
                    if self.at_op("}") || self.at_kw("case") || self.at_kw("default") || self.at_kw("else")
                        || matches!(self.peek(), Tk::Eof) { break; }
                    let st = self.parse_stmt()?;
                    // A `break` in a switch arm just ends the arm (no fallthrough); drop it so it is
                    // not mistaken for a loop break at emit.
                    if matches!(st, Stmt::Break) { break; }
                    b.push(st);
                }
                b
            };
            arms.push((pat, body));
            if self.at_op(";") || self.at_op(",") { self.i += 1; }
        }
        self.eat_op("}")?;
        // desugar: fold arms from last to first into nested if-else; default becomes the else.
        let mut else_branch: Vec<Stmt> = Vec::new();
        for (pat, body) in arms.into_iter().rev() {
            match pat {
                None => else_branch = body,
                Some(p) => {
                    let cond = Expr::Bin(BinOp::Eq, Box::new(scrut.clone()), Box::new(p));
                    else_branch = alloc::vec![Stmt::If(cond, body, else_branch)];
                }
            }
        }
        Ok(Stmt::Block(else_branch))
    }

    fn parse_for(&mut self) -> Result<Stmt, String> {
        // `foreach (T x in coll) body` (C#) — handled as a for-each directly.
        if self.at_kw("foreach") {
            self.i += 1;
            self.eat_op("(")?;
            return self.parse_foreach_header();
        }
        self.i += 1; // for
        // Go-style `for` has NO parentheses: `for cond { }` or `for init; cond; post { }`.
        if !self.at_op("(") {
            // Go range: `for _, x := range coll { }` / `for x := range coll { }`
            if let Some(r) = self.try_parse_range()? { return Ok(r); }
            // Swift: `for x in coll { }`.
            if let Some(r) = self.try_parse_swift_for()? { return Ok(r); }
            return self.parse_for_go();
        }
        // Scala: `for (x <- coll) { }` — inside parens, `<-` separator.
        if self.looks_like_scala_for() {
            self.eat_op("(")?;
            let var = self.ident()?;
            if self.at_op("<-") { self.i += 1; } else { self.eat_op("=")?; }
            self.no_brace_lit = true;
            let coll = self.expr();
            self.no_brace_lit = false;
            let coll = coll?;
            self.eat_op(")")?;
            let body = self.parse_block_as_stmts()?;
            return Ok(Stmt::ForEach(var, coll, body));
        }
        // `for (T x : coll)` (Java) / `for (x in coll)` (Kotlin/JS) — inside parens.
        if self.looks_like_foreach_paren() {
            self.eat_op("(")?;
            return self.parse_foreach_header();
        }
        // C-style `for (;;)` — an empty header means `for (; true; )`.
        if self.at_op(";") && matches!(self.peek_n(1), Tk::Op(";")) {
            self.i += 2;
            if self.at_op(")") { self.i += 1; }
            let body = self.parse_block_as_stmts()?;
            return Ok(Stmt::While(Expr::Bool(true), body));
        }
        self.eat_op("(")?;
        // init is a declaration/assignment or empty; it must NOT consume the ';' separator.
        let init = if self.at_op(";") {
            Stmt::ExprStmt(Expr::Int(0))
        } else if let Some(w) = matches!(self.peek(), Tk::Id(_)).then(|| if let Tk::Id(w)=self.peek().clone(){Some(w)}else{None}).flatten() {
            if self.syn.is_decl_kw(&w) || matches!(w.as_str(), "int"|"let"|"var"|"const"|"bool"|"long"|"double"|"float"|"char"|"String"|"boolean") {
                self.parse_decl_stmt_nosemi()?
            } else if matches!(self.peek_n(1), Tk::Op("=") | Tk::Op(":=")) {
                self.parse_assign_nosemi()?
            } else { self.parse_expr_stmt_nosemi()? }
        } else { self.parse_expr_stmt_nosemi()? };
        self.eat_op(";")?;
        let cond = if self.at_op(";") { Expr::Bool(true) } else { self.expr()? };
        self.eat_op(";")?;
        let post = if self.at_op(")") { None } else { Some(self.parse_expr_stmt_nosemi()?) };
        self.eat_op(")")?;
        let mut body = self.parse_block_as_stmts()?;
        if let Some(p) = post { crate::inject_post_into_continue(&mut body, &p); body.push(p); }
        // for (init; cond; post) body  ==  { init; while (cond) body }
        Ok(Stmt::Block(alloc::vec![init, Stmt::While(cond, body)]))
    }

    /// Go `for`: either `for cond { }` (a while), `for { }` (infinite), or
    /// `for init; cond; post { }` (three-clause).
    /// True if the upcoming `for (...)` is a for-each: `( [Type] x : coll)` or `(x in coll)`.
    fn looks_like_foreach_paren(&self) -> bool {
        // scan tokens from '(' up to the matching ')'; look for a top-level ':' or 'in' before ';'.
        let mut j = self.i; // at '('
        let mut depth = 0i32;
        while j < self.t.len() {
            match &self.t[j] {
                Tk::Op("(") => depth += 1,
                Tk::Op(")") => { depth -= 1; if depth == 0 { break; } }
                Tk::Op(";") if depth == 1 => return false,
                Tk::Op(":") if depth == 1 => return true,
                Tk::Id(w) if depth == 1 && (w == "in" || w == "of" || w == ":") => return true,
                _ => {}
            }
            j += 1;
        }
        false
    }

    /// Parse `( [Type] x : coll) body` or `(x in coll) body`; consumes the trailing `)` already eaten
    /// by the caller (the caller consumed the opening `(`). Also used by `foreach`.
    fn parse_foreach_header(&mut self) -> Result<Stmt, String> {
        // Skip an optional element type (`int`, `var`, `String`, user type).
        // Pattern: [Type] name (':' | 'in') coll ')'
        // If two Ids in a row, the first is the type; else the first Id is the variable.
        let save = self.i;
        let mut var: Option<String> = None;
        // Skip an optional `const`/`var`/`let`/`final` before a destructuring pattern.
        let save_decl = self.i;
        if matches!(self.peek(), Tk::Id(w) if matches!(w.as_str(), "const" | "var" | "let" | "final"))
            && matches!(self.peek_n(1), Tk::Op("[") | Tk::Op("{")) {
            self.i += 1;
        }
        // Destructuring for-each: `for (const [a, b] of ps)` — bind via a hidden loop var and
        // prepend destructuring lets to the body.
        if matches!(self.peek(), Tk::Op("[") | Tk::Op("{")) {
            let pat = self.parse_destr_pattern()?;
            if self.at_kw("of") || self.at_kw("in") { self.i += 1; }
            else if self.at_op(":") { self.i += 1; }
            self.no_brace_lit = true;
            let coll = self.expr();
            self.no_brace_lit = false;
            let coll = coll?;
            self.eat_op(")")?;
            let mut body = self.parse_block_as_stmts()?;
            let tmp = alloc::format!("__forv_{}", self.i);
            let mut binds: Vec<Stmt> = Vec::new();
            let src = Expr::Var(tmp.clone());
            for (key, bind, def) in pat {
                if let Some(rest) = key.strip_prefix("..") {
                    let len = Expr::Call(alloc::string::String::from("len"), alloc::vec![src.clone()]);
                    let sl = Expr::Call(alloc::string::String::from("__slice"), alloc::vec![src.clone(), Expr::Int(1), len]);
                    binds.push(Stmt::Let(rest.to_string(), None, sl));
                    continue;
                }
                let bind = bind.unwrap_or_else(|| key.clone());
                let val = if let Some(idx) = key.strip_prefix('#') {
                    let i: i64 = idx.parse().unwrap_or(0);
                    Expr::Index(Box::new(src.clone()), Box::new(Expr::Int(i)))
                } else {
                    Expr::Field(Box::new(src.clone()), key)
                };
                let val = match def {
                    Some(d) => {
                        let z = Expr::Int(0);
                        let isnz = Expr::Bin(BinOp::Ne, Box::new(val.clone()), Box::new(z));
                        Expr::Call(alloc::string::String::from("__ternary"), alloc::vec![isnz, val, d])
                    }
                    None => val,
                };
                binds.push(Stmt::Let(bind, None, val));
            }
            binds.extend(body);
            return Ok(Stmt::ForEach(tmp, coll, binds));
        }
        self.i = save_decl;
        // Qualified generic element type: `for (Map.Entry<K,V> e : m.entrySet())` /
        // `for (java.util.Map.Entry<K,V> e : ...)`. Consume `A.B<...> name` and keep the
        // simple type name in `declared_var_types` for the loop variable.
        if self.syn.host_jvm && matches!(self.peek(), Tk::Id(_)) {
            let save_q = self.i;
            let mut head = String::new();
            if let Tk::Id(w) = self.peek().clone() { head = w; self.i += 1; }
            while self.at_op(".") && matches!(self.peek_n(1), Tk::Id(_)) {
                self.i += 1;
                if let Tk::Id(w) = self.peek().clone() { head = w; self.i += 1; }
            }
            if self.at_op("<") {
                if let Some(targs) = self.scan_type_args_text() {
                    if matches!(self.peek(), Tk::Id(_)) {
                        let n = self.ident()?;
                        self.declared_var_types.insert(n.clone(), alloc::format!("{}<{}>", head, targs));
                        var = Some(n);
                        // fall through to the separator / collection parsing below
                        let mut handled = false;
                        if self.at_op(":") || self.at_op(":=") { self.i += 1; handled = true; }
                        else if self.at_kw("in") || self.at_kw("of") { self.i += 1; handled = true; }
                        let _ = handled;
                        self.no_brace_lit = true;
                        let coll = self.expr();
                        self.no_brace_lit = false;
                        let coll = coll?;
                        self.eat_op(")")?;
                        let body = self.parse_block_as_stmts()?;
                        return Ok(Stmt::ForEach(var.unwrap_or_else(|| String::from("_")), coll, body));
                    }
                }
            }
            self.i = save_q;
        }
        if let Tk::Id(a) = self.peek().clone() {
            // `Type name` only when the SECOND token is an identifier that is NOT the `in` separator.
            let second_is_var = matches!(self.peek_n(1), Tk::Id(n) if n != "in" && n != "range");
            if second_is_var || matches!(self.peek_n(1), Tk::Op("[")) {
                // skip an optional array suffix (`string[]`, `int[]`) after the element type
                self.i += 1;
                while self.at_op("[") {
                    self.i += 1;
                    while !self.at_op("]") && !matches!(self.peek(), Tk::Eof) { self.i += 1; }
                    if self.at_op("]") { self.i += 1; }
                }
                if let Tk::Id(n) = self.peek().clone() { var = Some(n); self.i += 1; }
            } else {
                var = Some(a); self.i += 1;
            }
            let _ = save;
        }
        // optional `:=` / `:` / `in` / `of`
        if self.at_op(":") || self.at_op(":=") { self.i += 1; }
        else if self.at_kw("in") || self.at_kw("of") { self.i += 1; }
        self.no_brace_lit = true;
        let coll = self.expr();
        self.no_brace_lit = false;
        let coll = coll?;
        self.eat_op(")")?;
        let body = self.parse_block_as_stmts()?;
        Ok(Stmt::ForEach(var.unwrap_or_else(|| String::from("_")), coll, body))
    }

    /// True if the upcoming `for (...)` is Scala's `for (x <- coll)`.
    fn looks_like_scala_for(&self) -> bool {
        let mut j = self.i;
        let mut depth = 0i32;
        while j < self.t.len() {
            match &self.t[j] {
                Tk::Op("(") => depth += 1,
                Tk::Op(")") => { depth -= 1; if depth == 0 { break; } }
                Tk::Op("<-") if depth == 1 => return true,
                Tk::Op(";") if depth == 1 => return false,
                _ => {}
            }
            j += 1;
        }
        false
    }

    /// Swift `for x in coll { }` (no parens). Returns None if not this form.
    fn try_parse_swift_for(&mut self) -> Result<Option<Stmt>, String> {
        // require `Id in ... {` (id followed by `in`)
        if !matches!(self.peek(), Tk::Id(_)) || !matches!(self.peek_n(1), Tk::Id(w) if w == "in") {
            return Ok(None);
        }
        let var = self.ident()?;
        self.i += 1; // in
        self.no_brace_lit = true;
        let coll = self.expr();
        self.no_brace_lit = false;
        let coll = coll?;
        let body = self.parse_block_as_stmts()?;
        Ok(Some(Stmt::ForEach(var, coll, body)))
    }

    /// Go `for _, x := range coll { }` / `for x := range coll { }`. Returns None if not this form.
    fn try_parse_range(&mut self) -> Result<Option<Stmt>, String> {
        let save = self.i;
        // scan for `range` before the block's `{`
        let mut j = self.i;
        let mut saw_range = false;
        while j < self.t.len() {
            match &self.t[j] {
                Tk::Op("{") => break,
                Tk::Id(w) if w == "range" => { saw_range = true; break; }
                _ => {}
            }
            j += 1;
        }
        if !saw_range { self.i = save; return Ok(None); }
        // [key,] value := range coll — take the LAST var before `:=`/`range` as the element.
        let mut var: Option<String> = None;
        while let Tk::Id(n) = self.peek().clone() {
            if n == "range" { break; }
            var = if n == "_" { None } else { Some(n) };
            self.i += 1;
            if self.at_op(",") { self.i += 1; continue; } else { break; }
        }
        // `:=` or `=`
        if self.at_op(":=") || self.at_op("=") { self.i += 1; }
        // `range`
        if self.at_kw("range") { self.i += 1; }
        // The block `{` follows the collection; disable composite-literal parsing so `a {` isn't
        // read as `a{...}`.
        self.no_brace_lit = true;
        let coll = self.expr();
        self.no_brace_lit = false;
        let coll = coll?;
        let body = self.parse_block_as_stmts()?;
        Ok(Some(Stmt::ForEach(var.unwrap_or_else(|| String::from("_")), coll, body)))
    }

    fn parse_for_go(&mut self) -> Result<Stmt, String> {
        // `for { }` — infinite loop: while true
        if self.at_op("{") {
            let body = self.parse_block_as_stmts()?;
            let t = Expr::Bool(true);
            return Ok(Stmt::While(t, body));
        }
        // Parse the header up to `{`. Forms: `cond`, or `init; cond; post`.
        // Try three-clause: an init statement followed by ';'.
        // We peek by attempting an init statement if the header has a top-level ';'.
        // Simplest: parse a statement-like init, then if ';' present it's three-clause.
        // Detect: scan tokens for a ';' before the matching '{'.
        let has_semi = {
            let mut j = self.i;
            let mut depth = 0i32;
            let mut found = false;
            while j < self.t.len() {
                match &self.t[j] {
                    Tk::Op("(") | Tk::Op("[") => depth += 1,
                    Tk::Op(")") | Tk::Op("]") => depth -= 1,
                    Tk::Op(";") if depth == 0 => { found = true; break; }
                    Tk::Op("{") if depth == 0 => break,
                    _ => {}
                }
                j += 1;
            }
            found
        };
        if has_semi {
            // init; cond; post
            // init: `i := 0` or `i = 0` or `var i = 0`
            let init = self.parse_go_for_init()?;
            self.eat_op(";")?;
            let cond = if self.at_op(";") { Expr::Bool(true) } else { self.expr()? };
            self.eat_op(";")?;
            // post may be an assignment (`i = i + 1`) rather than a plain expression.
            let post_stmt = if self.at_op("{") { None } else { Some(self.parse_go_for_post()?) };
            let mut body = self.parse_block_as_stmts()?;
            if let Some(ref p) = post_stmt { crate::inject_post_into_continue(&mut body, p); }
            if let Some(p) = post_stmt { body.push(p); }
            return Ok(Stmt::Block(alloc::vec![init, Stmt::While(cond, body)]));
        }
        // just `for cond { }`
        let cond = self.expr()?;
        let body = self.parse_block_as_stmts()?;
        Ok(Stmt::While(cond, body))
    }

    /// Go for-post: `i = i + 1` (assignment) or `i++`-like expression.
    fn parse_go_for_post(&mut self) -> Result<Stmt, String> {
        self.parse_expr_stmt_nosemi()
    }

    /// Go for-init: `i := 0`, `i = 0`, or `var i = 0`.
    /// `int i = 0` / `let i = 0` without consuming the trailing `;` (for C-style for-init).
    fn parse_decl_stmt_nosemi(&mut self) -> Result<Stmt, String> {
        let w = if let Tk::Id(w) = self.peek().clone() { w } else { return Err("demo: decl".into()) };
        let dt = type_of_keyword(&w);
        self.i += 1;
        let name = self.ident()?;
        let ann = if self.at_op(":") { self.i += 1; Some(self.ty()?) } else { None };
        let dt = ann.or(dt);
        let e = if self.at_op("=") || self.at_op(":=") { self.i += 1; self.expr()? } else { Expr::Int(0) };
        Ok(Stmt::Let(name, dt, e))
    }
    /// `i = e` / `i := e` without consuming `;`.
    fn parse_assign_nosemi(&mut self) -> Result<Stmt, String> {
        let name = self.ident()?;
        if self.at_op(":=") { self.i += 1; let e = self.expr()?; return Ok(Stmt::Let(name, None, e)); }
        self.eat_op("=")?;
        let e = self.expr()?;
        Ok(Stmt::Assign(name, e))
    }
    fn parse_expr_stmt_nosemi(&mut self) -> Result<Stmt, String> {
        let e = self.expr()?;
        // Postfix increment/decrement: `i++` / `i--` (C-style for-post).
        if self.at_op("++") || self.at_op("--") {
            let op = if self.at_op("++") { BinOp::Add } else { BinOp::Sub };
            self.i += 1;
            let one = || Box::new(Expr::Int(1));
            return Ok(match e {
                Expr::Var(n) => { let r = Expr::Var(n.clone()); Stmt::Assign(n, Expr::Bin(op, Box::new(r), one())) }
                Expr::Field(b, f) => { let r = Expr::Field(b.clone(), f.clone()); Stmt::FieldAssign(*b, f, Expr::Bin(op, Box::new(r), one())) }
                Expr::Index(a, idx) => { let r = Expr::Index(a.clone(), idx.clone()); Stmt::IndexAssign(*a, *idx, Expr::Bin(op, Box::new(r), one())) }
                _ => return Err("demo: bad ++ target".to_string()),
            });
        }
        if self.at_op(":=") { self.i += 1; let rhs = self.expr()?; if let Expr::Var(n)=e { return Ok(Stmt::Let(n,None,rhs)); } }
        let compound = if self.at_op("+=") { Some(BinOp::Add) }
            else if self.at_op("-=") { Some(BinOp::Sub) }
            else if self.at_op("*=") { Some(BinOp::Mul) }
            else if self.at_op("/=") { Some(BinOp::Div) } else { None };
        if self.at_op("=") || compound.is_some() {
            self.i += 1;
            let rhs0 = self.expr()?;
            let rhs = match compound { Some(op) => Expr::Bin(op, Box::new(e.clone()), Box::new(rhs0)), None => rhs0 };
            return Ok(match e {
                Expr::Var(n) => Stmt::Assign(n, rhs),
                Expr::Field(b, f) => Stmt::FieldAssign(*b, f, rhs),
                Expr::Index(a, idx) => Stmt::IndexAssign(*a, *idx, rhs),
                _ => return Err("demo: bad assignment target".to_string()),
            });
        }
        Ok(Stmt::ExprStmt(e))
    }

    fn parse_go_for_init(&mut self) -> Result<Stmt, String> {
        if let Tk::Id(w) = self.peek().clone() {
            if self.syn.is_decl_kw(&w) { return self.parse_stmt(); }
        }
        if let (Tk::Id(name), Tk::Op(op)) = (self.peek().clone(), self.peek_n(1).clone()) {
            if op == ":=" {
                self.i += 2;
                let e = self.expr()?;
                return Ok(Stmt::Let(name, None, e));
            }
        }
        // `i = e`
        let e = self.expr()?;
        if self.at_op("=") {
            self.i += 1;
            let rhs = self.expr()?;
            if let Expr::Var(n) = e { return Ok(Stmt::Assign(n, rhs)); }
        }
        Ok(Stmt::ExprStmt(e))
    }

    // expression precedence
    /// Parse a parenthesized call argument list (already consumed the `(`). Handles Dart named
    /// arguments `name: expr` (the label is dropped: positional order is used) and Kotlin trailing
    /// lambda blocks after the closing `)`.
    fn parse_call_args(&mut self) -> Result<Vec<Expr>, String> {
        let mut args = Vec::new();
        if !self.at_op(")") {
            loop {
                if self.at_op(")") { break; }
                // Named argument `label: expr` (Dart): keep the name so the emitter binds by
                // parameter name rather than by position.
                if self.syn.dart && matches!(self.peek(), Tk::Id(_)) && matches!(self.peek_n(1), Tk::Op(":")) {
                    let nm = self.ident()?;
                    self.i += 1; // :
                    let v = self.expr()?;
                    args.push(Expr::Call(alloc::string::String::from("__named"), alloc::vec![Expr::Str(nm), v]));
                    if self.at_op(",") { self.i += 1; continue; } else { break; }
                }
                // Kotlin named arguments `f(x = 5)`: keep the name so the emitter can bind by field.
                if self.syn.kotlin && matches!(self.peek(), Tk::Id(_)) && matches!(self.peek_n(1), Tk::Op("=")) {
                    let nm = self.ident()?;
                    self.i += 1; // =
                    let v = self.expr()?;
                    args.push(Expr::Call(alloc::string::String::from("__named"), alloc::vec![Expr::Str(nm), v]));
                    if self.at_op(",") { self.i += 1; continue; } else { break; }
                }
                if self.at_op("...") {
                    self.i += 1;
                    let e = self.expr()?;
                    args.push(Expr::Call(alloc::string::String::from("__spread"), alloc::vec![e]));
                } else {
                    args.push(self.expr()?);
                }
                if self.at_op(",") { self.i += 1; } else { break; }
            }
        }
        self.eat_op(")")?;
        Ok(args)
    }

    fn expr(&mut self) -> Result<Expr, String> {
        // Lambda: `x -> body` / `x => body` (single param) or `(a, b) -> body` / `(a, b) => body`.
        if let Some(lam) = self.try_lambda()? { return Ok(lam); }
        // Value-producing `if`: `if (c) a else b` where the arms are expressions (no `{` block),
        // e.g. Scala `if (n < 2) 1 else n * fact(n-1)`. Lower to `__ternary` (a real select at emit).
        if self.at_kw("if") {
            // Only treat as an expression if it is NOT a `{`-block statement form; statement-position
            // `if` is handled earlier by parse_stmt, so reaching here with `if` means expression use.
            let save = self.i;
            self.i += 1;
            let c = if self.at_op("(") {
                self.i += 1; let c = self.expr()?; self.eat_op(")")?; c
            } else { self.expr()? };
            // If the arms are block form, this was really a statement — rewind and let the caller
            // (parse_stmt) handle it. We only accept expression arms here.
            if self.at_op("{") { self.i = save; }
            else {
                let a = self.expr()?;
                if self.at_kw("else") { self.i += 1; let b = self.expr()?;
                    return Ok(Expr::Call(alloc::string::String::from("__ternary"), alloc::vec![c, a, b]));
                }
                // no else: not a value-if; rewind.
                self.i = save;
            }
        }
        let mut cond = self.or()?;
        // Kotlin infix ranges: `a downTo b` (descending) and `a until b` (exclusive).
        while self.syn.kotlin && (self.at_kw("downTo") || self.at_kw("until")) {
            let down = self.at_kw("downTo");
            self.i += 1;
            let v = self.or()?;
            if down {
                cond = Expr::Call(alloc::string::String::from("__down_to"), alloc::vec![cond, v]);
            } else {
                cond = Expr::Call(alloc::string::String::from("__until"), alloc::vec![cond, v]);
            }
        }
        // Kotlin infix `k to v` -> Pair(k, v) (for mapOf).
        while self.syn.kotlin && self.at_kw("to") {
            self.i += 1;
            let v = self.or()?;
            cond = Expr::Call(alloc::string::String::from("Pair"), alloc::vec![cond, v]);
        }
        // Elvis `a ?: b` (Kotlin) / null-coalescing `a ?? b` (Dart): if a is "null" (0) use b.
        if self.at_op("?:") || self.at_op("??") {
            self.i += 1;
            let b = self.expr()?;
            let z = Expr::Int(0);
            let is_null = Expr::Bin(BinOp::Eq, Box::new(cond.clone()), Box::new(z));
            return Ok(Expr::Call(alloc::string::String::from("__ternary"), alloc::vec![is_null, b, cond]));
        }
        if self.at_op("?") {
            self.i += 1;
            let a = self.expr()?;
            self.eat_op(":")?;
            let b = self.expr()?;
            // c ? a : b  ==  if c then a else b — encoded as an If that yields a value is awkward
            // in this AST, so lower to `(cond ? a : b)` via an arithmetic select: a*cond + b*!cond
            // is wrong for non-numeric; instead attach as a dedicated conditional expression using
            // the If stmt is not an expression. We reuse Bin with a sentinel via Call("__ternary").
            return Ok(Expr::Call(alloc::string::String::from("__ternary"), alloc::vec![cond, a, b]));
        }
        Ok(cond)
    }
    fn or(&mut self) -> Result<Expr, String> {
        let mut l = self.and()?;
        while self.at_op("||") || self.at_kw("or") {
            self.i += 1; let r = self.and()?; l = Expr::Bin(BinOp::Or, Box::new(l), Box::new(r));
        }
        Ok(l)
    }
    fn and(&mut self) -> Result<Expr, String> {
        let mut l = self.cmp()?;
        while self.at_op("&&") || self.at_kw("and") {
            self.i += 1; let r = self.cmp()?; l = Expr::Bin(BinOp::And, Box::new(l), Box::new(r));
        }
        Ok(l)
    }
    /// Try to parse a lambda at the current position. Returns Some(lambda) if the token stream
    /// is `ident -> <expr>`, `ident => <expr>`, or `( ids ) -> / => <expr>`; otherwise None (rewinds).
    /// Is the current `{` the start of a Kotlin brace lambda `{ x -> ... }` / `{ it * 2 }`?
    /// True when the brace is not a map/record literal or a block statement.
    /// Like `is_brace_lambda`, but the current token is the `{` at `self.i` (not yet consumed).
    fn is_brace_lambda_at(&self, _off: usize) -> bool {
        let mut j = self.i + 1;
        let mut depth = 1i32;
        while j < self.t.len() {
            match &self.t[j] {
                Tk::Op("{") => depth += 1,
                Tk::Op("}") => { depth -= 1; if depth == 0 { break; } }
                Tk::Op("->") if depth == 1 => { return true; }
                _ => {}
            }
            j += 1;
        }
        if let Some(Tk::Id(w)) = self.t.get(self.i + 1) {
            if w == "it" { return true; }
        }
        // Zero-parameter trailing block lambda `repeat(4) { s += 1 }` / `xs.forEach { ... }`:
        // any brace block that is not a record/map literal (`ident :`) qualifies when used as a
        // trailing argument after `)`.
        if self.syn.kotlin || self.syn.dart {
            let is_record = matches!(self.t.get(self.i + 1), Some(Tk::Id(_))) && matches!(self.t.get(self.i + 2), Some(Tk::Op(o)) if *o == ":");
            if !is_record { return true; }
        }
        false
    }

    fn is_brace_lambda(&self) -> bool {
        // Called right AFTER the opening `{` was consumed: scan for a top-level `->` before `}`.
        let mut j = self.i;
        let mut depth = 1i32;
        while j < self.t.len() {
            match &self.t[j] {
                Tk::Op("{") => depth += 1,
                Tk::Op("}") => { depth -= 1; if depth == 0 { break; } }
                Tk::Op("->") if depth == 1 => { return true; }
                _ => {}
            }
            j += 1;
        }
        // `{ it * 2 }` form: starts with `it`.
        if let Some(Tk::Id(w)) = self.t.get(self.i) {
            if w == "it" { return true; }
        }
        // Zero-parameter trailing block lambda `{ s += 1 }` (after a call, never a record literal).
        if self.syn.kotlin || self.syn.dart {
            let is_record = matches!(self.t.get(self.i), Some(Tk::Id(_))) && matches!(self.t.get(self.i + 1), Some(Tk::Op(o)) if *o == ":");
            if !is_record { return true; }
        }
        false
    }

    fn try_lambda(&mut self) -> Result<Option<Expr>, String> {
        let arrow = |op: &str| op == "->" || op == "=>";
        let save = self.i;
        // Single bare param: `x -> ...`
        if let Tk::Id(p) = self.peek().clone() {
            // don't treat keywords as params
            if !is_type_keyword(&p) && !matches!(p.as_str(), "if"|"while"|"for"|"return"|"print"|"new"|"this"|"true"|"false") {
                if matches!(self.peek_n(1), Tk::Op(o) if arrow(o)) {
                    self.i += 2; // ident, arrow
                    let body = self.parse_lambda_body()?;
                    return Ok(Some(Expr::Lambda(alloc::vec![p], body)));
                }
            }
        }
        // Destructuring parameter `({a, b}) => ...` / `([a, b]) => ...`.
        if self.at_op("(") && matches!(self.peek_n(1), Tk::Op("{") | Tk::Op("[")) {
            let save2 = self.i;
            self.i += 1; // (
            let pat = self.parse_destr_pattern()?;
            if self.at_op(")") {
                self.i += 1;
                if self.at_op("=>") || self.at_op("->") {
                    self.i += 1;
                    let body = self.parse_lambda_body()?;
                    let tmp = alloc::string::String::from("__arg");
                    let mut out: Vec<Stmt> = Vec::new();
                    for (key, bind, def) in pat {
                        let bind = bind.unwrap_or_else(|| key.clone());
                        let src = Expr::Var(tmp.clone());
                        let val = if let Some(idx) = key.strip_prefix('#') {
                            let i: i64 = idx.parse().unwrap_or(0);
                            Expr::Index(Box::new(src), Box::new(Expr::Int(i)))
                        } else {
                            Expr::Field(Box::new(src), key)
                        };
                        let val = match def {
                            Some(d) => {
                                let z = Expr::Int(0);
                                let isnz = Expr::Bin(BinOp::Ne, Box::new(val.clone()), Box::new(z));
                                Expr::Call(alloc::string::String::from("__ternary"), alloc::vec![isnz, val, d])
                            }
                            None => val,
                        };
                        out.push(Stmt::Let(bind, None, val));
                    }
                    out.extend(body);
                    return Ok(Some(Expr::Lambda(alloc::vec![tmp], out)));
                }
            }
            self.i = save2;
        }
        // Parenthesised params: `(a, b) -> ...`, Dart `(x) { ... }` / `() async { ... }`, and
        // typed Dart params `(Pointer<Void> a, Pointer<Void> b) { ... }`.
        if self.at_op("(") {
            // Scan for the matching ')'
            let mut depth = 0i32;
            let mut j = self.i;
            j += 1; // skip '('
            let mut d2 = 1i32;
            while j < self.t.len() {
                match &self.t[j] {
                    Tk::Op("(") | Tk::Op("[") | Tk::Op("{") | Tk::Op("<") => d2 += 1,
                    Tk::Op(")") | Tk::Op("]") | Tk::Op("}") | Tk::Op(">") => {
                        // only treat `)` as the closer at depth 1
                        if matches!(&self.t[j], Tk::Op(")")) && d2 == 1 { j += 1; break; }
                        d2 -= 1;
                    }
                    Tk::Eof => break,
                    _ => {}
                }
                j += 1;
            }
            // j is just past ')'
            let after = self.t.get(j).cloned();
            let is_arrow = matches!(&after, Some(Tk::Op(o)) if arrow(o));
            let is_block = self.syn.dart && matches!(&after, Some(Tk::Op(o)) if *o == "{");
            let is_async = self.syn.dart && matches!(&after, Some(Tk::Id(w)) if w == "async");
            if depth == 0 && (is_arrow || is_block || is_async) {
                // Parse parameter names from the inner token slice: each comma-separated piece is
                // either a bare identifier or `Type name` (Dart typed lambda parameter).
                let inner = &self.t[self.i + 1..j - 1];
                let mut params: Vec<String> = Vec::new();
                let mut cur: Vec<Tk> = Vec::new();
                let mut d = 0i32;
                let mut pieces: Vec<Vec<Tk>> = Vec::new();
                for tk in inner {
                    match tk {
                        Tk::Op("(") | Tk::Op("[") | Tk::Op("{") | Tk::Op("<") => { d += 1; cur.push(tk.clone()); }
                        Tk::Op(")") | Tk::Op("]") | Tk::Op("}") | Tk::Op(">") => { if d > 0 { d -= 1; } cur.push(tk.clone()); }
                        Tk::Op(",") if d == 0 => { pieces.push(core::mem::take(&mut cur)); }
                        _ => cur.push(tk.clone()),
                    }
                }
                if !cur.is_empty() { pieces.push(cur); }
                let mut ok = true;
                for piece in pieces {
                    if piece.is_empty() { continue; }
                    // last identifier in the piece is the parameter name
                    let mut name: Option<String> = None;
                    for tk in piece.iter().rev() {
                        if let Tk::Id(w) = tk { name = Some(w.clone()); break; }
                    }
                    match name {
                        Some(n) => params.push(n),
                        None => { ok = false; break; }
                    }
                }
                if ok {
                    if is_arrow {
                        self.i = j + 1;
                    } else if is_block {
                        self.i = j;
                    } else {
                        // async lambda: `async { ... }` or `async => expr`
                        let j2 = j + 1;
                        if matches!(self.t.get(j2), Some(Tk::Op(o)) if *o == "{") {
                            self.i = j2;
                        } else if matches!(self.t.get(j2), Some(Tk::Op(o)) if *o == "=>") {
                            self.i = j2 + 1;
                        } else { self.i = save; return Ok(None); }
                    }
                    let body = self.parse_lambda_body()?;
                    return Ok(Some(Expr::Lambda(params, body)));
                }
            }
        }
        self.i = save;
        Ok(None)
    }

    /// Parse a lambda body: a `{ stmts }` block, or a single expression (which becomes a return).
    fn parse_lambda_body(&mut self) -> Result<Vec<Stmt>, String> {
        if self.at_op("{") {
            self.i += 1;
            let body = self.parse_block_body()?;
            Ok(body)
        } else {
            let e = self.expr()?;
            Ok(alloc::vec![Stmt::Return(e)])
        }
    }

    fn cmp(&mut self) -> Result<Expr, String> {
        let mut l = self.add()?;
        loop {
            // Kotlin/C# `x is T` (and Dart generic `x is Box<int>` / `x is List<int>`): real
            // runtime type test against the object's class tag (plus reified type arguments).
            if self.at_kw("is") && matches!(self.peek_n(1), Tk::Id(_)) {
                // Do not steal `when (s) { is A -> ... }` arms.
                let is_when_arm = matches!(self.t.get(self.i + 2), Some(Tk::Op(o)) if *o == "->");
                if !is_when_arm {
                    self.i += 1;
                    let mut tyname = self.ident()?;
                    if self.at_op("<") {
                        if let Some(targs) = self.scan_type_args_text() {
                            tyname = alloc::format!("{}<{}>", tyname, targs);
                        }
                    }
                    if self.at_op("?") { self.i += 1; }
                    l = Expr::Call(alloc::string::String::from("__is_type"), alloc::vec![l, Expr::Str(tyname)]);
                    continue;
                }
            }
            if self.at_kw("as") && matches!(self.peek_n(1), Tk::Id(_)) && !self.syn.kotlin {
                self.i += 2;
                continue;
            }
            // Java `x instanceof T` / pattern matching `x instanceof T s`.
            if self.at_kw("instanceof") {
                self.i += 1;
                let ty = self.ident()?;
                if self.at_op("<") {
                    let mut depth = 0i32;
                    while !matches!(self.peek(), Tk::Eof) {
                        if self.at_op("<") { depth += 1; } else if self.at_op(">") { depth -= 1; if depth == 0 { self.i += 1; break; } }
                        self.i += 1;
                    }
                }
                let bind = if let Tk::Id(n) = self.peek().clone() {
                    if !matches!(n.as_str(), "and" | "or" | "else") && !self.at_op(")") { self.i += 1; n } else { String::new() }
                } else { String::new() };
                l = Expr::Call(alloc::string::String::from("__instanceof"), alloc::vec![l, Expr::Str(ty), Expr::Str(bind)]);
                continue;
            }
            let op = if self.at_op("==") { BinOp::Eq } else if self.at_op("!=") { BinOp::Ne }
                else if self.at_op("<=") { BinOp::Le } else if self.at_op(">=") { BinOp::Ge }
                else if self.at_op("<") { BinOp::Lt } else if self.at_op(">") { BinOp::Gt } else { break };
            self.i += 1; let r = self.add()?; l = Expr::Bin(op, Box::new(l), Box::new(r));
        }
        Ok(l)
    }
    fn add(&mut self) -> Result<Expr, String> {
        let mut l = self.mul()?;
        loop {
            if self.syn.kotlin && self.at_op("..") {
                self.i += 1;
                let r = self.mul()?;
                let mut rng = Expr::Call(alloc::string::String::from("__range"), alloc::vec![l.clone(), r]);
                if self.at_kw("step") {
                    self.i += 1;
                    let st = self.mul()?;
                    rng = Expr::Call(alloc::string::String::from("__range_step"), alloc::vec![l, rng, st]);
                }
                l = rng;
                continue;
            }
            let op = if self.at_op("+") { BinOp::Add } else if self.at_op("-") { BinOp::Sub } else { break };
            self.i += 1; let r = self.mul()?; l = Expr::Bin(op, Box::new(l), Box::new(r));
        }
        Ok(l)
    }
    fn mul(&mut self) -> Result<Expr, String> {
        let mut l = self.unary()?;
        loop {
            let is_int_div = self.at_op("~/");
            let op = if self.at_op("*") { BinOp::Mul } else if self.at_op("/") || self.at_op("~/") { BinOp::Div }
                else if self.at_op("%") { BinOp::Mod } else { break };
            self.i += 1; let r = self.unary()?;
            l = if is_int_div {
                // Dart truncating integer division `~/`.
                Expr::Call(alloc::string::String::from("__dart_int_div"), alloc::vec![l, r])
            } else { Expr::Bin(op, Box::new(l), Box::new(r)) };
        }
        Ok(l)
    }
    fn unary(&mut self) -> Result<Expr, String> {
        // Java/C cast: `(int) x`, `(double) x`, `(char) x`, `(Object) x` — a parenthesised type
        // keyword immediately followed by an operand is a cast (the emitter sees `__cast`).
        if self.at_op("(") {
            if let Tk::Id(w) = self.peek_n(1).clone() {
                if is_type_keyword(&w) && matches!(self.peek_n(2), Tk::Op(")")) {
                    self.i += 3;
                    let inner = self.unary()?;
                    let ty = match w.as_str() {
                        "int" | "char" | "short" | "byte" => "i64",
                        "double" | "float" => "f64",
                        _ => "any",
                    };
                    return Ok(Expr::Call(alloc::string::String::from("__cast"), alloc::vec![Expr::Str(ty.to_string()), inner]));
                }
                // Java reference-type cast `(HttpURLConnection) u.openConnection()`: identity cast.
                if !is_type_keyword(&w)
                    && matches!(w.chars().next(), Some(c) if c.is_uppercase())
                    && matches!(self.peek_n(2), Tk::Op(")"))
                {
                    // Only when followed by an operand that begins a primary (not an operator like `+`/`;`).
                    let nxt = self.t.get(self.i + 3).cloned();
                    let is_cast_operand = match nxt {
                        Some(Tk::Id(_)) | Some(Tk::Num(_)) | Some(Tk::Str(_)) | Some(Tk::Op("(")) | Some(Tk::Op("!")) => true,
                        _ => false,
                    };
                    if is_cast_operand {
                        self.i += 3;
                        let inner = self.unary()?;
                        return Ok(Expr::Call(alloc::string::String::from("__cast"), alloc::vec![Expr::Str(alloc::format!("ref:{}", w)), inner]));
                    }
                }
            }
        }
        if self.at_kw("try") && (self.syn.kotlin || self.syn.dart) {
            // `try { body } catch (e: E) { handler }` in expression position.
            self.i += 1;
            self.eat_op("{")?;
            let tbody = self.parse_block_body()?;
            let mut hbody: Vec<Stmt> = Vec::new();
            if self.at_kw("catch") {
                self.i += 1;
                if self.at_op("(") { self.i += 1; while !self.at_op(")") && !matches!(self.peek(), Tk::Eof) { self.i += 1; } self.eat_op(")")?; }
                if self.at_op("{") { self.i += 1; hbody = self.parse_block_body()?; }
            }
            let mk = |b: Vec<Stmt>| {
                let mut bb = b;
                if let Some(Stmt::ExprStmt(e)) = bb.last().cloned() { bb.pop(); bb.push(Stmt::Return(e)); }
                Expr::Lambda(Vec::new(), bb)
            };
            return Ok(Expr::Call(alloc::string::String::from("__try_expr"), alloc::vec![mk(tbody), mk(hbody)]));
        }
        if self.at_kw("await") { self.i += 1; if let Some(e) = self.try_lambda()? { return Ok(e); } return Ok(Expr::Call(alloc::string::String::from("__await"), alloc::vec![self.unary()?])); }
        if self.at_op("-") { self.i += 1; return Ok(Expr::Neg(Box::new(self.unary()?))); }
        if self.at_op("!") || self.at_kw("not") { self.i += 1; return Ok(Expr::Not(Box::new(self.unary()?))); }
        if self.at_op("&") || self.at_op("*") || self.at_op("~") { self.i += 1; return self.unary(); }
        self.postfix()
    }
    fn postfix(&mut self) -> Result<Expr, String> {
        let mut e = self.primary()?;
        loop {
            if self.at_op("!!") && self.syn.kotlin {
                // Kotlin non-null assertion `s!!` — no-op in the demo subset.
                self.i += 1;
                continue;
            }
            if self.at_op("!") && self.syn.dart {
                // Dart non-null assertion `expr!` — identity in the demo subset.
                self.i += 1;
                continue;
            }
            if self.at_op("?.") && self.syn.host_js {
                // JS optional chaining `o?.k` / `o?.m(args)` / `o?.[i]`: evaluate the receiver, and
                // when it is null the whole access yields 0 (no evaluation of the rest).
                self.i += 1;
                if self.at_op("[") {
                    self.i += 1;
                    let idx = self.expr()?;
                    self.eat_op("]")?;
                    let idx_name = alloc::format!("__si_{}", self.i);
                    let body = Expr::Lambda(
                        alloc::vec![String::from("__v")],
                        alloc::vec![Stmt::Return(Expr::Index(Box::new(Expr::Var(String::from("__v"))), Box::new(Expr::Var(idx_name.clone()))))],
                    );
                    // Bind the index once, then safely evaluate the access with it in scope.
                    let wrap = Expr::Lambda(
                        alloc::vec![idx_name.clone()],
                        alloc::vec![Stmt::Return(Expr::Call(alloc::string::String::from("__safe"), alloc::vec![e, body]))],
                    );
                    e = Expr::Call(alloc::string::String::from("__apply"), alloc::vec![wrap, idx]);
                    continue;
                }
                let f = self.ident()?;
                if self.at_op("(") {
                    self.i += 1;
                    let args = self.parse_call_args()?;
                    let call = Expr::Method(Box::new(Expr::Var(String::from("__v"))), f, args);
                    let body = Expr::Lambda(alloc::vec![String::from("__v")], alloc::vec![Stmt::Return(call)]);
                    e = Expr::Call(alloc::string::String::from("__safe"), alloc::vec![e, body]);
                } else {
                    let prop = if (f == "length" || f == "size") && self.syn.memory == MemoryModel::Dynamic {
                        Expr::Call(alloc::string::String::from("len"), alloc::vec![Expr::Var(String::from("__v"))])
                    } else {
                        Expr::Field(Box::new(Expr::Var(String::from("__v"))), f.clone())
                    };
                    let body = Expr::Lambda(alloc::vec![String::from("__v")], alloc::vec![Stmt::Return(prop)]);
                    e = Expr::Call(alloc::string::String::from("__safe"), alloc::vec![e, body]);
                }
                continue;
            }
            if self.at_op("?.") && (self.syn.kotlin || self.syn.dart) {
                // Kotlin safe call `s?.length` / `s?.f()`: evaluate receiver, if null result is 0,
                // else property/method. Lowered as `__safe(recv, __lambda)`.
                self.i += 1;
                let f = self.ident()?;
                if self.at_op("(") {
                    self.i += 1;
                    let mut args = Vec::new();
                    args = self.parse_call_args()?;
                    let call = Expr::Method(Box::new(Expr::Var(String::from("__v"))), f, args);
                    let body = Expr::Lambda(alloc::vec![String::from("__v")], alloc::vec![Stmt::Return(call)]);
                    e = Expr::Call(alloc::string::String::from("__safe"), alloc::vec![e, body]);
                } else {
                    // `?.prop`: if recv null then 0 else recv.prop (`length`/`size` -> len(recv)).
                    let prop = if f == "length" || f == "size" {
                        Expr::Call(alloc::string::String::from("len"), alloc::vec![Expr::Var(String::from("__v"))])
                    } else {
                        Expr::Field(Box::new(Expr::Var(String::from("__v"))), f.clone())
                    };
                    let body = Expr::Lambda(alloc::vec![String::from("__v")], alloc::vec![Stmt::Return(prop)]);
                    e = Expr::Call(alloc::string::String::from("__safe"), alloc::vec![e, body]);
                }
                continue;
            }
            if self.at_op("..") && self.syn.dart {
                // Dart cascade `P()..x = 42..m()` — apply ops to the receiver and return it.
                let mut ops: Vec<Expr> = Vec::new();
                while self.at_op("..") {
                    self.i += 1;
                    let f = self.ident()?;
                    if self.at_op("(") {
                        self.i += 1;
                        let mut args = Vec::new();
                        if !self.at_op(")") { loop { args.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } } }
                        self.eat_op(")")?;
                        ops.push(Expr::Call(alloc::string::String::from("__ccall"), alloc::vec![Expr::Str(f), Expr::List(args)]));
                    } else if self.at_op("=") {
                        self.i += 1;
                        let v = self.expr()?;
                        ops.push(Expr::Call(alloc::string::String::from("__cset"), alloc::vec![Expr::Str(f), v]));
                    } else {
                        ops.push(Expr::Call(alloc::string::String::from("__cget"), alloc::vec![Expr::Str(f)]));
                    }
                }
                e = Expr::Call(alloc::string::String::from("__cascade"), alloc::vec![e, Expr::List(ops)]);
                continue;
            }
            // Dart generic constructor call `Box<int>(42)` / generic function call
            // `id<int>(42)`: a bare (or qualified) name followed by a balanced type-argument list
            // and a call `(`. Emitted as `__new_Name<args>(...)` / `Name<args>(...)` so the
            // monomorphization pass instantiates per concrete type arguments.
            if self.syn.dart && self.at_op("<") {
                if let Expr::Var(tn) = &e {
                    if matches!(tn.chars().next(), Some(c) if c.is_uppercase() || self.fn_names.contains(tn.as_str()) || tn == "id") || !tn.is_empty() {
                        let save2 = self.i;
                        if let Some(args_txt) = self.scan_type_args_text() {
                            if self.at_op("(") {
                                self.i += 1;
                                let args = self.parse_call_args()?;
                                let full = alloc::format!("{}<{}>", tn, args_txt);
                                e = if matches!(tn.chars().next(), Some(c) if c.is_uppercase())
                                    && !self.fn_names.contains(tn.as_str())
                                {
                                    // Construct a generic class instance: `__new_Box<int>(args)`.
                                    Expr::Call(alloc::format!("__new_{}", full), args)
                                } else if matches!(tn.as_str(), "List" | "Set" | "Iterable" | "Map") {
                                    Expr::Call(alloc::format!("__new_{}", full), args)
                                } else {
                                    Expr::Call(full, args)
                                };
                                continue;
                            }
                        }
                        self.i = save2;
                    }
                }
            }
            // Kotlin `select<T> { branch; ... }`: generic type argument before the brace block.
            if self.syn.kotlin && self.at_op("<") {
                if let Expr::Var(nm) = &e {
                    if nm == "select" {
                        let save = self.i;
                        if self.scan_type_args_text().is_some() && self.at_op("{") {
                            let body = self.parse_block_as_stmts()?;
                            e = Expr::Call(String::from("select"), alloc::vec![Expr::Lambda(Vec::new(), body)]);
                            continue;
                        }
                        self.i = save;
                    }
                }
            }
            if self.at_op(".") || (self.at_op("->") && !(self.syn.kotlin || self.syn.dart)) || self.at_op("::") {
                // JS/TS property-style length: `xs.length` / `s.length` -> Len(xs). Must be checked
                // before the dynamic-language `.` concatenation shortcut below.
                if self.at_op(".") && self.syn.memory == MemoryModel::Dynamic {
                    if let Tk::Id(p) = self.peek_n(1).clone() {
                        if p == "length" || p == "size" {
                            self.i += 2;
                            e = Expr::Call(alloc::string::String::from("len"), alloc::vec![e]);
                            continue;
                        }
                    }
                }
                // PHP-style string concatenation `$a . $b`: in a dynamic/weak language a bare `.`
                // between operands (not a `.method(` call) is concatenation -> Bin(Add).
                if self.at_op(".") && self.syn.memory == MemoryModel::Dynamic {
                    let save = self.i;
                    self.i += 1;
                    // Keep `.method(`, `.field =`, `.field(...)`, `.field[...]`, `.field.` as member
                    // access; only a bare PHP-style `$a . $b` (receiver starts with `$`) is concat.
                    let is_member = matches!(self.peek(), Tk::Id(_))
                        && matches!(self.peek_n(1), Tk::Op(o) if ["(", "=", "[", "."].iter().any(|x| *x == &**o));
                        let is_php = matches!(&e, Expr::Var(n) if n.starts_with('$'));
                    if !is_member && is_php {
                        let rhs = self.unary()?;
                        e = Expr::Bin(BinOp::Add, Box::new(e), Box::new(rhs));
                        continue;
                    }
                    self.i = save;
                }
                let is_coloncolon = self.at_op("::");
                self.i += 1;
                let f = self.ident()?;
                // Java class literal `P.class` / `String.class` -> a `Class` object for `P`.
                if f == "class" && !self.at_op("(") && !self.syn.kotlin && !self.syn.dart {
                    let base = match &e { Expr::Var(c) => Expr::Str(c.clone()), _ => Expr::Str(String::new()) };
                    e = Expr::Call(alloc::string::String::from("__class_lit"), alloc::vec![base]);
                    continue;
                }
                // Java method reference `P::sq` / `Integer::intValue` — a first-class function value.
                if is_coloncolon && !self.at_op("(") {
                    if let Expr::Var(cls) = &e {
                        if cls.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                            if matches!(f.as_str(), "intValue" | "longValue" | "doubleValue" | "toString" | "valueOf") {
                                // Boxed identity method reference: `Integer::intValue` -> `x -> x`.
                                e = Expr::Lambda(alloc::vec![String::from("it")], alloc::vec![Stmt::Return(Expr::Var(String::from("it")))]);
                                continue;
                            }
                            e = Expr::FnRef(alloc::format!("{}__{}", cls, f));
                            continue;
                        }
                    }
                    e = Expr::FnRef(f);
                    continue;
                }
                // Detect a print builtin written as a dotted path, e.g. `console.log`,
                // `System.out.println`, `System.Console.WriteLine`, `io.println`. We rebuild the
                // path seen so far (receiver expression as text) and match it against the syntax's
                // print spelling.
                // JS/TS property-style length: `xs.length` / `s.length` -> Len(xs).
                if !self.at_op("(") && self.syn.memory == MemoryModel::Dynamic && (f == "length" || f == "size") {
                    e = Expr::Call(alloc::string::String::from("len"), alloc::vec![e]);
                    continue;
                }
                let recv_path = expr_path(&e);
                // Kotlin trailing lambda with no parens: `xs.map { it * 2 }`.
                if (self.syn.kotlin || self.syn.dart) && !self.at_op("(") && self.at_op("{") && self.is_brace_lambda_at(1) {
                    let mut lam = self.primary()?;
                    if f == "apply" || f == "run" {
                        let recv = e.clone();
                        Self::subst_receiver(&mut lam, &recv);
                        e = Expr::Call(alloc::string::String::from("__scope_inline"), alloc::vec![recv, lam]);
                        continue;
                    }
                    Self::adjust_scope_lambda(&f, &mut lam);
                    e = Expr::Method(Box::new(e), f, alloc::vec![lam]);
                    continue;
                }
                // Dart generic method call `xs.fold<int>(init, f)`: skip the `<...>` type args.
                // `lib.lookupFunction<NativeSig, DartSig>('sym')` keeps the type args for the FFI
                // rewrite (`__dart_lookup_function`).
                if self.syn.dart && !self.at_op("(") && self.at_op("<") {
                    let save_t = self.i;
                    let mut depth = 0i32;
                    let mut j = self.i;
                    while j < self.t.len() {
                        match &self.t[j] {
                            Tk::Op("<") => depth += 1,
                            Tk::Op(">") => { depth -= 1; if depth == 0 { j += 1; break; } }
                            _ => {}
                        }
                        j += 1;
                    }
                    if depth == 0 && matches!(self.t.get(j), Some(Tk::Op(o)) if *o == "(") {
                        if f == "cast" {
                            // Dart FFI `p.cast<T>()`: keep the target type name for the emitter.
                            let mut targ = String::new();
                            for k in (self.i + 1)..(j - 1) {
                                match &self.t[k] {
                                    Tk::Id(w) => targ.push_str(w),
                                    Tk::Op(o) => targ.push_str(o),
                                    _ => {}
                                }
                            }
                            self.i = j;
                            self.eat_op("(")?;
                            let args = self.parse_call_args()?;
                            let mut all = alloc::vec![e, Expr::Str(targ)];
                            all.extend(args);
                            e = Expr::Call(String::from("__dart_ffi_cast"), all);
                            continue;
                        }
                        if f == "lookup" {
                            // Dart FFI `lib.lookup<NativeFunction<NativeSig>>('sym')`: a raw
                            // pointer to the native function (used by `NativeFinalizer`).
                            let mut targ = String::new();
                            for k in (self.i + 1)..(j - 1) {
                                match &self.t[k] {
                                    Tk::Id(w) => targ.push_str(w),
                                    Tk::Op(o) => targ.push_str(o),
                                    _ => {}
                                }
                            }
                            let native = if let Some(rest) = targ.strip_prefix("NativeFunction<") {
                                rest.trim_end_matches('>').to_string()
                            } else { String::new() };
                            if !native.is_empty() {
                                self.i = j + 1;
                                let args = self.parse_call_args()?;
                                let sym = args.first().cloned().unwrap_or(Expr::Str(String::new()));
                                e = Expr::Call(String::from("__dart_lookup_raw"), alloc::vec![e, Expr::Str(native), sym]);
                                continue;
                            }
                        }
                        if f == "asFunction" {
                            // Dart FFI `ptr.asFunction<DartSig>()`: wrap the native function
                            // pointer as a callable value.
                            let mut targ = String::new();
                            for k in (self.i + 1)..(j - 1) {
                                match &self.t[k] {
                                    Tk::Id(w) => targ.push_str(w),
                                    Tk::Op(o) => targ.push_str(o),
                                    _ => {}
                                }
                            }
                            self.i = j + 1;
                            let _ = self.parse_call_args()?;
                            e = Expr::Call(String::from("__dart_as_function"), alloc::vec![e, Expr::Str(targ)]);
                            continue;
                        }
                        if f == "lookupFunction" {
                            let mut targs: Vec<String> = Vec::new();
                            let mut cur = String::new();
                            for k in (self.i + 1)..(j - 1) {
                                match &self.t[k] {
                                    Tk::Op(",") => { targs.push(cur.trim().to_string()); cur.clear(); }
                                    Tk::Id(w) => { if !cur.is_empty() { cur.push(' '); } cur.push_str(w); }
                                    Tk::Op(o) => { cur.push_str(o); }
                                    _ => {}
                                }
                            }
                            if !cur.trim().is_empty() { targs.push(cur.trim().to_string()); }
                            self.i = j + 1;
                            let mut args = self.parse_call_args()?;
                            let native = targs.first().cloned().unwrap_or_default();
                            let dart = targs.get(1).cloned().unwrap_or_default();
                            let mut all = alloc::vec![e, Expr::Str(native), Expr::Str(dart)];
                            all.append(&mut args);
                            e = Expr::Call(String::from("__dart_lookup_function"), all);
                            continue;
                        }
                        self.i = j;
                    }
                    else { self.i = save_t; }
                }
                if self.at_op("(") {
                    // A dotted print builtin, e.g. `console.log` or `System.out.println`: the
                    // receiver path joined with this method name matches the syntax's print name.
                    let dotted = alloc::format!("{}.{}", recv_path, f);
                    // Accept the short form too: `using System; Console.WriteLine(...)` when the
                    // configured print builtin is `System.Console.WriteLine`.
                    let is_print = !recv_path.is_empty()
                        && (dotted == self.syn.print_builtin
                            || (self.syn.print_builtin.ends_with(&alloc::format!(".{}", dotted))));
                    if is_print {
                        self.i += 1; // consume '('
                        let mut args = Vec::new();
                        args = self.parse_call_args()?;
                        e = Expr::Call(alloc::string::String::from("print"), args);
                        continue;
                    }
                    self.i += 1;
                    let mut args = Vec::new();
                    args = self.parse_call_args()?;
                    // Library static calls: `Math.max(...)`, `System.Math.Max(...)`, `Integer.parseInt(...)`
                    // — keep the receiver path in the callee name so the emitter can map them.
                    // Kotlin trailing lambda: `xs.map { it * 2 }` -> `xs.map({ it * 2 })`.
                    if self.syn.kotlin && self.at_op("{") && self.is_brace_lambda() {
                        let lam = self.primary()?;
                        args.push(lam);
                    }
                    let is_lib = (self.syn.dart && (matches!(recv_path.as_str(), "DateTime" | "Uri" | "RegExp" | "List" | "Directory" | "Platform" | "File" | "FileMode" | "Process" | "Socket" | "ServerSocket" | "HttpClient" | "HttpServer" | "InternetAddress" | "Isolate" | "RawReceivePort" | "DynamicLibrary" | "Pointer")
                            || recv_path.starts_with("Directory.") || recv_path.starts_with("Platform.") || recv_path.starts_with("File.")
                            || recv_path.starts_with("Process.") || recv_path.starts_with("Isolate."))) || matches!(recv_path.as_str(), "Math" | "System.Math" | "Integer" | "Long" | "Int32" | "Console" | "String"
                        | "Arrays" | "Collections" | "Objects" | "Character" | "Boolean" | "Double" | "Float" | "Short" | "Byte" | "System"
                        | "Optional" | "HashSet" | "LinkedHashSet" | "TreeSet" | "ArrayDeque" | "Deque" | "BigInteger"
                        | "LocalDate" | "LocalTime" | "LocalDateTime" | "Instant" | "Duration" | "Period" | "DateTimeFormatter" | "DayOfWeek" | "Month" | "Paths" | "Path" | "Files" | "Stream" | "IntStream" | "Collectors" | "Comparator"
                        | "URI" | "URL" | "URLEncoder" | "URLDecoder" | "Timestamp" | "java.sql.Date" | "java.sql.Time" | "java.sql.Timestamp"
                        | "DriverManager" | "Class"
                        | "int" | "long" | "double" | "float" | "bool" | "string" | "char" | "decimal"
                        | "JSON" | "Object" | "Array" | "Number" | "Date" | "RegExp" | "Promise" | "Task" | "Thread")
                        // Java qualified static calls (`java.sql.Date.valueOf(...)`): keep the full path.
                        || (self.syn.host_jvm && recv_path.starts_with("java."));
                    e = if is_lib {
                        // Static library call (`Math.max`, `String.format`, `Arrays.sort`, ...):
                        // the receiver is a class path, not a value, so keep it in the callee name.
                        Expr::Call(alloc::format!("{}.{}", recv_path, f), args)
                    } else if is_coloncolon {
                        // Erlang `mod:fun(args)` style — keep the legacy receiver-as-first-arg form.
                        let mut a2 = alloc::vec![e];
                        a2.extend(args);
                        Expr::Call(f, a2)
                    } else {
                        Expr::Method(Box::new(e), f, args)
                    };
                } else if let Expr::Var(ename) = &e {
                    // Enum constant: `Color.GREEN` -> `__new_Color(<ordinal>)`.
                    if let Some((_, consts)) = self.enums.iter().find(|(n, _)| n == ename) {
                        if let Some(idx) = consts.iter().position(|c| c == &f) {
                            e = Expr::Call(alloc::format!("__new_{}", ename), alloc::vec![Expr::Int(idx as i64)]);
                            continue;
                        }
                    }
                    e = Expr::Field(Box::new(e), f);
                } else {
                    e = Expr::Field(Box::new(e), f);
                }
            } else if self.at_op("[") {
                self.i += 1; let idx = self.expr()?; self.eat_op("]")?;
                e = Expr::Index(Box::new(e), Box::new(idx));
            } else if self.syn.kotlin && self.at_op("{") && matches!(&e, Expr::Var(n) if matches!(n.as_str(), "runBlocking" | "launch" | "async" | "coroutineScope" | "supervisorScope" | "flow" | "lazy" | "thread" | "synchronized" | "select")) {
                // Kotlin coroutine builders / stdlib adapters `runBlocking { ... }` / `lazy { ... }`:
                // block is a zero-arg lambda; a trailing expression is its value.
                let mut body = self.parse_block_as_stmts()?;
                if let Some(Stmt::ExprStmt(_)) = body.last() {
                    if let Some(Stmt::ExprStmt(last)) = body.pop() { body.push(Stmt::Return(last)); }
                }
                let n = match e { Expr::Var(n) => n, _ => String::new() };
                e = Expr::Call(n, alloc::vec![Expr::Lambda(Vec::new(), body)]);
                continue;
            } else if self.syn.kotlin && self.at_op("<") && matches!(&e, Expr::Var(_)) {
                // Kotlin generic callee `Callable<Int> { 42 }` / `foo<String>(x)`: skip the type
                // arguments when a call or trailing lambda follows.
                let save = self.i;
                if self.scan_type_args_text().is_some() && (self.at_op("{") || self.at_op("(")) {
                    continue;
                }
                self.i = save;
                break;
            } else if self.syn.kotlin && self.at_op("{") && matches!(&e, Expr::Var(n) if self.fn_names.contains(n) || is_kotlin_sam(n)) && !self.no_brace_lit {
                // Kotlin trailing-lambda call `callIt { ... }` / SAM constructor `Runnable { ... }`.
                let name = match &e { Expr::Var(n) => n.clone(), _ => String::new() };
                let mut body = self.parse_block_as_stmts()?;
                if let Some(Stmt::ExprStmt(_)) = body.last() {
                    if let Some(Stmt::ExprStmt(last)) = body.pop() { body.push(Stmt::Return(last)); }
                }
                let lam = Expr::Lambda(Vec::new(), body);
                if is_kotlin_sam(&name) { e = lam; }
                else { e = Expr::Call(name, alloc::vec![lam]); }
                continue;
            } else if self.at_op("{") && !self.no_brace_lit {
                // Go composite literal `P{3, 4}` — only when `e` is a bare type name (Var).
                if let Expr::Var(name) = &e {
                    let nm = name.clone();
                    self.i += 1;
                    let mut args = Vec::new();
                    if !self.at_op("}") { loop { args.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } } }
                    self.eat_op("}")?;
                    e = Expr::Call(nm, args);
                } else { break; }
            } else if self.at_op("<") && self.syn.host_clr && matches!(&e, Expr::Var(n) if self.fn_names.contains(n)) {
                // C# explicit generic call `id<int>(42)` -> `id(42)` (type args erased).
                let mut j = self.i;
                let mut depth = 0i32;
                while j < self.t.len() {
                    match &self.t[j] {
                        Tk::Op("<") => depth += 1,
                        Tk::Op(">") => { depth -= 1; if depth == 0 { j += 1; break; } }
                        _ => {}
                    }
                    j += 1;
                }
                if matches!(self.t.get(j), Some(Tk::Op(o)) if *o == "(") { self.i = j; continue; }
            } else if self.at_op("(") {
                // call on a bare name: primary already returned Var -> convert
                self.i += 1;
                let mut args = Vec::new();
                args = self.parse_call_args()?;
                // Kotlin coroutine builders `runBlocking { ... }` / `launch { ... }` / `async { ... }`:
                // parse the block as a zero-arg lambda.
                if self.syn.kotlin && matches!(&e, Expr::Var(n) if matches!(n.as_str(), "runBlocking" | "launch" | "async" | "coroutineScope" | "supervisorScope" | "flow")) && self.at_op("{") {
                    let body = self.parse_block_as_stmts()?;
                    args.push(Expr::Lambda(Vec::new(), body));
                    e = Expr::Call(match e { Expr::Var(n) => n, _ => String::new() }, args);
                    continue;
                }
                // Kotlin/Dart trailing lambda: `repeat(4) { s += 1 }` / `fold(0) { a, b -> a + b }`
                // and coroutine adapters `withContext(Dispatchers.IO) { ... }`, `lazy { ... }`,
                // `synchronized(o) { ... }`, `thread { ... }`.
                if (self.syn.kotlin || self.syn.dart) && self.at_op("{") && self.is_brace_lambda_at(1) {
                    let mut lam = self.primary()?;
                    if let Expr::Var(nm) = &e {
                        if nm == "with" && !args.is_empty() {
                            let recv = args[0].clone();
                            Self::subst_receiver(&mut lam, &recv);
                            return Ok(Expr::Call(alloc::string::String::from("__scope_inline"), alloc::vec![recv, lam]));
                        }
                        Self::adjust_scope_lambda(nm, &mut lam);
                    }
                    args.push(lam);
                }
                e = match e {
                    Expr::Var(n) => {
                        let n = if n == self.syn.print_builtin { alloc::string::String::from("print") } else { n };
                        Expr::Call(n, args)
                    }
                    other => return Err(alloc::format!("demo: cannot call {:?}", other)),
                };
            } else { break; }
        }
        Ok(e)
    }
    fn primary(&mut self) -> Result<Expr, String> {
        match self.bump() {
            Tk::Num(n) => Ok(Expr::Int(n)),
            Tk::Str(s) => {
                if let Some(f) = s.strip_prefix("#f") { Ok(Expr::Float(f.parse::<f64>().map_err(|_| "float")?)) }
                else if let Some(rest) = s.strip_prefix("#c") {
                    let (cp, txt) = rest.split_once('\u{1}').unwrap_or((rest, ""));
                    let code: i64 = cp.parse().unwrap_or(0);
                    let is_static = matches!(self.syn.types, crate::TypeStrategy::StaticStrong | crate::TypeStrategy::StaticGeneric);
                    // Static languages: a 1-char 'x' is a char code point unless it holds a
                    // multi-char string (which is a string literal). Dart uses single quotes
                    // as ordinary string delimiters, so there it is always a string.
                    if is_static && !self.syn.dart && txt.chars().count() <= 1 { Ok(Expr::Int(code)) } else { Ok(Expr::Str(txt.to_string())) }
                }
                else { Ok(Expr::Str(s)) }
            }
            Tk::Id(w) if w == "object" && self.syn.kotlin && self.at_op(":") => {
                // Kotlin anonymous object expression `object : Super() { override fun ... }`:
                // a synthetic class `__anon_N` deriving from Super, instantiated via `__new___anon_N()`.
                self.i += 1; // ':'
                let base = self.ident()?;
                if self.at_op("<") { let _ = self.scan_type_args_text(); }
                if self.at_op("(") { self.i += 1; if !self.at_op(")") { let _ = self.expr()?; } self.eat_op(")")?; }
                let cname = alloc::format!("__anon_{}", self.pending_structs.len());
                // Parse the body as a class body: `{ ... }`.
                self.i -= 0;
                let body_start = self.i;
                // Temporarily wrap: parse_class expects `class name ...`. We parse the brace body
                // by reusing the class parser on a fake prefix is awkward; parse methods directly.
                let mut methods: Vec<Func> = Vec::new();
                let mut fields: Vec<(String, Ty)> = Vec::new();
                if self.at_op("{") {
                    self.i += 1;
                    while !self.at_op("}") && !matches!(self.peek(), Tk::Eof) {
                        if self.at_op(";") { self.i += 1; continue; }
                        while self.at_kw("override") || self.at_kw("public") || self.at_kw("private") || self.at_kw("open") || self.at_kw("final") || self.at_kw("private") { self.i += 1; }
                        if self.at_kw("fun") {
                            self.i += 1;
                            let mname = self.ident()?;
                            let (params, ret) = self.parse_sig()?;
                            let mut body = Vec::new();
                            if self.at_op("=") { self.i += 1; let e = self.expr()?; self.end_stmt()?; body = alloc::vec![Stmt::Return(e)]; }
                            else if self.at_op("{") { self.i += 1; body = self.parse_block_body()?; }
                            methods.push(Func { name: mname, tparams: Vec::new(), params, ret: if ret == Ty::Unit { Ty::I64 } else { ret }, body, is_static: false, is_export: false, defaults: Vec::new() });
                            continue;
                        }
                        if self.at_kw("val") || self.at_kw("var") {
                            self.i += 1;
                            let fname = self.ident()?;
                            if self.at_op(":") { self.i += 1; let _ = self.ty()?; }
                            let init = if self.at_op("=") { self.i += 1; self.expr()? } else { Expr::Int(0) };
                            fields.push((fname.clone(), Ty::I64));
                            // Field initializer via synthetic method `__fieldinit` appended below.
                            methods.push(Func { name: alloc::format!("__init_{}", fname), tparams: Vec::new(), params: Vec::new(), ret: Ty::Unit, body: alloc::vec![Stmt::FieldAssign(Expr::Var(String::from("this")), fname, init)], is_static: false, is_export: false, defaults: Vec::new() });
                            continue;
                        }
                        self.i += 1;
                    }
                    if self.at_op("}") { self.i += 1; }
                }
                let _ = body_start;
                // Move field-init methods into a `__fieldinit` method.
                let mut finit: Vec<Stmt> = Vec::new();
                methods.retain(|m| { if let Some(f) = m.name.strip_prefix("__init_") { let _ = f; finit.extend(m.body.clone()); false } else { true } });
                if !finit.is_empty() {
                    methods.push(Func { name: String::from("__fieldinit"), tparams: Vec::new(), params: Vec::new(), ret: Ty::Unit, body: finit, is_static: false, is_export: false, defaults: Vec::new() });
                }
                let mut ctor_body: Vec<Stmt> = Vec::new();
                if let Some(init) = methods.iter().find(|m| m.name == "__fieldinit") { ctor_body.extend(init.body.clone()); }
                let mut all_methods = alloc::vec![Func { name: String::from("__ctor"), tparams: Vec::new(), params: Vec::new(), ret: Ty::Unit, body: ctor_body, is_static: false, is_export: false, defaults: Vec::new() }];
                all_methods.extend(methods.into_iter().filter(|m| m.name != "__fieldinit"));
                self.pending_structs.push(StructDecl { name: cname.clone(), tparams: Vec::new(), base: Some(base), ifaces: Vec::new(), fields, methods: all_methods });
                Ok(Expr::Call(alloc::format!("__new_{}", cname), Vec::new()))
            }
            Tk::Id(w) if w == "object" && self.syn.kotlin && self.at_op("{") => {
                // Kotlin anonymous object expression `object { val x = 42 }` -> record literal.
                self.i += 1;
                let mut fs: Vec<(String, Expr)> = Vec::new();
                while !self.at_op("}") && !matches!(self.peek(), Tk::Eof) {
                    while self.at_kw("val") || self.at_kw("var") || self.at_kw("private") || self.at_kw("public") { self.i += 1; }
                    if self.at_op("}") { break; }
                    let n = self.ident()?;
                    if self.at_op(":") { self.i += 1; let _ = self.ty()?; }
                    let v = if self.at_op("=") { self.i += 1; self.expr()? } else { Expr::Int(0) };
                    fs.push((n, v));
                    if self.at_op(";") { self.i += 1; }
                }
                self.eat_op("}")?;
                Ok(Expr::Record(fs))
            }
            Tk::Id(w) if w == "function" && (self.at_op("(") || matches!(self.peek(), Tk::Id(_))) => {
                // JS function expression `function(a) { return a; }` -> lambda. A *named* function
                // expression `function g(n) { ... g(n-1) ... }` binds `g` inside its body
                // (self-recursion), represented as NamedLambda to be lifted as a top-level fn.
                let fname = if matches!(self.peek(), Tk::Id(_)) { Some(self.ident()?) } else { None };
                let (params, _ret) = self.parse_sig()?;
                self.eat_op("{")?;
                let body = self.parse_block_body()?;
                let pnames: Vec<String> = params.iter().map(|(p, _)| p.clone()).collect();
                if let Some(fname) = fname {
                    return Ok(Expr::NamedLambda(fname, pnames, body));
                }
                Ok(Expr::Lambda(pnames, body))
            }
            Tk::Id(w) if w == "true" || w == "True" => Ok(Expr::Bool(true)),
            Tk::Id(w) if w == "false" || w == "False" => Ok(Expr::Bool(false)),
            Tk::Id(w) if w == "null" || w == "nil" || w == "None" || w == "nullptr" => Ok(Expr::Call(alloc::string::String::from("__null"), Vec::new())),
            // LINQ query expression: `from x in xs where cond select expr` (also without
            // `where`). Desugars to `__linq(coll, where_lambda, select_lambda)`; the emitter
            // lowers it to an index loop applying both closures.
            Tk::Id(w) if w == "from" => {
                let var = self.ident()?;
                if self.at_kw("in") { self.i += 1; }
                let coll = self.expr()?;
                let where_e = if self.at_kw("where") { self.i += 1; Some(self.expr()?) } else { None };
                if !self.at_kw("select") { return Err("demo: expected select in LINQ query".to_string()); }
                self.i += 1;
                let sel = self.expr()?;
                let mk = |body: Expr| Expr::Lambda(alloc::vec![var.clone()], alloc::vec![Stmt::Return(body)]);
                let wlam = mk(where_e.unwrap_or(Expr::Bool(true)));
                let slam = mk(sel);
                Ok(Expr::Call(alloc::string::String::from("__linq"), alloc::vec![coll, wlam, slam]))
            }
            Tk::Id(w) if w == "when" && self.syn.kotlin => {
                // Kotlin `when (scrut) { pat -> expr; ... else -> expr }` in expression position.
                // Also subject-less `when { cond -> v; else -> d }` and `in a..b -> v` range arms.
                let paren = self.at_op("(");
                let mut scrut_opt: Option<Expr> = None;
                if paren {
                    self.i += 1;
                    self.no_brace_lit = true;
                    scrut_opt = Some(self.expr()?);
                    self.no_brace_lit = false;
                    self.eat_op(")")?;
                } else {
                    self.no_brace_lit = true;
                }
                self.eat_op("{")?;
                let scrut = scrut_opt.clone().unwrap_or(Expr::Int(0));
                let subjectless = scrut_opt.is_none();
                let scrut_var = match &scrut { Expr::Var(n) => Some(n.clone()), _ => None };
                let mut items: Vec<Expr> = alloc::vec![scrut.clone()];
                let mut default: Option<Expr> = None;
                let mut is_types: Vec<String> = Vec::new();
                while !self.at_op("}") && !matches!(self.peek(), Tk::Eof) {
                    if self.at_op(";") || self.at_op(",") { self.i += 1; continue; }
                    if self.at_kw("else") {
                        self.i += 1;
                        if self.at_op("->") { self.i += 1; }
                        let v = self.parse_when_arm_value()?;
                        default = Some(v);
                    } else if subjectless {
                        // `cond -> expr`
                        let c = self.expr()?;
                        if self.at_op("->") { self.i += 1; }
                        let v = self.parse_when_arm_value()?;
                        items.push(Expr::Call(alloc::string::String::from("__cond"), alloc::vec![c]));
                        items.push(v);
                    } else if self.at_kw("in") || self.at_kw("is") {
                        // range arm `in 1..3 -> v` / type arm `is Type -> v`
                        let is_in = self.at_kw("in");
                        self.i += 1;
                        if !is_in {
                            let tyname = self.ident()?;
                            is_types.push(tyname.clone());
                            let cond = Expr::Call(alloc::string::String::from("__is_type"), alloc::vec![scrut.clone(), Expr::Str(tyname)]);
                            if self.at_op("->") { self.i += 1; }
                            let v = self.parse_when_arm_value()?;
                            items.push(Expr::Call(alloc::string::String::from("__cond"), alloc::vec![cond]));
                            items.push(v);
                            if self.at_op(";") || self.at_op(",") { self.i += 1; }
                            continue;
                        }
                        if is_in {
                            let lo = self.mul()?;
                            if self.at_op("..") {
                                self.i += 1;
                                let hi = self.mul()?;
                                let cond = Expr::Bin(BinOp::And, Box::new(Expr::Bin(BinOp::Ge, Box::new(scrut.clone()), Box::new(lo))), Box::new(Expr::Bin(BinOp::Le, Box::new(scrut.clone()), Box::new(hi))));
                                if self.at_op("->") { self.i += 1; }
                                let v = self.parse_when_arm_value()?;
                                items.push(Expr::Call(alloc::string::String::from("__cond"), alloc::vec![cond]));
                                items.push(v);
                                if self.at_op(";") || self.at_op(",") { self.i += 1; }
                                continue;
                            }
                            let cond = Expr::Bin(BinOp::Eq, Box::new(scrut.clone()), Box::new(lo));
                            if self.at_op("->") { self.i += 1; }
                            let v = self.parse_when_arm_value()?;
                            items.push(cond);
                            items.push(v);
                            if self.at_op(";") || self.at_op(",") { self.i += 1; }
                            continue;
                        }
                        let _ = self.primary()?;
                        if self.at_op("->") { self.i += 1; }
                        let v = self.parse_when_arm_value()?;
                        default = Some(v);
                    } else {
                        let pat_e = self.primary()?;
                        if self.at_op("->") { self.i += 1; } else {
                            let mut pats = alloc::vec![pat_e];
                            while self.at_op(",") { self.i += 1; pats.push(self.primary()?); }
                            if self.at_op("->") { self.i += 1; }
                            let v = self.parse_when_arm_value()?;
                            for pp in pats { items.push(pp); items.push(v.clone()); }
                            if self.at_op(";") || self.at_op(",") { self.i += 1; }
                            continue;
                        }
                        let v = self.parse_when_arm_value()?;
                        items.push(pat_e);
                        items.push(v);
                    }
                    if self.at_op(";") || self.at_op(",") { self.i += 1; }
                }
                self.eat_op("}")?;
                if let Some(v) = scrut_var.clone() {
                    if default.is_none() {
                        self.sealed_whens.push((v, is_types.clone()));
                    }
                }
                let def = default.unwrap_or(Expr::Int(0));
                // Subject-less `when`: evaluate conditions directly; reuse __switchv on condition values.
                if subjectless {
                    let mut cond_items: Vec<Expr> = alloc::vec![Expr::Int(1)];
                    // items = [scrut, c1, v1, c2, v2, ...] -> match c_i != 0
                    let mut k = 1usize;
                    while k + 1 < items.len() {
                        let c = items[k].clone();
                        let v = items[k + 1].clone();
                        cond_items.push(c);
                        cond_items.push(v);
                        k += 2;
                    }
                    return Ok(Expr::Call(alloc::string::String::from("__switchv"), alloc::vec![Expr::List(cond_items), def]));
                }
                Ok(Expr::Call(alloc::string::String::from("__switchv"), alloc::vec![Expr::List(items), def]))
            }
            Tk::Id(w) if w == "switch" => {
                let paren = self.at_op("(");
                if paren { self.i += 1; }
                self.no_brace_lit = true;
                let scrut = self.expr()?;
                self.no_brace_lit = false;
                if paren { self.eat_op(")")?; }
                self.eat_op("{")?;
                let mut pairs: Vec<Expr> = alloc::vec![scrut];
                let mut default: Option<Expr> = None;
                while !self.at_op("}") && !matches!(self.peek(), Tk::Eof) {
                    if self.at_op(";") || self.at_op(",") { self.i += 1; continue; }
                    if self.at_kw("default") {
                        self.i += 1;
                        if self.at_op("->") || self.at_op(":") { self.i += 1; }
                        default = Some(self.expr()?);
                    } else {
                        if self.at_kw("case") { self.i += 1; }
                        let p = self.primary()?;
                        if self.at_op("->") || self.at_op(":") { self.i += 1; }
                        let v = self.expr()?;
                        pairs.push(p);
                        pairs.push(v);
                    }
                    if self.at_op(";") || self.at_op(",") { self.i += 1; }
                }
                self.eat_op("}")?;
                let def = default.unwrap_or(Expr::Int(0));
                Ok(Expr::Call(alloc::string::String::from("__switchv"), alloc::vec![Expr::List(pairs), def]))
            }
            Tk::Id(w) if w == "new" => {
                // Qualified host type `new System.IO.MemoryStream()` / `new java.util.ArrayList<>()`.
                if matches!(self.peek(), Tk::Id(_)) && matches!(self.peek_n(1), Tk::Op(".")) {
                    let save = self.i;
                    let mut last = self.ident()?;
                    while self.at_op(".") && matches!(self.peek_n(1), Tk::Id(_)) {
                        self.i += 1;
                        last = self.ident()?;
                    }
                    if self.at_op("<") {
                        let mut depth = 0i32;
                        while !matches!(self.peek(), Tk::Eof) {
                            if self.at_op("<") { depth += 1; } else if self.at_op(">") { depth -= 1; if depth == 0 { self.i += 1; break; } }
                            self.i += 1;
                        }
                    }
                    if self.at_op("(") {
                        self.i += 1;
                        let args = self.parse_call_args()?;
                        return Ok(Expr::Call(alloc::format!("__new_{}", last), args));
                    }
                    self.i = save;
                }
                let mut tyn = self.ident()?;
                // Qualified type: `new java.util.ArrayList<Integer>()` — consume `.seg` parts and
                // keep the last segment as the type name.
                while self.at_op(".") && matches!(self.peek_n(1), Tk::Id(_)) {
                    self.i += 1;
                    tyn = self.ident()?;
                }
                // Generic type arguments: `new Box<Integer>()` / `new Box<>()` — capture the
                // text so the semantic layer can instantiate user generic classes.
                let mut new_targs = String::new();
                if self.at_op("<") {
                    let mut depth = 0i32;
                    while !matches!(self.peek(), Tk::Eof) {
                        if self.at_op("<") { depth += 1; if depth > 1 { new_targs.push('<'); } self.i += 1; }
                        else if self.at_op(">") { depth -= 1; if depth == 0 { self.i += 1; break; } new_targs.push('>'); self.i += 1; }
                        else {
                            match self.peek().clone() {
                                Tk::Id(w) => { new_targs.push_str(&w); self.i += 1; }
                                Tk::Op(",") => { new_targs.push(','); self.i += 1; }
                                Tk::Op(".") => { self.i += 1; }
                                Tk::Op("?") => { self.i += 1; }
                                _ => { self.i += 1; }
                            }
                        }
                    }
                }
                let mut ctor_args: alloc::vec::Vec<Expr> = alloc::vec::Vec::new();
                if self.at_op("(") {
                    self.i += 1;
                    // Read constructor arguments (kept so `new T(9)` can call T's constructor; a
                    // fieldless construct ignores them). Arguments may be lambdas (`new Thread(() -> ...)`),
                    // so parse them as full expressions instead of counting parens.
                    if !self.at_op(")") {
                        loop {
                            if self.at_op(")") || matches!(self.peek(), Tk::Eof) { break; }
                            ctor_args.push(self.expr()?);
                            if self.at_op(",") { self.i += 1; } else { break; }
                        }
                    }
                    self.eat_op(")")?;
                }
                // Java anonymous class: `new F() { public int apply(int x) { ... } }` — a
                // single-method anonymous implementation is semantically a lambda over the
                // interface's functional method.
                if self.at_op("{") {
                    let save = self.i;
                    self.i += 1;
                    let mut anon: Option<Expr> = None;
                    while !self.at_op("}") && !matches!(self.peek(), Tk::Eof) {
                        while self.at_op("@") { self.i += 1; if matches!(self.peek(), Tk::Id(_)) { self.i += 1; } }
                        while self.at_kw("public") || self.at_kw("private") || self.at_kw("protected") || self.at_kw("static") || self.at_kw("final") || self.at_kw("abstract") { self.i += 1; }
                        if self.at_op("}") { break; }
                        let _rt = self.ty()?;
                        let _mname = self.ident()?;
                        let (params, _ret) = self.parse_sig()?;
                        if self.at_kw("throws") { self.i += 1; while matches!(self.peek(), Tk::Id(_)) || self.at_op(",") || self.at_op(".") { self.i += 1; } }
                        if self.at_op("{") {
                            self.eat_op("{")?;
                            let prev_cf = core::mem::replace(&mut self.cur_fields, Vec::new());
                            let prev_loc = core::mem::replace(&mut self.cur_locals, params.iter().map(|(n, _)| n.clone()).collect());
                            let body = self.parse_block_body()?;
                            self.cur_fields = prev_cf; self.cur_locals = prev_loc;
                            if anon.is_none() {
                                let pnames: Vec<String> = params.iter().map(|(n, _)| n.clone()).collect();
                                anon = Some(Expr::Lambda(pnames, body));
                            }
                        } else {
                            self.i += 1;
                        }
                    }
                    if self.at_op("}") { self.i += 1; }
                    if let Some(e) = anon { return Ok(e); }
                    self.i = save;
                }
                // Java/C# array allocation: `new int[N]` / `new long[n]` -> N zero-initialised
                // elements. Represented as a list of N zeros (a real array value on every target).
                if self.at_op("[") {
                    // `new int[]{1, 2, 3}` — array with initializer list.
                    if matches!(self.peek_n(1), Tk::Op("]")) {
                        self.i += 2;
                        if self.at_op("=") { self.i += 1; }
                        if self.at_op("{") {
                            self.i += 1;
                            let mut xs = Vec::new();
                            while !self.at_op("}") {
                                xs.push(self.expr()?);
                                if self.at_op(",") { self.i += 1; } else { break; }
                            }
                            self.eat_op("}")?;
                            return Ok(Expr::List(xs));
                        }
                        return Ok(Expr::List(Vec::new()));
                    }
                    self.i += 1;
                    let n = self.expr()?;
                    self.eat_op("]")?;
                    let mut dims = alloc::vec![n];
                    while self.at_op("[") {
                        self.i += 1;
                        let d = self.expr()?;
                        self.eat_op("]")?;
                        dims.push(d);
                    }
                    if dims.len() > 1 {
                        return Ok(Expr::Call(String::from("__mdzeros"), dims));
                    }
                    // `new byte[n]` (hosted JVM byte array) keeps its element type.
                    if tyn == "byte" && self.syn.host_jvm {
                        return Ok(Expr::Call(String::from("__newbytes"), alloc::vec![dims.remove(0)]));
                    }
                    return Ok(Expr::Call(String::from("__zeros"), alloc::vec![dims.remove(0)]));
                }
                // Common generic collections start empty (a list cell) so `.add/.get/.size` work;
                // other `new T()` stays a struct construction.
                if matches!(tyn.as_str(), "ArrayList"|"List"|"LinkedList"|"Vector"|"MutableList"|"Array") && self.syn.host_jvm {
                    // JVM-hosted: keep the generic arguments on the list construction so the
                    // semantic layer can type `var xs = new ArrayList<String>()` (emission still
                    // lowers `__new_ArrayList<T>` to an internal list).
                    let tname = if !new_targs.is_empty() && !new_targs.contains('?') { alloc::format!("{}<{}>", tyn, new_targs) } else { tyn.clone() };
                    return Ok(Expr::Call(alloc::format!("__new_{}", tname), ctor_args));
                }
                if matches!(tyn.as_str(), "ArrayList"|"List"|"LinkedList"|"Vector"|"MutableList"|"Array") {
                    return Ok(Expr::List(Vec::new()));
                }
                let tname = if !new_targs.is_empty() && !new_targs.contains('?') { alloc::format!("{}<{}>", tyn, new_targs) } else { tyn.clone() };
                Ok(Expr::Call(alloc::format!("__new_{}", tname), ctor_args))
            }
            Tk::Id(w) if is_type_keyword(&w) && matches!(self.peek(), Tk::Op(".")) => {
                // Type keyword used as a static receiver: `int.Parse`, `string.Format`, `double.Parse`.
                Ok(Expr::Var(w))
            }
            Tk::Id(w) => {
                // Generic construction in expression position: `ArrayList<Int>()` / `List<T>()`.
                // `w` is already consumed; if the next token is `<` followed by a balanced
                // `<...>` then `(`, lower to an empty list (or a typed constructor).
                if self.at_op("<") {
                    let save = self.i;
                    let mut depth = 0i32;
                    let mut targ = String::new();
                    while !matches!(self.peek(), Tk::Eof) {
                        if self.at_op("<") { depth += 1; }
                        else if self.at_op(">") { depth -= 1; if depth == 0 { self.i += 1; break; } }
                        else if depth == 1 {
                            if let Tk::Id(x) = self.peek().clone() { targ.push_str(&x); }
                        }
                        self.i += 1;
                    }
                    // Dart `NativeCallable<Sig>.isolateLocal(cb, exceptionalReturn: v)` (also
                    // `.isolateGroup(...)`): build a real native function pointer from a Dart closure.
                    if self.syn.dart && w == "NativeCallable" && self.at_op(".") {
                        self.i += 1;
                        let method = self.ident().unwrap_or_default();
                        let args = if self.at_op("(") { self.i += 1; self.parse_call_args()? } else { Vec::new() };
                        return Ok(Expr::Call(String::from("__dart_native_callable"), alloc::vec![Expr::Str(targ), Expr::Str(method), Expr::List(args)]));
                    }
                    if self.at_op("(") && self.at_op_after_parens() {
                        // Dart FFI `sizeOf<T>()` / `alignmentOf<T>()`: capture the type argument.
                        if self.syn.dart && matches!(w.as_str(), "sizeOf" | "alignmentOf") {
                            self.eat_op("(")?; self.eat_op(")")?;
                            return Ok(Expr::Call(alloc::format!("__dart_{}", w), alloc::vec![Expr::Str(targ)]));
                        }
                        self.i += 1; // '('
                        self.i += 1; // ')'
                        // `Ty<...>()` — empty generic construction
                        if matches!(w.as_str(), "ArrayList"|"List"|"LinkedList"|"Vector"|"MutableList"|"Array") {
                            return Ok(Expr::List(Vec::new()));
                        }
                        if self.syn.dart && matches!(w.as_str(), "Queue" | "HashSet") {
                            return Ok(Expr::Call(alloc::format!("__new_{}", w), Vec::new()));
                        }
                        return Ok(Expr::Call(alloc::format!("__new_{}", w), Vec::new()));
                    }
                    // Kotlin generic construction with arguments: `Channel<Int>(2)`,
                    // `MutableSharedFlow<Int>(replay = 1)` (named arguments supported).
                    if self.syn.kotlin && self.at_op("(") {
                        self.i += 1; // consume '(' — parse_call_args expects it consumed
                        let args = self.parse_call_args()?;
                        return Ok(Expr::Call(alloc::format!("__new_{}", w), args));
                    }
                    self.i = save; // not a generic construction; rewind
                }
                // Implicit member access: a bare field name inside a method body means `this.field`
                // (C++/Kotlin/Scala semantics), unless it's immediately called or dotted.
                if self.cur_fields.iter().any(|f| f == &w)
                    && !self.cur_locals.iter().any(|l| l == &w)
                    && !matches!(self.peek(), Tk::Op("(") | Tk::Op(".") | Tk::Op("<"))
                {
                    return Ok(Expr::Field(Box::new(Expr::Var(alloc::string::String::from("this"))), w));
                }
                Ok(Expr::Var(w))
            }
            Tk::Op("<") if self.syn.dart => {
                // Dart typed collection literals `<int>[1,2]` and `<String,int>{}` — the type
                // arguments are preserved so `runtimeType`/`is List<int>` can see them.
                self.i -= 1; // rewind to `<` so scan_type_args_text sees it
                let targs = self.scan_type_args_text().ok_or_else(|| "demo: bad typed literal".to_string())?;
                if self.at_op("[") {
                    self.i += 1;
                    let mut xs = Vec::new();
                    while !self.at_op("]") { xs.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } }
                    self.eat_op("]")?;
                    return Ok(Expr::Call(alloc::string::String::from("__typed_list"), alloc::vec![Expr::Str(targs), Expr::List(xs)]));
                }
                if self.at_op("{") {
                    self.i += 1;
                    if !targs.contains(',') {
                        // `<int>{1,2}` is a Dart Set literal.
                        let mut xs = Vec::new();
                        while !self.at_op("}") {
                            xs.push(self.expr()?);
                            if self.at_op(",") { self.i += 1; } else { break; }
                        }
                        self.eat_op("}")?;
                        return Ok(Expr::Call(alloc::string::String::from("__typed_set"), alloc::vec![Expr::Str(targs), Expr::List(xs)]));
                    }
                    let mut pairs = Vec::new();
                    while !self.at_op("}") {
                        let k = self.expr()?;
                        self.eat_op(":")?;
                        let v = self.expr()?;
                        pairs.push(k); pairs.push(v);
                        if self.at_op(",") { self.i += 1; } else { break; }
                    }
                    self.eat_op("}")?;
                    return Ok(Expr::Call(alloc::string::String::from("__typed_map"), alloc::vec![Expr::Str(targs), Expr::List(pairs)]));
                }
                return Err("demo: bad typed literal".to_string());
            }
            Tk::Op("(") => { let e = self.expr()?; self.eat_op(")")?; Ok(e) }
            Tk::Op("{") if self.syn.kotlin && self.is_brace_lambda() => {
                // Kotlin lambda `{ x -> ... }` / `{ x: Int -> ... }` / `{ it * 2 }` (the `{` is
                // already consumed by `bump`).
                let mut params: Vec<String> = Vec::new();
                // detect `ident [, ident]* (':' Type)? ->`
                let save = self.i;
                let mut j = self.i;
                let mut cand: Vec<String> = Vec::new();
                let mut ok = false;
                loop {
                    if let Some(Tk::Id(n)) = self.t.get(j).cloned() {
                        cand.push(n); j += 1;
                        if matches!(self.t.get(j), Some(Tk::Op(o)) if *o == ":") {
                            j += 1;
                            if matches!(self.t.get(j), Some(Tk::Id(_))) { j += 1; }
                            while matches!(self.t.get(j), Some(Tk::Op(o)) if *o == "?" || *o == "<" || *o == ">" || *o == ",") {
                                if matches!(self.t.get(j), Some(Tk::Op(o)) if *o == "<") { let mut d = 0; while j < self.t.len() { if matches!(self.t.get(j), Some(Tk::Op(o)) if *o == "<") { d += 1; } else if matches!(self.t.get(j), Some(Tk::Op(o)) if *o == ">") { d -= 1; if d == 0 { j += 1; break; } } j += 1; } }
                                else { j += 1; }
                            }
                        }
                        if matches!(self.t.get(j), Some(Tk::Op(o)) if *o == "->") { ok = true; j += 1; break; }
                        if matches!(self.t.get(j), Some(Tk::Op(o)) if *o == ",") { j += 1; continue; }
                    }
                    break;
                }
                if ok {
                    params = cand;
                    self.i = j;
                } else {
                    self.i = save;
                    params = alloc::vec![String::from("it")];
                }
                let mut body = Vec::new();
                while !self.at_op("}") && !matches!(self.peek(), Tk::Eof) {
                    let st = self.parse_stmt()?;
                    body.push(st);
                }
                self.eat_op("}")?;
                // Last ExprStmt becomes Return (lambda value).
                if let Some(Stmt::ExprStmt(_)) = body.last() {
                    if let Some(Stmt::ExprStmt(last)) = body.pop() { body.push(Stmt::Return(last)); }
                }
                Ok(Expr::Lambda(params, body))
            }
            Tk::Op("{") => {
                // Dart map literal `{"a": 1, "b": 2}` (string/expr keys followed by `:`).
                if self.syn.dart && matches!(self.peek(), Tk::Str(_)) && matches!(self.peek_n(1), Tk::Op(":")) {
                    let mut pairs = Vec::new();
                    while !self.at_op("}") {
                        let k = self.expr()?;
                        self.eat_op(":")?;
                        let v = self.expr()?;
                        pairs.push(k);
                        pairs.push(v);
                        if self.at_op(",") { self.i += 1; } else { break; }
                    }
                    self.eat_op("}")?;
                    return Ok(Expr::Call(alloc::string::String::from("__new_Map"), alloc::vec![Expr::List(pairs)]));
                }
                // `{ "a", "b" }` (C#/Java array initializer) vs `{ f: v, ... }` (record literal):
                // a record starts with `ident :`.
                // JS object literal with spread `{...o, b: 2}`.
                if matches!(self.peek(), Tk::Op("...")) {
                    let mut parts: Vec<Expr> = Vec::new();
                    while !self.at_op("}") && !matches!(self.peek(), Tk::Eof) {
                        if self.at_op("...") {
                            self.i += 1;
                            let e = self.expr()?;
                            parts.push(Expr::Call(alloc::string::String::from("__spread"), alloc::vec![e]));
                        } else if let Tk::Id(k) = self.peek().clone() {
                            self.i += 1;
                            self.eat_op(":")?;
                            let v = self.expr()?;
                            parts.push(Expr::Call(alloc::string::String::from("__kv"), alloc::vec![Expr::Str(k), v]));
                        } else { break; }
                        if self.at_op(",") { self.i += 1; } else { break; }
                    }
                    self.eat_op("}")?;
                    return Ok(Expr::Call(alloc::string::String::from("__spread_obj"), alloc::vec![Expr::List(parts)]));
                }
                let is_record = matches!(self.peek(), Tk::Id(_)) && matches!(self.peek_n(1), Tk::Op(":"));
                // JS object literal with methods `{ f() { return this.a } }` -> object with lambda fields.
                let has_method = matches!(self.peek(), Tk::Id(_)) && matches!(self.peek_n(1), Tk::Op("("));
                if has_method && self.syn.memory == MemoryModel::Dynamic {
                    let mut fs: Vec<(String, Expr)> = Vec::new();
                    while !self.at_op("}") && !matches!(self.peek(), Tk::Eof) {
                        let n = self.ident()?;
                        if self.at_op("(") {
                            let (params, _ret) = self.parse_sig()?;
                            self.eat_op("{")?;
                            let prev = core::mem::replace(&mut self.cur_fields, Vec::new());
                            let body = self.parse_block_body()?;
                            self.cur_fields = prev;
                            let mut ps: Vec<String> = params.iter().map(|(p, _)| p.clone()).collect();
                            ps.insert(0, String::from("this"));
                            fs.push((n, Expr::Lambda(ps, body)));
                        } else if self.at_op(":") {
                            self.i += 1;
                            let v = self.expr()?;
                            fs.push((n, v));
                        } else { break; }
                        if self.at_op(",") { self.i += 1; } else { break; }
                    }
                    self.eat_op("}")?;
                    return Ok(Expr::Record(fs));
                }
                if !is_record {
                    let mut xs = Vec::new();
                    while !self.at_op("}") {
                        xs.push(self.expr()?);
                        if self.at_op(",") { self.i += 1; } else { break; }
                    }
                    self.eat_op("}")?;
                    return Ok(Expr::List(xs));
                }
                let mut fs = Vec::new();
                while !self.at_op("}") {
                    let n = self.ident()?;
                    if self.syn.memory == MemoryModel::Dynamic && self.at_op("(") {
                        // JS object literal method `{ f() { return this.a } }` -> lambda field.
                        let (params, _ret) = self.parse_sig()?;
                        self.eat_op("{")?;
                        let prev = core::mem::replace(&mut self.cur_fields, Vec::new());
                        let body = self.parse_block_body()?;
                        self.cur_fields = prev;
                        let mut ps: Vec<String> = params.iter().map(|(p, _)| p.clone()).collect();
                        ps.insert(0, String::from("this"));
                        fs.push((n, Expr::Lambda(ps, body)));
                    } else {
                        self.eat_op(":")?;
                        let v = self.expr()?;
                        fs.push((n, v));
                    }
                    if self.at_op(",") { self.i += 1; } else { break; }
                }
                self.eat_op("}")?;
                Ok(Expr::Record(fs))
            }
            Tk::Op("[") => {
                // Go array/slice literal `[]int{3, 1, 4}` — `[]` followed by a type name then `{`.
                if self.at_op("]") {
                    // consume `]`, then the element type, then the `{...}` literal body
                    self.i += 1;
                    if matches!(self.peek(), Tk::Id(_)) { let _ = self.ty()?; }
                    if self.at_op("{") {
                        self.i += 1;
                        let mut xs = Vec::new();
                        while !self.at_op("}") {
                            xs.push(self.expr()?);
                            if self.at_op(",") { self.i += 1; } else { break; }
                        }
                        self.eat_op("}")?;
                        return Ok(Expr::List(xs));
                    }
                    return Ok(Expr::List(Vec::new()));
                }
                let mut xs = Vec::new();
                let mut has_spread = false;
                while !self.at_op("]") && !matches!(self.peek(), Tk::Eof) {
                    if self.at_op("...") {
                        self.i += 1;
                        let e = self.expr()?;
                        xs.push(Expr::Call(alloc::string::String::from("__spread"), alloc::vec![e]));
                        has_spread = true;
                    } else {
                        xs.push(self.expr()?);
                    }
                    if self.at_op(",") { self.i += 1; } else { break; }
                }
                self.eat_op("]")?;
                if has_spread {
                    return Ok(Expr::Call(alloc::string::String::from("__spread_list"), alloc::vec![Expr::List(xs)]));
                }
                Ok(Expr::List(xs))
            }
            _ => Err("demo: bad primary".to_string()),
        }
    }
}

#[cfg(test)]
mod parser_tests {
    use super::*;

    const JS: Syntax = Syntax {
        decl_keywords: &["let", "var", "const"],
        func_keyword: "function",
        class_keyword: "class",
        semicolon_optional: true,
        print_builtin: "print",
        types: crate::TypeStrategy::Dynamic,
        generics: crate::GenericsStrategy::DynamicMap,
        memory: crate::MemoryModel::Dynamic,
        implicit_return: false,
    };

    #[test]
    fn bare_untyped_params() {
        // Regression: untyped params (`a`, not `a: int` / `int a`) used to rewind past the
        // identifier, so the closing `)` was never found (`expected )`).
        let src = "function add(a, b) { return a + b }\nfunction main() { print(add(20, 22)) }";
        let ast = parse(src, &JS).expect("parse untyped params");
        let add = ast.funcs.iter().find(|f| f.name == "add").expect("add");
        assert_eq!(add.params.len(), 2);
        assert_eq!(add.params[0].0, "a");
        assert_eq!(add.params[1].0, "b");
    }

    #[test]
    fn typed_params_still_work() {
        let ast = parse("int f(int a, b) { return a }", &JS).expect("parse typed params");
        assert_eq!(ast.funcs[0].params.len(), 2);
    }
}


/// Rewrite `return e` inside a synchronized body so the monitor is exited before returning.
fn sync_rewrite_returns(stmts: Vec<Stmt>, exit_call: Expr) -> Vec<Stmt> {
    stmts.into_iter().map(|st| match st {
        Stmt::Return(e) => Stmt::Block(alloc::vec![Stmt::ExprStmt(exit_call.clone()), Stmt::Return(e)]),
        Stmt::If(c, t, e) => Stmt::If(c, sync_rewrite_returns(t, exit_call.clone()), sync_rewrite_returns(e, exit_call.clone())),
        Stmt::While(c, b) => Stmt::While(c, sync_rewrite_returns(b, exit_call.clone())),
        Stmt::Block(b) => Stmt::Block(sync_rewrite_returns(b, exit_call.clone())),
        other => other,
    }).collect()
}
