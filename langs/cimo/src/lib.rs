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
//!   - C++ compile-time template metaprogramming (cimo-local pre-pass, no shared-IR change):
//!     value template parameters (`template<int N>` / `template<bool B>`), recursive class and
//!     function template instantiation with `static const` members, `if constexpr`, `sizeof`,
//!     `static_assert`, `constexpr` functions, and SFINAE overload selection via
//!     `enable_if<...>::type` return types with trait partial specializations; C++11 variadic
//!     templates (type/parameter packs, `sizeof...(pack)`, pack expansion in calls/initializers,
//!     fold expressions `(xs + ...)`) and C++20 concepts (`concept C = expr` / `requires(...)`,
//!     constrained template parameters `template<C T>` with overload selection), template-template
//!     parameters with nested instantiation (`C<T>`), C++23 `consteval`/`if consteval`, C++17
//!     class-template argument deduction (deduction guides), and nested struct default construction; type-level
//!     template metaprogramming: boolean/dependent partial specializations (`conditional`,
//!     `remove_const<const T>`, `is_ptr<T*>`), `integral_constant<T, V>` with `typedef` aliases,
//!     alias templates (`template<typename T> using Ptr = T*;`), `decltype`, `typename X::type`
//!     dependent types, and mixed type/value explicit instantiation (`scale<int, 3>`); C++20 module
//!     declarations (`export module`/`module`/`import`/`export { ... }`/`export namespace`);
//!     pointer/reference semantics (`&x`, `*p`, `int& r = x`, `new`/`delete`, pointer arithmetic,
//!     `->`, pointer/reference parameters) and constexpr evaluation of local arrays/pointer writes;
//!     concept conjunction/disjunction, leading/trailing `requires` clauses and constraint subsumption;\n//!     heap structs (`new T()`), linked native structures (`Node* next`), `new int[n]`/`new T[n]`,\n//!     pointer arithmetic (`p + k`, `*(q - 1)`, writes through `*q`; pointer reassignment `q = q + k` / `q++` loops and effective-address pointer comparisons; pointer returns from constexpr functions) in both runtime and `constexpr`\n//!     evaluation (`static_assert`), `constexpr` constructors and C++11 brace initialization (`new P{3, 4}`, `P p{3, 4}`), user-defined numeric and string literal operators (`operator""_k` such as `5_k`; `operator""_len(const char*, size_t)` such as `"hello"_len`; char-template literal operators `template<char... Cs> operator""_x()` / `template<typename CharT, CharT... Cs> ...` receiving the literal's characters as a non-type template pack, in runtime and `constexpr`/`static_assert`), overloaded operators (free-function and member `operator+`/`operator==`/`operator<<`, chained and constexpr) and operator function templates (`template<typename T> T operator+(T, T)` and class-template operands `template<typename T> Box<T> operator+(Box<T>, Box<T>)`, member operator templates on generic classes, implicit instantiation per operand class type and explicit specialization `operator+<V>`; built-in operand types keep built-in operators), fold concepts over parameter packs (`concept AllNum = (Num<T> && ...)` / `template<AllNum... T>`), and `consteval` constant contexts; single-TU
//!     separate-compilation constructs: function/template prototypes merged with definitions,
//!     `export module`/`export` declarations, out-of-line member definitions (`int Box::get()`),
//!     header-unit `import "..."` lines, and ambiguous unrelated-constraint rejection; multi-file
//!     module/header graphs are flattened by the host linker (`cppmod::link_cpp_modules`), with
//!     precompiled module/header BMIs reused across invocations (`link_cpp_modules_cached`).
//!     Standard C++20 module semantics are implemented (interface/implementation units whose
//!     `.cpp` definitions see interface-internal helpers and vice versa, header units, module
//!     partitions `name:part` resolved by declaration with arbitrary filenames, global module
//!     fragment `module;`, private module fragment `module :private;`, `export { }`/`export
//!     namespace`/`export import`, module linkage for non-exported helpers so different modules
//!     may reuse internal names, cached compiled module artifacts). The artifact is our own flattened-unit text: we target only
//!     the C++ standard's module model, never a compiler-private BMI format (`.gcm`/`.pcm`), and
//!     the same graphs are differentially verified against real `g++ -fmodules-ts` and
//!     `clang++ --precompile`/`-fmodule-header`/`-fmodule-file=` builds.
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;

use alloc::string::{String, ToString};
use alloc::vec::Vec;
use alloc::collections::BTreeMap;
use alloc::boxed::Box;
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
    // C++20 module declarations: `export module name;` / `module name;` are line-oriented and
    // stripped like preprocessor directives (a single translation unit per demo program; imported
    // module names resolve to the declarations in the same source, so `import name;` is dropped).
    for l in src.lines() {
        let t = l.trim_start();
        if let Some(rest) = t.strip_prefix("export module ").or_else(|| t.strip_prefix("module ")) {
            if rest.trim_end().trim_end_matches(';').chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.') {
                body_lines.push("");
                continue;
            }
        }
        if let Some(rest) = t.strip_prefix("import ") {
            let name = rest.trim_end().trim_end_matches(';');
            if name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.' || c == ':') || (name.starts_with('"') && name.ends_with('"')) || (name.starts_with('<') && name.ends_with('>')) {
                body_lines.push("");
                continue;
            }
        }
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
    let mut p = P { t: toks, i: 0, cur_fields: Vec::new(), cur_locals: Vec::new(), enums: Vec::new(),
        class_params: alloc::collections::BTreeMap::new(), func_params: alloc::collections::BTreeMap::new(),
        meta_classes: Vec::new(), const_heap_pool: core::cell::RefCell::new(alloc::collections::BTreeMap::new()), arr_writeback: Vec::new(), proto_funcs: alloc::collections::BTreeMap::new(), out_of_line_methods: Vec::new(), meta_funcs: Vec::new(), meta_func_specs: Vec::new(), meta_consts: alloc::collections::BTreeMap::new(),
        meta_cache: alloc::collections::BTreeMap::new(), generated_structs: Vec::new(), generated_funcs: Vec::new(),
        concrete_funcs: alloc::collections::BTreeSet::new(), decl_params: Vec::new(), cur_consts: Vec::new(),
        last_was_meta: false, in_template: false, inst_depth: 0, last_pattern: None, known_templates: Vec::new(), last_func_spec: None,
        generated_consts: alloc::collections::BTreeMap::new(), generated_aliases: alloc::collections::BTreeMap::new(),
        meta_env_cache: alloc::collections::BTreeMap::new(), instantiating: alloc::collections::BTreeSet::new(),
        const_funcs: alloc::collections::BTreeMap::new(), const_struct_defs: alloc::collections::BTreeMap::new(), const_arena: core::cell::RefCell::new(None), cur_aliases: Vec::new(), meta_type_args: alloc::collections::BTreeMap::new(), meta_func_headers: alloc::collections::BTreeMap::new(), last_error: None, local_var_types: BTreeMap::new(), concepts: alloc::collections::BTreeMap::new(), pending_requires: Vec::new(), type_only_templates: alloc::collections::BTreeSet::new(), global_aliases: alloc::collections::BTreeMap::new(), alias_templates: alloc::collections::BTreeMap::new(), tmpl_arg_paren: false, deduction_guides: Vec::new(), guide_map: alloc::collections::BTreeMap::new(), struct_field_types: alloc::collections::BTreeMap::new(), inst_field_classes: alloc::collections::BTreeMap::new(), cur_struct_fields: alloc::collections::BTreeSet::new(), cur_struct_locals: alloc::collections::BTreeSet::new(), consteval_funcs: alloc::collections::BTreeSet::new(), cur_consteval: false, deduced_vars: alloc::collections::BTreeMap::new(), cur_ptr_params: alloc::collections::BTreeSet::new(), local_arr_lens: alloc::collections::BTreeMap::new(), ptr_vars: alloc::collections::BTreeSet::new(), ptr_alias: alloc::collections::BTreeMap::new(), cur_ptr_kinds: alloc::collections::BTreeMap::new(), cur_ptr_order: Vec::new(), boxed_vars: alloc::collections::BTreeSet::new(), func_ptr_kinds: alloc::collections::BTreeMap::new(), func_ptr_order: alloc::collections::BTreeMap::new() };
    let mut ast = Ast::new().with_memory(MemoryModel::Arc); // C++ objects => ARC
    while !matches!(p.peek(), Tk::Eof) {
        // C++20 module declaration `export module name;` / `module name;` at top level (the
        // line pre-pass only strips whole lines; an inline one lands here).
        if p.at_kw("export") && matches!(p.peek_n(1), Tk::Id(w) if w == "module") {
            p.i += 2;
            while !p.at_op(";") && !matches!(p.peek(), Tk::Eof) { p.i += 1; }
            if p.at_op(";") { p.i += 1; }
            continue;
        }
        if p.at_kw("module") && matches!(p.peek_n(1), Tk::Id(_)) && matches!(p.peek_n(2), Tk::Op(";") | Tk::Op(":")) {
            p.i += 1;
            while !p.at_op(";") && !matches!(p.peek(), Tk::Eof) { p.i += 1; }
            if p.at_op(";") { p.i += 1; }
            continue;
        }
        // C++20 `export { ... }` blocks and `export` on declarations:
        //  - `export { ... }` parses the enclosed declarations until `}`;
        //  - `export namespace` / `export template` / `export struct` / `export class` / `export
        //    enum` / `export using` / `export const` / `export static_assert` just drop `export`
        //    and let the normal branches below parse the declaration;
        //  - `export <type> f(...)` parses a function with the export flag set.
        if p.at_kw("export") && matches!(p.peek_n(1), Tk::Op("{") | Tk::Id(_)) {
            p.i += 1;
            if p.at_op("{") {
                p.i += 1;
                // Parse declarations until the matching `}`.
                while !p.at_op("}") && !matches!(p.peek(), Tk::Eof) {
                    if p.at_kw("struct") || p.at_kw("class") { ast.structs.push(p.parse_struct()?); }
                    else if p.at_kw("template") { let f = p.parse_template_func()?; ast.funcs.push(f); }
                    else if p.at_kw("using") || p.at_kw("typedef") || p.at_kw("namespace") || p.at_kw("const") || p.at_kw("constexpr") || p.at_kw("static_assert") { break; }
                    else if p.at_op(";") { p.i += 1; }
                    else { ast.funcs.push(p.parse_func()?); }
                }
                if p.at_op("}") { p.i += 1; }
                continue;
            }
            if matches!(p.peek(), Tk::Id(w) if matches!(w.as_str(), "namespace" | "template" | "struct" | "class" | "enum" | "using" | "typedef" | "const" | "constexpr" | "static_assert" | "module")) {
                continue;
            }
            let mut f = p.parse_func()?;
            f.is_export = true;
            ast.funcs.push(f);
            continue;
        }
        // File-scope alias `using Ptr = T*;` / `typedef <type> Name;`.
        if p.at_kw("using") && matches!(p.peek_n(1), Tk::Id(_)) && matches!(p.peek_n(2), Tk::Op("=")) {
            let aname = if let Tk::Id(a) = p.peek_n(1).clone() { a } else { String::new() };
            p.i += 3;
            let start = p.i;
            let mut depth = 0i32;
            while !matches!(p.peek(), Tk::Eof) {
                if p.at_op("(") || p.at_op("{") || p.at_op("[") { depth += 1; }
                else if p.at_op(")") || p.at_op("}") || p.at_op("]") { depth -= 1; }
                else if p.at_op(";") && depth == 0 { break; }
                p.i += 1;
            }
            let toks: Vec<Tk> = p.t[start..p.i].to_vec();
            if p.at_op(";") { p.i += 1; }
            p.global_aliases.insert(aname, toks);
            continue;
        }
        if p.at_kw("typedef") {
            p.i += 1;
            let start = p.i;
            let mut depth = 0i32;
            while !matches!(p.peek(), Tk::Eof) {
                if p.at_op("(") || p.at_op("{") || p.at_op("[") || p.at_op("<") { depth += 1; }
                else if p.at_op(")") || p.at_op("}") || p.at_op("]") || p.at_op(">") { if depth > 0 { depth -= 1; } }
                else if p.at_op(";") && depth == 0 { break; }
                p.i += 1;
            }
            let toks: Vec<Tk> = p.t[start..p.i].to_vec();
            if p.at_op(";") { p.i += 1; }
            if toks.len() >= 2 {
                if let Tk::Id(aname) = toks[toks.len() - 1].clone() {
                    p.global_aliases.insert(aname, toks[..toks.len() - 1].to_vec());
                }
            }
            continue;
        }
        // C++17 class-template argument deduction guide: `Box(int) -> Box<int>;`
        // (parsed and recorded; the deduction path below uses constructor arguments to infer
        // template arguments when the guide maps to a simple type mapping).
        if matches!(p.peek(), Tk::Id(_)) && matches!(p.peek_n(1), Tk::Op("(")) {
            let save_guide = p.i;
            if let Ok(gname) = p.ident() {
                p.i += 1; // '('
                let mut params: Vec<String> = Vec::new();
                let mut ok = true;
                if !p.at_op(")") {
                    loop {
                        let start = p.i;
                        let mut d = 0i32;
                        while !matches!(p.peek(), Tk::Eof) {
                            if p.at_op("(") || p.at_op("<") || p.at_op("[") { d += 1; }
                            else if p.at_op(")") || p.at_op(">") || p.at_op("]") { if d == 0 { break; } d -= 1; }
                            else if p.at_op(",") && d == 0 { break; }
                            p.i += 1;
                        }
                        params.push(tokens_text(&p.t[start..p.i]));
                        if p.at_op(",") { p.i += 1; } else { break; }
                    }
                }
                if p.at_op(")") { p.i += 1; }
                if p.at_op("->") {
                    p.i += 1;
                    let start = p.i;
                    let mut d = 0i32;
                    while !matches!(p.peek(), Tk::Eof) {
                        if p.at_op("(") || p.at_op("<") || p.at_op("[") { d += 1; }
                        else if p.at_op(")") || p.at_op(">") || p.at_op("]") { if d == 0 { break; } d -= 1; }
                        else if p.at_op(";") && d == 0 { break; }
                        p.i += 1;
                    }
                    let toks = p.t[start..p.i].to_vec();
                    if p.at_op(";") { p.i += 1; }
                    // Store a guide: base -> (param tokens, return tokens)
                    if !p.guide_map.contains_key(&gname) { p.guide_map.insert(gname.clone(), (params.clone(), toks.clone(), p.decl_params.clone())); }
                    p.deduction_guides.push((gname, params, toks, p.decl_params.clone()));
                    continue;
                }
                ok = false;
                let _ = ok;
            }
            p.i = save_guide;
        }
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
        // `const int N = expr;` / `constexpr int N = expr;` — compile-time constants used by
        // template arguments and `if constexpr`.
        if p.at_kw("const") || p.at_kw("constexpr") {
            let save = p.i;
            p.i += 1;
            if matches!(p.peek(), Tk::Id(w) if matches!(w.as_str(), "int" | "long" | "size_t" | "bool" | "const" | "constexpr" | "unsigned")) {
                while matches!(p.peek(), Tk::Id(w) if matches!(w.as_str(), "int" | "long" | "size_t" | "bool" | "const" | "constexpr" | "unsigned")) { p.i += 1; }
                if let Ok(name) = p.ident() {
                    if p.at_op("=") {
                        p.i += 1;
                        let start = p.i;
                        // collect tokens up to the terminating ';' at depth 0
                        let mut depth = 0i32;
                        while !matches!(p.peek(), Tk::Eof) {
                            if p.at_op("(") || p.at_op("{") || p.at_op("[") { depth += 1; }
                            else if p.at_op(")") || p.at_op("}") || p.at_op("]") { depth -= 1; }
                            else if p.at_op(";") && depth == 0 { break; }
                            p.i += 1;
                        }
                        let expr_toks: Vec<Tk> = p.t[start..p.i].to_vec();
                        p.eat_op(";")?;
                        let v = p.eval_meta_const_expr(&expr_toks, &MetaEnv::new()).unwrap_or(0);
                        p.meta_consts.insert(name.clone(), alloc::vec![(String::from("__lit"), expr_toks.clone())]);
                        p.cur_consts.push((name.clone(), expr_toks));
                        let _ = v;
                        continue;
                    }
                }
            }
            p.i = save;
        }
        if p.at_kw("template") {
            let tstart = p.i;
            p.i += 1;
            let is_spec = p.at_op("<") && matches!(p.peek_n(1), Tk::Op(">"));
            let params: Vec<TParam> = if is_spec { p.i += 2; Vec::new() } else { p.parse_tparam_list()? };
            // C++20 concept definition: `template<...> concept Name = expr;`
            if p.at_kw("concept") {
                p.i += 1;
                let cname = p.ident()?;
                p.eat_op("=")?;
                let start = p.i;
                let mut depth = 0i32;
                while !matches!(p.peek(), Tk::Eof) {
                    if p.at_op("(") || p.at_op("{") || p.at_op("[") || p.at_op("<") { depth += 1; }
                    else if p.at_op(")") || p.at_op("}") || p.at_op("]") || p.at_op(">") { depth -= 1; }
                    else if p.at_op(";") && depth <= 0 { break; }
                    p.i += 1;
                }
                let toks = p.t[start..p.i].to_vec();
                if p.at_op(";") { p.i += 1; }
                p.concepts.insert(cname, ConceptDef { params, toks });
                continue;
            }
            // C++20 requires-clause: `template<typename T> requires C<T> T f(T x) { ... }` (also a
            // requires-expression `requires(T a) { ... }`).
            if p.at_kw("requires") {
                p.pending_requires = p.parse_requires_clause()?;
            }
            // Template deduction guide: `template<typename T> Box(T) -> Box<T>;`
            if matches!(p.peek(), Tk::Id(_)) && matches!(p.peek_n(1), Tk::Op("(")) && !matches!(p.t.get(p.i + 2), Some(Tk::Id(w)) if matches!(w.as_str(), "typename" | "class")) {
                let save_g = p.i;
                if let Ok(gname) = p.ident() {
                    p.i += 1;
                    let mut gparams: Vec<String> = Vec::new();
                    let mut ok = true;
                    if !p.at_op(")") {
                        loop {
                            let st = p.i;
                            let mut d = 0i32;
                            while !matches!(p.peek(), Tk::Eof) {
                                if p.at_op("(") || p.at_op("<") || p.at_op("[") { d += 1; }
                                else if p.at_op(")") || p.at_op(">") || p.at_op("]") { if d == 0 { break; } d -= 1; }
                                else if p.at_op(",") && d == 0 { break; }
                                p.i += 1;
                            }
                            gparams.push(tokens_text(&p.t[st..p.i]));
                            if p.at_op(",") { p.i += 1; } else { break; }
                        }
                    }
                    if p.at_op(")") { p.i += 1; }
                    if p.at_op("->") {
                        p.i += 1;
                        let st2 = p.i;
                        let mut d = 0i32;
                        while !matches!(p.peek(), Tk::Eof) {
                            if p.at_op("(") || p.at_op("<") || p.at_op("[") { d += 1; }
                            else if p.at_op(")") || p.at_op(">") || p.at_op("]") { if d == 0 { break; } d -= 1; }
                            else if p.at_op(";") && d == 0 { break; }
                            p.i += 1;
                        }
                        let toks = p.t[st2..p.i].to_vec();
                        if p.at_op(";") { p.i += 1; }
                        if !p.guide_map.contains_key(&gname) { p.guide_map.insert(gname.clone(), (gparams.clone(), toks.clone(), params.clone())); }
                        p.deduction_guides.push((gname, gparams, toks, params.clone()));
                        continue;
                    } else { ok = false; }
                    let _ = ok;
                }
                p.i = save_g;
            }
            // Alias template: `template<typename T> using Ptr = T*;` — record base + type params;
            // uses `Ptr<int>` are resolved through global_aliases-style lookup in the type resolver.
            if p.at_kw("using") && matches!(p.peek_n(1), Tk::Id(_)) && matches!(p.peek_n(2), Tk::Op("=")) {
                let aname = if let Tk::Id(a) = p.peek_n(1).clone() { a } else { String::new() };
                p.i += 3;
                let start = p.i;
                let mut depth = 0i32;
                while !matches!(p.peek(), Tk::Eof) {
                    if p.at_op("(") || p.at_op("{") || p.at_op("[") || p.at_op("<") { depth += 1; }
                    else if p.at_op(")") || p.at_op("}") || p.at_op("]") || p.at_op(">") { if depth > 0 { depth -= 1; } }
                    else if p.at_op(";") && depth == 0 { break; }
                    p.i += 1;
                }
                let toks: Vec<Tk> = p.t[start..p.i].to_vec();
                if p.at_op(";") { p.i += 1; }
                p.alias_templates.insert(aname, (params.iter().map(|t| t.name.clone()).collect(), toks));
                continue;
            }
            let is_meta = params.iter().any(|t| t.kind != TPKind::Type || t.pack || t.concept.is_some()
                || t.concept.as_deref() == Some("__template_template")) || !p.pending_requires.is_empty();
            // Class template (generic, partial, or explicit specialization) vs function template.
            let j = p.i;
            let is_class = matches!(p.t.get(j), Some(Tk::Id(w)) if w == "class" || w == "struct");
            if is_class {
                p.cur_consts.clear();
                p.cur_aliases.clear();
                let prev_decl = core::mem::replace(&mut p.decl_params, params.clone());
                let sd = p.parse_struct()?;
                p.decl_params = prev_decl;
                // Recover the declared template arguments/pattern stored by parse_struct.
                let (base, pattern) = p.take_struct_pattern(&sd);
                // Every class template is recorded in the compile-time table (so traits like
                // `is_same<T,int>` resolve in constant/SFINAE contexts); type-only ones also keep
                // the legacy demos-core monomorphization path (unless they are specializations of
                // a value-parameter template such as `enable_if<true, T>`).
                {
                    let consts = core::mem::take(&mut p.cur_consts);
                    let aliases = core::mem::take(&mut p.cur_aliases);
                    let mc = MetaClass { base: base.clone(), params: params.clone(), pattern, sd: sd.clone(), consts, aliases, ftypes: p.struct_field_types.get(&base).cloned().unwrap_or_default() };
                    p.meta_classes.push(mc);
                    if is_meta {
                        p.class_params.insert(base.clone(), params.clone());
                        p.known_templates.push(base.clone());
                    }
                }
                if !is_meta && params.iter().all(|t| t.kind == TPKind::Type) && !p.class_params.contains_key(&base) {
                    // Type-only class templates stay on the demos-core path.
                    let mut sd2 = sd;
                    if sd2.tparams.is_empty() { sd2.tparams = params.iter().map(|t| t.name.clone()).collect(); }
                    ast.structs.push(sd2);
                }
                let _ = tstart; let _ = &p.known_templates;
            } else {
                // `template<> int fact<0>()`: a full specialization whose base is a value template.
                let mut is_meta_eff = is_meta || p.header_uses_meta();
                if is_spec && !is_meta_eff {
                    if let Some(nm) = p.peek_after_return_type_name() {
                        if p.func_params.get(&nm).map(|ps| ps.iter().any(|t| t.kind != TPKind::Type)).unwrap_or(false) {
                            is_meta_eff = true;
                        }
                    }
                }
                if is_meta_eff && is_spec {
                    if let Some(nm) = p.peek_after_return_type_name() {
                        if p.func_params.get(&nm).map(|ps| ps.iter().any(|t| t.kind != TPKind::Type)).unwrap_or(false) {
                            is_meta_eff = true;
                        }
                    }
                }
                // mark: pass meta_base=true when meta, so spec path also uses the meta header parser
                let meta_base_arg = is_meta_eff;
                let tps: Vec<String> = params.iter().map(|t| t.name.clone()).collect();
                let f = p.parse_template_func_with(params, is_spec, meta_base_arg)?;
                if is_meta_eff && !is_spec {
                    p.known_templates.push(f.name.clone());
                    // meta functions are not emitted from demos-core; calls are instantiated.
                } else if is_spec {
                    if !is_meta_eff {
                        p.concrete_funcs.insert(f.name.clone());
                        ast.funcs.push(f);
                    }
                } else if is_meta_eff {
                    // recorded by parse_meta_func_body
                } else {
                    // Type-only function template: record parameters for the mono pipeline.
                    p.type_only_templates.insert(f.name.clone());
                    p.func_params.insert(f.name.clone(), tps.iter().map(|n| TParam { name: n.clone(), kind: TPKind::Type, pack: false, concept: None, default: None, dtype: None }).collect());
                    // Prototype/definition merging for function templates.
                    let key = alloc::format!("{}#{}", f.name, f.params.len());
                    if let Some(&idx) = p.proto_funcs.get(&key) {
                        if !f.body.is_empty() { ast.funcs[idx] = f; }
                    } else {
                        if f.body.is_empty() { p.proto_funcs.insert(key, ast.funcs.len()); }
                        ast.funcs.push(f);
                    }
                }
            }
            continue;
        }
        // Top-level `static_assert(cond, "msg");` — compile-time check.
        if p.at_kw("static_assert") {
            p.i += 1;
            let _ = p.eat_op("(");
            let start = p.i;
            let mut depth = 0i32;
            while !matches!(p.peek(), Tk::Eof) {
                if p.at_op("(") { depth += 1; }
                else if p.at_op(")") { if depth == 0 { break; } depth -= 1; }
                p.i += 1;
            }
            let toks = p.t[start..p.i].to_vec();
            let _ = p.eat_op(")");
            let _ = p.eat_op(";");
            p.meta_consts.insert(alloc::format!("__sa_{}", p.i), alloc::vec![(String::from("__assert"), toks)]);
            continue;
        }
        if p.at_kw("struct") || p.at_kw("class") {
            p.cur_consts.clear();
            p.cur_aliases.clear();
            let sd = p.parse_struct()?;
            if !sd.name.contains('<') { p.const_struct_defs.insert(sd.name.clone(), sd.clone()); }
            let consts = core::mem::take(&mut p.cur_consts);
            let aliases = core::mem::take(&mut p.cur_aliases);
            if (!consts.is_empty() || !aliases.is_empty()) && !sd.name.contains('<') {
                p.meta_classes.push(MetaClass { base: sd.name.clone(), params: Vec::new(), pattern: Vec::new(), sd: sd.clone(), consts, aliases, ftypes: p.struct_field_types.get(&sd.name).cloned().unwrap_or_default() });
            }
            ast.structs.push(sd);
            // A plain class may be used as a template argument (`enable_if<true, int>`): register
            // it in the meta class table too (an explicit specialization often follows later and
            // outranks it by specificity).
            if !p.in_template {
                // after `sd` is moved into `ast.structs`, read it back by name
                if let Some(last) = ast.structs.last() {
                    if !last.name.contains('<') && !p.meta_classes.iter().any(|mc| mc.base == last.name && mc.params.is_empty()) {
                        p.meta_classes.push(MetaClass { base: last.name.clone(), params: Vec::new(), pattern: Vec::new(), sd: last.clone(), consts: Vec::new(), aliases: Vec::new(), ftypes: p.struct_field_types.get(&last.name).cloned().unwrap_or_default() });
                    }
                }
            }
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
            // Out-of-line member definition `int Box::get() { ... }`: recorded for post-parse
            // merging into the struct declaration (not a free function).
            if let Some((cls, m)) = f.name.rsplit_once("::") {
                let cls = cls.to_string();
                let mname = m.to_string();
                let mut mf = f.clone();
                mf.name = mname;
                p.out_of_line_methods.push((cls, mf));
                continue;
            }
            // Prototype/definition merging: a definition replaces an earlier prototype with the
            // same name and parameter count (C++ allows `int f(int);` followed by `int f(int) {..}`).
            let key = alloc::format!("{}#{}", f.name, f.params.len());
            if let Some(&idx) = p.proto_funcs.get(&key) {
                if !f.body.is_empty() { ast.funcs[idx] = f; }
            } else {
                if f.body.is_empty() { p.proto_funcs.insert(key, ast.funcs.len()); }
                ast.funcs.push(f);
            }
        }
    }
    // Apply out-of-line member definitions (`int Box::get() { ... }`) to the struct declarations.
    for (cls, mf) in p.out_of_line_methods.drain(..) {
        if let Some(sd) = ast.structs.iter_mut().find(|sd| sd.name == cls) {
            if let Some(m) = sd.methods.iter_mut().find(|m| m.name == mf.name && m.params.len() == mf.params.len()) {
                m.body = mf.body.clone();
                m.params = mf.params.clone();
                m.ret = mf.ret;
            } else {
                sd.methods.push(mf);
            }
        }
    }
    // Nested struct default construction: `struct Outer { Inner c; }` -> `Outer()` default-
    // constructs `c` as `Inner()`. Add such assignments to each struct's `__fieldinit` method.
    {
        let known: alloc::collections::BTreeSet<String> = ast.structs.iter().map(|s| s.name.clone()).collect();
        let ftypes = p.struct_field_types.clone();
        for s in ast.structs.iter_mut() {
            let Some(ft) = ftypes.get(&s.name) else { continue; };
            let mut extra: Vec<Stmt> = Vec::new();
            for (fname, tname) in ft {
                if tname != &s.name && known.contains(tname) {
                    let rhs = Expr::Call(alloc::format!("__new_{}", tname), Vec::new());
                    extra.push(Stmt::FieldAssign(Expr::Var(String::from("this")), fname.clone(), rhs));
                }
            }
            if extra.is_empty() { continue; }
            if let Some(fi) = s.methods.iter_mut().find(|m| m.name == "__fieldinit") {
                fi.body.extend(extra);
            } else {
                s.methods.push(Func { name: String::from("__fieldinit"), tparams: Vec::new(), params: Vec::new(), ret: Ty::Unit, body: extra, is_static: false, is_export: false, defaults: Vec::new() });
            }
        }
    }
    // Overloaded operators (`operator+`, `operator==`, ...) declared as free functions or class
    // members: rewrite `a + b` / `a == b` into calls before reference-parameter boxing is applied
    // (so a rewritten call passes boxed ref arguments like an ordinary source call).
    apply_operator_overloads(&mut ast);
    // Lower C/C++ pointer/reference locals and `new`/`delete` to the boxed-local model:
    // every address-taken local becomes a 1-element box (`x[0]`), pointers/references to it are
    // the box value, `*p` reads/writes `p[0]`. Runs before template instantiation so constexpr
    // evaluation can also execute pointer code.
    for f in ast.funcs.iter_mut() {
        let pk = p.func_ptr_kinds.get(&f.name).cloned().unwrap_or_default();
        lower_pointers_stmts(&mut f.body, &pk, &p.func_ptr_order);
    }
    for sd in ast.structs.iter_mut() {
        for m in sd.methods.iter_mut() {
            let pk = p.func_ptr_kinds.get(&m.name).cloned().unwrap_or_default();
            lower_pointers_stmts(&mut m.body, &pk, &p.func_ptr_order);
        }
    }
    p.instantiate_meta_program(&mut ast)?;
    {
        let mut sf = alloc::collections::BTreeMap::new();
        for (sname, ft) in &p.struct_field_types {
            let mut m = alloc::collections::BTreeMap::new();
            for (f, t) in ft { m.insert(f.clone(), t.clone()); }
            sf.insert(sname.clone(), m);
        }
        for (sname, m) in &p.inst_field_classes {
            if !m.is_empty() { sf.insert(sname.clone(), m.clone()); }
        }
        // Nested struct default construction for instantiated structs (e.g. `Wrap__Box_int`
        // has field `c` of class `Box__int`).
        let known: alloc::collections::BTreeSet<String> = ast.structs.iter().map(|s| s.name.clone()).collect();
        for s in ast.structs.iter_mut() {
            let Some(ft) = sf.get(&s.name) else { continue; };
            let mut extra: Vec<Stmt> = Vec::new();
            for (fname, tname) in ft {
                if tname != &s.name && known.contains(tname) {
                    let rhs = Expr::Call(alloc::format!("__new_{}", tname), Vec::new());
                    extra.push(Stmt::FieldAssign(Expr::Var(String::from("this")), fname.clone(), rhs));
                }
            }
            if extra.is_empty() { continue; }
            if let Some(fi) = s.methods.iter_mut().find(|m| m.name == "__fieldinit") {
                fi.body.extend(extra);
            } else {
                s.methods.push(Func { name: String::from("__fieldinit"), tparams: Vec::new(), params: Vec::new(), ret: Ty::Unit, body: extra, is_static: false, is_export: false, defaults: Vec::new() });
            }
        }
        ast.struct_field_classes = sf;
    }
    Ok(ast)
}

fn cimo_op_symbol(op: BinOp) -> Option<&'static str> {
    Some(match op {
        BinOp::Add => "+", BinOp::Sub => "-", BinOp::Mul => "*", BinOp::Div => "/", BinOp::Mod => "%",
        BinOp::Eq => "==", BinOp::Ne => "!=", BinOp::Lt => "<", BinOp::Gt => ">", BinOp::Le => "<=", BinOp::Ge => ">=",
        BinOp::And => "&&", BinOp::Or => "||", BinOp::BitAnd => "&", BinOp::BitOr => "|", BinOp::BitXor => "^",
        BinOp::Shl => "<<", BinOp::Shr => ">>",
        _ => return None,
    })
}

/// Rewrite binary uses of user-defined operators into method/free-function calls. Also
/// tracks local types from `__new_T` so chained operator expressions resolve.
fn apply_operator_overloads(ast: &mut Ast) {
    use alloc::collections::{BTreeMap, BTreeSet};
    // (symbol, arity) -> free function name
    let mut free_ops: BTreeMap<(String, usize), String> = BTreeMap::new();
    // Concrete specializations (`operator+__V`) and generic operator function templates
    // (`template<typename T> T operator+(T a, T b)` -> instantiations per operand type).
    let mut free_op_specs: BTreeMap<(String, String), String> = BTreeMap::new();
    let mut free_op_templates: BTreeMap<(String, usize), Func> = BTreeMap::new();
    for f in ast.funcs.iter() {
        if let Some(sym) = f.name.strip_prefix("operator") {
            if !sym.is_empty() && !sym.starts_with('"') {
                if let Some((base_sym, targ)) = sym.split_once("__") {
                    free_op_specs.insert((base_sym.to_string(), targ.to_string()), f.name.clone());
                } else if !f.tparams.is_empty() {
                    free_op_templates.insert((sym.to_string(), f.params.len()), f.clone());
                } else {
                    free_ops.insert((sym.to_string(), f.params.len()), f.name.clone());
                }
            }
        }
    }
    let mut member_ops: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for sd in ast.structs.iter() {
        for m in sd.methods.iter() {
            if let Some(sym) = m.name.strip_prefix("operator") {
                if !sym.is_empty() && !sym.starts_with('"') { member_ops.entry(sd.name.clone()).or_default().insert(sym.to_string()); }
            }
        }
    }
    if free_ops.is_empty() && member_ops.is_empty() && free_op_specs.is_empty() && free_op_templates.is_empty() { return; }
    // Operator function -> struct return type (from a `Return(__new_T(..))` in the body or a
    // declared `method:` type), for chained operator expressions like `(a + b) * 4`.
    let mut op_ret: BTreeMap<String, String> = BTreeMap::new();
    fn ret_struct(body: &[Stmt]) -> Option<String> {
        // Local variable types in this body (`V r = __new_V()` / `V r;`) to resolve `return r`.
        use alloc::collections::BTreeMap as BM;
        let mut lt: BM<String, String> = BM::new();
        fn collect_lt(body: &[Stmt], lt: &mut BM<String, String>) {
            for st in body {
                match st {
                    Stmt::Let(n, _, Expr::Call(c, _)) if c.starts_with("__new_") => { lt.insert(n.clone(), c["__new_".len()..].to_string()); }
                    Stmt::Let(n, _, Expr::Call(c, _)) if c.starts_with("__heap_new_") => { lt.insert(n.clone(), c["__heap_new_".len()..].to_string()); }
                    Stmt::Block(b) => collect_lt(b, lt),
                    Stmt::If(_, t, e) => { collect_lt(t, lt); collect_lt(e, lt); }
                    _ => {}
                }
            }
        }
        collect_lt(body, &mut lt);
        fn find(body: &[Stmt], lt: &BM<String, String>) -> Option<String> {
            for st in body {
                match st {
                    Stmt::Return(Expr::Call(n, _)) if n.starts_with("__new_") => return Some(n["__new_".len()..].to_string()),
                    Stmt::Return(Expr::Var(v)) => { if let Some(t) = lt.get(v) { return Some(t.clone()); } }
                    Stmt::Block(b) => { if let Some(t) = find(b, lt) { return Some(t); } }
                    Stmt::If(_, t, e) => { if let Some(t2) = find(t, lt).or_else(|| find(e, lt)) { return Some(t2); } }
                    _ => {}
                }
            }
            None
        }
        find(body, &lt)
    }
    let struct_names: BTreeSet<String> = ast.structs.iter().map(|s| s.name.clone()).collect();
    for f in ast.funcs.iter() {
        if f.name.starts_with("operator") {
            if let Some(t) = ret_struct(&f.body).filter(|t| struct_names.contains(t)) { op_ret.insert(f.name.clone(), t); }
        }
    }
    for sd in ast.structs.iter() {
        for m in sd.methods.iter() {
            if m.name.starts_with("operator") {
                if let Some(t) = ret_struct(&m.body).filter(|t| struct_names.contains(t)) { op_ret.insert(m.name.clone(), t); }
            }
        }
    }
    fn expr_ty(e: &Expr, vars: &BTreeMap<String, String>, op_ret: &BTreeMap<String, String>) -> Option<String> {
        match e {
            Expr::Var(v) => vars.get(v).cloned(),
            Expr::Int(_) => Some(String::from("int")),
            Expr::Float(_) => Some(String::from("double")),
            Expr::Str(_) => Some(String::from("string")),
            Expr::Bool(_) => Some(String::from("bool")),
            Expr::Call(n, _) if n.starts_with("__new_") => Some(n["__new_".len()..].to_string()),
            Expr::Call(n, _) if n.starts_with("__heap_new_") => Some(n["__heap_new_".len()..].to_string()),
            Expr::Call(n, _) if n == "__cast_int" => Some(String::from("int")),
            Expr::Call(n, _) if n == "__i2f" => Some(String::from("double")),
            Expr::Call(n, _) => op_ret.get(n).cloned(),
            Expr::Neg(a) | Expr::Not(a) => expr_ty(a, vars, op_ret),
            _ => None,
        }
    }
    fn rw_expr(e: &mut Expr, vars: &BTreeMap<String, String>, free_ops: &BTreeMap<(String, usize), String>,
               member_ops: &BTreeMap<String, BTreeSet<String>>, op_ret: &mut BTreeMap<String, String>,
               free_op_specs: &mut BTreeMap<(String, String), String>, free_op_templates: &BTreeMap<(String, usize), Func>,
               struct_names: &BTreeSet<String>, global_insts: &mut Vec<Func>) {
        match e {
            Expr::Bin(op, a, b) => {
                rw_expr(a, vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts);
                rw_expr(b, vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts);
                if let Some(sym) = cimo_op_symbol(*op) {
                    let lt = expr_ty(a, vars, op_ret);
                    // A member operator's right operand is the partner struct (same type as the
                    // receiver); a mixed free operator (`V * int`) still resolves by left type.
                    let has_member = lt.as_ref().map(|t| {
                        member_ops.get(t).map(|s| s.contains(sym)).unwrap_or(false)
                            || member_ops.get(t.split('<').next().unwrap_or(t)).map(|s| s.contains(sym)).unwrap_or(false)
                    }).unwrap_or(false);
                    let free = free_ops.get(&(sym.to_string(), 2)).cloned();
                    let spec = lt.as_ref().and_then(|t| free_op_specs.get(&(sym.to_string(), t.clone())).cloned());
                    let tmpl = free_op_templates.get(&(sym.to_string(), 2)).cloned();
                    if spec.is_some() {
                        let aa = (**a).clone();
                        let bb = (**b).clone();
                        *e = Expr::Call(spec.unwrap(), alloc::vec![aa, bb]);
                        return;
                    }
                    if let (Some(t), Some(tmpl)) = (lt.clone(), tmpl) {
                        let base_t = t.split('<').next().unwrap_or(&t).to_string();
                        // C++ requires an operand of class/enum type to overload an operator;
                        // built-in `int + int` keeps the builtin operator, so only struct types
                        // (including class-template instances `Box<int>`) instantiate the template.
                        if struct_names.contains(&t) || struct_names.contains(&base_t) {
                            // Instantiate the operator function template for the operand type `t`
                            // (C++ implicit instantiation of an operator template). For a class
                            // template operand `Box<int>` the template parameter is the class
                            // argument (`int`) when the declared types are `Box<T>`.
                            let arg_t = match (t.split_once('<'), t.strip_suffix('>')) {
                                (Some((_, inner)), _) => inner.trim().to_string(),
                                _ => t.clone(),
                            };
                            let subst_t = if tmpl.tparams.len() == 1 && t.contains('<') { arg_t } else { t.clone() };
                            let mangled = alloc::format!("operator{}__{}", sym, t.chars().map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' }).collect::<String>());
                            if let Some(existing) = free_op_specs.get(&(sym.to_string(), t.clone())).cloned() {
                                let aa = (**a).clone();
                                let bb = (**b).clone();
                                *e = Expr::Call(existing, alloc::vec![aa, bb]);
                                return;
                            }
                            let inst = instantiate_op_template(&tmpl, &subst_t, &mangled);
                            free_op_specs.insert((sym.to_string(), t.clone()), mangled.clone());
                            // Register the instantiated operator's return type so chained expressions
                            // like `(a + b) + b` resolve on the second operator application.
                            if let Some(rt) = ret_struct(&inst.body).filter(|rt| struct_names.contains(rt) || struct_names.contains(rt.split('<').next().unwrap_or(rt))) {
                                op_ret.insert(mangled.clone(), rt);
                            }
                            global_insts.push(inst);
                            let aa = (**a).clone();
                            let bb = (**b).clone();
                            *e = Expr::Call(mangled, alloc::vec![aa, bb]);
                            return;
                        }
                    }
                    if has_member || (free.is_some() && lt.is_some()) {
                        let aa = (**a).clone();
                        let bb = (**b).clone();
                        *e = Expr::Call(alloc::format!("operator{}", sym), alloc::vec![aa, bb]);
                        return;
                    }
                }
            }
            Expr::Neg(a) | Expr::Not(a) => rw_expr(a, vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts),
            Expr::Call(_, a) => for x in a { rw_expr(x, vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts); },
            Expr::Method(r, _, a) => { rw_expr(r, vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts); for x in a { rw_expr(x, vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts); } }
            Expr::Index(a, b) => { rw_expr(a, vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts); rw_expr(b, vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts); }
            Expr::Field(a, _) => rw_expr(a, vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts),
            Expr::List(xs) => for x in xs { rw_expr(x, vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts); },
            Expr::Record(fs) => for (_, x) in fs { rw_expr(x, vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts); },
            Expr::Dict(kv) => for (k, v) in kv { rw_expr(k, vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts); rw_expr(v, vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts); },
            Expr::Lambda(_, b) => rw_stmts(b, vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts),
            Expr::NamedLambda(_, _, b) => rw_stmts(b, vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts),
            _ => {}
        }
    }
    fn rw_stmts(body: &mut [Stmt], vars: &BTreeMap<String, String>, free_ops: &BTreeMap<(String, usize), String>,
                member_ops: &BTreeMap<String, BTreeSet<String>>, op_ret: &mut BTreeMap<String, String>,
                free_op_specs: &mut BTreeMap<(String, String), String>, free_op_templates: &BTreeMap<(String, usize), Func>,
                struct_names: &BTreeSet<String>, global_insts: &mut Vec<Func>) {
        let mut vars = vars.clone();
        for st in body {
            match st {
                Stmt::Let(n, _, e) => {
                    rw_expr(e, &vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts);
                    if let Some(t) = expr_ty(e, &vars, op_ret) { vars.insert(n.clone(), t); }
                }
                Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => rw_expr(e, &vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts),
                Stmt::IndexAssign(a, i, v) => { rw_expr(a, &vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts); rw_expr(i, &vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts); rw_expr(v, &vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts); }
                Stmt::FieldAssign(a, _, v) => { rw_expr(a, &vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts); rw_expr(v, &vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts); }
                Stmt::If(c, t, e) => {
                    rw_expr(c, &vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts);
                    rw_stmts(t, &vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts);
                    rw_stmts(e, &vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts);
                }
                Stmt::While(c, b) | Stmt::ForEach(_, c, b) => { rw_expr(c, &vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts); rw_stmts(b, &vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts); }
                Stmt::Block(b) => rw_stmts(b, &vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts),
                Stmt::Try(t, _, _, h, fin) => { rw_stmts(t, &vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts); rw_stmts(h, &vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts); rw_stmts(fin, &vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts); }
                Stmt::Labeled(_, inner) => rw_stmts(core::slice::from_mut(&mut **inner), &vars, free_ops, member_ops, op_ret, free_op_specs, free_op_templates, struct_names, global_insts),
                _ => {}
            }
        }
    }
    let empty = BTreeMap::new();
    let mut global_insts: Vec<Func> = Vec::new();
    for f in ast.funcs.iter_mut() { rw_stmts(&mut f.body, &empty, &free_ops, &member_ops, &mut op_ret, &mut free_op_specs, &free_op_templates, &struct_names, &mut global_insts); }
    for sd in ast.structs.iter_mut() {
        for m in sd.methods.iter_mut() { rw_stmts(&mut m.body, &empty, &free_ops, &member_ops, &mut op_ret, &mut free_op_specs, &free_op_templates, &struct_names, &mut global_insts); }
    }
    for inst in global_insts { ast.funcs.push(inst); }
}

/// Instantiate a type-only operator function template (`template<typename T> T operator+(T a, T b)`)
/// for the concrete operand type `t`: substitute the template type parameter in `__new_T` /
/// `__heap_new_T` construction nodes so demos-core's monomorphization emits concrete code.
fn instantiate_op_template(tmpl: &Func, t: &str, mangled: &str) -> Func {
    let mut f = tmpl.clone();
    f.name = String::from(mangled);
    f.tparams.clear();
    let tps: Vec<String> = tmpl.tparams.clone();
    fn sub_e(e: &mut Expr, tps: &[String], t: &str) {
        match e {
            Expr::Call(n, a) => {
                if let Some(rest) = n.strip_prefix("__new_").or_else(|| n.strip_prefix("__heap_new_")) {
                    if tps.iter().any(|tp| tp == rest) {
                        let prefix = if n.starts_with("__heap_new_") { "__heap_new_" } else { "__new_" };
                        *n = alloc::format!("{}{}", prefix, t);
                    }
                } else if n == "__ptr_type" || n == "__sizeof" {
                    if let Some(Expr::Str(s)) = a.first_mut() {
                        if tps.iter().any(|tp| tp == s) { *s = String::from(t); }
                    }
                }
                for x in a { sub_e(x, tps, t); }
            }
            Expr::Method(r, _, a) => { sub_e(r, tps, t); for x in a { sub_e(x, tps, t); } }
            Expr::Bin(_, a, b) => { sub_e(a, tps, t); sub_e(b, tps, t); }
            Expr::Neg(a) | Expr::Not(a) => sub_e(a, tps, t),
            Expr::Index(a, b) => { sub_e(a, tps, t); sub_e(b, tps, t); }
            Expr::Field(a, _) => sub_e(a, tps, t),
            Expr::List(xs) => for x in xs { sub_e(x, tps, t); },
            Expr::Record(fs) => for (_, v) in fs { sub_e(v, tps, t); },
            Expr::Dict(kv) => for (k, v) in kv { sub_e(k, tps, t); sub_e(v, tps, t); },
            _ => {}
        }
    }
    fn sub_s(st: &mut Stmt, tps: &[String], t: &str) {
        match st {
            Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => sub_e(e, tps, t),
            Stmt::IndexAssign(a, i, v) => { sub_e(a, tps, t); sub_e(i, tps, t); sub_e(v, tps, t); }
            Stmt::FieldAssign(a, _, v) => { sub_e(a, tps, t); sub_e(v, tps, t); }
            Stmt::If(c, th, el) => { sub_e(c, tps, t); for x in th { sub_s(x, tps, t); } for x in el { sub_s(x, tps, t); } }
            Stmt::While(c, b) | Stmt::ForEach(_, c, b) => { sub_e(c, tps, t); for x in b { sub_s(x, tps, t); } }
            Stmt::Block(b) => for x in b { sub_s(x, tps, t); },
            Stmt::Try(tr, _, _, h, fin) => { for x in tr { sub_s(x, tps, t); } for x in h { sub_s(x, tps, t); } for x in fin { sub_s(x, tps, t); } }
            Stmt::Labeled(_, inner) => sub_s(inner, tps, t),
            _ => {}
        }
    }
    for st in f.body.iter_mut() { sub_s(st, &tps, t); }
    // Concrete parameter / return types for primitive template arguments (`T` = int/double/
    // string/bool) so the instantiated call uses the right value representation.
    let ty = match t {
        "string" => Some(Ty::Str),
        "double" => Some(Ty::F64),
        "bool" => Some(Ty::Bool),
        "int" => Some(Ty::I64),
        _ => None,
    };
    if let Some(ty) = ty {
        for (_, pt) in f.params.iter_mut() {
            if tps.iter().any(|_| true) { *pt = ty; }
        }
        f.ret = ty;
    }
    f
}

// ---------------- C/C++ pointer / reference lowering ----------------

/// Analyse a function body for pointer/reference locals:
///   * `ptrs`  — pointer variables (`T* p`), each holding a box/list value;
///   * `boxed` — scalars whose address is taken (`&x`, `T& r = x`) plus reference parameters:
///     these become 1-element boxes and plain reads/writes go through `[0]`.
fn ptr_collect(body: &[Stmt], params: &alloc::collections::BTreeMap<String, u8>, out_ptrs: &mut alloc::collections::BTreeSet<String>, out_boxed: &mut alloc::collections::BTreeSet<String>) {
    for (n, k) in params {
        if *k == 1 { out_ptrs.insert(n.clone()); }
        if *k == 2 { out_boxed.insert(n.clone()); }
    }
    fn scan_e(e: &Expr, out_boxed: &mut alloc::collections::BTreeSet<String>) {
        match e {
            Expr::Call(n, a) => {
                if n == "__addr_of" || n == "__ref_bind" || n == "__ptr_from" {
                    let mut tgt = a.last();
                    if let Some(Expr::Call(inner, ia)) = tgt {
                        if inner == "__addr_of" || inner == "__ref_bind" { tgt = ia.last(); }
                    }
                    if let Some(Expr::Var(v)) = tgt { out_boxed.insert(v.clone()); }
                }
                for x in a { scan_e(x, out_boxed); }
            }
            Expr::Bin(_, a, b) => { scan_e(a, out_boxed); scan_e(b, out_boxed); }
            Expr::Neg(a) | Expr::Not(a) => scan_e(a, out_boxed),
            Expr::Method(r, _, a) => { scan_e(r, out_boxed); for x in a { scan_e(x, out_boxed); } }
            Expr::Index(a, b) => { scan_e(a, out_boxed); scan_e(b, out_boxed); }
            Expr::Field(a, _) => scan_e(a, out_boxed),
            Expr::List(xs) => for x in xs { scan_e(x, out_boxed); },
            Expr::Record(fs) => for (_, x) in fs { scan_e(x, out_boxed); },
            Expr::Dict(kv) => for (k, v) in kv { scan_e(k, out_boxed); scan_e(v, out_boxed); },
            Expr::Lambda(_, b) => scan_s(b, out_boxed),
            Expr::NamedLambda(_, _, b) => scan_s(b, out_boxed),
            _ => {}
        }
    }
    fn scan_s(body: &[Stmt], out_boxed: &mut alloc::collections::BTreeSet<String>) {
        for st in body {
            match st {
                Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => scan_e(e, out_boxed),
                Stmt::IndexAssign(a, i, v) => { scan_e(a, out_boxed); scan_e(i, out_boxed); scan_e(v, out_boxed); }
                Stmt::FieldAssign(a, _, v) => { scan_e(a, out_boxed); scan_e(v, out_boxed); }
                Stmt::If(c, t, e) => { scan_e(c, out_boxed); scan_s(t, out_boxed); scan_s(e, out_boxed); }
                Stmt::While(c, b) | Stmt::ForEach(_, c, b) => { scan_e(c, out_boxed); scan_s(b, out_boxed); }
                Stmt::Block(b) => scan_s(b, out_boxed),
                Stmt::Try(t, _, _, h, fin) => { scan_s(t, out_boxed); scan_s(h, out_boxed); scan_s(fin, out_boxed); }
                Stmt::Labeled(_, inner) => scan_s(core::slice::from_ref(&**inner), out_boxed),
                _ => {}
            }
        }
    }
    let empty = alloc::collections::BTreeMap::new();
    for st in body {
        match st {
            Stmt::Let(n, _, e) => {
                scan_e(e, out_boxed);
                if matches!(e, Expr::Call(cn, _) if matches!(cn.as_str(), "__ptr_new" | "__ptr_from" | "__arr_new") || cn.starts_with("__heap_new_") || cn.starts_with("__heap_arr_new_")) {
                    out_ptrs.insert(n.clone());
                }
            }
            Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => scan_e(e, out_boxed),
            Stmt::IndexAssign(a, i, v) => { scan_e(a, out_boxed); scan_e(i, out_boxed); scan_e(v, out_boxed); }
            Stmt::FieldAssign(a, _, v) => { scan_e(a, out_boxed); scan_e(v, out_boxed); }
            Stmt::If(c, t, e) => { scan_e(c, out_boxed); ptr_collect(t, &empty, out_ptrs, out_boxed); ptr_collect(e, &empty, out_ptrs, out_boxed); }
            Stmt::While(c, b) | Stmt::ForEach(_, c, b) => { scan_e(c, out_boxed); ptr_collect(b, &empty, out_ptrs, out_boxed); }
            Stmt::Block(b) => ptr_collect(b, &empty, out_ptrs, out_boxed),
            Stmt::Try(t, _, _, h, fin) => { ptr_collect(t, &empty, out_ptrs, out_boxed); ptr_collect(h, &empty, out_ptrs, out_boxed); ptr_collect(fin, &empty, out_ptrs, out_boxed); }
            Stmt::Labeled(_, inner) => ptr_collect(core::slice::from_ref(&**inner), &empty, out_ptrs, out_boxed),
            _ => {}
        }
    }
}

/// Rewrite pointer/reference constructs into the boxed-local model:
///   * `T& r = x;` -> alias `r` for `x` (all uses substituted); `T* p = &x;` -> `let p = x`;
///   * address-taken locals / reference params `x` -> 1-element box `[init]`, reads `x[0]`,
///     writes `x[0] = v`;
///   * `*p` -> `p[0]`, `*p = v` -> `p[0] = v`, `*(p + k)` -> `p[k]`, `p->f` -> `p[0].f`;
///   * `new T(args)` -> `let __tmp = T(args); let p = [__tmp]`; `new int(v)` -> `p = [v]`;
///     `new int[n]` -> `p = __arr_new(n)`; `p = &a[0]` -> `p = a`; `delete p` -> no-op.
fn collect_ref_call_args(body: &[Stmt], order: &alloc::collections::BTreeMap<String, Vec<u8>>, boxed: &mut alloc::collections::BTreeSet<String>) {
    fn scan_e(e: &Expr, order: &alloc::collections::BTreeMap<String, Vec<u8>>, boxed: &mut alloc::collections::BTreeSet<String>) {
        match e {
            Expr::Call(n, a) => {
                if let Some(ks) = order.get(n) {
                    for (i, k) in ks.iter().enumerate() {
                        if *k == 2 {
                            if let Some(Expr::Var(v)) = a.get(i) { boxed.insert(v.clone()); }
                        }
                    }
                }
                for x in a { scan_e(x, order, boxed); }
            }
            Expr::Bin(_, a, b) => { scan_e(a, order, boxed); scan_e(b, order, boxed); }
            Expr::Neg(a) | Expr::Not(a) => scan_e(a, order, boxed),
            Expr::Method(r, _, a) => { scan_e(r, order, boxed); for x in a { scan_e(x, order, boxed); } }
            Expr::Index(a, b) => { scan_e(a, order, boxed); scan_e(b, order, boxed); }
            Expr::Field(a, _) => scan_e(a, order, boxed),
            Expr::List(xs) => for x in xs { scan_e(x, order, boxed); },
            Expr::Record(fs) => for (_, x) in fs { scan_e(x, order, boxed); },
            Expr::Dict(kv) => for (k, v) in kv { scan_e(k, order, boxed); scan_e(v, order, boxed); },
            _ => {}
        }
    }
    fn scan_s(body: &[Stmt], order: &alloc::collections::BTreeMap<String, Vec<u8>>, boxed: &mut alloc::collections::BTreeSet<String>) {
        for st in body {
            match st {
                Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => scan_e(e, order, boxed),
                Stmt::IndexAssign(a, i, v) => { scan_e(a, order, boxed); scan_e(i, order, boxed); scan_e(v, order, boxed); }
                Stmt::FieldAssign(a, _, v) => { scan_e(a, order, boxed); scan_e(v, order, boxed); }
                Stmt::If(c, t, e) => { scan_e(c, order, boxed); scan_s(t, order, boxed); scan_s(e, order, boxed); }
                Stmt::While(c, b) | Stmt::ForEach(_, c, b) => { scan_e(c, order, boxed); scan_s(b, order, boxed); }
                Stmt::Block(b) => scan_s(b, order, boxed),
                Stmt::Try(t, _, _, h, fin) => { scan_s(t, order, boxed); scan_s(h, order, boxed); scan_s(fin, order, boxed); }
                Stmt::Labeled(_, inner) => scan_s(core::slice::from_ref(&**inner), order, boxed),
                _ => {}
            }
        }
    }
    scan_s(body, order, boxed);
}

fn mark_ref_call_args(body: &mut Vec<Stmt>, order: &alloc::collections::BTreeMap<String, Vec<u8>>) {
    fn me(e: &mut Expr, order: &alloc::collections::BTreeMap<String, Vec<u8>>) {
        match e {
            Expr::Call(n, a) => {
                for x in a.iter_mut() { me(x, order); }
                if let Some(ks) = order.get(n) {
                    for (i, k) in ks.iter().enumerate() {
                        if *k == 2 {
                            if let Some(slot) = a.get_mut(i) {
                                let old = core::mem::replace(slot, Expr::Int(0));
                                *slot = Expr::Call(String::from("__ref_arg"), alloc::vec![old]);
                            }
                        }
                    }
                }
            }
            Expr::Bin(_, a, b) => { me(a, order); me(b, order); }
            Expr::Neg(a) | Expr::Not(a) => me(a, order),
            Expr::Method(r, _, a) => { me(r, order); for x in a { me(x, order); } }
            Expr::Index(a, b) => { me(a, order); me(b, order); }
            Expr::Field(a, _) => me(a, order),
            Expr::List(xs) => for x in xs { me(x, order); },
            Expr::Record(fs) => for (_, x) in fs { me(x, order); },
            Expr::Dict(kv) => for (k, v) in kv { me(k, order); me(v, order); },
            _ => {}
        }
    }
    fn ms(body: &mut Vec<Stmt>, order: &alloc::collections::BTreeMap<String, Vec<u8>>) {
        for st in body {
            match st {
                Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => me(e, order),
                Stmt::IndexAssign(a, i, v) => { me(a, order); me(i, order); me(v, order); }
                Stmt::FieldAssign(a, _, v) => { me(a, order); me(v, order); }
                Stmt::If(c, t, e) => { me(c, order); ms(t, order); ms(e, order); }
                Stmt::While(c, b) | Stmt::ForEach(_, c, b) => { me(c, order); ms(b, order); }
                Stmt::Block(b) => ms(b, order),
                Stmt::Try(t, _, _, h, fin) => { ms(t, order); ms(h, order); ms(fin, order); }
                Stmt::Labeled(_, inner) => { let mut one = alloc::vec![core::mem::replace(&mut **inner, Stmt::ExprStmt(Expr::Int(0)))]; ms(&mut one, order); if let Some(x) = one.pop() { **inner = x; } },
                _ => {}
            }
        }
    }
    ms(body, order);
}

fn ptr_off_index(base: &str, off: i64, idx: Expr) -> Expr {
    match idx {
        Expr::Int(i) => Expr::Index(Box::new(Expr::Var(base.to_string())), Box::new(Expr::Int(i + off))),
        other => {
            let adj = if off == 0 { other } else if off > 0 {
                Expr::Bin(BinOp::Add, Box::new(other), Box::new(Expr::Int(off)))
            } else {
                Expr::Bin(BinOp::Sub, Box::new(other), Box::new(Expr::Int(-off)))
            };
            Expr::Index(Box::new(Expr::Var(base.to_string())), Box::new(adj))
        }
    }
}

fn subst_ptr_off_expr(e: &mut Expr, off_alias: &alloc::collections::BTreeMap<String, (String, i64)>) {
    // `q > p` / `q - p` where `q = p + k` is an offset alias of the base `p`: compare offsets.
    if let Expr::Bin(op, a, b) = e {
        if matches!(op, BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge) {
            let off_of = |x: &Expr| -> Option<(String, i64)> {
                if let Expr::Var(v) = x {
                    if let Some((base, off)) = off_alias.get(v) { return Some((base.clone(), *off)); }
                    if off_alias.values().any(|(b, _)| b == v) { return Some((v.clone(), 0)); }
                }
                None
            };
            if let (Some((ba, oa)), Some((bb, ob))) = (off_of(a), off_of(b)) {
                if ba == bb {
                    let (ca, cb) = (Expr::Int(oa), Expr::Int(ob));
                    *a = Box::new(ca);
                    *b = Box::new(cb);
                    return;
                }
            }
        }
    }
    match e {
        Expr::Index(a, i) => {
            subst_ptr_off_expr(a, off_alias);
            subst_ptr_off_expr(i, off_alias);
            if let Expr::Var(v) = &**a {
                if let Some((base, off)) = off_alias.get(v) {
                    let idx = (**i).clone();
                    *e = ptr_off_index(base, *off, idx);
                }
            }
        }
        Expr::Bin(_, a, b) => { subst_ptr_off_expr(a, off_alias); subst_ptr_off_expr(b, off_alias); }
        Expr::Neg(a) | Expr::Not(a) => subst_ptr_off_expr(a, off_alias),
        Expr::Call(_, a) => for x in a { subst_ptr_off_expr(x, off_alias); },
        Expr::Method(r, _, a) => { subst_ptr_off_expr(r, off_alias); for x in a { subst_ptr_off_expr(x, off_alias); } }
        Expr::Field(a, _) => subst_ptr_off_expr(a, off_alias),
        Expr::List(xs) => for x in xs { subst_ptr_off_expr(x, off_alias); },
        Expr::Record(fs) => for (_, x) in fs { subst_ptr_off_expr(x, off_alias); },
        Expr::Dict(kv) => for (k, v) in kv { subst_ptr_off_expr(k, off_alias); subst_ptr_off_expr(v, off_alias); },
        _ => {}
    }
}

fn subst_ptr_off_stmt(st: &mut Stmt, off_alias: &alloc::collections::BTreeMap<String, (String, i64)>) {
    match st {
        Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => subst_ptr_off_expr(e, off_alias),
        Stmt::IndexAssign(a, i, v) => {
            subst_ptr_off_expr(a, off_alias);
            subst_ptr_off_expr(i, off_alias);
            subst_ptr_off_expr(v, off_alias);
            if let Expr::Var(v0) = &*a {
                if let Some((base, off)) = off_alias.get(v0) {
                    let idx = (*i).clone();
                    *a = Expr::Var(base.clone());
                    *i = match idx { Expr::Int(k) => Expr::Int(k + *off), other => Expr::Bin(BinOp::Add, Box::new(other), Box::new(Expr::Int(*off))) };
                }
            }
        }
        Stmt::FieldAssign(a, _, v) => { subst_ptr_off_expr(a, off_alias); subst_ptr_off_expr(v, off_alias); }
        Stmt::If(c, t, e) => { subst_ptr_off_expr(c, off_alias); for s in t { subst_ptr_off_stmt(s, off_alias); } for s in e { subst_ptr_off_stmt(s, off_alias); } }
        Stmt::While(c, b) | Stmt::ForEach(_, c, b) => { subst_ptr_off_expr(c, off_alias); for s in b { subst_ptr_off_stmt(s, off_alias); } }
        Stmt::Block(b) => for s in b { subst_ptr_off_stmt(s, off_alias); },
        Stmt::Try(t, _, _, h, fin) => { for s in t { subst_ptr_off_stmt(s, off_alias); } for s in h { subst_ptr_off_stmt(s, off_alias); } for s in fin { subst_ptr_off_stmt(s, off_alias); } }
        Stmt::Labeled(_, inner) => subst_ptr_off_stmt(inner, off_alias),
        _ => {}
    }
}

fn lower_pointers_stmts(body: &mut Vec<Stmt>, params: &alloc::collections::BTreeMap<String, u8>, all_kinds: &alloc::collections::BTreeMap<String, Vec<u8>>) {
    let mut ptrs: alloc::collections::BTreeSet<String> = alloc::collections::BTreeSet::new();
    let mut boxed: alloc::collections::BTreeSet<String> = alloc::collections::BTreeSet::new();
    ptr_collect(body, params, &mut ptrs, &mut boxed);
    // Callers passing a local to a reference parameter (`inc(v)`): the local must be boxed.
    collect_ref_call_args(body, all_kinds, &mut boxed);
    mark_ref_call_args(body, all_kinds);
    let mut ref_alias: alloc::collections::BTreeMap<String, String> = alloc::collections::BTreeMap::new();
    collect_ref_aliases(body, &mut ref_alias);
    // Pointer-to-array aliases (`int* p = a;` / `int* p = &a[0];`): `p` is an alias for the array.
    let arr_locals: alloc::collections::BTreeSet<String> = body.iter().filter_map(|st| {
        if let Stmt::Let(n, _, e) = st {
            match e {
                Expr::List(_) => Some(n.clone()),
                Expr::Call(cn, _) if cn == "__arr_new" => Some(n.clone()),
                _ => None,
            }
        } else { None }
    }).collect();
    let mut arr_alias: alloc::collections::BTreeMap<String, String> = alloc::collections::BTreeMap::new();
    for st in body.iter() {
        if let Stmt::Let(n, _, Expr::Call(cn, a)) = st {
            if cn == "__ptr_from" && a.len() >= 2 {
                let mut tgt = &a[a.len() - 1];
                if let Expr::Call(inner, ia) = tgt {
                    if inner == "__addr_of" || inner == "__ref_bind" { if let Some(x) = ia.last() { tgt = x; } }
                }
                if let Expr::Index(base, idx) = tgt {
                    if matches!(&**idx, Expr::Int(0)) { tgt = base; }
                }
                if let Expr::Var(v) = tgt {
                    if arr_locals.contains(v) { arr_alias.insert(n.clone(), v.clone()); }
                }
            }
        }
    }
    // Pointer aliases that are reassigned arithmetically (`q = q + k` / `q++`) must not be
    // textually substituted away: they are lowered to offset variables by the dynamic pointer
    // pass below.
    let mut dyn_alias: alloc::collections::BTreeSet<String> = alloc::collections::BTreeSet::new();
    fn find_reassigned(body: &[Stmt], set: &mut alloc::collections::BTreeSet<String>) {
        for st in body {
            match st {
                Stmt::Assign(n, Expr::Bin(BinOp::Add | BinOp::Sub, a, _)) => {
                    if let Expr::Var(src) = &**a { if src == n { set.insert(n.clone()); } }
                }
                Stmt::If(_, t, e) => { find_reassigned(t, set); find_reassigned(e, set); }
                Stmt::While(_, b) | Stmt::Block(b) => find_reassigned(b, set),
                Stmt::Try(t, _, _, h, fin) => { find_reassigned(t, set); find_reassigned(h, set); find_reassigned(fin, set); }
                _ => {}
            }
        }
    }
    find_reassigned(body, &mut dyn_alias);
    arr_alias.retain(|k, _| !dyn_alias.contains(k));
    for (k, v) in &arr_alias { ref_alias.insert(k.clone(), v.clone()); }
    if !ref_alias.is_empty() {
        let mut nb: Vec<Stmt> = Vec::new();
        for st in body.drain(..) {
            if let Stmt::Let(n, _, Expr::Call(cn, _)) = &st {
                if (cn == "__ref_bind" || cn == "__ptr_from") && ref_alias.contains_key(n) { continue; }
            }
            let mut st2 = st;
            subst_alias_stmt(&mut st2, &ref_alias);
            nb.push(st2);
        }
        *body = nb;
    }
    for a in &arr_locals { ptrs.insert(a.clone()); }
    let mut out: Vec<Stmt> = Vec::new();
    for st in body.drain(..) {
        lower_stmt(st, &ptrs, &boxed, &mut out);
    }
    *body = out;
    // Pointer arithmetic aliases: `int* q = p + 2` lowered to `q = __ptr_alias(ty, p + 2)`.
    // Resolve them symbolically so uses `q[i]` / `*q` / `q->f` index the base array at
    // `i + offset` (writes through the pointer mutate the base array, as in C).
    {
        let mut off_alias: alloc::collections::BTreeMap<String, (String, i64)> = alloc::collections::BTreeMap::new();
        for st in body.iter() {
            if let Stmt::Let(n, _, Expr::Call(cn, a)) = st {
                if (cn == "__ptr_alias" || cn == "__ptr_from") && a.len() == 2 {
                    if let Expr::Bin(op @ (BinOp::Add | BinOp::Sub), base, k) = &a[1] {
                        if let (Expr::Var(b), Expr::Int(kv)) = (&**base, &**k) {
                            let delta = if matches!(op, BinOp::Add) { *kv } else { -*kv };
                            if let Some((bb, bo)) = off_alias.get(b) {
                                off_alias.insert(n.clone(), (bb.clone(), bo + delta));
                            } else if arr_locals.contains(b) || ptrs.contains(b) {
                                off_alias.insert(n.clone(), (b.clone(), delta));
                            }
                        }
                    }
                }
            }
        }
        if !off_alias.is_empty() {
            body.retain(|st| match st {
                Stmt::Let(n, _, Expr::Call(cn, _)) => !((cn == "__ptr_alias" || cn == "__ptr_from") && off_alias.contains_key(n)),
                _ => true,
            });
            for st in body.iter_mut() { subst_ptr_off_stmt(st, &off_alias); }
        }
    }
    // Dynamic pointer arithmetic: a pointer variable `q` aliasing an array (or another pointer)
    // that is reassigned with `q = q + k` / `q = q - k` (or `q++` / `q += k` already parsed as
    // `q = q + k`) inside a loop. Give `q` a hidden integer offset variable and rewrite reads
    // `q[i]` / `*q` to `base[offset + i]` and updates to offset arithmetic.
    {
        let mut base_of: alloc::collections::BTreeMap<String, String> = alloc::collections::BTreeMap::new();
        for st in body.iter() {
            if let Stmt::Let(n, _, Expr::Call(cn, a)) = st {
                if (cn == "__ptr_alias" || cn == "__ptr_from") && a.len() == 2 {
                    if let Expr::Var(src) = &a[1] {
                        if arr_locals.contains(src) || ptrs.contains(src) {
                            base_of.insert(n.clone(), src.clone());
                        }
                    }
                }
            }
        }
        // Resolve alias chains to the root alias variable (which still holds the array value).
        let resolve = |name: &str, map: &alloc::collections::BTreeMap<String, String>| -> String {
            let mut cur = name.to_string();
            for _ in 0..16 {
                match map.get(&cur) { Some(nx) if nx != &cur => cur = nx.clone(), _ => break }
            }
            cur
        };
        // Find pointer vars reassigned with arithmetic (`q = q + k` / `q - k`).
        let mut dyn_ptrs: alloc::collections::BTreeMap<String, String> = alloc::collections::BTreeMap::new();
        fn find_dyn(body: &[Stmt], base_of: &alloc::collections::BTreeMap<String, String>,
                    resolve: &dyn Fn(&str, &alloc::collections::BTreeMap<String, String>) -> String,
                    out: &mut alloc::collections::BTreeMap<String, String>) {
            for st in body {
                match st {
                    Stmt::Assign(n, Expr::Bin(BinOp::Add | BinOp::Sub, a, _)) => {
                        if let Expr::Var(src) = &**a {
                            if src == n {
                                if let Some(b) = base_of.get(n) { out.insert(n.clone(), resolve(b, base_of)); }
                            }
                        }
                    }
                    Stmt::If(_, t, e) => { find_dyn(t, base_of, resolve, out); find_dyn(e, base_of, resolve, out); }
                    Stmt::While(_, b) | Stmt::Block(b) => find_dyn(b, base_of, resolve, out),
                    Stmt::Try(t, _, _, h, fin) => { find_dyn(t, base_of, resolve, out); find_dyn(h, base_of, resolve, out); find_dyn(fin, base_of, resolve, out); }
                    _ => {}
                }
            }
        }
        find_dyn(body, &base_of, &resolve, &mut dyn_ptrs);
        if !dyn_ptrs.is_empty() {
            let mut prelude: Vec<Stmt> = Vec::new();
            for q in dyn_ptrs.keys() {
                prelude.push(Stmt::Let(alloc::format!("{}__off", q), Some(Ty::I64), Expr::Int(0)));
            }
            // Replace local declarations `q = __ptr_alias(ty, base [+/- k])`:
            //   base now lives in a fresh name `q__base`; q__off initialized from k.
            let mut init_off: alloc::collections::BTreeMap<String, (String, Expr)> = alloc::collections::BTreeMap::new();
            for (q, base) in &dyn_ptrs {
                if q == base { continue; }
                init_off.insert(q.clone(), (base.clone(), Expr::Int(0)));
            }
            let declared_here: alloc::collections::BTreeSet<String> = body.iter().filter_map(|st| if let Stmt::Let(n, _, _) = st { Some(n.clone()) } else { None }).collect();
            let mut nb: Vec<Stmt> = Vec::new();
            for st in body.drain(..) {
                if let Stmt::Let(n, _, Expr::Call(cn, a)) = &st {
                    if dyn_ptrs.contains_key(n) && (cn == "__ptr_alias" || cn == "__ptr_from") && a.len() == 2 {
                        // Keep `n` bound to the base value (pointer uses go through n__off).
                        if let Expr::Bin(op @ (BinOp::Add | BinOp::Sub), b, k) = &a[1] {
                            if let Expr::Var(src) = &**b {
                                let base = resolve(src, &base_of);
                                let kval = if matches!(op, BinOp::Add) { (**k).clone() } else { Expr::Neg(Box::new((**k).clone())) };
                                nb.push(Stmt::Let(n.clone(), None, Expr::Var(base.clone())));
                                if let Some(slot) = init_off.get_mut(n) { slot.1 = kval; }
                                continue;
                            }
                        }
                        if let Expr::Var(src) = &a[1] {
                            let base = resolve(src, &base_of);
                            nb.push(Stmt::Let(n.clone(), None, Expr::Var(base.clone())));
                            if let Some(slot) = init_off.get_mut(n) { slot.1 = Expr::Int(0); }
                            continue;
                        }
                    }
                }
                nb.push(st);
            }
            *body = nb;
            for (q, (_base, k)) in init_off {
                if declared_here.contains(&q) { prelude.push(Stmt::Assign(alloc::format!("{}__off", q), k)); }
            }
            // Rewrite assignments and index/deref reads.
            for st in body.iter_mut() { subst_dyn_ptr_stmt(st, &dyn_ptrs); }
            // Also rewrite dereferences `*q` (already lowered to `q[0]` by `lower_stmt`).
            prelude.append(body);
            *body = prelude;
        }
    }
}

/// Rewrite dynamic pointer offsets: `q = q + k` -> `q__off = q__off + k`; `q[i]` -> `q[off+i]`.
fn subst_dyn_ptr_expr(e: &mut Expr, dyn_ptrs: &alloc::collections::BTreeMap<String, String>) {
    match e {
        Expr::Index(a, i) => {
            subst_dyn_ptr_expr(a, dyn_ptrs);
            subst_dyn_ptr_expr(i, dyn_ptrs);
            if let Expr::Var(v) = &**a {
                if dyn_ptrs.contains_key(v) {
                    let off = Expr::Var(alloc::format!("{}__off", v));
                    let idx = (**i).clone();
                    *i = Box::new(Expr::Bin(BinOp::Add, Box::new(off), Box::new(idx)));
                }
            }
        }
        Expr::Bin(_, a, b) => { subst_dyn_ptr_expr(a, dyn_ptrs); subst_dyn_ptr_expr(b, dyn_ptrs); }
        Expr::Neg(a) | Expr::Not(a) => subst_dyn_ptr_expr(a, dyn_ptrs),
        Expr::Call(_, a) => for x in a { subst_dyn_ptr_expr(x, dyn_ptrs); },
        Expr::Method(r, _, a) => { subst_dyn_ptr_expr(r, dyn_ptrs); for x in a { subst_dyn_ptr_expr(x, dyn_ptrs); } }
        Expr::Field(a, _) => subst_dyn_ptr_expr(a, dyn_ptrs),
        Expr::List(xs) => for x in xs { subst_dyn_ptr_expr(x, dyn_ptrs); },
        Expr::Record(fs) => for (_, x) in fs { subst_dyn_ptr_expr(x, dyn_ptrs); },
        Expr::Dict(kv) => for (k, v) in kv { subst_dyn_ptr_expr(k, dyn_ptrs); subst_dyn_ptr_expr(v, dyn_ptrs); },
        _ => {}
    }
}
fn subst_dyn_ptr_stmt(st: &mut Stmt, dyn_ptrs: &alloc::collections::BTreeMap<String, String>) {
    match st {
        Stmt::Assign(n, e) => {
            if dyn_ptrs.contains_key(n) {
                if let Expr::Bin(op @ (BinOp::Add | BinOp::Sub), a, k) = e {
                    if let Expr::Var(src) = &**a {
                        if src == &*n {
                            let off = Expr::Var(alloc::format!("{}__off", n));
                            let k2 = (**k).clone();
                            *e = Expr::Bin(*op, Box::new(off), Box::new(k2));
                            *n = alloc::format!("{}__off", n);
                            return;
                        }
                    }
                }
            }
            subst_dyn_ptr_expr(e, dyn_ptrs);
        }
        Stmt::Let(_, _, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => subst_dyn_ptr_expr(e, dyn_ptrs),
        Stmt::IndexAssign(a, i, v) => { subst_dyn_ptr_expr(a, dyn_ptrs); subst_dyn_ptr_expr(i, dyn_ptrs); subst_dyn_ptr_expr(v, dyn_ptrs); }
        Stmt::FieldAssign(a, _, v) => { subst_dyn_ptr_expr(a, dyn_ptrs); subst_dyn_ptr_expr(v, dyn_ptrs); }
        Stmt::If(c, t, e) => { subst_dyn_ptr_expr(c, dyn_ptrs); for s in t { subst_dyn_ptr_stmt(s, dyn_ptrs); } for s in e { subst_dyn_ptr_stmt(s, dyn_ptrs); } }
        Stmt::While(c, b) | Stmt::ForEach(_, c, b) => { subst_dyn_ptr_expr(c, dyn_ptrs); for s in b { subst_dyn_ptr_stmt(s, dyn_ptrs); } }
        Stmt::Block(b) => for s in b { subst_dyn_ptr_stmt(s, dyn_ptrs); },
        Stmt::Try(t, _, _, h, fin) => { for s in t { subst_dyn_ptr_stmt(s, dyn_ptrs); } for s in h { subst_dyn_ptr_stmt(s, dyn_ptrs); } for s in fin { subst_dyn_ptr_stmt(s, dyn_ptrs); } }
        Stmt::Labeled(_, inner) => subst_dyn_ptr_stmt(inner, dyn_ptrs),
        _ => {}
    }
}

fn collect_ref_aliases(body: &[Stmt], out: &mut alloc::collections::BTreeMap<String, String>) {
    for st in body {
        if let Stmt::Let(n, _, Expr::Call(cn, a)) = st {
            if cn == "__ref_bind" {
                if let Some(arg) = a.last() {
                    if let Expr::Var(target) = arg {
                        out.insert(n.clone(), target.clone());
                    } else if let Expr::Index(base, _) = arg {
                        if let Expr::Var(target) = &**base { out.insert(n.clone(), target.clone()); }
                    }
                }
            }
        }
        match st {
            Stmt::If(_, t, e) => { collect_ref_aliases(t, out); collect_ref_aliases(e, out); }
            Stmt::While(_, b) | Stmt::Block(b) => collect_ref_aliases(b, out),
            _ => {}
        }
    }
}
fn subst_alias_stmt(st: &mut Stmt, map: &alloc::collections::BTreeMap<String, String>) {
    match st {
        Stmt::Assign(n, e) => { if let Some(t) = map.get(n) { *n = t.clone(); } subst_alias_expr(e, map); }
        Stmt::Let(_, _, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => subst_alias_expr(e, map),
        Stmt::IndexAssign(a, i, v) => { subst_alias_expr(a, map); subst_alias_expr(i, map); subst_alias_expr(v, map); }
        Stmt::FieldAssign(a, _, v) => { subst_alias_expr(a, map); subst_alias_expr(v, map); }
        Stmt::If(c, t, e) => { subst_alias_expr(c, map); for s in t { subst_alias_stmt(s, map); } for s in e { subst_alias_stmt(s, map); } }
        Stmt::While(c, b) | Stmt::ForEach(_, c, b) => { subst_alias_expr(c, map); for s in b { subst_alias_stmt(s, map); } }
        Stmt::Block(b) => for s in b { subst_alias_stmt(s, map); },
        Stmt::Try(t, _, _, h, fin) => { for s in t { subst_alias_stmt(s, map); } for s in h { subst_alias_stmt(s, map); } for s in fin { subst_alias_stmt(s, map); } }
        Stmt::Labeled(_, inner) => subst_alias_stmt(inner, map),
        _ => {}
    }
}
fn subst_alias_expr(e: &mut Expr, map: &alloc::collections::BTreeMap<String, String>) {
    match e {
        Expr::Var(n) => { if let Some(t) = map.get(n) { *n = t.clone(); } }
        Expr::Bin(_, a, b) => { subst_alias_expr(a, map); subst_alias_expr(b, map); }
        Expr::Neg(a) | Expr::Not(a) => subst_alias_expr(a, map),
        Expr::Call(_, a) => for x in a { subst_alias_expr(x, map); },
        Expr::Method(r, _, a) => { subst_alias_expr(r, map); for x in a { subst_alias_expr(x, map); } }
        Expr::Index(a, b) => { subst_alias_expr(a, map); subst_alias_expr(b, map); }
        Expr::Field(a, _) => subst_alias_expr(a, map),
        Expr::List(xs) => for x in xs { subst_alias_expr(x, map); },
        Expr::Record(fs) => for (_, x) in fs { subst_alias_expr(x, map); },
        Expr::Dict(kv) => for (k, v) in kv { subst_alias_expr(k, map); subst_alias_expr(v, map); },
        _ => {}
    }
}

/// Address-of `&x` / `&a[0]` as a pointer value (box for boxed scalars, list for arrays).
fn lower_addr_of(arg: &Expr, boxed: &alloc::collections::BTreeSet<String>) -> Expr {
    match arg {
        Expr::Call(n, a) if (n == "__addr_of" || n == "__ref_bind" || n == "__ptr_from") => {
            // The last argument is the operand (pointer/ref declarations prepend a type string).
            a.last().map(|x| lower_addr_of(x, boxed)).unwrap_or(Expr::Int(0))
        }
        Expr::Var(v) if boxed.contains(v) => Expr::Var(v.clone()),
        Expr::Index(a, idx) if matches!(&**idx, Expr::Int(0)) => lower_addr_of(a, boxed),
        Expr::Var(v) => Expr::Var(v.clone()),
        other => lower_expr(other.clone(), &alloc::collections::BTreeSet::new(), boxed),
    }
}

fn lower_stmt(st: Stmt, ptrs: &alloc::collections::BTreeSet<String>, boxed: &alloc::collections::BTreeSet<String>, out: &mut Vec<Stmt>) {
    match st {
        Stmt::Let(n, dt, e) => {
            match &e {
                Expr::Call(cn, a) if cn == "__ptr_new" => {
                    // Heap scalar: `let p = [init]` (the box is the pointer value).
                    let init = a.first().cloned().unwrap_or(Expr::Int(0));
                    let init2 = lower_expr(init, ptrs, boxed);
                    out.push(Stmt::Let(n, None, Expr::List(alloc::vec![init2])));
                    return;
                }
                Expr::Call(cn, a) if cn.starts_with("__heap_new_") => {
                    // Heap struct: `let p = [T(args)]` (boxed object pointer).
                    let cls = cn.strip_prefix("__heap_new_").unwrap_or("").to_string();
                    let mut a2 = Vec::new();
                    for x in a { a2.push(lower_expr(x.clone(), ptrs, boxed)); }
                    out.push(Stmt::Let(n, None, Expr::List(alloc::vec![Expr::Call(alloc::format!("__new_{}", cls), a2)])));
                    return;
                }
                Expr::Call(cn, a) if cn.starts_with("__heap_arr_new_") => {
                    let cls = cn.strip_prefix("__heap_arr_new_").unwrap_or("").to_string();
                    let n2 = lower_expr(a.first().cloned().unwrap_or(Expr::Int(0)), ptrs, boxed);
                    out.push(Stmt::Let(n, None, Expr::Call(String::from("__arr_new_obj"), alloc::vec![Expr::Str(cls), n2])));
                    return;
                }
                Expr::Call(cn, a) if cn == "__ptr_from" => {
                    let (ty, target_expr) = if a.len() >= 2 { (a[0].clone(), Some(&a[1])) } else { (Expr::Str(String::from("int")), a.first()) };
                    let target = target_expr.map(|x| lower_addr_of(x, boxed)).unwrap_or(Expr::Int(0));
                    // Keep a marker carrying the declared element type so template deduction sees `T*`.
                    out.push(Stmt::Let(n, None, Expr::Call(String::from("__ptr_alias"), alloc::vec![ty, target])));
                    return;
                }
                Expr::Call(cn, _) if cn == "__ref_bind" => return,
                Expr::Call(cn, a) if cn == "__arr_new" => {
                    let n_expr = lower_expr(a.first().cloned().unwrap_or(Expr::Int(0)), ptrs, boxed);
                    out.push(Stmt::Let(n, None, Expr::Call(String::from("__arr_new"), alloc::vec![n_expr])));
                    return;
                }
                _ => {}
            }
            let e2 = lower_expr(e, ptrs, boxed);
            if boxed.contains(&n) && !ptrs.contains(&n) {
                out.push(Stmt::Let(n, dt, Expr::List(alloc::vec![e2])));
            } else {
                out.push(Stmt::Let(n, dt, e2));
            }
        }
        Stmt::Assign(n, e) => {
            let e2 = lower_expr(e, ptrs, boxed);
            if boxed.contains(&n) && !ptrs.contains(&n) {
                out.push(Stmt::IndexAssign(Expr::Var(n), Expr::Int(0), e2));
            } else {
                out.push(Stmt::Assign(n, e2));
            }
        }
        Stmt::IndexAssign(a, i, v) => {
            let a2 = lower_expr(a, ptrs, boxed);
            let i2 = lower_expr(i, ptrs, boxed);
            let v2 = lower_expr(v, ptrs, boxed);
            out.push(Stmt::IndexAssign(a2, i2, v2));
        }
        Stmt::FieldAssign(a, f, v) => {
            let a2 = lower_expr(a, ptrs, boxed);
            let v2 = lower_expr(v, ptrs, boxed);
            out.push(Stmt::FieldAssign(a2, f, v2));
        }
        Stmt::ExprStmt(e) => {
            // `*p = v` (from the parser's __deref_set) -> `p[0] = v`; `delete p` -> no-op.
            if let Expr::Call(cn, a) = &e {
                if cn == "__deref_set" && a.len() == 2 {
                    let is_ptr = match &a[0] {
                        Expr::Var(v) => ptrs.contains(v) || boxed.contains(v),
                        Expr::Call(c2, _) => matches!(c2.as_str(), "__addr_of" | "__ptr_from" | "__ptr_new" | "__ptr_alias" | "__ref_bind") || c2.starts_with("__heap_new_"),
                        _ => false,
                    };
                    if is_ptr {
                        let p = lower_ptr_value(a[0].clone(), ptrs, boxed);
                        let v = lower_expr(a[1].clone(), ptrs, boxed);
                        out.push(Stmt::IndexAssign(p, Expr::Int(0), v));
                        return;
                    }
                    let p = lower_expr(a[0].clone(), ptrs, boxed);
                    let v = lower_expr(a[1].clone(), ptrs, boxed);
                    out.push(Stmt::ExprStmt(Expr::Call(String::from("__deref_set"), alloc::vec![p, v])));
                    return;
                }
                if cn == "__arrow_set" && a.len() == 3 {
                    let p = lower_ptr_value(a[0].clone(), ptrs, boxed);
                    let f = if let Expr::Str(s) = &a[1] { s.clone() } else { String::new() };
                    let v = lower_expr(a[2].clone(), ptrs, boxed);
                    out.push(Stmt::FieldAssign(Expr::Index(Box::new(p), Box::new(Expr::Int(0))), f, v));
                    return;
                }
                if cn == "__delete" { return; }
            }
            out.push(Stmt::ExprStmt(lower_expr(e, ptrs, boxed)));
        }
        Stmt::Return(e) => out.push(Stmt::Return(lower_expr(e, ptrs, boxed))),
        Stmt::Throw(e) => out.push(Stmt::Throw(lower_expr(e, ptrs, boxed))),
        Stmt::If(c, t, e) => {
            let c2 = lower_expr(c, ptrs, boxed);
            let mut t2 = Vec::new();
            for s in t { lower_stmt(s, ptrs, boxed, &mut t2); }
            let mut e2 = Vec::new();
            for s in e { lower_stmt(s, ptrs, boxed, &mut e2); }
            out.push(Stmt::If(c2, t2, e2));
        }
        Stmt::While(c, b) => {
            let c2 = lower_expr(c, ptrs, boxed);
            let mut b2 = Vec::new();
            for s in b { lower_stmt(s, ptrs, boxed, &mut b2); }
            out.push(Stmt::While(c2, b2));
        }
        Stmt::ForEach(v, c, b) => {
            let c2 = lower_expr(c, ptrs, boxed);
            let mut b2 = Vec::new();
            for s in b { lower_stmt(s, ptrs, boxed, &mut b2); }
            out.push(Stmt::ForEach(v, c2, b2));
        }
        Stmt::Block(b) => {
            let mut b2 = Vec::new();
            for s in b { lower_stmt(s, ptrs, boxed, &mut b2); }
            out.push(Stmt::Block(b2));
        }
        Stmt::Try(t, cv, ct, h, fin) => {
            let mut t2 = Vec::new(); for s in t { lower_stmt(s, ptrs, boxed, &mut t2); }
            let mut h2 = Vec::new(); for s in h { lower_stmt(s, ptrs, boxed, &mut h2); }
            let mut f2 = Vec::new(); for s in fin { lower_stmt(s, ptrs, boxed, &mut f2); }
            out.push(Stmt::Try(t2, cv, ct, h2, f2));
        }
        Stmt::Labeled(_, inner) => lower_stmt(*inner, ptrs, boxed, out),
        other => out.push(other),
    }
}

/// Lower an expression used as a pointer value (no automatic `[0]` read of pointer vars).
fn lower_ptr_value(e: Expr, ptrs: &alloc::collections::BTreeSet<String>, boxed: &alloc::collections::BTreeSet<String>) -> Expr {
    match e {
        Expr::Var(_) => e,
        Expr::Call(n, a) if n == "__addr_of" || n == "__ptr_from" || n == "__ref_bind" => {
            a.last().map(|x| lower_addr_of(x, boxed)).unwrap_or(Expr::Int(0))
        }
        Expr::Call(n, a) if n == "__ptr_alias" && a.len() == 2 => {
            let ty = a[0].clone();
            let target = lower_ptr_value(a.into_iter().nth(1).unwrap_or(Expr::Int(0)), ptrs, boxed);
            Expr::Call(String::from("__ptr_alias"), alloc::vec![ty, target])
        }
        Expr::Call(n, a) if n == "__deref" && a.len() == 1 => {
            // `&*p` -> p
            lower_ptr_value(a[0].clone(), ptrs, boxed)
        }
        other => lower_expr(other, ptrs, boxed),
    }
}

fn lower_expr(e: Expr, ptrs: &alloc::collections::BTreeSet<String>, boxed: &alloc::collections::BTreeSet<String>) -> Expr {
    match e {
        Expr::Var(n) => {
            if boxed.contains(&n) && !ptrs.contains(&n) {
                Expr::Index(Box::new(Expr::Var(n)), Box::new(Expr::Int(0)))
            } else {
                Expr::Var(n)
            }
        }
        Expr::Bin(op, a, b) => Expr::Bin(op, Box::new(lower_expr(*a, ptrs, boxed)), Box::new(lower_expr(*b, ptrs, boxed))),
        Expr::Neg(a) => Expr::Neg(Box::new(lower_expr(*a, ptrs, boxed))),
        Expr::Not(a) => Expr::Not(Box::new(lower_expr(*a, ptrs, boxed))),
        Expr::Call(n, a) => {
            if n == "__addr_of" || n == "__ptr_from" || n == "__ref_bind" {
                // Keep the address-of marker: template deduction in demos-core inspects it to
                // infer `T*`; its operand is the boxed local itself (no `[0]` read).
                let tgt = a.last().map(|x| lower_addr_of(x, boxed)).unwrap_or(Expr::Int(0));
                return Expr::Call(String::from("__addr_of"), alloc::vec![tgt]);
            }
            if n == "__ptr_new" {
                let init = lower_expr(a.into_iter().next().unwrap_or(Expr::Int(0)), ptrs, boxed);
                return Expr::List(alloc::vec![init]);
            }
            if let Some(cls) = n.strip_prefix("__heap_new_") {
                // `new T(args)`: heap allocation of a struct object; lowered to a boxed object
                // pointer `[T(args)]` (runtime) and evaluated as a const-heap object in constexpr.
                let cls = cls.to_string();
                let mut args2 = Vec::new();
                for x in a { args2.push(lower_expr(x, ptrs, boxed)); }
                return Expr::List(alloc::vec![Expr::Call(alloc::format!("__new_{}", cls), args2)]);
            }
            if let Some(cls) = n.strip_prefix("__heap_arr_new_") {
                let cls = cls.to_string();
                let n2 = lower_expr(a.into_iter().next().unwrap_or(Expr::Int(0)), ptrs, boxed);
                return Expr::Call(String::from("__arr_new_obj"), alloc::vec![Expr::Str(cls), n2]);
            }
            if n == "__deref" && a.len() == 1 {
                // Pointer dereference `*p` -> `p[0]`; `*(p + k)` -> `p[k]`. Non-pointer operands
                // (e.g. C++ iterator/index values in `*it`) keep the identity `__deref`.
                let is_ptr = match &a[0] {
                    Expr::Var(v) => ptrs.contains(v) || boxed.contains(v),
                    Expr::Call(cn, _) => matches!(cn.as_str(), "__addr_of" | "__ptr_from" | "__ptr_new" | "__ptr_alias" | "__ref_bind") || cn.starts_with("__heap_new_"),
                    Expr::Bin(BinOp::Add, base, _) => matches!(&**base, Expr::Var(v) if ptrs.contains(v) || boxed.contains(v)),
                    Expr::Bin(BinOp::Sub, base, _) => matches!(&**base, Expr::Var(v) if ptrs.contains(v) || boxed.contains(v)),
                    _ => false,
                };
                if is_ptr {
                    if let Expr::Bin(BinOp::Add, base, idx) = a[0].clone() {
                        let pv = lower_ptr_value(*base, ptrs, boxed);
                        let iv = lower_expr(*idx, ptrs, boxed);
                        return Expr::Index(Box::new(pv), Box::new(iv));
                    }
                    if let Expr::Bin(BinOp::Sub, base, idx) = a[0].clone() {
                        let pv = lower_ptr_value(*base, ptrs, boxed);
                        let iv = lower_expr(*idx, ptrs, boxed);
                        return Expr::Index(Box::new(pv), Box::new(Expr::Neg(Box::new(iv))));
                    }
                    let pv = lower_ptr_value(a[0].clone(), ptrs, boxed);
                    return Expr::Index(Box::new(pv), Box::new(Expr::Int(0)));
                }
                return Expr::Call(n, alloc::vec![lower_expr(a.into_iter().next().unwrap(), ptrs, boxed)]);
            }
            if n == "__arrow" && a.len() == 2 {
                let pv = lower_ptr_value(a[0].clone(), ptrs, boxed);
                let f = if let Expr::Str(s) = &a[1] { s.clone() } else { String::new() };
                return Expr::Field(Box::new(Expr::Index(Box::new(pv), Box::new(Expr::Int(0)))), f);
            }
            if n == "__delete" { return Expr::Int(0); }
            if n == "__ptr_alias" && a.len() == 2 {
                let ty = a[0].clone();
                let target = lower_ptr_value(a.into_iter().nth(1).unwrap(), ptrs, boxed);
                return Expr::Call(String::from("__ptr_alias"), alloc::vec![ty, target]);
            }
            if n == "__ref_arg" && a.len() == 1 {
                return lower_ptr_value(a.into_iter().next().unwrap(), ptrs, boxed);
            }
            let a2: Vec<Expr> = a.into_iter().map(|x| lower_expr(x, ptrs, boxed)).collect();
            Expr::Call(n, a2)
        }
        Expr::Method(r, m, a) => Expr::Method(Box::new(lower_expr(*r, ptrs, boxed)), m, a.into_iter().map(|x| lower_expr(x, ptrs, boxed)).collect()),
        Expr::Index(a, b) => Expr::Index(Box::new(lower_expr(*a, ptrs, boxed)), Box::new(lower_expr(*b, ptrs, boxed))),
        Expr::Field(a, f) => Expr::Field(Box::new(lower_expr(*a, ptrs, boxed)), f),
        Expr::List(xs) => Expr::List(xs.into_iter().map(|x| lower_expr(x, ptrs, boxed)).collect()),
        Expr::Record(fs) => Expr::Record(fs.into_iter().map(|(k, x)| (k, lower_expr(x, ptrs, boxed))).collect()),
        Expr::Dict(kv) => Expr::Dict(kv.into_iter().map(|(k, v)| (lower_expr(k, ptrs, boxed), lower_expr(v, ptrs, boxed))).collect()),
        Expr::Lambda(ps, b) => {
            let mut nb = Vec::new();
            for s in b { lower_stmt(s, ptrs, boxed, &mut nb); }
            Expr::Lambda(ps, nb)
        }
        Expr::NamedLambda(n, ps, b) => {
            let mut nb = Vec::new();
            for s in b { lower_stmt(s, ptrs, boxed, &mut nb); }
            Expr::NamedLambda(n, ps, nb)
        }
        other => other,
    }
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
            let num = core::str::from_utf8(&b[s..i]).map_err(|_| "utf8")?.parse::<i64>().map_err(|_| "int")?;
            // C++ user-defined literal suffix: `5_k` / `12_twice` -> `operator""_k(5)`.
            if i < b.len() && b[i] == b'_' {
                let ts = i;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
                let suffix = core::str::from_utf8(&b[ts..i]).map_err(|_| "utf8")?.to_string();
                out.push(Tk::Id(alloc::format!("__udl_{}", suffix)));
                out.push(Tk::Op("("));
                out.push(Tk::Num(num));
                out.push(Tk::Op(")"));
                continue;
            }
            out.push(Tk::Num(num));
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
            // C++ user-defined string literal suffix: `"hello"_len` -> `__udls__len("hello")`.
            // The suffix token is followed by `( <str> )` from the tokenizer. Skip when this is
            // the `""` of an `operator""_x` declaration/name (preceded by the `operator` keyword).
            let after_operator = matches!(out.last(), Some(Tk::Id(w)) if w == "operator");
            if !after_operator && i < b.len() && b[i] == b'_' {
                let ts = i;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
                let suffix = core::str::from_utf8(&b[ts..i]).map_err(|_| "utf8")?.to_string();
                out.push(Tk::Id(alloc::format!("__udls_{}", suffix)));
                out.push(Tk::Op("("));
                out.push(Tk::Str(st));
                out.push(Tk::Op(")"));
                continue;
            }
            out.push(Tk::Str(st));
            continue;
        }
        if i + 2 < b.len() && &b[i..i + 3] == b"..." {
            out.push(Tk::Op("...")); i += 3; continue;
        }
        let two: Option<&'static str> = if i + 1 < b.len() {
            match &b[i..i + 2] {
                b"==" => Some("=="), b"!=" => Some("!="), b"<=" => Some("<="), b">=" => Some(">="),
                b"&&" => Some("&&"), b"||" => Some("||"), b"+=" => Some("+="), b"-=" => Some("-="),
                b"->" => Some("->"), b"<<" => Some("<<"), b"::" => Some("::"),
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

#[derive(Clone, Copy, PartialEq)]
enum TPKind { Type, Int, Bool }

#[derive(Clone)]
struct TParam { name: String, kind: TPKind, pack: bool, concept: Option<String>, default: Option<Vec<Tk>>, dtype: Option<String> }

#[derive(Clone)]
enum ArgVal { Val(i64), Ty(String) }

#[derive(Clone)]
enum Pat { AnyType(String), PtrType(String), ExactType(String), AnyVal(String), ExactVal(i64), BoolVal(String), ExprPat(Vec<Tk>), PackAny(String) }

#[derive(Clone, Debug)]
enum TArg { Val(i64), Type(String) }

impl TArg {
    fn key(&self) -> String {
        match self { TArg::Val(v) => alloc::format!("{}", v), TArg::Type(t) => t.clone() }
    }
}

#[derive(Clone)]
struct MetaClass {
    base: String,
    params: Vec<TParam>,
    pattern: Vec<Pat>,
    sd: StructDecl,
    consts: Vec<(String, Vec<Tk>)>,
    aliases: Vec<(String, Vec<Tk>)>,
    /// Declared field type names (possibly dependent: `T`, `C<T>`, `Trait<T>::type`).
    ftypes: Vec<(String, String)>,
}

#[derive(Clone)]
struct Cand { score: usize, env: MetaEnv, header: MetaHeader, body: Vec<Stmt>, spec_name: Option<String>, tmpl_params: Vec<TParam>, pack_types: Vec<String>, atoms: Vec<String> }

#[derive(Clone)]
struct MetaFunc {
    func: Func,
    params: Vec<TParam>,
    pattern: Vec<Pat>,
    header: MetaHeader,
}

#[derive(Clone)]
struct MetaHeader {
    ret: Vec<Tk>,
    ret_ptr: bool,
    params: Vec<(Vec<Tk>, String)>,
    /// True for a variadic function parameter pack (`Ts... xs`): the parameter expands to one
    /// function parameter per element of the template type pack.
    param_packs: Vec<bool>,
    /// C++20 requires-clause constraint tokens (empty when unconstrained).
    requires: Vec<Tk>,
}

#[derive(Clone)]
struct MetaObj {
    /// Struct/class type name.
    cls: String,
    /// Field name -> const value (integer; pointer fields hold an integer address id).
    fields: alloc::collections::BTreeMap<String, i64>,
}

#[derive(Clone)]
struct ConstArena {
    heap: alloc::rc::Rc<core::cell::RefCell<alloc::collections::BTreeMap<i64, Vec<i64>>>>,
    objs: alloc::rc::Rc<core::cell::RefCell<alloc::collections::BTreeMap<i64, MetaObj>>>,
    ptr_vals: alloc::rc::Rc<core::cell::RefCell<alloc::collections::BTreeMap<String, (i64, i64)>>>,
    ptr_names: alloc::rc::Rc<core::cell::RefCell<alloc::collections::BTreeMap<String, String>>>,
}

struct MetaEnv {
    vals: alloc::collections::BTreeMap<String, i64>,
    /// Const-eval heap arrays (`int a[N] = {...}` / `new int[n]`): name -> elements.
    arrays: alloc::collections::BTreeMap<String, Vec<i64>>,
    /// Const-eval pointer aliases (`int* p = &x` lowered to `let p = x`): alias -> array name.
    aliases: alloc::collections::BTreeMap<String, String>,
    /// Const-eval heap memory blocks (`new T`, `new int`, `new int[n]`): address id -> block.
    /// `block[0]` is the value of a scalar/struct allocation; `block[1..]` are array elements.
    heap: alloc::rc::Rc<core::cell::RefCell<alloc::collections::BTreeMap<i64, Vec<i64>>>>,
    /// Const-eval struct objects (`new T()` / `T t;`): address id -> object (fields).
    objs: alloc::rc::Rc<core::cell::RefCell<alloc::collections::BTreeMap<i64, MetaObj>>>,
    /// Const-eval pointer values: pointer variable -> (base array/address id, element offset).
    ptr_vals: alloc::rc::Rc<core::cell::RefCell<alloc::collections::BTreeMap<String, (i64, i64)>>>,
    ptr_names: alloc::rc::Rc<core::cell::RefCell<alloc::collections::BTreeMap<String, String>>>,
    /// Const-eval pointer offsets for pointer variables reassigned with `q = q + k` / `q++`:
    /// variable -> (root array/variable name, element offset). Root is followed through `aliases`.
    ptr_off: alloc::collections::BTreeMap<String, (String, i64)>,
    /// Const-eval pointer-valued variables: name -> bound (non-null) flag. Lets a pointer to a
    /// zero scalar (`new int(0)`) stay truthy and `nullptr` compare equal to 0.
    ptrs: alloc::collections::BTreeMap<String, bool>,
    /// Address ids already allocated on the const heap (shared across calls in one evaluation).
    heap_next: core::cell::Cell<i64>,
    types: alloc::collections::BTreeMap<String, String>,
    bools: alloc::collections::BTreeSet<String>,
    /// Variadic parameter packs bound to expanded element variable names (`xs` -> xs_0, xs_1, ...).
    packs: alloc::collections::BTreeMap<String, Vec<String>>,
    /// Variadic template type packs bound to concrete type names (`Ts` -> [int, double, ...]).
    type_packs: alloc::collections::BTreeMap<String, Vec<String>>,
    /// Template-template parameter bindings (`C` -> `Box`).
    tt: alloc::collections::BTreeMap<String, String>,
}

impl Clone for MetaEnv {
    fn clone(&self) -> Self {
        MetaEnv {
            vals: self.vals.clone(), arrays: self.arrays.clone(), aliases: self.aliases.clone(),
            heap: self.heap.clone(),
            objs: self.objs.clone(),
            ptr_vals: self.ptr_vals.clone(),
            ptr_names: self.ptr_names.clone(),
            ptr_off: self.ptr_off.clone(),
            ptrs: self.ptrs.clone(),
            heap_next: core::cell::Cell::new(self.heap_next.get()), types: self.types.clone(),
            bools: self.bools.clone(), packs: self.packs.clone(), type_packs: self.type_packs.clone(),
            tt: self.tt.clone(),
        }
    }
}

impl MetaEnv {
    fn new() -> Self { MetaEnv { vals: alloc::collections::BTreeMap::new(), arrays: alloc::collections::BTreeMap::new(), aliases: alloc::collections::BTreeMap::new(), heap: alloc::rc::Rc::new(core::cell::RefCell::new(alloc::collections::BTreeMap::new())), objs: alloc::rc::Rc::new(core::cell::RefCell::new(alloc::collections::BTreeMap::new())), ptr_vals: alloc::rc::Rc::new(core::cell::RefCell::new(alloc::collections::BTreeMap::new())), ptr_names: alloc::rc::Rc::new(core::cell::RefCell::new(alloc::collections::BTreeMap::new())), ptr_off: alloc::collections::BTreeMap::new(), ptrs: alloc::collections::BTreeMap::new(), heap_next: core::cell::Cell::new(1), types: alloc::collections::BTreeMap::new(), bools: alloc::collections::BTreeSet::new(), packs: alloc::collections::BTreeMap::new(), type_packs: alloc::collections::BTreeMap::new(), tt: alloc::collections::BTreeMap::new() } }
    /// Allocate a fresh const-heap address id (one word).
    fn alloc_addr(&self) -> i64 { let a = self.heap_next.get(); self.heap_next.set(a + 1); a }
    /// Allocate a fresh const-heap address range of `len` words; returns its base address.
    fn alloc_block(&self, len: usize) -> i64 {
        let a = self.heap_next.get();
        self.heap_next.set(a + len.max(1) as i64);
        a
    }
}

fn tokens_text(toks: &[Tk]) -> String {
    let mut out = String::new();
    let mut prev_alnum = false;
    for tk in toks {
        let cur_alnum = matches!(tk, Tk::Id(_) | Tk::Num(_));
        if prev_alnum && cur_alnum { out.push(' '); }
        match tk {
            Tk::Id(w) => out.push_str(w),
            Tk::Num(n) => out.push_str(&alloc::format!("{}", n)),
            Tk::Str(x) => { if let Some(f) = x.strip_prefix("#f") { out.push_str(f); } else if let Some(c) = x.strip_prefix("#c") { let code = c.split('\u{1}').next().unwrap_or("0"); out.push_str(code); } else { out.push('"'); out.push_str(x); out.push('"'); } }
            Tk::Op(o) => out.push_str(o),
            Tk::Eof => {}
        }
        prev_alnum = cur_alnum;
    }
    out
}

fn norm_meta_type(t: &str) -> String {
    let mut owned: String = t.trim().split_whitespace().filter(|w| !matches!(*w, "const" | "volatile" | "typename" | "class")).collect::<Vec<_>>().join(" ");
    if owned.is_empty() { owned = String::from("void"); }
    let t: &str = owned.as_str();
    if let Some(stem) = t.strip_suffix('*') {
        return alloc::format!("{}*", norm_meta_type(stem));
    }
    match t {
        "int" | "long" | "i64" | "size_t" | "unsigned" | "unsigned int" | "unsigned long" | "char" | "short" => String::from("int"),
        "string" | "String" | "str" | "std::string" => String::from("string"),
        "double" | "float" | "f64" => String::from("double"),
        "bool" => String::from("bool"),
        "void" => String::from("void"),
        other => String::from(other),
    }
}

fn parse_pat_tokens(toks: &[Tk], decl: &[TParam]) -> Pat {
    let mut tk: &[Tk] = toks;
    while matches!(tk.first(), Some(Tk::Id(w)) if w == "typename" || w == "class" || w == "const") { tk = &tk[1..]; }
    if tk.len() == 2 && matches!(tk[0], Tk::Id(_)) && matches!(tk[1], Tk::Op("*") | Tk::Op("&")) {
        if let Tk::Id(n) = &tk[0] {
            if decl.iter().any(|t| &t.name == n) { return Pat::PtrType(n.clone()); }
            return Pat::ExactType(alloc::format!("{}*", norm_meta_type(n)));
        }
    }
    if tk.len() == 1 {
        match &tk[0] {
            Tk::Num(n) => return Pat::ExactVal(*n),
            Tk::Id(w) if w == "true" => return Pat::ExactVal(1),
            Tk::Id(w) if w == "false" => return Pat::ExactVal(0),
            Tk::Id(w) => {
                if let Some(tp) = decl.iter().find(|t| &t.name == w) {
                    return match tp.kind {
                        TPKind::Type => Pat::AnyType(w.clone()),
                        TPKind::Int => Pat::AnyVal(w.clone()),
                        TPKind::Bool => Pat::BoolVal(w.clone()),
                    };
                }
                return Pat::ExactType(norm_meta_type(w));
            }
            Tk::Op("-") => {}
            _ => {}
        }
    }
    if tk.len() == 2 && matches!(tk[0], Tk::Op("-")) {
        if let Tk::Num(n) = tk[1] { return Pat::ExactVal(-n); }
    }
    Pat::ExprPat(tk.to_vec())
}

/// Name of the pack variable for a parameter type token slice `Ts...` / `Ts ...`.
fn mf_param_pack_name(toks: &[Tk]) -> Option<String> {
    for tk in toks { if let Tk::Id(w) = tk { return Some(w.clone()); } }
    None
}

/// Bind the expanded element variable names for a function parameter pack `xs` (`xs_0`, ...) in
/// the environment so body rewrites can expand `xs...`.
fn cand_body_env_insert_pack(env: &mut MetaEnv, param_name: &str, names: Vec<String>) {
    env.packs.insert(param_name.to_string(), names);
}

fn pat_match(pat: &Pat, arg: &TArg, env: &mut MetaEnv) -> bool {
    match pat {
        Pat::AnyType(n) => { if let TArg::Type(t) = arg { if let Some(old) = env.types.get(n) { return old == t; } env.types.insert(n.clone(), t.clone()); true } else { false } }
        Pat::PtrType(n) => { if let TArg::Type(t) = arg { if let Some(stem) = t.strip_suffix('*') { let s = String::from(stem); if let Some(old) = env.types.get(n) { return old == &s; } env.types.insert(n.clone(), s); true } else { false } } else { false } }
        Pat::ExactType(t) => matches!(arg, TArg::Type(a) if a == t),
        Pat::AnyVal(n) => { if let TArg::Val(v) = arg { if let Some(old) = env.vals.get(n) { return old == v; } env.vals.insert(n.clone(), *v); true } else { false } }
        Pat::BoolVal(n) => { if let TArg::Val(v) = arg { if let Some(old) = env.vals.get(n) { return old == v; } env.vals.insert(n.clone(), *v); if *v != 0 { env.bools.insert(n.clone()); } true } else { false } }
        Pat::ExactVal(v) => matches!(arg, TArg::Val(a) if a == v),
        Pat::ExprPat(toks) => match arg {
            TArg::Val(v) => eval_const_tokens_plain(toks, env).map(|x| x == *v).unwrap_or(false),
            _ => false,
        },
        Pat::PackAny(_) => true,
    }
}

fn tparam_names(params: Vec<TParam>) -> Vec<String> { params.into_iter().map(|p| p.name).collect() }

fn pat_specificity(p: &Pat) -> usize {
    match p { Pat::ExactVal(_) | Pat::ExactType(_) => 2, Pat::PtrType(_) => 1, Pat::ExprPat(_) => 1, _ => 0 }
}

/// Tiny constant-expression evaluator over raw tokens (used by pattern expressions and for
/// evaluating stringified template arguments). Only arithmetic/boolean operators are handled.
fn eval_const_tokens_plain(toks: &[Tk], env: &MetaEnv) -> Option<i64> {
    let toks = preprocess_basic_tokens(toks, env)?;
    let mut ep = EP { t: toks, i: 0 };
    let e = ep.expr().ok()?;
    if !matches!(ep.peek(), Tk::Eof) { return None; }
    eval_simple_expr(&e, env, &BTreeMap::new())
}

/// Replace `sizeof(...)` with its integer size and evaluate `if constexpr` branches in a token
/// stream (token-level only; type/template-aware rewrites are done by the caller).
fn preprocess_basic_tokens(toks: &[Tk], env: &MetaEnv) -> Option<Vec<Tk>> {
    let mut out: Vec<Tk> = Vec::new();
    let mut i = 0usize;
    while i < toks.len() {
        if matches!(&toks[i], Tk::Id(w) if w == "sizeof") {
            i += 1;
            if i < toks.len() && matches!(toks[i], Tk::Op("(")) {
                i += 1;
                let start = i;
                let mut depth = 0i32;
                while i < toks.len() {
                    if matches!(toks[i], Tk::Op("(")) { depth += 1; }
                    else if matches!(toks[i], Tk::Op(")")) { if depth == 0 { break; } depth -= 1; }
                    i += 1;
                }
                let inner = &toks[start..i];
                if i < toks.len() { i += 1; }
                let sz = meta_sizeof_text(&subst_type_text(&tokens_text(inner), env));
                out.push(Tk::Num(sz));
                continue;
            }
            return None;
        }
        out.push(toks[i].clone());
        i += 1;
    }
    Some(out)
}

fn subst_type_text(text: &str, env: &MetaEnv) -> String {
    let mut out = String::new();
    let b = text.as_bytes();
    let mut i = 0usize;
    while i < b.len() {
        if b[i].is_ascii_alphabetic() || b[i] == b'_' {
            let st = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') { i += 1; }
            let id = &text[st..i];
            if let Some(t) = env.types.get(id) { out.push_str(t); } else { out.push_str(id); }
        } else {
            out.push(b[i] as char);
            i += 1;
        }
    }
    out
}

fn meta_sizeof_text(text: &str) -> i64 {
    let t: String = text.chars().filter(|c| !c.is_whitespace()).collect();
    let t = t.strip_prefix("typename").unwrap_or(&t).to_string();
    if t.ends_with('*') || t.ends_with('&') { return 8; }
    match t.as_str() {
        "char" | "signed char" | "unsigned char" | "bool" => 1,
        "short" | "unsigned short" => 2,
        "int" | "unsigned" | "unsigned int" | "long" | "float" => 4,
        "long long" | "unsigned long" | "double" | "size_t" => 8,
        "string" | "std::string" => 32,
        "void" => 1,
        _ => 4,
    }
}

/// Small recursive-descent parser for expressions in token form.
struct EP { t: Vec<Tk>, i: usize }
impl EP {
    fn peek(&self) -> &Tk { self.t.get(self.i).unwrap_or(&Tk::Eof) }
    fn bump(&mut self) -> Tk { let x = self.t.get(self.i).cloned().unwrap_or(Tk::Eof); self.i += 1; x }
    fn at_op(&self, s: &str) -> bool { matches!(self.peek(), Tk::Op(o) if *o == s) }
    fn at_kw(&self, s: &str) -> bool { matches!(self.peek(), Tk::Id(w) if w == s) }
    fn eat_op(&mut self, s: &str) -> Result<(), ()> { if self.at_op(s) { self.i += 1; Ok(()) } else { Err(()) } }
    fn expr(&mut self) -> Result<Expr, ()> {
        let c = self.or_expr()?;
        if self.at_op("?") {
            self.i += 1;
            let a = self.expr()?;
            self.eat_op(":")?;
            let b = self.expr()?;
            return Ok(Expr::Call(String::from("__ternary"), alloc::vec![c, a, b]));
        }
        Ok(c)
    }
    fn or_expr(&mut self) -> Result<Expr, ()> {
        let mut l = self.and_expr()?;
        while self.at_op("||") { self.i += 1; let r = self.and_expr()?; l = Expr::Bin(BinOp::Or, alloc::boxed::Box::new(l), alloc::boxed::Box::new(r)); }
        Ok(l)
    }
    fn and_expr(&mut self) -> Result<Expr, ()> {
        let mut l = self.bor_expr()?;
        while self.at_op("&&") { self.i += 1; let r = self.bor_expr()?; l = Expr::Bin(BinOp::And, alloc::boxed::Box::new(l), alloc::boxed::Box::new(r)); }
        Ok(l)
    }
    fn bor_expr(&mut self) -> Result<Expr, ()> {
        let mut l = self.bxor_expr()?;
        while self.at_op("|") { self.i += 1; let r = self.bxor_expr()?; l = Expr::Bin(BinOp::BitOr, alloc::boxed::Box::new(l), alloc::boxed::Box::new(r)); }
        Ok(l)
    }
    fn bxor_expr(&mut self) -> Result<Expr, ()> {
        let mut l = self.band_expr()?;
        while self.at_op("^") { self.i += 1; let r = self.band_expr()?; l = Expr::Bin(BinOp::BitXor, alloc::boxed::Box::new(l), alloc::boxed::Box::new(r)); }
        Ok(l)
    }
    fn band_expr(&mut self) -> Result<Expr, ()> {
        let mut l = self.cmp_expr()?;
        while self.at_op("&") { self.i += 1; let r = self.cmp_expr()?; l = Expr::Bin(BinOp::BitAnd, alloc::boxed::Box::new(l), alloc::boxed::Box::new(r)); }
        Ok(l)
    }
    fn cmp_expr(&mut self) -> Result<Expr, ()> {
        let mut l = self.shift_expr()?;
        loop {
            let op = if self.at_op("==") { BinOp::Eq } else if self.at_op("!=") { BinOp::Ne }
                else if self.at_op("<=") { BinOp::Le } else if self.at_op(">=") { BinOp::Ge }
                else if self.at_op("<") { BinOp::Lt } else if self.at_op(">") { BinOp::Gt } else { break };
            self.i += 1;
            let r = self.shift_expr()?;
            l = Expr::Bin(op, alloc::boxed::Box::new(l), alloc::boxed::Box::new(r));
        }
        Ok(l)
    }
    fn shift_expr(&mut self) -> Result<Expr, ()> {
        let mut l = self.add_expr()?;
        loop {
            let op = if self.at_op("<<") { BinOp::Shl } else if self.at_op(">>") { BinOp::Shr } else { break };
            self.i += 1;
            let r = self.add_expr()?;
            l = Expr::Bin(op, alloc::boxed::Box::new(l), alloc::boxed::Box::new(r));
        }
        Ok(l)
    }
    fn add_expr(&mut self) -> Result<Expr, ()> {
        let mut l = self.mul_expr()?;
        loop {
            let op = if self.at_op("+") { BinOp::Add } else if self.at_op("-") { BinOp::Sub } else { break };
            self.i += 1;
            let r = self.mul_expr()?;
            l = Expr::Bin(op, alloc::boxed::Box::new(l), alloc::boxed::Box::new(r));
        }
        Ok(l)
    }
    fn mul_expr(&mut self) -> Result<Expr, ()> {
        let mut l = self.unary_expr()?;
        loop {
            let op = if self.at_op("*") { BinOp::Mul } else if self.at_op("/") { BinOp::Div } else if self.at_op("%") { BinOp::Mod } else { break };
            self.i += 1;
            let r = self.unary_expr()?;
            l = Expr::Bin(op, alloc::boxed::Box::new(l), alloc::boxed::Box::new(r));
        }
        Ok(l)
    }
    fn unary_expr(&mut self) -> Result<Expr, ()> {
        if self.at_op("-") { self.i += 1; return Ok(Expr::Neg(alloc::boxed::Box::new(self.unary_expr()?))); }
        if self.at_op("!") { self.i += 1; return Ok(Expr::Not(alloc::boxed::Box::new(self.unary_expr()?))); }
        if self.at_op("+") { self.i += 1; return self.unary_expr(); }
        if self.at_op("*") { self.i += 1; return Ok(Expr::Call(String::from("__deref"), alloc::vec![self.unary_expr()?])); }
        if self.at_op("&") { self.i += 1; return Ok(Expr::Call(String::from("__addr_of"), alloc::vec![self.unary_expr()?])); }
        self.postfix_expr()
    }
    fn postfix_expr(&mut self) -> Result<Expr, ()> {
        let mut e = self.primary_expr()?;
        loop {
            if self.at_op(".") || self.at_op("->") {
                self.i += 1;
                let f = match self.bump() { Tk::Id(w) => w, _ => return Err(()) };
                if self.at_op("(") {
                    self.i += 1;
                    let mut args = alloc::vec![e];
                    if !self.at_op(")") { loop { args.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } } }
                    self.eat_op(")")?;
                    e = Expr::Call(f, args);
                } else {
                    e = Expr::Field(alloc::boxed::Box::new(e), f);
                }
            } else if self.at_op("::") {
                self.i += 1;
                let f = match self.bump() { Tk::Id(w) => w, _ => return Err(()) };
                e = Expr::Call(String::from("__meta_static_member"), alloc::vec![e, Expr::Str(f)]);
            } else if self.at_op("[") {
                self.i += 1;
                let idx = self.expr()?;
                self.eat_op("]")?;
                e = Expr::Index(alloc::boxed::Box::new(e), alloc::boxed::Box::new(idx));
            } else { break; }
        }
        Ok(e)
    }
    fn primary_expr(&mut self) -> Result<Expr, ()> {
        match self.bump() {
            Tk::Num(n) => Ok(Expr::Int(n)),
            Tk::Str(x) => {
                if let Some(f) = x.strip_prefix("#f") { Ok(Expr::Float(f.parse::<f64>().map_err(|_| ())?)) }
                else if let Some(c) = x.strip_prefix("#c") { Ok(Expr::Int(c.split('\u{1}').next().unwrap_or("0").parse().unwrap_or(0))) }
                else { Ok(Expr::Str(x)) }
            }
            Tk::Id(w) if w == "true" => Ok(Expr::Bool(true)),
            Tk::Id(w) if w == "false" => Ok(Expr::Bool(false)),
            Tk::Id(w) if w == "sizeof" => {
                self.eat_op("(")?;
                let start = self.i;
                let mut depth = 0i32;
                while !matches!(self.peek(), Tk::Eof) {
                    if self.at_op("(") { depth += 1; }
                    else if self.at_op(")") { if depth == 0 { break; } depth -= 1; }
                    self.i += 1;
                }
                let inner = self.t[start..self.i].to_vec();
                self.eat_op(")")?;
                Ok(Expr::Call(String::from("__sizeof"), alloc::vec![Expr::Str(tokens_text(&inner))]))
            }
            Tk::Id(w) if w == "__meta_static" => {
                // synthetic: __meta_static ( __meta_class ( "Base" , args... ) , "member" )
                self.eat_op("(")?;
                let cls = self.expr()?;
                self.eat_op(",")?;
                let member = self.expr()?;
                self.eat_op(")")?;
                Ok(Expr::Call(String::from("__meta_static"), alloc::vec![cls, member]))
            }
            Tk::Id(w) if w == "__meta_class" => {
                self.eat_op("(")?;
                let mut args = Vec::new();
                if !self.at_op(")") { loop { args.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } } }
                self.eat_op(")")?;
                Ok(Expr::Call(String::from("__meta_class"), args))
            }
            Tk::Id(w) if w == "__meta_call" => {
                self.eat_op("(")?;
                let base = self.expr()?;
                self.eat_op(",")?;
                self.eat_op("[")?;
                let mut targs = Vec::new();
                if !self.at_op("]") { loop { targs.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } } }
                self.eat_op("]")?;
                self.eat_op(",")?;
                self.eat_op("[")?;
                let mut cargs = Vec::new();
                if !self.at_op("]") { loop { cargs.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } } }
                self.eat_op("]")?;
                self.eat_op(")")?;
                Ok(Expr::Call(String::from("__meta_call"), alloc::vec![base, Expr::List(targs), Expr::List(cargs)]))
            }
            Tk::Id(w) => {
                if self.at_op("(") {
                    self.i += 1;
                    let mut args = Vec::new();
                    if !self.at_op(")") { loop { args.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } } }
                    self.eat_op(")")?;
                    Ok(Expr::Call(w, args))
                } else if self.at_op("<") {
                    // Templated id `Name<args>::member`: try to parse; if it does not lead to `::`,
                    // treat the identifier as a plain variable and leave `<` to the caller.
                    let save = self.i;
                    let mut j = self.i + 1;
                    let mut d = 1i32;
                    while j < self.t.len() {
                        match &self.t[j] {
                            Tk::Op("<") => d += 1,
                            Tk::Op(">") => { d -= 1; if d == 0 { break; } }
                            _ => {}
                        }
                        j += 1;
                    }
                    if d == 0 && j + 2 < self.t.len()
                        && matches!(self.t.get(j + 1), Some(Tk::Op("::")))
                        && matches!(self.t.get(j + 2), Some(Tk::Id(_)))
                    {
                        let member = match self.t[j + 2].clone() { Tk::Id(m) => m, _ => unreachable!() };
                        let pieces = P::split_commas(&self.t[self.i + 1..j]);
                        let mut args: Vec<Expr> = alloc::vec![Expr::Str(w.clone())];
                        let mut all_ok = true;
                        for piece in pieces {
                            let mut ep = EP { t: piece, i: 0 };
                            match ep.expr() {
                                Ok(e) if matches!(ep.peek(), Tk::Eof) => args.push(e),
                                _ => { all_ok = false; break; }
                            }
                        }
                        if all_ok {
                            self.i = j + 3;
                            let cls = Expr::Call(String::from("__meta_class"), args);
                            return Ok(Expr::Call(String::from("__meta_static"), alloc::vec![cls, Expr::Str(member)]));
                        }
                    }
                    self.i = save;
                    Ok(Expr::Var(w))
                } else {
                    Ok(Expr::Var(w))
                }
            }
            Tk::Op("(") => { let e = self.expr()?; self.eat_op(")")?; Ok(e) }
            Tk::Op("~") => { let e = self.unary_expr()?; Ok(Expr::Not(alloc::boxed::Box::new(e))) }
            _ => Err(()),
        }
    }
}

/// Evaluate a simple parsed expression against constant values only (no template lookups).
fn eval_simple_expr(e: &Expr, env: &MetaEnv, globals: &BTreeMap<String, i64>) -> Option<i64> {
    let ev = |x: &Expr| eval_simple_expr(x, env, globals);
    match e {
        Expr::Int(n) => Some(*n),
        Expr::Bool(b) => Some(if *b { 1 } else { 0 }),
        Expr::Neg(a) => Some(-ev(a)?),
        Expr::Not(a) => Some(if ev(a)? == 0 { 1 } else { 0 }),
        Expr::Var(n) => env.vals.get(n).copied().or_else(|| globals.get(n).copied()),
        Expr::Bin(BinOp::Add, a, b) => Some(ev(a)?.wrapping_add(ev(b)?)),
        Expr::Bin(BinOp::Sub, a, b) => Some(ev(a)?.wrapping_sub(ev(b)?)),
        Expr::Bin(BinOp::Mul, a, b) => Some(ev(a)?.wrapping_mul(ev(b)?)),
        Expr::Bin(BinOp::Div, a, b) => { let d = ev(b)?; if d == 0 { None } else { Some(ev(a)? / d) } }
        Expr::Bin(BinOp::Mod, a, b) => { let d = ev(b)?; if d == 0 { None } else { Some(ev(a)? % d) } }
        Expr::Bin(BinOp::Eq, a, b) => Some(if ev(a)? == ev(b)? { 1 } else { 0 }),
        Expr::Bin(BinOp::Ne, a, b) => Some(if ev(a)? != ev(b)? { 1 } else { 0 }),
        Expr::Bin(BinOp::Lt, a, b) => Some(if ev(a)? < ev(b)? { 1 } else { 0 }),
        Expr::Bin(BinOp::Gt, a, b) => Some(if ev(a)? > ev(b)? { 1 } else { 0 }),
        Expr::Bin(BinOp::Le, a, b) => Some(if ev(a)? <= ev(b)? { 1 } else { 0 }),
        Expr::Bin(BinOp::Ge, a, b) => Some(if ev(a)? >= ev(b)? { 1 } else { 0 }),
        Expr::Bin(BinOp::And, a, b) => Some(if ev(a)? != 0 && ev(b)? != 0 { 1 } else { 0 }),
        Expr::Bin(BinOp::Or, a, b) => Some(if ev(a)? != 0 || ev(b)? != 0 { 1 } else { 0 }),
        Expr::Bin(BinOp::BitAnd, a, b) => Some(ev(a)? & ev(b)?),
        Expr::Bin(BinOp::BitOr, a, b) => Some(ev(a)? | ev(b)?),
        Expr::Bin(BinOp::BitXor, a, b) => Some(ev(a)? ^ ev(b)?),
        Expr::Bin(BinOp::Shl, a, b) => Some(ev(a)?.wrapping_shl(ev(b)? as u32)),
        Expr::Bin(BinOp::Shr, a, b) => Some(ev(a)?.wrapping_shr(ev(b)? as u32)),
        Expr::Call(n, args) if n == "__ternary" && args.len() == 3 => Some(if ev(&args[0])? != 0 { ev(&args[1])? } else { ev(&args[2])? }),
        Expr::Call(n, args) if n == "__sizeof" => {
            if let Some(Expr::Str(t)) = args.first() { Some(meta_sizeof_text(&subst_type_text(t, env))) } else { None }
        }
        Expr::Call(n, args) if n == "min" || n == "max" => {
            let a = ev(args.first()?)?; let b = ev(args.get(1)?)?;
            Some(if n == "min" { a.min(b) } else { a.max(b) })
        }
        Expr::Call(n, args) if n == "abs" => Some(ev(args.first()?)?.abs()),
        _ => None,
    }
}

fn ty_from_meta_type(t: &str) -> Ty {
    match norm_meta_type(t).as_str() {
        "double" => Ty::F64,
        "string" => Ty::Str,
        "bool" => Ty::Bool,
        "void" => Ty::Unit,
        _ => Ty::I64,
    }
}


fn stmts_use_meta_nodes(body: &[Stmt]) -> bool {
    body.iter().any(stmt_uses_meta_node)
}
fn stmt_uses_meta_node(s: &Stmt) -> bool {
    match s {
        Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => expr_uses_meta_node(e),
        Stmt::IndexAssign(a, i, v) => expr_uses_meta_node(a) || expr_uses_meta_node(i) || expr_uses_meta_node(v),
        Stmt::FieldAssign(a, _, v) => expr_uses_meta_node(a) || expr_uses_meta_node(v),
        Stmt::If(c, t, e) => expr_uses_meta_node(c) || stmts_use_meta_nodes(t) || stmts_use_meta_nodes(e),
        Stmt::While(c, b) => expr_uses_meta_node(c) || stmts_use_meta_nodes(b),
        Stmt::Block(b) => stmts_use_meta_nodes(b),
        Stmt::Labeled(_, inner) => stmt_uses_meta_node(inner),
        Stmt::Try(t, _, _, h, fin) => stmts_use_meta_nodes(t) || stmts_use_meta_nodes(h) || stmts_use_meta_nodes(fin),
        Stmt::ForEach(_, c, b) => expr_uses_meta_node(c) || stmts_use_meta_nodes(b),
        _ => false,
    }
}
fn expr_uses_meta_node(e: &Expr) -> bool {
    match e {
        Expr::Call(n, a) => matches!(n.as_str(), "__sizeof" | "__if_constexpr" | "__if_consteval" | "__static_assert" | "__tmpl_new" | "__tmpl_type" | "__tmpl_static" | "__tmpl_call" | "__meta_class" | "__meta_static" | "__ptr_type")
            || a.iter().any(expr_uses_meta_node),
        Expr::Bin(_, a, b) => expr_uses_meta_node(a) || expr_uses_meta_node(b),
        Expr::Neg(a) | Expr::Not(a) => expr_uses_meta_node(a),
        Expr::Method(r, _, a) => expr_uses_meta_node(r) || a.iter().any(expr_uses_meta_node),
        Expr::Index(a, b) => expr_uses_meta_node(a) || expr_uses_meta_node(b),
        Expr::Record(fs) => fs.iter().any(|(_, v)| expr_uses_meta_node(v)),
        Expr::Dict(kv) => kv.iter().any(|(k, v)| expr_uses_meta_node(k) || expr_uses_meta_node(v)),
        Expr::List(xs) => xs.iter().any(expr_uses_meta_node),
        Expr::Field(a, _) => expr_uses_meta_node(a),
        Expr::Lambda(_, b) | Expr::NamedLambda(_, _, b) => stmts_use_meta_nodes(b),
        _ => false,
    }
}

fn tokenize_simple(s: &str) -> Vec<Tk> {
    // Tolerant tokenizer for type strings; returns tokens WITHOUT the trailing Eof marker.
    match tokenize(s) {
        Ok(mut t) => { if matches!(t.last(), Some(Tk::Eof)) { t.pop(); } t }
        Err(_) => Vec::new(),
    }
}

fn pat_env_types(env: &MetaEnv) -> MetaEnv { env.clone() }

/// Token-level constant-expression evaluator (values only; `::` static members handled via
/// the parser's synthetic `__meta_static` nodes).
struct CE<'a> { p: &'a mut P, t: Vec<Tk>, i: usize }
impl<'a> CE<'a> {
    fn peek(&self) -> &Tk { self.t.get(self.i).unwrap_or(&Tk::Eof) }
    fn bump(&mut self) -> Tk { let x = self.t.get(self.i).cloned().unwrap_or(Tk::Eof); self.i += 1; x }
    fn at_op(&self, s: &str) -> bool { matches!(self.peek(), Tk::Op(o) if *o == s) }
    fn at_kw(&self, s: &str) -> bool { matches!(self.peek(), Tk::Id(w) if w == s) }
    fn eat(&mut self, s: &str) -> Option<()> { if self.at_op(s) { self.i += 1; Some(()) } else { None } }
    fn expr(&mut self, env: &MetaEnv, depth: usize) -> Option<i64> {
        if depth > 1024 { return None; }
        let c = self.or_expr(env, depth)?;
        if self.at_op("?") {
            self.i += 1;
            let a = self.expr(env, depth + 1)?;
            self.eat(":")?;
            let b = self.expr(env, depth + 1)?;
            return Some(if c != 0 { a } else { b });
        }
        Some(c)
    }
    fn or_expr(&mut self, env: &MetaEnv, depth: usize) -> Option<i64> {
        let mut l = self.and_expr(env, depth)?;
        while self.at_op("||") { self.i += 1; let r = self.and_expr(env, depth)?; l = if l != 0 || r != 0 { 1 } else { 0 }; }
        Some(l)
    }
    fn and_expr(&mut self, env: &MetaEnv, depth: usize) -> Option<i64> {
        let mut l = self.bor_expr(env, depth)?;
        while self.at_op("&&") { self.i += 1; let r = self.bor_expr(env, depth)?; l = if l != 0 && r != 0 { 1 } else { 0 }; }
        Some(l)
    }
    fn bor_expr(&mut self, env: &MetaEnv, depth: usize) -> Option<i64> {
        let mut l = self.bxor_expr(env, depth)?;
        while self.at_op("|") { self.i += 1; let r = self.bxor_expr(env, depth)?; l |= r; }
        Some(l)
    }
    fn bxor_expr(&mut self, env: &MetaEnv, depth: usize) -> Option<i64> {
        let mut l = self.band_expr(env, depth)?;
        while self.at_op("^") { self.i += 1; let r = self.band_expr(env, depth)?; l ^= r; }
        Some(l)
    }
    fn band_expr(&mut self, env: &MetaEnv, depth: usize) -> Option<i64> {
        // `&` can start an address-of expression in a template argument; for const-eval we only
        // treat it as bitwise-and when it has a left operand.
        let mut l = self.cmp_expr(env, depth)?;
        while self.at_op("&") { self.i += 1; let r = self.cmp_expr(env, depth)?; l &= r; }
        Some(l)
    }
    fn cmp_expr(&mut self, env: &MetaEnv, depth: usize) -> Option<i64> {
        let mut l = self.shift_expr(env, depth)?;
        loop {
            let op = if self.at_op("==") { 0 } else if self.at_op("!=") { 1 } else if self.at_op("<=") { 2 }
                else if self.at_op(">=") { 3 } else if self.at_op("<") { 4 } else if self.at_op(">") { 5 } else { break };
            self.i += 1;
            let r = self.shift_expr(env, depth)?;
            l = match op { 0 => (l == r) as i64, 1 => (l != r) as i64, 2 => (l <= r) as i64, 3 => (l >= r) as i64, 4 => (l < r) as i64, _ => (l > r) as i64 };
        }
        Some(l)
    }
    fn shift_expr(&mut self, env: &MetaEnv, depth: usize) -> Option<i64> {
        let mut l = self.add_expr(env, depth)?;
        loop {
            // NB: `>>` tokens were split for nested template parsing, so `a >> b` is two `>`s.
            if self.at_op("<<") { self.i += 1; let r = self.add_expr(env, depth)?; l = l.wrapping_shl(r as u32); }
            else if self.at_op(">>") { self.i += 1; let r = self.add_expr(env, depth)?; l = l.wrapping_shr(r as u32); }
            else { break; }
        }
        Some(l)
    }
    fn add_expr(&mut self, env: &MetaEnv, depth: usize) -> Option<i64> {
        let mut l = self.mul_expr(env, depth)?;
        loop {
            if self.at_op("+") { self.i += 1; let r = self.mul_expr(env, depth)?; l = l.wrapping_add(r); }
            else if self.at_op("-") { self.i += 1; let r = self.mul_expr(env, depth)?; l = l.wrapping_sub(r); }
            else { break; }
        }
        Some(l)
    }
    fn mul_expr(&mut self, env: &MetaEnv, depth: usize) -> Option<i64> {
        let mut l = self.unary_expr(env, depth)?;
        loop {
            if self.at_op("*") { self.i += 1; let r = self.unary_expr(env, depth)?; l = l.wrapping_mul(r); }
            else if self.at_op("/") { self.i += 1; let r = self.unary_expr(env, depth)?; if r == 0 { return None; } l /= r; }
            else if self.at_op("%") { self.i += 1; let r = self.unary_expr(env, depth)?; if r == 0 { return None; } l %= r; }
            else { break; }
        }
        Some(l)
    }
    fn unary_expr(&mut self, env: &MetaEnv, depth: usize) -> Option<i64> {
        if self.at_op("-") { self.i += 1; return Some(-self.unary_expr(env, depth)?); }
        if self.at_op("!") { self.i += 1; return Some(if self.unary_expr(env, depth)? == 0 { 1 } else { 0 }); }
        if self.at_op("+") { self.i += 1; return self.unary_expr(env, depth); }
        self.postfix_expr(env, depth)
    }
    fn postfix_expr(&mut self, env: &MetaEnv, depth: usize) -> Option<i64> {
        let mut e = self.primary_expr(env, depth)?;
        loop {
            if self.at_op("::") {
                // e must be a class expression: re-parse not possible here (values only); skip.
                return None;
            } else if self.at_op(".") || self.at_op("->") {
                self.i += 1;
                let m = match self.bump() { Tk::Id(w) => w, _ => return None };
                if self.at_op("(") { self.i += 1; if !self.at_op(")") { loop { let _ = self.expr(env, depth + 1)?; if self.at_op(",") { self.i += 1; } else { break; } } } self.eat(")")?; }
                // `.first`/`.second` of pair-like constants: unsupported in const eval
                let _ = m;
                return None;
            } else { break; }
        }
        Some(e)
    }
    fn primary_expr(&mut self, env: &MetaEnv, depth: usize) -> Option<i64> {
        if depth > 1024 { return None; }
        match self.bump() {
            Tk::Num(n) => Some(n),
            Tk::Id(w) if w == "true" => Some(1),
            Tk::Id(w) if w == "false" => Some(0),
            Tk::Id(w) if w.starts_with("__udls_") || w == "operator" => {
                // `"hello"_len` (tokenized as `__udls__len("hello")`) and explicit
                // `operator""_len("hello", 5)` calls in a constant context.
                let (fname, udl_text) = if w == "operator" {
                    let _s = match self.bump() { Tk::Str(x) => x, _ => return None };
                    let suf = match self.bump() { Tk::Id(x) => x, _ => return None };
                    (alloc::format!("operator\"\"{}{}", if suf.starts_with('_') { "" } else { "_" }, suf), true)
                } else {
                    let suf = w.strip_prefix("__udls_").unwrap_or("").to_string();
                    (alloc::format!("operator\"\"{}{}", if suf.starts_with('_') { "" } else { "_" }, suf), true)
                };
                if !self.at_op("(") { return None; }
                self.i += 1;
                let mut vals: Vec<i64> = Vec::new();
                let mut heap_block: Vec<i64> = Vec::new();
                if !self.at_op(")") {
                    loop {
                        if udl_text && self.peek().clone() == Tk::Str(String::new()) {
                            // empty string literal
                            self.i += 1;
                            let bytes: Vec<i64> = alloc::vec![0];
                            let addr = env.alloc_block(bytes.len());
                            env.heap.borrow_mut().insert(addr, bytes);
                            heap_block = env.heap.borrow().get(&addr).cloned().unwrap_or_default();
                            vals.push(addr);
                        } else if let Tk::Str(st) = self.peek().clone() {
                            // string literal argument of a literal operator: pointer to bytes.
                            self.i += 1;
                            if self.at_op(",") {
                                // explicit `operator""_x("lit", n)` form: materialize bytes too.
                                let bytes: Vec<i64> = st.bytes().map(|x| x as i64).chain(core::iter::once(0)).collect();
                                let addr = env.alloc_block(bytes.len());
                                env.heap.borrow_mut().insert(addr, bytes);
                                heap_block = env.heap.borrow().get(&addr).cloned().unwrap_or_default();
                                vals.push(addr);
                            } else {
                                // suffix literal `"lit"_x`: pass pointer + length.
                                let bytes: Vec<i64> = st.bytes().map(|x| x as i64).chain(core::iter::once(0)).collect();
                                let addr = env.alloc_block(bytes.len());
                                env.heap.borrow_mut().insert(addr, bytes);
                                heap_block = env.heap.borrow().get(&addr).cloned().unwrap_or_default();
                                vals.push(addr);
                                vals.push(st.len() as i64);
                            }
                        } else {
                            vals.push(self.expr(env, depth + 1)?);
                        }
                        if self.at_op(",") { self.i += 1; } else { break; }
                    }
                }
                self.eat(")")?;
                if !heap_block.is_empty() {
                    self.p.const_heap_pool.borrow_mut().insert(vals.first().copied().unwrap_or(0), heap_block);
                }
                let prev_arena = self.p.const_arena.borrow_mut().replace(ConstArena {
                    heap: env.heap.clone(), objs: env.objs.clone(),
                    ptr_vals: env.ptr_vals.clone(), ptr_names: env.ptr_names.clone(),
                });
                let r = self.p.eval_named_func_const(&fname, &vals, depth + 1);
                *self.p.const_arena.borrow_mut() = prev_arena;
                return r;
            }
            Tk::Id(w) => {
                if self.at_op("(") {
                    self.i += 1;
                    let mut vals = Vec::new();
                    if !self.at_op(")") { loop { vals.push(self.expr(env, depth + 1)?); if self.at_op(",") { self.i += 1; } else { break; } } }
                    self.eat(")")?;
                    match w.as_str() {
                        "min" if vals.len() == 2 => return Some(vals[0].min(vals[1])),
                        "max" if vals.len() == 2 => return Some(vals[0].max(vals[1])),
                        "abs" if vals.len() == 1 => return Some(vals[0].abs()),
                        _ => {}
                    }
                    return self.p.eval_named_func_const(&w, &vals, depth + 1);
                }
                // `Class<args>::member` as a token sequence: find `<`, parse args, then `::member`.
                if self.at_op("<") {
                    let save = self.i;
                    if let Some(v) = self.try_static_member(&w, env, depth + 1) { return Some(v); }
                    self.i = save;
                    return None;
                }
                if let Some(v) = env.vals.get(&w) { return Some(*v); }
                if let Some(v) = self.p.eval_global_const(&w, depth + 1) { return Some(v); }
                None
            }
            Tk::Op("(") => { let v = self.expr(env, depth + 1)?; self.eat(")")?; Some(v) }
            Tk::Op("~") => { let v = self.unary_expr(env, depth + 1)?; Some(!v) }
            _ => None,
        }
    }
    fn try_static_member(&mut self, base: &str, env: &MetaEnv, depth: usize) -> Option<i64> {
        // Template-template parameter `C<T>::member` -> substitute C's bound template name.
        let base = env.tt.get(base).cloned().unwrap_or_else(|| base.to_string());
        let base = base.as_str();
        self.eat("<")?;
        let start = self.i;
        let mut d = 1i32;
        while self.i < self.t.len() {
            if self.at_op("<") { d += 1; }
            else if self.at_op(">") { d -= 1; if d == 0 { break; } }
            self.i += 1;
        }
        if d != 0 { return None; }
        let inner: Vec<Tk> = self.t[start..self.i].to_vec();
        self.eat(">")?;
        if !self.at_op("::") { return None; }
        self.i += 1;
        let member = match self.bump() { Tk::Id(w) => w, _ => return None };
        // nested class expression `A<B>::member`
        let pieces = P::split_commas(&inner);
        let mut targs = Vec::new();
        for piece in &pieces { targs.push(self.p.eval_targ_tokens(piece, env, depth + 1)?); }
        self.p.eval_class_const(base, &targs, &member, depth + 1)
    }
}

struct P {
    t: Vec<Tk>, i: usize, cur_fields: Vec<String>, cur_locals: Vec<String>, enums: Vec<(String, i64)>,
    // Compile-time template metaprogramming state (cimo only; does not change the shared IR).
    class_params: alloc::collections::BTreeMap<String, Vec<TParam>>,
    func_params: alloc::collections::BTreeMap<String, Vec<TParam>>,
    meta_classes: Vec<MetaClass>,
    /// Shared constexpr heap blocks for array/pointer arguments passed across constant
    /// function calls (each callee gets a fresh MetaEnv; heap blocks are pooled here).
    const_heap_pool: core::cell::RefCell<alloc::collections::BTreeMap<i64, Vec<i64>>>,
    /// Constexpr array-argument writebacks: pending `(caller var, mutated heap block)` copies
    /// applied to the caller's `MetaEnv` after a constant function call.
    arr_writeback: Vec<(String, Vec<i64>)>,
    /// Prototype declarations (`int f(int);`) seen so far: name -> function index.
    proto_funcs: alloc::collections::BTreeMap<String, usize>,
    /// Out-of-line member definitions `int Box::get() { ... }` (class, method) applied to
    /// `ast.structs` after the top-level loop.
    out_of_line_methods: Vec<(String, Func)>,
    meta_funcs: Vec<MetaFunc>,
    meta_func_specs: Vec<(String, Vec<Pat>, Func, MetaHeader)>,
    meta_consts: alloc::collections::BTreeMap<String, Vec<(String, Vec<Tk>)>>,
    meta_cache: alloc::collections::BTreeMap<String, i64>,
    generated_structs: Vec<StructDecl>,
    generated_funcs: Vec<Func>,
    concrete_funcs: alloc::collections::BTreeSet<String>,
    decl_params: Vec<TParam>,
    cur_consts: Vec<(String, Vec<Tk>)>,
    last_was_meta: bool,
    in_template: bool,
    inst_depth: usize,
    last_pattern: Option<(String, Vec<Pat>)>,
    known_templates: Vec<String>,
    last_func_spec: Option<Vec<String>>,
    generated_consts: alloc::collections::BTreeMap<String, alloc::collections::BTreeMap<String, i64>>,
    generated_aliases: alloc::collections::BTreeMap<String, alloc::collections::BTreeMap<String, String>>,
    meta_env_cache: alloc::collections::BTreeMap<String, (String, MetaEnv)>,
    instantiating: alloc::collections::BTreeSet<String>,
    const_funcs: alloc::collections::BTreeMap<String, Func>,
    /// Plain struct definitions seen during parsing (for constexpr `new T(args)` struct
    /// construction with constructors/field inits during static_assert/template evaluation).
    const_struct_defs: alloc::collections::BTreeMap<String, StructDecl>,
    /// Shared const-eval arena handles (`heap`, `objs`, `ptr_vals`, `ptr_names`) for the
    /// current constexpr evaluation, so callee allocations/objects are visible to the caller.
    const_arena: core::cell::RefCell<Option<ConstArena>>,
    cur_aliases: Vec<(String, Vec<Tk>)>,
    meta_type_args: alloc::collections::BTreeMap<String, Vec<TArg>>,
    meta_func_headers: alloc::collections::BTreeMap<String, MetaHeader>,
    last_error: Option<String>,
    local_var_types: BTreeMap<String, String>,
    /// C++20 concept definitions: `template<...> concept Name = <expr>;`
    concepts: alloc::collections::BTreeMap<String, ConceptDef>,
    /// requires-clause tokens captured between `template<...>` and the declaration.
    pending_requires: Vec<Tk>,
    /// Names of type-only function templates handled by demos-core monomorphization (used as
    /// the unconstrained overload fallback next to constrained meta templates).
    type_only_templates: alloc::collections::BTreeSet<String>,
    /// File-scope type aliases (`using Ptr = T*;` / `typedef int myint;`).
    global_aliases: alloc::collections::BTreeMap<String, Vec<Tk>>,
    /// Alias templates (`template<typename T> using Ptr = T*;`): name -> (type params, body tokens).
    alias_templates: alloc::collections::BTreeMap<String, (Vec<String>, Vec<Tk>)>,
    tmpl_arg_paren: bool,
    /// C++17 deduction guides: (template name, param type tokens, return type tokens, template params).
    deduction_guides: Vec<(String, Vec<String>, Vec<Tk>, Vec<TParam>)>,
    /// deduction guide applied for implicit CTAD (template base -> return type tokens), filled
    /// from the first guide whose param list matches the ctor argument count.
    guide_map: alloc::collections::BTreeMap<String, (Vec<String>, Vec<Tk>, Vec<TParam>)>,
    /// struct name -> [(field name, declared type name)] for nested-struct default construction.
    struct_field_types: alloc::collections::BTreeMap<String, Vec<(String, String)>>,
    /// instantiated struct name -> field -> resolved class name (for nested method dispatch).
    inst_field_classes: alloc::collections::BTreeMap<String, alloc::collections::BTreeMap<String, String>>,
    /// Field names of the struct whose methods are currently being rewritten (implicit `this.`
    /// resolution inside meta-class method bodies).
    cur_struct_fields: alloc::collections::BTreeSet<String>,
    /// Local variable / parameter names of the method currently being rewritten (shadow fields).
    cur_struct_locals: alloc::collections::BTreeSet<String>,
    /// Names of functions declared `consteval` (immediate functions): `if consteval` is true.
    consteval_funcs: alloc::collections::BTreeSet<String>,
    /// While rewriting the body of a `consteval` function/constant evaluation context.
    cur_consteval: bool,
    /// Deduced-class variables (`Box b(5)`) -> (template base, template arg text) so static
    /// members accessed through an instance (`b.sz`) can be resolved.
    deduced_vars: alloc::collections::BTreeMap<String, (String, String)>,
    /// Names of pointer/reference/array parameters in the function currently being parsed.
    cur_ptr_params: alloc::collections::BTreeSet<String>,
    /// Local array declarations: name -> size expression tokens (for `sizeof(a)`).
    local_arr_lens: alloc::collections::BTreeMap<String, Vec<Tk>>,
    /// Scalar locals boxed by the pointer lowering pass (`int x = [5]`): reads/writes go via [0].
    boxed_vars: alloc::collections::BTreeSet<String>,
    /// Per-function pointer-local analysis: pointer/reference variable names and aliased targets.
    ptr_vars: alloc::collections::BTreeSet<String>,
    ptr_alias: alloc::collections::BTreeMap<String, String>,
    /// Parameter kinds of the function being parsed: 1 = pointer, 2 = reference.
    cur_ptr_kinds: alloc::collections::BTreeMap<String, u8>,
    cur_ptr_order: Vec<u8>,
    /// All functions' pointer/reference parameter kinds: function name -> (param name -> kind).
    func_ptr_kinds: alloc::collections::BTreeMap<String, alloc::collections::BTreeMap<String, u8>>,
    /// Parameter kind order per function: function name -> [kind by position] (0/1/2).
    func_ptr_order: alloc::collections::BTreeMap<String, Vec<u8>>,
}

#[derive(Clone)]
struct ConceptDef {
    params: Vec<TParam>,
    toks: Vec<Tk>,
}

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

    /// Consume the operator symbol after the `operator` keyword (`operator+`, `operator==`,
    /// `operator<<`, `operator[]`, `operator()`), returning the full normalized name.
    fn parse_operator_suffix(&mut self) -> Result<String, String> {
        if let Tk::Str(_) = self.peek().clone() {
            self.i += 1;
            let suffix = self.ident()?;
            return Ok(alloc::format!("operator\"\"{}", suffix));
        }
        if self.at_op("[") {
            self.i += 1;
            self.eat_op("]")?;
            return Ok(String::from("operator[]"));
        }
        if self.at_op("(") {
            self.i += 1;
            self.eat_op(")")?;
            return Ok(String::from("operator()"));
        }
        if let Tk::Op(o) = self.peek().clone() {
            let syms = ["<<=", ">>=", "==", "!=", "<=", ">=", "&&", "||", "<<", ">>", "->", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "++", "--", "+", "-", "*", "/", "%", "<", ">", "=", "&", "|", "^", "~", "!", ","];
            for sym in syms {
                if o == sym { self.i += 1; return Ok(alloc::format!("operator{}", sym)); }
            }
        }
        Err("cimo: expected operator symbol".to_string())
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
        let mut is_consteval = false;
        while self.at_kw("constexpr") || self.at_kw("inline") || self.at_kw("consteval") {
            if self.at_kw("consteval") { is_consteval = true; }
            self.i += 1;
        }
        let ret = self.ty()?;
        // Multi-word return types (`long long`, `unsigned int`, `long double`): consume the
        // remaining type keywords before the function name.
        while matches!(self.peek(), Tk::Id(w) if matches!(w.as_str(), "long" | "int" | "double" | "char" | "short" | "unsigned" | "signed")) {
            self.i += 1;
        }
        // Pointer/reference return type suffix (`int* f()` / `T& g()`).
        let mut is_ptr_ret = false;
        while self.at_op("*") || self.at_op("&") { if self.at_op("*") { is_ptr_ret = true; } self.i += 1; }
        let _ = is_ptr_ret;
        let mut name = self.ident()?;
        // C++ overloaded/unary/binary operator functions `operator+`, `operator==`, `operator<<`,
        // and user-defined literal operators `operator""_k`: normalize the name.
        if name == "operator" {
            name = self.parse_operator_suffix()?;
        }
        // Out-of-line member definition `int Box::get() { ... }` (optionally qualified
        // `ns::Class::m`): keep the last component as the method name and qualify with the class.
        while self.at_op("::") {
            self.i += 1;
            let seg = self.ident()?;
            name = alloc::format!("{}::{}", name, seg);
        }
        let mut out_of_line_cls: Option<String> = None;
        let mut out_of_line_full = name.clone();
        if let Some((cls, m)) = name.rsplit_once("::") {
            out_of_line_cls = Some(cls.to_string());
            name = m.to_string();
        }
        if is_consteval { self.consteval_funcs.insert(name.clone()); }
        let prev_pk = core::mem::take(&mut self.cur_ptr_kinds);
        let prev_po = core::mem::take(&mut self.cur_ptr_order);
        let params = self.parse_params()?;
        if !self.cur_ptr_kinds.is_empty() { self.func_ptr_kinds.insert(name.clone(), self.cur_ptr_kinds.clone()); }
        if self.cur_ptr_order.iter().any(|k| *k > 0) { self.func_ptr_order.insert(name.clone(), self.cur_ptr_order.clone()); }
        self.cur_ptr_kinds = prev_pk;
        self.cur_ptr_order = prev_po;
        // Prototype declaration `int add(int a, int b);` — no body (the definition may follow or
        // live in another translation unit).
        if self.at_op(";") {
            self.i += 1;
            return Ok(Func { name, tparams: Vec::new(), params, ret, body: Vec::new(), is_static: false, is_export: false, defaults: Vec::new() });
        }
        self.eat_op("{")?;
        let prev_cf = core::mem::take(&mut self.cur_fields);
        if let Some(cls) = &out_of_line_cls {
            self.cur_fields = self.meta_classes.iter().find(|mc| &mc.base == cls)
                .map(|mc| mc.sd.fields.iter().map(|(n, _)| n.clone()).collect())
                .unwrap_or_default();
        }
        let body = self.parse_block_body()?;
        self.cur_fields = prev_cf;
        // Out-of-line member definitions are recorded on the class as its method body (merged
        // with any in-class declaration) so `b.get()` dispatches to it. The returned Func keeps
        // its `Class::method` name so the top-level loop routes it to `out_of_line_methods`
        // instead of emitting it as a free function.
        if out_of_line_cls.is_some() {
            // The top-level loop routes `Class::method` to `out_of_line_methods` (with the body).
            return Ok(Func { name: out_of_line_full, tparams: Vec::new(), params, ret, body, is_static: false, is_export: false, defaults: Vec::new() });
        }
        let f = Func { name, tparams: Vec::new(), params, ret, body, is_static: false, is_export: false, defaults: Vec::new() };
        self.const_funcs.insert(f.name.clone(), f.clone());
        Ok(f)
    }

    fn take_struct_pattern(&mut self, sd: &StructDecl) -> (String, Vec<Pat>) {
        let _ = sd;
        match self.last_pattern.take() {
            Some((b, p)) => (b, p),
            None => (String::new(), Vec::new()),
        }
    }

    fn eval_meta_const_expr(&mut self, toks: &[Tk], env: &MetaEnv) -> Option<i64> {
        self.eval_const_tokens(toks, env, 0)
    }

    /// Parse a template parameter list `<typename T, int N, bool B>` (the `<` is current).
    /// Returns the parameters (type/value kind) and leaves the cursor after `>`.
    fn parse_tparam_list(&mut self) -> Result<Vec<TParam>, String> {
        self.eat_op("<")?;
        let mut out: Vec<TParam> = Vec::new();
        while !self.at_op(">") && !matches!(self.peek(), Tk::Eof) {
            let mut pack = false;
            let mut concept: Option<String> = None;
            // Template-template parameter: `template<template<typename> class C, ...>`.
            if self.at_kw("template") {
                self.i += 1;
                if self.at_op("<") {
                    let mut d = 0i32;
                    while !matches!(self.peek(), Tk::Eof) {
                        if self.at_op("<") { d += 1; }
                        else if self.at_op(">") { d -= 1; if d == 0 { self.i += 1; break; } }
                        self.i += 1;
                    }
                }
                if self.at_kw("class") || self.at_kw("typename") { self.i += 1; }
                let name = self.ident()?;
                if self.at_op("=") { self.i += 1; while !self.at_op(",") && !self.at_op(">") && !matches!(self.peek(), Tk::Eof) { self.i += 1; } }
                out.push(TParam { name, kind: TPKind::Type, pack: false, concept: Some(String::from("__template_template")), default: None, dtype: None });
                if self.at_op(",") { self.i += 1; } else { break; }
                continue;
            }
            // Dependent value parameter `T V` where `T` is a previously listed type parameter.
            if let Tk::Id(cn) = self.peek().clone() {
                if out.iter().any(|tp: &TParam| tp.name == cn && tp.kind == TPKind::Type) && matches!(self.peek_n(1), Tk::Id(_)) && !matches!(self.peek_n(1), Tk::Id(w) if w == "..." || w == "typename" || w == "class") {
                    self.i += 1;
                    let name = self.ident()?;
                    let mut dep_pack = false;
                    if self.at_op("...") { self.i += 1; dep_pack = true; }
                    if self.at_op("=") { self.i += 1; while !self.at_op(",") && !self.at_op(">") && !matches!(self.peek(), Tk::Eof) { self.i += 1; } }
                    out.push(TParam { name, kind: TPKind::Int, pack: dep_pack, concept: None, default: None, dtype: Some(String::from("char")) });
                    if self.at_op(",") { self.i += 1; } else { break; }
                    continue;
                }
                // Dependent value pack `CharT... Cs` where `...` follows the type param name.
                if out.iter().any(|tp: &TParam| tp.name == cn && tp.kind == TPKind::Type) && matches!(self.peek_n(1), Tk::Op("...")) {
                    self.i += 2;
                    let name = self.ident()?;
                    if self.at_op("...") { self.i += 1; }
                    out.push(TParam { name, kind: TPKind::Int, pack: true, concept: None, default: None, dtype: Some(String::from("char")) });
                    if self.at_op(",") { self.i += 1; } else { break; }
                    continue;
                }
            }
            let kind = if self.at_kw("typename") || self.at_kw("class") {
                self.i += 1; TPKind::Type
            } else if self.at_kw("int") || self.at_kw("size_t") || self.at_kw("long") || self.at_kw("unsigned") || self.at_kw("char") || self.at_kw("short") {
                if self.at_kw("unsigned") { self.i += 1; if self.at_kw("char") || self.at_kw("int") { self.i += 1; } }
                else { self.i += 1; }
                TPKind::Int
            } else if self.at_kw("bool") { self.i += 1; TPKind::Bool }
            else if let Tk::Id(cn) = self.peek().clone() {
                // C++20 constrained template parameter: `template<Concept T>` or `template<Concept... Ts>`.
                self.i += 1;
                concept = Some(cn);
                if self.at_op("...") { self.i += 1; pack = true; }
                let name = self.ident()?;
                if self.at_op("...") { self.i += 1; pack = true; }
                let mut default = None;
                if self.at_op("=") {
                    self.i += 1;
                    let st = self.i;
                    let mut depth = 0i32;
                    while !matches!(self.peek(), Tk::Eof) {
                        if self.at_op("<") { depth += 1; }
                        else if self.at_op(">") { if depth == 0 { break; } depth -= 1; }
                        else if self.at_op(",") && depth == 0 { break; }
                        self.i += 1;
                    }
                    default = Some(self.t[st..self.i].to_vec());
                }
                out.push(TParam { name, kind: TPKind::Type, pack, concept, default, dtype: None });
                if self.at_op(",") { self.i += 1; } else { break; }
                continue;
            }
            else { return Err("cimo: bad template parameter".into()) };
            if self.at_op("...") { self.i += 1; pack = true; }
            let name = self.ident()?;
            if self.at_op("...") { self.i += 1; pack = true; }
            // Default argument `= void` / `= 0` — captured for meta template argument padding.
            let mut default = None;
            if self.at_op("=") {
                self.i += 1;
                let st = self.i;
                let mut depth = 0i32;
                while !matches!(self.peek(), Tk::Eof) {
                    if self.at_op("<") { depth += 1; }
                    else if self.at_op(">") { if depth == 0 { break; } depth -= 1; }
                    else if self.at_op(",") && depth == 0 { break; }
                    self.i += 1;
                }
                default = Some(self.t[st..self.i].to_vec());
            }
            out.push(TParam { name, kind, pack, concept, default, dtype: None });
            if self.at_op(",") { self.i += 1; } else { break; }
        }
        self.eat_op(">")?;
        Ok(out)
    }

    /// Parse a template argument list `<...>` whose arguments may be constant expressions or
    /// types (`int`, `T`, `T*`, `string`). Leaves the cursor after `>`.
    fn parse_template_args_exprs(&mut self) -> Result<Vec<Expr>, String> {
        self.eat_op("<")?;
        let mut args = Vec::new();
        while !self.at_op(">") && !matches!(self.peek(), Tk::Eof) {
            // Type arg with pointer/reference suffix: `int*`, `T*`, `string`.
            if let Tk::Id(t) = self.peek().clone() {
                if matches!(self.peek_n(1), Tk::Op("*") | Tk::Op("&")) && matches!(self.peek_n(2), Tk::Op(">") | Tk::Op(",")) {
                    self.i += 2;
                    args.push(Expr::Call(String::from("__ptr_type"), alloc::vec![Expr::Str(t)]));
                    if self.at_op(",") { self.i += 1; continue; } else { break; }
                }
            }
            let e = self.tmpl_arg_expr()?;
            args.push(e);
            if self.at_op(",") { self.i += 1; } else { break; }
        }
        self.eat_op(">")?;
        Ok(args)
    }

    /// Limited constant-expression parser for template arguments (no comparison `<`/`>` which
    /// would conflict with the closing angle bracket).
    fn tmpl_arg_expr(&mut self) -> Result<Expr, String> {
        let mut l = self.tmpl_arg_mul()?;
        loop {
            let op = if self.at_op("+") { BinOp::Add } else if self.at_op("-") { BinOp::Sub }
                else if self.at_op("==") { BinOp::Eq } else if self.at_op("!=") { BinOp::Ne }
                else if self.at_op("<=") { BinOp::Le } else if self.at_op(">=") { BinOp::Ge }
                else if self.at_op("&&") { BinOp::And } else if self.at_op("||") { BinOp::Or } else { break };
            self.i += 1;
            let r = self.tmpl_arg_mul()?;
            l = Expr::Bin(op, alloc::boxed::Box::new(l), alloc::boxed::Box::new(r));
        }
        // Comparisons inside template-argument parentheses (e.g. `conditional<(1 < 2), ...>`).
        if self.tmpl_arg_paren && (self.at_op("<") || self.at_op(">")) {
            let is_lt = self.at_op("<");
            // Only treat as comparison when a `)` closes before `>` would end a template list.
            let mut j = self.i + 1;
            let mut depth = 0i32;
            let mut safe = false;
            while j < self.t.len() {
                match &self.t[j] {
                    Tk::Op("(") | Tk::Op("[") => depth += 1,
                    Tk::Op(")") | Tk::Op("]") => { if depth == 0 { break; } depth -= 1; }
                    Tk::Op(">") if depth == 0 => { break; }
                    Tk::Op(",") | Tk::Op(";") if depth == 0 => { break; }
                    _ => {}
                }
                if depth == 0 && matches!(self.t.get(j), Some(Tk::Op(")"))) { safe = true; }
                j += 1;
            }
            // Scan again simpler: a matching ')' at depth 0 ends the compound expression.
            let mut d = 0i32;
            let mut k = self.i + 1;
            while k < self.t.len() {
                match &self.t[k] {
                    Tk::Op("(") | Tk::Op("[") => d += 1,
                    Tk::Op(")") | Tk::Op("]") => { if d == 0 { safe = true; break; } d -= 1; }
                    Tk::Op(">") if d == 0 => { break; }
                    Tk::Op(",") if d == 0 => { break; }
                    _ => {}
                }
                k += 1;
            }
            if safe {
                self.i += 1;
                let r = self.tmpl_arg_mul()?;
                let op = if is_lt { BinOp::Lt } else { BinOp::Gt };
                l = Expr::Bin(op, alloc::boxed::Box::new(l), alloc::boxed::Box::new(r));
            }
        }
        Ok(l)
    }
    fn tmpl_arg_mul(&mut self) -> Result<Expr, String> {
        let mut l = self.tmpl_arg_unary()?;
        loop {
            let op = if self.at_op("*") { BinOp::Mul } else if self.at_op("/") { BinOp::Div } else if self.at_op("%") { BinOp::Mod } else { break };
            self.i += 1;
            let r = self.tmpl_arg_unary()?;
            l = Expr::Bin(op, alloc::boxed::Box::new(l), alloc::boxed::Box::new(r));
        }
        Ok(l)
    }
    fn tmpl_arg_unary(&mut self) -> Result<Expr, String> {
        if self.at_kw("const") || self.at_kw("volatile") { self.i += 1; return self.tmpl_arg_unary(); }
        if self.at_op("-") { self.i += 1; return Ok(Expr::Neg(alloc::boxed::Box::new(self.tmpl_arg_unary()?))); }
        if self.at_op("!") { self.i += 1; return Ok(Expr::Not(alloc::boxed::Box::new(self.tmpl_arg_unary()?))); }
        if self.at_op("(") { self.i += 1; let prevp = core::mem::replace(&mut self.tmpl_arg_paren, true); let e = self.tmpl_arg_expr(); self.tmpl_arg_paren = prevp; let e = e?; self.eat_op(")")?; return Ok(e); }
        match self.bump() {
            Tk::Num(n) => Ok(Expr::Int(n)),
            Tk::Id(w) if w == "true" => Ok(Expr::Bool(true)),
            Tk::Id(w) if w == "false" => Ok(Expr::Bool(false)),
            Tk::Id(w) if w == "sizeof" => {
                self.eat_op("(")?;
                let start = self.i;
                let mut d = 0i32;
                while !matches!(self.peek(), Tk::Eof) {
                    if self.at_op("(") { d += 1; }
                    else if self.at_op(")") { if d == 0 { break; } d -= 1; }
                    self.i += 1;
                }
                let txt = tokens_text(&self.t[start..self.i]);
                self.eat_op(")")?;
                Ok(Expr::Call(String::from("__sizeof"), alloc::vec![Expr::Str(txt)]))
            }
            Tk::Id(w) => {
                // A function call `f(...)` as a template argument (`A<sq(4)>`): parse the
                // argument list and build the call expression for constant evaluation.
                if self.at_op("(") {
                    self.i += 1;
                    let mut args = Vec::new();
                    if !self.at_op(")") {
                        loop {
                            args.push(self.tmpl_arg_expr()?);
                            if self.at_op(",") { self.i += 1; } else { break; }
                        }
                    }
                    self.eat_op(")")?;
                    return Ok(Expr::Call(w, args));
                }
                // Nested template-id used as a type argument (e.g. `Box<int>`), kept as text.
                if self.at_op("<") {
                    let save = self.i;
                    if let Ok(nested) = self.parse_template_args_exprs() {
                        if self.at_op("::") {
                            self.i += 1;
                            let member = self.ident()?;
                            let cls = Expr::Call(String::from("__meta_class"), {
                                let mut v = alloc::vec![Expr::Str(w)];
                                v.extend(nested);
                                v
                            });
                            return Ok(Expr::Call(String::from("__meta_static"), alloc::vec![cls, Expr::Str(member)]));
                        }
                        self.i = save;
                    } else { self.i = save; }
                }
                Ok(Expr::Var(w))
            }
            _ => Err("cimo: bad template argument".into()),
        }
    }

    fn parse_template_func(&mut self) -> Result<Func, String> {
        self.parse_template_func_with(Vec::new(), false, false)
    }

    fn parse_meta_func_body(&mut self, params: Vec<TParam>, is_spec: bool, meta_base: bool) -> Result<Func, String> {
        let start = self.i;
        let (header, fname, spec_toks) = self.parse_meta_header(start)?;
        if !spec_toks.is_empty() || is_spec {
            // keep existing base params for specialization lookup
        }
        self.func_params.insert(fname.clone(), params.clone());
        self.cur_ptr_kinds.clear();
        self.eat_op("{")?;
        let prev_in = core::mem::replace(&mut self.in_template, true);
        let prev_params = core::mem::replace(&mut self.decl_params, params.clone());
        let body = self.parse_block_body()?;
        self.in_template = prev_in;
        self.decl_params = prev_params;
        let mut spec_args: Vec<String> = Vec::new();
        for piece in &spec_toks {
            spec_args.push(tokens_text(piece));
        }
        // placeholder param types (refined per instantiation from resolved type tokens)
        let params_ast: Vec<(String, Ty)> = header.params.iter().map(|(tt, n)| {
            let ty = ty_from_meta_type(&tokens_text(tt));
            (n.clone(), ty)
        }).collect();
        let ret_ty = ty_from_meta_type(&tokens_text(&header.ret));
        let pattern: Vec<Pat> = header.params.iter().enumerate().map(|(i, (tt, _))| {
            if header.param_packs.get(i).copied().unwrap_or(false) {
                if let Some(Tk::Id(w)) = tt.first() { return Pat::PackAny(w.clone()); }
            }
            if tt.len() >= 2 && matches!(tt.last(), Some(Tk::Op("*") | Tk::Op("&"))) {
                if let Some(Tk::Id(w)) = tt.first() {
                    if params.iter().any(|p| &p.name == w) { return Pat::PtrType(w.clone()); }
                }
            }
            parse_pat_tokens(tt, &params)
        }).collect();
        let _ = &pattern;
        if is_spec && meta_base {
            // Full specialization: pattern from the explicit `<...>` arguments.
            let pat: Vec<Pat> = spec_toks.iter().map(|piece| parse_pat_tokens(piece, &params)).collect();
            let f = Func { name: alloc::format!("{}__{}", fname, spec_args.join("_")), tparams: Vec::new(), params: params_ast, ret: ret_ty, body, is_static: false, is_export: false, defaults: Vec::new() };
            self.meta_func_specs.push((fname.clone(), pat, f.clone(), header));
            return Ok(f);
        }
        let mut header = header;
        let lead_req = core::mem::take(&mut self.pending_requires);
        if !lead_req.is_empty() { header.requires = lead_req; }
        let f = Func { name: fname.clone(), tparams: Vec::new(), params: params_ast, ret: ret_ty, body, is_static: false, is_export: false, defaults: Vec::new() };
        self.func_params.insert(fname.clone(), params.clone());
        self.meta_func_headers.insert(fname.clone(), header.clone());
        self.meta_funcs.push(MetaFunc { func: f.clone(), params, pattern, header });
        Ok(f)
    }

    /// Does the declaration header (before `{`) use compile-time-only constructs (`enable_if`,
    /// `::type`, `sizeof`, `decltype`, `typename ...::`)? Those route through the meta engine.
    fn header_uses_meta(&self) -> bool {
        let mut j = self.i;
        let mut depth = 0i32;
        while j < self.t.len() {
            match &self.t[j] {
                Tk::Op("{") if depth == 0 => break,
                Tk::Op(";") if depth == 0 => break,
                Tk::Op("(") | Tk::Op("[") => depth += 1,
                Tk::Op(")") | Tk::Op("]") => depth -= 1,
                Tk::Id(w) if matches!(w.as_str(), "enable_if" | "sizeof" | "decltype" | "integral_constant" | "true_type" | "false_type" | "conditional" | "is_same" | "requires") => return true,
                Tk::Op("::") => return true,
                _ => {}
            }
            j += 1;
        }
        false
    }

    /// Split tokens at top-level commas (angle/paren/bracket/brace aware).
    fn split_commas(toks: &[Tk]) -> Vec<Vec<Tk>> {
        let mut out: Vec<Vec<Tk>> = Vec::new();
        let mut cur: Vec<Tk> = Vec::new();
        let mut ang = 0i32; let mut par = 0i32; let mut br = 0i32; let mut cur_depth = 0i32;
        for tk in toks {
            match tk {
                Tk::Op("<") => ang += 1,
                Tk::Op(">") => { if ang > 0 { ang -= 1; } }
                Tk::Op("(") => par += 1,
                Tk::Op(")") => par -= 1,
                Tk::Op("[") => br += 1,
                Tk::Op("]") => br -= 1,
                Tk::Op("{") => cur_depth += 1,
                Tk::Op("}") => cur_depth -= 1,
                Tk::Op(",") if ang == 0 && par == 0 && br == 0 && cur_depth == 0 => {
                    out.push(core::mem::take(&mut cur));
                    continue;
                }
                _ => {}
            }
            cur.push(tk.clone());
        }
        if !cur.is_empty() { out.push(cur); }
        out
    }

    /// Parse a C++20 requires-clause (cursor at `requires`). Returns the constraint expression
    /// tokens: `C<T>`, `A<T> && B<T>`, `(A<T> || B<T>)`, `!C<T>`, or a requires-expression
    /// `requires(T a) { ... }`.
    fn parse_requires_clause(&mut self) -> Result<Vec<Tk>, String> {
        if !self.at_kw("requires") { return Err("cimo: expected requires".into()); }
        self.i += 1;
        let mut out: Vec<Tk> = Vec::new();
        // Constraint logical-or expression: operands joined by `&&` / `||`.
        loop {
            // unary `!`
            while self.at_op("!") { out.push(Tk::Op("!")); self.i += 1; }
            if self.at_kw("requires") && matches!(self.peek_n(1), Tk::Op("(")) {
                // requires-expression operand: `requires (params) { reqs; }`
                out.push(Tk::Id(String::from("requires"))); self.i += 1;
                self.collect_balanced(&mut out, "(", ")")?;
                if self.at_op("{") { self.collect_balanced(&mut out, "{", "}")?; }
            } else if self.at_op("(") {
                self.collect_balanced(&mut out, "(", ")")?;
            } else if matches!(self.peek(), Tk::Id(_)) {
                if let Tk::Id(w) = self.bump() { out.push(Tk::Id(w)); }
                if self.at_op("<") {
                    // template argument list of a concept-id (balanced angle brackets)
                    let mut d = 0i32;
                    loop {
                        match self.peek().clone() {
                            Tk::Op("<") => { d += 1; out.push(Tk::Op("<")); self.i += 1; }
                            Tk::Op(">") => { d -= 1; out.push(Tk::Op(">")); self.i += 1; if d == 0 { break; } }
                            Tk::Eof => break,
                            tk => { out.push(tk); self.i += 1; }
                        }
                    }
                }
            } else {
                break;
            }
            if self.at_op("&&") || self.at_op("||") {
                let op = if self.at_op("&&") { "&&" } else { "||" };
                out.push(Tk::Op(op)); self.i += 1;
                continue;
            }
            break;
        }
        if out.is_empty() { return Err("cimo: empty requires-clause".into()); }
        Ok(out)
    }

    /// Collect a balanced token group starting at `open` (inclusive) up to its matching `close`.
    fn collect_balanced(&mut self, out: &mut Vec<Tk>, open: &'static str, close: &'static str) -> Result<(), String> {
        if !self.at_op(open) { return Err("cimo: expected group".into()); }
        let mut d = 0i32;
        loop {
            match self.peek().clone() {
                Tk::Op(o) if o == open => { d += 1; out.push(Tk::Op(open)); self.i += 1; }
                Tk::Op(c) if c == close => { d -= 1; out.push(Tk::Op(close)); self.i += 1; if d == 0 { break; } }
                Tk::Eof => break,
                tk => { out.push(tk); self.i += 1; }
            }
        }
        Ok(())
    }

    /// Parse a (possibly SFINAE-heavy) template function header after `template<...>`.
    /// Returns header info + the function name + explicit specialization args.
    fn parse_meta_header(&mut self, from: usize) -> Result<(MetaHeader, String, Vec<Vec<Tk>>), String> {
        let t = self.t.clone();
        // find the body `{` at depth 0
        let mut hend = from;
        let mut depth_p = 0i32; let mut depth_a = 0i32; let mut depth_b = 0i32;
        while hend < t.len() {
            match &t[hend] {
                Tk::Op("{") if depth_p == 0 && depth_a == 0 && depth_b == 0 => break,
                Tk::Op(";") if depth_p == 0 && depth_a == 0 && depth_b == 0 => break,
                Tk::Op("(") => depth_p += 1,
                Tk::Op(")") => depth_p -= 1,
                Tk::Op("<") => depth_a += 1,
                Tk::Op(">") => { if depth_a > 0 { depth_a -= 1; } }
                Tk::Op("[") => depth_b += 1,
                Tk::Op("]") => depth_b -= 1,
                _ => {}
            }
            hend += 1;
        }
        if hend >= t.len() || !matches!(t[hend], Tk::Op("{")) { return Err("cimo: bad meta function header".into()); }
        // find the parameter list '(' at depth 0
        let mut lp = from;
        let mut p0 = 0i32; let mut a0 = 0i32; let mut b0 = 0i32;
        while lp < hend {
            match &t[lp] {
                Tk::Op("(") if p0 == 0 && a0 == 0 && b0 == 0 => break,
                Tk::Op("(") => p0 += 1,
                Tk::Op(")") => p0 -= 1,
                Tk::Op("<") => a0 += 1,
                Tk::Op(">") => { if a0 > 0 { a0 -= 1; } }
                Tk::Op("[") => b0 += 1,
                Tk::Op("]") => b0 -= 1,
                _ => {}
            }
            lp += 1;
        }
        if lp >= hend { return Err("cimo: bad meta function header (no parens)".into()); }
        let mut rp = lp + 1;
        let mut pd = 1i32;
        while rp < hend && pd > 0 {
            match &t[rp] {
                Tk::Op("(") => pd += 1,
                Tk::Op(")") => pd -= 1,
                _ => {}
            }
            if pd == 0 { break; }
            rp += 1;
        }
        if rp >= hend { return Err("cimo: bad meta function header (unclosed parens)".into()); }
        // function name: before `(`; skip explicit specialization `<...>` if present.
        let mut name_idx = lp;
        let mut spec_start: Option<usize> = None;
        if lp > from && matches!(t[lp - 1], Tk::Op(">")) {
            // find matching '<' backwards
            let mut d = 0i32;
            let mut k = lp - 1;
            loop {
                match &t[k] {
                    Tk::Op(">") => d += 1,
                    Tk::Op("<") => { d -= 1; if d == 0 { break; } }
                    _ => {}
                }
                if k == 0 { break; }
                k -= 1;
            }
            spec_start = Some(k);
            name_idx = k;
        }
        if name_idx == 0 { return Err("cimo: missing function name".into()); }
        // Operator function templates: `operator""_x()`, `operator+`, `operator==`, ...
        let mut name_start = name_idx - 1;
        let fname: String = if name_idx >= 3 && matches!(&t[name_idx - 2], Tk::Str(_))
            && matches!(&t[name_idx - 3], Tk::Id(w) if w == "operator")
        {
            let suf = match &t[name_idx - 1] { Tk::Id(w) => w.clone(), _ => return Err("cimo: bad function name".into()) };
            name_start = name_idx - 3;
            alloc::format!("operator\"\"{}{}", if suf.starts_with('_') { "" } else { "_" }, suf)
        } else if name_idx >= 2 && matches!(t[name_idx - 2], Tk::Op(_))
            && name_idx >= 3 && matches!(&t[name_idx - 3], Tk::Id(w) if w == "operator")
        {
            let sym = match &t[name_idx - 2] { Tk::Op(o) => (*o).to_string(), _ => unreachable!() };
            // multi-token operators (`<<`, `>>`, `==`, ...) were split for template parsing: if the
            // token before `operator` is also an operator, reconstruct the two-char symbol.
            name_start = name_idx - 3;
            let mut full = sym;
            if name_start >= 1 {
                if let Tk::Op(o1) = &t[name_start - 1] {
                    if matches!((*o1, full.as_str()), ("<", "<") | (">", ">") | ("=", "=") | ("!", "=") | ("<", "=") | (">", "=") | ("&", "&") | ("|", "|")) {
                        full = alloc::format!("{}{}", o1, full);
                        name_start -= 1;
                    }
                }
            }
            alloc::format!("operator{}", full)
        } else {
            match &t[name_idx - 1] { Tk::Id(w) => w.clone(), _ => return Err("cimo: bad function name".into()) }
        };
        let name_tok_idx = name_idx - 1;
        let spec_args: Vec<Vec<Tk>> = match spec_start {
            Some(k) => Self::split_commas(&t[k + 1..lp - 1]),
            None => Vec::new(),
        };
        // return type tokens: from `from` up to the operator keyword / function name,
        // stripping keywords and trailing `&`.
        let mut ret_toks: Vec<Tk> = Vec::new();
        let mut ret_ptr = false;
        let mut k = from;
        while k < name_start {
            match &t[k] {
                Tk::Id(w) if matches!(w.as_str(), "typename" | "const" | "constexpr" | "inline" | "static" | "class") => {}
                Tk::Op("&") => { ret_ptr = true; }
                Tk::Op("::") => { ret_toks.push(Tk::Op("::")); }
                other => ret_toks.push(other.clone()),
            }
            k += 1;
        }
        // trim leading "typename" etc already skipped; also handle `typename X<...>::type` (tokens kept).
        // params
        let pspan = &t[lp + 1..rp];
        let mut params: Vec<(Vec<Tk>, String)> = Vec::new();
        let mut packs: Vec<bool> = Vec::new();
        if !pspan.is_empty() {
            for piece in Self::split_commas(pspan) {
                if piece.is_empty() { continue; }
                // parameter name = last Id token
                let mut nm_idx = None;
                for (i, tk) in piece.iter().enumerate().rev() {
                    if matches!(tk, Tk::Id(_)) { nm_idx = Some(i); break; }
                }
                let ni = match nm_idx { Some(i) => i, None => return Err("cimo: bad meta param".into()) };
                let pname = match &piece[ni] { Tk::Id(w) => w.clone(), _ => unreachable!() };
                let mut ty_toks: Vec<Tk> = piece[..ni].to_vec();
                // strip leading `const`/`typename`/`class`
                while matches!(ty_toks.first(), Some(Tk::Id(w)) if matches!(w.as_str(), "const" | "typename" | "class" | "struct")) { ty_toks.remove(0); }
                // variadic function parameter pack `Ts... xs` / `int... xs`: trailing `...`.
                let mut is_pack = false;
                if matches!(ty_toks.last(), Some(Tk::Op("..."))) { ty_toks.pop(); is_pack = true; }
                if matches!(piece.get(ni + 1), Some(Tk::Op("..."))) { is_pack = true; }
                // trailing `&` is a reference; `*` is pointer (kept)
                while matches!(ty_toks.last(), Some(Tk::Op("&"))) { ty_toks.pop(); }
                // arrays `T x[]` -> drop
                if ty_toks.iter().any(|x| matches!(x, Tk::Op("["))) {
                    ty_toks.clear();
                }
                params.push((ty_toks, pname));
                packs.push(is_pack);
            }
        }
        // Trailing requires-clause after the parameter list: `f(T x) requires C<T> { ... }`.
        let mut trailing_requires: Vec<Tk> = Vec::new();
        if rp + 1 < hend && matches!(t.get(rp + 1), Some(Tk::Id(w)) if w == "requires") {
            trailing_requires = t[rp + 1..hend].to_vec();
        }
        self.i = hend;
        Ok((MetaHeader { ret: ret_toks, ret_ptr, params, param_packs: packs, requires: trailing_requires }, fname, spec_args))
    }

    /// Does the upcoming function declaration body use a concept-id (`C<...>`) or a requires
    /// clause? Such templates are instantiated by the meta engine so concept constraints see
    /// the bound template parameters.
    fn upcoming_body_uses_concept(&self) -> bool {
        if self.concepts.is_empty() { return false; }
        let mut j = self.i;
        let mut depth = 0i32;
        let mut seen_brace = false;
        while j < self.t.len() {
            match &self.t[j] {
                Tk::Op("{") => { depth += 1; seen_brace = true; }
                Tk::Op("}") => { depth -= 1; if seen_brace && depth == 0 { break; } }
                Tk::Op(";") if depth == 0 && !seen_brace => break,
                Tk::Id(w) if self.concepts.contains_key(w) && matches!(self.t.get(j + 1), Some(Tk::Op("<"))) => return true,
                Tk::Id(w) if w == "requires" => return true,
                _ => {}
            }
            j += 1;
        }
        false
    }

    /// Header check for type-only templates that use SFINAE constructs.
    fn count_partial_specs(&self) -> usize { self.meta_func_specs.len() }

    /// Name of the function declared after `template<...>` (peeks past the return type).
    fn peek_after_return_type_name(&self) -> Option<String> {
        let mut j = self.i;
        // skip constexpr/inline
        while matches!(self.t.get(j), Some(Tk::Id(w)) if w == "constexpr" || w == "inline") { j += 1; }
        if matches!(self.t.get(j), Some(Tk::Id(_))) {
            if matches!(self.t.get(j + 1), Some(Tk::Id(w)) if !is_builtin_kw(w) || w == "string" || w == "String") {
                return if let Tk::Id(n) = self.t.get(j + 1)? { Some(n.clone()) } else { None };
            }
            j += 1;
            if matches!(self.t.get(j), Some(Tk::Op("<"))) {
                let mut depth = 0i32;
                while j < self.t.len() {
                    match &self.t[j] { Tk::Op("<") => depth += 1, Tk::Op(">") => { depth -= 1; if depth == 0 { j += 1; break; } }, _ => {} }
                    j += 1;
                }
            }
            if matches!(self.t.get(j), Some(Tk::Op("*")) | Some(Tk::Op("&"))) { j += 1; }
            if let Some(Tk::Id(n)) = self.t.get(j) { return Some(n.clone()); }
        }
        None
    }

    /// Parse a function template body after `template <...>` with pre-parsed parameters.
    /// `is_spec` is true for `template<>` (explicit/full specialization).
    /// `is_meta` indicates the declaration has value template parameters (handled by the
    /// compile-time template engine instead of demos-core type monomorphization).
    fn parse_template_func_with(&mut self, params: Vec<TParam>, is_spec: bool, meta_base: bool) -> Result<Func, String> {
        let is_meta = meta_base && !is_spec;
        while self.at_kw("constexpr") || self.at_kw("inline") { self.i += 1; }
        let concept_body = self.upcoming_body_uses_concept();
        if meta_base || self.header_uses_meta() || concept_body {
            return self.parse_meta_func_body(params, is_spec, meta_base || concept_body);
        }
        let ret = self.ty()?;
        // Templated return type (`Box<T> operator+`, `Box<int> make()`): consume the template
        // argument list so the declared name follows.
        if self.at_op("<") {
            let mut d = 0i32;
            while !matches!(self.peek(), Tk::Eof) {
                if self.at_op("<") { d += 1; }
                else if self.at_op(">") { d -= 1; if d == 0 { self.i += 1; break; } }
                self.i += 1;
            }
        }
        let mut name = self.ident()?;
        // Overloaded / literal operator function templates: `template<typename T> T operator+(...)`,
        // `template<typename T> U operator""_x(...)`.
        if name == "operator" {
            name = self.parse_operator_suffix()?;
        }
        // Explicit specialization argument list after the name: `name<int>` (full) or
        // `name<T, int>` / `name<T*, int>` (partial).
        let mut spec_args: Vec<String> = Vec::new();
        if self.at_op("<") {
            self.i += 1;
            while !self.at_op(">") && !matches!(self.peek(), Tk::Eof) {
                let mut arg = if let Tk::Num(n) = self.peek().clone() { self.i += 1; alloc::format!("{}", n) } else {
                    let mut a = self.ident()?;
                    while self.at_op("*") || self.at_op("&") { let op = if self.at_op("*") { "*" } else { "&" }; self.i += 1; a.push_str(op); }
                    a
                };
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
        let params_ast = self.parse_params()?;
        // Template declaration without a body (`template<typename T> T id(T x);`): the
        // definition may follow later in the same source or another translation unit.
        if self.at_op(";") {
            self.i += 1;
            let f = Func { name, tparams: tparam_names(params.clone()), params: params_ast, ret, body: Vec::new(), is_static: false, is_export: false, defaults: Vec::new() };
            if !params.is_empty() {
                self.func_params.insert(f.name.clone(), params.clone());
                self.meta_func_headers.insert(f.name.clone(), MetaHeader { ret: Vec::new(), ret_ptr: false, params: Vec::new(), param_packs: Vec::new(), requires: Vec::new() });
            }
            return Ok(f);
        }
        self.eat_op("{")?;
        let prev_in = core::mem::replace(&mut self.in_template, is_meta);
        let prev_params = core::mem::replace(&mut self.decl_params, params.clone());
        let body = self.parse_block_body()?;
        self.in_template = prev_in;
        self.decl_params = prev_params;
        let tparam_names: Vec<String> = params.iter().map(|t| t.name.clone()).collect();
        if is_meta {
            self.func_params.insert(name.clone(), params.clone());
            let f = Func { name, tparams: Vec::new(), params: params_ast, ret, body, is_static: false, is_export: false, defaults: Vec::new() };
            self.meta_funcs.push(MetaFunc { func: f.clone(), params, pattern: Vec::new(), header: MetaHeader { ret: Vec::new(), ret_ptr: false, params: Vec::new(), param_packs: Vec::new(), requires: Vec::new() } });
            return Ok(f);
        }
        if meta_base && is_spec {
            // Full specialization of a value function template: record its pattern so the meta
            // engine can select it. The body is emitted only if instantiated.
            let pattern: Vec<Pat> = spec_args.iter().map(|a| {
                if let Ok(n) = a.parse::<i64>() { Pat::ExactVal(n) }
                else if matches!(a.as_str(), "int" | "long" | "i64") { Pat::ExactType(String::from("int")) }
                else if matches!(a.as_str(), "string" | "String" | "str") { Pat::ExactType(String::from("string")) }
                else if matches!(a.as_str(), "double" | "float" | "f64") { Pat::ExactType(String::from("double")) }
                else if matches!(a.as_str(), "bool") { Pat::ExactType(String::from("bool")) }
                else if a.ends_with('*') { Pat::ExactType(norm_meta_type(a)) }
                else { Pat::AnyType(String::new()) }
            }).collect();
            let f = Func { name: alloc::format!("{}__{}", name, spec_args.join("_")), tparams: Vec::new(), params: params_ast, ret, body, is_static: false, is_export: false, defaults: Vec::new() };
            self.meta_func_specs.push((name.clone(), pattern, f.clone(), MetaHeader { ret: alloc::vec![Tk::Id(String::from("int"))], ret_ptr: false, params: f.params.iter().map(|(n, _)| (alloc::vec![Tk::Id(String::from("int"))], n.clone())).collect(), param_packs: Vec::new(), requires: Vec::new() }));
            return Ok(f);
        }
        if is_spec && !spec_args.is_empty() {
            let name = alloc::format!("{}__{}", name, spec_args.join("_"));
            self.concrete_funcs.insert(name.clone());
            return Ok(Func { name, tparams: Vec::new(), params: params_ast, ret, body, is_static: false, is_export: false, defaults: Vec::new() });
        }

        if !spec_args.is_empty() && !is_spec {
            // Partial specialization: pattern = spec_args with template-parameter placeholders as
            // markers, concrete type arguments as literals. It is stored under the mangled
            // partial name `name__partial__<sig>`; demos-core picks the most specialized match.
            let mut pattern: Vec<String> = Vec::new();
            for a in &spec_args {
                let stem = a.trim_end_matches('*');
                let is_placeholder = tparam_names.iter().any(|tp| tp == stem);
                if is_placeholder && a.ends_with('*') {
                    pattern.push(String::from("*ptr"));
                } else if is_placeholder {
                    pattern.push(String::from("*"));
                } else {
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
            let mut f = Func { name: pname, tparams: tparam_names, params: params_ast, ret, body, is_static: false, is_export: false, defaults: Vec::new() };
            let _ = &mut f;
            return Ok(f);
        }
        Ok(Func { name, tparams: tparam_names, params: params_ast, ret, body, is_static: false, is_export: false, defaults: Vec::new() })
    }

    fn parse_params(&mut self) -> Result<Vec<(String, Ty)>, String> {
        self.eat_op("(")?;
        let mut ps = Vec::new();
        if self.at_op(")") { self.i += 1; return Ok(ps); }
        loop {
            // Annotation keywords in C++ parameter list (`const`, `struct`, `class`) are skipped.
            while self.at_kw("const") || self.at_kw("struct") || self.at_kw("class") { self.i += 1; }
            let t = self.ty()?;
            // Multi-word parameter types (`long long x`, `unsigned int x`).
            while matches!(self.peek(), Tk::Id(w) if matches!(w.as_str(), "long" | "int" | "double" | "char" | "short" | "unsigned" | "signed")) {
                self.i += 1;
            }
            // Templated parameter types (`Box<T> a`, `vector<int> v`): skip the type-argument list.
            if self.at_op("<") {
                let mut d = 0i32;
                while !matches!(self.peek(), Tk::Eof) {
                    if self.at_op("<") { d += 1; }
                    else if self.at_op(">") { d -= 1; if d == 0 { self.i += 1; break; } }
                    self.i += 1;
                }
            }
            // C array parameter suffix: `int xs[]` (also `int xs[N]`) — a list reference.
            let mut t = t;
            let mut is_arr = false;
            if self.at_op("[") {
                self.i += 1;
                while !self.at_op("]") && !matches!(self.peek(), Tk::Eof) { self.i += 1; }
                if self.at_op("]") { self.i += 1; }
                t = Ty::Unit;
                is_arr = true;
            }
            let mut ptr_kind = 0u8;
            while self.at_op("*") || self.at_op("&") { if self.at_op("*") { ptr_kind = 1; } else { ptr_kind = 2; } self.i += 1; }
            let n = self.ident()?;
            if ptr_kind > 0 || is_arr { self.cur_ptr_params.insert(n.clone()); }
            if ptr_kind > 0 { self.cur_ptr_kinds.insert(n.clone(), ptr_kind); }
            if ptr_kind == 1 { self.ptr_vars.insert(n.clone()); } else { self.ptr_vars.remove(&n); }
            self.cur_ptr_order.push(ptr_kind);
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
        let mut raw_args: Vec<String> = Vec::new();
        let mut is_specialization = false;
        if self.at_op("<") {
            self.i += 1;
            let mut raw_toks: Vec<Vec<Tk>> = Vec::new();
            while !self.at_op(">") && !matches!(self.peek(), Tk::Eof) {
                let start = self.i;
                let mut depth = 0i32;
                while !matches!(self.peek(), Tk::Eof) {
                    if self.at_op("<") { depth += 1; }
                    else if self.at_op(">") { if depth == 0 { break; } depth -= 1; }
                    else if self.at_op(",") && depth == 0 { break; }
                    self.i += 1;
                }
                let slice = &self.t[start..self.i];
                raw_args.push(tokens_text(slice));
                raw_toks.push(slice.to_vec());
                if self.at_op(",") { self.i += 1; } else { break; }
            }
            self.eat_op(">")?;
            // A generic declaration has exactly the template parameters as arguments
            // (`template<typename T> class Box` → `<T>`, `template<int N> struct Fact` → `<N>`).
            let is_generic = self.decl_params.len() == raw_args.len()
                && self.decl_params.iter().zip(raw_args.iter()).all(|(tp, a)| a == &tp.name);
            is_specialization = !is_generic;
            for a in &raw_args { tparams.push(a.clone()); }
            if is_specialization {
                // Existing type-only specialization naming for demos-core (Box<int> / Box<*ptr>).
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
                // Meta pattern (value args and placeholders)
                let pattern: Vec<Pat> = raw_toks.iter().map(|toks| parse_pat_tokens(toks, &self.decl_params)).collect();
                self.last_pattern = Some((base_name.clone(), pattern));
                if !self.in_template {
                    name = alloc::format!("{}<{}>", name, pats.join(","));
                }
            } else {
                if self.in_template || !self.decl_params.is_empty() {
                    let pat: Vec<Pat> = self.decl_params.iter().map(|tp| {
                        if tp.pack { Pat::PackAny(tp.name.clone()) } else { match tp.kind {
                            TPKind::Type => Pat::AnyType(tp.name.clone()),
                            TPKind::Int => Pat::AnyVal(tp.name.clone()),
                            TPKind::Bool => Pat::BoolVal(tp.name.clone()),
                        } }
                    }).collect();
                    self.last_pattern = Some((base_name.clone(), pat));
                } else {
                    self.last_pattern = None;
                }
            }
            tparams.clear(); // specialization: no template parameters remain
        } else if !self.decl_params.is_empty() {
            // Generic declaration without written arguments: `template<int N> struct Fact { ... }`
            // or variadic `template<typename... Ts> struct Tuple { ... }`.
            let pat: Vec<Pat> = self.decl_params.iter().map(|tp| {
                if tp.pack { Pat::PackAny(tp.name.clone()) } else { match tp.kind {
                    TPKind::Type => Pat::AnyType(tp.name.clone()),
                    TPKind::Int => Pat::AnyVal(tp.name.clone()),
                    TPKind::Bool => Pat::BoolVal(tp.name.clone()),
                } }
            }).collect();
            self.last_pattern = Some((base_name.clone(), pat));
        } else {
            self.last_pattern = None;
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
        let mut field_inits: Vec<(String, Expr)> = Vec::new();
        let mut field_type_names: Vec<(String, String)> = Vec::new();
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
                        let next_ok = matches!(self.t.get(j + 2), Some(Tk::Op(";")) | Some(Tk::Op("=")));
                        if let (Some(Tk::Id(fname)), true) = (self.t.get(j + 1), next_ok) {
                            // ensure the token before j was a type (Id) and j is not preceded by '.'
                            let prev_ok = j == 0 || !matches!(self.t.get(j - 1), Some(Tk::Op(".")) | Some(Tk::Op("(")));
                            // Make sure the type before j is not `return`/`const`/template-ish keywords
                            let type_ok = !matches!(self.t.get(j - 1), Some(Tk::Id(w)) if matches!(w.as_str(), "return" | "static" | "const" | "constexpr" | "using" | "typedef"));
                            if prev_ok && type_ok {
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
            // `static const int value = expr;` / `static constexpr ...` compile-time constant.
            if self.at_kw("static") || self.at_kw("constexpr") || self.at_kw("const") || self.at_kw("inline") {
                let save = self.i;
                while self.at_kw("static") || self.at_kw("constexpr") || self.at_kw("const") || self.at_kw("inline") || self.at_kw("public") || self.at_kw("private") || self.at_kw("protected") { self.i += 1; }
                if matches!(self.peek(), Tk::Id(_)) && matches!(self.peek_n(1), Tk::Id(_)) && matches!(self.peek_n(2), Tk::Op("=")) {
                    let _ty = self.ident()?;
                    let cname = self.ident()?;
                    self.eat_op("=")?;
                    let start = self.i;
                    let mut depth = 0i32;
                    while !matches!(self.peek(), Tk::Eof) {
                        if self.at_op("(") || self.at_op("{") || self.at_op("[") { depth += 1; }
                        else if self.at_op(")") || self.at_op("}") || self.at_op("]") { depth -= 1; }
                        else if self.at_op(";") && depth == 0 { break; }
                        self.i += 1;
                    }
                    let toks: Vec<Tk> = self.t[start..self.i].to_vec();
                    self.eat_op(";")?;
                    self.cur_consts.push((cname, toks));
                    continue;
                }
                if self.at_op(":") { self.i += 1; }
                else { self.i = save; }
            }
            if self.at_kw("static_assert") {
                self.i += 1;
                self.eat_op("(")?;
                let start = self.i;
                let mut depth = 0i32;
                while !matches!(self.peek(), Tk::Eof) {
                    if self.at_op("(") { depth += 1; }
                    else if self.at_op(")") { if depth == 0 { break; } depth -= 1; }
                    self.i += 1;
                }
                let toks = self.t[start..self.i].to_vec();
                self.eat_op(")")?;
                self.eat_op(";")?;
                self.cur_consts.push((String::from("__assert"), toks));
                continue;
            }
            // `using type = T;` / `typedef T type;` inside a class: captured as a type alias
            // (used by SFINAE traits such as `enable_if<...>::type`).
            if self.at_kw("using") {
                let save = self.i;
                self.i += 1;
                if let Ok(aname) = self.ident() {
                    if self.at_op("=") {
                        self.i += 1;
                        let start = self.i;
                        while !self.at_op(";") && !matches!(self.peek(), Tk::Eof) { self.i += 1; }
                        let toks = self.t[start..self.i].to_vec();
                        self.eat_op(";")?;
                        self.cur_aliases.push((aname, toks));
                        continue;
                    }
                }
                self.i = save;
                while !self.at_op(";") && !matches!(self.peek(), Tk::Eof) { self.i += 1; }
                if self.at_op(";") { self.i += 1; }
                continue;
            }
            if self.at_kw("typedef") {
                let save = self.i;
                self.i += 1;
                let start = self.i;
                while !self.at_op(";") && !matches!(self.peek(), Tk::Eof) { self.i += 1; }
                let toks = self.t[start..self.i].to_vec();
                self.eat_op(";")?;
                if toks.len() >= 2 {
                    if let Tk::Id(aname) = &toks[toks.len() - 1] {
                        if matches!(toks[toks.len() - 2], Tk::Id(_)) {
                            let rhs = toks[..toks.len() - 1].to_vec();
                            self.cur_aliases.push((aname.clone(), rhs));
                            continue;
                        }
                    }
                }
                let _ = save;
                continue;
            }
            // A member is a method if it looks like `Type name(` (has a following '(' after name)
            // else `Type name;`  (field). Access modifiers `public:`/`private:` are skipped.
            if self.at_kw("public") || self.at_kw("private") || self.at_kw("protected") || self.at_kw("virtual") || self.at_kw("override") || self.at_kw("static") || self.at_kw("inline") || self.at_kw("constexpr") {
                self.i += 1;
                if self.at_op(":") { self.i += 1; }
                continue;
            }
            if self.at_kw("virtual") || self.at_kw("override") || self.at_kw("inline") { self.i += 1; continue; }
            let save = self.i;
            // C++ constructor `P(int x) : x(x) {}` (name == class name, no return type).
            while self.at_kw("constexpr") || self.at_kw("inline") || self.at_kw("explicit") { self.i += 1; }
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
            // Dependent/template member type: `T x;`, `C<T> c;`, `typename C<T>::type v;`,
            // `std::vector<T> xs;`.
            while self.at_kw("typename") || self.at_kw("const") || self.at_kw("struct") || self.at_kw("class") { self.i += 1; }
            let dt_start = self.i;
            let mt = self.ty()?;
            if self.at_op("<") {
                let mut depth = 0i32;
                while !matches!(self.peek(), Tk::Eof) {
                    if self.at_op("<") { depth += 1; }
                    else if self.at_op(">") { depth -= 1; if depth == 0 { self.i += 1; break; } }
                    self.i += 1;
                }
            }
            while self.at_op("::") && matches!(self.peek_n(1), Tk::Id(_)) { self.i += 2; }
            // Pointer/reference member type suffix (`T* v;` / `T& v;`).
            while self.at_op("*") || self.at_op("&") { self.i += 1; }
            let declared_type = tokens_text(&self.t[dt_start..self.i]);
            let mut mname = self.ident()?;
            if mname == "operator" { mname = self.parse_operator_suffix()?; }
            if self.at_op("(") {
                let params = self.parse_params()?;
                while self.at_kw("override") || self.at_kw("virtual") || self.at_kw("const") || self.at_kw("final") || self.at_kw("noexcept") { self.i += 1; }
                let prev_loc = core::mem::replace(&mut self.cur_locals, params.iter().map(|(n, _)| n.clone()).collect());
                let body = if self.at_op("{") { self.i += 1; self.parse_block_body()? } else { self.eat_op(";")?; Vec::new() };
                self.cur_locals = prev_loc;
                methods.push(Func { name: mname, tparams: Vec::new(), params, ret: mt, body, is_static: false, is_export: false, defaults: Vec::new() });
            } else {
                let mut default_init: Option<Expr> = None;
                if self.at_op("=") {
                    self.i += 1;
                    default_init = Some(self.expr()?);
                }
                self.eat_op(";")?;
                if let Some(init) = default_init {
                    field_inits.push((mname.clone(), init));
                }
                field_type_names.push((mname.clone(), declared_type));
                fields.push((mname, mt));
                let _ = save;
            }
        }
        self.eat_op("}")?;
        if self.at_op(";") { self.i += 1; }
        self.cur_fields = prev_fields;
        if !field_inits.is_empty() {
            let body: Vec<Stmt> = field_inits.into_iter()
                .map(|(n, e)| Stmt::FieldAssign(Expr::Var(String::from("this")), n, e))
                .collect();
            methods.push(Func { name: String::from("__fieldinit"), tparams: Vec::new(), params: Vec::new(), ret: Ty::Unit, body, is_static: false, is_export: false, defaults: Vec::new() });
        }
        // de-duplicate fields (prescan may have added them before the real pass)
        let mut seen = alloc::collections::BTreeSet::new();
        fields.retain(|(n, _)| seen.insert(n.clone()));
        self.struct_field_types.insert(base_name.clone(), field_type_names);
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

    fn at_op_after_kw_brace(&self) -> bool {
        matches!(self.peek_n(1), Tk::Op("{"))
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
        // `delete p;` / `delete[] p;` — free a heap allocation (no-op in the managed model).
        if self.at_kw("delete") {
            self.i += 1;
            if self.at_op("[") { self.i += 1; self.eat_op("]")?; }
            let inner = self.unary()?;
            self.eat_op(";")?;
            return Ok(Stmt::ExprStmt(Expr::Call(String::from("__delete"), alloc::vec![inner])));
        }
        if self.at_op(";") { self.i += 1; return Ok(Stmt::ExprStmt(Expr::Int(0))); }
        // `decltype(expr) name = init;` -> resolves to the expression's static type; in the demo
        // value model this is just a type alias for the value, so parse as an inferred local.
        if self.at_kw("decltype") && matches!(self.peek_n(1), Tk::Op("(")) {
            self.i += 2;
            let _ = self.expr()?;
            self.eat_op(")")?;
            let name = self.ident()?;
            let e = if self.at_op("=") { self.i += 1; let e = self.expr()?; self.eat_op(";")?; e } else { self.eat_op(";")?; Expr::Int(0) };
            return Ok(Stmt::Let(name, None, e));
        }
        // File-scope type alias used as a local declaration head (`Ptr<int> p = ...;`,
        // `myint x = ...;`, `Conditional<...>::type x = ...;`).
        if matches!(self.peek(), Tk::Id(w) if !is_c_keyword(w)) {
            let head_alias = matches!(self.peek(), Tk::Id(w) if self.global_aliases.contains_key(w));
            let head_alias = head_alias || matches!(self.peek(), Tk::Id(w) if self.alias_templates.contains_key(w));
            if head_alias {
                let save_a = self.i;
                let _base = self.ident()?;
                if self.at_op("<") { let _ = self.parse_template_args_exprs(); }
                // skip a `::member` chain
                while self.at_op("::") && matches!(self.peek_n(1), Tk::Id(_)) { self.i += 2; }
                while self.at_op("*") || self.at_op("&") { self.i += 1; }
                if matches!(self.peek(), Tk::Id(_)) {
                    let name = self.ident()?;
                    let e = if self.at_op("=") { self.i += 1; let e = self.expr()?; self.eat_op(";")?; e } else { self.eat_op(";")?; Expr::Int(0) };
                    return Ok(Stmt::Let(name, None, e));
                }
                self.i = save_a;
            }
        }
        // `typename T::value_type y = 10;` (dependent member type inside a template body).
        if self.at_kw("typename") {
            self.i += 1;
            let _ = self.ident()?;
            if self.at_op("<") { let _ = self.parse_template_args_exprs(); }
            while self.at_op("::") && matches!(self.peek_n(1), Tk::Id(_)) { self.i += 2; }
            while self.at_op("*") || self.at_op("&") { self.i += 1; }
            if matches!(self.peek(), Tk::Id(_)) {
                let name = self.ident()?;
                let e = if self.at_op("=") { self.i += 1; let e = self.expr()?; self.eat_op(";")?; e } else { self.eat_op(";")?; Expr::Int(0) };
                return Ok(Stmt::Let(name, None, e));
            }
        }
        // Dependent member type `A::value_type y = 3;` / `A::T y;`.
        if matches!(self.peek(), Tk::Id(w) if !is_c_keyword(w)) && matches!(self.peek_n(1), Tk::Op("::")) {
            let save_d = self.i;
            let _ = self.ident()?;
            while self.at_op("::") && matches!(self.peek_n(1), Tk::Id(_)) { self.i += 2; }
            while self.at_op("*") || self.at_op("&") { self.i += 1; }
            if matches!(self.peek(), Tk::Id(_)) {
                let name = self.ident()?;
                if self.at_op("=") {
                    self.i += 1;
                    let e = self.expr()?;
                    self.eat_op(";")?;
                    return Ok(Stmt::Let(name, None, e));
                }
                if self.at_op(";") {
                    self.i += 1;
                    return Ok(Stmt::Let(name, None, Expr::Int(0)));
                }
            }
            self.i = save_d;
        }
        // Implicit class-template declaration with deduction guide: `Box b(5);` / `Box b;`.
        if matches!(self.peek(), Tk::Id(w) if !is_c_keyword(w))
            && matches!(self.peek_n(1), Tk::Id(_))
            && (matches!(self.peek_n(2), Tk::Op("(")) || matches!(self.peek_n(2), Tk::Op("=")) || matches!(self.peek_n(2), Tk::Op(";")))
            && self.guide_map.contains_key(&match self.peek() { Tk::Id(w) => w.clone(), _ => String::new() })
        {
            let base = self.ident()?;
            let nm = self.ident()?;
            let args = if self.at_op("(") {
                self.i += 1;
                let mut a = Vec::new();
                if !self.at_op(")") { loop { a.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } } }
                self.eat_op(")")?;
                a
            } else if self.at_op("=") {
                self.i += 1;
                alloc::vec![self.expr()?]
            } else { Vec::new() };
            self.eat_op(";")?;
            let (gp, rt_toks, tps) = self.guide_map.get(&base).cloned().unwrap();
            // Bind template params from the guide's parameter types (e.g. `Box(T) -> Box<T>`
            // with arg `5` binds T = int; `Box(int)` has no template params).
            let mut subst: alloc::collections::BTreeMap<String, String> = alloc::collections::BTreeMap::new();
            for (k, tp) in tps.iter().enumerate() {
                let pty = gp.get(k).map(|x| tokens_text(&tokenize_simple(x))).unwrap_or_default();
                let pty = pty.trim().to_string();
                if pty == tp.name {
                    let arg_ty = match args.get(k) {
                        Some(Expr::Int(_)) => String::from("int"),
                        Some(Expr::Float(_)) => String::from("double"),
                        Some(Expr::Str(_)) => String::from("string"),
                        Some(Expr::Bool(_)) => String::from("bool"),
                        _ => String::from("int"),
                    };
                    subst.insert(tp.name.clone(), arg_ty);
                } else if !pty.is_empty() {
                    subst.insert(tp.name.clone(), pty);
                }
            }
            let mut rt2: Vec<Tk> = Vec::new();
            for tk in &rt_toks {
                match tk {
                    Tk::Id(w) if subst.contains_key(w) => rt2.extend(tokenize_simple(&subst[w])),
                    _ => rt2.push(tk.clone()),
                }
            }
            // Rebuild `Box<...>` text from the substituted tokens.
            let ret_text = tokens_text(&rt2);
            let tname = if ret_text.starts_with(&base) { ret_text.replace(' ', "") } else { alloc::format!("{}<{}>", base, ret_text.replace(' ', "")) };
            if let Some(lt) = tname.find('<') {
                if tname.ends_with('>') {
                    self.deduced_vars.insert(nm.clone(), (tname[..lt].to_string(), tname[lt + 1..tname.len() - 1].to_string()));
                }
            }
            return Ok(Stmt::Let(nm, None, Expr::Call(alloc::format!("__new_{}", tname), args)));
        }
        // User-type pointer/reference declaration `A *p = new B();` / `A &r = x;`.
        if matches!(self.peek(), Tk::Id(w) if !is_c_keyword(w)) {
            let after_ptr = matches!(self.peek_n(1), Tk::Op("*") | Tk::Op("&"));
            let name_after = (after_ptr && matches!(self.peek_n(2), Tk::Id(_)))
                || (matches!(self.peek_n(1), Tk::Id(_)) && matches!(self.peek_n(2), Tk::Op("=") | Tk::Op(";")));
            if name_after {
                let ty = self.ident()?;
                let is_ptr = self.at_op("*");
                while self.at_op("*") || self.at_op("&") { self.i += 1; }
                let n = self.ident()?;
                if is_ptr { self.ptr_vars.insert(n.clone()); } else { self.ptr_vars.remove(&n); }
                let e = if self.at_op("=") { self.i += 1; self.expr()? }
                    else if is_ptr { Expr::Int(0) }
                    else { Expr::Call(alloc::format!("__new_{}", ty), Vec::new()) };
                self.eat_op(";")?;
                return Ok(Stmt::Let(n, None, e));
            }
        }
        if self.at_kw("int") || self.at_kw("let") || self.at_kw("const") || self.at_kw("auto")
            || self.at_kw("var") || self.at_kw("float") || self.at_kw("double") || self.at_kw("bool")
            || self.at_kw("String") || self.at_kw("string") || self.at_kw("char") || self.at_kw("void") {
            let kw = match self.peek() { Tk::Id(k) => k.clone(), _ => String::new() };
            self.i += 1;
            // Declarator kind: 1 = pointer (`int* p`), 2 = reference (`int& r`).
            let mut decl_kind = 0;
            while self.at_op("*") || self.at_op("&") {
                if self.at_op("*") { decl_kind = 1; } else { decl_kind = 2; }
                self.i += 1;
            }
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
                let nstart = self.i;
                while !self.at_op("]") && !matches!(self.peek(), Tk::Eof) { self.i += 1; }
                let n_toks: Vec<Tk> = self.t[nstart..self.i].to_vec();
                self.eat_op("]")?;
                let e = if self.at_op("=") {
                    self.i += 1;
                    let e = self.expr()?;
                    self.eat_op(";")?;
                    e
                } else {
                    self.eat_op(";")?;
                    let n_expr = if n_toks.is_empty() { Expr::Int(0) } else {
                        let mut ep = EP { t: n_toks.clone(), i: 0 };
                        match ep.expr() { Ok(x) if matches!(ep.peek(), Tk::Eof) => x, _ => Expr::Int(0) }
                    };
                    Expr::Call(String::from("__arr_new"), alloc::vec![n_expr])
                };
                if !n_toks.is_empty() { self.local_arr_lens.insert(name.clone(), n_toks); }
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
            let e = match (decl_kind, &e) {
                (1, _) => Expr::Call(String::from("__ptr_from"), alloc::vec![Expr::Str(kw.clone()), e]),
                (2, _) => Expr::Call(String::from("__ref_bind"), alloc::vec![Expr::Str(kw.clone()), e]),
                _ => e,
            };
            let dt = if decl_kind > 0 { None } else { dt };
            if decl_kind == 1 { self.ptr_vars.insert(name.clone()); } else { self.ptr_vars.remove(&name); }
            return Ok(Stmt::Let(name, dt, e));
        }
        // Value/class template declaration `Box<7> b(1);` / `Fact<5> f;` — compile-time
        // instantiation (value parameters are substituted into a concrete struct).
        if matches!(self.peek(), Tk::Id(w) if w != "std" && w != "vector") && matches!(self.peek_n(1), Tk::Op("<")) {
            let save0 = self.i;
            let base0 = self.ident()?;
            let is_meta_decl = self.class_params.get(&base0).map(|ps| ps.iter().any(|t| t.kind != TPKind::Type || t.concept.is_some())).unwrap_or(false)
                || self.meta_classes.iter().any(|mc| mc.base == base0 && mc.params.iter().any(|t| t.kind != TPKind::Type || t.concept.is_some()));
            // Dependent type `Trait<...>::type x = init;` (also for type-parameter meta classes such
            // as `conditional`/`remove_const`/`enable_if`).
            if self.meta_classes.iter().any(|mc| mc.base == base0) {
                if let Ok(targs) = self.parse_template_args_exprs() {
                    if self.at_op("::") && matches!(self.peek_n(1), Tk::Id(_)) {
                        self.i += 1;
                        let _member = self.ident()?;
                        while self.at_op("*") || self.at_op("&") { self.i += 1; }
                        if matches!(self.peek(), Tk::Id(_)) {
                            let vname = self.ident()?;
                            let e = if self.at_op("=") { self.i += 1; let e = self.expr()?; self.eat_op(";")?; e } else { self.eat_op(";")?; Expr::Int(0) };
                            // In the demo value model all scalars are i64 words, so the resolved type
                            // alias only matters for its static presence; bind the initializer.
                            return Ok(Stmt::Let(vname, None, e));
                        }
                    }
                }
                // Rewind to just after the base name so the meta-declaration branch below can
                // parse the same template-argument list.
                self.i = save0 + 1;
            }
            if is_meta_decl && !self.concrete_funcs.contains(&base0) {
                // Do not treat `Type<args>(...)` expression statements as declarations.
                if let Ok(targs) = self.parse_template_args_exprs() {
                    if matches!(self.peek(), Tk::Id(_)) && !matches!(self.peek_n(1), Tk::Op("<")) {
                        let vname = self.ident()?;
                        let mut ctor: Vec<Expr> = Vec::new();
                        if self.at_op("(") {
                            self.i += 1;
                            if !self.at_op(")") { loop { ctor.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } } }
                            self.eat_op(")")?;
                        }
                        self.eat_op(";")?;
                        let node = Expr::Call(String::from("__tmpl_new"), alloc::vec![
                            Expr::Str(base0), Expr::List(targs), Expr::List(ctor),
                        ]);
                        return Ok(Stmt::Let(vname, None, node));
                    }
                }
                self.i = save0;
            } else { self.i = save0; }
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
                if self.at_op("=") {
                    // Copy/direct initialization `Box<int> c = a + b;`: keep the initializer.
                    self.i += 1;
                    let e = self.expr()?;
                    self.eat_op(";")?;
                    return Ok(Stmt::Let(vname, None, e));
                }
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
                    let ty = tyname.clone();
                    self.i += 3;
                    if self.at_op("{") {
                        self.i += 1;
                        let mut args = Vec::new();
                        if !self.at_op("}") {
                            loop { args.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } }
                        }
                        self.eat_op("}")?;
                        self.eat_op(";")?;
                        return Ok(Stmt::Let(varname, None, Expr::Call(alloc::format!("__new_{}", ty), args)));
                    }
                    let e = self.expr()?;
                    self.eat_op(";")?;
                    return Ok(Stmt::Let(varname, None, e));
                }
                if matches!(self.peek_n(2), Tk::Op(";")) {
                    let ty = tyname.clone();
                    self.i += 3; // Type name ;
                    return Ok(Stmt::Let(varname, None, Expr::Call(alloc::format!("__new_{}", ty), Vec::new())));
                }
                // C++ brace-init `P p{3, 4};` -> `__new_P(3, 4)`.
                if matches!(self.peek_n(2), Tk::Op("{")) {
                    let ty = tyname.clone();
                    self.i += 3; // Type name {
                    let mut args = Vec::new();
                    if !self.at_op("}") {
                        loop { args.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } }
                    }
                    self.eat_op("}")?;
                    self.eat_op(";")?;
                    return Ok(Stmt::Let(varname, None, Expr::Call(alloc::format!("__new_{}", ty), args)));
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
        if self.at_kw("static_assert") {
            self.i += 1;
            self.eat_op("(")?;
            let cond = self.expr()?;
            let mut msg = Expr::Str(String::new());
            if self.at_op(",") { self.i += 1; msg = self.expr()?; }
            self.eat_op(")")?;
            self.eat_op(";")?;
            return Ok(Stmt::ExprStmt(Expr::Call(String::from("__static_assert"), alloc::vec![cond, msg])));
        }
        if self.at_kw("using") || self.at_kw("typedef") {
            while !self.at_op(";") && !matches!(self.peek(), Tk::Eof) { self.i += 1; }
            if self.at_op(";") { self.i += 1; }
            return Ok(Stmt::ExprStmt(Expr::Int(0)));
        }
        if self.at_kw("if") {
            self.i += 1;
            // C++23 `if consteval { A } else { B }` — no condition; in a constant context the
            // then-branch is taken. Treat the condition as `__if_consteval()`.
            if self.at_kw("consteval") && self.at_op_after_kw_brace() {
                self.i += 1;
                let then = self.parse_block_as_stmts()?;
                let els = if self.at_kw("else") { self.i += 1; self.parse_block_as_stmts()? } else { Vec::new() };
                return Ok(Stmt::If(Expr::Call(String::from("__if_consteval"), Vec::new()), then, els));
            }
            let is_ce = self.at_kw("constexpr") || self.at_kw("consteval");
            if is_ce { self.i += 1; }
            self.eat_op("(")?;
            let mut c = self.expr()?;
            if is_ce { c = Expr::Call(String::from("__if_constexpr"), alloc::vec![c]); }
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
                // The stream operand stops before the next `<<` (so `a << b << c` chains),
                // hence parse at additive precedence rather than full shift precedence.
                let x = self.add_only()?;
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
        // `q++;` / `q--;` / `++q;` / `q += k;` / `q -= k;` on a non-trivial lvalue expression
        // (notably pointer increments `q++`, `q = q + k` written as `q += k`).
        {
            let save_inc = self.i;
            if self.at_op("++") || self.at_op("--") {
                let op = if self.at_op("++") { BinOp::Add } else { BinOp::Sub };
                self.i += 1;
                if matches!(self.peek(), Tk::Id(_)) {
                    let name = self.ident()?;
                    self.eat_op(";")?;
                    let v = Expr::Var(name.clone());
                    return Ok(Stmt::Assign(name, Expr::Bin(op, Box::new(v), Box::new(Expr::Int(1)))));
                }
                self.i = save_inc;
            }
            if matches!(self.peek(), Tk::Id(_)) && matches!(self.peek_n(1), Tk::Op("++") | Tk::Op("--")) {
                let name = self.ident()?;
                let op = if self.at_op("++") { BinOp::Add } else { BinOp::Sub };
                self.i += 1;
                self.eat_op(";")?;
                let v = Expr::Var(name.clone());
                return Ok(Stmt::Assign(name, Expr::Bin(op, Box::new(v), Box::new(Expr::Int(1)))));
            }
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
                // `*p = rhs` — dereference assignment (rewritten to a boxed-local index write by
                // the pointer lowering pass).
                Expr::Call(n, mut a) if n == "__deref" && a.len() == 1 => {
                    Stmt::ExprStmt(Expr::Call(String::from("__deref_set"), alloc::vec![a.remove(0), rhs]))
                }
                // `p->f = rhs` — pointer member assignment.
                Expr::Call(n, mut a) if n == "__arrow" && a.len() == 2 => {
                    let mut v = alloc::vec![a.remove(0), a.remove(0), rhs];
                    v.truncate(3);
                    Stmt::ExprStmt(Expr::Call(String::from("__arrow_set"), v))
                }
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
        let mut l = self.shift_expr()?;
        loop {
            let op = if self.at_op("+") { BinOp::Add } else if self.at_op("-") { BinOp::Sub } else { break };
            self.i += 1;
            let r = self.shift_expr()?;
            l = Expr::Bin(op, alloc::boxed::Box::new(l), alloc::boxed::Box::new(r));
        }
        Ok(l)
    }
    /// `+`/`-` over multiplicative only (no `<<`/`>>`), used for `std::cout << a << b` operands.
    fn add_only(&mut self) -> Result<Expr, String> {
        let mut l = self.mul()?;
        loop {
            let op = if self.at_op("+") { BinOp::Add } else if self.at_op("-") { BinOp::Sub } else { break };
            self.i += 1;
            let r = self.mul()?;
            l = Expr::Bin(op, alloc::boxed::Box::new(l), alloc::boxed::Box::new(r));
        }
        Ok(l)
    }
    fn shift_expr(&mut self) -> Result<Expr, String> {
        let mut l = self.mul()?;
        loop {
            let op = if self.at_op("<<") { BinOp::Shl } else if self.at_op(">>") { BinOp::Shr } else { break };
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
        // C-style cast `(int)x` / `(double)x` / `(long)y` / `(unsigned long long)Cs` /
        // `(unsigned char)Cs` / `(size_t)Cs`: one or more type-specifier keywords followed by `)`.
        if self.at_op("(") {
            const TYPE_WORDS: &[&str] = &["int", "long", "short", "double", "float", "bool", "char", "signed", "unsigned", "size_t"];
            let mut j = 1usize;
            let mut last_word = String::new();
            while let Tk::Id(w) = self.peek_n(j).clone() {
                if !TYPE_WORDS.contains(&w.as_str()) { break; }
                last_word = w;
                j += 1;
            }
            if !last_word.is_empty() && matches!(self.peek_n(j), Tk::Op(")")) {
                let save = self.i;
                self.i += j + 1;
                if !matches!(self.peek(), Tk::Op(";") | Tk::Op(")") | Tk::Op(",") | Tk::Op("+") | Tk::Op("=") | Tk::Op("...")) {
                    if let Ok(inner) = self.unary() {
                        if last_word == "double" || last_word == "float" {
                            return Ok(Expr::Call(String::from("__i2f"), alloc::vec![inner]));
                        }
                        return Ok(Expr::Call(String::from("__cast_int"), alloc::vec![inner]));
                    }
                }
                self.i = save;
            }
        }
        if self.at_op("-") { self.i += 1; return Ok(Expr::Neg(alloc::boxed::Box::new(self.unary()?))); }
        if self.at_op("!") { self.i += 1; return Ok(Expr::Not(alloc::boxed::Box::new(self.unary()?))); }
        if self.at_op("*") { self.i += 1; let inner = self.unary()?; return Ok(Expr::Call(String::from("__deref"), alloc::vec![inner])); }
        if self.at_op("&") { self.i += 1; let inner = self.unary()?; return Ok(Expr::Call(String::from("__addr_of"), alloc::vec![inner])); } // address-of marker for template deduction
        self.postfix()
    }
    fn postfix(&mut self) -> Result<Expr, String> {
        let mut e = self.primary()?;
        loop {
            // Pack expansion `xs...` (in brace initializers / argument lists / fold operands).
            if self.at_op("...") {
                self.i += 1;
                e = Expr::Call(String::from("__pack_expand"), alloc::vec![e]);
                continue;
            }
            if self.at_op("->") {
                // Pointer member access `p->f` / `p->m(args)`.
                self.i += 1;
                let f = self.ident()?;
                if self.at_op("(") {
                    self.i += 1;
                    let mut args = alloc::vec![e.clone()];
                    if !self.at_op(")") {
                        loop { args.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } }
                    }
                    self.eat_op(")")?;
                    e = Expr::Call(f, args);
                } else {
                    e = Expr::Call(String::from("__arrow"), alloc::vec![e, Expr::Str(f)]);
                }
            } else if self.at_op(".") {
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
    /// Fold expression after `(`: `(pack op ...)`, `(pack op ... op init)`, `(init op ... op pack)`,
    /// `(... op pack)`. Returns `None` when no top-level `...` precedes the matching `)`.
    fn try_parse_fold(&mut self) -> Result<Option<Expr>, String> {
        let start = self.i;
        let mut depth = 1i32;
        let mut dot: Option<usize> = None;
        let mut close: Option<usize> = None;
        let mut j = start;
        while j < self.t.len() {
            match &self.t[j] {
                Tk::Op("(") | Tk::Op("[") | Tk::Op("{") => depth += 1,
                Tk::Op(")") | Tk::Op("]") | Tk::Op("}") => { depth -= 1; if depth == 0 { close = Some(j); break; } }
                Tk::Op("...") if depth == 1 && dot.is_none() => { dot = Some(j); }
                _ => {}
            }
            j += 1;
        }
        let (Some(dot), Some(close)) = (dot, close) else { return Ok(None); };
        let left: Vec<Tk> = self.t[start..dot].to_vec();
        let right: Vec<Tk> = self.t[dot + 1..close].to_vec();
        let op_tok = |tk: &Tk| -> Option<BinOp> {
            match tk {
                Tk::Op("+") => Some(BinOp::Add), Tk::Op("*") => Some(BinOp::Mul),
                Tk::Op("&&") => Some(BinOp::And), Tk::Op("||") => Some(BinOp::Or),
                _ => None,
            }
        };
        let op_name = |tk: &Tk| -> Option<String> {
            match tk { Tk::Op(o) => Some(String::from(*o)), _ => None }
        };
        // Parse a token slice as an expression with a sub-parser.
        let parse_slice = |toks: &[Tk]| -> Result<Expr, String> {
            if toks.is_empty() { return Err("cimo: empty fold operand".into()); }
            let mut sub = P { t: toks.to_vec(), i: 0, cur_fields: Vec::new(), cur_locals: Vec::new(), enums: Vec::new(),
                class_params: alloc::collections::BTreeMap::new(), func_params: alloc::collections::BTreeMap::new(),
                meta_classes: Vec::new(), const_heap_pool: core::cell::RefCell::new(alloc::collections::BTreeMap::new()), arr_writeback: Vec::new(), proto_funcs: alloc::collections::BTreeMap::new(), out_of_line_methods: Vec::new(), meta_funcs: Vec::new(), meta_func_specs: Vec::new(), meta_consts: alloc::collections::BTreeMap::new(),
                meta_cache: alloc::collections::BTreeMap::new(), generated_structs: Vec::new(), generated_funcs: Vec::new(),
                concrete_funcs: alloc::collections::BTreeSet::new(), decl_params: Vec::new(), cur_consts: Vec::new(),
                last_was_meta: false, in_template: false, inst_depth: 0, last_pattern: None, known_templates: Vec::new(), last_func_spec: None,
                generated_consts: alloc::collections::BTreeMap::new(), generated_aliases: alloc::collections::BTreeMap::new(),
                meta_env_cache: alloc::collections::BTreeMap::new(), instantiating: alloc::collections::BTreeSet::new(),
                const_funcs: alloc::collections::BTreeMap::new(), const_struct_defs: alloc::collections::BTreeMap::new(), const_arena: core::cell::RefCell::new(None), cur_aliases: Vec::new(), meta_type_args: alloc::collections::BTreeMap::new(),
                meta_func_headers: alloc::collections::BTreeMap::new(), last_error: None, local_var_types: BTreeMap::new(),
                concepts: alloc::collections::BTreeMap::new(), pending_requires: Vec::new(), type_only_templates: alloc::collections::BTreeSet::new(), global_aliases: alloc::collections::BTreeMap::new(), alias_templates: alloc::collections::BTreeMap::new(), tmpl_arg_paren: false, deduction_guides: Vec::new(), guide_map: alloc::collections::BTreeMap::new(), struct_field_types: alloc::collections::BTreeMap::new(), inst_field_classes: alloc::collections::BTreeMap::new(), cur_struct_fields: alloc::collections::BTreeSet::new(), cur_struct_locals: alloc::collections::BTreeSet::new(), consteval_funcs: alloc::collections::BTreeSet::new(), cur_consteval: false, deduced_vars: alloc::collections::BTreeMap::new(), cur_ptr_params: alloc::collections::BTreeSet::new(), local_arr_lens: alloc::collections::BTreeMap::new(), ptr_vars: alloc::collections::BTreeSet::new(), ptr_alias: alloc::collections::BTreeMap::new(), cur_ptr_kinds: alloc::collections::BTreeMap::new(), cur_ptr_order: Vec::new(), boxed_vars: alloc::collections::BTreeSet::new(), func_ptr_kinds: alloc::collections::BTreeMap::new(), func_ptr_order: alloc::collections::BTreeMap::new() };
            sub.expr()
        };
        self.i = close + 1;
        // Binary left fold `(init op ... op pack)`: an operator appears after `...` and the
        // left side also ends with the same operator.
        if !left.is_empty() && !right.is_empty() && op_tok(&right[0]).is_some() && op_tok(left.last().unwrap()).is_some() && right.len() > 1 {
            let op = op_name(&right[0]).unwrap();
            let init = parse_slice(&left[..left.len() - 1])?;
            let pack = parse_slice(&right[1..])?;
            return Ok(Some(Expr::Call(String::from("__fold_pack"), alloc::vec![Expr::Str(op), pack, init, Expr::Bool(true)])));
        }
        // Unary right fold `(expr op ...)`.
        if let Some(last) = left.last() {
            if op_tok(last).is_some() {
                let op = op_name(last).unwrap();
                let lhs = parse_slice(&left[..left.len() - 1])?;
                if right.is_empty() {
                    return Ok(Some(Expr::Call(String::from("__fold_pack"), alloc::vec![Expr::Str(op), lhs, Expr::Int(0), Expr::Bool(false)])));
                }
                if op_tok(&right[0]).is_some() {
                    let init = parse_slice(&right[1..])?;
                    return Ok(Some(Expr::Call(String::from("__fold_pack"), alloc::vec![Expr::Str(op), lhs, init, Expr::Bool(true)])));
                }
            }
        }
        // Unary left fold `(... op expr)`.
        if left.is_empty() {
            if let Some(first) = right.first() {
                if let Some(op) = op_name(first) {
                    let rhs = parse_slice(&right[1..])?;
                    return Ok(Some(Expr::Call(String::from("__fold_pack_left"), alloc::vec![Expr::Str(op), rhs])));
                }
            }
        }
        Err("cimo: unsupported fold expression".into())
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
            Tk::Id(w) if w == "sizeof" => {
                // `sizeof...(pack)`: number of elements in a template/parameter pack.
                if self.at_op("...") {
                    self.i += 1;
                    self.eat_op("(")?;
                    let name = self.ident()?;
                    self.eat_op(")")?;
                    return Ok(Expr::Call(String::from("__sizeof_pack"), alloc::vec![Expr::Str(name)]));
                }
                // `sizeof(type-or-expr)`: compile-time size in bytes (resolved during template
                // instantiation when the argument is a template parameter).
                if self.at_op("(") {
                    self.i += 1;
                    let start = self.i;
                    let mut depth = 0i32;
                    while !matches!(self.peek(), Tk::Eof) {
                        if self.at_op("(") { depth += 1; }
                        else if self.at_op(")") { if depth == 0 { break; } depth -= 1; }
                        self.i += 1;
                    }
                    let txt = tokens_text(&self.t[start..self.i]);
                    self.eat_op(")")?;
                    // Local array declared with a size expression: fold now.
                    if let Some(nt) = self.local_arr_lens.get(txt.trim()).cloned() {
                        if !nt.is_empty() && self.decl_params.is_empty() {
                            let mut ep = EP { t: nt, i: 0 };
                            if let Ok(ne) = ep.expr() {
                                if matches!(ep.peek(), Tk::Eof) {
                                    if let Some(n) = self.eval_const_ast(&ne, &MetaEnv::new(), 0) {
                                        return Ok(Expr::Int(n * 4));
                                    }
                                }
                            }
                        }
                    }
                    return Ok(Expr::Call(String::from("__sizeof"), alloc::vec![Expr::Str(txt)]));
                }
                let _ = w;
                return Err("cimo: expected sizeof(".into());
            }
            Tk::Id(w) if w == "delete" => {
                if self.at_op("[") { self.i += 1; self.eat_op("]")?; }
                let inner = self.unary()?;
                return Ok(Expr::Call(String::from("__delete"), alloc::vec![inner]));
            }
            Tk::Id(w) if w == "new" => {
                // `new Type` / `new Type(args)` -> a record of that type. Template class
                // `new Box<int>(args)` keeps its type arguments so monomorphization can pick the
                // right specialization.
                let mut tyname = self.ident()?;
                // `new int(7)` / `new int` / `new int[n]` — scalar allocation / zeroed array.
                if matches!(tyname.as_str(), "int" | "long" | "double" | "float" | "bool" | "char") {
                    if self.at_op("[") {
                        self.i += 1;
                        let n = self.expr()?;
                        self.eat_op("]")?;
                        return Ok(Expr::Call(String::from("__arr_new"), alloc::vec![n]));
                    }
                    let mut init = Expr::Int(0);
                    if self.at_op("(") {
                        self.i += 1;
                        if !self.at_op(")") { init = self.expr()?; }
                        self.eat_op(")")?;
                    }
                    return Ok(Expr::Call(String::from("__ptr_new"), alloc::vec![init]));
                }
                // Value class-template construction `new Box<7>(...)`.
                if self.at_op("<") && (self.class_params.get(&tyname).map(|ps| ps.iter().any(|t| t.kind != TPKind::Type)).unwrap_or(false)
                    || self.meta_classes.iter().any(|mc| mc.base == tyname && mc.params.iter().any(|t| t.kind != TPKind::Type))) {
                    let targs = self.parse_template_args_exprs()?;
                    let mut args = Vec::new();
                    if self.at_op("(") {
                        self.i += 1;
                        if !self.at_op(")") { loop { args.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } } }
                        self.eat_op(")")?;
                    }
                    return Ok(Expr::Call(String::from("__tmpl_new"), alloc::vec![Expr::Str(tyname), Expr::List(targs), Expr::List(args)]));
                }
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
                // `new T[n]`: heap array of structs (constexpr evaluator models the elements).
                if self.at_op("[") {
                    self.i += 1;
                    let n = self.expr()?;
                    self.eat_op("]")?;
                    if tyname.starts_with("__") || tyname.contains('<') {
                        return Ok(Expr::Call(String::from("__arr_new"), alloc::vec![n]));
                    }
                    return Ok(Expr::Call(alloc::format!("__heap_arr_new_{}", tyname), alloc::vec![n]));
                }
                let mut args = Vec::new();
                if self.at_op("(") {
                    self.i += 1;
                    if !self.at_op(")") { loop { args.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } } }
                    self.eat_op(")")?;
                } else if self.at_op("{") {
                    // C++11 brace initialization `new T{args...}`: positional constructor args.
                    self.i += 1;
                    if !self.at_op("}") { loop { args.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } } }
                    self.eat_op("}")?;
                }
                // `new T(...)` allocates a heap object; keep the explicit allocation marker so
                // the constexpr evaluator can model heap objects (`__heap_new_T(args)`).
                if tyname.starts_with("__") || tyname.contains('<') {
                    Ok(Expr::Call(alloc::format!("__new_{}", tyname), args))
                } else {
                    Ok(Expr::Call(alloc::format!("__heap_new_{}", tyname), args))
                }
            }
            Tk::Id(name) if name == "operator" => {
                // Direct call to an overloaded operator function: `operator+(a, b)`.
                let fname = self.parse_operator_suffix()?;
                self.eat_op("(")?;
                let mut args = Vec::new();
                if !self.at_op(")") {
                    loop { args.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } }
                }
                self.eat_op(")")?;
                return Ok(Expr::Call(fname, args));
            }
            Tk::Id(name) if name.starts_with("__udl_") => {
                // `5_k` -> call the user-defined literal `operator""_k(5)`. The suffix token is
                // followed by `( <num> )` from the tokenizer.
                let suffix = name.strip_prefix("__udl_").unwrap_or("").to_string();
                self.eat_op("(")?;
                let arg = self.expr()?;
                self.eat_op(")")?;
                return Ok(Expr::Call(alloc::format!("operator\"\"{}", suffix), alloc::vec![arg]));
            }
            Tk::Id(name) if name.starts_with("__udls_") => {
                // C++ user-defined string literal `"hello"_len` -> `operator""_len("hello", 5)`
                // (literal operator taking `(const char*, size_t)`).
                let suffix = name.strip_prefix("__udls_").unwrap_or("").to_string();
                self.eat_op("(")?;
                let arg = self.expr()?;
                self.eat_op(")")?;
                let len = if let Expr::Str(st) = &arg { st.len() as i64 } else { 0 };
                return Ok(Expr::Call(alloc::format!("operator\"\"{}", suffix), alloc::vec![arg, Expr::Int(len)]));
            }
            Tk::Id(name) => {
                // Value class-template static member `Fact<5>::value` / `Box<7>::size`.
                if self.at_op("<") {
                    let is_meta_cls = self.class_params.get(&name).map(|ps| ps.iter().any(|t| t.kind != TPKind::Type)).unwrap_or(false)
                        || self.meta_classes.iter().any(|mc| mc.base == name);
                    if is_meta_cls {
                        let targs = self.parse_template_args_exprs()?;
                        if self.at_op("::") {
                            self.i += 1;
                            let member = self.ident()?;
                            let cls = Expr::Call(String::from("__tmpl_type"), {
                                let mut v = alloc::vec![Expr::Str(name)];
                                v.extend(targs);
                                v
                            });
                            return Ok(Expr::Call(String::from("__tmpl_static"), alloc::vec![cls, Expr::Str(member)]));
                        }
                        return Ok(Expr::Call(String::from("__tmpl_type"), {
                            let mut v = alloc::vec![Expr::Str(name)];
                            v.extend(targs);
                            v
                        }));
                    }
                }
                // `M::value` where M is a compile-time constant holder / meta class template.
                if self.at_op("::") && matches!(self.peek_n(1), Tk::Id(_)) {
                    let member = if let Tk::Id(m) = self.peek_n(1).clone() { m } else { String::new() };
                    // Alias of a meta class (`typedef integral_constant<int, 3> three; three::value`).
                    if let Some(atoks) = self.global_aliases.get(&name).cloned() {
                        if let Some(lt) = atoks.iter().position(|tk| matches!(tk, Tk::Op("<"))) {
                            let base = tokens_text(&atoks[..lt]);
                            let pieces = Self::split_commas(&atoks[lt + 1..atoks.len().saturating_sub(1)]);
                            self.i += 2;
                            let mut env0 = MetaEnv::new();
                            let mut targs = Vec::new();
                            let mut ok = true;
                            for p in &pieces {
                                match self.eval_targ_piece(p, &env0, 0) { Some(v) => targs.push(v), None => { ok = false; break; } }
                            }
                            if ok {
                                if let Some(v) = self.eval_class_const(&base, &targs, &member, 0) {
                                    return Ok(Expr::Int(v));
                                }
                                // Fall back to __tmpl_static for non-const aliases
                                let mut v = alloc::vec![Expr::Str(base)];
                                for t in &targs {
                                    v.push(Expr::Str(t.key()));
                                }
                                let cls = Expr::Call(String::from("__tmpl_type"), v);
                                return Ok(Expr::Call(String::from("__tmpl_static"), alloc::vec![cls, Expr::Str(member)]));
                            }
                            self.i -= 2;
                        }
                    }
                    let is_meta_holder = self.meta_classes.iter().any(|mc| mc.base == name && !mc.consts.is_empty()) || self.meta_consts.contains_key(&name);
                    if is_meta_holder {
                        self.i += 2;
                        let cls = Expr::Call(String::from("__tmpl_type"), alloc::vec![Expr::Str(name)]);
                        return Ok(Expr::Call(String::from("__tmpl_static"), alloc::vec![cls, Expr::Str(member)]));
                    }
                }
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
                    let is_meta = self.func_params.get(&name).map(|ps| ps.iter().any(|t| t.kind != TPKind::Type)).unwrap_or(false)
                        || self.meta_funcs.iter().any(|mf| mf.func.name == name && mf.params.iter().any(|t| t.kind != TPKind::Type));
                    if is_meta {
                        let targs = self.parse_template_args_exprs()?;
                        if self.at_op("::") {
                            self.i += 1;
                            let member = self.ident()?;
                            let cls = Expr::Call(String::from("__tmpl_type"), {
                                let mut v = alloc::vec![Expr::Str(name)];
                                v.extend(targs);
                                v
                            });
                            return Ok(Expr::Call(String::from("__tmpl_static"), alloc::vec![cls, Expr::Str(member)]));
                        }
                        if self.at_op("(") {
                            self.i += 1;
                            let mut cargs = Vec::new();
                            if !self.at_op(")") { loop { cargs.push(self.expr()?); if self.at_op(",") { self.i += 1; } else { break; } } }
                            self.eat_op(")")?;
                            return Ok(Expr::Call(String::from("__tmpl_call"), alloc::vec![Expr::Str(name), Expr::List(targs), Expr::List(cargs)]));
                        }
                        return Ok(Expr::Call(String::from("__tmpl_type"), {
                            let mut v = alloc::vec![Expr::Str(name)];
                            v.extend(targs);
                            v
                        }));
                    }
                    // template call `f<T>(...)`: consume `<...>` into the name `f<T>`.
                    let save = self.i;
                    self.i += 1;
                    let mut args = Vec::new();
                    let mut ok = true;
                    while !self.at_op(">") {
                        match self.bump() {
                            Tk::Id(t) => { let mut t = t; if self.at_op("*") || self.at_op("&") { self.i += 1; t.push('*'); } args.push(t) }
                            Tk::Num(n) => args.push(alloc::format!("{}", n)),
                            Tk::Op("-") => { if let Tk::Num(n) = self.bump() { args.push(alloc::format!("-{}", n)); } else { ok = false; break; } }
                            _ => { ok = false; break; }
                        }
                        if self.at_op(",") { self.i += 1; } else { break; }
                    }
                    if ok && self.at_op(">") {
                        self.i += 1;
                        if self.at_op("::") && matches!(self.peek_n(1), Tk::Id(_)) {
                            self.i += 1;
                            let member = self.ident()?;
                            let cls = Expr::Call(String::from("__tmpl_type"), {
                                let mut v = alloc::vec![Expr::Str(name)];
                                for a in args { v.push(Expr::Str(a)); }
                                v
                            });
                            return Ok(Expr::Call(String::from("__tmpl_static"), alloc::vec![cls, Expr::Str(member)]));
                        }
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
            Tk::Op("(") => {
                // Fold expression `(xs + ...)`, `(xs * ... + init)`, `(... + xs)`: the current
                // token is just after `(`. Detect a top-level `...` before the matching `)`.
                if let Some(f) = self.try_parse_fold()? { return Ok(f); }
                let e = self.expr()?;
                self.eat_op(")")?;
                Ok(e)
            }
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
    // ================================================================================
    // Compile-time template metaprogramming engine (cimo)
    // ================================================================================
    // Handles value template parameters, recursive class/function template instantiation,
    // `static const` class members, `if constexpr`, `sizeof`, `static_assert`, constexpr
    // functions and SFINAE (`enable_if<...>::type` in return types). Instances are lowered to
    // ordinary functions/structs in the shared target-agnostic AST before demos-core emit.

    fn sanitize_ident(s: &str) -> String {
        let mut out = String::new();
        for c in s.chars() {
            if c.is_ascii_alphanumeric() || c == '_' { out.push(c); }
            else if c == '*' { out.push_str("ptr"); }
            else if c == ' ' { }
            else { out.push('_'); }
        }
        if out.is_empty() { out.push('x'); }
        out
    }

    fn targs_key(targs: &[TArg]) -> String {
        targs.iter().map(|a| Self::sanitize_ident(&a.key())).collect::<Vec<_>>().join("_")
    }

    fn meta_mangle(base: &str, targs: &[TArg]) -> String {
        if targs.is_empty() { return base.to_string(); }
        alloc::format!("{}__{}", base.trim_start_matches("std::"), Self::targs_key(targs))
    }

    fn meta_class_mangle(base: &str, targs: &[TArg]) -> String {
        if targs.is_empty() { return Self::sanitize_ident(base); }
        alloc::format!("{}__{}", Self::sanitize_ident(base), Self::targs_key(targs))
    }

    /// Select the most specific matching meta class for `base<targs>` and build its env.
    fn select_meta_class(&self, base: &str, args: &[TArg]) -> Option<(usize, MetaEnv)> {
        let bshort = base.rsplit("::").next().unwrap_or(base);
        let mut best: Option<(usize, usize, MetaEnv)> = None; // (score, idx, env)
        for idx in 0..self.meta_classes.len() {
            let mc = self.meta_classes[idx].clone();
            if mc.base != base && mc.base != bshort { continue; }
            let has_pack = mc.pattern.iter().any(|p| matches!(p, Pat::PackAny(_)));
            // Pad missing trailing template arguments from parameter defaults (`typename T = void`).
            let mut padded: Vec<TArg> = args.to_vec();
            if !has_pack && mc.pattern.len() > padded.len() {
                let mut okpad = true;
                for k in padded.len()..mc.pattern.len() {
                    let dflt = mc.params.get(k).and_then(|tp| tp.default.clone());
                    match dflt {
                        Some(dt) => {
                            let txt = tokens_text(&dt);
                            // defaults are simple types (`void`, `int`) or literals (`0`, `false`, `true`)
                            let n = norm_meta_type(&txt);
                            let v = match n.as_str() {
                                "int" | "double" | "string" | "bool" | "void" => TArg::Type(n),
                                _ => match eval_const_tokens_plain(&dt, &MetaEnv::new()) { Some(v) => TArg::Val(v), None => TArg::Type(n) },
                            };
                            padded.push(v);
                        }
                        None => { okpad = false; break; }
                    }
                }
                if !okpad { continue; }
            }
            let args: &[TArg] = &padded;
            if !has_pack && mc.pattern.len() != args.len() { continue; }
            let mut env = MetaEnv::new();
            let mut ok = true;
            let mut score = 0usize;
            let mut seen_names: Vec<String> = Vec::new();
            let mut ai = 0usize;
            for pat in mc.pattern.iter() {
                if let Pat::PackAny(n) = pat {
                    // Consumes all remaining arguments as a type pack.
                    let mut ts: Vec<String> = Vec::new();
                    while ai < args.len() {
                        match &args[ai] { TArg::Type(t) => ts.push(t.clone()), TArg::Val(v) => ts.push(alloc::format!("{}", v)) }
                        ai += 1;
                    }
                    env.type_packs.insert(n.clone(), ts);
                    score += 1;
                    continue;
                }
                if ai >= args.len() { ok = false; break; }
                let a = &args[ai];
                ai += 1;
                if !pat_match(pat, a, &mut env) { ok = false; break; }
                if let Some(tp) = mc.params.get(ai - 1) {
                    if tp.concept.as_deref() == Some("__template_template") {
                        if let TArg::Type(tn) = a { env.tt.insert(tp.name.clone(), tn.clone()); }
                    }
                }
                score += pat_specificity(pat);
                // A pattern variable repeated across positions constrains the specialization
                // (e.g. `is_same<A, A>`): count it as more specific than independent wildcards.
                let pname = match pat {
                    Pat::AnyType(n) | Pat::PtrType(n) | Pat::AnyVal(n) | Pat::BoolVal(n) => Some(n.clone()),
                    _ => None,
                };
                if let Some(n) = pname {
                    if seen_names.iter().any(|x| x == &n) { score += 2; }
                    seen_names.push(n);
                }
            }
            if !ok || ai != args.len() { continue; }
            // A specialization (params empty) outranks a generic template with the same score.
            let bonus = if mc.params.is_empty() { 100 } else { 0 };
            let total = score + bonus;
            if best.as_ref().map(|(s, _, _)| total > *s).unwrap_or(true) {
                best = Some((total, idx, env));
            }
        }
        best.map(|(_, i, e)| (i, e))
    }

    /// Resolve a type (token form) to a canonical type name, substituting template parameters
    /// and instantiating `enable_if<...>::type` / `conditional<...>::type` / trait aliases.
    /// Returns None when a SFINAE condition is false.
    fn resolve_meta_type_tokens(&mut self, toks: &[Tk], env: &MetaEnv, depth: usize) -> Option<String> {
        if depth > 384 { return None; }
        // strip decoration keywords
        let mut t: Vec<Tk> = toks.iter().cloned().filter(|tk| !matches!(tk, Tk::Id(w) if matches!(w.as_str(), "typename" | "class" | "const" | "struct" | "volatile"))).collect();
        if t.is_empty() { return Some(String::from("void")); }
        // pointer / reference suffix
        let mut is_ptr = false;
        while matches!(t.last(), Some(Tk::Op("*") | Tk::Op("&"))) {
            if matches!(t.last(), Some(Tk::Op("*"))) { is_ptr = true; }
            t.pop();
        }
        if t.is_empty() { return None; }
        // `X<...>::member` pattern: find the top-level `::` (outside `<...>` / `(...)`).
        let mut ang = 0i32; let mut par = 0i32;
        let mut top_cc: Option<usize> = None;
        for (i, tk) in t.iter().enumerate() {
            match tk {
                Tk::Op("<") => ang += 1,
                Tk::Op(">") => { if ang > 0 { ang -= 1; } }
                Tk::Op("(") => par += 1,
                Tk::Op(")") => par -= 1,
                Tk::Op("::") if ang == 0 && par == 0 => { top_cc = Some(i); break; }
                _ => {}
            }
        }
        if let Some(cc) = top_cc {
            let left = &t[..cc];
            let right = &t[cc + 1..];
            if right.len() == 1 {
                if let Tk::Id(member) = &right[0] {
                    // split left into base + template args
                    if let Some(lt) = left.iter().position(|tk| matches!(tk, Tk::Op("<"))) {
                        let base = tokens_text(&left[..lt]);
                        let args_toks = &left[lt + 1..left.len().saturating_sub(1)];
                        let pieces = Self::split_commas(args_toks);
                        // special traits: enable_if / conditional
                        let bshort = base.rsplit("::").next().unwrap_or(&base);
                        if bshort == "enable_if" {
                            if pieces.is_empty() || pieces.len() > 2 { return None; }
                            let cond = self.eval_const_piece(&pieces[0], env, depth + 1)?;
                            if cond == 0 { return None; }
                            let res = if pieces.len() == 2 { self.resolve_meta_type_tokens(&pieces[1], env, depth + 1)? } else { String::from("void") };
                            return Some(if is_ptr { alloc::format!("{}*", res) } else { res });
                        }
                        if bshort == "conditional" {
                            if pieces.len() != 3 { return None; }
                            let cond = self.eval_const_piece(&pieces[0], env, depth + 1)?;
                            let pick = if cond != 0 { &pieces[1] } else { &pieces[2] };
                            let res = self.resolve_meta_type_tokens(pick, env, depth + 1)?;
                            return Some(if is_ptr { alloc::format!("{}*", res) } else { res });
                        }
                        // general meta class alias/trait lookup
                        let mut targs = Vec::new();
                        for piece in &pieces {
                            // A template argument piece is an expression (it may nest `X<..>::value`
                            // static constants or template parameters); evaluate it as such first.
                            targs.push(self.eval_targ_piece(piece, env, depth + 1)?);
                        }
                        if member == "type" || member == "value" || !member.is_empty() {
                            // instantiate the class and look up alias / constant `member`
                            let (ci, cenv) = self.select_meta_class(&base, &targs)?;
                            let mc = self.meta_classes.get(ci)?.clone();
                            if let Some((_, alias)) = mc.aliases.iter().find(|(n, _)| n == member) {
                                let res = self.resolve_meta_type_tokens(alias, &cenv, depth + 1)?;
                                return Some(if is_ptr { alloc::format!("{}*", res) } else { res });
                            }
                            if member != "type" {
                                // constant member: used in constant contexts; return its textual
                                // value so token-level callers can evaluate it.
                                if let Some(v) = self.eval_class_const(&base, &targs, member, depth + 1) {
                                    return Some(alloc::format!("{}", v));
                                }
                                return None;
                            }
                            // A class without the requested alias is a substitution failure
                            // (e.g. the primary `enable_if<false, T>` template has no `::type`).
                            return None;
                        }
                        return None;
                    }
                    // non-template class alias
                    let bshort = tokens_text(left);
                    if let Some((ci, _)) = self.select_meta_class(&bshort, &[]) {
                        let mc = self.meta_classes.get(ci)?.clone();
                        if let Some((_, alias)) = mc.aliases.iter().find(|(n, _)| n == member) {
                            let res = self.resolve_meta_type_tokens(alias, &MetaEnv::new(), depth + 1)?;
                            return Some(if is_ptr { alloc::format!("{}*", res) } else { res });
                        }
                    }
                    return None;
                }
            }
            return None;
        }
        // nested template type `Foo<...>`
        if let Some(lt) = t.iter().position(|tk| matches!(tk, Tk::Op("<"))) {
            let base = tokens_text(&t[..lt]);
            let bshort = base.rsplit("::").next().unwrap_or(&base);
            // Template-template parameter `C<T>` bound to `Box` -> `Box<int>` resolved.
            if let Some(tmpl_name) = env.tt.get(bshort).cloned() {
                let pieces = Self::split_commas(&t[lt + 1..t.len().saturating_sub(1)]);
                let mut targs = Vec::new();
                for piece in &pieces { targs.push(self.eval_targ_piece(piece, env, depth + 1)?); }
                let (_, cenv) = self.select_meta_class(&tmpl_name, &targs)?;
                let m = Self::meta_class_mangle(&tmpl_name, &targs);
                self.ensure_meta_class_instantiated(&tmpl_name, &targs, &cenv, depth + 1)?;
                return Some(if is_ptr { alloc::format!("{}*", m) } else { m });
            }
            // Alias template `Ptr<int>` / `Ptr<T>`.
            if let Some((ap, abody)) = self.alias_templates.get(bshort).cloned() {
                let pieces = Self::split_commas(&t[lt + 1..t.len().saturating_sub(1)]);
                let mut sub = env.clone();
                for (k, piece) in pieces.iter().enumerate() {
                    let tv = self.resolve_meta_type_tokens(piece, env, depth + 1)?;
                    if let Some(pn) = ap.get(k) { sub.types.insert(pn.clone(), tv); }
                }
                let r = self.resolve_meta_type_tokens(&abody, &sub, depth + 1)?;
                return Some(if is_ptr { alloc::format!("{}*", r) } else { r });
            }
            // templates we know: meta classes get instantiated to their mangled concrete name
            if self.meta_classes.iter().any(|mc| mc.base == bshort || mc.base == base) {
                let pieces = Self::split_commas(&t[lt + 1..t.len().saturating_sub(1)]);
                let mut targs = Vec::new();
                for piece in &pieces { targs.push(self.eval_targ_tokens(piece, env, depth + 1)?); }
                let (_, cenv) = self.select_meta_class(&base, &targs)?;
                let m = Self::meta_class_mangle(&base, &targs);
                self.ensure_meta_class_instantiated(&base, &targs, &cenv, depth + 1)?;
                return Some(if is_ptr { alloc::format!("{}*", m) } else { m });
            }
            return Some(tokens_text(&t));
        }
        // single identifier
        if t.len() == 1 {
            if let Tk::Id(w) = &t[0] {
                if let Some(atoks) = self.global_aliases.get(w).cloned() {
                    let r = self.resolve_meta_type_tokens(&atoks, env, depth + 1)?;
                    return Some(if is_ptr { alloc::format!("{}*", r) } else { r });
                }
                if let Some(tv) = env.types.get(w) { return Some(if is_ptr { alloc::format!("{}*", tv) } else { tv.clone() }); }
                let n = norm_meta_type(w);
                if matches!(n.as_str(), "int" | "double" | "string" | "bool" | "void") {
                    return Some(if is_ptr { alloc::format!("{}*", n) } else { n });
                }
                if let Some(tv) = env.types.get(w.as_str()) { return Some(if is_ptr { alloc::format!("{}*", tv) } else { tv.clone() }); }
                // known non-template class or template name
                return Some(if is_ptr { alloc::format!("{}*", n) } else { n });
            }
        }
        // fallback: raw text
        Some(tokens_text(&t))
    }

    /// Evaluate one template-argument token slice (between commas): parse it as an expression
    /// (handling nested `X<..>::member` static constants and builtins like `sizeof`) and fold
    /// it to a TArg.
    fn eval_targ_piece(&mut self, toks: &[Tk], env: &MetaEnv, depth: usize) -> Option<TArg> {
        if depth > 768 { return None; }
        // Unwrap a single balanced outer parenthesis `(expr)`.
        let mut t: &[Tk] = toks;
        loop {
            if t.len() >= 2 && matches!(t.first(), Some(Tk::Op("("))) && matches!(t.last(), Some(Tk::Op(")"))) {
                let mut d = 0i32; let mut ok = true;
                for (i, tk) in t.iter().enumerate() {
                    match tk { Tk::Op("(") => d += 1, Tk::Op(")") => { d -= 1; if d == 0 && i != t.len() - 1 { ok = false; break; } }, _ => {} }
                }
                if ok { t = &t[1..t.len() - 1]; continue; }
            }
            break;
        }
        if t.is_empty() { return None; }
        // Try parsing as an expression when it involves compile-time constructs (nested `::`,
        // `sizeof`, arithmetic, or comparisons). Pure type tokens (a single identifier or `T*`)
        // fall through to eval_targ_tokens.
        let has_value_ops = t.iter().any(|tk| matches!(tk, Tk::Num(_) | Tk::Op("+") | Tk::Op("-") | Tk::Op("/") | Tk::Op("%") | Tk::Op("==") | Tk::Op("!=") | Tk::Op("<=") | Tk::Op(">=") | Tk::Op("&&") | Tk::Op("||") | Tk::Op("!") | Tk::Op("?")));
        // A concept-id with a value argument (`Integral<4>`, `C<sizeof(T)>`): evaluate it as a
        // boolean constant when the argument is not a type.
        if let Tk::Id(cname) = &t[0] {
            if t.len() >= 3 && matches!(t[1], Tk::Op("<")) && matches!(t.last(), Some(Tk::Op(">"))) && self.concepts.contains_key(cname) {
                let inner = &t[2..t.len() - 1];
                let is_type_arg = inner.iter().all(|tk| matches!(tk, Tk::Id(_) | Tk::Op("*") | Tk::Op("&")))
                    && inner.iter().any(|tk| match tk { Tk::Id(w) => env.types.contains_key(w) || matches!(w.as_str(), "int" | "double" | "bool" | "string" | "void" | "char" | "long" | "short" | "float"), _ => false });
                if !is_type_arg {
                    if let Some(v) = self.eval_const_tokens(inner, env, depth + 1) {
                        let ty = if v >= 0 && v <= 255 { String::from("char") } else { String::from("int") };
                        let sat = self.concept_satisfied(cname, &ty, depth + 1);
                        return Some(TArg::Val(if sat { 1 } else { 0 }));
                    }
                }
            }
        }
        let has_static = t.iter().any(|tk| matches!(tk, Tk::Op("::")));
        let has_sizeof = t.iter().any(|tk| matches!(tk, Tk::Id(w) if w == "sizeof"));
        // A constexpr function call `f(4)` as a template argument: parse it as an expression too.
        let has_call = t.windows(2).any(|w| matches!((&w[0], &w[1]), (Tk::Id(_), Tk::Op("("))));
        if has_value_ops || has_static || has_sizeof || has_call {
            let mut ep = EP { t: t.to_vec(), i: 0 };
            if let Ok(e) = ep.expr() {
                if matches!(ep.peek(), Tk::Eof) {
                    if let Some(v) = self.eval_const_ast(&e, env, depth + 1) { return Some(TArg::Val(v)); }
                }
            }
            // Comparisons inside parentheses (`(1 < 2)`) are parsed by CE, not EP.
            if let Some(v) = self.eval_const_tokens(t, env, depth + 1) { return Some(TArg::Val(v)); }
        }
        self.eval_targ_tokens(t, env, depth + 1)
    }

    /// Evaluate a constant-expression token slice that may contain nested template static
    /// constants (`X<..>::value`). Returns None if it is not a constant expression.
    fn eval_const_piece(&mut self, toks: &[Tk], env: &MetaEnv, depth: usize) -> Option<i64> {
        if depth > 768 { return None; }
        let t: &[Tk] = if toks.len() >= 2 && matches!(toks.first(), Some(Tk::Op("("))) && matches!(toks.last(), Some(Tk::Op(")"))) {
            let mut d = 0i32;
            let mut wraps = true;
            for (i, tk) in toks.iter().enumerate() {
                match tk {
                    Tk::Op("(") => d += 1,
                    Tk::Op(")") => { d -= 1; if d == 0 && i != toks.len() - 1 { wraps = false; break; } }
                    _ => {}
                }
            }
            if wraps && d == 0 { &toks[1..toks.len() - 1] } else { toks }
        } else { toks };
        if t.is_empty() { return None; }
        let mut ep = EP { t: t.to_vec(), i: 0 };
        if let Ok(e) = ep.expr() {
            if matches!(ep.peek(), Tk::Eof) {
                if let Some(v) = self.eval_const_ast(&e, env, depth + 1) { return Some(v); }
            }
        }
        self.eval_const_tokens(t, env, depth + 1)
    }

    /// `sizeof(type-or-template-param)`: substitute template parameters textually first; for
    /// builtin / pointer types report the C++ size directly, otherwise resolve the type (e.g. a
    /// class template instantiation) and size that.
    fn sizeof_text(&mut self, txt: &str, env: &MetaEnv, depth: usize) -> i64 {
        let subst = subst_type_text(txt, env);
        let compact: String = subst.chars().filter(|c| !c.is_whitespace()).collect();
        let plain = compact.strip_prefix("typename").unwrap_or(&compact);
        // Local array variable declared with a size expression: evaluate the length now.
        if let Some(nt) = self.local_arr_lens.get(plain).cloned() {
            let n = if nt.is_empty() { 0 } else { self.eval_const_tokens(&nt, env, depth + 1).unwrap_or(0) };
            return n * meta_sizeof_text("int");
        }
        // Local array variable (`int a[N]`): `sizeof(a)` = N * sizeof(element type).
        if let Some(t) = self.local_var_types.get(plain).cloned() {
            if let Some(lb) = t.find('[') {
                if t.ends_with(']') {
                    let elem = &t[..lb];
                    if let Ok(n) = t[lb + 1..t.len() - 1].parse::<i64>() {
                        return n * meta_sizeof_text(elem);
                    }
                }
            }
        }
        let is_simple = plain.ends_with('*') || plain.ends_with('&') || matches!(plain,
            "char" | "signedchar" | "unsignedchar" | "bool" | "short" | "unsignedshort" |
            "int" | "unsigned" | "unsignedint" | "long" | "float" | "longlong" | "unsignedlong" |
            "double" | "size_t" | "string" | "std::string" | "void");
        if is_simple { return meta_sizeof_text(plain); }
        let toks = tokenize_simple(&subst);
        if let Some(r) = self.resolve_meta_type_tokens(&toks, env, depth + 1) {
            return meta_sizeof_text(&r);
        }
        meta_sizeof_text(plain)
    }

    /// Evaluate a template argument token slice into a TArg (type or integer value).
    fn eval_targ_tokens(&mut self, toks: &[Tk], env: &MetaEnv, depth: usize) -> Option<TArg> {
        if depth > 384 { return None; }
        let cleaned: Vec<Tk> = toks.iter().cloned().filter(|tk| !matches!(tk, Tk::Id(w) if matches!(w.as_str(), "typename" | "const" | "class"))).collect();
        if cleaned.is_empty() { return None; }
        // Decide type vs value: a token sequence is a TYPE when it ends with `*`, or it is a
        // simple type name (builtin / template param bound to a type / known class template) with
        // no arithmetic at all, and it is not a bound value parameter or numeric expression.
        let has_ptr = matches!(cleaned.last(), Some(Tk::Op("*")));
        let num_tok = cleaned.iter().any(|tk| matches!(tk, Tk::Num(_)));
        let arith_op = cleaned.iter().any(|tk| matches!(tk, Tk::Op("+") | Tk::Op("-") | Tk::Op("/") | Tk::Op("%") | Tk::Op("==") | Tk::Op("!=") | Tk::Op("<=") | Tk::Op(">=")));
        let simple_type_name = cleaned.len() == 1 && match &cleaned[0] {
            Tk::Id(w) => {
                if env.vals.contains_key(w) { false }
                else if env.types.contains_key(w) { true }
                else if matches!(w.as_str(), "int"|"long"|"i64"|"size_t"|"unsigned"|"string"|"String"|"str"|"double"|"float"|"f64"|"bool"|"void"|"char") { true }
                else { self.meta_classes.iter().any(|mc| &mc.base == w) }
            }
            _ => false,
        };
        let template_type = matches!(cleaned.first(), Some(Tk::Id(w)) if self.meta_classes.iter().any(|mc| &mc.base == w))
            && cleaned.iter().any(|tk| matches!(tk, Tk::Op("<"))) && !arith_op && !num_tok;
        if has_ptr || simple_type_name || template_type {
            if let Some(t) = self.resolve_meta_type_tokens(&cleaned, env, depth + 1) { return Some(TArg::Type(t)); }
        }
        if let Some(v) = self.eval_const_tokens(&cleaned, env, depth + 1) { return Some(TArg::Val(v)); }
        if let Some(t) = self.resolve_meta_type_tokens(&cleaned, env, depth + 1) { return Some(TArg::Type(t)); }
        None
    }

    /// Ensure a meta class instantiation exists in `generated_structs` (for methods/fields).
    fn ensure_meta_class_instantiated(&mut self, base: &str, args: &[TArg], env: &MetaEnv, depth: usize) -> Option<String> {
        if depth > 384 { return None; }
        let mangled = Self::meta_class_mangle(base, args);
        if self.generated_structs.iter().any(|sd| sd.name == mangled) { return Some(mangled); }
        let key = alloc::format!("{}<{}>", base, args.iter().map(|a| a.key()).collect::<Vec<_>>().join(","));
        if self.meta_env_cache.contains_key(&key) { return Some(mangled); }
        let (ci, _) = self.select_meta_class(base, args)?;
        let mc = self.meta_classes.get(ci)?.clone();
        // prevent re-entry
        self.meta_env_cache.insert(key, (mangled.clone(), env.clone()));
        // evaluate static const members
        let mut consts: BTreeMap<String, i64> = BTreeMap::new();
        for (name, toks) in &mc.consts {
            if name == "__assert" {
                // static_assert(cond, "msg")
                let pieces = Self::split_commas(toks);
                let cond = pieces.first().and_then(|p| self.eval_const_tokens(p, env, depth + 1));
                if cond != Some(1) && cond != Some(0) {
                    // unresolvable condition -> report assertion failure (fail closed)
                    self.last_error = Some(String::from("static_assert failed"));
                    return None;
                }
                if cond == Some(0) {
                    let msg = pieces.get(1).map(|p| tokens_text(p)).unwrap_or_default();
                    self.last_error = Some(alloc::format!("static_assert failed: {}", msg));
                    return None;
                }
                continue;
            }
            if let Some(v) = self.eval_const_tokens(toks, env, depth + 1) {
                consts.insert(name.clone(), v);
            }
        }
        self.generated_consts.insert(mangled.clone(), consts);
        // resolve aliases
        let mut aliases: BTreeMap<String, String> = BTreeMap::new();
        for (name, toks) in &mc.aliases {
            if let Some(t) = self.resolve_meta_type_tokens(toks, env, depth + 1) {
                aliases.insert(name.clone(), t);
            }
        }
        self.generated_aliases.insert(mangled.clone(), aliases);
        // Resolve field declared types (nested structs / template-template fields) for method
        // dispatch and default construction.
        let mut fcls: alloc::collections::BTreeMap<String, String> = alloc::collections::BTreeMap::new();
        if let Some(ft) = Some(mc.ftypes.clone()) {
            for (fname, tname) in ft {
                let toks = tokenize_simple(&tname);
                if let Some(rt) = self.resolve_meta_type_tokens(&toks, env, depth + 1) {
                    let base_n = rt.split("__").next().unwrap_or(&rt).to_string();
                    if self.meta_classes.iter().any(|m| m.base == base_n) || rt.contains("__") {
                        fcls.insert(fname, rt);
                    } else {
                        fcls.insert(fname, rt);
                    }
                }
            }
        }
        self.inst_field_classes.insert(mangled.clone(), fcls);
        // rewrite methods
        let mut sd = mc.sd.clone();
        sd.name = mangled.clone();
        sd.tparams.clear();
        if let Some(b) = sd.base.clone() {
            let btoks = tokenize_simple(&b);
            sd.base = self.resolve_meta_type_tokens(&btoks, env, depth + 1);
        }
        let saved_cf = core::mem::replace(&mut self.cur_struct_fields, sd.fields.iter().map(|(n, _)| n.clone()).collect());
        let saved_ce = core::mem::replace(&mut self.cur_consteval, false);
        for f in sd.methods.iter_mut() {
            let saved_locals = core::mem::take(&mut self.local_var_types);
            let mut locs: alloc::collections::BTreeSet<String> = f.params.iter().map(|(n, _)| n.clone()).collect();
            Self::collect_local_names(&f.body, &mut locs);
            let saved_l = core::mem::replace(&mut self.cur_struct_locals, locs);
            let body = core::mem::take(&mut f.body);
            let rw = self.rewrite_stmts(body, env, depth + 1);
            self.cur_struct_locals = saved_l;
            self.local_var_types = saved_locals;
            f.body = rw.unwrap_or_default();
        }
        self.cur_struct_fields = saved_cf;
        self.cur_consteval = saved_ce;
        self.generated_structs.push(sd);
        Some(mangled)
    }

    /// Evaluate a static constant member `base<targs>::member` (recursive template values).
    fn eval_class_const(&mut self, base: &str, args: &[TArg], member: &str, depth: usize) -> Option<i64> {
        if depth > 768 { return None; }
        let mangled = Self::meta_class_mangle(base, args);
        if let Some(cs) = self.generated_consts.get(&mangled) {
            if let Some(v) = cs.get(member) { return Some(*v); }
        }
        let (ci, env) = self.select_meta_class(base, args)?;
        let mc = self.meta_classes.get(ci)?.clone();
        // Evaluate `static_assert`s on this instantiation (they are hard compile-time errors).
        for (cname, ctoks) in &mc.consts {
            if cname == "__assert" {
                let pieces = Self::split_commas(ctoks);
                match pieces.first().and_then(|p| self.eval_const_tokens(p, &env, depth + 1)) {
                    Some(v) if v != 0 => {}
                    Some(_) => {
                        let msg = pieces.get(1).map(|p| tokens_text(p)).unwrap_or_default();
                        self.last_error = Some(alloc::format!("static_assert failed: {}", msg));
                        return None;
                    }
                    None => {
                        self.last_error = Some(String::from("static_assert failed"));
                        return None;
                    }
                }
            }
        }
        let bshort = base.rsplit("::").next().unwrap_or(base);
        // Specializations are stored under their pattern key; also search by base name for
        // explicit specializations (empty params) of `base`.
        let _ = (bshort, mc.clone());
        if let Some((_, toks)) = mc.consts.iter().find(|(n, _)| n == member) {
            let v = self.eval_const_tokens(toks, &env, depth + 1)?;
            // cache for this instantiation
            let cache_key = alloc::format!("{}<{}>", base, args.iter().map(|a| a.key()).collect::<Vec<_>>().join(","));
            if let Some((m, _)) = self.meta_env_cache.get(&cache_key) {
                self.generated_consts.entry(m.clone()).or_default().insert(member.to_string(), v);
            } else {
                self.generated_consts.entry(mangled).or_default().insert(member.to_string(), v);
            }
            return Some(v);
        }
        // inherited constant from a base class
        if let Some(b) = mc.sd.base.clone() {
            let btoks = tokenize_simple(&b);
            if let Some(bt) = self.resolve_meta_type_tokens(&btoks, &env, depth + 1) {
                // look for a meta class whose mangled name matches
                for (i, m) in self.meta_classes.iter().enumerate() {
                    if Self::meta_class_mangle(&m.base, &[]) == bt || m.base == bt {
                        let _ = i;
                        return self.eval_class_const(&bt, &[], member, depth + 1);
                    }
                }
            }
        }
        None
    }

    /// Find the constant member of a class expression (`__tmpl_type` / `__meta_class`).
    fn class_expr_parts(&mut self, e: &Expr, env: &MetaEnv, depth: usize) -> Option<(String, Vec<TArg>)> {
        match e {
            Expr::Call(n, args) if n == "__tmpl_type" || n == "__meta_class" || n == "__tmpl_new" => {
                let base = if let Some(Expr::Str(b)) = args.first() { b.clone() } else { return None };
                let mut targs = Vec::new();
                for a in args.iter().skip(1) {
                    if n == "__tmpl_new" && matches!(a, Expr::List(_)) { break; }
                    targs.push(self.eval_targ_expr(a, env, depth + 1)?);
                }
                Some((base, targs))
            }
            Expr::Call(n, args) if n == "__meta_id_type" => {
                if let Some(Expr::Str(b)) = args.first() { Some((b.clone(), Vec::new())) } else { None }
            }
            Expr::Var(v) => {
                if let Some(t) = env.types.get(v) {
                    let toks = tokenize_simple(t);
                    if let Some(lt) = toks.iter().position(|tk| matches!(tk, Tk::Op("<"))) {
                        let base = tokens_text(&toks[..lt]);
                        let pieces = Self::split_commas(&toks[lt + 1..toks.len().saturating_sub(1)]);
                        let mut targs = Vec::new();
                        for p in &pieces { targs.push(self.eval_targ_tokens(p, env, depth + 1)?); }
                        return Some((base, targs));
                    }
                    return Some((t.clone(), Vec::new()));
                }
                Some((v.clone(), Vec::new()))
            }
            _ => None,
        }
    }

    fn eval_targ_expr(&mut self, e: &Expr, env: &MetaEnv, depth: usize) -> Option<TArg> {
        if depth > 768 { return None; }
        match e {
            Expr::Call(n, a) if n == "__ptr_type" => {
                let s = if let Some(Expr::Str(t)) = a.first() { t.clone() } else { String::new() };
                let base = self.resolve_meta_type_tokens(&tokenize_simple(&s), env, depth + 1)?;
                Some(TArg::Type(alloc::format!("{}*", base)))
            }
            Expr::Str(t) => {
                // pointer type suffix (`T*`) or an actual type name in a type position
                let s = subst_type_text(t, env);
                if s.ends_with('*') || s.ends_with('&') {
                    let r = self.resolve_meta_type_tokens(&tokenize_simple(&s), env, depth + 1)?;
                    Some(TArg::Type(r))
                } else if matches!(norm_meta_type(&s).as_str(), "int" | "double" | "string" | "bool" | "void") {
                    Some(TArg::Type(norm_meta_type(&s)))
                } else { Some(TArg::Type(s)) }
            }
            Expr::Var(v) => {
                if let Some(t) = env.types.get(v) { return Some(TArg::Type(t.clone())); }
                if let Some(b) = env.vals.get(v) { return Some(TArg::Val(*b)); }
                if let Some(t) = self.meta_classes.iter().find(|mc| &mc.base == v).map(|mc| mc.base.clone()) { return Some(TArg::Type(t)); }
                if self.meta_consts.contains_key(v) {
                    if let Some(v2) = self.eval_global_const(v, depth + 1) { return Some(TArg::Val(v2)); }
                }
                let n = norm_meta_type(v);
                if matches!(n.as_str(), "int" | "double" | "string" | "bool" | "void") { return Some(TArg::Type(n)); }
                // unknown identifier: treat as type name (forward-declared class/alias)
                Some(TArg::Type(v.clone()))
            }
            Expr::Bool(b) => Some(TArg::Val(if *b { 1 } else { 0 })),
            Expr::Call(n, a) if n == "__meta_class" || n == "__tmpl_type" || n == "__meta_static" => {
                if let Some(v) = self.eval_const_ast(e, env, depth + 1) { return Some(TArg::Val(v)); }
                // used as a type argument (class instantiation)
                self.class_expr_parts(e, env, depth + 1).map(|(b, t)| TArg::Type(Self::meta_class_mangle(&b, &t)))
            }
            other => {
                self.eval_const_ast(other, env, depth + 1).map(TArg::Val)
            }
        }
    }

    /// Split a constraint token stream into top-level logical disjunction operands.
    fn split_logical(toks: &[Tk], op: &'static str) -> Vec<Vec<Tk>> {
        let mut out: Vec<Vec<Tk>> = Vec::new();
        let mut cur: Vec<Tk> = Vec::new();
        let mut d = 0i32;
        for tk in toks {
            match tk {
                Tk::Op("(") | Tk::Op("{") | Tk::Op("[") | Tk::Op("<") => { d += 1; cur.push(tk.clone()); }
                Tk::Op(")") | Tk::Op("}") | Tk::Op("]") | Tk::Op(">") => { if d > 0 { d -= 1; } cur.push(tk.clone()); }
                Tk::Op(o) if d == 0 && *o == op => { out.push(core::mem::take(&mut cur)); }
                _ => cur.push(tk.clone()),
            }
        }
        out.push(cur);
        out
    }

    /// Evaluate a C++20 constraint expression (tokens) against the types bound in `env`.
    /// Returns `Some(atoms)` when satisfied — `atoms` is the set of normalized atomic
    /// constraints used for subsumption (conjunction = union; a disjunction contributes a
    /// single opaque atom; a negation contributes an opaque atom). `None` when unsatisfied.
    fn constraint_eval(&mut self, toks: &[Tk], env: &MetaEnv, depth: usize) -> Option<Vec<String>> {
        if depth > 96 { return None; }
        let toks: Vec<Tk> = toks.iter().cloned().filter(|t| !matches!(t, Tk::Op(",") | Tk::Op(";"))).collect();
        if toks.is_empty() { return Some(Vec::new()); }
        // strip one pair of enclosing parentheses
        if matches!(toks.first(), Some(Tk::Op("("))) {
            let mut d = 0i32;
            let mut close = None;
            for (i, tk) in toks.iter().enumerate() {
                match tk { Tk::Op("(") => d += 1, Tk::Op(")") => { d -= 1; if d == 0 { close = Some(i); break; } }, _ => {} }
            }
            if close == Some(toks.len() - 1) {
                return self.constraint_eval(&toks[1..toks.len() - 1], env, depth + 1);
            }
        }
        // C++17 fold over a concept/constraint pack: `(P && ...)` / `(P || ...)`.
        if toks.len() >= 3 {
            let tail = &toks[toks.len() - 2..];
            if matches!(tail[0], Tk::Op("&&") | Tk::Op("||")) && matches!(tail[1], Tk::Op("...")) {
                let pat = &toks[..toks.len() - 2];
                let is_and = matches!(tail[0], Tk::Op("&&"));
                let mut atoms: Vec<String> = Vec::new();
                let pack_names: Vec<String> = env.type_packs.keys().cloned().collect();
                if pack_names.is_empty() {
                    // Fold over a single concept parameter (e.g. `AllNum<int>` where AllNum's body
                    // is `(Num<T> && ...)`): the fold expands to one evaluation of the pattern.
                    return match self.constraint_eval(pat, env, depth + 1) {
                        Some(a) => { for x in a { if !atoms.contains(&x) { atoms.push(x); } } Some(atoms) }
                        None => None,
                    };
                }
                if !pack_names.is_empty() {
                    // Expand over the Cartesian product of the bound packs (typically one pack).
                    let mut combos: Vec<BTreeMap<String, String>> = alloc::vec![BTreeMap::new()];
                    for pn in &pack_names {
                        let ts = env.type_packs.get(pn).cloned().unwrap_or_default();
                        let mut next = Vec::new();
                        for c in &combos {
                            for t in &ts {
                                let mut c2 = c.clone();
                                c2.insert(pn.clone(), t.clone());
                                next.push(c2);
                            }
                        }
                        combos = next;
                    }
                    let mut any_ok = false;
                    let mut all_ok = true;
                    let mut combined: Vec<String> = Vec::new();
                    for c in &combos {
                        let mut env2 = env.clone();
                        for (k, v) in c { env2.types.insert(k.clone(), v.clone()); }
                        match self.constraint_eval(pat, &env2, depth + 1) {
                            Some(a) => { any_ok = true; for x in a { if !combined.contains(&x) { combined.push(x); } } }
                            None => { all_ok = false; }
                        }
                    }
                    if is_and {
                        if all_ok { for x in combined { if !atoms.contains(&x) { atoms.push(x); } } return Some(atoms); }
                        return None;
                    } else if any_ok {
                        return Some(combined);
                    }
                    return None;
                }
            }
        }
        // top-level logical OR
        let ors = Self::split_logical(&toks, "||");
        if ors.len() > 1 {
            let mut any = false;
            let mut text = String::new();
            for part in &ors {
                if let Some(_) = self.constraint_eval(part, env, depth + 1) { any = true; }
                if !text.is_empty() { text.push_str(" || "); }
                text.push_str(&tokens_text(part));
            }
            return if any { Some(alloc::vec![alloc::format!("disj:{}", text)]) } else { None };
        }
        // top-level logical AND: conjunction of atom sets
        let ands = Self::split_logical(&toks, "&&");
        if ands.len() > 1 {
            let mut atoms: Vec<String> = Vec::new();
            for part in &ands {
                let a = self.constraint_eval(part, env, depth + 1)?;
                for x in a { if !atoms.contains(&x) { atoms.push(x); } }
            }
            return Some(atoms);
        }
        // leading negation
        if matches!(toks.first(), Some(Tk::Op("!"))) {
            let inner = &toks[1..];
            let sat = self.constraint_eval(inner, env, depth + 1).is_some();
            return if sat { None } else { Some(alloc::vec![alloc::format!("neg:{}", tokens_text(inner))]) };
        }
        // requires-expression `requires(...) { ... }` (also as a concept body)
        if matches!(toks.first(), Some(Tk::Id(w)) if w == "requires") {
            let body = &toks[1..];
            let mut k = 0usize;
            let mut env2 = env.clone();
            if matches!(body.get(k), Some(Tk::Op("("))) {
                let pstart = k + 1;
                let mut d = 0i32;
                while k < body.len() {
                    match &body[k] { Tk::Op("(") => d += 1, Tk::Op(")") => { d -= 1; if d == 0 { break; } }, _ => {} }
                    k += 1;
                }
                let inner = &body[pstart..k];
                if k < body.len() { k += 1; }
                for piece in Self::split_commas(inner) {
                    let mut ids: Vec<String> = Vec::new();
                    for tk in &piece { if let Tk::Id(w) = tk { ids.push(w.clone()); } }
                    if ids.len() >= 2 {
                        let pname = ids.last().unwrap().clone();
                        let mut tyname = ids[0].clone();
                        if let Some(t) = env.types.get(&tyname) { tyname = t.clone(); }
                        env2.types.insert(pname, tyname);
                    }
                }
            }
            if !matches!(body.get(k), Some(Tk::Op("{"))) { return None; }
            let mut reqs: Vec<Tk> = Vec::new();
            let mut d = 0i32;
            let mut j = k;
            while j < body.len() {
                match &body[j] {
                    Tk::Op("{") => { d += 1; if d == 1 { j += 1; continue; } }
                    Tk::Op("}") => { d -= 1; if d == 0 { break; } }
                    _ => {}
                }
                reqs.push(body[j].clone());
                j += 1;
            }
            let reqs2: Vec<Tk> = reqs.iter().map(|t| if matches!(t, Tk::Op(";")) { Tk::Op(",") } else { t.clone() }).collect();
            for req in Self::split_commas(&reqs2) {
                if req.is_empty() { continue; }
                if !self.requires_expr_ok(&req, &env2, depth + 1) { return None; }
            }
            let mut txt = String::new();
            for (name, ty) in &env2.types {
                if env.types.get(name) != Some(ty) { txt.push_str(&alloc::format!("{}={};", name, ty)); }
            }
            txt.push_str(&tokens_text(&toks));
            return Some(alloc::vec![alloc::format!("req:{}", txt)]);
        }
        // concept-id `Name<args...>`
        if let Tk::Id(name) = &toks[0] {
            if matches!(toks.get(1), Some(Tk::Op("<"))) && toks.len() >= 3 && matches!(toks.last(), Some(Tk::Op(">"))) {
                let args_toks = &toks[2..toks.len() - 1];
                let pieces = Self::split_commas(args_toks);
                if let Some(first) = pieces.first() {
                    let ty = self.resolve_meta_type_tokens(first, env, depth + 1)?;
                    if let Some(atoms) = self.concept_atoms(name, &ty, depth + 1) {
                        return Some(atoms);
                    }
                    return None;
                }
            }
        }
        // plain constant expression atom
        if self.eval_const_tokens(&toks, env, depth + 1) == Some(1) {
            return Some(alloc::vec![alloc::format!("expr:{}", tokens_text(&toks))]);
        }
        None
    }

    /// Check a C++20 concept `concept Name = expr;` against a concrete type, returning the
    /// normalized atomic constraint set when satisfied. Handles constant expressions,
    /// `requires(...) { ... }` expressions, and logical combinations / references to other
    /// concepts (`concept B = A<T> && sizeof(T) == 4;`).
    fn concept_atoms(&mut self, cname: &str, ty: &str, depth: usize) -> Option<Vec<String>> {
        self.concept_atoms_pack(cname, &[ty.to_string()], depth)
    }

    /// Evaluate a concept against a pack of types (for `C... Ts` constrained packs and fold
    /// concept bodies like `template<typename... T> concept AllNum = (Num<T> && ...);`).
    fn concept_atoms_pack(&mut self, cname: &str, tys: &[String], depth: usize) -> Option<Vec<String>> {
        if depth > 64 { return None; }
        let def = self.concepts.get(cname).cloned()?;
        let mut env = MetaEnv::new();
        if let Some(tp) = def.params.iter().find(|p| p.kind == TPKind::Type) {
            env.types.insert(tp.name.clone(), tys.first().cloned().unwrap_or_default());
            if tp.pack {
                env.type_packs.insert(tp.name.clone(), tys.to_vec());
            }
        }
        // Every concept-id contributes its own named atom plus the atoms of its body (for
        // subsumption: `B = A<T> && expr` subsumes `A`).
        let toks = def.toks.clone();
        let inner = self.constraint_eval(&toks, &env, depth + 1)?;
        let mut atoms: Vec<String> = alloc::vec![alloc::format!("concept:{}", cname)];
        for a in inner {
            if !atoms.contains(&a) { atoms.push(a); }
        }
        Some(atoms)
    }

    /// Check a C++20 concept `concept Name = expr;` against a concrete type.
    fn concept_satisfied(&mut self, cname: &str, ty: &str, depth: usize) -> bool {
        self.concept_atoms(cname, ty, depth).is_some()
    }

    /// Is a single `requires` requirement expression well-formed for the types in `env`?
    /// Supports arithmetic/comparison (`a + b`, `a < b`), string concatenation, member access
    /// (`a.x`), method calls (`a.f()`), and nested type requirements (`typename T::value_type`).
    fn requires_expr_ok(&mut self, req: &[Tk], env: &MetaEnv, depth: usize) -> bool {
        if depth > 32 { return false; }
        if req.is_empty() { return true; }
        // `typename X::member` / `X::member` type requirement: satisfied when X is a class that
        // declares the nested type/alias (`typedef T type;` / `using type = T;`), or when X is
        // a dependent template parameter with no known class definition (unknown -> true).
        if matches!(req.first(), Some(Tk::Id(w)) if w == "typename") {
            // find the identifier before `::` and the member after it
            let mut i = 1usize;
            let mut base: Option<String> = None;
            let mut member: Option<String> = None;
            while i < req.len() {
                if let Tk::Id(w) = &req[i] {
                    if matches!(req.get(i + 1), Some(Tk::Op("::"))) {
                        base = Some(w.clone());
                        if let Some(Tk::Id(m)) = req.get(i + 2) { member = Some(m.clone()); }
                        break;
                    }
                }
                i += 1;
            }
            if let (Some(b), Some(m)) = (base, member) {
                let ty = env.types.get(&b).cloned().unwrap_or(b);
                let t = norm_meta_type(&ty);
                if matches!(t.as_str(), "int" | "double" | "bool" | "string" | "void") { return false; }
                if let Some(mc) = self.meta_classes.iter().find(|mc| mc.base == t || mc.base == ty) {
                    if mc.aliases.iter().any(|(n, _)| n == &m) { return true; }
                    if mc.sd.fields.iter().any(|(f, _)| f == &m) { return true; }
                    return mc.sd.methods.iter().any(|md| md.name == m);
                }
                // class declared in the program (plain struct) with a field/method of that name
                if let Some(sd) = self.struct_field_types.get(&t) { if sd.iter().any(|(f, _)| f == &m) { return true; } }
            }
            return true;
        }
        // Determine operand types: collect identifier -> type from env.types (concept params).
        let ty_of = |name: &str| -> Option<String> {
            env.types.get(name).cloned()
        };
        // Walk tokens: an operator applied to operands of a known type must be supported.
        let mut i = 0usize;
        let mut last_ty: Option<String> = None;
        while i < req.len() {
            match &req[i] {
                Tk::Id(w) => {
                    if let Some(t) = ty_of(w) { last_ty = Some(t); }
                    else if let Some(t) = self.local_var_types.get(w) { last_ty = Some(t.clone()); }
                    // member access `.f` / method call `.f(...)`
                    if matches!(req.get(i + 1), Some(Tk::Op(".")) | Some(Tk::Op("->"))) {
                        if let Some(Tk::Id(member)) = req.get(i + 2) {
                            let is_call = matches!(req.get(i + 3), Some(Tk::Op("(")));
                            let t = last_ty.clone().unwrap_or_else(|| String::from("int"));
                            if !self.type_has_member(&t, member, is_call) { return false; }
                        }
                    }
                    i += 1;
                }
                Tk::Op(op) if matches!(*op, "+" | "-" | "*" | "/" | "%" | "<" | ">" | "<=" | ">=" | "==" | "!=" | "&&" | "||") => {
                    let t = last_ty.clone().unwrap_or_else(|| String::from("int"));
                    if !self.type_supports_op(&t, op) { return false; }
                    // reset so the next identifier sets last_ty again
                    last_ty = None;
                    i += 1;
                }
                _ => { i += 1; }
            }
        }
        true
    }

    fn type_supports_op(&self, ty: &str, op: &str) -> bool {
        let t = norm_meta_type(ty);
        match t.as_str() {
            "int" | "double" | "bool" => true,
            "string" => matches!(op, "+" | "<" | ">" | "<=" | ">=" | "==" | "!=" | "&&" | "||"),
            other => {
                // user class: look up an operator method or allow arithmetic for numeric wrappers
                if let Some(mc) = self.meta_classes.iter().find(|mc| mc.base == other) {
                    let _ = mc;
                    return matches!(op, "==" | "!=");
                }
                false
            }
        }
    }

    fn type_has_member(&self, ty: &str, member: &str, is_call: bool) -> bool {
        let t = norm_meta_type(ty);
        if matches!(t.as_str(), "int" | "double" | "bool" | "string") { return false; }
        let base = ty.split('<').next().unwrap_or(ty);
        if let Some(mc) = self.meta_classes.iter().find(|mc| mc.base == base || mc.base == t) {
            let has_method = mc.sd.methods.iter().any(|m| m.name == member);
            let has_field = mc.sd.fields.iter().any(|(f, _)| f == member);
            return if is_call { has_method } else { has_method || has_field };
        }
        false
    }

    fn eval_global_const(&mut self, name: &str, depth: usize) -> Option<i64> {
        if depth > 384 { return None; }
        let toks = self.meta_consts.get(name)?.last()?.1.clone();
        self.eval_const_tokens(&toks, &MetaEnv::new(), depth + 1)
    }

    /// Token-level constant expression evaluation (compile-time values only).
    fn eval_const_tokens(&mut self, toks: &[Tk], env: &MetaEnv, depth: usize) -> Option<i64> {
        if depth > 768 { return None; }
        let toks: Vec<Tk> = toks.iter().cloned().filter(|tk| !matches!(tk, Tk::Id(w) if w == "constexpr" || w == "const")).collect();
        // preprocess sizeof(...) into integer literals
        let mut pre: Vec<Tk> = Vec::new();
        let mut i = 0usize;
        while i < toks.len() {
            if matches!(&toks[i], Tk::Id(w) if w == "sizeof") {
                // `sizeof...(pack)`: element count of a template/parameter pack.
                if i + 4 < toks.len() && matches!(toks[i + 1], Tk::Op("...")) && matches!(toks[i + 2], Tk::Op("(")) {
                    if let Tk::Id(pname) = &toks[i + 3] {
                        let cnt = env.type_packs.get(pname).map(|v| v.len()).or_else(|| env.packs.get(pname).map(|v| v.len())).unwrap_or(0) as i64;
                        pre.push(Tk::Num(cnt));
                        i += 5;
                        continue;
                    }
                }
                if i + 1 < toks.len() && matches!(toks[i + 1], Tk::Op("(")) {
                    let start = i + 2;
                    let mut j = start;
                    let mut d = 1i32;
                    while j < toks.len() {
                        match &toks[j] { Tk::Op("(") => d += 1, Tk::Op(")") => { d -= 1; if d == 0 { break; } }, _ => {} }
                        j += 1;
                    }
                    let inner = &toks[start..j];
                    let text = tokens_text(inner);
                    let sz = match self.resolve_meta_type_tokens(inner, env, depth + 1) {
                        Some(t) => meta_sizeof_text(&t),
                        None => meta_sizeof_text(&subst_type_text(&text, env)),
                    };
                    pre.push(Tk::Num(sz));
                    i = j + 1;
                    continue;
                }
                return None;
            }
            pre.push(toks[i].clone());
            i += 1;
        }
        let mut ce = CE { p: self, t: pre, i: 0 };
        let v = ce.expr(env, depth + 1)?;
        if !matches!(ce.peek(), Tk::Eof) { return None; }
        Some(v)
    }

    /// Resolve an expression to a const-heap object address (struct lvalues in constexpr).
    /// Handles `p->x` after lowering: `Index(Var(p), 0)` where `p` is a 1-element pointer box
    /// holding the object address, and direct `Var(p)` for a pointer box.
    /// Read a word at const-heap address `addr` (linear address space across blocks).
    fn const_heap_get(&self, env: &MetaEnv, addr: i64) -> Option<i64> {
        for (base, block) in env.heap.borrow().iter() {
            if addr >= *base && addr < *base + block.len() as i64 {
                return block.get((addr - *base) as usize).copied();
            }
        }
        None
    }
    /// Write a word at const-heap address `addr` (resizing only the block starting at `addr`).
    fn const_heap_set(&self, env: &MetaEnv, addr: i64, val: i64) -> bool {
        // Find the block containing `addr`; for a fresh block exactly at `addr` we allow growth.
        let mut heap = env.heap.borrow_mut();
        for (base, block) in heap.iter_mut() {
            if addr >= *base && addr < *base + block.len() as i64 {
                block[(addr - *base) as usize] = val;
                return true;
            }
        }
        false
    }
    /// Object/struct address of an expression (`p->x` object, `arr[i].x` element).
    fn const_ptr_addr(&mut self, e: &Expr, env: &MetaEnv, depth: usize) -> Option<i64> {
        match e {
            Expr::Var(v) => {
                if let Some(arr) = env.arrays.get(v) {
                    if arr.len() == 1 { return Some(arr[0]); }
                }
                // Heap-backed pointer variable: the object address is the word in its block.
                if let Some(addr) = env.vals.get(v) {
                    if let Some(word) = self.const_heap_get(env, *addr) { return Some(word); }
                    return Some(*addr);
                }
                None
            }
            Expr::Index(base, idx) => {
                let i = self.eval_const_ast(idx, env, depth + 1)?;
                if i < 0 { return None; }
                // `arr[i]` of a constexpr array of struct addresses (`new T[n]` / `T* p = new T()`).
                if let Expr::Var(v) = &**base {
                    if let Some(arr) = env.arrays.get(v) {
                        // A single-element array holding an object address is a struct pointer.
                        if arr.len() == 1 && i == 0 && env.objs.borrow().contains_key(&arr[0]) {
                            return Some(arr[0]);
                        }
                        if arr.len() > 1 || i != 0 {
                            return arr.get(i as usize).copied();
                        }
                    }
                }
                if let Some(base_addr) = self.const_ptr_base_addr(base, env, depth + 1) {
                    // struct-pointer box: block[0] holds the object address; `p + i` advances it.
                    let a = base_addr.wrapping_add(i);
                    if let Some(word) = self.const_heap_get(env, a) { return Some(word); }
                    return Some(a);
                }
                if i != 0 { return None; }
                self.const_ptr_addr(base, env, depth + 1)
            }
            Expr::Call(n, args) if (n == "__addr_of" || n == "__ptr_from" || n == "__ptr_alias" || n == "__ref_bind") && !args.is_empty() => {
                self.const_ptr_addr(args.last()?, env, depth + 1)
            }
            Expr::Call(n, _) if n.starts_with("__new_") || n.starts_with("__heap_new_") => self.eval_const_ast(e, env, depth + 1),
            // Pointer field (`a->next`): the field value is the pointee address id.
            Expr::Field(_, _) | Expr::Call(_, _) if matches!(e, Expr::Field(..)) || matches!(e, Expr::Call(n, _) if n == "__arrow") => self.eval_const_ast(e, env, depth + 1),
            _ => None,
        }
    }
    /// Materialize a local constexpr array into a heap block (cached in `ptr_vals`) so it can be
    /// addressed by pointers/indexing uniformly, returning the block's base address.
    fn materialize_array(&self, env: &MetaEnv, name: &str) -> Option<i64> {
        if let Some((addr, _)) = env.ptr_vals.borrow().get(name) { return Some(*addr); }
        let arr = env.arrays.get(name)?.clone();
        let base = env.alloc_block(arr.len());
        env.heap.borrow_mut().insert(base, arr);
        env.ptr_vals.borrow_mut().insert(name.to_string(), (base, 0));
        Some(base)
    }
    /// Base heap address denoted by a pointer expression (`p` -> block address, `p + k` -> +k).
    fn const_ptr_base_addr(&mut self, e: &Expr, env: &MetaEnv, depth: usize) -> Option<i64> {
        match e {
            Expr::Var(v) => {
                // Follow constexpr pointer aliases (`int* q = p`).
                let mut name = v.as_str();
                for _ in 0..16 {
                    match env.aliases.get(name) { Some(nx) if nx != name => name = nx.as_str(), _ => break }
                }
                if env.ptrs.get(name).copied().unwrap_or(false) || env.ptrs.get(v).copied().unwrap_or(false) {
                    if let Some(a) = env.vals.get(name).copied().or_else(|| env.vals.get(v).copied()) { return Some(a); }
                }
                if env.arrays.contains_key(name) { return self.materialize_array(env, name); }
                if env.arrays.contains_key(v) { return self.materialize_array(env, v); }
                None
            }
            Expr::Bin(op @ (BinOp::Add | BinOp::Sub), a, k) => {
                let base = self.const_ptr_base_addr(a, env, depth + 1)?;
                let kv = self.eval_const_ast(k, env, depth + 1)?;
                Some(if matches!(op, BinOp::Add) { base.wrapping_add(kv) } else { base.wrapping_sub(kv) })
            }
            Expr::Call(n, args) if (n == "__addr_of" || n == "__ptr_from" || n == "__ptr_alias" || n == "__ref_bind") && !args.is_empty() => {
                self.const_ptr_base_addr(args.last()?, env, depth + 1)
            }
            _ => None,
        }
    }

    /// Resolve a constexpr expression to the address id of the cell it denotes (for `*p = v`).
    /// A pointer box (`let p = __ptr_alias("int", [init])` / `let p = [init]`) holds a heap cell;
    /// an array local resolves to a synthetic id derived from `heap`? Instead: for pointer-box
    /// scalar writes we mutate `arrays[v][0]` directly, and for heap addresses we mutate `heap`.
    fn const_ptr_target(&mut self, e: &Expr, env: &MetaEnv, depth: usize) -> Option<(Option<String>, i64)> {
        // Returns (Some(var_name) if the pointer value is a local array/box, else None for heap id)
        if let Expr::Var(v) = e {
            if env.arrays.get(v).map(|a| a.len() == 1).unwrap_or(false) { return Some((Some(v.clone()), 0)); }
            if let Some(arr) = env.arrays.get(v) { if arr.len() > 1 { return Some((Some(v.clone()), 0)); } }
        }
        let addr = self.const_ptr_addr(e, env, depth + 1)?;
        Some((None, addr))
    }

    /// AST-level constant evaluation (used inside template bodies and constexpr functions).
    fn eval_const_ast(&mut self, e: &Expr, env: &MetaEnv, depth: usize) -> Option<i64> {
        if depth > 1024 { return None; }
        let ev = |p: &mut Self, x: &Expr, env: &MetaEnv| p.eval_const_ast(x, env, depth + 1);
        match e {
            Expr::Int(n) => Some(*n),
            Expr::Bool(b) => Some(if *b { 1 } else { 0 }),
            Expr::Neg(a) => Some(-ev(self, a, env)?),
            Expr::Not(a) => Some(if ev(self, a, env)? == 0 { 1 } else { 0 }),
            Expr::Var(n) => {
                if let Some(v) = env.vals.get(n) { return Some(*v); }
                // A boxed pointer variable (`P* p = new P()` lowered to `let p = [P()]`) evaluates
                // to the object/array address it holds when used as a value (`a->next = b`).
                if let Some(arr) = env.arrays.get(n) {
                    if arr.len() == 1 { return Some(arr[0]); }
                }
                if let Some(v) = env.types.get(n) { let _ = v; return None; }
                // A concept-id used as a boolean value (`if constexpr (Integral<T>)`,
                // `static_assert(Integral<T>)`, `Integral<T> ? a : b`).
                if let Some(lt) = n.find('<') {
                    if n.ends_with('>') {
                        let base = &n[..lt];
                        if self.concepts.contains_key(base) {
                            let inner = &n[lt + 1..n.len() - 1];
                            let ty = self.resolve_meta_type_tokens(&tokenize_simple(inner), env, depth + 1).unwrap_or_else(|| String::from(inner));
                            return Some(if self.concept_satisfied(base, &ty, depth + 1) { 1 } else { 0 });
                        }
                    }
                }
                if self.meta_consts.contains_key(n) { return self.eval_global_const(n, depth + 1); }
                if let Some((_, v)) = self.enums.iter().find(|(n2, _)| n2 == n) { return Some(*v); }
                None
            }
            Expr::Bin(op, a, b) => {
                // short-circuit
                if matches!(op, BinOp::And) { let x = ev(self, a, env)?; if x == 0 { return Some(0); } return Some(if ev(self, b, env)? != 0 { 1 } else { 0 }); }
                if matches!(op, BinOp::Or) { let x = ev(self, a, env)?; if x != 0 { return Some(1); } return Some(if ev(self, b, env)? != 0 { 1 } else { 0 }); }
                // Pointer arithmetic: `p + k` / `p - k` on a pointer-valued expression.
                if matches!(op, BinOp::Add | BinOp::Sub) {
                    if let Some(base) = self.const_ptr_base_addr(a, env, depth + 1) {
                        let k = ev(self, b, env)?;
                        return Some(if matches!(op, BinOp::Add) { base.wrapping_add(k) } else { base.wrapping_sub(k) });
                    }
                }
                // Pointer comparison: compare effective base addresses (0 = null pointer).
                if matches!(op, BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge) {
                    let pa = self.const_ptr_base_addr(a, env, depth + 1);
                    let pb = self.const_ptr_base_addr(b, env, depth + 1);
                    if pa.is_some() || pb.is_some() {
                        let xa = pa.unwrap_or_else(|| ev(self, a, env).unwrap_or(0));
                        let yb = pb.unwrap_or_else(|| ev(self, b, env).unwrap_or(0));
                        return Some(match op {
                            BinOp::Eq => if xa == yb { 1 } else { 0 }, BinOp::Ne => if xa != yb { 1 } else { 0 },
                            BinOp::Lt => if xa < yb { 1 } else { 0 }, BinOp::Gt => if xa > yb { 1 } else { 0 },
                            BinOp::Le => if xa <= yb { 1 } else { 0 }, BinOp::Ge => if xa >= yb { 1 } else { 0 },
                            _ => 0,
                        });
                    }
                }
                let x = ev(self, a, env)?; let y = ev(self, b, env)?;
                Some(match op {
                    BinOp::Add => x.wrapping_add(y), BinOp::Sub => x.wrapping_sub(y), BinOp::Mul => x.wrapping_mul(y),
                    BinOp::Div => { if y == 0 { return None; } x / y }, BinOp::Mod => { if y == 0 { return None; } x % y },
                    BinOp::Eq => if x == y { 1 } else { 0 }, BinOp::Ne => if x != y { 1 } else { 0 },
                    BinOp::Lt => if x < y { 1 } else { 0 }, BinOp::Gt => if x > y { 1 } else { 0 },
                    BinOp::Le => if x <= y { 1 } else { 0 }, BinOp::Ge => if x >= y { 1 } else { 0 },
                    BinOp::BitAnd => x & y, BinOp::BitOr => x | y, BinOp::BitXor => x ^ y,
                    BinOp::Shl => x.wrapping_shl(y as u32), BinOp::Shr => x.wrapping_shr(y as u32),
                    _ => return None,
                })
            }
            Expr::Call(n, args) if n == "__ternary" && args.len() == 3 => {
                Some(if ev(self, &args[0], env)? != 0 { ev(self, &args[1], env)? } else { ev(self, &args[2], env)? })
            }
            Expr::Field(a, f) => {
                // Constexpr struct field read (`p.x`, or `p[0].x` after pointer lowering).
                let addr = self.const_ptr_addr(a, env, depth + 1)?;
                let obj = env.objs.borrow();
                let o = obj.get(&addr)?;
                o.fields.get(f).copied().or(Some(0))
            }
            Expr::Call(n, args) if n == "__arrow" && args.len() == 2 => {
                let addr = self.const_ptr_addr(&args[0], env, depth + 1)?;
                let obj = env.objs.borrow();
                let o = obj.get(&addr)?;
                let f = if let Expr::Str(s) = &args[1] { s.clone() } else { return None };
                o.fields.get(&f).copied().or(Some(0))
            }
            Expr::Call(n, args) if (n == "__addr_of" || n == "__ptr_from" || n == "__ptr_alias" || n == "__ref_bind") && !args.is_empty() => {
                let inner = args.last()?;
                if let Expr::Var(v) = inner {
                    if let Some(arr) = env.arrays.get(v) {
                        if arr.len() == 1 { return Some(arr[0]); }
                    }
                }
                self.const_ptr_addr(inner, env, depth + 1)
            }
            Expr::Call(n, args) if n == "__ptr_new" && args.len() == 1 => {
                // `new int(v)` / `new int` in constexpr: a one-word heap cell.
                let v = ev(self, &args[0], env)?;
                let addr = env.alloc_block(1);
                env.heap.borrow_mut().insert(addr, alloc::vec![v]);
                Some(addr)
            }
            Expr::Call(n, args) if n == "__ptr_alias" && args.len() == 2 => {
                let target = &args[1];
                if let Expr::Var(src) = target {
                    // Alias to an existing pointer variable: its base address.
                    if let Some((base, off)) = env.ptr_vals.borrow().get(src).copied() {
                        return Some(base.wrapping_add(off));
                    }
                }
                if let Expr::List(xs) = target {
                    let mut vals = Vec::new();
                    for x in xs { vals.push(ev(self, x, env)?); }
                    let base = env.alloc_block(vals.len());
                    env.heap.borrow_mut().insert(base, vals);
                    return Some(base);
                }
                self.const_ptr_base_addr(target, env, depth + 1).or_else(|| ev(self, target, env))
            }
            Expr::Call(n, args) if n == "__arr_new" && args.len() == 1 => {
                // `new int[n]` in constexpr: a zeroed heap block; pointer value = its address.
                let n = ev(self, &args[0], env)?;
                let len = n.max(0) as usize;
                let addr = env.alloc_block(len);
                env.heap.borrow_mut().insert(addr, alloc::vec![0i64; len]);
                Some(addr)
            }
            Expr::Call(n, args) if n == "__deref" && args.len() == 1 => {
                // `*p`: a boxed integer pointer variable reads its word; a struct pointer
                // variable (`let p = [P()]`) evaluates to the object address itself.
                if let Expr::Var(v) = &args[0] {
                    if let Some(arr) = env.arrays.get(v) {
                        if arr.len() == 1 { return Some(arr[0]); }
                    }
                }
                let pv = self.const_ptr_base_addr(&args[0], env, depth + 1).or_else(|| ev(self, &args[0], env))?;
                if let Some(w) = self.const_heap_get(env, pv) { return Some(w); }
                None
            }
            Expr::Call(n, _) if n == "__delete" => Some(0),
            Expr::Index(a, i) => {
                let idx = ev(self, i, env)?;
                if idx < 0 { return None; }
                // Pointer/array addressing: effective base address + index (linear heap model).
                if let Some(base) = self.const_ptr_base_addr(a, env, depth + 1) {
                    if let Some(w) = self.const_heap_get(env, base.wrapping_add(idx)) { return Some(w); }
                    // A single struct object stored at `base` (not in the word heap): `a->x` style
                    // element access maps `base + idx` to the object arena entry for idx == 0.
                    if idx == 0 && env.objs.borrow().contains_key(&base) { return Some(base); }
                    return None;
                }
                if let Expr::Var(name0) = &**a {
                    let name = env.aliases.get(name0).unwrap_or(name0);
                    let arr = env.arrays.get(name)?;
                    return arr.get(idx as usize).copied();
                }
                None
            }
            Expr::List(_) => None,
            Expr::Call(n, args) if n == "__sizeof" => {
                if let Some(Expr::Str(t)) = args.first() { return Some(self.sizeof_text(t, env, depth + 1)); }
                None
            }
            Expr::Call(n, args) if n == "__sizeof_pack" => {
                if let Some(Expr::Str(t)) = args.first() {
                    let cnt = env.type_packs.get(t).map(|v| v.len()).or_else(|| env.packs.get(t).map(|v| v.len())).unwrap_or(0) as i64;
                    return Some(cnt);
                }
                None
            }
            Expr::Call(n, args) if n == "__tmpl_static" => {
                if args.len() == 2 {
                    if let Expr::Str(member) = &args[1] {
                        let (base, targs) = self.class_expr_parts(&args[0], env, depth + 1)?;
                        return self.eval_class_const(&base, &targs, member, depth + 1);
                    }
                }
                None
            }
            Expr::Call(n, args) if n == "__meta_static" => {
                if args.len() == 2 {
                    if let Expr::Str(member) = &args[1] {
                        let (base, targs) = self.class_expr_parts(&args[0], env, depth + 1)?;
                        return self.eval_class_const(&base, &targs, member, depth + 1);
                    }
                }
                None
            }
            Expr::Call(n, args) if n == "__if_constexpr" => { if let Some(a) = args.first() { ev(self, a, env) } else { None } }
            Expr::Call(n, args) if n.starts_with("__new_") || n.starts_with("__heap_new_") => {
                // Constexpr struct construction: allocate an object; positional args initialize
                // fields in declaration order, then a constexpr constructor runs if present.
                let cls = n.strip_prefix("__heap_new_").or_else(|| n.strip_prefix("__new_"))?.to_string();
                let addr = env.alloc_addr();
                let mut fields = alloc::collections::BTreeMap::new();
                let fnames: Vec<String> = self.meta_classes.iter().find(|mc| mc.base == cls && mc.params.is_empty())
                    .map(|mc| mc.sd.fields.iter().map(|(f, _)| f.clone()).collect())
                    .or_else(|| self.struct_field_types.get(&cls).map(|fs| fs.iter().map(|(f, _)| f.clone()).collect()))
                    .unwrap_or_default();
                let mut argvals = Vec::new();
                for a in args { argvals.push(ev(self, a, env)?); }
                if !fnames.is_empty() && argvals.len() == fnames.len() && !self.const_funcs.contains_key(&alloc::format!("{}.__ctor", cls)) {
                    for (f, v) in fnames.iter().zip(argvals.iter()) { fields.insert(f.clone(), *v); }
                    env.objs.borrow_mut().insert(addr, MetaObj { cls, fields });
                    return Some(addr);
                }
                env.objs.borrow_mut().insert(addr, MetaObj { cls: cls.clone(), fields });
                // Field initializers and a constexpr constructor on the struct definition.
                if let Some(sd) = self.const_struct_defs.get(&cls).cloned() {
                    let mut menv = env.clone();
                    menv.vals.insert(String::from("this"), addr);
                    let prev_ce = core::mem::replace(&mut self.cur_consteval, true);
                    if let Some(fi) = sd.methods.iter().find(|m| m.name == "__fieldinit") {
                        let _ = self.eval_stmts_const(&fi.body.clone(), &mut menv, depth + 1);
                    }
                    if let Some(ct) = sd.methods.iter().find(|m| m.name == "__ctor" && m.params.len() == argvals.len()) {
                        for (i, (pn, _)) in ct.params.iter().enumerate() { menv.vals.insert(pn.clone(), argvals[i]); }
                        let _ = self.eval_stmts_const(&ct.body.clone(), &mut menv, depth + 1);
                    }
                    self.cur_consteval = prev_ce;
                }
                Some(addr)
            }
            Expr::Call(n, _) if n == "__if_consteval" => Some(if self.cur_consteval { 1 } else { 0 }),
            Expr::Call(n, args) if n == "__tmpl_call" => {
                if args.len() == 3 {
                    let base = if let Expr::Str(b) = &args[0] { b.clone() } else { return None };
                    let targs = if let Expr::List(ts) = &args[1] {
                        let mut out = Vec::new();
                        for t in ts { out.push(self.eval_targ_expr(t, env, depth + 1)?); }
                        Some(out)
                    } else { None };
                    let cargs = if let Expr::List(ca) = &args[2] { ca.clone() } else { return None };
                    let mut vals = Vec::new();
                    for a in &cargs { vals.push(ev(self, a, env)?); }
                    let targs2 = match targs { Some(t) if !t.is_empty() => t, _ => self.deduce_const_targs(&base, &vals, env, depth + 1)? };
                    return self.eval_meta_call_const(&base, &targs2, &vals, depth + 1);
                }
                None
            }
            Expr::Call(n, args) => {
                // User-defined literal suffix (`5_k` tokenized as `__udl__k(5)`): dispatch to the
                // `operator""_k` function.
                let is_str_udl = n.starts_with("__udls_");
                let n = if let Some(suffix) = n.strip_prefix("__udls_") {
                    alloc::format!("operator\"\"{}{}", if suffix.starts_with('_') { "" } else { "_" }, suffix)
                } else if let Some(suffix) = n.strip_prefix("__udl_") {
                    alloc::format!("operator\"\"{}{}", if suffix.starts_with('_') { "" } else { "_" }, suffix)
                } else { n.clone() };
                let n = &n;
                // Char/value-pack literal-operator template in a constant context
                // (`template<char... Cs> constexpr operator""_cnt()`): instantiate with the
                // literal's characters and evaluate the generated function. Checked before the
                // argument-evaluation loop because string literals have no numeric value.
                if n.starts_with("operator\"\"") && !args.is_empty() && args.len() <= 2 {
                    let lit: Option<Vec<u8>> = match &args[0] {
                        Expr::Str(st) => Some(st.as_bytes().to_vec()),
                        Expr::Int(num) => Some(alloc::format!("{}", num).into_bytes()),
                        _ => None,
                    };
                    if let Some(bytes) = lit {
                        if let Some(m) = self.valpack_udl_mangled(n, &bytes, depth + 1) {
                            let prev_arena = self.const_arena.borrow_mut().replace(ConstArena { heap: env.heap.clone(), objs: env.objs.clone(), ptr_vals: env.ptr_vals.clone(), ptr_names: env.ptr_names.clone() });
                            let r = self.eval_named_func_const(&m, &[], depth + 1);
                            *self.const_arena.borrow_mut() = prev_arena;
                            return r;
                        }
                    }
                }
                // builtins
                let mut vals = Vec::new();
                // Array arguments (`sum(a, 3)` where `a` is a local array): pass the array as a
                // synthetic const-heap address (copy-in / copy-out around the call) so the callee
                // can index through its pointer parameter.
                let mut arr_args: Vec<(usize, String, i64)> = Vec::new();
                // String literal arguments to a constexpr function whose parameter is a pointer
                // (`const char*`): place the bytes in the const heap and pass the base address so
                // pointer indexing (`s[n-1]`, `s[0]`) works during constant evaluation.
                let str_ptr_params: Vec<bool> = self.const_funcs.get(n).map(|f| {
                    let pk = self.func_ptr_kinds.get(n).cloned().unwrap_or_default();
                    f.params.iter().map(|(pn, _)| pk.get(pn).copied().unwrap_or(0) > 0).collect()
                }).unwrap_or_default();
                let mut str_skipped: Vec<bool> = alloc::vec![false; args.len()];
                for (ai, a) in args.iter().enumerate() {
                    if let Expr::Str(st) = a {
                        if str_ptr_params.get(ai).copied().unwrap_or(false) {
                            let bytes: Vec<i64> = st.bytes().map(|x| x as i64).chain(core::iter::once(0)).collect();
                            let addr = env.alloc_block(bytes.len());
                            env.heap.borrow_mut().insert(addr, bytes);
                            self.const_heap_pool.borrow_mut().insert(addr, env.heap.borrow().get(&addr).cloned().unwrap_or_default());
                            str_skipped[ai] = true;
                            vals.push(addr);
                        }
                    }
                }
                for (ai, a) in args.iter().enumerate() {
                    if str_skipped[ai] {
                        // Suffix string literal `"lit"_s` passes `(const char*, size_t)`; the
                        // tokenizer emits only the literal, so append its byte length here.
                        if is_str_udl && args.len() == 1 {
                            if let Expr::Str(st) = a { vals.push(st.len() as i64); }
                        }
                        continue;
                    }
                    let _ = ai;
                    if let Expr::Var(v) = a {
                        // `a` is a local array in `env.arrays` but the callee expects a pointer:
                        // when the expression is NOT a known array parameter (not in vals), pass a
                        // synthetic const-heap address of a copy of the elements.
                        if !env.vals.contains_key(v) {
                            if let Some(arr) = env.arrays.get(v) {
                                let addr = env.alloc_addr();
                                env.heap.borrow_mut().insert(addr, arr.clone());
                                self.const_heap_pool.borrow_mut().insert(addr, arr.clone());
                                arr_args.push((vals.len(), v.clone(), addr));
                                vals.push(addr);
                                continue;
                            }
                        }
                    }
                    vals.push(ev(self, a, env)?);
                }
                match n.as_str() {
                    "__ternary" if vals.len() == 3 => return Some(if vals[0] != 0 { vals[1] } else { vals[2] }),
                    "min" if vals.len() == 2 => return Some(vals[0].min(vals[1])),
                    "max" if vals.len() == 2 => return Some(vals[0].max(vals[1])),
                    "abs" if vals.len() == 1 => return Some(vals[0].abs()),
                    _ => {}
                }
                // user constexpr function / generated meta function: callee shares this env's
                // heap/object arenas so allocations and returned pointers are visible afterwards.
                let prev_arena = self.const_arena.borrow_mut().replace(ConstArena { heap: env.heap.clone(), objs: env.objs.clone(), ptr_vals: env.ptr_vals.clone(), ptr_names: env.ptr_names.clone() });
                let r = self.eval_named_func_const(n, &vals, depth + 1);
                *self.const_arena.borrow_mut() = prev_arena;
                // Copy-out: record mutated array arguments for the caller's env (applied after
                // the enclosing statement so the caller observes the updates).
                if !arr_args.is_empty() {
                    let heap = env.heap.borrow();
                    for (_i, v, addr) in arr_args {
                        if let Some(block) = heap.get(&addr) { self.arr_writeback.push((v, block.clone())); }
                    }
                }
                r
            }
            _ => None,
        }
    }

    /// Deduce template arguments for a const-context call with value parameters only.
    fn deduce_const_targs(&mut self, base: &str, vals: &[i64], env: &MetaEnv, depth: usize) -> Option<Vec<TArg>> {
        let _ = env;
        // find a meta function candidate whose header params are all value params of matching arity
        let mut best: Option<(usize, Vec<TArg>)> = None;
        for mf in &self.meta_funcs {
            if mf.func.name != base { continue; }
            if mf.func.params.len() != vals.len() { continue; }
            let mut targs = Vec::new();
            let mut ok = true;
            let mut score = 0usize;
            let mut local = MetaEnv::new();
            for (i, p) in mf.pattern.iter().enumerate() {
                match p {
                    Pat::AnyVal(n) => {
                        if let Some(old) = local.vals.get(n) {
                            if *old != vals[i] { ok = false; break; }
                        }
                        local.vals.insert(n.clone(), vals[i]);
                        targs.push(TArg::Val(vals[i]));
                    }
                    Pat::ExactVal(v) => { if *v != vals[i] { ok = false; break; } targs.push(TArg::Val(vals[i])); score += 2; }
                    Pat::BoolVal(n) => { local.vals.insert(n.clone(), vals[i]); targs.push(TArg::Val(vals[i])); }
                    Pat::AnyType(_) | Pat::PtrType(_) | Pat::ExactType(_) => { ok = false; break; }
                    Pat::ExprPat(_) => { ok = false; break; }
                    Pat::PackAny(_) => { ok = false; break; }
                }
            }
            if !ok { continue; }
            if best.as_ref().map(|(s, _)| score > *s).unwrap_or(true) { best = Some((score, targs)); }
        }
        let _ = depth;
        best.map(|(_, t)| t)
    }

    fn eval_named_func_const(&mut self, name: &str, vals: &[i64], depth: usize) -> Option<i64> {
        if depth > 1024 { return None; }
        // generated meta function or constexpr function or template instance
        let f = self.generated_funcs.iter().find(|f| f.name == name).cloned()
            .or_else(|| self.const_funcs.get(name).cloned());
        if let Some(f) = f {
            let mut env = MetaEnv::new();
            if let Some(ar) = self.const_arena.borrow().clone() {
                env.heap = ar.heap; env.objs = ar.objs; env.ptr_vals = ar.ptr_vals; env.ptr_names = ar.ptr_names;
            }
            let pk = self.func_ptr_kinds.get(name).cloned().unwrap_or_default();
            for (i, (pn, _)) in f.params.iter().enumerate() {
                env.vals.insert(pn.clone(), *vals.get(i).unwrap_or(&0));
                if pk.get(pn).copied().unwrap_or(0) > 0 { env.ptrs.insert(pn.clone(), true); }
            }
            // Heap/object arenas are Rc-shared with the caller (`MetaEnv`), so callee
            // allocations and mutations (including returned heap pointers) are visible to it.
            let body = f.body.clone();
            // A `consteval` function is always evaluated in a constant context (`if consteval`).
            let prev_ce = core::mem::replace(&mut self.cur_consteval, self.consteval_funcs.contains(name));
            let r = self.eval_stmts_const(&body, &mut env, depth + 1);
            self.cur_consteval = prev_ce;
            if let Ok(Some(v)) = r { return Some(v); }
        }
        None
    }

    fn flush_arr_writeback(&mut self, env: &mut MetaEnv) {
        let wb = core::mem::take(&mut self.arr_writeback);
        for (name, block) in wb { env.arrays.insert(name, block); }
    }

    fn eval_stmts_const(&mut self, body: &[Stmt], env: &mut MetaEnv, depth: usize) -> Result<Option<i64>, ()> {
        if depth > 1024 { return Err(()); }
        for st in body {
            let r = self.eval_stmt_const(st, env, depth);
            self.flush_arr_writeback(env);
            if let Some(v) = r? { return Ok(Some(v)); }
        }
        Ok(None)
    }

    fn eval_stmt_const(&mut self, st: &Stmt, env: &mut MetaEnv, depth: usize) -> Result<Option<i64>, ()> {
            match st {
                Stmt::Let(n, _, Expr::List(xs)) => {
                    let mut vals = Vec::new();
                    for x in xs { vals.push(self.eval_const_ast(x, env, depth + 1).ok_or(())?); }
                    env.arrays.insert(n.clone(), vals);
                }
                Stmt::Let(n, _, Expr::Call(cn, a)) if cn == "__arr_new" => {
                    let len = self.eval_const_ast(a.first().ok_or(())?, env, depth + 1).ok_or(())?.max(0) as usize;
                    env.arrays.insert(n.clone(), alloc::vec![0i64; len]);
                }
                Stmt::Let(n, _, Expr::Call(cn, a)) if cn == "__ptr_new" => {
                    let init = self.eval_const_ast(a.first().ok_or(())?, env, depth + 1).ok_or(())?;
                    let base = env.alloc_block(1);
                    env.heap.borrow_mut().insert(base, alloc::vec![init]);
                    env.vals.insert(n.clone(), base);
                    env.ptrs.insert(n.clone(), true);
                }
                Stmt::Let(n, _, Expr::Call(cn, a)) if cn == "__arr_new_obj" && a.len() == 2 => {
                    // `new T[n]` in constexpr: n zeroed struct objects; the pointer variable holds
                    // the heap array (array of address ids).
                    let cls = if let Expr::Str(s) = &a[0] { s.clone() } else { String::from("") };
                    let len = self.eval_const_ast(&a[1], env, depth + 1).ok_or(())?.max(0) as usize;
                    let mut addrs = Vec::new();
                    for _ in 0..len {
                        let addr = env.alloc_addr();
                        env.objs.borrow_mut().insert(addr, MetaObj { cls: cls.clone(), fields: alloc::collections::BTreeMap::new() });
                        addrs.push(addr);
                    }
                    env.arrays.insert(n.clone(), addrs);
                }
                Stmt::Let(n, _, Expr::Call(cn, a)) if cn == "__addr_of" && a.len() == 1 => {
                    if let Expr::List(xs) = &a[0] {
                        let mut vals = Vec::new();
                        for x in xs { vals.push(self.eval_const_ast(x, env, depth + 1).ok_or(())?); }
                        env.arrays.insert(n.clone(), vals);
                    } else {
                        // Address-of a local: materialize the target as a one-word block and point
                        // the new variable at it.
                        let v = self.eval_const_ast(&a[0], env, depth + 1).ok_or(())?;
                        let base = env.alloc_block(1);
                        env.heap.borrow_mut().insert(base, alloc::vec![v]);
                        env.vals.insert(n.clone(), base);
                        env.ptrs.insert(n.clone(), true);
                    }
                }
                Stmt::Let(n, _, Expr::Call(cn, a)) if (cn == "__ptr_alias" || cn == "__ptr_from") && a.len() == 2 => {
                    // `let p = __ptr_alias("int", <target>)`: if the target is a literal box `[init]`
                    // keep it as a 1-element array (so `*p`/`p[0]` read/write the cell); if it is an
                    // array name record the alias; if it is a pointer expression record its address.
                    let target = &a[1];
                    if let Expr::Call(cn2, ca2) = target {
                        if cn2 == "__arr_new" {
                            let len = self.eval_const_ast(ca2.first().ok_or(())?, env, depth + 1).ok_or(())?.max(0) as usize;
                            let base = env.alloc_block(len);
                            env.heap.borrow_mut().insert(base, alloc::vec![0i64; len]);
                            env.vals.insert(n.clone(), base);
                            env.ptrs.insert(n.clone(), true);
                            return Ok(None);
                        }
                        if cn2 == "__arr_new_obj" && ca2.len() == 2 {
                            let cls = if let Expr::Str(s) = &ca2[0] { s.clone() } else { String::from("") };
                            let len = self.eval_const_ast(&ca2[1], env, depth + 1).ok_or(())?.max(0) as usize;
                            let mut addrs = Vec::new();
                            for _ in 0..len {
                                let addr = env.alloc_addr();
                                env.objs.borrow_mut().insert(addr, MetaObj { cls: cls.clone(), fields: alloc::collections::BTreeMap::new() });
                                addrs.push(addr);
                            }
                            env.arrays.insert(n.clone(), addrs);
                            return Ok(None);
                        }
                    }
                    if let Expr::List(xs) = target {
                        let mut vals = Vec::new();
                        for x in xs { vals.push(self.eval_const_ast(x, env, depth + 1).ok_or(())?); }
                        // Boxed pointer (`new int(v)` / `new P(...)` lowered to `[init]`): the
                        // pointer variable holds a heap block containing the boxed value(s).
                        let base = env.alloc_block(vals.len());
                        env.heap.borrow_mut().insert(base, vals);
                        env.vals.insert(n.clone(), base);
                        env.ptrs.insert(n.clone(), true);
                    } else if let Expr::Var(src) = target {
                        if env.arrays.contains_key(src) || env.aliases.contains_key(src) {
                            let canon = env.aliases.get(src).cloned().unwrap_or_else(|| src.clone());
                            env.aliases.insert(n.clone(), canon);
                            env.ptrs.insert(n.clone(), true);
                        } else {
                            let v = self.eval_const_ast(target, env, depth + 1).ok_or(())?;
                            env.vals.insert(n.clone(), v);
                            if env.ptrs.get(src).copied().unwrap_or(false) { env.ptrs.insert(n.clone(), true); }
                        }
                    } else {
                        let v = self.eval_const_ast(target, env, depth + 1).ok_or(())?;
                        env.vals.insert(n.clone(), v);
                        env.ptrs.insert(n.clone(), true);
                    }
                }
                Stmt::Let(n, _, Expr::Var(src)) if env.arrays.contains_key(src) || env.aliases.contains_key(src) => {
                    let canon = env.aliases.get(src).cloned().unwrap_or_else(|| src.clone());
                    env.aliases.insert(n.clone(), canon);
                    env.ptrs.insert(n.clone(), true);
                }

                Stmt::Let(n, _, e) => {
                    let was_ptr = env.ptrs.get(n.as_str()).copied().unwrap_or(false);
                    let v = self.eval_const_ast(e, env, depth + 1).ok_or(())?;
                    env.vals.insert(n.clone(), v);
                    // `int* p = nullptr` (literal 0 pointer): type comes from the pointer alias
                    // marker when present; plain `int* p` pointer variables are marked by the
                    // caller's local type info (self.ptr_vars).
                    if was_ptr || self.ptr_vars.contains(n.as_str()) { env.ptrs.insert(n.clone(), true); }
                }
                Stmt::Assign(n, e) => {
                    // Pointer reassignment with a boxed allocation (`p = new int(5)` lowered to
                    // `p = [5]`): allocate a fresh heap cell and point `p` at it.
                    if let Expr::List(xs) = e {
                        if xs.len() == 1 && self.ptr_vars.contains(n.as_str()) {
                            let v = self.eval_const_ast(&xs[0], env, depth + 1).ok_or(())?;
                            let base = env.alloc_block(1);
                            env.heap.borrow_mut().insert(base, alloc::vec![v]);
                            env.vals.insert(n.clone(), base);
                            env.ptrs.insert(n.clone(), true);
                            return Ok(None);
                        }
                    }
                    let v = self.eval_const_ast(e, env, depth + 1).ok_or(())?;
                    env.vals.insert(n.clone(), v);
                    if self.ptr_vars.contains(n.as_str()) { env.ptrs.insert(n.clone(), true); }
                }
                Stmt::IndexAssign(a, i, v) => {
                    let idx = self.eval_const_ast(i, env, depth + 1).ok_or(())?;
                    let val = self.eval_const_ast(v, env, depth + 1).ok_or(())?;
                    if idx < 0 { return Err(()); }
                    // Pointer / array addressing in the linear const heap.
                    if let Some(base) = self.const_ptr_base_addr(a, env, depth + 1) {
                            if self.const_heap_set(env, base.wrapping_add(idx), val) { return Ok(None); }
                        return Err(());
                    }
                    if let Expr::Var(name0) = a {
                        let canon = env.aliases.get(name0).cloned().unwrap_or_else(|| name0.clone());
                        let arr = env.arrays.get_mut(&canon).ok_or(())?;
                        let u = idx as usize;
                        if u >= arr.len() { arr.resize(u + 1, 0); }
                        arr[u] = val;
                    } else { return Err(()); }
                }
                Stmt::FieldAssign(a, f, v) => {
                    let val = self.eval_const_ast(v, env, depth + 1).ok_or(())?;
                    let addr = self.const_ptr_addr(a, env, depth + 1).ok_or(())?;
                    let mut objs = env.objs.borrow_mut();
                    let obj = objs.get_mut(&addr).ok_or(())?;
                    obj.fields.insert(f.clone(), val);
                }
                Stmt::ExprStmt(Expr::Call(cn, a)) if cn == "__deref_set" && a.len() == 2 => {
                    // pointer-to-scalar write lowered to a box: handled by lower_pointers already.
                    let val = self.eval_const_ast(&a[1], env, depth + 1).ok_or(())?;
                    let _ = val;
                    return Err(());
                }
                Stmt::Return(e) => { let v = match self.eval_const_ast(e, env, depth + 1) { Some(v) => v, None => {  return Err(()); } };  return Ok(Some(v)); }
                Stmt::If(c, t, e) => {
                    let cv = self.eval_cond_const(c, env, depth + 1).ok_or(())?;
                    let r = if cv != 0 { self.eval_stmts_const(t, env, depth + 1)? } else { self.eval_stmts_const(e, env, depth + 1)? };
                    if r.is_some() { return Ok(r); }
                }
                Stmt::While(c, b) => {
                    let mut guard = 0;
                    while self.eval_cond_const(c, env, depth + 1).ok_or(())? != 0 {
                        guard += 1; if guard > 200000 { return Err(()); }
                        if let Some(v) = self.eval_stmts_const(b, env, depth + 1)? { return Ok(Some(v)); }
                    }
                }
                Stmt::Block(b) => { if let Some(v) = self.eval_stmts_const(b, env, depth + 1)? { return Ok(Some(v)); } }
                Stmt::ExprStmt(e) => { let _ = self.eval_const_ast(e, env, depth + 1); }
                Stmt::Break => {}
                _ => return Err(()),
            }
        Ok(None)
    }

    /// Constexpr condition evaluation: resolves pointer null checks and pointer comparisons via
    /// the linear const-heap address model before falling back to value evaluation.
    fn eval_cond_const(&mut self, e: &Expr, env: &MetaEnv, depth: usize) -> Option<i64> {
        match e {
            Expr::Not(a) => return Some(if self.eval_cond_const(a, env, depth + 1)? == 0 { 1 } else { 0 }),
            Expr::Bin(op @ (BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge), a, b) => {
                let pa = self.const_ptr_base_addr(a, env, depth + 1);
                let pb = self.const_ptr_base_addr(b, env, depth + 1);
                if pa.is_some() || pb.is_some() {
                    let xa = pa.unwrap_or_else(|| self.eval_const_ast(a, env, depth + 1).unwrap_or(0));
                    let yb = pb.unwrap_or_else(|| self.eval_const_ast(b, env, depth + 1).unwrap_or(0));
                    return Some(match op {
                        BinOp::Eq => if xa == yb { 1 } else { 0 }, BinOp::Ne => if xa != yb { 1 } else { 0 },
                        BinOp::Lt => if xa < yb { 1 } else { 0 }, BinOp::Gt => if xa > yb { 1 } else { 0 },
                        BinOp::Le => if xa <= yb { 1 } else { 0 }, BinOp::Ge => if xa >= yb { 1 } else { 0 },
                        _ => 0,
                    });
                }
            }
            Expr::Bin(BinOp::And, a, b) => {
                if self.eval_cond_const(a, env, depth + 1)? == 0 { return Some(0); }
                return Some(if self.eval_cond_const(b, env, depth + 1)? != 0 { 1 } else { 0 });
            }
            Expr::Bin(BinOp::Or, a, b) => {
                if self.eval_cond_const(a, env, depth + 1)? != 0 { return Some(1); }
                return Some(if self.eval_cond_const(b, env, depth + 1)? != 0 { 1 } else { 0 });
            }
            _ => {}
        }
        if let Some(p) = self.const_ptr_base_addr(e, env, depth + 1) {
            // A bound pointer (even to a zero value) is truthy; a null pointer is 0.
            return Some(if p != 0 { 1 } else { 0 });
        }
        self.eval_const_ast(e, env, depth + 1)
    }

    /// Evaluate a meta function template call in constant context.
    fn eval_meta_call_const(&mut self, base: &str, targs: &[TArg], vals: &[i64], depth: usize) -> Option<i64> {
        if depth > 1024 { return None; }
        let mangled = Self::meta_mangle(base, targs);
        let (m, env) = self.instantiate_meta_func_by_targs(base, Some(targs), vals.len(), &[], depth + 1)?;
        let _ = (mangled, env);
        self.eval_named_func_const(&m, vals, depth + 1)
    }

    /// Deduce a single non-pack parameter pattern from a call argument (used by the variadic
    /// deduction path). Returns false when the argument does not match.
    fn bind_deduced_pat(&mut self, pat: &Pat, a: &Expr, env: &mut MetaEnv, score: &mut usize, depth: usize) -> bool {
        match pat {
            Pat::AnyVal(n) | Pat::BoolVal(n) => {
                let v = match self.eval_const_ast(a, env, depth + 1) { Some(v) => v, None => return false };
                if let Some(old) = env.vals.get(n) { if *old != v { return false; } }
                env.vals.insert(n.clone(), v);
                true
            }
            Pat::ExactVal(v) => { if self.eval_const_ast(a, env, depth + 1) != Some(*v) { return false; } *score += 2; true }
            Pat::AnyType(n) => {
                let t = match self.deduce_expr_type(a, env) { Some(t) => t, None => return false };
                if let Some(old) = env.types.get(n) { if old != &t { return false; } }
                env.types.insert(n.clone(), t);
                true
            }
            Pat::ExactType(t) => {
                if self.deduce_expr_type(a, env).as_deref() != Some(t.as_str()) { return false; }
                *score += 2;
                true
            }
            Pat::PtrType(n) => {
                let t = match self.deduce_expr_type(a, env) { Some(t) => t, None => return false };
                let stem = match t.strip_suffix('*') { Some(s) => String::from(s), None => return false };
                if let Some(old) = env.types.get(n) { if old != &stem { return false; } }
                env.types.insert(n.clone(), stem);
                *score += 1;
                true
            }
            _ => false,
        }
    }

    /// Instantiate a meta function template given explicit template arguments (returns mangled
    /// name on success, None on SFINAE failure). `arg_exprs` may be empty for const contexts.
    fn instantiate_meta_func_by_targs(&mut self, base: &str, targs: Option<&[TArg]>, arity: usize, arg_exprs: &[Expr], depth: usize) -> Option<(String, MetaEnv)> {
        if depth > 768 { return None; }
        // Build candidate list: (score, is_spec, env, header, body_ast)
        let mut cands: Vec<Cand> = Vec::new();
        // explicit specializations first
        for (fname, pat, f, h) in self.meta_func_specs.clone() {
            if fname != base { continue; }
            if pat.len() != targs.map(|t| t.len()).unwrap_or(pat.len()) { continue; }
            let mut env = MetaEnv::new();
            let mut ok = true; let mut score = 1000usize;
            if let Some(ts) = targs {
                for (p, a) in pat.iter().zip(ts.iter()) {
                    if !pat_match(p, a, &mut env) { ok = false; break; }
                    score += pat_specificity(p);
                }
            }
            if !ok { continue; }
            cands.push(Cand { score, env, header: h, body: f.body.clone(), spec_name: Some(f.name.clone()), tmpl_params: Vec::new(), pack_types: Vec::new(), atoms: Vec::new() });
        }
        for mf in self.meta_funcs.clone() {
            if mf.func.name != base { continue; }
            // Template-parameter pattern: from the value/type template parameters themselves.
            // A variadic type parameter (`typename... Ts`) becomes `Pat::PackAny`.
            let mut tpat: Vec<Pat> = Vec::new();
            let mut has_pack = false;
            for tp in &mf.params {
                if tp.pack { has_pack = true; }
                tpat.push(if tp.pack { Pat::PackAny(tp.name.clone()) } else { match tp.kind {
                    TPKind::Type => Pat::AnyType(tp.name.clone()),
                    TPKind::Int => Pat::AnyVal(tp.name.clone()),
                    TPKind::Bool => Pat::BoolVal(tp.name.clone()),
                } });
            }
            let mut env = MetaEnv::new();
            let mut ok = true;
            let mut score = 0usize;
            if let Some(ts) = targs {
                if has_pack {
                    // Match fixed parameters, then bind the rest to the pack.
                    let mut ai = 0usize;
                    for (pi, p) in tpat.iter().enumerate() {
                        if let Pat::PackAny(n) = p {
                            let tp_kind = mf.params.get(pi).map(|tp| tp.kind).unwrap_or(TPKind::Type);
                            let mut pts: Vec<String> = Vec::new();
                            let is_valpack = mf.params.get(pi).map(|tp| tp.dtype.as_deref() == Some("char")).unwrap_or(false) || tp_kind != TPKind::Type;
                            if !is_valpack {
                                while ai < ts.len() {
                                    match &ts[ai] { TArg::Type(t) => pts.push(t.clone()), TArg::Val(v) => pts.push(alloc::format!("{}", v)) }
                                    ai += 1;
                                }
                                env.type_packs.insert(n.clone(), pts);
                            } else {
                                // Non-type parameter pack (`template<char... Cs>` / `int... Vs`):
                                // bind each value as a constant element variable (`Cs_0`, ...) so
                                // pack expansion (`sizeof...(Cs)`, folds) sees constant operands.
                                let mut names: Vec<String> = Vec::new();
                                while ai < ts.len() {
                                    if let TArg::Val(v) = ts[ai] {
                                        let vn = alloc::format!("{}_{}", n, names.len());
                                        env.vals.insert(vn.clone(), v);
                                        names.push(vn);
                                        pts.push(alloc::format!("{}", v));
                                    }
                                    ai += 1;
                                }
                                env.packs.insert(n.clone(), names);
                                env.type_packs.insert(n.clone(), pts);
                            }
                            continue;
                        }
                        if ai >= ts.len() { ok = false; break; }
                        let a = &ts[ai]; ai += 1;
                        if !pat_match(p, a, &mut env) { ok = false; break; }
                        score += pat_specificity(p);
                    }
                    if ai != ts.len() { ok = false; }
                } else {
                    if ts.len() != tpat.len() { continue; }
                    for (p, a) in tpat.iter().zip(ts.iter()) {
                        if !pat_match(p, a, &mut env) { ok = false; break; }
                        score += pat_specificity(p);
                    }
                }
            } else {
                // Deduce template arguments from the call's argument expressions using the
                // function's declared parameter types.
                let header = mf.header.clone();
                let pack_param = header.param_packs.iter().position(|x| *x);
                if let Some(pi) = pack_param {
                    // Variadic parameter pack: fixed params before the pack, the pack consumes the
                    // remaining call arguments and binds each one's deduced type into `Ts`.
                    let fixed_before = pi;
                    let fixed_after = header.params.len() - pi - 1;
                    if arity < fixed_before + fixed_after { continue; }
                    for i in 0..fixed_before {
                        let tt = &header.params[i].0;
                        let pat = parse_pat_tokens(tt, &mf.params);
                        let a = &arg_exprs[i];
                        if !self.bind_deduced_pat(&pat, a, &mut env, &mut score, depth + 1) { ok = false; break; }
                    }
                    if !ok { continue; }
                    let pack_tp = mf.params.iter().find(|tp| tp.pack).map(|tp| tp.name.clone()).unwrap_or_default();
                    let mut pts: Vec<String> = Vec::new();
                    let pack_len = arity - fixed_before - fixed_after;
                    for k in 0..pack_len {
                        let a = &arg_exprs[fixed_before + k];
                        match self.deduce_expr_type(a, &env) { Some(t) => pts.push(t), None => { ok = false; break; } }
                    }
                    if !ok { continue; }
                    env.type_packs.insert(pack_tp, pts);
                    for k in 0..fixed_after {
                        let i = fixed_before + pack_len + k;
                        let tt = &header.params[pi + 1 + k].0;
                        let pat = parse_pat_tokens(tt, &mf.params);
                        let a = &arg_exprs[i];
                        if !self.bind_deduced_pat(&pat, a, &mut env, &mut score, depth + 1) { ok = false; break; }
                    }
                } else {
                    if mf.func.params.len() != arity { continue; }
                    if header.params.len() != arity { continue; }
                    for i in 0..arity {
                        let tt = &header.params[i].0;
                        let pat = parse_pat_tokens(tt, &mf.params);
                        let a = &arg_exprs[i];
                    match &pat {
                        Pat::AnyVal(n) | Pat::BoolVal(n) => {
                            let v = match self.eval_const_ast(a, &env, depth + 1) {
                                Some(v) => v,
                                None => { ok = false; break; }
                            };
                            if let Some(old) = env.vals.get(n) { if *old != v { ok = false; break; } }
                            env.vals.insert(n.clone(), v);
                        }
                        Pat::ExactVal(v) => {
                            if self.eval_const_ast(a, &env, depth + 1) != Some(*v) { ok = false; break; }
                            score += 2;
                        }
                        Pat::AnyType(n) => {
                            let t = match self.deduce_expr_type(a, &env) { Some(t) => t, None => { ok = false; break; } };
                            if let Some(old) = env.types.get(n) { if old != &t { ok = false; break; } }
                            env.types.insert(n.clone(), t);
                        }
                        Pat::ExactType(t) => {
                            if self.deduce_expr_type(a, &env).as_deref() != Some(t.as_str()) { ok = false; break; }
                            score += 2;
                        }
                        Pat::PtrType(n) => {
                            let t = match self.deduce_expr_type(a, &env) { Some(t) => t, None => { ok = false; break; } };
                            let stem = match t.strip_suffix('*') { Some(s) => String::from(s), None => { ok = false; break; } };
                            if let Some(old) = env.types.get(n) { if old != &stem { ok = false; break; } }
                            env.types.insert(n.clone(), stem);
                            score += 1;
                        }
                        Pat::ExprPat(_) => { ok = false; break; }
                        Pat::PackAny(_) => { ok = false; break; }
                    }
                }
                }
            }
            if !ok { continue; }
            // C++20 constrained template parameters (`template<Addable T>`) and requires-clauses:
            // evaluate each constraint into its atomic set (for subsumption) and skip candidates
            // whose constraint is unsatisfied.
            let mut concepts_ok = true;
            let mut atoms: Vec<String> = Vec::new();
            for tp in &mf.params {
                if let Some(cn) = &tp.concept {
                    let sat_atoms: Option<Vec<String>> = if tp.pack {
                        // A constrained pack `template<C... Ts>`: evaluate the concept against
                        // the whole pack (so fold concepts like `(Num<T> && ...)` expand).
                        let ts = env.type_packs.get(&tp.name).cloned().unwrap_or_default();
                        self.concept_atoms_pack(cn, &ts, depth + 1)
                    } else if let Some(t) = env.types.get(&tp.name) {
                        self.concept_atoms(cn, t.as_str(), depth + 1)
                    } else { None };
                    match sat_atoms {
                        Some(a) => { for x in a { if !atoms.contains(&x) { atoms.push(x); } } }
                        None => { concepts_ok = false; break; }
                    }
                }
            }
            if !concepts_ok { continue; }
            let header = mf.header.clone();
            if !header.requires.is_empty() {
                // Strip the leading `requires` keyword; the rest is the constraint expression.
                let toks: &[Tk] = if matches!(header.requires.first(), Some(Tk::Id(w)) if w == "requires") { &header.requires[1..] } else { &header.requires };
                match self.constraint_eval(toks, &env, depth + 1) {
                    Some(a) => { for x in a { if !atoms.contains(&x) { atoms.push(x); } } }
                    None => continue,
                }
            }
            if header.params.len() != mf.func.params.len() { continue; }
            let pack_types = mf.params.iter().filter(|tp| tp.pack).flat_map(|tp| env.type_packs.get(&tp.name).cloned().unwrap_or_default()).collect::<Vec<_>>();
            cands.push(Cand { score, env, header, body: mf.func.body.clone(), spec_name: None, tmpl_params: mf.params.clone(), pack_types, atoms });
        }
        // Ranking: partial-ordering by constraint subsumption first (a candidate whose atomic
        // constraints are a strict superset of another's is more constrained and wins), then
        // by the pattern specificity score (stable).
        cands.sort_by(|a, b| {
            let a_sub_b = b.atoms.iter().all(|x| a.atoms.contains(x)); // a at least as constrained
            let b_sub_a = a.atoms.iter().all(|x| b.atoms.contains(x));
            match (a_sub_b, b_sub_a) {
                (true, false) => core::cmp::Ordering::Less,    // a more constrained
                (false, true) => core::cmp::Ordering::Greater,
                _ => b.score.cmp(&a.score),
            }
        });
        // C++20 partial-ordering tie-break: two candidates with *unrelated* constraints (neither
        // atomic set subsumes the other) and identical pattern specificity are ambiguous — reject
        // the call instead of silently picking the first (matches g++ "ambiguous" diagnostics).
        if cands.len() >= 2 {
            let a = &cands[0];
            let b = &cands[1];
            let a_sub_b = b.atoms.iter().all(|x| a.atoms.contains(x));
            let b_sub_a = a.atoms.iter().all(|x| b.atoms.contains(x));
            if !a_sub_b && !b_sub_a && a.score == b.score {
                self.last_error = Some(alloc::format!("ambiguous call to `{}`: unrelated constraints", base));
                return None;
            }
        }
        // targs needed for mangling in deduced mode: reconstruct from the winning env
        for mut cand in cands {
            // resolve return type (SFINAE check)
            let ret = match self.resolve_meta_type_tokens(&cand.header.ret, &cand.env, depth + 1) {
                Some(r) => r,
                None => continue,
            };
            // Save/restore `last_error` around a candidate whose body rewrite fails so another
            // overload (e.g. the base case of a recursive variadic template) can still match.
            let saved_err = self.last_error.clone();
            let result = self.finish_meta_candidate(base, &mut cand, &ret, targs, depth);
            if result.is_some() { self.last_error = saved_err; return result; }
            self.last_error = saved_err;
        }
        None
    }

    /// Complete instantiation of the chosen candidate: register its concrete function and return
    /// `(mangled_name, env)`. Returns None if the body cannot be rewritten (e.g. recursion into an
    /// overload with different arity that does not match this candidate).
    fn finish_meta_candidate(&mut self, base: &str, cand: &mut Cand, ret: &str, targs: Option<&[TArg]>, depth: usize) -> Option<(String, MetaEnv)> {
        {
            // for deduced calls we need canonical targs AFTER binding; compute from the pattern
            // of the chosen candidates's template params order.
            let targs_vec: Vec<TArg> = if let Some(ts) = targs { ts.to_vec() } else {
                // Recover arguments in the template's declared parameter order (typename -> types
                // map, value/bool -> vals map).
                let mut out = Vec::new();
                for p in &cand.tmpl_params {
                    if p.pack {
                        for t in cand.env.type_packs.get(&p.name).cloned().unwrap_or_default() { out.push(TArg::Type(t)); }
                        continue;
                    }
                    match p.kind {
                        TPKind::Type => { if let Some(t) = cand.env.types.get(&p.name) { out.push(TArg::Type(t.clone())); } else { out.push(TArg::Type(String::from("void"))); } }
                        TPKind::Int | TPKind::Bool => { out.push(TArg::Val(*cand.env.vals.get(&p.name).unwrap_or(&0))); }
                    }
                }
                out
            };
            let mangled = if let Some(sn) = &cand.spec_name { sn.clone() } else { Self::meta_mangle(base, &targs_vec) };
            if let Some(sn) = &cand.spec_name {
                // specialization: ensure its body is registered as a concrete function
                if !self.generated_funcs.iter().any(|f| &f.name == sn) {
                    if let Some(f) = self.meta_func_specs.iter().find(|(_, _, f, _)| &f.name == sn).map(|(_, _, f, _)| f.clone()) {
                        let mut f2 = f;
                        let saved_locals = core::mem::take(&mut self.local_var_types);
                        let body = core::mem::take(&mut f2.body);
                        let rr = self.rewrite_stmts(body, &cand.env, depth + 1);
                        self.local_var_types = saved_locals;
                        f2.body = rr?;
                        // refine return type
                        f2.ret = ty_from_meta_type(ret);
                        self.generated_funcs.push(f2);
                    }
                }
                return Some((sn.clone(), cand.env.clone()));
            }
            if !self.generated_funcs.iter().any(|f| f.name == mangled) && !self.concrete_funcs.contains(&mangled) {
                let f0 = (self.meta_funcs.iter().find(|mf| mf.func.name == base)?.func.clone());
                // placeholder to break recursive cycles: if recursion re-enters with same key,
                // rewrite fails via depth guard; register only after body rewrite.
                let mut params = Vec::new();
                for (i, p) in cand.header.params.iter().enumerate() {
                    if cand.header.param_packs.get(i).copied().unwrap_or(false) {
                        // Variadic parameter pack `Ts... xs`: expand to one parameter per pack type.
                        let pname = mf_param_pack_name(&p.0).unwrap_or_else(|| p.1.clone());
                        let types = cand.env.type_packs.get(&pname).cloned().unwrap_or_default();
                        let mut names: Vec<String> = Vec::new();
                        for (k, t) in types.iter().enumerate() {
                            let vn = alloc::format!("{}_{}", p.1, k);
                            params.push((vn.clone(), ty_from_meta_type(t)));
                            names.push(vn);
                        }
                        // The expanded element variables are locals of the instantiated body, so
                        // template argument deduction on `f(rest...)` can see their types.
                        for (k, t) in types.iter().enumerate() {
                            self.local_var_types.insert(alloc::format!("{}_{}", p.1, k), t.clone());
                        }
                        cand_body_env_insert_pack(&mut cand.env, &p.1, names);
                        continue;
                    }
                    let t_res = self.resolve_meta_type_tokens(&p.0, &cand.env, depth + 1);
                    let ty = match &t_res {
                        Some(t) => ty_from_meta_type(t),
                        None => Ty::Unit,
                    };
                    if let Some(t) = &t_res { self.local_var_types.insert(p.1.clone(), t.clone()); }
                    params.push((p.1.clone(), ty));
                }
                let mut body_env = cand.env.clone();
                // bind parameters by their declared names (already in env via patterns for most
                // cases; ensure names match header params)
                let _ = &mut body_env;
                let saved_locals = core::mem::take(&mut self.local_var_types);
                let body_res = self.rewrite_stmts(cand.body.clone(), &body_env, depth + 1);
                self.local_var_types = saved_locals;
                let body = body_res?;
                let f = Func { name: mangled.clone(), tparams: Vec::new(), params, ret: ty_from_meta_type(ret), body, is_static: false, is_export: false, defaults: Vec::new() };
                // preserve the declared source parameter names where possible
                let _ = f0;
                self.generated_funcs.push(f);
            }
            return Some((mangled, cand.env.clone()));
        }
        None
    }

    /// Heuristic type deduction for a call argument expression (used by SFINAE/deduction).
    fn deduce_expr_type(&mut self, e: &Expr, env: &MetaEnv) -> Option<String> {
        match e {
            Expr::Int(_) => Some(String::from("int")),
            Expr::Float(_) => Some(String::from("double")),
            Expr::Str(_) => Some(String::from("string")),
            Expr::Bool(_) => Some(String::from("bool")),
            Expr::Var(v) => env.types.get(v).cloned().or_else(|| self.local_var_types.get(v).cloned()),
            // Boxed-local read `x[0]` (address-taken scalar): its value has the scalar's type.
            Expr::Index(a, i) if matches!(&**i, Expr::Int(0)) => {
                if let Expr::Var(v) = &**a {
                    if let Some(t) = self.local_var_types.get(v).cloned() {
                        if let Some(lb) = t.find('[') { return Some(String::from(&t[..lb])); }
                        return Some(t.trim_end_matches('*').to_string());
                    }
                }
                None
            }
            Expr::Call(n, args) => {
                if let Some(cls) = n.strip_prefix("__new_") {
                    // `P p;` / `P p(1);` parsed as `__new_P`: the value's type is the class name.
                    return Some(cls.to_string());
                }
                if n == "__addr_of" || n == "__ptr_from" || n == "__ref_bind" {
                    let inner = self.deduce_expr_type(args.first()?, env).unwrap_or_else(|| String::from("int"));
                    return Some(alloc::format!("{}*", inner));
                }
                if n == "__ptr_new" || n == "__arr_new" {
                    return Some(String::from("int*"));
                }
                if n == "__ptr_alias" {
                    // Pointer variable lowered to the boxed local it aliases (`int* p = &v`):
                    // the first argument carries the declared element type.
                    if let Some(Expr::Str(t)) = args.first() {
                        return Some(alloc::format!("{}*", t.trim_end_matches('*')));
                    }
                    return Some(String::from("int*"));
                }
                if n == "__deref" {
                    let inner = self.deduce_expr_type(args.first()?, env)?;
                    return inner.strip_suffix('*').map(|s| String::from(s));
                }
                // local variable / function call result with a known tracked type
                if let Some(t) = self.local_var_types.get(n) { return Some(t.clone()); }
                if n == "__tmpl_new" || n == "__tmpl_type" || n == "__meta_class" {
                    if let Some((b, ts)) = self.class_expr_parts(e, env, 0) { return Some(Self::meta_class_mangle(&b, &ts)); }
                }
                None
            }
            Expr::Call(n, _) if n == "__deref" => None,
            _ => None,
        }
    }

    // ---- AST rewriting during template instantiation ----

    /// Collect local variable and parameter names in a method body (they shadow struct fields).
    fn collect_local_names(body: &[Stmt], out: &mut alloc::collections::BTreeSet<String>) {
        for st in body {
            match st {
                Stmt::Let(n, _, _) | Stmt::ForEach(n, _, _) => { out.insert(n.clone()); }
                Stmt::If(_, t, e) => { Self::collect_local_names(t, out); Self::collect_local_names(e, out); }
                Stmt::While(_, b) | Stmt::Block(b) => Self::collect_local_names(b, out),
                Stmt::Try(t, cv, _, h, fin) => {
                    Self::collect_local_names(t, out); Self::collect_local_names(h, out); Self::collect_local_names(fin, out);
                    if let Some(v) = cv { out.insert(v.clone()); }
                }
                Stmt::Labeled(_, inner) => Self::collect_local_names(core::slice::from_ref(inner), out),
                _ => {}
            }
        }
    }

    fn rewrite_stmts(&mut self, body: Vec<Stmt>, env: &MetaEnv, depth: usize) -> Option<Vec<Stmt>> {
        if depth > 384 { return None; }
        let mut out = Vec::new();
        for st in body { out.push(self.rewrite_stmt(st, env, depth)?); }
        Some(out)
    }

    fn rewrite_stmt(&mut self, st: Stmt, env: &MetaEnv, depth: usize) -> Option<Stmt> {
        if depth > 384 { return None; }
        Some(match st {
            Stmt::Let(n, t, e) => {
                // Track simple local variable types so template deduction can see pointer locals
                // (`int v; int *p = &v; kind(p)` -> T = int*).
                let mut ty = self.deduce_expr_type(&e, env);
                if ty.is_none() {
                    if let Expr::Call(cn, _) = &e {
                        if let Some(cls) = cn.strip_prefix("__new_") { ty = Some(cls.to_string()); }
                    }
                }
                // Local array initializer `int a[] = {xs...}`: record the element count so
                // `sizeof(a)` folds to `N * sizeof(int)`.
                let arr_len = if t.is_none() { if let Expr::List(xs) = &e { Some(xs.len()) } else { None } } else { None };
                let er = self.rewrite_expr(e, env, depth)?;
                let arr_len = if let Expr::List(xs) = &er { Some(xs.len()) } else { arr_len };
                let ty2 = ty.or_else(|| self.deduce_expr_type(&er, env));
                if let Some(ty) = ty2 { self.local_var_types.insert(n.clone(), ty); }
                if let Some(len) = arr_len {
                    let er_len = if let Expr::List(xs) = &er { xs.len() } else { len };
                    self.local_var_types.insert(n.clone(), alloc::format!("int[{}]", er_len));
                }
                Stmt::Let(n, t, er)
            }
            Stmt::Assign(n, e) => Stmt::Assign(n, self.rewrite_expr(e, env, depth)?),
            Stmt::ExprStmt(e) => {
                // static_assert
                if let Expr::Call(ref n, ref args) = e {
                    if n == "__static_assert" {
                        let v = self.eval_const_ast(args.first()?, env, depth + 1);
                        match v {
                            Some(x) if x != 0 => return Some(Stmt::ExprStmt(Expr::Int(0))),
                            _ => {
                                let msg = if let Some(Expr::Str(m)) = args.get(1) { m.clone() } else { String::from("static assertion failed") };
                                self.last_error = Some(alloc::format!("static_assert failed: {}", msg));
                                return None;
                            }
                        }
                    }
                }
                Stmt::ExprStmt(self.rewrite_expr(e, env, depth)?)
            }
            Stmt::Return(e) => Stmt::Return(self.rewrite_expr(e, env, depth)?),
            Stmt::Throw(e) => Stmt::Throw(self.rewrite_expr(e, env, depth)?),
            Stmt::IndexAssign(a, i, v) => Stmt::IndexAssign(self.rewrite_expr(a, env, depth)?, self.rewrite_expr(i, env, depth)?, self.rewrite_expr(v, env, depth)?),
            Stmt::FieldAssign(a, f, v) => Stmt::FieldAssign(self.rewrite_expr(a, env, depth)?, f, self.rewrite_expr(v, env, depth)?),
            Stmt::If(c, t, e) => {
                if let Expr::Call(ref n, ref args) = c {
                    if n == "__if_consteval" {
                        return Some(if self.cur_consteval {
                            Stmt::Block(self.rewrite_stmts(t, env, depth)?)
                        } else {
                            Stmt::Block(self.rewrite_stmts(e, env, depth)?)
                        });
                    }
                    if n == "__if_constexpr" {
                        let cond = self.eval_const_ast(args.first()?, env, depth)?;
                        return if cond != 0 { Some(Stmt::Block(self.rewrite_stmts(t, env, depth)?)) }
                               else { Some(Stmt::Block(self.rewrite_stmts(e, env, depth)?)) };
                    }
                }
                Stmt::If(self.rewrite_expr(c, env, depth)?, self.rewrite_stmts(t, env, depth)?, self.rewrite_stmts(e, env, depth)?)
            }
            Stmt::While(c, b) => Stmt::While(self.rewrite_expr(c, env, depth)?, self.rewrite_stmts(b, env, depth)?),
            Stmt::Block(b) => Stmt::Block(self.rewrite_stmts(b, env, depth)?),
            Stmt::Labeled(l, inner) => Stmt::Labeled(l, alloc::boxed::Box::new(self.rewrite_stmt(*inner, env, depth)?)),
            Stmt::ForEach(v, c, b) => Stmt::ForEach(v, self.rewrite_expr(c, env, depth)?, self.rewrite_stmts(b, env, depth)?),
            Stmt::Try(t, cv, ct, h, fin) => Stmt::Try(self.rewrite_stmts(t, env, depth)?, cv, ct, self.rewrite_stmts(h, env, depth)?, self.rewrite_stmts(fin, env, depth)?),
            other => other,
        })
    }

    /// Does `e` mention any parameter-pack variable bound in `env.packs`?
    fn expr_mentions_pack(&self, e: &Expr, env: &MetaEnv) -> bool {
        match e {
            Expr::Var(n) => env.packs.contains_key(n),
            Expr::Bin(_, a, b) => self.expr_mentions_pack(a, env) || self.expr_mentions_pack(b, env),
            Expr::Neg(a) | Expr::Not(a) => self.expr_mentions_pack(a, env),
            Expr::Call(_, a) => a.iter().any(|x| self.expr_mentions_pack(x, env)),
            Expr::Method(r, _, a) => self.expr_mentions_pack(r, env) || a.iter().any(|x| self.expr_mentions_pack(x, env)),
            Expr::Index(a, b) => self.expr_mentions_pack(a, env) || self.expr_mentions_pack(b, env),
            Expr::Field(a, _) => self.expr_mentions_pack(a, env),
            Expr::List(xs) => xs.iter().any(|x| self.expr_mentions_pack(x, env)),
            _ => false,
        }
    }

    /// Find the first pack variable mentioned by `e` and its expanded element variable names.
    fn find_pack_in_expr(&self, e: &Expr, env: &MetaEnv) -> Option<(String, Vec<String>)> {
        match e {
            Expr::Var(n) => env.packs.get(n).map(|v| (n.clone(), v.clone())),
            Expr::Bin(_, a, b) => self.find_pack_in_expr(a, env).or_else(|| self.find_pack_in_expr(b, env)),
            Expr::Neg(a) | Expr::Not(a) => self.find_pack_in_expr(a, env),
            Expr::Call(_, a) => a.iter().find_map(|x| self.find_pack_in_expr(x, env)),
            Expr::Method(r, _, a) => self.find_pack_in_expr(r, env).or_else(|| a.iter().find_map(|x| self.find_pack_in_expr(x, env))),
            Expr::Index(a, b) => self.find_pack_in_expr(a, env).or_else(|| self.find_pack_in_expr(b, env)),
            Expr::Field(a, _) => self.find_pack_in_expr(a, env),
            _ => None,
        }
    }

    /// Substitute the pack variable `pack_name` in `e` with `Expr::Var(replacement)`.
    fn subst_pack_var(e: Expr, pack_name: &str, replacement: &str) -> Expr {
        match e {
            Expr::Var(n) if n == pack_name => Expr::Var(replacement.to_string()),
            Expr::Bin(op, a, b) => Expr::Bin(op, alloc::boxed::Box::new(Self::subst_pack_var(*a, pack_name, replacement)), alloc::boxed::Box::new(Self::subst_pack_var(*b, pack_name, replacement))),
            Expr::Neg(a) => Expr::Neg(alloc::boxed::Box::new(Self::subst_pack_var(*a, pack_name, replacement))),
            Expr::Not(a) => Expr::Not(alloc::boxed::Box::new(Self::subst_pack_var(*a, pack_name, replacement))),
            Expr::Call(n, a) => Expr::Call(n, a.into_iter().map(|x| Self::subst_pack_var(x, pack_name, replacement)).collect()),
            Expr::Method(r, m, a) => Expr::Method(alloc::boxed::Box::new(Self::subst_pack_var(*r, pack_name, replacement)), m, a.into_iter().map(|x| Self::subst_pack_var(x, pack_name, replacement)).collect()),
            Expr::Index(a, b) => Expr::Index(alloc::boxed::Box::new(Self::subst_pack_var(*a, pack_name, replacement)), alloc::boxed::Box::new(Self::subst_pack_var(*b, pack_name, replacement))),
            Expr::Field(a, f) => Expr::Field(alloc::boxed::Box::new(Self::subst_pack_var(*a, pack_name, replacement)), f),
            Expr::List(xs) => Expr::List(xs.into_iter().map(|x| Self::subst_pack_var(x, pack_name, replacement)).collect()),
            other => other,
        }
    }

    /// Expand a pack operand expression (`xs` or `xs * 2` etc.) into one expression per element.
    fn pack_elements(&mut self, e: &Expr, env: &MetaEnv, _depth: usize) -> Option<Vec<Expr>> {
        if let Expr::Call(n, a) = e {
            if n == "__pack_expand" && a.len() == 1 { return self.pack_elements(&a[0], env, _depth); }
        }
        let (pname, elems) = self.find_pack_in_expr(e, env)?;
        let mut out = Vec::new();
        for v in &elems {
            out.push(Self::subst_pack_var(e.clone(), &pname, v));
        }
        Some(out)
    }

    /// Expand a function call whose argument list contains a parameter-pack expansion
    /// (`f(a, xs...)`, `f(g(xs)...)`). Returns None when the call has no pack expansion.
    fn expand_pack_call(&mut self, name: &str, args: &[Expr], env: &MetaEnv, depth: usize) -> Option<Option<Expr>> {
        let has = args.iter().any(|a| matches!(a, Expr::Call(n, _) if n == "__pack_expand"));
        if !has { return None; }
        // Determine the pack used by the first expansion and its element count.
        let mut pack_len: Option<usize> = None;
        let mut expanded_args: Vec<Expr> = Vec::new();
        for a in args {
            if let Expr::Call(n, inner) = a {
                if n == "__pack_expand" && inner.len() == 1 {
                    let elems = self.pack_elements(&inner[0], env, depth)?;
                    if let Some(prev) = pack_len { if prev != elems.len() { return Some(None); } }
                    pack_len = Some(elems.len());
                    for el in elems { expanded_args.push(el); }
                    continue;
                }
            }
            expanded_args.push(a.clone());
        }
        let n = pack_len?;
        if n == 0 {
            // Zero-element pack: remove the expanded arguments entirely.
            let call = Expr::Call(name.to_string(), expanded_args);
            return Some(self.rewrite_expr(call, env, depth + 1));
        }
        // With a single pack, splice expanded elements in place; this is the common case.
        let call = Expr::Call(name.to_string(), expanded_args);
        Some(self.rewrite_expr(call, env, depth + 1))
    }

    fn binop_from_text(op: &str) -> Option<BinOp> {
        match op {
            "+" => Some(BinOp::Add), "-" => Some(BinOp::Sub), "*" => Some(BinOp::Mul), "/" => Some(BinOp::Div), "%" => Some(BinOp::Mod),
            "&&" => Some(BinOp::And), "||" => Some(BinOp::Or),
            "&" => Some(BinOp::BitAnd), "|" => Some(BinOp::BitOr), "^" => Some(BinOp::BitXor),
            _ => None,
        }
    }

    /// Expand a fold expression `(pack op ...)` / `(pack op ... op init)` / `(init op ... op pack)`.
    fn expand_fold(&mut self, op: &str, operand: &Expr, has_init: bool, init: Expr, env: &MetaEnv, depth: usize) -> Option<Option<Expr>> {
        let bop = match Self::binop_from_text(op) { Some(b) => b, None => return Some(None) };
        // The parser passes `(operand=pack, init)` for both folds; for a right fold
        // `(pack op ... op init)` the parser's "left" side is the pack. If `operand` does not
        // mention a pack but `init` does, they were swapped: treat as right fold.
        if self.pack_elements(operand, env, depth).is_none() {
            if let Some(elems) = self.pack_elements(&init, env, depth) {
                if elems.is_empty() { return Some(Some(operand.clone())); }
                let mut acc = operand.clone();
                for el in elems.into_iter().rev() {
                    acc = Expr::Bin(bop, alloc::boxed::Box::new(el), alloc::boxed::Box::new(acc));
                }
                return Some(self.rewrite_expr(acc, env, depth + 1));
            }
            return Some(None);
        }
        let elems = match self.pack_elements(operand, env, depth) { Some(e) => e, None => return Some(None) };
        if elems.is_empty() {
            if has_init { return Some(Some(init)); }
            return Some(Some(Expr::Int(0)));
        }
        // Binary left fold `(init op ... op pack)`: operand is the pack.
        let mut acc = if has_init { init } else { elems[0].clone() };
        let start = if has_init { 0 } else { 1 };
        for el in &elems[start..] {
            acc = Expr::Bin(bop, alloc::boxed::Box::new(acc), alloc::boxed::Box::new(el.clone()));
        }
        Some(self.rewrite_expr(acc, env, depth + 1))
    }

    /// Expand a unary left fold `(... op pack)`.
    fn expand_fold_left(&mut self, op: &str, operand: &Expr, env: &MetaEnv, depth: usize) -> Option<Option<Expr>> {
        let bop = match Self::binop_from_text(op) { Some(b) => b, None => return Some(None) };
        let elems = match self.pack_elements(operand, env, depth) { Some(e) => e, None => return Some(None) };
        if elems.is_empty() { return Some(Some(Expr::Int(0))); }
        let mut acc = elems[0].clone();
        for el in &elems[1..] {
            acc = Expr::Bin(bop, alloc::boxed::Box::new(acc), alloc::boxed::Box::new(el.clone()));
        }
        Some(self.rewrite_expr(acc, env, depth + 1))
    }

    /// Instantiate a char/value-pack literal-operator template (`template<char... Cs> auto
    /// operator""_x()` or `template<typename CharT, CharT... Cs> ...`) for the characters of a
    /// literal. Returns None when no such template is declared (so the pointer/length UDL path
    /// applies instead).
    fn valpack_udl_mangled(&mut self, fname: &str, bytes: &[u8], depth: usize) -> Option<String> {
        let cand = self.meta_funcs.iter().find(|mf| mf.func.name == fname && mf.params.iter().any(|tp| tp.pack && (tp.kind != TPKind::Type || tp.dtype.as_deref() == Some("char")))).cloned()?;
        let mut targs: Vec<TArg> = Vec::new();
        for tp in &cand.params {
            if tp.pack && tp.kind != TPKind::Type {
                for &b in bytes { targs.push(TArg::Val(b as i64)); }
            } else if tp.kind == TPKind::Type && tp.pack {
                for &b in bytes { targs.push(TArg::Type(alloc::format!("{}", b as char))); }
            } else if tp.kind == TPKind::Type {
                targs.push(TArg::Type(String::from("char")));
            }
        }
        let (m, _) = self.instantiate_meta_func_by_targs(fname, Some(&targs), 0, &[], depth)?;
        Some(m)
    }

    fn instantiate_valpack_udl(&mut self, fname: &str, bytes: &[u8], depth: usize) -> Option<Expr> {
        let m = self.valpack_udl_mangled(fname, bytes, depth)?;
        Some(Expr::Call(m, Vec::new()))
    }

    fn rewrite_expr(&mut self, e: Expr, env: &MetaEnv, depth: usize) -> Option<Expr> {
        if depth > 384 { return None; }
        // `sizeof(...)` is a compile-time constant regardless of template context.
        if let Expr::Call(ref n, ref args) = e {
            if n == "__sizeof" {
                if let Some(Expr::Str(txt)) = args.first() {
                    let sz = self.sizeof_text(txt, env, depth + 1);
                    return Some(Expr::Int(sz));
                }
            }
            if n == "__sizeof_pack" {
                if let Some(Expr::Str(txt)) = args.first() {
                    let cnt = env.type_packs.get(txt).map(|v| v.len()).or_else(|| env.packs.get(txt).map(|v| v.len())).unwrap_or(0) as i64;
                    return Some(Expr::Int(cnt));
                }
            }
            if n == "__ptr_alias" && args.len() == 2 {
                // Lowered pointer alias: plain read of the boxed local, re-tagged as an
                // address-of expression so template deduction sees `T*`.
                let inner = self.rewrite_expr(args[1].clone(), env, depth)?;
                return Some(Expr::Call(String::from("__addr_of"), alloc::vec![inner]));
            }
            // Parameter pack expansion in a call argument list: `f(xs...)` / `f(g(xs)...)`.
            if n != "__pack_expand" {
                if let Some(Some(expanded)) = self.expand_pack_call(n, args, env, depth) {
                    return Some(expanded);
                }
            }
            // Fold expressions: `__fold_pack(op, operand, init, has_init)` and `__fold_pack_left`.
            if n == "__fold_pack" && args.len() == 4 {
                let op = if let Expr::Str(o) = &args[0] { o.clone() } else { String::new() };
                let has_init = matches!(&args[3], Expr::Bool(true));
                let init = args[2].clone();
                let operand = args[1].clone();
                if let Some(Some(exp)) = self.expand_fold(&op, &operand, has_init, init, env, depth) {
                    return Some(exp);
                }
            }
            if n == "__fold_pack_left" && args.len() == 2 {
                let op = if let Expr::Str(o) = &args[0] { o.clone() } else { String::new() };
                let operand = args[1].clone();
                if let Some(Some(exp)) = self.expand_fold_left(&op, &operand, env, depth) {
                    return Some(exp);
                }
            }
        }
        let rw = |p: &mut Self, x: Expr| p.rewrite_expr(x, env, depth);
        Some(match e {
            Expr::Int(n) => Expr::Int(n),
            Expr::Float(f) => Expr::Float(f),
            Expr::Bool(b) => Expr::Bool(b),
            Expr::Str(s) => Expr::Str(s),
            Expr::Var(n) => {
                if let Some(v) = env.vals.get(&n) { return Some(Expr::Int(*v)); }
                if env.types.contains_key(&n) { return Some(Expr::Var(n)); }
                // A concept check used as a boolean value: `Integral<int>` (parser leaves a bare
                // template-id as Var("Integral<int>")).
                if let Some(lt) = n.find('<') {
                    if n.ends_with('>') {
                        let base = &n[..lt];
                        if self.concepts.contains_key(base) {
                            let inner = &n[lt + 1..n.len() - 1];
                            let ty = self.resolve_meta_type_tokens(&tokenize_simple(inner), env, depth + 1).unwrap_or_else(|| String::from(inner));
                            let ok = self.concept_satisfied(base, &ty, depth + 1);
                            return Some(Expr::Bool(ok));
                        }
                    }
                }
                if self.meta_consts.contains_key(&n) {
                    if let Some(v) = self.eval_global_const(&n, depth + 1) { return Some(Expr::Int(v)); }
                }
                if let Some((_, v)) = self.enums.iter().find(|(n2, _)| n2 == &n) { return Some(Expr::Int(*v)); }
                if let Some(t) = env.types.get(&n) {
                    let _ = t;
                }
                if self.cur_struct_fields.contains(&n) && !self.cur_struct_locals.contains(&n) {
                    return Some(Expr::Field(alloc::boxed::Box::new(Expr::Var(String::from("this"))), n));
                }
                Expr::Var(n)
            }
            Expr::Bin(op, a, b) => Expr::Bin(op, alloc::boxed::Box::new(rw(self, *a)?), alloc::boxed::Box::new(rw(self, *b)?)),
            Expr::Neg(a) => Expr::Neg(alloc::boxed::Box::new(rw(self, *a)?)),
            Expr::Not(a) => Expr::Not(alloc::boxed::Box::new(rw(self, *a)?)),
            Expr::Index(a, i) => Expr::Index(alloc::boxed::Box::new(rw(self, *a)?), alloc::boxed::Box::new(rw(self, *i)?)),
            Expr::Field(a, f) => {
                if let Expr::Var(v) = &*a {
                    if let Some((base, targ_text)) = self.deduced_vars.get(v).cloned() {
                        let targs: Vec<TArg> = P::split_commas(&tokenize_simple(&targ_text)).iter()
                            .filter_map(|p| self.eval_targ_tokens(p, env, depth + 1)).collect();
                        if let Some(val) = self.eval_class_const(&base, &targs, &f, depth + 1) {
                            return Some(Expr::Int(val));
                        }
                    }
                }
                Expr::Field(alloc::boxed::Box::new(rw(self, *a)?), f)
            }
            Expr::List(xs) => {
                let mut o = Vec::new();
                for x in xs {
                    if let Expr::Call(ref pn, ref pa) = x {
                        if pn == "__pack_expand" && pa.len() == 1 {
                            if let Some(elems) = self.pack_elements(&pa[0], env, depth) {
                                for el in elems { o.push(el); }
                                continue;
                            }
                        }
                    }
                    o.push(rw(self, x)?);
                }
                Expr::List(o)
            }
            Expr::Dict(kv) => { let mut o = Vec::new(); for (k, v) in kv { o.push((rw(self, k)?, rw(self, v)?)); } Expr::Dict(o) }
            Expr::Record(fs) => { let mut o = Vec::new(); for (k, v) in fs { o.push((k, rw(self, v)?)); } Expr::Record(o) }
            Expr::Lambda(ps, b) => Expr::Lambda(ps, self.rewrite_stmts(b, env, depth)?),
            Expr::NamedLambda(n, ps, b) => Expr::NamedLambda(n, ps, self.rewrite_stmts(b, env, depth)?),
            Expr::LambdaCases(cases) => { let mut o = Vec::new(); for (p, b) in cases { o.push((p, self.rewrite_stmts(b, env, depth)?)); } Expr::LambdaCases(o) }
            Expr::TryWith(b, arms) => { let b2 = rw(self, *b)?; let mut a2 = Vec::new(); for (t, v, h) in arms { a2.push((t, v, rw(self, h)?)); } Expr::TryWith(alloc::boxed::Box::new(b2), a2) }
            Expr::Call(n, args) => {
                // C++ implicit member call on a field: `c.get()` inside a method parses as
                // `Call("get", [Field(Var("this"), "c")])`. A free function/method named `get` is
                // not visible unqualified; route it to a method on the field's class.
                if args.len() >= 1 && !self.meta_funcs.iter().any(|mf| mf.func.name == n) && !self.const_funcs.contains_key(&n) && !self.concrete_funcs.contains(&n) {
                    let is_field = matches!(&args[0], Expr::Field(b, _) if matches!(&**b, Expr::Var(v) if v == "this"))
                        || matches!(&args[0], Expr::Var(v) if self.cur_struct_fields.contains(v));
                    if is_field {
                        let recv = rw(self, args[0].clone())?;
                        let mut rest = Vec::new();
                        for a in args.iter().skip(1) { rest.push(rw(self, a.clone())?); }
                        return Some(Expr::Method(alloc::boxed::Box::new(recv), n, rest));
                    }
                }
                // Pack expansion `xs...` as a call argument: splice the expanded elements.
                if n != "__pack_expand" {
                    if let Some(Some(exp)) = self.expand_pack_call(&n, &args, env, depth) { return Some(exp); }
                }
                // A concept check used as a boolean value: `Integral<int>`.
                if let Some(lt) = n.find('<') {
                    if n.ends_with('>') {
                        let base = &n[..lt];
                        if self.concepts.contains_key(base) {
                            let inner = &n[lt + 1..n.len() - 1];
                            let ty = self.resolve_meta_type_tokens(&tokenize_simple(inner), env, depth + 1).unwrap_or_else(|| String::from(inner));
                            let ok = self.concept_satisfied(base, &ty, depth + 1);
                            return Some(Expr::Bool(ok));
                        }
                    }
                }
                if n.starts_with("__udls_") {
                    let suffix = n.strip_prefix("__udls_").unwrap_or("").to_string();
                    let mut av = Vec::new();
                    for a in args { av.push(rw(self, a)?); }
                    let call = alloc::format!("operator\"\"{}{}", if suffix.starts_with('_') { "" } else { "_" }, suffix);
                    // C++11 char-template literal operator (`template<char... Cs> auto operator""_x()` /
                    // `template<typename CharT, CharT... Cs> ...`): the literal's characters become
                    // template arguments. The parser appends the literal length as a second
                    // argument, so match on the leading string when present.
                    if let Some(Expr::Str(st)) = av.first() {
                        if let Some(inst) = self.instantiate_valpack_udl(&call, st.as_bytes(), depth + 1) {
                            return Some(inst);
                        }
                    }
                    // The string-literal argument is passed by pointer in C++; the demo runtime
                    // passes the string value. Append the literal's length for the `size_t` param.
                    if av.len() == 1 {
                        let len = if let Expr::Str(st) = &av[0] { st.len() as i64 } else { 0 };
                        av.push(Expr::Int(len));
                    }
                    return Some(Expr::Call(call, av));
                }
                if let Some(suffix) = n.strip_prefix("__udl_") {
                    let call = alloc::format!("operator\"\"{}{}", if suffix.starts_with('_') { "" } else { "_" }, suffix);
                    let mut av = Vec::new();
                    for a in args { av.push(rw(self, a)?); }
                    // Numeric literal with a char/val-pack template literal operator
                    // (`template<char... Cs> auto operator""_digits()`): pass the literal's
                    // decimal characters as template arguments.
                    if av.len() == 1 {
                        if let Expr::Int(num) = &av[0] {
                            if let Some(inst) = self.instantiate_valpack_udl(&call, alloc::format!("{}", num).as_bytes(), depth + 1) {
                                return Some(inst);
                            }
                        }
                    }
                    return Some(Expr::Call(call, av));
                }
                match n.as_str() {
                    "__tmpl_new" if args.len() == 3 => {
                        let base = if let Expr::Str(b) = &args[0] { b.clone() } else { return None };
                        let (targs_ast, ctor_ast) = match (&args[1], &args[2]) { (Expr::List(t), Expr::List(c)) => (t.clone(), c.clone()), _ => return None };
                        let mut targs = Vec::new();
                        for t in &targs_ast { let t2 = rw(self, t.clone())?; targs.push(self.eval_targ_expr(&t2, env, depth + 1)?); }
                        let (_, cenv) = self.select_meta_class(&base, &targs)?;
                        let m = self.ensure_meta_class_instantiated(&base, &targs, &cenv, depth + 1)?;
                        let mut cargs = Vec::new();
                        for c in ctor_ast { cargs.push(rw(self, c)?); }
                        return Some(Expr::Call(alloc::format!("__new_{}", m), cargs));
                    }
                    "__tmpl_type" if !args.is_empty() => {
                        let (base, targs) = self.class_expr_parts(&Expr::Call(n.clone(), args.clone()), env, depth + 1)?;
                        let m = Self::meta_class_mangle(&base, &targs);
                        return Some(Expr::Var(m));
                    }
                    "__tmpl_static" if args.len() == 2 => {
                        if let Expr::Str(member) = &args[1] {
                            // Rewrite the template-argument expressions (but keep the class node
                            // shape so `class_expr_parts` can recover the base name + arguments).
                            // Type-name arguments (e.g. template-template `Box`) may parse as bare
                            // Vars; recover them as type arguments.
                            let cls0 = match &args[0] {
                                Expr::Call(cn, cargs) if cn == "__tmpl_type" || cn == "__meta_class" => {
                                    let mut na = Vec::new();
                                    if let Some(first) = cargs.first() { na.push(first.clone()); }
                                    for a in cargs.iter().skip(1) {
                                        if let Expr::Var(v) = a {
                                            if !env.vals.contains_key(v) && !self.const_funcs.contains_key(v) && !self.meta_consts.contains_key(v) && !self.concrete_funcs.contains(v) {
                                                // possible type name: encode as string literal
                                                na.push(Expr::Str(v.clone()));
                                                continue;
                                            }
                                        }
                                        na.push(rw(self, a.clone())?);
                                    }
                                    Expr::Call(cn.clone(), na)
                                }
                                other => other.clone(),
                            };
                            let (base, targs) = self.class_expr_parts(&cls0, env, depth + 1)?;
                            let v = self.eval_class_const(&base, &targs, member, depth + 1)?;
                            return Some(Expr::Int(v));
                        }
                        return None;
                    }
                    "__meta_static" if args.len() == 2 => {
                        if let Expr::Str(member) = &args[1] {
                            let (base, targs) = self.class_expr_parts(&args[0], env, depth + 1)?;
                            let v = self.eval_class_const(&base, &targs, member, depth + 1)?;
                            return Some(Expr::Int(v));
                        }
                        return None;
                    }
                    "__sizeof" => {
                        if let Some(Expr::Str(txt)) = args.first() {
                            let sz = self.sizeof_text(txt, env, depth + 1);
                            return Some(Expr::Int(sz));
                        }
                        return None;
                    }
                    "__if_consteval" => {
                        return Some(Expr::Bool(self.cur_consteval));
                    }
                    "__if_constexpr" => {
                        if let Some(a) = args.first() {
                            let v = self.eval_const_ast(a, env, depth + 1)?;
                            return Some(Expr::Bool(v != 0));
                        }
                        return None;
                    }
                    "__cast_int" | "__i2f" => {
                        if let Some(a) = args.first() { return rw(self, a.clone()); }
                        return None;
                    }
                    "__ptr_type" => {
                        let s = if let Expr::Str(t) = &args[0] { t.clone() } else { return None };
                        let base = self.resolve_meta_type_tokens(&tokenize_simple(&s), env, depth + 1)?;
                        return Some(Expr::Str(alloc::format!("{}*", base)));
                    }
                    "__tmpl_call" if args.len() == 3 => {
                        let base = if let Expr::Str(b) = &args[0] { b.clone() } else { return None };
                        let targs_ast = if let Expr::List(t) = &args[1] { t.clone() } else { return None };
                        let cargs_ast = if let Expr::List(c) = &args[2] { c.clone() } else { return None };
                        let mut cargs = Vec::new();
                        for c in cargs_ast { cargs.push(rw(self, c)?); }
                        let mut targs: Vec<TArg> = Vec::new();
                        for t in &targs_ast {
                            // Template arguments may themselves be compile-time expressions
                            // referencing outer template parameters or enumerators.
                            let t2 = rw(self, t.clone())?;
                            targs.push(self.eval_targ_expr(&t2, env, depth + 1)?);
                        }
                        let explicit = if targs_ast.is_empty() { None } else { Some(targs.as_slice()) };
                        let (m, _) = self.instantiate_meta_func_by_targs(&base, explicit, cargs.len(), &cargs, depth + 1)?;
                        return Some(Expr::Call(m, cargs));
                    }
                    _ => {}
                }
                let mut o = Vec::new();
                for a in args { o.push(rw(self, a)?); }
                // Deduced call to a value/constexpr function template (no explicit `<...>`):
                // `f(1)` picks the candidate whose SFINAE return type resolves and whose value
                // parameters match the argument values.
                // Literal operator template (`template<char... Cs> operator""_digits()`) called
                // as an ordinary function `operator""_digits(12345)`: derive the char pack from
                // the literal argument.
                if n.starts_with("operator\"\"") && !o.is_empty() && o.len() <= 2 {
                    let lit: Option<Vec<u8>> = match &o[0] {
                        Expr::Int(num) => Some(alloc::format!("{}", num).into_bytes()),
                        Expr::Str(st) => Some(st.as_bytes().to_vec()),
                        _ => None,
                    };
                    if let Some(bytes) = lit {
                        if let Some(inst) = self.instantiate_valpack_udl(&n, &bytes, depth + 1) {
                            return Some(inst);
                        }
                    }
                }
                let is_meta_fn = self.meta_funcs.iter().any(|mf| mf.func.name == n)
                    || self.meta_func_specs.iter().any(|(b, _, _, _)| b == &n);
                if is_meta_fn && !self.concrete_funcs.contains(&n)
                {
                    if let Some((m, _)) = self.instantiate_meta_func_by_targs(&n, None, o.len(), &o, depth + 1) {
                        return Some(Expr::Call(m, o));
                    }
                    // An unconstrained type-only overload with the same name (monomorphized by
                    // demos-core) is the fallback when no constrained template matches.
                    if self.type_only_templates.contains(&n) {
                        return Some(Expr::Call(n, o));
                    }
                    // SFINAE: no viable overload matches the argument types.
                    if self.last_error.is_none() {
                        self.last_error = Some(alloc::format!("no matching function for call to `{}`", n));
                    }
                    return None;
                }
                // Non-template constexpr function call with constant arguments: fold at compile time
                // when inside a template instantiation (calls to generated meta funcs are folded by
                // the const evaluator only when required by a const context).
                // Non-template constexpr / consteval function call with constant arguments:
                // fold at compile time (required in constant contexts like `static_assert`,
                // `if constexpr` and array bounds, and mirrors C++ constant evaluation).
                if let Some(f) = self.const_funcs.get(&n).cloned() {
                    if f.tparams.is_empty() && !f.body.is_empty() {
                        let mut vals = Vec::new();
                        let mut all_const = true;
                        for a in &o { if let Some(v) = self.eval_const_ast(a, env, depth + 1) { vals.push(v); } else { all_const = false; break; } }
                        if all_const && vals.len() == f.params.len() {
                            if let Some(v) = self.eval_named_func_const(&n, &vals, depth + 1) { return Some(Expr::Int(v)); }
                        }
                    }
                }
                Expr::Call(n, o)
            }
            Expr::Method(r, m, args) => {
                let r2 = rw(self, *r)?;
                let mut o = Vec::new();
                for a in args { o.push(rw(self, a)?); }
                Expr::Method(alloc::boxed::Box::new(r2), m, o)
            }
            other => other,
        })
    }

    /// Entry point: rewrite every top-level function/struct method (resolving template calls,
    /// `if constexpr`, SFINAE, constant folding) and append all generated instances to the AST.
    fn instantiate_meta_program(&mut self, ast: &mut Ast) -> Result<(), String> {
        self.last_error = None;
        // nothing to do for programs without templates or compile-time constructs
        let has_meta = !self.meta_funcs.is_empty() || !self.meta_func_specs.is_empty() || !self.meta_classes.is_empty()
            || !self.class_params.is_empty() || !self.meta_consts.is_empty() || !self.concepts.is_empty()
            || ast.funcs.iter().any(|f| stmts_use_meta_nodes(&f.body))
            || ast.structs.iter().any(|sd| sd.methods.iter().any(|m| stmts_use_meta_nodes(&m.body)));
        if !has_meta { return Ok(()); }
        let env = MetaEnv::new();
        for sd in &ast.structs {
            if !sd.name.contains('<') { self.const_struct_defs.entry(sd.name.clone()).or_insert_with(|| sd.clone()); }
        }
        // Register plain (non-template) class declarations as zero-arg meta classes so they can
        // serve as template arguments / traits (`enable_if<true, T>` etc.). Their members are
        // ordinary lowered code, so only aliases/constants captured at parse time are visible.
        for sd in &ast.structs {
            if !sd.name.contains('<') && !self.meta_classes.iter().any(|mc| mc.base == sd.name) {
                self.meta_classes.push(MetaClass { base: sd.name.clone(), params: Vec::new(), pattern: Vec::new(), sd: sd.clone(), consts: Vec::new(), aliases: Vec::new(), ftypes: self.struct_field_types.get(&sd.name).cloned().unwrap_or_default() });
            }
        }
        // Keep the constexpr function table in sync with the pointer-lowered AST bodies so
        // constant evaluation (`static_assert(f() == ..)`, `if constexpr`) sees lowered forms.
        for f in ast.funcs.iter() {
            if self.const_funcs.contains_key(&f.name) {
                self.const_funcs.insert(f.name.clone(), f.clone());
            }
        }
        // TOP-LEVEL static_asserts (keys starting with "__sa_").
        let sa_keys: Vec<String> = self.meta_consts.keys().filter(|k| k.starts_with("__sa_")).cloned().collect();
        for k in sa_keys {
            let toks = self.meta_consts.get(&k).and_then(|v| v.last()).map(|(_, t)| t.clone()).unwrap_or_default();
            let pieces = Self::split_commas(&toks);
            // Evaluate the assertion condition as a full expression (tokens -> AST), so constexpr
            // function calls, struct/pointer constant evaluation and templates all apply.
            let cond_val = pieces.first().and_then(|p| {
                // `f() == 9`: split at a top-level comparison operator and evaluate both sides.
                let mut parts: Vec<(usize, BinOp)> = Vec::new();
                let mut d = 0i32;
                for (i, tk) in p.iter().enumerate() {
                    match tk {
                        Tk::Op("(") | Tk::Op("[") | Tk::Op("{") => d += 1,
                        Tk::Op(")") | Tk::Op("]") | Tk::Op("}") => d -= 1,
                        Tk::Op("==") if d == 0 => parts.push((i, BinOp::Eq)),
                        Tk::Op("!=") if d == 0 => parts.push((i, BinOp::Ne)),
                        Tk::Op("<=") if d == 0 => parts.push((i, BinOp::Le)),
                        Tk::Op(">=") if d == 0 => parts.push((i, BinOp::Ge)),
                        Tk::Op("<") if d == 0 => parts.push((i, BinOp::Lt)),
                        Tk::Op(">") if d == 0 => parts.push((i, BinOp::Gt)),
                        _ => {}
                    }
                }
                if let Some((i, op)) = parts.into_iter().last() {
                    let side = |slf: &mut Self, toks: &[Tk]| -> Option<i64> {
                        let mut ep = EP { t: toks.to_vec(), i: 0 };
                        let e = ep.expr().ok().filter(|_| matches!(ep.peek(), Tk::Eof))?;
                        slf.eval_const_ast(&e, &env, 0)
                    };
                    let lhs = side(self, &p[..i])?;
                    let rhs = side(self, &p[i + 1..])?;
                    let r = match op {
                        BinOp::Eq => lhs == rhs, BinOp::Ne => lhs != rhs, BinOp::Le => lhs <= rhs,
                        BinOp::Ge => lhs >= rhs, BinOp::Lt => lhs < rhs, BinOp::Gt => lhs > rhs,
                        _ => false,
                    };
                    return Some(if r { 1 } else { 0 });
                }
                let mut ep = EP { t: p.to_vec(), i: 0 };
                ep.expr().ok().filter(|_| matches!(ep.peek(), Tk::Eof))
                    .and_then(|e| self.eval_const_ast(&e, &env, 0))
            });
            match cond_val {
                Some(v) if v != 0 => {}
                Some(_) => return Err(alloc::format!("static_assert failed: {}", pieces.get(1).map(|p| tokens_text(p)).unwrap_or_default())),
                None => return Err(String::from("static_assert failed")),
            }
        }
        // rewrite top-level functions
        let funcs = core::mem::take(&mut ast.funcs);
        let mut new_funcs: Vec<Func> = Vec::new();
        for mut f in funcs {
            self.local_var_types.clear();
            self.boxed_vars.clear();
            self.cur_consteval = self.consteval_funcs.contains(&f.name);
            let body = core::mem::take(&mut f.body);
            let rr = self.rewrite_stmts(body.clone(), &env, 0);
            match rr {
                Some(b) => { f.body = b; new_funcs.push(f); }
                None => {
                    // A function template declaration (not a concrete function) is not emitted by
                    // itself; only its instantiations are. Non-template functions with errors are
                    // kept with their original body (best effort) so downstream reports precisely.
                    if self.last_error.is_none() || !self.meta_funcs.iter().any(|mf| mf.func.name == f.name) {
                        f.body = body;
                        new_funcs.push(f);
                    }
                }
            }
        }
        ast.funcs = new_funcs;
        // structs/methods
        let structs = core::mem::take(&mut ast.structs);
        let mut new_structs = Vec::new();
        for mut sd in structs {
            let mut ms = Vec::new();
            for mut m in core::mem::take(&mut sd.methods) {
                self.local_var_types.clear();
                self.cur_consteval = false;
                let saved_cf = core::mem::replace(&mut self.cur_struct_fields, sd.fields.iter().map(|(n, _)| n.clone()).collect());
                let mut locs: alloc::collections::BTreeSet<String> = m.params.iter().map(|(n, _)| n.clone()).collect();
                Self::collect_local_names(&m.body, &mut locs);
                let saved_l = core::mem::replace(&mut self.cur_struct_locals, locs);
                let body = core::mem::take(&mut m.body);
                m.body = self.rewrite_stmts(body, &env, 0).unwrap_or_default();
                self.cur_struct_locals = saved_l;
                self.cur_struct_fields = saved_cf;
                ms.push(m);
            }
            sd.methods = ms;
            new_structs.push(sd);
        }
        ast.structs = new_structs;
        // append generated instances
        let gf = core::mem::take(&mut self.generated_funcs);
        ast.funcs.extend(gf);
        let gs = core::mem::take(&mut self.generated_structs);
        ast.structs.extend(gs);
        if let Some(e) = self.last_error.take() {
            return Err(e);
        }
        Ok(())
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











































