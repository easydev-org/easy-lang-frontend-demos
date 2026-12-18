//! `chamo` — a **C#-like** demo frontend (mock). Classes, methods, `var`, C-family syntax.
//! Core subset only (edge features like LINQ/lambdas/async/`using` are intentionally dropped).
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;
use alloc::vec::Vec;
use demos_core::{brace, MemoryModel};
use demos_core::brace::Syntax;
use easy_lang_sdk::{easy_lang_plugin, Plugin};

const SYN: Syntax = Syntax {
    decl_keywords: &["var", "int", "long", "double", "float", "bool", "string", "let", "const"],
    func_keyword: "",
    class_keyword: "class",
    semicolon_optional: false,
    print_builtin: "System.Console.WriteLine",
    types: demos_core::TypeStrategy::StaticGeneric,
    generics: demos_core::GenericsStrategy::Mono,
    memory: MemoryModel::Tracing,
    implicit_return: false,
    host_jvm: false,
    host_clr: true,
    host_js: false,
    kotlin: false,
    dart: false,
};

struct Chamo;
impl Plugin for Chamo {
    fn check(&self, src: &str) -> Result<(), &'static str> { brace::parse(src, &SYN).map(|_| ()).map_err(|_| "chamo: rejected") }
    fn lower(&self, _s: &str) -> Result<&'static str, &'static str> { Err("chamo: use lower_program") }
    fn lower_program(&self, src: &str) -> Option<Vec<u8>> {
        let ast = brace::parse(src, &SYN).ok()?;
        demos_core::emit_program(&ast).ok().and_then(|p| p.encode().ok())
    }
    fn targets(&self) -> u32 { easy_lang_sdk::TARGET_CLR }
}
easy_lang_plugin!(Chamo);
