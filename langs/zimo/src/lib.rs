//! `zimo` — a **Zig-like** demo frontend (mock). Core subset only; edge features and the
//! standard library are intentionally dropped. Built on the shared configurable brace parser.
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;
use alloc::vec::Vec;
use demos_core::{brace, MemoryModel};
use demos_core::brace::Syntax;
use easy_lang_sdk::{easy_lang_plugin, Plugin};

const SYN: Syntax = Syntax {
    decl_keywords: &["var", "const"],
    func_keyword: "fn",
    class_keyword: "struct",
    semicolon_optional: true,
    print_builtin: "print",
    types: demos_core::TypeStrategy::StaticStrong,
    generics: demos_core::GenericsStrategy::Mono,
    memory: MemoryModel::Manual,
    implicit_return: false,
    host_jvm: false,
    host_clr: false,
    host_js: false,
    kotlin: false,
    dart: false,
};

struct Zimo;
impl Plugin for Zimo {
    fn check(&self, src: &str) -> Result<(), &'static str> {
        brace::parse(src, &SYN).map(|_| ()).map_err(|_| "zimo: rejected")
    }
    fn lower(&self, _s: &str) -> Result<&'static str, &'static str> { Err("zimo: use lower_program") }
    fn lower_program(&self, src: &str) -> Option<Vec<u8>> {
        let ast = brace::parse(src, &SYN).ok()?;
        demos_core::emit_program(&ast).ok().and_then(|p| p.encode().ok())
    }
}
easy_lang_plugin!(Zimo);
