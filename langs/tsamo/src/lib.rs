//! `tsamo` — a **TypeScript-like** demo frontend (mock). Core subset only; edge features and the
//! standard library are intentionally dropped. Built on the shared configurable brace parser.
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;
use alloc::vec::Vec;
use demos_core::{brace, MemoryModel};
use demos_core::brace::Syntax;
use easy_lang_sdk::{easy_lang_plugin, Plugin};

const SYN: Syntax = Syntax {
    decl_keywords: &["let", "const", "var"],
    func_keyword: "function",
    class_keyword: "class",
    semicolon_optional: true,
    print_builtin: "console.log",
    types: demos_core::TypeStrategy::StaticGeneric,
    generics: demos_core::GenericsStrategy::Erasure,
    memory: MemoryModel::Dynamic,
    implicit_return: false,
    host_jvm: false,
    host_clr: false,
    host_js: false,
    kotlin: false,
    dart: false,
};

struct Tsamo;
impl Plugin for Tsamo {
    fn check(&self, src: &str) -> Result<(), &'static str> {
        brace::parse(src, &SYN).map(|_| ()).map_err(|_| "tsamo: rejected")
    }
    fn lower(&self, _s: &str) -> Result<&'static str, &'static str> { Err("tsamo: use lower_program") }
    fn lower_program(&self, src: &str) -> Option<Vec<u8>> {
        let ast = brace::parse(src, &SYN).ok()?;
        demos_core::emit_program(&ast).ok().and_then(|p| p.encode().ok())
    }
}
easy_lang_plugin!(Tsamo);
