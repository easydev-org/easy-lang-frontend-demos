//! `scamo` — a **Scala-like** demo frontend (mock). Core subset only; edge features and the
//! standard library are intentionally dropped. Built on the shared configurable brace parser.
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;
use alloc::vec::Vec;
use demos_core::{brace, MemoryModel};
use demos_core::brace::Syntax;
use easy_lang_sdk::{easy_lang_plugin, Plugin};

const SYN: Syntax = Syntax {
    decl_keywords: &["val", "var", "let"],
    func_keyword: "def",
    class_keyword: "class",
    semicolon_optional: true,
    print_builtin: "println",
    types: demos_core::TypeStrategy::StaticGeneric,
    generics: demos_core::GenericsStrategy::Erasure,
    memory: MemoryModel::Tracing,
    implicit_return: true,
    host_jvm: false,
    host_clr: false,
    host_js: false,
    kotlin: false,
    dart: false,
};

struct Scamo;
impl Plugin for Scamo {
    fn check(&self, src: &str) -> Result<(), &'static str> {
        brace::parse(src, &SYN).map(|_| ()).map_err(|_| "scamo: rejected")
    }
    fn lower(&self, _s: &str) -> Result<&'static str, &'static str> { Err("scamo: use lower_program") }
    fn lower_program(&self, src: &str) -> Option<Vec<u8>> {
        let ast = brace::parse(src, &SYN).ok()?;
        demos_core::emit_program(&ast).ok().and_then(|p| p.encode().ok())
    }
}
easy_lang_plugin!(Scamo);
