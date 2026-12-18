//! `rumo` — a **Rust-like** demo frontend (mock). Ownership/move checking is a real frontend pass
//! (use-after-move is a compile error) that runs before lowering. Edge features dropped: NLL,
//! reborrows, lifetimes, `impl` blocks.
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;
use alloc::vec::Vec;
use demos_core::{brace, ownership, MemoryModel};
use demos_core::brace::Syntax;
use easy_lang_sdk::{easy_lang_plugin, Plugin};

const SYN: Syntax = Syntax {
    decl_keywords: &["let", "var"],
    func_keyword: "fn",
    class_keyword: "struct",
    semicolon_optional: true,
    print_builtin: "println",
    types: demos_core::TypeStrategy::StaticStrong,
    generics: demos_core::GenericsStrategy::Mono,
    memory: MemoryModel::Ownership,
    implicit_return: false,
    host_jvm: false,
    host_clr: false,
    host_js: false,
    kotlin: false,
    dart: false,
};

/// Parse + ownership check (single source of truth for both `check` and `lower_program`).
fn compile(src: &str) -> Result<demos_core::Ast, &'static str> {
    let ast = brace::parse(src, &SYN).map_err(|_| "rumo: parse")?;
    ownership::check(&ast).map_err(|_| "rumo: ownership (use-after-move)")?;
    Ok(ast)
}

struct Rumo;
impl Plugin for Rumo {
    fn check(&self, src: &str) -> Result<(), &'static str> { compile(src).map(|_| ()) }
    fn lower(&self, _s: &str) -> Result<&'static str, &'static str> { Err("rumo: use lower_program") }
    fn lower_program(&self, src: &str) -> Option<Vec<u8>> {
        demos_core::emit_program(&compile(src).ok()?).ok().and_then(|p| p.encode().ok())
    }
}
easy_lang_plugin!(Rumo);
