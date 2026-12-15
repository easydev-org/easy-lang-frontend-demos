//! `pamo` — a real **Pascal** demo frontend. Syntax (`procedure`/`function name(params);`,
//! `begin .. end;`, `;`-sequenced statements, `:=` assignment, `if..then..else`, `while..do`,
//! `for i := a to b do`) is parsed by its own Pascal parser — NOT the brace parser. Core subset
//! only; the standard library is intentionally dropped.
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;
use alloc::vec::Vec;
use demos_core::pascal;
use easy_lang_sdk::{easy_lang_plugin, Plugin};

struct Pamo;
impl Plugin for Pamo {
    fn check(&self, src: &str) -> Result<(), &'static str> {
        pascal::parse(src, "writeln").map(|_| ()).map_err(|_| "pamo: rejected")
    }
    fn lower(&self, _s: &str) -> Result<&'static str, &'static str> { Err("pamo: use lower_program") }
    fn lower_program(&self, src: &str) -> Option<Vec<u8>> {
        let ast = pascal::parse(src, "writeln").ok()?;
        demos_core::emit_program(&ast).ok().and_then(|p| p.encode().ok())
    }
}
easy_lang_plugin!(Pamo);
