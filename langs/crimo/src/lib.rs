//! `crimo` — a real **Crystal** demo frontend. Syntax (`def f(x)` … `end` blocks, `puts`, `if`/
//! `while` … `end`) is parsed by the end-block parser configured for Ruby-style Crystal — NOT the
//! brace parser. Core subset only; the standard library is intentionally dropped.
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;
use alloc::vec::Vec;
use demos_core::endblock;
use easy_lang_sdk::{easy_lang_plugin, Plugin};

struct Crimo;
impl Plugin for Crimo {
    fn check(&self, src: &str) -> Result<(), &'static str> {
        endblock::parse(src, &endblock::CRYSTAL).map(|_| ()).map_err(|_| "crimo: rejected")
    }
    fn lower(&self, _s: &str) -> Result<&'static str, &'static str> { Err("crimo: use lower_program") }
    fn lower_program(&self, src: &str) -> Option<Vec<u8>> {
        let ast = endblock::parse(src, &endblock::CRYSTAL).ok()?;
        demos_core::emit_program(&ast).ok().and_then(|p| p.encode().ok())
    }
}
easy_lang_plugin!(Crimo);
