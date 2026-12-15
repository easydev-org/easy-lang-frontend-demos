//! `nimo` — a real **Nim** demo frontend. Syntax (`proc f(x) =`, indentation blocks, `var x = e`,
//! `echo`) is parsed by an indentation-based parser configured for Nim — NOT the brace parser.
//! Core subset only; the standard library is intentionally dropped.
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;
use alloc::vec::Vec;
use demos_core::python;
use easy_lang_sdk::{easy_lang_plugin, Plugin};

struct Nimo;
impl Plugin for Nimo {
    fn check(&self, src: &str) -> Result<(), &'static str> {
        python::parse_dialect(src, &python::NIM).map(|_| ()).map_err(|_| "nimo: rejected")
    }
    fn lower(&self, _s: &str) -> Result<&'static str, &'static str> { Err("nimo: use lower_program") }
    fn lower_program(&self, src: &str) -> Option<Vec<u8>> {
        let ast = python::parse_dialect(src, &python::NIM).ok()?;
        demos_core::emit_program(&ast).ok().and_then(|p| p.encode().ok())
    }
}
easy_lang_plugin!(Nimo);
