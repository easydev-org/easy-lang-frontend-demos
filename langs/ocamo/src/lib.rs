//! `ocamo` — a real **OCaml** demo frontend. ML-family syntax: `let f x = expr`, application by
//! juxtaposition, `print_int`. Parsed by the ML-family parser configured for OCaml — NOT the brace
//! parser. Core subset only; the standard library is dropped.
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;
use alloc::vec::Vec;
use demos_core::haskell;
use easy_lang_sdk::{easy_lang_plugin, Plugin};

struct Ocamp;
impl Plugin for Ocamp {
    fn check(&self, src: &str) -> Result<(), &'static str> {
        haskell::parse_dialect(src, &haskell::OCAML).map(|_| ()).map_err(|_| "ocamo: rejected")
    }
    fn lower(&self, _s: &str) -> Result<&'static str, &'static str> { Err("ocamo: use lower_program") }
    fn lower_program(&self, src: &str) -> Option<Vec<u8>> {
        let ast = haskell::parse_dialect(src, &haskell::OCAML).ok()?;
        demos_core::emit_program(&ast).ok().and_then(|p| p.encode().ok())
    }
}
easy_lang_plugin!(Ocamp);
