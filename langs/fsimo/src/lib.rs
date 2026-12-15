//! `fsimo` — a real **F#** demo frontend. ML-family syntax: `let f x = expr`, application by
//! juxtaposition, `printfn`. Parsed by the ML-family parser configured for F# — NOT the brace
//! parser. Core subset only; the standard library and type providers are dropped.
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;
use alloc::vec::Vec;
use demos_core::haskell;
use easy_lang_sdk::{easy_lang_plugin, Plugin};

struct Fsimo;
impl Plugin for Fsimo {
    fn check(&self, src: &str) -> Result<(), &'static str> {
        haskell::parse_dialect(src, &haskell::FSHARP).map(|_| ()).map_err(|_| "fsimo: rejected")
    }
    fn lower(&self, _s: &str) -> Result<&'static str, &'static str> { Err("fsimo: use lower_program") }
    fn lower_program(&self, src: &str) -> Option<Vec<u8>> {
        let ast = haskell::parse_dialect(src, &haskell::FSHARP).ok()?;
        demos_core::emit_program(&ast).ok().and_then(|p| p.encode().ok())
    }
}
easy_lang_plugin!(Fsimo);
