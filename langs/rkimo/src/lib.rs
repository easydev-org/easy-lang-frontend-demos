//! `rkimo` — a **Racket-like** demo frontend. Real **S-expression** surface syntax
//! (`(define (f x) ...)`, prefix operators), parsed by its own parser — NOT the brace parser.
//! Core subset only; edge features and the standard library are intentionally dropped.
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;
use alloc::vec::Vec;
use demos_core::sexpr;
use easy_lang_sdk::{easy_lang_plugin, Plugin};

struct Rkimo;
impl Plugin for Rkimo {
    fn check(&self, src: &str) -> Result<(), &'static str> {
        sexpr::parse(src, "print", false).map(|_| ()).map_err(|_| "rkimo: rejected")
    }
    fn lower(&self, _s: &str) -> Result<&'static str, &'static str> { Err("rkimo: use lower_program") }
    fn lower_program(&self, src: &str) -> Option<Vec<u8>> {
        let ast = sexpr::parse(src, "print", false).ok()?;
        demos_core::emit_program(&ast).ok().and_then(|p| p.encode().ok())
    }
}
easy_lang_plugin!(Rkimo);
