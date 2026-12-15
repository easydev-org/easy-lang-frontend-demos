//! `clomo` — a **Clojure-like** demo frontend. Real **S-expression** surface syntax
//! (`(defn f [x] ...)`, binding vectors, prefix operators), parsed by its own parser — NOT the
//! brace parser. Core subset only; the standard library is intentionally dropped.
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;
use alloc::vec::Vec;
use demos_core::sexpr;
use easy_lang_sdk::{easy_lang_plugin, Plugin};

struct Clomo;
impl Plugin for Clomo {
    fn check(&self, src: &str) -> Result<(), &'static str> {
        sexpr::parse(src, "println", true).map(|_| ()).map_err(|_| "clomo: rejected")
    }
    fn lower(&self, _s: &str) -> Result<&'static str, &'static str> { Err("clomo: use lower_program") }
    fn lower_program(&self, src: &str) -> Option<Vec<u8>> {
        let ast = sexpr::parse(src, "println", true).ok()?;
        demos_core::emit_program(&ast).ok().and_then(|p| p.encode().ok())
    }
}
easy_lang_plugin!(Clomo);
