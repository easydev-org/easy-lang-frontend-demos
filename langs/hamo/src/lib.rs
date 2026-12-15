//! `hamo` — a real **Haskell** demo frontend. Layout-aware subset: function equations
//! `name args = expr`, function application by juxtaposition, operator precedence, `where` blocks
//! (indentation-defined), and `|` guards. NOT the brace parser. Type classes / monads / laziness are
//! runtime features, out of scope for a syntax demo.
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;
use alloc::vec::Vec;
use demos_core::haskell;
use easy_lang_sdk::{easy_lang_plugin, Plugin};

struct Hamo;
impl Plugin for Hamo {
    fn check(&self, src: &str) -> Result<(), &'static str> {
        haskell::parse(src).map(|_| ()).map_err(|_| "hamo: rejected")
    }
    fn lower(&self, _s: &str) -> Result<&'static str, &'static str> { Err("hamo: use lower_program") }
    fn lower_program(&self, src: &str) -> Option<Vec<u8>> {
        let ast = haskell::parse(src).ok()?;
        demos_core::emit_program(&ast).ok().and_then(|p| p.encode().ok())
    }
}
easy_lang_plugin!(Hamo);
