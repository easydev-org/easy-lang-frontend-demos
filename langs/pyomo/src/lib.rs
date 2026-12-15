//! `pyomo` — a **Python-like** demo frontend. Real **indentation-based** syntax
//! (`def f(x):`, `if/elif/else:`, `while:`, `for x in range(n):`), parsed by its own parser — NOT
//! the brace parser. Core subset only; the standard library is intentionally dropped.
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;
use alloc::vec::Vec;
use demos_core::python;
use easy_lang_sdk::{easy_lang_plugin, Plugin};

struct Pyomo;
impl Plugin for Pyomo {
    fn check(&self, src: &str) -> Result<(), &'static str> {
        python::parse(src).map(|_| ()).map_err(|_| "pyomo: rejected")
    }
    fn lower(&self, _s: &str) -> Result<&'static str, &'static str> { Err("pyomo: use lower_program") }
    fn lower_program(&self, src: &str) -> Option<Vec<u8>> {
        let ast = python::parse(src).ok()?;
        demos_core::emit_program(&ast).ok().and_then(|p| p.encode().ok())
    }
}
easy_lang_plugin!(Pyomo);
