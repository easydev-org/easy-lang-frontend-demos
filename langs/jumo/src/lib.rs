//! `jumo` — a real **`end`-block** demo frontend (Julia). Syntax (`def`/`function ... end`,
//! `if`/`elsif`/`else`, `while ... end`, `for x in range(n)`) is parsed by its own end-block parser
//! — NOT the brace parser. Core subset only; the standard library is intentionally dropped.
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;
use alloc::vec::Vec;
use demos_core::endblock;
use easy_lang_sdk::{easy_lang_plugin, Plugin};

struct Jumo;
impl Plugin for Jumo {
    fn check(&self, src: &str) -> Result<(), &'static str> {
        endblock::parse(src, &endblock::JULIA).map(|_| ()).map_err(|_| "jumo: rejected")
    }
    fn lower(&self, _s: &str) -> Result<&'static str, &'static str> { Err("jumo: use lower_program") }
    fn lower_program(&self, src: &str) -> Option<Vec<u8>> {
        let ast = endblock::parse(src, &endblock::JULIA).ok()?;
        demos_core::emit_program(&ast).ok().and_then(|p| p.encode().ok())
    }
}
easy_lang_plugin!(Jumo);
