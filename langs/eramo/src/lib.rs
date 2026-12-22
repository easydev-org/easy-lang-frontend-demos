//! `eramo` — a real **Erlang** demo frontend. Syntax (`-module(name).`, `f(Args) -> Body.` with
//! `.`-terminated clauses, comma-sequenced bodies, `io:format`) is parsed by its own Erlang parser —
//! NOT the brace parser. Core subset: `spawn(fun)`/`self()`/`Pid ! Msg`/selective `receive` run on
//! the runtime's cooperative process scheduler; guards and a common BIF/stdlib subset are supported.
//! Preemptive scheduling: each process is charged BEAM-style reductions at every instruction and
//! loop back-edge and is preempted after a bounded slice (a CPU-bound loop cannot starve peers).
//! OTP `gen_server` and `supervisor` behaviours are modelled on top of these real processes: a
//! supervisor is a spawned process running a message loop with child specs, restart policies
//! (`temporary`/`transient`/`permanent`) and the `which_children`/`count_children`/
//! `terminate_child`/`restart_child`/`delete_child`/`start_child` API.
//! Real OS-thread parallelism: `erlang:system_flag(schedulers_online, N)` with N > 1 runs each
//! spawned process on its own host OS thread (private interpreter, shared mutex-protected
//! mailboxes / liveness / exit status, Erlang copy semantics on `!`); N = 1 keeps the
//! deterministic cooperative scheduler.
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;
use alloc::vec::Vec;
use demos_core::erlang;
use easy_lang_sdk::{easy_lang_plugin, Plugin};

struct Eramo;
impl Plugin for Eramo {
    fn check(&self, src: &str) -> Result<(), &'static str> {
        erlang::parse(src).map(|_| ()).map_err(|_| "eramo: rejected")
    }
    fn lower(&self, _s: &str) -> Result<&'static str, &'static str> { Err("eramo: use lower_program") }
    fn lower_program(&self, src: &str) -> Option<Vec<u8>> {
        let ast = erlang::parse(src).ok()?;
        demos_core::emit_program(&ast).ok().and_then(|p| p.encode().ok())
    }
}
easy_lang_plugin!(Eramo);
