//! `komo` — a **Kotlin-like** demo frontend (mock). Core subset only; edge features and the
//! standard library are intentionally dropped. Built on the shared configurable brace parser.
//! Coroutines run on the cooperative virtual-time scheduler: `runBlocking`/`launch`/`async`/
//! `coroutineScope`/`supervisorScope`/`withContext`/`withTimeoutOrNull`, `delay`/`yield`/`join`/
//! `await`/`cancel`, suspension inside loops and branches (CPS transform), `flow`/`flowOf`/
//! `collect`/`map`/`filter`, `Channel` send/receive, `Mutex.withLock`, and `try/finally` cleanup
//! on cancellation. Dispatcher/coroutine-context parity: `Dispatchers.Default`/`IO`/`Unconfined`,
//! `newSingleThreadContext`, `withContext`, `CoroutineName` + `coroutineContext[CoroutineName]`
//! inheritance, `CoroutineStart.LAZY` (`isActive`/`start()`/`join()`/`await()`), atomics
//! (`AtomicInteger`/`AtomicBoolean`/`AtomicReference`), `synchronized`, `thread { }.join()`,
//! `lazy { }.value`, `Thread.currentThread().name`, and `async` × `awaitAll()`.\n//! `java.*` interop on the JVM target (real JDK calls, mirrored by the interpreter): `java.time`\n//! (`LocalDate`/`Duration`/`DateTimeFormatter`), `String.format`/`valueOf`/`join`/`repeat`, `Math`,\n//! `Character`, `Integer`/`Long`, `java.util` (`Objects`/`HashMap`/`ArrayList`/`Collections`),\n//! `java.nio.file.Paths`/`Files`, and `StringBuilder`.
//! Advanced Flow surface: flow operators (`take`/`drop`/`first`/`last`/`single`/`fold`/`reduce`/
//! `onEach`/`onStart`/`onCompletion`/`distinctUntilChanged`/`takeWhile`/`dropWhile`/`flatMapConcat`/
//! `zip`/`chunked`/`scan`/`collectIndexed`/`count`), `emptyFlow`, `asFlow`, `MutableStateFlow`
//! (`value`/`update`), `MutableSharedFlow` (`replay`, `replayCache`), and `select<T> { ... }`
//! (`Deferred.onAwait`, `Channel.onReceive`, `onTimeout`). Hot flows: `MutableSharedFlow`
//! broadcast/replay to concurrent collectors and `MutableStateFlow` conflation.
//! Coroutine context keys and thread-context elements: `coroutineContext[ContinuationInterceptor]`
//! (dispatcher identity), `coroutineContext[Job]`, `ThreadLocal.asContextElement(value)` applied on
//! coroutine resume and restored afterwards (across `launch`/`withContext`/`delay`/nested children,
//! combinable via `+`), `kotlin.concurrent.thread { }.join()` with captured-variable mutation, and
//! `MutableStateFlow` updates from `Dispatchers.Default`/`IO`.
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;
use alloc::vec::Vec;
use demos_core::{brace, MemoryModel};
use demos_core::brace::Syntax;
use easy_lang_sdk::{easy_lang_plugin, Plugin};

const SYN: Syntax = Syntax {
    decl_keywords: &["val", "var", "let"],
    func_keyword: "fun",
    class_keyword: "class",
    semicolon_optional: true,
    print_builtin: "println",
    types: demos_core::TypeStrategy::StaticGeneric,
    generics: demos_core::GenericsStrategy::Erasure,
    memory: MemoryModel::Tracing,
    implicit_return: false,
    // Kotlin on the JVM: `java.*` classes (`java.time`, `java.util`, `java.io`, `java.nio.file`,
    // `java.lang.String.format`, ...) map to real JDK calls on the JVM target, with the same
    // semantics mirrored by the reference interpreter.
    host_jvm: true,
    host_clr: false,
    host_js: false,
    kotlin: true,
    dart: false,
};

struct Komo;
impl Plugin for Komo {
    fn check(&self, src: &str) -> Result<(), &'static str> {
        brace::parse(src, &SYN).map(|_| ()).map_err(|_| "komo: rejected")
    }
    fn lower(&self, _s: &str) -> Result<&'static str, &'static str> { Err("komo: use lower_program") }
    fn lower_program(&self, src: &str) -> Option<Vec<u8>> {
        let ast = brace::parse(src, &SYN).ok()?;
        demos_core::emit_program(&ast).ok().and_then(|p| p.encode().ok())
    }
    /// Kotlin/JVM: the language targets the JVM (plus the portable backends for the pure-Kotlin
    /// subset — `java.*` interop requires the JVM target and is rejected elsewhere).
    fn targets(&self) -> u32 {
        easy_lang_sdk::TARGET_ALL
    }
}
easy_lang_plugin!(Komo);


#[cfg(test)]
mod tmp_debug_tests {
    use super::*;
    #[test]
    fn dbg_kt_parse() {
        let srcs = [
            "fun main() { val ch = Channel<Int>(2); ch.send(7); println(ch.receive()); ch.close() }",
            "fun main() { val f = flowOf(1, 2, 3); println(f) }",
            "fun main() { val f = flow { emit(1); emit(2) }; println(f) }",
            "fun main() { val m = Mutex(); m.withLock { println(1) } }",
            "fun main() { val x = withContext(Dispatchers.Default) { 42 }; println(x) }",
            "fun main() { supervisorScope { println(1) } }",
            "fun main() { println(withTimeoutOrNull(10) { 5 }) }",
            "fun main() { val a = async { 1 }; val b = async { 2 }; println(listOf(a, b).awaitAll()) }",
            "fun main() { val xs = listOf(1, 2); xs.map { it * 2 }; println(xs) }",
        ];
        for src in srcs {
            match brace::parse(src, &SYN) {
                Ok(ast) => { for f in &ast.funcs { eprintln!("SRC {:?} => FN {} body={:?}", &src[..30], f.name, f.body); } }
                Err(e) => eprintln!("SRC {:?} => ERR {e}", &src[..30]),
            }
        }
    }
}
