//! `damo` — a **Dart-like** demo frontend (mock). Core subset only; edge features and the
//! standard library are intentionally dropped. Built on the shared configurable brace parser.
//! The `dart:mirrors` reflection subset (Symbols, `reflect`/`reflectClass`, InstanceMirror and
//! ClassMirror field/method access, `instanceMembers`, `newInstance`) is lowered by the shared
//! brace parser + emitter to compile-time class-graph dispatch helpers (target-agnostic IR).
//! Dart reified generics (`class Box<T>`, `T id<T>(T x)`, `x is Box<int>`, `runtimeType` with
//! type arguments, `$T` interpolation) are monomorphized per type argument with the concrete type
//! arguments stored on instances as runtime metadata.
//! `dart:` library coverage: `dart:math` (`sqrt`/`exp`/`log`/`sin`/`cos`/`pow`/`max`/`min`/`pi`/`e`,
//! seeded `Random` matching the Dart VM PRNG), `dart:convert` (`jsonEncode`/`jsonDecode`,
//! `utf8.encode`/`decode`, `base64.encode`/`decode`), `dart:collection` (`Queue`, `HashSet`,
//! `List.unmodifiable`), `Duration`, `DateTime.utc`, `StringBuffer`, `Uri.parse`, `RegExp`, and
//! `dart:async` (`Timer`, `StreamController`, `Completer`), `dart:ffi` `Struct`/`Union` compound types
//! (`@Int32`-style fields, `sizeOf<T>`, `.ref` field access over native memory, nested struct fields,
//! `@Array(N)` inline array fields with chained/indexed access, `Pointer<Struct>`/`Pointer<T>`
//! fields with linked-structure traversal, and `NativeCallable<Sig>.isolateLocal` real libffi
//! callbacks for `qsort` comparators), `Finalizer`/`NativeFinalizer` (`attach`/`detach`: core `Finalizer`
//! attachments are recorded and each still-attached callback runs once at isolate shutdown in
//! attachment order with its token; `detach(token)` removes one attachment; `NativeFinalizer` `detach:` keys,
//! `NativeFinalizer.callback`, `Pointer.fromAddress`, `lib.lookup<NativeFunction<Sig>>(...)` +
//! `.cast()`/`.asFunction<DartSig>()`, native shutdown callbacks), variadic FFI calls (`VarArgs<(...)>` via `ffi_prep_cif_var`)
//! and `@Array(N)` arrays of pointers (`Array<Pointer<T>>`), `Process.start`
//! (`Future<Process>`, `stdout`/`stderr` `.transform(utf8.decoder).join()/listen`, `exitCode`, `pid`,
//! interactive `stdin.write/writeln/close` piping, `kill()`), `ReceivePort.listen` multi-isolate delivery,
//! HTTPS `HttpClient` (`getUrl(Uri.parse('https://...'))`, `resp.headers.value(name)`, TLS via the
//! host trust store / `SSL_CERT_FILE`), `BigInt` arbitrary-precision integers
//! (`BigInt.parse`/`from`, arithmetic, `toRadixString`, `pow`/`gcd`, comparisons), `dart:io` (`File`/`Directory`
//! read/write/append/copy/delete/list via real host filesystem intrinsics, `Platform`), and the
//! advanced `dart:convert` codecs (`base64Url`, `ascii`, `LineSplitter`, `JsonEncoder.withIndent`,
//! JSON `null`) plus a backtracking `RegExp` engine (capture/named groups, lookaround,
//! backreferences, word boundaries, flags, replace/split, `unicode: true` `\p{...}` property
//! escapes), and `dart:io` process/environment/HTTP support (`Process.runSync`,
//! `Platform.environment`, loopback `HttpServer`/`HttpClient`, raw `ServerSocket`/`Socket`),
//! `dart:ffi` (`DynamicLibrary.open`/`lookupFunction` with real host symbols, native pointer
//! memory via `malloc`/`cast`/typed byte access), and `dart:isolate`
//! (`ReceivePort`/`SendPort`, `Isolate.spawn` worker functions and closures).
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;
use alloc::vec::Vec;
use demos_core::{brace, MemoryModel};
use demos_core::brace::Syntax;
use easy_lang_sdk::{easy_lang_plugin, Plugin};

const SYN: Syntax = Syntax {
    decl_keywords: &["var", "int", "double", "bool", "final", "String", "const"],
    func_keyword: "void",
    class_keyword: "class",
    semicolon_optional: true,
    print_builtin: "print",
    types: demos_core::TypeStrategy::StaticGeneric,
    generics: demos_core::GenericsStrategy::Mono,
    memory: MemoryModel::Tracing,
    implicit_return: false,
    host_jvm: false,
    host_clr: false,
    host_js: false,
    kotlin: false,
    dart: true,
};

struct Damo;
impl Plugin for Damo {
    fn check(&self, src: &str) -> Result<(), &'static str> {
        brace::parse(src, &SYN).map(|_| ()).map_err(|_| "damo: rejected")
    }
    fn lower(&self, _s: &str) -> Result<&'static str, &'static str> { Err("damo: use lower_program") }
    fn lower_program(&self, src: &str) -> Option<Vec<u8>> {
        let ast = brace::parse(src, &SYN).ok()?;
        demos_core::emit_program(&ast).ok().and_then(|p| p.encode().ok())
    }
}
easy_lang_plugin!(Damo);
