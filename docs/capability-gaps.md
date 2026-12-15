# Framework capability gaps found by the demos

Building 29 `*mo` frontends against `easy-lang-ir` + the shared pipeline surfaced both **real
capabilities** and **gaps**. This is the honest ledger — what the framework does today, and what it
still cannot express, so "write a frontend and you're done" is measured, not asserted.

## What the framework genuinely supports (proven by the demos)

| Capability | How a demo proves it | Evidence |
|---|---|---|
| **Static vs dynamic typing** | `jamo` (Java) rejects `int x = true`; `pyomo` (Python) accepts it | `demos-core::typecheck`, `tests/demo_semantics.rs` |
| **Weak typing** (implicit numeric conv) | `cimo`/`pamo` use `TypeStrategy::WeakStatic` (no strict check) | `typecheck` skips WeakStatic |
| **Ownership / move checking** | `rumo` (Rust) rejects use-after-move as a compile error | `demos-core::ownership`, `tests/demo_semantics.rs` |
| **ARC (refcount)** | `cimo`/`crimo`/`simo` insert `ObjRetain`/`ObjRelease`; native prints `deinit` at rc==0 | `emit_stmt_arc`, `tests/demo_semantics.rs` |
| **Tracing GC** | `jamo`/`gomo`/`komo` collections lower to `CollOp` over the mark-sweep runtime | `MemoryModel::Tracing` |
| **Dynamic refcount+cycle** | `pyomo`/`rbomo`/`jsomo` use `MemoryModel::Dynamic` | `MemoryModel::Dynamic` |
| **Generics by monomorphization** | `cimo` `twice<i64>`/`twice<str>` become distinct functions | `tests/demo_semantics.rs` |
| **Generics by erasure** | `jamo`/`komo`/`tsamo` share ONE implementation under the bare name (no per-type copies) — observably different from Mono | `demos-core::generics_tests` |
| **Generics by dictionary** | `hamo` (Haskell) shares one impl + a runtime type witness (mock: no monomorphization) | `demos-core::generics_tests` |
| **Dynamic-map generics** | `pyomo`/`lumo` etc. resolve types at runtime (no static instantiation) | `GenericsStrategy::DynamicMap` |
| **Classes + methods + `this`** | `cimo`/`chamo` class field read through a method | `tests/demo_cimo.rs` |
| **C++ templates** | `cimo` `template<typename T>` + explicit instantiation | `tests/demo_cimo.rs` |

## Real gaps the demos exposed (fixed during this work)

1. **`WasmPlugin::check` treated `reject()==1` as accept** (only `r<0` was an error). A plugin that
   rejected (e.g. `rumo` on a use-after-move) passed `check`. **Fixed.**
2. **ARC insertion released non-object values** (ints) → native segfault. **Fixed**: only
   object-producing expressions are tracked as owners.
3. **Emitter only knew `print`**, not `println`/`puts`/`echo`/`printfn`/`writeln` → every non-`print`
   demo's output call was "unknown function". **Fixed**: the language's `print_builtin` is normalized
   to `print` at parse time.
4. **Value-record field assignment** returned a new record but didn't rebind the variable → interpreter
   and native disagreed (0 vs 9). **Fixed** by rebinding.

## Real gaps that remain (framework limitations to close)

| Gap | Blocked demos | Why it needs IR work |
|---|---|---|
| **Exact stack roots / stack maps** | a faithful JVM/.NET/Go GC that scans the native stack | collector needs compiler-generated liveness |
| **Handle-based (moving) GC** | generational/compacting collectors (JVM, V8, Go) | `Handle` is a non-moving slab index today |
| **Preemptive scheduling** | BEAM-accurate Erlang/Elixir preemption | only cooperative `Tick`/`CtxSwitch` exist |
| **True lazy evaluation** | ✅ **interpreter and native** (`MakeThunk`/`Force`, `tests/laziness.rs`); native emits a direct call to the thunk target (or dynamic apply across a boundary). Missing only *sharing* (call-by-name, not call-by-need) | residual: memoization |
| **First-class type-class dictionaries at runtime** | Haskell/Swift witness tables (currently config-only) | dictionary must be a real value passed at runtime |
| **Exceptions / unwind** | Kotlin/Java/C# `try/catch` (currently `Result` only) | no unwind in the IR |
| **Generic type *parameters on IR functions*** | erasure that inspects `T` at runtime (reified generics) | `Func` has no type-parameter slot |
| **SIMD** | numeric demos that would vectorize (currently scalar) | no vector types/ops |

## How each demo declares its dimensions

`demos-core::Syntax` carries `memory: MemoryModel`, `types: TypeStrategy`, `generics:
GenericsStrategy`; `emit_program` runs `typecheck` (static languages) and selects instruction
families by `MemoryModel`. `ownership::check` runs for ownership languages. So the demos are not
syntax-only: a `rumo` program is *move-checked*, a `cimo` class is *refcounted*, a `jamo` program is
*type-checked*, and `cimo` templates are *monomorphized* — each verified in `tests/demo_semantics.rs`.


## Update: IR capabilities added this round

- **Laziness** (`MakeThunk`/`Force`): interpreter implements real deferred evaluation (unforced thunk
  does not run). Native lowered from stub to a deferred `call_indirect`; **`ProgramBuilder::build`
  now remaps `MakeThunk`/`SpawnTask`/`GenNew`/`FnAddr` targets** (a real bug: previously only
  `Call`/`MakeClosure` were remapped, so a reordered thunk called the wrong function and recursed).
  Native now evaluates thunks correctly too (a direct call to the target for same-function forces,
  the dynamic-apply path across boundaries); the reachability scan follows `MakeThunk` targets.
  Residual: no sharing/memoization (call-by-name, not call-by-need).
- **BEAM-style messaging** (`SendMsg`/`RecvTag`): already real in backend; demos now use it
  (`send`/`receive`), verified `ping=42`.

## Verification of the whole set

- **29/29** plugins build to wasm.
- **27/27** brace demos lower → interpret → compile to native ELF with identical stdout
  (`easy-compiler/tests/demo_all_native.rs`); `cimo`/`chamo` covered separately.
- `jsomo`/`tsamo`/`elomo` additionally validated on the js backend.
