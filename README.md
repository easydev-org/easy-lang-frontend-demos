# easy-lang-frontend-demos

A collection of **mock frontends** (`*mo`) that each model the *syntax shape and core behavioural
subset* of a real-world language, translated onto the canonical **`easy-lang-ir`** and compiled
through the shared easy-lang pipeline. They are **not** full implementations — the goal is to prove
that "writing a frontend is enough": a language's surface + a few defining features lower onto the
one IR, and the same backends produce a real binary (or `.js` / `.wasm`) with no external runtime.

- No second IR: every demo emits `easy_lang_ir::Program` directly (via `FnBuilder`/`ProgramBuilder`).
- A demo only implements its own **parser**; the AST → IR emission (+ C++-style template
  instantiation) is shared in `crates/demos-core`.
- Each demo declares its **memory model** (`MemoryModel`), which selects a real IR instruction
  family — so different languages genuinely reclaim memory differently:
  - **Manual** — stack records + raw `MemAlloc/MemLoad/MemStore` (no reclamation code)
  - **Ownership** — stack values, frontend-checked moves (no runtime GC)
  - **Arc** — `NewObj/ObjRetain/ObjRelease` (real refcount instructions)
  - **Tracing** — `CollOp::NewList/NewDict` over the language-written mark-sweep runtime
  - **Dynamic** — `CollOp` heap referenced through dynamic cells (`RefNew/RefSet`)

## Demo languages

Naming: `[x][vowel]mo` (x = 1–2 letters; single-letter x ⇒ 4 letters, double-letter x ⇒ 5 letters).
`mo` = mock.

| # | Reference language | Demo | Primary target | Memory model | Core features modelled |
|---|---|---|---|---|---|
| 1 | **C / C++** (combined) | `cimo` | native | Manual (+ ARC-style objects for C++) | pointers/ref, `struct`, functions, raw syscalls; **C++ `template`** (compile-time instantiation), classes/objects |
| 2 | C# | `chamo` | native | Tracing | class/properties, `var`, `using`, LINQ-ish |
| 3 | Java | `jamo` | native | Tracing | class, static/instance methods, inheritance |
| 4 | Kotlin | `komo` | native | Tracing | `fun`/`:T`, `data class`, `when`, null-safety |
| 5 | Swift | `simo` | native | Arc | ARC class, value struct, `func:` |
| 6 | Go | `gomo` | native | Tracing | `:=`, `range`, struct, goroutine (simplified) |
| 7 | Rust | `rumo` | native | Ownership | ownership/move, `match`, `Result` |
| 8 | Zig | `zimo` | native | Manual | `var`/`const`, raw memory |
| 9 | Nim | `nimo` | native | Manual | indentation blocks, `proc`, static types |
| 10 | Python | `pyomo` | native | Dynamic | indentation blocks, dynamic list/dict, f-string |
| 11 | Ruby | `rbomo` | native | Dynamic | `def/end`, blocks, string interpolation |
| 12 | JavaScript | `jsomo` | native **and** js | Dynamic | `function/let`, object literals, arrays |
| 13 | TypeScript | `tsamo` | native **and** js | Dynamic | type erasure, `interface` |
| 14 | PHP | `phamo` | native | Dynamic | `$var`, `function`, assoc arrays |
| 15 | Dart | `damo` | native | Tracing | `void main()`, class, named params |
| 16 | Elm | `elomo` | native **and** js | Dynamic | type annotations, pure functions, `case..of` |
| 17 | Lua | `lumo` | native | Dynamic | `function/end`, table, 1-based indexing |
| 18 | Erlang | `eramo` | native | Dynamic | atoms, `-module`, messaging (simplified) |
| 19 | Elixir | `eximo` | native | Dynamic | `def/do-end`, pipe `\|>` |
| 20 | Haskell | `hamo` | native | Manual (lazy, simplified) | pattern matching, `where`, laziness (mock) |
| 21 | OCaml | `ocamo` | native | Tracing | `let…in`, `match`, variants |
| 22 | Racket | `rkimo` | native | Tracing | s-expressions, `define`, recursion |
| 23 | Clojure | `clomo` | native | Tracing | `(defn)`, vector/map literals |
| 24 | Pascal | `pamo` | native | Manual | `begin/end`, `procedure`, `:=` |
| 25 | Julia | `jumo` | native | Tracing | `function/end`, short functions, numeric |
| 26 | Scala | `scamo` | native | Tracing | `def`, case class, `match` |
| 27 | Groovy | `gromo` | native | Dynamic | dynamic `def`, GString |
| 28 | Crystal | `crimo` | native | Arc | Ruby syntax + static types |
| 29 | F# | `fsimo` | native | Tracing | `let`/pipe `\|>`, pattern matching, inference |

**Targets.** `jsomo` / `tsamo` / `elomo` are validated on **both** native and js (a target is a
build-time choice, not a property of the language — any demo can be compiled to any backend it
supports under the IR feature gate). The rest are validated on **native**. Nothing here depends on
an external runtime.

## Verification

Every demo is checked against the full pipeline, not just the parser:

- **All 29 plugins compile** to `wasm32-unknown-unknown` (`cargo build --release --target
  wasm32-unknown-unknown` → 29 `.wasm` files).
- **All demos lower to `easy_lang_ir::Program`** and run in the reference interpreter.
- **All 27 brace-based demos compile to a real native ELF** whose stdout must equal the
  interpreter's (easy-compiler `tests/demo_all_native.rs`); `cimo`/`chamo` are covered by
  `tests/demo_cimo.rs`.
- **Core semantics are observable, not decorative** (`tests/demo_semantics.rs`): static typing
  rejects `int x = true` while a dynamic demo accepts it; `rumo` rejects use-after-move while an
  owning ARC demo accepts it; ARC runs `deinit` at rc == 0; Erlang/Elixir `send`/`receive` deliver
  `ping=42`; `Mono` generics yield `twice__i64` while `Erasure` yields a single shared `twice`.

## Why this matters

The demo set exercises the framework's claim from `easy-compiler/docs/ir-capability-matrix.md`:
a frontend that lowers into the IR's capability set compiles directly, and the *memory model*
is expressed by choosing the right instruction family — not by a second IR. Languages whose needs
exceed the set are exactly the "real gaps" documented there (precise stack roots, handle-based
refs), which remain future work.
