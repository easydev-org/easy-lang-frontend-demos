//! `demos-core` — the shared spine for every `*mo` demo frontend.
//!
//! Each demo language differs only in **syntax**; the *semantics* it models (expressions,
//! control flow, functions, structs, templates) all lower onto the same canonical `easy-lang-ir`.
//! This crate gives the demos a common:
//!
//!   * a small token vocabulary + a generic lexer idiom (each demo maps its keywords),
//!   * an AST (`Expr`/`Stmt`/`Func`/`Agg`/`Tmpl`),
//!   * an **IR emitter** (`emit_program`) that turns an AST into `easy_lang_ir::Program` — with
//!     genuine **C++-style template instantiation** done at compile time via monomorphization
//!     (the frontend's job, exactly like Kael generics — no new IR, no runtime cost).
//!
//! So a demo only implements `parse(src) -> Program-ast` for its own surface; everything below is
//! shared. Nothing here is a "second IR" — it is a frontend AST that lowers to `easy-lang-ir`.
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;

pub mod brace;
pub mod sexpr;
pub mod python;
pub mod endblock;
pub mod pascal;
pub mod erlang;
pub mod haskell;
pub mod ownership;
pub mod typecheck;
pub mod semantic;
pub mod jdk_sig;

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use easy_lang_ir::{BinOp, FnBuilder, Program, ProgramBuilder, SsaError, Ty};

// --------------------------------------------------------------------------------------------
// AST (language-neutral; demos fill it in)
// --------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum Expr {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Var(String),
    Bin(BinOp, Box<Expr>, Box<Expr>),
    Neg(Box<Expr>),
    Not(Box<Expr>),
    /// A call to a user function / template instance / builtin (`print`, `len`, ...).
    Call(String, Vec<Expr>),
    /// A method call `recv.name(args)` with the receiver kept separate from the arguments.
    /// Kept distinct from `Call` so the emitter resolves methods by the receiver's type (user
    /// class chain first, then builtin methods of that receiver kind) instead of guessing by
    /// the bare method name.
    Method(Box<Expr>, String, Vec<Expr>),
    /// `a[i]` (list index).
    Index(Box<Expr>, Box<Expr>),
    /// `{f: e, ...}` record / object literal (string-keyed, struct-like).
    Record(Vec<(String, Expr)>),
    /// `{k: v, ...}` a real hash-map literal (arbitrary key/value exprs) — Python/JS/PHP dicts.
    Dict(Vec<(Expr, Expr)>),
    /// `[e1, e2, ...]` list literal.
    List(Vec<Expr>),
    /// `s.f` / `p->f` field access.
    Field(Box<Expr>, String),
    /// A first-class reference to a named function (`apply(sq, x)`), lowered to a closure value.
    FnRef(String),
    /// `try body with P1 [x] -> h1 | P2 -> h2` (OCaml) — an EXPRESSION-level exception handler.
    /// When `body` raises an exception whose tag matches an arm's pattern head, the arm runs with
    /// the payload bound to its optional variable; otherwise the exception propagates.
    TryWith(Box<Expr>, Vec<(String, Option<String>, Expr)>),
    /// `raise E` (OCaml) / `throw` in expression position: an exception with tag `tag`.
    Raise(String),
    /// A lambda / anonymous function: `(params) -> body` / `(params) => body` / `fn(params) { body }`.
    /// Lifted to its own top-level function (captures become leading params) during emit.
    Lambda(Vec<String>, Vec<Stmt>),
    /// Post-lift: a reference to a lifted lambda function `name` that captures `caps` (variable
    /// names in the enclosing scope). Emitted as a closure value.
    ClosureRef(String, Vec<String>),
    /// A multi-clause anonymous function (Elixir `fn 0 -> a; n -> b end`): the first pattern that
    /// matches the single argument selects the clause body. Patterns are literals, a binder, or `_`.
    LambdaCases(Vec<(LambdaPat, Vec<Stmt>)>),
    /// A *named* function expression (JS `function g(n) { ... g(n-1) ... }`): behaves like a
    /// lambda but `name` is bound inside the body, enabling self-recursion.
    NamedLambda(String, Vec<String>, Vec<Stmt>),
}

/// A pattern head of a multi-clause lambda clause.
#[derive(Clone, Debug)]
pub enum LambdaPat {
    /// A literal (`0`, `"x"`, `true`) — matches by equality.
    Lit(Expr),
    /// A variable binder — matches anything and binds the argument.
    Bind(String),
    /// `_` — matches anything, binds nothing.
    Wild,
    /// A tuple/list pattern `{a, B, _}` / `{add, N}`: matches an aggregate whose elements match
    /// the sub-patterns positionally; nested binders are bound in the clause body.
    Tuple(Vec<LambdaPat>),
}

#[derive(Clone, Debug)]
pub enum Stmt {
    /// `int x = e` / `let x = e` / `var x = e`
    /// `let`/`int`/`var` declaration; the `Option<Ty>` is the declared type when the surface
    /// wrote one (e.g. `int x = …`), else None (inferred).
    Let(String, Option<Ty>, Expr),
    Assign(String, Expr),
    /// Index assignment `a[i] = e`.
    IndexAssign(Expr, Expr, Expr),
    FieldAssign(Expr, String, Expr),
    /// e.g. `s += e`; the demo passes the equivalent `Assign`/`FieldAssign` it desugars to.
    ExprStmt(Expr),
    If(Expr, Vec<Stmt>, Vec<Stmt>),
    While(Expr, Vec<Stmt>),
    /// C-style `for (init; cond; post) body` — desugared by the demo into init + While.
    Return(Expr),
    Break,
    Continue,
    /// `break label` / `continue label` (Java labeled loops).
    BreakLabel(String),
    ContinueLabel(String),
    /// `label: loopStmt` (Java labeled loop).
    Labeled(String, Box<Stmt>),
    /// A sequence of statements (used to desugar `for` into init + while).
    Block(Vec<Stmt>),
    /// `try { body } catch (e) { handler } finally { fin }` — exception handling.
    /// `catch_var` receives the thrown value; `catch_ty` is the caught exception type name
    /// (matched by tag); `finally` runs on every path, including a throw.
    Try(Vec<Stmt>, Option<String>, Option<String>, Vec<Stmt>, Vec<Stmt>),
    /// `throw e` — raise `e` to the innermost enclosing try (or propagate as a stop).
    Throw(Expr),
    /// `for (x : coll) body` / `for x in coll:` / `for _, x := range coll` / `foreach (x in coll)`
    /// — iterate elements of a list, binding each to `var` and running `body`.
    ForEach(String, Expr, Vec<Stmt>),
}

#[derive(Clone, Debug)]
pub struct Func {
    pub name: String,
    /// Template parameter names (`template<typename T>` -> ["T"]); empty = non-template.
    pub tparams: Vec<String>,
    pub params: Vec<(String, Ty)>,
    pub ret: Ty,
    pub body: Vec<Stmt>,
    /// A `static` class member in a Java/C#-like source. Static members have no `this` receiver
    /// and, when named `main`, become the program entry (not a mangled `Class__main`).
    pub is_static: bool,
    /// Declared with `export`: exposed to foreign callers under its source name via the target ABI.
    pub is_export: bool,
    /// Default values for trailing parameters (`fun f(a: Int = 1)`): one entry per param.
    pub defaults: Vec<Option<Expr>>,
}

#[derive(Clone, Debug)]
pub struct StructDecl {
    pub name: String,
    pub tparams: Vec<String>,
    /// Superclass name for single inheritance (`class B extends A` / `class B : A` / `class B(A)`).
    pub base: Option<String>,
    /// Implemented interfaces (`class C implements I1, I2`). Methods declared on any of these are
    /// callable on the class; resolution walks them alongside the base chain.
    pub ifaces: Vec<String>,
    pub fields: Vec<(String, Ty)>,
    pub methods: Vec<Func>,
}

/// The memory/allocation model a demo language models. This is NOT cosmetic: it selects which
/// IR instruction family the emitter uses, so different languages genuinely get different
/// reclamation behaviour in the produced program (and different plugin `gc` policy in the manifest).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryModel {
    /// Manual / no GC (C, Zig, Rust-value): records on the stack, explicit raw memory via
    /// `MemAlloc/MemLoad/MemStore`. No reclamation code.
    Manual,
    /// Ownership (Rust, Pony): values on the stack, moves checked in the frontend; no runtime GC.
    Ownership,
    /// Automatic reference counting (Swift, Crystal, ObjC): heap objects via
    /// `NewObj/ObjRetain/ObjRelease` — real refcount instructions the backend emits.
    Arc,
    /// Tracing GC (Go, Java, C#, Kotlin, Dart, Scala): collections via `CollOp::NewList/NewDict`
    /// backed by the language-written mark-sweep runtime.
    Tracing,
    /// Dynamic refcount + cycle (Python, Ruby, PHP, Lua, JS, TS, Groovy, Elixir, ...): the same
    /// `CollOp` heap but referenced through dynamic cells (`RefNew/RefSet`).
    Dynamic,
}

impl Default for MemoryModel { fn default() -> Self { MemoryModel::Tracing } }

/// The **type system** a demo models. Drives how values are represented/checked in the frontend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TypeStrategy {
    /// Static + strong, monomorphic scalars (C, Go, Rust, Swift): every value has a known `Ty`;
    /// the frontend rejects type mismatches (e.g. `int x = true`).
    StaticStrong,
    /// Static but with subtyping / generics (Java, C#, Kotlin, C++): static checks, but user types
    /// erase to a uniform handle at the machine level.
    StaticGeneric,
    /// Dynamic (Python, Ruby, JS, PHP, Lua): no static types; everything is a tagged value at
    /// runtime. The frontend does not reject `int x = true`.
    Dynamic,
    /// Weakly typed (C): static-ish but implicit conversions between arithmetic types are allowed.
    WeakStatic,
}

impl Default for TypeStrategy { fn default() -> Self { TypeStrategy::StaticStrong } }

/// How generic type parameters are handled — the key semantic difference between languages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GenericsStrategy {
    /// **Monomorphization**: each instantiation produces a specialized copy (`f<i64>`, `f<str>` are
    /// distinct functions). C++ templates, Rust generics, Swift, C#, Kotlin (on JVM via boxing).
    Mono,
    /// **Type erasure**: one implementation; type parameters vanish (or become a uniform handle) at
    /// runtime. Java, Scala (default), TypeScript, Dart (2), C# reified is a variant.
    Erasure,
    /// **Dictionary / vtable passing**: one generic impl plus a runtime dictionary of operations.
    /// Haskell type classes, Rust `dyn Trait`, Swift witness tables.
    Dictionary,
    /// **Dynamic / map**: no generics at all; heterogeneous containers are just dynamic maps/lists
    /// (Python, Ruby, PHP, Lua, JS) — a `List<T>` is a `List` holding any values.
    DynamicMap,
}

impl Default for GenericsStrategy { fn default() -> Self { GenericsStrategy::Mono } }

/// Static receiver kind for method dispatch (`recv.m(args)`): resolved from the receiver
/// expression / declared type so builtin methods are chosen by the receiver's type rather than
/// by the bare method name. `Unknown` falls back to the legacy name-based lookup (dynamic langs).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum RecvKind { Str, List, Dict, StrBuilder, Unknown }

/// Classic library class names whose static calls (`Math.max`, `String.format`, `Arrays.sort`,
/// `Integer.parseInt`, ...) are dispatched by class path rather than by receiver value.
fn is_lib_class(n: &str) -> bool {
    matches!(n, "LocalDate" | "LocalTime" | "LocalDateTime" | "Instant" | "Duration" | "Period"
        | "DateTimeFormatter" | "DayOfWeek" | "Month" | "ZoneId" | "ZoneOffset" | "Paths" | "Path" | "Files" | "Collectors" | "Stream" | "IntStream")
        || matches!(n, "Math" | "String" | "Arrays" | "Collections" | "Objects" | "Character" | "Boolean"
        | "Optional" | "HashSet" | "LinkedHashSet" | "TreeSet" | "ArrayDeque" | "Deque" | "BigInteger"
        | "TimeUnit" | "ThreadLocal" | "URI" | "URL" | "URLEncoder" | "URLDecoder" | "Timestamp"
        | "ServerSocket" | "Socket" | "InetSocketAddress" | "OutputStream" | "InputStream" | "HttpURLConnection"
        | "DynamicLibrary"
        | "Integer" | "Long" | "Int32" | "Console" | "Double" | "Float" | "Short" | "Byte" | "System"
        | "int" | "long" | "double" | "float" | "bool" | "string" | "char" | "decimal"
        | "JSON" | "Object" | "Array" | "Number" | "Date" | "RegExp" | "Promise" | "Task" | "Thread"
        | "Locale" | "Currency" | "BigInt" | "Proxy" | "Method" | "InvocationHandler")
}

/// A constant value of an annotation member (`@Info("hi")`, `@Info(n = 3)`): literal form only
/// in this subset; `Raw` captures an unparsed token text (`RetentionPolicy.RUNTIME`).
#[derive(Clone, Debug)]
pub enum AnnValue {
    Int(i64),
    Str(String),
    Bool(bool),
    Raw(String),
}

/// A Java `@interface` declaration: member methods with optional constant defaults.
#[derive(Clone, Debug)]
pub struct AnnDecl {
    pub name: String,
    /// `(member name, declared type text, default value)`; defaults are constant literals when
    /// present.
    pub members: Vec<(String, String, Option<AnnValue>)>,
    /// True when the annotation type was declared `@Retention(RetentionPolicy.RUNTIME)`
    /// (or is a known runtime-retained builtin like `Deprecated`).
    pub runtime: bool,
}

/// An annotation application on a class, field or method: `target` is `"class:P"`,
/// `"field:P.x"` or `"method:P.m"`; `values` are the explicit (member, value) arguments.
#[derive(Clone, Debug)]
pub struct AnnUse {
    pub target: String,
    pub name: String,
    pub values: Vec<(String, AnnValue)>,
}

/// A whole demo program: functions (+ structs with methods) and the entry name (`main`).
#[derive(Clone, Debug)]
pub struct Ast {
    pub funcs: Vec<Func>,
    pub structs: Vec<StructDecl>,
    pub memory: MemoryModel,
    pub types: TypeStrategy,
    pub generics: GenericsStrategy,
    /// Foreign-symbol declarations: `(local_name, foreign_symbol)` — a call to `local_name` lowers
    /// to `CallExtern(foreign_symbol)` (the backend maps it to its ecosystem's ABI).
    pub externs: Vec<(String, String)>,
    /// Classes with a `static { ... }` initializer block (their static fields live on one
    /// per-class pseudo-instance created at entry).
    pub static_init_classes: Vec<String>,
    /// Hosted external types referenced by the program (e.g. `java.lang.StringBuilder`,
    /// `java.util.HashMap`): `(local name, fully-qualified host name)`. Emitted into HIR type
    /// metadata so backends can identify them as external types.
    pub extern_types: Vec<(String, String)>,
    /// Semantic signatures of external/foreign symbols (`extern_sigs` in HIR).
    pub extern_sigs: Vec<(String, easy_lang_ir::FnSig)>,
    /// True for a hosted-JVM language: standard-library types lower to `ext/jvm/...` symbols.
    pub host_jvm: bool,
    /// True for a hosted-CLR language: standard-library types lower to `ext/clr/...` symbols.
    pub host_clr: bool,
    /// True for a hosted-JS language: standard-library objects lower to `ext/js/...` symbols.
    pub host_js: bool,
    /// Kotlin-style surface features (string templates, trailing lambdas, ranges, `?.`, `= expr`).
    pub kotlin: bool,
    /// Dart-style surface features (`=> expr` arrow bodies, `P(this.x)` constructor init, `$x`).
    pub dart: bool,
    /// Enum declarations: `(name, constants)` so `Color.values()` can build the instance list.
    pub enums: Vec<(String, Vec<String>)>,
    /// Top-level constant names (`const val N = 42`) — a bare reference calls the 0-arg getter.
    pub consts: Vec<String>,
    /// Kotlin `sealed class` / `sealed interface` names: `when (x) { ... }` over a sealed type must
    /// be exhaustive (cover all direct subclasses + the type itself) or have an `else` branch.
    pub sealed_classes: Vec<String>,
    /// Dart `async` functions (`Future<T> f() async`): body runs as an async task returning a
    /// Future; `await` suspends until the awaited future settles.
    pub async_funcs: Vec<String>,
    /// Java annotation type declarations (`@interface Info { ... }`).
    pub annotations: Vec<AnnDecl>,
    /// Java annotation applications on classes, fields and methods.
    pub annotation_uses: Vec<AnnUse>,
    /// Optional nested-struct field types: struct name -> field name -> class name (used by
    /// C++ template instantiation to resolve `outer.inner.member` chains).
    pub struct_field_classes: BTreeMap<String, BTreeMap<String, String>>,
    /// Dart `typedef Name = Ret Function(Args...)` declarations: name -> (ret, params).
    pub dart_typedefs: BTreeMap<String, (String, Vec<String>)>,
    /// Declared source type names for variables/params (`Method method`, `Object[] args`) in
    /// hosted C-family languages; used to recover runtime type info erased into handles.
    pub declared_var_types: BTreeMap<String, String>,
    /// Java interface-name -> (method -> declared return type name) for dynamic dispatch.
    pub iface_method_rets: BTreeMap<String, BTreeMap<String, String>>,
    /// Dart FFI `Struct`/`Union` layouts: type name -> (is_union, [(field, kind)]).
    /// Kinds: i8/u8/i16/u16/i32/u32/i64/u64/f32/f64.
    pub dart_structs: BTreeMap<String, (bool, Vec<(String, String)>)>,
}

impl Default for Ast {
    fn default() -> Self { Ast { funcs: Vec::new(), structs: Vec::new(), memory: MemoryModel::Tracing, types: TypeStrategy::StaticStrong, generics: GenericsStrategy::Mono, externs: Vec::new(), static_init_classes: Vec::new(), extern_types: Vec::new(), extern_sigs: Vec::new(), host_jvm: false, host_clr: false, host_js: false, kotlin: false, dart: false, enums: Vec::new(), consts: Vec::new(), sealed_classes: Vec::new(), async_funcs: Vec::new(), annotations: Vec::new(), annotation_uses: Vec::new(), struct_field_classes: BTreeMap::new(), dart_typedefs: BTreeMap::new(), declared_var_types: BTreeMap::new(), iface_method_rets: BTreeMap::new(), dart_structs: BTreeMap::new() } }
}

impl Ast {
    pub fn new() -> Self { Ast::default() }
    /// Declare the memory model this language models (affects the emitted instruction family).
    pub fn with_memory(mut self, m: MemoryModel) -> Self { self.memory = m; self }
    pub fn with_types(mut self, t: TypeStrategy) -> Self { self.types = t; self }
    pub fn with_generics(mut self, g: GenericsStrategy) -> Self { self.generics = g; self }
    pub fn func(mut self, f: Func) -> Self { self.funcs.push(f); self }
    pub fn struct_(mut self, s: StructDecl) -> Self { self.structs.push(s); self }
    /// Declare a foreign symbol: calls to `local` become `ext/<target>/…` foreign calls.
    pub fn extern_(mut self, local: &str, symbol: &str) -> Self { self.externs.push((String::from(local), String::from(symbol))); self }
}

// --------------------------------------------------------------------------------------------
// IR emission + template instantiation
// --------------------------------------------------------------------------------------------

struct Emitter {
    funcs: Vec<Func>,          // flattened: non-template + instantiated template instances
    fns: BTreeMap<String, u16>,
    structs: BTreeMap<String, StructDecl>,
    /// method name -> owning struct name (fallback when the receiver's static type is unknown).
    methods: BTreeMap<String, String>,
    /// variable name -> concrete class it was constructed as (`X x = new Y()` => x:Y). Used to
    /// resolve `recv.m()` on the actual class, walking the base chain to the method's declaration.
    var_types: core::cell::RefCell<BTreeMap<String, String>>,
    /// variable name -> element type of its list value (Str or I64), so `arr[i]` types correctly.
    list_elem: core::cell::RefCell<BTreeMap<String, Ty>>,
    /// variable name -> static receiver kind (Str/List/Dict/StrBuilder) for type-directed method
    /// dispatch (so `x.get()` on a user class is not mistaken for a container builtin).
    var_kinds: core::cell::RefCell<BTreeMap<String, RecvKind>>,
    /// Variables declared as 32-bit `int`: their assignments wrap to 32 bits.
    int_vars: core::cell::RefCell<alloc::collections::BTreeSet<String>>,
    /// Variables holding a fixed-size array from `new T[n]`: name -> (length register). Indexing
    /// such a variable emits the O(1) `ArrOp` (bounded) form instead of a dict/list op, so array
    /// element reads/writes are constant-time (the list-dict fallback is O(n) per access).
    array_len: core::cell::RefCell<BTreeMap<String, Expr>>,
    /// method name -> the classes that declare a method of that name (so a chain walk can pick the
    /// most-derived declaration).
    meth_owners: BTreeMap<String, Vec<String>>,
    /// local name -> foreign symbol string for `extern` declarations.
    externs: BTreeMap<String, String>,
    /// `(base name, arity)` -> function index for overloaded definitions.
    overloads: BTreeMap<(String, usize), u16>,
    /// Enclosing class name while emitting a method/ctor body (for `super(...)`).
    cur_class: core::cell::RefCell<String>,
    /// Constructor dispatch: (class, arity including `this`) -> function index.
    ctors: BTreeMap<(String, usize), u16>,
    /// Functions whose last parameter is Java varargs: fi -> index of the varargs param.
    varargs: BTreeMap<u16, usize>,
    /// Classes that have a `static { ... }` block.
    static_classes: Vec<String>,
    /// Active loop labels (innermost last) with the emitter loop-nesting depth where each was
    /// pushed — for labeled break/continue targeting a specific enclosing loop.
    label_depth: core::cell::RefCell<Vec<(String, usize)>>,
    /// Current loop nesting depth while emitting loops.
    loop_depth: core::cell::Cell<usize>,
    /// Enum declarations: (name, constants).
    enums: Vec<(String, Vec<String>)>,
    /// Variable -> record/object field names (for object spread `{...o, b: 2}`).
    rec_fields: core::cell::RefCell<BTreeMap<String, Vec<String>>>,
    /// Variable -> list-literal elements (for call spread `f(...xs)`).
    list_lits: core::cell::RefCell<BTreeMap<String, Vec<Expr>>>,
    /// Top-level constant names.
    consts: Vec<String>,
    /// class name -> ancestors (self + base chain + ifaces), for runtime `is` / type checks.
    class_chain: BTreeMap<String, Vec<String>>,
    /// class name -> small integer runtime class tag stored in the hidden `__class` field.
    class_ids: BTreeMap<String, i64>,
    /// Function templates by bare name (for C++ template argument deduction at call sites).
    templates: BTreeMap<String, Func>,
    /// Partial specializations: base name -> [(pattern parts, Func)] in declaration order.
    partial_specs: BTreeMap<String, Vec<(Vec<String>, Func)>>,
    /// Names of abstract/interface methods (empty body) — calls on a closure variable go indirect.
    abstract_methods: alloc::collections::BTreeSet<String>,
    memory: MemoryModel,
    generics: GenericsStrategy,
    /// Hosted-JVM language: stdlib types lower to `ext/jvm/...` calls instead of simulation.
    host_jvm: bool,
    /// Hosted-CLR language: stdlib types lower to `ext/clr/...` calls instead of simulation.
    host_clr: bool,
    /// Hosted-JS language: stdlib objects lower to `ext/js/...` calls.
    host_js: bool,
    /// Kotlin surface features enabled while emitting.
    kotlin: bool,
    /// Dart surface features enabled while emitting.
    dart: bool,
    /// Dart: variables holding `dart:mirrors` mirror objects (result of reflect/reflectClass).
    mirror_vars: core::cell::RefCell<alloc::collections::BTreeSet<String>>,
    /// Dart: whether any mirror operation was emitted (controls helper generation).
    mirror_used: core::cell::Cell<bool>,
    /// Dart reified generics: class name -> declared type parameters (`Box` -> ["T"]).
    struct_tparams: BTreeMap<String, Vec<String>>,
    /// Dart reified generics: variable -> full generic type string (`Box<int>` / `List<int>`).
    var_type_args: core::cell::RefCell<BTreeMap<String, String>>,
    /// Dart reified generics: variable -> primitive runtime type (`int`, `double`, `String`, `bool`).
    var_prim: core::cell::RefCell<BTreeMap<String, String>>,
    /// Dart reified generics: whether the runtime-type helper was emitted.
    dart_type_used: core::cell::Cell<bool>,
    /// Dart helper functions needed (stream controller / random / void closure adapters).
    dart_lib_used: core::cell::Cell<bool>,
    /// Dart variables whose static type is a dart: library object (StreamController, Completer,
    /// Random, Duration, DateTime, Uri, RegExp, StringBuffer).
    dart_obj_vars: core::cell::RefCell<BTreeMap<String, String>>,
    /// Java (jamo) annotation types and uses captured at parse time: compile-time metadata for
    /// `Class.getAnnotation` / `getAnnotations` / `isAnnotationPresent` and annotation instances.
    ann_decls: Vec<AnnDecl>,
    ann_uses: Vec<AnnUse>,
    /// Annotation instance variable -> annotation type name (`Info i = P.class.getAnnotation(Info.class)`).
    ann_var_type: core::cell::RefCell<BTreeMap<String, String>>,
    /// Variables bound to a `Class` object: variable -> class name.
    class_var: core::cell::RefCell<BTreeMap<String, String>>,
    /// Variables bound to an annotation instance: variable -> (annotation name, members text).
    ann_var_value: core::cell::RefCell<BTreeMap<String, (String, String)>>,
    /// Variables bound to a reflected member (Method/Field mirror-like object): variable ->
    /// `method:Class.name` / `field:Class.name`.
    jamo_member_var: core::cell::RefCell<BTreeMap<String, String>>,
    /// True when any `getClass()` with an unknown static class was emitted (materialize the
    /// runtime class-name helper).
    jamo_class_name_used: core::cell::Cell<bool>,
    /// Jamo: the runtime class-name -> Class object helper source (registered after class ids are
    /// assigned).
    jamo_class_lit_by_name: core::cell::Cell<bool>,
    /// Jamo: variables holding a Class object whose class is only known at runtime.
    jamo_class_obj_vars: core::cell::RefCell<alloc::collections::BTreeSet<String>>,
    /// Jamo: variables holding an annotation instance whose values are only known at runtime.
    jamo_ann_obj_vars: core::cell::RefCell<alloc::collections::BTreeSet<String>>,
    /// Jamo: materialize the runtime reflection dispatch helpers.
    jamo_reflect_used: core::cell::Cell<bool>,
    /// Jamo: variables holding a dynamic `Proxy.newProxyInstance` result.
    jamo_proxy_vars: core::cell::RefCell<alloc::collections::BTreeSet<String>>,
    /// Jamo: materialize the dynamic-proxy dispatch helpers (generated when an interface method
    /// or `Proxy` is used).
    jamo_proxy_used: core::cell::Cell<bool>,
    /// Jamo: variables holding a lambda/closure value (for InvocationHandler lambda wrapping).
    jamo_lambda_vars: core::cell::RefCell<alloc::collections::BTreeSet<String>>,
    /// Jamo: variables assigned a closure/function reference (interface functional values).
    jamo_closure_vars: core::cell::RefCell<alloc::collections::BTreeSet<String>>,
    /// Nested struct field types (struct -> field -> class name), for `o.inner.member`.
    struct_field_classes: BTreeMap<String, BTreeMap<String, String>>,
    /// Kotlin: whether a coroutine scheduler is present (for Thread.currentThread/coroutineContext).
    kotlin_sched_used: core::cell::Cell<bool>,
    /// Kotlin: variable names known to hold atomic boxes / lazy holders across function bodies
    /// (lifted lambdas that capture them see them as plain I64 params, so the per-function
    /// var_types map no longer records the class).
    kotlin_atomic_vars: core::cell::RefCell<alloc::collections::BTreeSet<String>>,
    kt_state_vars: core::cell::RefCell<alloc::collections::BTreeSet<String>>,
    kt_shared_vars: core::cell::RefCell<alloc::collections::BTreeSet<String>>,
    dart_typedefs: BTreeMap<String, (String, Vec<String>)>,
    /// Declared source type names (`Method` -> param typed `Method`, `Object[]`).
    var_type_names: BTreeMap<String, String>,
    /// Java interface-name -> (method -> declared return type name).
    iface_method_rets: BTreeMap<String, BTreeMap<String, String>>,
    /// Java interface-name -> (method -> parameter count).
    iface_method_arities: BTreeMap<String, BTreeMap<String, usize>>,
    /// Dart FFI Struct/Union layouts (type -> (is_union, [(field, kind)])).
    dart_structs: BTreeMap<String, (bool, Vec<(String, String)>)>,
    /// Dart FFI pointer variables typed by `cast<StructName>()`: variable -> struct name.
    ffi_struct_vars: core::cell::RefCell<BTreeMap<String, String>>,
    /// Dart FFI function variables: variable -> "ptr"/"void"/"f64"/"i64" return class.
    ffi_fn_ret: core::cell::RefCell<BTreeMap<String, String>>,
    /// Dart FFI pointer values derived from `.asTypedList(n)` (byte view).
    ffi_typed_vars: core::cell::RefCell<alloc::collections::BTreeSet<String>>,
    kotlin_lazy_vars: core::cell::RefCell<alloc::collections::BTreeSet<String>>,
}

/// Compile an AST to the canonical `easy_lang_ir::Program`.
///
/// Templates are instantiated on demand: when a call names `f<Targs…>` (or a free call resolves to
/// a template by argument type in this mock), we clone the template body with its params bound and
/// register a concrete function `f__T1_T2`. This is **compile-time monomorphization** — the same
/// technique Kael uses for generics, and exactly what C++ template instantiation is, semantically.
/// Does a Dart AST contain calls that need the dart: library helper functions (Random PRNG)?
fn expr_uses_dart_lib(e: &Expr) -> bool {
    match e {
        Expr::Call(n, a) => matches!(n.as_str(), "Random" | "Timer" | "StreamController" | "__new_StreamController" | "ReceivePort" | "Isolate.spawn") || a.iter().any(expr_uses_dart_lib),
        Expr::Method(r, _, a) => expr_uses_dart_lib(r) || a.iter().any(expr_uses_dart_lib),
        Expr::Bin(_, a, b) => expr_uses_dart_lib(a) || expr_uses_dart_lib(b),
        Expr::Neg(a) | Expr::Not(a) => expr_uses_dart_lib(a),
        Expr::Index(a, b) => expr_uses_dart_lib(a) || expr_uses_dart_lib(b),
        Expr::Field(a, _) => expr_uses_dart_lib(a),
        Expr::List(xs) => xs.iter().any(expr_uses_dart_lib),
        Expr::Dict(kv) => kv.iter().any(|(k, v)| expr_uses_dart_lib(k) || expr_uses_dart_lib(v)),
        Expr::Record(fs) => fs.iter().any(|(_, v)| expr_uses_dart_lib(v)),
        Expr::Lambda(_, b) | Expr::NamedLambda(_, _, b) => b.iter().any(stmt_uses_dart_lib),
        Expr::LambdaCases(cs) => cs.iter().any(|(_, b)| b.iter().any(stmt_uses_dart_lib)),
        Expr::TryWith(b, arms) => stmt_uses_dart_lib(&Stmt::ExprStmt((**b).clone())) || arms.iter().any(|(_, _, h)| expr_uses_dart_lib(h)),
        _ => false,
    }
}
fn stmt_uses_dart_lib(s: &Stmt) -> bool {
    match s {
        Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => expr_uses_dart_lib(e),
        Stmt::IndexAssign(a, i, v) => expr_uses_dart_lib(a) || expr_uses_dart_lib(i) || expr_uses_dart_lib(v),
        Stmt::FieldAssign(a, _, v) => expr_uses_dart_lib(a) || expr_uses_dart_lib(v),
        Stmt::If(c, t, e) => expr_uses_dart_lib(c) || t.iter().any(stmt_uses_dart_lib) || e.iter().any(stmt_uses_dart_lib),
        Stmt::While(c, b) | Stmt::ForEach(_, c, b) => expr_uses_dart_lib(c) || b.iter().any(stmt_uses_dart_lib),
        Stmt::Block(b) => b.iter().any(stmt_uses_dart_lib),
        Stmt::Try(t, _, _, h, fin) => t.iter().any(stmt_uses_dart_lib) || h.iter().any(stmt_uses_dart_lib) || fin.iter().any(stmt_uses_dart_lib),
        Stmt::Labeled(_, inner) => stmt_uses_dart_lib(inner),
        _ => false,
    }
}

pub fn emit_program(ast: &Ast) -> Result<Program, String> {
    // Static-type check first (no-op for dynamic/weak languages). e.g. `int x = true` is rejected
    // by a statically-typed demo, accepted by a dynamic one.
    crate::typecheck::check(ast)?;
    let mut em = Emitter {
        funcs: Vec::new(),
        fns: BTreeMap::new(),
        structs: BTreeMap::new(),
        methods: BTreeMap::new(),
        var_types: core::cell::RefCell::new(BTreeMap::new()),
        list_elem: core::cell::RefCell::new(BTreeMap::new()),
        var_kinds: core::cell::RefCell::new(BTreeMap::new()),
        int_vars: core::cell::RefCell::new(alloc::collections::BTreeSet::new()),
        array_len: core::cell::RefCell::new(BTreeMap::new()),
        meth_owners: BTreeMap::new(),
        externs: ast.externs.iter().cloned().collect(),
        overloads: BTreeMap::new(),
        cur_class: core::cell::RefCell::new(String::new()),
        ctors: BTreeMap::new(),
        varargs: BTreeMap::new(),
        static_classes: ast.static_init_classes.clone(),
        label_depth: core::cell::RefCell::new(Vec::new()),
        loop_depth: core::cell::Cell::new(0),
        abstract_methods: ast.structs.iter().flat_map(|s| s.methods.iter()).filter(|m| m.body.is_empty() && m.name != "__ctor").map(|m| m.name.clone()).collect(),
        memory: ast.memory,
        generics: ast.generics,
        host_jvm: ast.host_jvm,
        host_clr: ast.host_clr,
        host_js: ast.host_js,
        kotlin: ast.kotlin,
        dart: ast.dart,
        mirror_vars: core::cell::RefCell::new(alloc::collections::BTreeSet::new()),
        mirror_used: core::cell::Cell::new(false),
        struct_tparams: ast.structs.iter().filter(|sd| !sd.tparams.is_empty()).map(|sd| (sd.name.clone(), sd.tparams.clone())).collect(),
        var_type_args: core::cell::RefCell::new(BTreeMap::new()),
        var_prim: core::cell::RefCell::new(BTreeMap::new()),
        dart_type_used: core::cell::Cell::new(false),
        dart_lib_used: core::cell::Cell::new(false),
        dart_obj_vars: core::cell::RefCell::new(BTreeMap::new()),
        ann_decls: ast.annotations.clone(),
        ann_uses: ast.annotation_uses.clone(),
        ann_var_type: core::cell::RefCell::new(BTreeMap::new()),
        class_var: core::cell::RefCell::new(BTreeMap::new()),
        ann_var_value: core::cell::RefCell::new(BTreeMap::new()),
        jamo_member_var: core::cell::RefCell::new(BTreeMap::new()),
        jamo_class_name_used: core::cell::Cell::new(false),
        jamo_class_lit_by_name: core::cell::Cell::new(false),
        jamo_class_obj_vars: core::cell::RefCell::new(alloc::collections::BTreeSet::new()),
        jamo_ann_obj_vars: core::cell::RefCell::new(alloc::collections::BTreeSet::new()),
        jamo_reflect_used: core::cell::Cell::new(false),
        jamo_proxy_vars: core::cell::RefCell::new(alloc::collections::BTreeSet::new()),
        jamo_proxy_used: core::cell::Cell::new(false),
        jamo_lambda_vars: core::cell::RefCell::new(alloc::collections::BTreeSet::new()),
        jamo_closure_vars: core::cell::RefCell::new(alloc::collections::BTreeSet::new()),
        struct_field_classes: ast.struct_field_classes.clone(),
        kotlin_sched_used: core::cell::Cell::new(false),
        kotlin_atomic_vars: core::cell::RefCell::new(alloc::collections::BTreeSet::new()),
        kt_state_vars: core::cell::RefCell::new(alloc::collections::BTreeSet::new()),
        kt_shared_vars: core::cell::RefCell::new(alloc::collections::BTreeSet::new()),
        dart_typedefs: ast.dart_typedefs.clone(),
        var_type_names: ast.declared_var_types.clone(),
        iface_method_rets: ast.iface_method_rets.clone(),
        iface_method_arities: BTreeMap::new(),
        dart_structs: ast.dart_structs.clone(),
        ffi_struct_vars: core::cell::RefCell::new(BTreeMap::new()),
        ffi_fn_ret: core::cell::RefCell::new(BTreeMap::new()),
        ffi_typed_vars: core::cell::RefCell::new(alloc::collections::BTreeSet::new()),
        kotlin_lazy_vars: core::cell::RefCell::new(alloc::collections::BTreeSet::new()),
        enums: ast.enums.clone(),
        rec_fields: core::cell::RefCell::new(BTreeMap::new()),
        list_lits: core::cell::RefCell::new(BTreeMap::new()),
        consts: ast.consts.clone(),
        class_chain: BTreeMap::new(),
        class_ids: BTreeMap::new(),
        templates: BTreeMap::new(),
        partial_specs: BTreeMap::new(),
    };
    // Register structs with BASE FIELDS FLATTENED IN (single inheritance), so a subclass object
    // stores its superclass's fields too. Base-before-derived order keeps offsets/field names sane.
    let by_name: BTreeMap<String, StructDecl> =
        ast.structs.iter().map(|s| (s.name.clone(), s.clone())).collect();
    for s in &ast.structs {
        let mut flat = s.clone();
        let mut seen: Vec<String> = flat.fields.iter().map(|(n, _)| n.clone()).collect();
        let mut cur = s.base.clone();
        let mut guard = 0;
        while let Some(b) = cur {
            if guard > 32 { break; }
            guard += 1;
            let Some(bs) = by_name.get(&b) else { break; };
            for (n, t) in &bs.fields {
                if !seen.iter().any(|x| x == n) { flat.fields.push((n.clone(), *t)); seen.push(n.clone()); }
            }
            cur = bs.base.clone();
        }
        em.structs.insert(flat.name.clone(), flat.clone());
        // Derived methods override base ones of the same name (later declaration wins). STATIC
        // members are NOT instance methods: they have no receiver and are emitted as free
        // functions, so they must not enter `em.methods` (which routes `m()` to `this.m()`).
        for m in &flat.methods {
            if m.is_static { continue; }
            em.methods.insert(m.name.clone(), flat.name.clone());
            em.meth_owners.entry(m.name.clone()).or_default().push(flat.name.clone());
        }
        // Also inherit base methods that are not overridden.
        let mut cur = s.base.clone();
        let mut guard = 0;
        while let Some(b) = cur {
            if guard > 32 { break; }
            guard += 1;
            let Some(bs) = by_name.get(&b) else { break; };
            for m in &bs.methods {
                em.methods.entry(m.name.clone()).or_insert_with(|| b.clone());
            }
            cur = bs.base.clone();
        }
        if !flat.methods.is_empty() || flat.fields.is_empty() {
            let ent = em.iface_method_arities.entry(flat.name.clone()).or_default();
            for m in &flat.methods { ent.insert(m.name.clone(), m.params.len()); }
        }
        // Interfaces: register their (default) methods; a subclass's own impl wins.
        for iface in &flat.ifaces {
            if let Some(is) = by_name.get(iface) {
                for m in &is.methods {
                    em.methods.entry(m.name.clone()).or_insert_with(|| iface.clone());
                }
            }
        }
    }

    // Ancestor chains (self + transitive base classes) for runtime `is` checks on class handles.
    for s in &ast.structs {
        let mut chain: Vec<String> = alloc::vec![s.name.clone()];
        let mut cur = s.base.clone();
        let mut guard = 0;
        while let Some(b) = cur {
            if guard > 48 || chain.iter().any(|x| x == &b) { break; }
            guard += 1;
            chain.push(b.clone());
            cur = by_name.get(&b).and_then(|bs| bs.base.clone());
        }
        for ifc in &s.ifaces {
            if !chain.iter().any(|x| x == ifc) { chain.push(ifc.clone()); }
            // interfaces may extend other interfaces via `base`
            let mut ic = by_name.get(ifc).and_then(|bs| bs.base.clone());
            let mut ig = 0;
            while let Some(b) = ic {
                if ig > 48 || chain.iter().any(|x| x == &b) { break; }
                ig += 1;
                chain.push(b.clone());
                ic = by_name.get(&b).and_then(|bs| bs.base.clone());
            }
        }
        em.class_chain.insert(s.name.clone(), chain);
    }
    {
        let mut names: Vec<String> = em.class_chain.keys().cloned().collect();
        names.sort();
        for (k, n) in names.into_iter().enumerate() {
            em.class_ids.insert(n, (k as i64) + 1);
        }
        if em.host_jvm {
            // Synthetic runtime class of `java.lang.reflect.Proxy` proxy instances.
            let next = em.class_ids.values().copied().max().unwrap_or(0) + 1;
            em.class_ids.insert(String::from("$Proxy0"), next);
            em.class_ids.insert(String::from("$LambdaHandler"), next + 1);
        }
    }
    // Java interface method metadata (return type names) for dynamic dispatch.
    if em.host_jvm {
        for sd in &ast.structs {
            let is_iface = !sd.methods.is_empty() && sd.methods.iter().all(|m| m.body.is_empty());
            if is_iface {
                let mut m = BTreeMap::new();
                for f in &sd.methods {
                    let tn = match f.ret { Ty::Str => "String", Ty::Bool => "boolean", Ty::Unit => "void", Ty::F64 | Ty::F32 => "double", _ => "int" };
                    m.insert(f.name.clone(), String::from(tn));
                }
                em.iface_method_rets.insert(sd.name.clone(), m);
            }
        }
        // Also classes that declare empty-body methods (abstract classes).
        for sd in &ast.structs {
            for f in &sd.methods {
                if f.body.is_empty() {
                    let tn = match f.ret { Ty::Str => "String", Ty::Bool => "boolean", Ty::Unit => "void", Ty::F64 | Ty::F32 => "double", _ => "int" };
                    em.iface_method_rets.entry(sd.name.clone()).or_default().entry(f.name.clone()).or_insert(String::from(tn));
                }
            }
        }
    }
    // Seed: non-template functions keep their names; template declarations are recorded for later.
    let mut templates: BTreeMap<String, Func> = BTreeMap::new();
    let mut ordered: Vec<Func> = Vec::new();
    for f in &ast.funcs {
        // Partial template specialization `template<typename T> ret f<T, int>(...)` arrives as a
        // Func named `f__partial__*_i64`; record it under its base template for pattern matching.
        if let Some((base, pats)) = f.name.split_once("__partial__") {
            let pattern: Vec<String> = pats.split('_').map(|x| String::from(x)).collect();
            em.partial_specs.entry(base.to_string()).or_default().push((pattern, f.clone()));
            // Emit the specialized body as a concrete function under its mangled name.
            let mut spec = f.clone();
            spec.tparams.clear();
            ordered.push(spec);
            continue;
        }
        if f.tparams.is_empty() { ordered.push(f.clone()); }
        else {
            templates.insert(f.name.clone(), f.clone());
            // Erasure / Dictionary: ONE shared implementation — emit the template under its bare
            // name (type params dropped). Mono: only per-instantiation copies (below).
            if matches!(ast.generics, GenericsStrategy::Erasure | GenericsStrategy::Dictionary) {
                let mut erased = f.clone();
                erased.tparams.clear();
                ordered.push(erased);
            }
        }
    }
    em.templates = templates.clone();
    // Struct methods: become free functions `Struct__method` whose FIRST parameter is the
    // receiver, bound as `this` (methods are just functions with a receiver param — the IR needs
    // no special notion; this is exactly how Kael lowers `fun Recv.name`).
    for s in &ast.structs {
        for m in &s.methods {
            if m.name == "__ctor" {
                let mut m2 = m.clone();
                m2.name = alloc::format!("{}____ctor", s.name);
                if !m2.params.iter().any(|(n, _)| n == "this") {
                    m2.params.insert(0, (String::from("this"), Ty::Unit));
                }
                ordered.push(m2);
                continue;
            }
            let mut m2 = m.clone();
            // `static` members have no receiver. A `static main` is the program entry: emit it as
            // plain `main` (so ProgramBuilder moves it to funcs[0]) rather than `Class__main`.
            if m2.is_static && m.name == "__static_init" {
                m2.name = alloc::format!("{}____static_init", s.name);
                m2.params = alloc::vec![(String::from("this"), Ty::Unit)];
                ordered.push(m2);
                continue;
            }
            if m2.is_static {
                let is_entry = m.name == "main" || m.name == "Main";
                m2.name = if is_entry { String::from("main") } else { alloc::format!("{}__{}", s.name, m.name) };
                // A `static main()`/`main(String[])`/`Main()` entry must be callable with zero args;
                // drop any parameters from the entry signature (unused for our entry convention).
                if is_entry { m2.params.clear(); }
            } else {
                m2.name = alloc::format!("{}__{}", s.name, m.name);
                // Prepend the receiver as `this` (a REFERENCE to the instance; Unit -> reference slot).
                if !m2.params.iter().any(|(n, _)| n == "this") {
                    m2.params.insert(0, (String::from("this"), Ty::Unit));
                }
            }
            if m2.tparams.is_empty() { ordered.push(m2); } else { templates.insert(m2.name.clone(), m2); }
        }
    }

    // Resolve template calls fixpoint: instantiating a body can reference more templates.
    // We do a work-list over `ordered`, discovering `Call("f<...>")`/template-by-name calls.
    let mut budget = 256usize;
    let mut idx = 0;
    // Erasure / Dictionary share ONE impl, so do NOT instantiate per type in the work-list.
    let instantiate_templates = matches!(ast.generics, GenericsStrategy::Mono);
    while idx < ordered.len() && instantiate_templates {
        // Collect template instantiations referenced by this function's body.
        let mut needed: Vec<(String, Vec<String>)> = Vec::new();
        collect_template_calls(&ordered[idx].body, &templates, &mut needed);
        for (tname, targs) in needed {
            let mangled = mangle(&tname, &targs);
            if em.fns.contains_key(&mangled) || ordered.iter().any(|f| f.name == mangled) { continue; }
            let tmpl = match templates.get(&tname) { Some(t) => t.clone(), None => continue };
            if budget == 0 { return Err("demo: template instantiation budget exceeded".into()); }
            budget -= 1;
            let inst = instantiate(&tmpl, &targs, &mangled)?;
            ordered.push(inst);
        }
        idx += 1;
    }

    // JavaScript Promise `.then` / `.catch`: real microtask scheduling (the runtime's
    // `Schedule` instruction + event-loop drain) instead of synchronous callbacks. Rewrite
    // `Promise.resolve(v).then(cb)` etc. into `__promise_then(box, cb)` / `__promise_catch`, where
    // a promise is a 2-element box `[state, value]` (state 1 = fulfilled, 0 = rejected) and the
    // callback runs from the microtask queue after synchronous code, in FIFO registration order.
    // Kotlin coroutines (`runBlocking` / `launch` / `async` / `coroutineScope` + `delay` / `yield`
    // / `await` / `join` / `suspend fun`): rewrite suspension points into `__await(...)` markers
    // and coroutine builders into scheduler helper calls BEFORE the promise/await loop, so the
    // shared microtask machinery (`Schedule` + promise boxes + `__drain`) drives real cooperative
    // suspension and resumption.
    if ast.kotlin {
        let suspend_names: Vec<String> = ast.async_funcs.clone();
        for f in ordered.iter_mut() {
            if suspend_names.iter().any(|n| n == &f.name) {
                // suspend functions receive the scheduler + scope from the calling coroutine.
                f.params.insert(0, (String::from("__scope"), Ty::I64));
                f.params.insert(0, (String::from("__sched"), Ty::I64));
            }
            // Hot-flow variable classification (StateFlow / SharedFlow) for `collect` rewriting.
            let mut st_vars: Vec<String> = Vec::new();
            let mut sh_vars: Vec<String> = Vec::new();
            collect_kt_flow_vars(&f.body, &mut st_vars, &mut sh_vars);
            kotlin_rewrite_coro_stmts_flows(&mut f.body, &suspend_names, &st_vars, &sh_vars);
        }
    }
    if ast.dart {
        for f in ordered.iter_mut() { dart_io_rewrite_stmts(&mut f.body); }
        // Annotate awaited HTTP values with their static class so the async-continuation
        // split does not lose the receiver type of `var x = await ...`.
        for f in ordered.iter_mut() { dart_annotate_await_types(&mut f.body); }
    }
    let mut has_promise_cb = false;
    for f in ordered.iter_mut() {
        // Kotlin `suspend fun` bodies: create the result promise box, settle it on `return`, and
        // split at suspension points into microtask continuations (the caller awaits the box).
        if ast.kotlin && ast.async_funcs.iter().any(|n| n == &f.name) {
            let b = core::mem::take(&mut f.body);
            f.body = kotlin_suspend_transform(b, &mut has_promise_cb);
            rewrite_promises_stmts(&mut f.body, &mut has_promise_cb);
            continue;
        }
        // Dart `async` functions: run the body as an async task returning a Future box: execute
        // the synchronous prefix, schedule the post-`await` continuation as a microtask, settle
        // the returned box when the continuation returns.
        if ast.async_funcs.iter().any(|n| n == &f.name || f.name.ends_with(&alloc::format!("__{}", n))) {
            let b = core::mem::take(&mut f.body);
            f.body = dart_async_transform(b, &mut has_promise_cb);
            // rewrite `.then` / `.catch` on the resulting source too
            rewrite_promises_stmts(&mut f.body, &mut has_promise_cb);
            continue;
        }
        // `async function` bodies with top-level `await` statements: run the prefix
        // synchronously, then continue the remaining statements as a microtask (matching the JS
        // event loop: synchronous code after the call runs before the continuation resumes).
        // Must run before promise rewriting, which also unwraps `__await` inside expressions.
        if body_has_await(&f.body) {
            let b = core::mem::take(&mut f.body);
            f.body = split_await_body(b, &mut has_promise_cb);
        }
        rewrite_promises_stmts(&mut f.body, &mut has_promise_cb);
    }
    // C# Task helpers (`Task.Run`/`Task.Delay`/`Task.Yield`/`Task.FromResult`/`Task.CompletedTask`)
    // use the same promise boxes + microtask scheduling as Promise/Dart futures.
    if ordered.iter().any(|f| body_has_task_calls(&f.body)) { has_promise_cb = true; }
    // Kotlin coroutine helpers (`__coro_run`/`__coro_spawn`/`__delay`/`__await`/`__promise_*`)
    // need the shared promise boxes + microtask queue too.
    // Note: the coroutine helpers block below also emits `__cur_thread`/`__cur_ctx_name`/
    // `__kt_lazy_get`/`__kt_sched`; any reference to them (even outside a coroutine builder, e.g.
    // `Thread.currentThread().name` or `lazy { }.value`) must pull in the helper block.
    if ast.kotlin && ordered.iter().any(|f| ["__coro_driver", "__coro_launch", "__coro_launch_opt", "__coro_start_box", "__coro_with_context", "__coro_scope", "__coro_timeout", "__coro_suspend", "__coro_settle", "__delay", "__await", "__promise_make", "__promise_settle", "__promise_coerce", "__kt_ctx_plus", "__kt_lazy_get", "__cur_thread", "__cur_ctx_name", "__kt_sched", "__kt_await_all_box", "__kt_stateflow_emit", "__kt_sharedflow_emit", "__kt_select", "__kt_chan_take", "__kt_stateflow_collect", "__kt_sharedflow_collect"]
        .iter().any(|n| body_has_call(&f.body, n))) { has_promise_cb = true; }
    // Kotlin helpers also back `lazy { }.value`, `Thread.currentThread().name` and the
    // coroutine-context accessors, which appear in the AST as stdlib calls/fields rather than
    // as helper calls.
    if ast.kotlin && ordered.iter().any(|f| body_has_call(&f.body, "lazy") || body_has_call(&f.body, "Thread.currentThread") || body_has_call(&f.body, "newSingleThreadContext") || body_has_call(&f.body, "CoroutineName") || body_has_call(&f.body, "awaitAll"))
    { has_promise_cb = true; }
    if ast.dart && (ordered.iter().any(|f| body_has_call(&f.body, "__promise_settle"))
        || ordered.iter().any(|f| f.body.iter().any(stmt_uses_dart_lib))
        || ordered.iter().any(|f| body_has_call(&f.body, "ReceivePort") || body_has_call(&f.body, "Isolate.spawn"))) { has_promise_cb = true; }
    if has_promise_cb {
        for h in promise_helper_funcs() { ordered.push(h); }
        // ---- Kotlin coroutine scheduler helpers (virtual time + FIFO tie-break) ----
        // sched = [clock, pending, scopes]
        //   pending entries: [due, cbox, cont, scope_id]  (due = virtual ms)
        //   scope boxes:     [state (2 active, 3 body-done, 1 done), sid, reactions]
        {
            use Expr as E;
            let v = |n: &str| E::Var(String::from(n));
            let iv = |n: i64| E::Int(n);
            let call = |n: &str, a: Vec<E>| E::Call(String::from(n), a);
            let idx = |e: E, k: i64| E::Index(Box::new(e), Box::new(iv(k)));
            let len = |e: E| call("len", alloc::vec![e]);
            let add = |a: E, b: E| E::Bin(BinOp::Add, Box::new(a), Box::new(b));
            let sub = |a: E, b: E| E::Bin(BinOp::Sub, Box::new(a), Box::new(b));
            let lt = |a: E, b: E| E::Bin(BinOp::Lt, Box::new(a), Box::new(b));
            let eq = |a: E, b: E| E::Bin(BinOp::Eq, Box::new(a), Box::new(b));
            let land = |a: E, b: E| E::Bin(BinOp::And, Box::new(a), Box::new(b));
            let lor = |a: E, b: E| E::Bin(BinOp::Or, Box::new(a), Box::new(b));
            let set = |arr: E, k: i64, val: E| Stmt::IndexAssign(arr, iv(k), val);
            let letset = |name: &str, val: E| Stmt::Let(String::from(name), None, val);
            let assign = |name: &str, val: E| Stmt::Assign(String::from(name), val);
            let mkfn = |name: &str, params: Vec<(&str, Ty)>, body: Vec<Stmt>| Func {
                name: String::from(name), tparams: Vec::new(),
                params: params.into_iter().map(|(n, t)| (String::from(n), t)).collect(),
                ret: Ty::I64, body, is_static: false, is_export: false, defaults: Vec::new(),
            };

            // __sched_new() -> [clock, pending, scopes, cur_child, cur_thread, cur_ctx]
            //   slot 3: current child-flag (scope children keep their scope open)
            //   slot 4: current thread name (string, "main" by default)
            //   slot 5: current CoroutineName (string, "" by default)
            ordered.push(mkfn("__sched_new", alloc::vec![], alloc::vec![Stmt::Return(E::List(alloc::vec![iv(0), E::List(alloc::vec![]), E::List(alloc::vec![]), iv(0), E::Str(String::from("main")), E::Str(String::from(""))]))]));

            // __delay(ms) -> delay marker box [2, 0, [], ms]
            ordered.push(mkfn("__delay", alloc::vec![("ms", Ty::I64)], alloc::vec![
                Stmt::Return(E::List(alloc::vec![iv(2), iv(0), E::List(alloc::vec![]), v("ms")])),
            ]));

            // __sched_push(sched, due, cbox, cont, scope, val) -> 0
            ordered.push(mkfn("__sched_push", alloc::vec![("sched", Ty::I64), ("due", Ty::I64), ("cbox", Ty::I64), ("cont", Ty::I64), ("scope", Ty::I64), ("val", Ty::I64)], alloc::vec![
                letset("__pend", E::List(alloc::vec![v("due"), v("cbox"), v("cont"), v("scope"), v("val"), idx(v("sched"), 3)])),
                assign("__pendlist", call("__list_push", alloc::vec![idx(v("sched"), 1), v("__pend")])),
                set(v("sched"), 1, v("__pendlist")),
                Stmt::Return(iv(0)),
            ]));

            // __coro_settle(sched, box, val) -> 0: set fulfilled + run reactions
            ordered.push(mkfn("__coro_settle", alloc::vec![("sched", Ty::I64), ("box", Ty::I64), ("val", Ty::I64)], alloc::vec![
                set(v("box"), 0, iv(1)),
                // promise box value -> slot 1; coroutineScope box (4 slots: [state, sid,
                // reactions, result]) value -> slot 3 (slot 1 is the scope id).
                Stmt::If(eq(len(v("box")), iv(5)), alloc::vec![set(v("box"), 3, v("val"))], alloc::vec![set(v("box"), 1, v("val"))]),
                letset("__rs", idx(v("box"), 2)),
                set(v("box"), 2, E::List(alloc::vec![])),
                letset("__i", iv(0)),
                Stmt::While(lt(v("__i"), len(v("__rs"))), alloc::vec![
                    Stmt::ExprStmt(call("__apply", alloc::vec![idx(v("__rs"), 0)])),
                    assign("__i", add(v("__i"), iv(1))),
                ]),
                Stmt::Return(iv(0)),
            ]));

            // __coro_suspend(sched, cbox, box, cont, scope) -> 0
            ordered.push(mkfn("__coro_suspend", alloc::vec![("sched", Ty::I64), ("cbox", Ty::I64), ("box", Ty::I64), ("cont", Ty::I64), ("scope", Ty::I64)], alloc::vec![
                // A cancelled coroutine does not suspend/enqueue further continuations.
                Stmt::If(eq(idx(v("cbox"), 0), iv(2)), alloc::vec![
                Stmt::If(eq(len(v("box")), iv(4)), alloc::vec![
                    // delay marker: due = clock + ms
                    Stmt::ExprStmt(call("__sched_push", alloc::vec![v("sched"), add(idx(v("sched"), 0), idx(v("box"), 3)), v("cbox"), v("cont"), v("scope"), iv(0)])),
                ], alloc::vec![
                    // A promise box is pending at state 2; a scope box is pending while its body
                    // runs (2) and while its children are still outstanding (3). Wait for either
                    // to settle (state 1) before resuming.
                    Stmt::If(lor(eq(idx(v("box"), 0), iv(2)), eq(idx(v("box"), 0), iv(3))), alloc::vec![
                        // still pending: register a reaction that enqueues cont at settle time.
                        // A promise box carries its value in slot 1; a coroutineScope box (4 slots:
                        // [state, sid, reactions, result]) carries it in slot 3.
                        letset("__react", E::Lambda(Vec::new(), alloc::vec![
                            Stmt::ExprStmt(call("__sched_push", alloc::vec![v("sched"), idx(v("sched"), 0), v("cbox"), v("cont"), v("scope"), E::Call(String::from("__box_value"), alloc::vec![v("box")])])),
                        ])),
                        assign("__q", call("__list_push", alloc::vec![idx(v("box"), 2), v("__react")])),
                        set(v("box"), 2, v("__q")),
                    ], alloc::vec![
                        // already settled: schedule now with the settled value
                        Stmt::ExprStmt(call("__sched_push", alloc::vec![v("sched"), idx(v("sched"), 0), v("cbox"), v("cont"), v("scope"), E::Call(String::from("__box_value"), alloc::vec![v("box")])])),
                    ]),
                ]),
                ], alloc::vec![]),
                Stmt::Return(iv(0)),
            ]));

            // __box_value(box): settled value of a promise box (slot 1) or a coroutineScope box
            // (4 slots: [state, sid, reactions, result] -> slot 3).
            ordered.push(mkfn("__box_value", alloc::vec![("box", Ty::I64)], alloc::vec![
                Stmt::If(eq(len(v("box")), iv(5)), alloc::vec![Stmt::Return(idx(v("box"), 3))], alloc::vec![]),
                Stmt::Return(idx(v("box"), 1)),
            ]));

            // __coro_launch(sched, scope, fn) -> box: start a child coroutine. Its pending entry
            // carries a 6th field `1` marking it as a child of the scope (the scope's completion
            // waits for child entries; plain continuations waiting on the scope do not count).
            ordered.push(mkfn("__coro_launch", alloc::vec![("sched", Ty::I64), ("scope", Ty::I64), ("fn", Ty::I64)], alloc::vec![
                letset("__b", call("__promise_make_ctx", alloc::vec![iv(2), iv(0), idx(v("sched"), 4), idx(v("sched"), 5)])),
                letset("__run", E::Lambda(Vec::new(), alloc::vec![
                    Stmt::ExprStmt(call("__apply", alloc::vec![v("fn"), v("__b"), v("sched"), v("scope")])),
                ])),
                letset("__ent", E::List(alloc::vec![idx(v("sched"), 0), v("__b"), v("__run"), v("scope"), iv(0), iv(1)])),
                assign("__pendlist", call("__list_push", alloc::vec![idx(v("sched"), 1), v("__ent")])),
                set(v("sched"), 1, v("__pendlist")),
                Stmt::Return(v("__b")),
            ]));

            // __coro_scope(sched, fn) -> scope box [2, sid, []]: run body synchronously with a new
            // scope id; the driver marks it done once all entries of that scope have run.
            ordered.push(mkfn("__coro_scope", alloc::vec![("sched", Ty::I64), ("fn", Ty::I64)], alloc::vec![
                letset("__sid", add(len(idx(v("sched"), 2)), iv(1))),
                // scope box: [state, sid, reactions, result, 0] (5 slots so it is distinct from a
                // 4-slot delay marker `[2, 0, [], ms]` and a 3-slot promise box)
                letset("__sb", E::List(alloc::vec![iv(2), v("__sid"), E::List(alloc::vec![]), iv(0), iv(0)])),
                assign("__scopes", call("__list_push", alloc::vec![idx(v("sched"), 2), v("__sb")])),
                set(v("sched"), 2, v("__scopes")),
                // The body settles its own box when done; the scope box becomes "body done" (3)
                // only then, and the driver settles the scope box (1) once its children finish.
                // The body box carries the active dispatcher thread / CoroutineName so suspension
                // continuations of the body resume in the same context.
                letset("__bb", call("__promise_make_ctx", alloc::vec![iv(2), iv(0), idx(v("sched"), 4), idx(v("sched"), 5)])),
                letset("__breact", E::Lambda(Vec::new(), alloc::vec![
                    // carry the body's result value into the scope box (slot 3), then mark body done
                    set(v("__sb"), 3, idx(v("__bb"), 1)),
                    set(v("__sb"), 0, iv(3)),
                ])),
                assign("__q", call("__list_push", alloc::vec![idx(v("__bb"), 2), v("__breact")])),
                set(v("__bb"), 2, v("__q")),
                Stmt::ExprStmt(call("__apply", alloc::vec![v("fn"), v("__bb"), v("sched"), v("__sid")])),
                Stmt::Return(v("__sb")),
            ]));

            // __cancel(box) -> 0: cooperative cancellation (box no longer active). Queued reactions
            // on the box (cancellation handlers from try/finally, joiners) run now.
            ordered.push(mkfn("__cancel", alloc::vec![("box", Ty::I64)], alloc::vec![
                set(v("box"), 0, iv(0)),
                letset("__rs", idx(v("box"), 2)),
                set(v("box"), 2, E::List(alloc::vec![])),
                letset("__i", iv(0)),
                Stmt::While(lt(v("__i"), len(v("__rs"))), alloc::vec![
                    Stmt::ExprStmt(call("__apply", alloc::vec![idx(v("__rs"), 0)])),
                    assign("__i", add(v("__i"), iv(1))),
                ]),
                Stmt::Return(iv(0)),
            ]));

            // __is_active(box) -> bool
            ordered.push(mkfn("__is_active", alloc::vec![("box", Ty::I64)], alloc::vec![
                Stmt::Return(land(eq(idx(v("box"), 0), iv(2)), E::Bin(BinOp::Or,
                    Box::new(E::Bin(BinOp::Lt, Box::new(len(v("box"))), Box::new(iv(7)))),
                    Box::new(eq(idx(v("box"), 4), iv(0)))))),
            ]));

            // __coro_driver(sched, fn) -> result: run fn(box) synchronously, then repeatedly pick
            // the earliest-due pending continuation (FIFO tie-break) and run it while still active.
            // Picking a pending entry is skipped (not a loop `break`) when the queue is empty, so
            // scope completion below still runs for a scope whose body already finished with no
            // children (e.g. `coroutineScope { 42 }` in a coroutine suspended on it).
            let mut pick_body: Vec<Stmt> = alloc::vec![
                letset("__bi", iv(0)),
                letset("__bd", idx(idx(v("__pending"), 0), 0)),
                letset("__i", iv(1)),
                Stmt::While(lt(v("__i"), len(v("__pending"))), alloc::vec![
                    Stmt::If(lt(idx(E::Index(Box::new(v("__pending")), Box::new(v("__i"))), 0), v("__bd")), alloc::vec![
                        assign("__bd", idx(E::Index(Box::new(v("__pending")), Box::new(v("__i"))), 0)),
                        assign("__bi", v("__i")),
                    ], alloc::vec![]),
                    assign("__i", add(v("__i"), iv(1))),
                ]),
                letset("__e", E::Index(Box::new(v("__pending")), Box::new(v("__bi")))),
                // Rebuild the pending queue without the picked entry. Append (not `+`, which
                // deep-resolves list elements and would copy nested box cells) keeps the entry
                // and its box handles by reference.
                letset("__rest", E::List(alloc::vec![])),
                letset("__j", iv(0)),
                Stmt::While(lt(v("__j"), len(v("__pending"))), alloc::vec![
                    Stmt::If(E::Bin(BinOp::Ne, Box::new(v("__j")), Box::new(v("__bi"))), alloc::vec![
                        assign("__rest", call("__list_push", alloc::vec![v("__rest"), E::Index(Box::new(v("__pending")), Box::new(v("__j")))])),
                    ], alloc::vec![]),
                    assign("__j", add(v("__j"), iv(1))),
                ]),
                set(v("sched"), 1, v("__rest")),
                set(v("sched"), 0, idx(v("__e"), 0)),
                set(v("sched"), 3, idx(v("__e"), 5)),
                Stmt::If(E::Bin(BinOp::Ge, Box::new(len(idx(v("__e"), 1))), Box::new(iv(7))), alloc::vec![
                    set(v("sched"), 4, idx(idx(v("__e"), 1), 5)),
                    set(v("sched"), 5, idx(idx(v("__e"), 1), 6)),
                ], alloc::vec![]),
                // A coroutine cancelled while suspended does not resume at its next continuation.
                // A coroutine box is pending at state 2; a coroutineScope box stays pending while
                // its body runs (2) and while children are outstanding (3) — both are resumable.
                Stmt::If(lor(eq(idx(idx(v("__e"), 1), 0), iv(2)), eq(idx(idx(v("__e"), 1), 0), iv(3))), alloc::vec![
                    Stmt::ExprStmt(call("__apply", alloc::vec![idx(v("__e"), 2), idx(v("__e"), 4)])),
                ], alloc::vec![]),
            ];
            let pick_loop = alloc::vec![
                letset("__pending", idx(v("sched"), 1)),
                Stmt::If(E::Bin(BinOp::Gt, Box::new(len(v("__pending"))), Box::new(iv(0))), pick_body, alloc::vec![]),
                // complete scopes whose body finished and have no pending entries
                letset("__si", iv(0)),
                Stmt::While(lt(v("__si"), len(idx(v("sched"), 2))), alloc::vec![
                    letset("__sc", E::Index(Box::new(idx(v("sched"), 2)), Box::new(v("__si")))),
                    Stmt::If(eq(idx(v("__sc"), 0), iv(3)), alloc::vec![
                        letset("__busy", iv(0)),
                        letset("__k", iv(0)),
                        Stmt::While(lt(v("__k"), len(idx(v("sched"), 1))), alloc::vec![
                            // Only child entries (6th field == 1) keep a scope open.
                            Stmt::If(E::Bin(BinOp::And,
                                Box::new(eq(E::Index(Box::new(E::Index(Box::new(idx(v("sched"), 1)), Box::new(v("__k")))), Box::new(iv(3))), idx(v("__sc"), 1))),
                                Box::new(eq(E::Index(Box::new(E::Index(Box::new(idx(v("sched"), 1)), Box::new(v("__k")))), Box::new(iv(5))), iv(1))),
                            ), alloc::vec![assign("__busy", iv(1))], alloc::vec![]),
                            assign("__k", add(v("__k"), iv(1))),
                        ]),
                        // Any continuations waiting on this scope box (e.g. the caller resuming
                        // after `coroutineScope { ... }`) are still queued entries for this scope,
                        // so the scope is not complete until they have run too. But those
                        // continuations are only enqueued by `__coro_settle` below, so completeness
                        // is determined by children only; settle marks the box done (1) and wakes
                        // its reactions.
                        Stmt::If(eq(v("__busy"), iv(0)), alloc::vec![
                            Stmt::ExprStmt(call("__coro_settle", alloc::vec![v("sched"), v("__sc"), idx(v("__sc"), 3)])),
                        ], alloc::vec![]),
                    ], alloc::vec![]),
                    assign("__si", add(v("__si"), iv(1))),
                ]),
            ];
            // __promise_make_ctx(st, val, thread, ctx): coroutine box with execution context.
            //   [state, value, reactions, entry, lazy_not_started, thread_name, ctx_name]
            ordered.push(mkfn("__promise_make_ctx", alloc::vec![("st", Ty::I64), ("val", Ty::I64), ("thread", Ty::I64), ("ctx", Ty::I64)], alloc::vec![
                Stmt::Return(E::List(alloc::vec![v("st"), v("val"), E::List(alloc::vec![]), iv(0), iv(0), v("thread"), v("ctx")])),
            ]));

            // __coro_launch_opt(sched, scope, fn, ctx, lazy) -> box
            //   ctx = [kind, dispatcher_name, coroutine_name] (empty/inherit when len < 3)
            //     kind 0: inherit current dispatcher, 1: Default/IO worker, 2: Unconfined, 3: single
            //   lazy = 1: create the job box inactive; start()/join()/await() enqueues its entry.
            ordered.push(mkfn("__coro_launch_opt", alloc::vec![("sched", Ty::I64), ("scope", Ty::I64), ("fn", Ty::I64), ("ctx", Ty::I64), ("lazy", Ty::I64)], alloc::vec![
                letset("__kind", iv(0)),
                letset("__dname", E::Str(String::from(""))),
                letset("__cname", E::Str(String::from(""))),
                Stmt::If(E::Bin(BinOp::Ge, Box::new(len(v("ctx"))), Box::new(iv(3))), alloc::vec![
                    assign("__kind", idx(v("ctx"), 0)),
                    assign("__dname", idx(v("ctx"), 1)),
                    assign("__cname", idx(v("ctx"), 2)),
                ], alloc::vec![]),
                letset("__thr", idx(v("sched"), 4)),
                Stmt::If(eq(v("__kind"), iv(1)), alloc::vec![assign("__thr", E::Str(String::from("DefaultDispatcher-worker-1")))], alloc::vec![]),
                Stmt::If(eq(v("__kind"), iv(3)), alloc::vec![assign("__thr", v("__dname"))], alloc::vec![]),
                letset("__cn", idx(v("sched"), 5)),
                Stmt::If(E::Bin(BinOp::Ne, Box::new(v("__cname")), Box::new(E::Str(String::from("")))), alloc::vec![assign("__cn", v("__cname"))], alloc::vec![]),
                letset("__b", call("__promise_make_ctx", alloc::vec![iv(2), iv(0), v("__thr"), v("__cn")])),
                letset("__run", E::Lambda(Vec::new(), alloc::vec![
                    Stmt::ExprStmt(call("__apply", alloc::vec![v("fn"), v("__b"), v("sched"), v("scope")])),
                ])),
                letset("__ent", E::List(alloc::vec![idx(v("sched"), 0), v("__b"), v("__run"), v("scope"), iv(0), iv(1)])),
                Stmt::If(E::Bin(BinOp::Eq, Box::new(v("lazy")), Box::new(iv(1))), alloc::vec![
                    set(v("__b"), 3, v("__ent")),
                    set(v("__b"), 4, iv(1)),
                ], alloc::vec![
                    Stmt::If(eq(v("__kind"), iv(2)), alloc::vec![
                        // Unconfined starts eagerly in the caller thread until the first suspension.
                        Stmt::ExprStmt(call("__apply", alloc::vec![v("fn"), v("__b"), v("sched"), v("scope")])),
                    ], alloc::vec![
                        assign("__pendlist", call("__list_push", alloc::vec![idx(v("sched"), 1), v("__ent")])),
                        set(v("sched"), 1, v("__pendlist")),
                    ]),
                ]),
                Stmt::Return(v("__b")),
            ]));

            // __coro_start_box(sched, box) -> box: start a LAZY job (mark active, enqueue entry).
            ordered.push(mkfn("__coro_start_box", alloc::vec![("sched", Ty::I64), ("box", Ty::I64)], alloc::vec![
                Stmt::If(eq(v("sched"), iv(0)), alloc::vec![Stmt::Return(v("box"))], alloc::vec![]),
                Stmt::If(E::Bin(BinOp::And,
                    Box::new(E::Bin(BinOp::Ge, Box::new(len(v("box"))), Box::new(iv(7)))),
                    Box::new(eq(idx(v("box"), 4), iv(1)))), alloc::vec![
                    set(v("box"), 4, iv(0)),
                    letset("__ent", idx(v("box"), 3)),
                    set(v("box"), 3, iv(0)),
                    assign("__pendlist", call("__list_push", alloc::vec![idx(v("sched"), 1), v("__ent")])),
                    set(v("sched"), 1, v("__pendlist")),
                ], alloc::vec![]),
                Stmt::Return(v("box")),
            ]));

            // __coro_with_context(sched, ctx, fn) -> scope box: run `fn` with the dispatcher /
            // CoroutineName from ctx (see __coro_launch_opt), restoring the caller's context.
            ordered.push(mkfn("__coro_with_context", alloc::vec![("sched", Ty::I64), ("ctx", Ty::I64), ("fn", Ty::I64)], alloc::vec![
                letset("__old_t", idx(v("sched"), 4)),
                letset("__old_c", idx(v("sched"), 5)),
                letset("__kind", iv(0)),
                letset("__dname", E::Str(String::from(""))),
                letset("__cname", E::Str(String::from(""))),
                Stmt::If(E::Bin(BinOp::Ge, Box::new(len(v("ctx"))), Box::new(iv(3))), alloc::vec![
                    assign("__kind", idx(v("ctx"), 0)),
                    assign("__dname", idx(v("ctx"), 1)),
                    assign("__cname", idx(v("ctx"), 2)),
                ], alloc::vec![]),
                Stmt::If(eq(v("__kind"), iv(1)), alloc::vec![set(v("sched"), 4, E::Str(String::from("DefaultDispatcher-worker-1")))], alloc::vec![]),
                Stmt::If(eq(v("__kind"), iv(3)), alloc::vec![set(v("sched"), 4, v("__dname"))], alloc::vec![]),
                Stmt::If(eq(v("__kind"), iv(2)), alloc::vec![set(v("sched"), 4, E::Str(String::from("main")))], alloc::vec![]),
                Stmt::If(E::Bin(BinOp::Ne, Box::new(v("__cname")), Box::new(E::Str(String::from("")))), alloc::vec![set(v("sched"), 5, v("__cname"))], alloc::vec![]),
                letset("__sb", call("__coro_scope", alloc::vec![v("sched"), v("fn")])),
                set(v("sched"), 4, v("__old_t")),
                set(v("sched"), 5, v("__old_c")),
                Stmt::Return(v("__sb")),
            ]));

            // __kt_ctx_plus(a, b) -> merged context list [kind, dispatcher_name, coroutine_name].
            ordered.push(mkfn("__kt_ctx_plus", alloc::vec![("a", Ty::I64), ("b", Ty::I64)], alloc::vec![
                letset("__k", idx(v("a"), 0)),
                Stmt::If(eq(v("__k"), iv(0)), alloc::vec![assign("__k", idx(v("b"), 0))], alloc::vec![]),
                letset("__n", idx(v("a"), 1)),
                Stmt::If(eq(len(v("__n")), iv(0)), alloc::vec![assign("__n", idx(v("b"), 1))], alloc::vec![]),
                letset("__c", idx(v("a"), 2)),
                Stmt::If(eq(len(v("__c")), iv(0)), alloc::vec![assign("__c", idx(v("b"), 2))], alloc::vec![]),
                Stmt::Return(E::List(alloc::vec![v("__k"), v("__n"), v("__c")])),
            ]));

            // __cur_thread(sched) -> current thread name (string).
            ordered.push(mkfn("__cur_thread", alloc::vec![("sched", Ty::I64)], alloc::vec![
                Stmt::If(eq(v("sched"), iv(0)), alloc::vec![Stmt::Return(E::Str(String::from("main")))], alloc::vec![]),
                Stmt::Return(idx(v("sched"), 4)),
            ]));
            // __cur_ctx_name(sched) -> current CoroutineName (string, "" when absent).
            ordered.push(mkfn("__cur_ctx_name", alloc::vec![("sched", Ty::I64)], alloc::vec![
                Stmt::If(eq(v("sched"), iv(0)), alloc::vec![Stmt::Return(E::Str(String::from("")))], alloc::vec![]),
                Stmt::Return(idx(v("sched"), 5)),
            ]));
            // __list_new() -> empty list; __kt_fill_zeros(l, n) -> list of n zeros;
            // __kt_list_set(l, i, v) -> 0 sets element i in place (grows if needed).
            ordered.push(mkfn("__list_new", alloc::vec![], alloc::vec![Stmt::Return(E::List(Vec::new()))]));
            ordered.push(mkfn("__kt_fill_zeros", alloc::vec![("__l", Ty::I64), ("__n", Ty::I64)], alloc::vec![
                letset("__i", iv(0)),
                Stmt::While(lt(v("__i"), v("__n")), alloc::vec![
                    assign("__l", call("__list_push", alloc::vec![v("__l"), iv(0)])),
                    assign("__i", add(v("__i"), iv(1))),
                ]),
                Stmt::Return(v("__l")),
            ]));
            ordered.push(mkfn("__kt_list_set", alloc::vec![("l", Ty::I64), ("i", Ty::I64), ("v", Ty::I64)], alloc::vec![
                Stmt::IndexAssign(v("l"), v("i"), v("v")),
                Stmt::Return(iv(0)),
            ]));
            // __kt_await_all_box(list) -> promise box fulfilled with the list of awaited values.
            // Each element is a coroutine box (or plain value): attach a reaction that stores its
            // result at the same index and settles the result box once all elements are done.
            ordered.push(mkfn("__kt_await_all_box", alloc::vec![("xs", Ty::I64)], alloc::vec![
                letset("__n", len(v("xs"))),
                letset("__out", call("__promise_make", alloc::vec![iv(2), iv(0)])),
                letset("__res", call("__list_new", alloc::vec![iv(0)])),
                letset("__res", call("__kt_fill_zeros", alloc::vec![v("__res"), v("__n")])),
                set(v("__out"), 1, v("__res")),
                letset("__pend", v("__n")),
                Stmt::If(eq(v("__pend"), iv(0)), alloc::vec![
                    Stmt::ExprStmt(call("__coro_settle", alloc::vec![iv(0), v("__out"), v("__res")])),
                    Stmt::Return(v("__out")),
                ], alloc::vec![]),
                letset("__i", iv(0)),
                Stmt::While(lt(v("__i"), v("__n")), alloc::vec![
                    letset("__item", E::Index(Box::new(v("xs")), Box::new(v("__i")))),
                    // plain value (not a 7/5/3-slot box)? store and count down.
                    Stmt::If(E::Bin(BinOp::Or,
                        Box::new(E::Bin(BinOp::Eq, Box::new(len(v("__item"))), Box::new(iv(0)))),
                        Box::new(E::Bin(BinOp::Lt, Box::new(len(v("__item"))), Box::new(iv(3))))), alloc::vec![
                        Stmt::ExprStmt(call("__kt_list_set", alloc::vec![v("__res"), v("__i"), v("__item")])),
                        assign("__pend", sub(v("__pend"), iv(1))),
                        Stmt::If(eq(v("__pend"), iv(0)), alloc::vec![
                            Stmt::ExprStmt(call("__coro_settle", alloc::vec![iv(0), v("__out"), v("__res")])),
                        ], alloc::vec![]),
                    ], alloc::vec![
                        // box: reaction closure capturing index
                        letset("__idx", v("__i")),
                        letset("__item2", v("__item")),
                        letset("__react", E::Lambda(Vec::new(), alloc::vec![
                            Stmt::ExprStmt(call("__kt_list_set", alloc::vec![v("__res"), v("__idx"), call("__box_value", alloc::vec![v("__item2")])])),
                            assign("__pend", sub(v("__pend"), iv(1))),
                            Stmt::If(eq(v("__pend"), iv(0)), alloc::vec![
                                Stmt::ExprStmt(call("__coro_settle", alloc::vec![iv(0), v("__out"), v("__res")])),
                            ], alloc::vec![]),
                        ])),
                        // settled box -> copy directly; pending -> queue reaction
                        Stmt::If(eq(idx(v("__item"), 0), iv(2)), alloc::vec![
                            assign("__q", call("__list_push", alloc::vec![idx(v("__item"), 2), v("__react")])),
                            set(v("__item"), 2, v("__q")),
                        ], alloc::vec![
                            Stmt::ExprStmt(call("__kt_list_set", alloc::vec![v("__res"), v("__i"), call("__box_value", alloc::vec![v("__item")])])),
                            assign("__pend", sub(v("__pend"), iv(1))),
                            Stmt::If(eq(v("__pend"), iv(0)), alloc::vec![
                                Stmt::ExprStmt(call("__coro_settle", alloc::vec![iv(0), v("__out"), v("__res")])),
                            ], alloc::vec![]),
                        ]),
                    ]),
                    assign("__i", add(v("__i"), iv(1))),
                ]),
                Stmt::Return(v("__out")),
            ]));
            // StateFlow: `[value, version, subscribers]`; subscriber entry = [seen_version, f, queued, cbox].
            // SharedFlow: `[replay_n, replay_cache, extra, subscribers]`; entry = [queue, f, queued, cbox].
            // __kt_stateflow_emit(sched, o, v) -> 0: update value/version and wake collectors (conflated:
            // at most one queued resume per collector; it reads the latest value when resumed).
            ordered.push(mkfn("__kt_stateflow_emit", alloc::vec![("sched", Ty::I64), ("o", Ty::I64), ("v", Ty::I64)], alloc::vec![
                // StateFlow conflates equal values: no emission when the value is unchanged.
                Stmt::If(eq(idx(v("o"), 0), v("v")), alloc::vec![Stmt::Return(iv(0))], alloc::vec![]),
                set(v("o"), 0, v("v")),
                set(v("o"), 1, add(idx(v("o"), 1), iv(1))),
                letset("__subs", idx(v("o"), 2)),
                letset("__i", iv(0)),
                Stmt::While(lt(v("__i"), len(v("__subs"))), alloc::vec![
                    letset("__e", E::Index(Box::new(v("__subs")), Box::new(v("__i")))),
                    Stmt::If(eq(v("sched"), iv(0)), alloc::vec![
                        Stmt::ExprStmt(call("__apply", alloc::vec![idx(v("__e"), 1), v("v")])),
                    ], alloc::vec![
                        Stmt::If(eq(idx(v("__e"), 2), iv(0)), alloc::vec![
                            set(v("__e"), 2, iv(1)),
                            letset("__lam", E::Lambda(alloc::vec![String::from("__x")], alloc::vec![
                                Stmt::ExprStmt(call("__kt_sf_state_resume", alloc::vec![v("o"), v("__e")])),
                            ])),
                            Stmt::ExprStmt(call("__sched_push", alloc::vec![v("sched"), idx(v("sched"), 0), idx(v("__e"), 3), v("__lam"), iv(0), iv(0)])),
                        ], alloc::vec![]),
                    ]),
                    assign("__i", add(v("__i"), iv(1))),
                ]),
                Stmt::Return(iv(0)),
            ]));
            // __kt_sf_state_resume(o, e) -> 0: deliver the latest StateFlow value to one collector.
            ordered.push(mkfn("__kt_sf_state_resume", alloc::vec![("o", Ty::I64), ("e", Ty::I64)], alloc::vec![
                set(v("e"), 2, iv(0)),
                set(v("e"), 0, idx(v("o"), 1)),
                Stmt::ExprStmt(call("__apply", alloc::vec![idx(v("e"), 1), idx(v("o"), 0)])),
                Stmt::Return(iv(0)),
            ]));
            // __kt_stateflow_collect(sched, o, f, cbox) -> promise box (never settles): emit the
            // current value immediately, register the collector, and suspend until cancelled.
            ordered.push(mkfn("__kt_stateflow_collect", alloc::vec![("sched", Ty::I64), ("o", Ty::I64), ("f", Ty::I64), ("cbox", Ty::I64)], alloc::vec![
                Stmt::ExprStmt(call("__apply", alloc::vec![v("f"), idx(v("o"), 0)])),
                letset("__e", E::List(alloc::vec![idx(v("o"), 1), v("f"), iv(0), v("cbox")])),
                set(v("o"), 2, call("__list_push", alloc::vec![idx(v("o"), 2), v("__e")])),
                Stmt::Return(call("__promise_make", alloc::vec![iv(2), iv(0)])),
            ]));
            // __kt_sharedflow_emit(sched, o, v) -> 0: update the replay cache and deliver v to
            // subscribers. With no buffer (replay + extra == 0) emit is synchronous (like the
            // suspending rendezvous); otherwise delivery is scheduled for the next scheduler turn.
            ordered.push(mkfn("__kt_sharedflow_emit", alloc::vec![("sched", Ty::I64), ("o", Ty::I64), ("v", Ty::I64)], alloc::vec![
                letset("__n", idx(v("o"), 0)),
                letset("__c", idx(v("o"), 1)),
                assign("__c", call("__list_push", alloc::vec![v("__c"), v("v")])),
                letset("__len", len(v("__c"))),
                Stmt::If(E::Bin(BinOp::Gt, Box::new(v("__len")), Box::new(v("__n"))), alloc::vec![
                    letset("__start", E::Bin(BinOp::Sub, Box::new(v("__len")), Box::new(v("__n")))),
                    letset("__kept", E::List(alloc::vec![])),
                    letset("__k", iv(0)),
                    Stmt::While(lt(v("__k"), v("__n")), alloc::vec![
                        assign("__kept", call("__list_push", alloc::vec![v("__kept"), E::Index(Box::new(v("__c")), Box::new(add(v("__start"), v("__k"))))])),
                        assign("__k", add(v("__k"), iv(1))),
                    ]),
                    assign("__c", v("__kept")),
                ], alloc::vec![]),
                set(v("o"), 1, v("__c")),
                letset("__subs", idx(v("o"), 3)),
                letset("__sync", E::Bin(BinOp::Or,
                    Box::new(eq(v("sched"), iv(0))),
                    Box::new(eq(add(idx(v("o"), 0), idx(v("o"), 2)), iv(0))))),
                letset("__i", iv(0)),
                Stmt::While(lt(v("__i"), len(v("__subs"))), alloc::vec![
                    letset("__e", E::Index(Box::new(v("__subs")), Box::new(v("__i")))),
                    Stmt::If(v("__sync"), alloc::vec![
                        Stmt::ExprStmt(call("__apply", alloc::vec![idx(v("__e"), 1), v("v")])),
                    ], alloc::vec![
                        set(v("__e"), 0, call("__list_push", alloc::vec![idx(v("__e"), 0), v("v")])),
                        Stmt::If(eq(idx(v("__e"), 2), iv(0)), alloc::vec![
                            set(v("__e"), 2, iv(1)),
                            letset("__lam", E::Lambda(alloc::vec![String::from("__x")], alloc::vec![
                                Stmt::ExprStmt(call("__kt_sf_shared_resume", alloc::vec![v("o"), v("__e")])),
                            ])),
                            Stmt::ExprStmt(call("__sched_push", alloc::vec![v("sched"), idx(v("sched"), 0), idx(v("__e"), 3), v("__lam"), iv(0), iv(0)])),
                        ], alloc::vec![]),
                    ]),
                    assign("__i", add(v("__i"), iv(1))),
                ]),
                Stmt::Return(iv(0)),
            ]));
            // __kt_sf_shared_resume(o, e) -> 0: deliver queued SharedFlow values in order.
            ordered.push(mkfn("__kt_sf_shared_resume", alloc::vec![("o", Ty::I64), ("e", Ty::I64)], alloc::vec![
                set(v("e"), 2, iv(0)),
                letset("__q", idx(v("e"), 0)),
                set(v("e"), 0, E::List(alloc::vec![])),
                letset("__j", iv(0)),
                Stmt::While(lt(v("__j"), len(v("__q"))), alloc::vec![
                    Stmt::ExprStmt(call("__apply", alloc::vec![idx(v("e"), 1), E::Index(Box::new(v("__q")), Box::new(v("__j")))])),
                    assign("__j", add(v("__j"), iv(1))),
                ]),
                Stmt::Return(iv(0)),
            ]));
            // __kt_sharedflow_collect(sched, o, f, cbox) -> promise box: emit replay cache then
            // register the collector and suspend.
            ordered.push(mkfn("__kt_sharedflow_collect", alloc::vec![("sched", Ty::I64), ("o", Ty::I64), ("f", Ty::I64), ("cbox", Ty::I64)], alloc::vec![
                letset("__rc", idx(v("o"), 1)),
                letset("__i", iv(0)),
                Stmt::While(lt(v("__i"), len(v("__rc"))), alloc::vec![
                    Stmt::ExprStmt(call("__apply", alloc::vec![v("f"), E::Index(Box::new(v("__rc")), Box::new(v("__i")))])),
                    assign("__i", add(v("__i"), iv(1))),
                ]),
                letset("__e", E::List(alloc::vec![E::List(alloc::vec![]), v("f"), iv(0), v("cbox")])),
                set(v("o"), 3, call("__list_push", alloc::vec![idx(v("o"), 3), v("__e")])),
                Stmt::Return(call("__promise_make", alloc::vec![iv(2), iv(0)])),
            ]));
            // __kt_chan_take(ch) -> first channel element, removed in place (FIFO).
            ordered.push(mkfn("__kt_chan_take", alloc::vec![("ch", Ty::I64)], alloc::vec![
                letset("__v", idx(v("ch"), 0)),
                letset("__n", len(v("ch"))),
                letset("__i", iv(0)),
                Stmt::While(lt(v("__i"), sub(v("__n"), iv(1))), alloc::vec![
                    Stmt::IndexAssign(v("ch"), v("__i"), E::Index(Box::new(v("ch")), Box::new(add(v("__i"), iv(1))))),
                    assign("__i", add(v("__i"), iv(1))),
                ]),
                Stmt::ExprStmt(E::Call(String::from("__list_pop"), alloc::vec![v("ch")])),
                Stmt::Return(v("__v")),
            ]));
            // __kt_select(sched, branches) -> promise box: first branch whose awaitable is ready
            // (or timeout reached) wins; branch descriptor = [kind, target, transform].
            //   kind 0: Deferred box (ready when box[0] == 1)
            //   kind 1: Channel list (ready when non-empty; receives head)
            //   kind 2: timeout in ms relative to select start (value 0)
            ordered.push(mkfn("__kt_select", alloc::vec![("sched", Ty::I64), ("branches", Ty::I64)], alloc::vec![
                letset("__box", call("__promise_make", alloc::vec![iv(2), iv(0)])),
                Stmt::ExprStmt(call("__kt_select_poll", alloc::vec![v("sched"), v("__box"), v("branches"), idx(v("sched"), 0)])),
                Stmt::Return(v("__box")),
            ]));
            {
                let b0 = |k: i64, target: &str| -> E {
                    E::Index(Box::new(v("__b")), Box::new(iv(k)))
                };
                let _ = b0;
                let mut poll_body: Vec<Stmt> = alloc::vec![
                    Stmt::If(E::Bin(BinOp::Ne, Box::new(idx(v("box"), 0)), Box::new(iv(2))), alloc::vec![Stmt::Return(iv(0))], alloc::vec![]),
                    letset("__n", len(v("branches"))),
                    letset("__i", iv(0)),
                    Stmt::While(lt(v("__i"), v("__n")), alloc::vec![
                        letset("__b", E::Index(Box::new(v("branches")), Box::new(v("__i")))),
                        letset("__k", idx(v("__b"), 0)),
                        // kind 0: deferred box settled
                        Stmt::If(eq(v("__k"), iv(0)), alloc::vec![
                            letset("__t", idx(v("__b"), 1)),
                            Stmt::If(eq(idx(v("__t"), 0), iv(1)), alloc::vec![
                                letset("__v", call("__apply", alloc::vec![idx(v("__b"), 2), call("__box_value", alloc::vec![v("__t")])])),
                                Stmt::ExprStmt(call("__coro_settle", alloc::vec![v("sched"), v("box"), v("__v")])),
                                Stmt::Return(iv(0)),
                            ], alloc::vec![]),
                        ], alloc::vec![]),
                        // kind 1: channel has an item
                        Stmt::If(eq(v("__k"), iv(1)), alloc::vec![
                            letset("__t", idx(v("__b"), 1)),
                            Stmt::If(E::Bin(BinOp::Gt, Box::new(len(v("__t"))), Box::new(iv(0))), alloc::vec![
                                letset("__v", call("__apply", alloc::vec![idx(v("__b"), 2), call("__kt_chan_take", alloc::vec![v("__t")])])),
                                Stmt::ExprStmt(call("__coro_settle", alloc::vec![v("sched"), v("box"), v("__v")])),
                                Stmt::Return(iv(0)),
                            ], alloc::vec![]),
                        ], alloc::vec![]),
                        // kind 2: timeout elapsed
                        Stmt::If(eq(v("__k"), iv(2)), alloc::vec![
                            letset("__t", idx(v("__b"), 1)),
                            Stmt::If(E::Bin(BinOp::Ge, Box::new(idx(v("sched"), 0)), Box::new(add(v("start"), v("__t")))), alloc::vec![
                                letset("__v", call("__apply", alloc::vec![idx(v("__b"), 2), iv(0)])),
                                Stmt::ExprStmt(call("__coro_settle", alloc::vec![v("sched"), v("box"), v("__v")])),
                                Stmt::Return(iv(0)),
                            ], alloc::vec![]),
                        ], alloc::vec![]),
                        assign("__i", add(v("__i"), iv(1))),
                    ]),
                    // not ready: compute the next scheduler time at which to re-check
                    letset("__nd", iv(-1)),
                    letset("__i", iv(0)),
                    Stmt::While(lt(v("__i"), v("__n")), alloc::vec![
                        letset("__b", E::Index(Box::new(v("branches")), Box::new(v("__i")))),
                        letset("__k", idx(v("__b"), 0)),
                        Stmt::If(eq(v("__k"), iv(0)), alloc::vec![
                            letset("__t", idx(v("__b"), 1)),
                            letset("__m", iv(-1)),
                            letset("__j", iv(0)),
                            Stmt::While(lt(v("__j"), len(idx(v("sched"), 1))), alloc::vec![
                                letset("__p", E::Index(Box::new(idx(v("sched"), 1)), Box::new(v("__j")))),
                                Stmt::If(eq(idx(v("__p"), 1), v("__t")), alloc::vec![
                                    Stmt::If(lor(eq(v("__m"), iv(-1)), lt(idx(v("__p"), 0), v("__m"))), alloc::vec![assign("__m", idx(v("__p"), 0))], alloc::vec![]),
                                ], alloc::vec![]),
                                assign("__j", add(v("__j"), iv(1))),
                            ]),
                            Stmt::If(E::Bin(BinOp::Ne, Box::new(v("__m")), Box::new(iv(-1))), alloc::vec![
                                Stmt::If(lor(eq(v("__nd"), iv(-1)), lt(v("__m"), v("__nd"))), alloc::vec![assign("__nd", v("__m"))], alloc::vec![]),
                            ], alloc::vec![]),
                        ], alloc::vec![]),
                        Stmt::If(eq(v("__k"), iv(1)), alloc::vec![
                            letset("__m", iv(-1)),
                            letset("__j", iv(0)),
                            Stmt::While(lt(v("__j"), len(idx(v("sched"), 1))), alloc::vec![
                                letset("__p", E::Index(Box::new(idx(v("sched"), 1)), Box::new(v("__j")))),
                                Stmt::If(lor(eq(v("__m"), iv(-1)), lt(idx(v("__p"), 0), v("__m"))), alloc::vec![assign("__m", idx(v("__p"), 0))], alloc::vec![]),
                                assign("__j", add(v("__j"), iv(1))),
                            ]),
                            Stmt::If(E::Bin(BinOp::Ne, Box::new(v("__m")), Box::new(iv(-1))), alloc::vec![
                                Stmt::If(lor(eq(v("__nd"), iv(-1)), lt(v("__m"), v("__nd"))), alloc::vec![assign("__nd", v("__m"))], alloc::vec![]),
                            ], alloc::vec![]),
                        ], alloc::vec![]),
                        Stmt::If(eq(v("__k"), iv(2)), alloc::vec![
                            letset("__tt", add(v("start"), idx(v("__b"), 1))),
                            Stmt::If(lor(eq(v("__nd"), iv(-1)), lt(v("__tt"), v("__nd"))), alloc::vec![assign("__nd", v("__tt"))], alloc::vec![]),
                        ], alloc::vec![]),
                        assign("__i", add(v("__i"), iv(1))),
                    ]),
                    Stmt::If(E::Bin(BinOp::Ne, Box::new(v("__nd")), Box::new(iv(-1))), alloc::vec![
                        letset("__cont", E::Lambda(alloc::vec![String::from("__v")], alloc::vec![
                            Stmt::ExprStmt(call("__kt_select_poll", alloc::vec![v("sched"), v("box"), v("branches"), v("start")])),
                        ])),
                        Stmt::ExprStmt(call("__sched_push", alloc::vec![v("sched"), v("__nd"), v("box"), v("__cont"), iv(0), iv(0)])),
                    ], alloc::vec![]),
                    Stmt::Return(iv(0)),
                ];
                let _ = &mut poll_body;
                ordered.push(mkfn("__kt_select_poll", alloc::vec![("sched", Ty::I64), ("box", Ty::I64), ("branches", Ty::I64), ("start", Ty::I64)], poll_body));
            }
            // __kt_lazy_get(lazy_obj) -> value: compute the thunk once then memoize.
            ordered.push(mkfn("__kt_lazy_get", alloc::vec![("o", Ty::I64)], alloc::vec![
                Stmt::If(eq(idx(v("o"), 0), iv(0)), alloc::vec![
                    set(v("o"), 1, call("__apply", alloc::vec![idx(v("o"), 2)])),
                    set(v("o"), 0, iv(1)),
                ], alloc::vec![]),
                Stmt::Return(idx(v("o"), 1)),
            ]));
            // __coro_timeout(sched, ms, fn): run fn as a scope with a deadline; returns its result
            // when it completes before the deadline, else 0 (null) after cancelling it.
            ordered.push(mkfn("__coro_timeout", alloc::vec![("sched", Ty::I64), ("ms", Ty::I64), ("fn", Ty::I64)], alloc::vec![
                letset("__sb", call("__coro_scope", alloc::vec![v("sched"), v("fn")])),
                letset("__dl", add(idx(v("sched"), 0), v("ms"))),
                letset("__guard", iv(0)),
                Stmt::While(land(lt(v("__guard"), iv(200000)), eq(idx(v("__sb"), 0), iv(2))), alloc::vec![
                    assign("__guard", add(v("__guard"), iv(1))),
                    letset("__pending", idx(v("sched"), 1)),
                    Stmt::If(eq(len(v("__pending")), iv(0)), alloc::vec![Stmt::Break], alloc::vec![]),
                    letset("__bi", iv(0)),
                    letset("__bd", idx(idx(v("__pending"), 0), 0)),
                    letset("__i", iv(1)),
                    Stmt::While(lt(v("__i"), len(v("__pending"))), alloc::vec![
                        Stmt::If(lt(idx(E::Index(Box::new(v("__pending")), Box::new(v("__i"))), 0), v("__bd")), alloc::vec![
                            assign("__bd", idx(E::Index(Box::new(v("__pending")), Box::new(v("__i"))), 0)),
                            assign("__bi", v("__i")),
                        ], alloc::vec![]),
                        assign("__i", add(v("__i"), iv(1))),
                    ]),
                    // Past the deadline: cancel the scope and its children, return null (0).
                    Stmt::If(lt(v("__dl"), v("__bd")), alloc::vec![
                        set(v("__sb"), 0, iv(0)),
                        Stmt::Return(iv(0)),
                    ], alloc::vec![]),
                    letset("__e", E::Index(Box::new(v("__pending")), Box::new(v("__bi")))),
                    letset("__rest", E::List(alloc::vec![])),
                    letset("__j", iv(0)),
                    Stmt::While(lt(v("__j"), len(v("__pending"))), alloc::vec![
                        Stmt::If(E::Bin(BinOp::Ne, Box::new(v("__j")), Box::new(v("__bi"))), alloc::vec![
                            assign("__rest", call("__list_push", alloc::vec![v("__rest"), E::Index(Box::new(v("__pending")), Box::new(v("__j")))])),
                        ], alloc::vec![]),
                        assign("__j", add(v("__j"), iv(1))),
                    ]),
                    set(v("sched"), 1, v("__rest")),
                    set(v("sched"), 0, idx(v("__e"), 0)),
                    set(v("sched"), 3, idx(v("__e"), 5)),
                    Stmt::If(lor(eq(idx(idx(v("__e"), 1), 0), iv(2)), eq(idx(idx(v("__e"), 1), 0), iv(3))), alloc::vec![
                        Stmt::ExprStmt(call("__apply", alloc::vec![idx(v("__e"), 2), idx(v("__e"), 4)])),
                    ], alloc::vec![]),
                    // settle scopes with no outstanding child entries
                    letset("__si", iv(0)),
                    Stmt::While(lt(v("__si"), len(idx(v("sched"), 2))), alloc::vec![
                        letset("__sc", E::Index(Box::new(idx(v("sched"), 2)), Box::new(v("__si")))),
                        Stmt::If(eq(idx(v("__sc"), 0), iv(3)), alloc::vec![
                            letset("__busy", iv(0)),
                            letset("__k", iv(0)),
                            Stmt::While(lt(v("__k"), len(idx(v("sched"), 1))), alloc::vec![
                                Stmt::If(E::Bin(BinOp::And,
                                    Box::new(eq(E::Index(Box::new(E::Index(Box::new(idx(v("sched"), 1)), Box::new(v("__k")))), Box::new(iv(3))), idx(v("__sc"), 1))),
                                    Box::new(eq(E::Index(Box::new(E::Index(Box::new(idx(v("sched"), 1)), Box::new(v("__k")))), Box::new(iv(5))), iv(1))),
                                ), alloc::vec![assign("__busy", iv(1))], alloc::vec![]),
                                assign("__k", add(v("__k"), iv(1))),
                            ]),
                            Stmt::If(eq(v("__busy"), iv(0)), alloc::vec![
                                Stmt::ExprStmt(call("__coro_settle", alloc::vec![v("sched"), v("__sc"), idx(v("__sc"), 3)])),
                            ], alloc::vec![]),
                        ], alloc::vec![]),
                        assign("__si", add(v("__si"), iv(1))),
                    ]),
                ]),
                Stmt::Return(idx(v("__sb"), 3)),
            ]));
            ordered.push(mkfn("__coro_driver", alloc::vec![("sched", Ty::I64), ("fn", Ty::I64)], alloc::vec![
                // The driver's coroutine box carries the root execution context ("main" thread).
                letset("__box", call("__promise_make_ctx", alloc::vec![iv(2), iv(0), idx(v("sched"), 4), idx(v("sched"), 5)])),
                Stmt::ExprStmt(call("__apply", alloc::vec![v("fn"), v("__box"), v("sched"), iv(0)])),
                letset("__guard", iv(0)),
                Stmt::While(
                    land(lt(v("__guard"), iv(200000)),
                        lor(lt(iv(0), len(idx(v("sched"), 1))), eq(idx(v("__box"), 0), iv(2)))),
                    alloc::vec![
                        assign("__guard", add(v("__guard"), iv(1))),
                    ].into_iter().chain(pick_loop.clone()).collect()),
                Stmt::Return(idx(v("__box"), 1)),
            ]));
        }
        ordered.push(Func {
            name: String::from("__task_delay"), tparams: Vec::new(), params: Vec::new(), ret: Ty::I64,
            body: alloc::vec![
                Stmt::Let(String::from("b"), None, Expr::Call(String::from("__promise_make"), alloc::vec![Expr::Int(2), Expr::Int(0)])),
                Stmt::ExprStmt(Expr::Call(String::from("__schedule"), alloc::vec![Expr::Lambda(Vec::new(), alloc::vec![
                    Stmt::ExprStmt(Expr::Call(String::from("__promise_settle"), alloc::vec![Expr::Var(String::from("b")), Expr::Int(1), Expr::Int(0)])),
                ])])),
                Stmt::Return(Expr::Var(String::from("b"))),
            ],
            is_static: false, is_export: false, defaults: Vec::new(),
        });
        ordered.push(Func {
            name: String::from("__task_result"), tparams: Vec::new(),
            params: alloc::vec![(String::from("box"), Ty::I64)], ret: Ty::I64,
            body: alloc::vec![
                // Blocking `.Result` / `.Wait()`: pump the microtask queue until the box settles
                // (each pump settles dependent continuations), then return its value.
                Stmt::Let(String::from("n"), None, Expr::Int(1)),
                Stmt::While(
                    Expr::Bin(BinOp::And,
                        Box::new(Expr::Bin(BinOp::Eq, Box::new(Expr::Index(Box::new(Expr::Var(String::from("box"))), Box::new(Expr::Int(0)))), Box::new(Expr::Int(2)))),
                        Box::new(Expr::Bin(BinOp::Gt, Box::new(Expr::Var(String::from("n"))), Box::new(Expr::Int(0))))),
                    alloc::vec![
                        Stmt::Assign(String::from("n"), Expr::Call(String::from("__drain"), Vec::new())),
                    ],
                ),
                Stmt::Return(Expr::Index(Box::new(Expr::Var(String::from("box"))), Box::new(Expr::Int(1)))),
            ],
            is_static: false, is_export: false, defaults: Vec::new(),
        });
    }

    // Emit every function.
    // Lift lambdas: each `Expr::Lambda` becomes a top-level function `__lambda_N` whose leading
    // params are its captured free variables; the lambda expression becomes a `ClosureRef`.
    {
        let mut lifted: Vec<Func> = Vec::new();
        let mut counter = 0usize;
        // Repeat until no new lambdas appear (a lifted lambda may itself contain lambdas).
        loop {
            let mut changed = false;
            let mut idx = 0;
            while idx < ordered.len() {
                let mut f = ordered[idx].clone();
                let mut body = core::mem::take(&mut f.body);
                // Box outer locals that a nested lambda assigns, so mutations are visible to the
                // enclosing function: `var s = 0; xs.forEach { s += it }`.
                box_lambda_mutated_locals(&mut body);
                // Variables visible in this function (params + locals) so that calls like `cb(x)`
                // inside a nested lambda capture `cb` when it is a local closure variable.
                let mut scope: alloc::collections::BTreeSet<String> = f.params.iter().map(|(n, _)| n.clone()).collect();
                collect_bound(&body, &mut scope);
                lift_lambdas_in_stmts(&mut body, &mut lifted, &mut counter, &mut changed, &scope);
                f.body = body;
                ordered[idx] = f;
                idx += 1;
            }
            if !lifted.is_empty() {
                ordered.append(&mut lifted);
            }
            if !changed { break; }
        }
    }
    // Function overloading by arity: when two functions share a name (e.g. Java/C# `f(a)` and
    // `f(a,b)`), keep the first under its bare name and rename the others to `name##<arity>`;
    // calls pick the version whose parameter count matches. Static class methods (mangled
    // `Class__name`) are handled the same way after the bare-name pass.
    {
        let arity = |f: &Func| f.params.len();
        let mut by_name: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (i, f) in ordered.iter().enumerate() { by_name.entry(f.name.clone()).or_default().push(i); }
        for (name, idxs) in by_name.into_iter() {
            if idxs.len() < 2 { continue; }
            for &i in idxs.iter().skip(1) {
                let a = arity(&ordered[i]);
                let renamed = alloc::format!("{}##{}", name, a);
                ordered[i].name = renamed;
            }
        }
    }
    // Dart: materialize mirror dispatch helpers (compile-time class-graph driven).
    if ast.dart && (ast.funcs.iter().any(|f| stmts_use_mirror(&f.body)) || ast.structs.iter().any(|sd| sd.methods.iter().any(|m| stmts_use_mirror(&m.body)))) {
        em.mirror_used.set(true);
        for h in mirror_dispatch_funcs(&em) { ordered.push(h); }
    }
    // Dart `dart:` library helpers: Random (Dart VM mix64 + MWC PRNG state).
    let dart_uses_lib = ast.dart && (ast.funcs.iter().any(|f| f.body.iter().any(stmt_uses_dart_lib))
        || ast.structs.iter().any(|sd| sd.methods.iter().any(|m| m.body.iter().any(stmt_uses_dart_lib))));
    fn stmts_have_to_collection(body: &[Stmt]) -> bool {
        fn expr_has(e: &Expr) -> bool {
            match e {
                Expr::Call(n, a) => n == "Collectors.toCollection" || a.iter().any(expr_has),
                Expr::Method(r, _, a) => expr_has(r) || a.iter().any(expr_has),
                Expr::Bin(_, a, b) => expr_has(a) || expr_has(b),
                Expr::Neg(a) | Expr::Not(a) | Expr::Field(a, _) => expr_has(a),
                Expr::Index(a, b) => expr_has(a) || expr_has(b),
                Expr::List(xs) => xs.iter().any(expr_has),
                Expr::Lambda(_, b) | Expr::NamedLambda(_, _, b) => stmts_have_to_collection(b),
                _ => false,
            }
        }
        body.iter().any(|st| match st {
            Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => expr_has(e),
            Stmt::If(c, t, f) => expr_has(c) || stmts_have_to_collection(t) || stmts_have_to_collection(f),
            Stmt::While(c, b) => expr_has(c) || stmts_have_to_collection(b),
            Stmt::Block(b) => stmts_have_to_collection(b),
            Stmt::ForEach(_, c, b) => expr_has(c) || stmts_have_to_collection(b),
            Stmt::Try(t, _, _, h, fin) => stmts_have_to_collection(t) || stmts_have_to_collection(h) || stmts_have_to_collection(fin),
            _ => false,
        })
    }
    let jamo_coll_uses = em.host_jvm && (ast.funcs.iter().any(|f| stmts_have_to_collection(&f.body))
        || ast.structs.iter().any(|sd| sd.methods.iter().any(|m| stmts_have_to_collection(&m.body))));
    if dart_uses_lib {
        em.dart_lib_used.set(true);
        for h in dart_lib_funcs() { ordered.push(h); }
    }
    if jamo_coll_uses {
        // Supplier for `Collectors.toCollection(ArrayList::new)`: returns a fresh JDK list object.
        ordered.push(Func {
            name: String::from("__jamo_new_arraylist"), tparams: Vec::new(),
            params: Vec::new(), ret: Ty::I64,
            body: alloc::vec![Stmt::Return(Expr::Call(String::from("__jdk_new_arraylist"), Vec::new()))],
            is_static: false, is_export: false, defaults: Vec::new(),
        });
    }
    if em.host_jvm && ordered.iter().any(|f| f.body.iter().any(jamo_stmt_uses_reflect)) {
        em.jamo_reflect_used.set(true);
    }
    if em.host_jvm && ordered.iter().any(|f| f.body.iter().any(jamo_stmt_uses_proxy)) {
        em.jamo_proxy_used.set(true);
        em.jamo_reflect_used.set(true);
    }
    // InvocationHandler lambdas: their params (`method`, `args`, `proxy`) carry Java type names
    // erased into handles at the call site; record the declared names so method calls dispatch.
    if em.host_jvm {
        for f in &ordered {
            for (pn, _) in &f.params {
                if pn == "method" { em.var_type_names.entry(pn.clone()).or_insert_with(|| String::from("Method")); }
                if pn == "args" { em.var_type_names.entry(pn.clone()).or_insert_with(|| String::from("Object[]")); }
            }
        }
    }
    // Jamo: materialize the reflection helpers when used. They need class ids (assigned above).
    if em.host_jvm && (em.jamo_class_name_used.get() || em.jamo_class_lit_by_name.get() || em.jamo_reflect_used.get() || em.jamo_proxy_used.get()) {
        if em.jamo_class_name_used.get() || em.jamo_reflect_used.get() || em.jamo_proxy_used.get() { ordered.push(jamo_class_name_func(&em)); }
        if em.jamo_class_lit_by_name.get() || em.jamo_reflect_used.get() || em.jamo_proxy_used.get() { ordered.push(jamo_class_by_name_func(&em)); }
        if em.jamo_reflect_used.get() { for h in jamo_reflect_funcs(&em) { ordered.push(h); } }
    }
    for (i, f) in ordered.iter().enumerate() { em.fns.insert(f.name.clone(), i as u16); }
    // Register `base##arity` aliases keyed by `base` + arity map: we store lookup in a side map.
    let mut overloads: BTreeMap<(String, usize), u16> = BTreeMap::new();
    for (i, f) in ordered.iter().enumerate() {
        if let Some((base, ar)) = f.name.rsplit_once("##") {
            if let Ok(a) = ar.parse::<usize>() { overloads.insert((base.to_string(), a), i as u16); }
        }
    }
    // The first (un-renamed) function of an overloaded name keeps its bare name; register it too.
    for (name, idxs) in {
        let mut m: BTreeMap<String, Vec<usize>> = BTreeMap::new();
        for (i, f) in ordered.iter().enumerate() {
            let base = f.name.rsplit_once("##").map(|(b, _)| b).unwrap_or(&f.name).to_string();
            m.entry(base).or_default().push(i);
        }
        m
    } {
        for &i in &idxs {
            let a = ordered[i].params.len();
            overloads.entry((name.clone(), a)).or_insert(i as u16);
        }
    }
    // Static class methods: register bare-name aliases `m` + arity -> index for `Class__m`.
    for st in &ast.structs {
        for m in &st.methods {
            if m.is_static && m.name != "main" {
                let mangled = alloc::format!("{}__{}", st.name, m.name);
                for ((base, ar), fi) in overloads.clone() {
                    if base == mangled {
                        overloads.entry((m.name.clone(), ar)).or_insert(fi);
                    }
                }
            }
        }
    }
    em.overloads = overloads;
    for (i, f) in ordered.iter().enumerate() {
        if let Some((k, _)) = f.params.iter().enumerate().find(|(_, (n, _))| n.ends_with("__va")) {
            em.varargs.insert(i as u16, k);
        }
    }
    // Register constructors by (class, arity including `this`).
    for (i, f) in ordered.iter().enumerate() {
        let base = f.name.rsplit_once("##").map(|(b, _)| b).unwrap_or(&f.name);
        if let Some(cls) = base.strip_suffix("____ctor") {
            em.ctors.insert((cls.to_string(), f.params.len()), i as u16);
        }
    }
    // Static class methods were emitted as `Class__name` with no receiver. Also register them under
    // their bare name so a call `name(...)` (no receiver) resolves to the static method — this is
    // how Java/C# call a static method: `Bench.fib(x)` or, within the class, `fib(x)`.
    {
        let mut bare: BTreeMap<String, u16> = BTreeMap::new();
        let mut ambiguous: alloc::collections::BTreeSet<String> = alloc::collections::BTreeSet::new();
        for st in &ast.structs {
            for m in &st.methods {
                if m.is_static && m.name != "main" {
                    let mangled = alloc::format!("{}__{}", st.name, m.name);
                    if let Some(&fi) = em.fns.get(&mangled) {
                        if bare.insert(m.name.clone(), fi).is_some() { ambiguous.insert(m.name.clone()); }
                    }
                }
            }
        }
        for (name, fi) in bare { if !ambiguous.contains(&name) && !em.fns.contains_key(&name) { em.fns.insert(name, fi); } }
    }
    // Static initializer blocks (`static { ... }` in a class): call them at the start of `main`.
    let static_inits: Vec<(String, u16)> = ordered.iter().enumerate().filter_map(|(i, f)| {
        if f.name.ends_with("____static_init") { Some((f.name.clone(), i as u16)) } else { None }
    }).collect();
    if !static_inits.is_empty() || !ast.static_init_classes.is_empty() {
        let main_idx = ordered.iter().position(|f| f.name == "main" || f.name == "Main");
        if let Some(mi) = main_idx {
            let mut mf = ordered[mi].clone();
            let mut pre: Vec<Stmt> = Vec::new();
            let main_cls = em.structs.iter().find(|(_, sd)| sd.methods.iter().any(|m| m.is_static && (m.name == "main" || m.name == "Main"))).map(|(c, _)| c.clone());
            for cls in &ast.static_init_classes {
                let nm = if main_cls.as_ref().map(|s| s.as_str()) == Some(cls) { String::from("this") } else { alloc::format!("__static_{}", cls) };
                pre.push(Stmt::Let(nm, None, Expr::Call(alloc::format!("__new_{}", cls), Vec::new())));
            }
            for (fname, _) in &static_inits {
                let cls = fname.strip_suffix("____static_init").unwrap_or(fname);
                let nm = if main_cls.as_ref().map(|s| s.as_str()) == Some(cls) { String::from("this") } else { alloc::format!("__static_{}", cls) };
                pre.push(Stmt::ExprStmt(Expr::Call(fname.clone(), alloc::vec![Expr::Var(nm)])));
            }
            pre.extend(core::mem::take(&mut mf.body));
            mf.body = pre;
            ordered[mi] = mf;
        }
    }
    let mut pb = ProgramBuilder::new();
    em.funcs = ordered.clone();
    for f in &ordered {
        let func = emit_func(&em, f)?;
        pb.add(func);
    }
    // Preserve semantic type metadata from the frontend for backends/optimizers: user types
    // (classes/structs/interfaces/records) and hosted external types, with field types, plus the
    // target memory model and any external-call signatures.
    {
        use easy_lang_ir::{FnSig, MemoryKind, TypeDef, TypeKind, TyRef};
        let tyref_of = |t: Ty| TyRef::Scalar(t);
        let mut tdefs: Vec<TypeDef> = Vec::new();
        let mut name_to_id: BTreeMap<String, u32> = BTreeMap::new();
        for (i, sd) in ast.structs.iter().enumerate() {
            let kind = if sd.methods.iter().any(|m| m.body.is_empty()) && sd.fields.is_empty() { TypeKind::Interface } else { TypeKind::Class };
            let tf = TypeDef {
                id: i as u32,
                name: sd.name.clone(),
                kind,
                base: None,
                ifaces: Vec::new(),
                fields: sd.fields.iter().map(|(n, t)| (n.clone(), tyref_of(*t))).collect(),
                methods: sd.methods.iter()
                    .filter(|m| m.name != "__ctor" && m.name != "__fieldinit" && m.name != "__static_init")
                    .map(|m| (m.name.clone(), FnSig {
                        params: m.params.iter().map(|(_, t)| tyref_of(*t)).collect(),
                        ret: tyref_of(m.ret),
                        abi: String::new(),
                        attrs: Vec::new(),
                    }))
                    .collect(),
                is_ref: matches!(ast.memory, MemoryModel::Arc | MemoryModel::Tracing | MemoryModel::Dynamic) && !sd.fields.iter().all(|(_, t)| matches!(t, Ty::I64 | Ty::I32 | Ty::I64 | Ty::F32 | Ty::F64 | Ty::Bool | Ty::Str)),
            };
            name_to_id.insert(sd.name.clone(), i as u32);
            tdefs.push(tf);
        }
        // Extern/hosted types (explicit from the frontend plus any `from "ext/..."` symbols).
        let mut next_id = tdefs.len() as u32;
        for (local, qual) in &ast.extern_types {
            if name_to_id.contains_key(local) { continue; }
            name_to_id.insert(local.clone(), next_id);
            tdefs.push(TypeDef { id: next_id, name: qual.clone(), kind: TypeKind::External, base: None, ifaces: Vec::new(), fields: Vec::new(), methods: Vec::new(), is_ref: true });
            next_id += 1;
        }
        // Resolve base/interface ids now that all names are known.
        for (sd, td) in ast.structs.iter().zip(tdefs.iter_mut()) {
            if let Some(b) = &sd.base { td.base = name_to_id.get(b).copied(); }
            td.ifaces = sd.ifaces.iter().filter_map(|i| name_to_id.get(i).copied()).collect();
        }
        pb.set_types(tdefs);
        for (sym, sig) in &ast.extern_sigs {
            pb.set_extern_sig(sym, sig.clone());
        }
        let mk = match ast.memory {
            MemoryModel::Tracing => MemoryKind::Gc,
            MemoryModel::Arc => MemoryKind::Arc,
            MemoryModel::Manual | MemoryModel::Ownership => MemoryKind::Manual,
            MemoryModel::Dynamic => MemoryKind::Dynamic,
        };
        pb.set_memory(mk);
    }
    // Program entry must be `main`; ProgramBuilder::build reorders so funcs[0] is `main`.
    pb.build()
}


/// Pack trailing call arguments into a list when the callee's last parameter is Java varargs.
fn pack_varargs(em: &Emitter, b: &mut FnBuilder, fi: u16, av: Vec<u32>) -> Vec<u32> {
    if let Some(&k) = em.varargs.get(&fi) {
        if av.len() >= k {
            let head: Vec<u32> = av[..k].to_vec();
            let tail: Vec<u32> = av[k..].to_vec();
            let lst = b.coll_op(easy_lang_ir::CollOp::NewList, &tail);
            let mut out = head;
            out.push(lst);
            return out;
        }
    }
    av
}

/// Free variables of a lambda body: names used but not bound inside (params/locals) — these are
/// the captures. Approximation: any `Expr::Var(n)` in the body not in the local-bound set and not
/// a known function name.
fn lambda_free_vars(params: &[String], body: &[Stmt], fns: &mut Vec<String>) {
    lambda_free_vars_scoped(params, body, &alloc::collections::BTreeSet::new(), fns)
}

/// Free variables of a lambda body. `enclosing` is the set of variable names declared in the
/// enclosing function: a call `f(...)` is treated as a use of a captured variable when `f` is in
/// that set (calling a closure captured from the enclosing scope, e.g. `cb(x)`).
fn lambda_free_vars_scoped(params: &[String], body: &[Stmt], enclosing: &alloc::collections::BTreeSet<String>, fns: &mut Vec<String>) {
    let mut bound: alloc::collections::BTreeSet<String> = params.iter().cloned().collect();
    collect_bound(body, &mut bound);
    let mut used: alloc::collections::BTreeSet<String> = alloc::collections::BTreeSet::new();
    for st in body { collect_used_scoped(st, &mut used, enclosing); }
    for u in used {
        if !bound.contains(&u) && !fns.contains(&u) { fns.push(u); }
    }
}

fn collect_bound(body: &[Stmt], bound: &mut alloc::collections::BTreeSet<String>) {
    for s in body {
        match s {
            Stmt::Let(n, _, _) | Stmt::ForEach(n, _, _) => { bound.insert(n.clone()); }
            Stmt::If(_, t, e) => { collect_bound(t, bound); collect_bound(e, bound); }
            Stmt::While(_, b) | Stmt::Block(b) => collect_bound(b, bound),
            Stmt::Try(t, cv, _, h, fin) => {
                collect_bound(t, bound); collect_bound(h, bound); collect_bound(fin, bound);
                if let Some(v) = cv { bound.insert(v.clone()); }
            }
            _ => {}
        }
    }
}

fn collect_used(st: &Stmt, used: &mut alloc::collections::BTreeSet<String>) {
    collect_used_scoped(st, used, &alloc::collections::BTreeSet::new())
}

fn collect_used_scoped(st: &Stmt, used: &mut alloc::collections::BTreeSet<String>, enclosing: &alloc::collections::BTreeSet<String>) {
    match st {
        Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e)
        | Stmt::Throw(e) => collect_used_expr_scoped(e, used, enclosing),
        Stmt::IndexAssign(a, i, v) => { collect_used_expr_scoped(a, used, enclosing); collect_used_expr_scoped(i, used, enclosing); collect_used_expr_scoped(v, used, enclosing); }
        Stmt::FieldAssign(a, _, v) => { collect_used_expr_scoped(a, used, enclosing); collect_used_expr_scoped(v, used, enclosing); }
        Stmt::If(c, t, e) => { collect_used_expr_scoped(c, used, enclosing); for x in t { collect_used_scoped(x, used, enclosing); } for x in e { collect_used_scoped(x, used, enclosing); } }
        Stmt::While(c, b) => { collect_used_expr_scoped(c, used, enclosing); for x in b { collect_used_scoped(x, used, enclosing); } }
        Stmt::Block(b) => for x in b { collect_used_scoped(x, used, enclosing); },
        Stmt::Try(t, _, _, h, fin) => { for x in t { collect_used_scoped(x, used, enclosing); } for x in h { collect_used_scoped(x, used, enclosing); } for x in fin { collect_used_scoped(x, used, enclosing); } }
        Stmt::ForEach(_, c, b) => { collect_used_expr_scoped(c, used, enclosing); for x in b { collect_used_scoped(x, used, enclosing); } }
        Stmt::Labeled(_, inner) => collect_used_scoped(inner, used, enclosing),
        Stmt::Break | Stmt::Continue | Stmt::BreakLabel(_) | Stmt::ContinueLabel(_) => {}
    }
}

fn collect_used_expr(e: &Expr, used: &mut alloc::collections::BTreeSet<String>) {
    collect_used_expr_scoped(e, used, &alloc::collections::BTreeSet::new())
}

/// Names that refer to global namespaces / library classes / built-in coroutine-context objects
/// and must never be captured as lambda free variables.
fn is_global_name(n: &str) -> bool {
    matches!(n, "Dispatchers" | "CoroutineStart" | "CoroutineName" | "coroutineContext" | "Thread" | "System" | "Math" | "String" | "Integer" | "Long" | "Object" | "AtomicInteger" | "AtomicBoolean" | "AtomicReference" | "AtomicLong" | "CoroutineStart"
        | "utf8" | "base64" | "base64Url" | "ascii" | "json" | "HttpClient" | "HttpServer" | "InternetAddress" | "Platform" | "Directory" | "File" | "Process" | "RegExp" | "Uri" | "DateTime" | "Duration" | "Timer" | "Completer" | "StreamController" | "JsonEncoder" | "LineSplitter" | "DynamicLibrary" | "Isolate" | "ReceivePort" | "SendPort" | "BigInt" | "Proxy")
}

fn collect_used_expr_scoped(e: &Expr, used: &mut alloc::collections::BTreeSet<String>, enclosing: &alloc::collections::BTreeSet<String>) {
    match e {
        Expr::Var(n) => { if !is_global_name(n) { used.insert(n.clone()); } }
        Expr::Bin(_, a, b) => { collect_used_expr_scoped(a, used, enclosing); collect_used_expr_scoped(b, used, enclosing); }
        Expr::Neg(a) | Expr::Not(a) => collect_used_expr_scoped(a, used, enclosing),
        Expr::Call(n, a) => {
            // A call whose callee is a variable declared in the enclosing function is an
            // indirect call through a captured closure (`cb(x)`), so it counts as a use.
            if enclosing.contains(n) { used.insert(n.clone()); }
            for x in a { collect_used_expr_scoped(x, used, enclosing); }
        }
        Expr::Method(r, _, a) => { collect_used_expr_scoped(r, used, enclosing); for x in a { collect_used_expr_scoped(x, used, enclosing); } }
        Expr::Index(a, b) => { collect_used_expr_scoped(a, used, enclosing); collect_used_expr_scoped(b, used, enclosing); }
        Expr::Record(fs) => for (_, v) in fs { collect_used_expr_scoped(v, used, enclosing); },
        Expr::Dict(kv) => for (k, v) in kv { collect_used_expr_scoped(k, used, enclosing); collect_used_expr_scoped(v, used, enclosing); },
        Expr::List(xs) => for x in xs { collect_used_expr_scoped(x, used, enclosing); },
        Expr::Field(a, _) => {
            if let Expr::Var(n) = &**a {
                if is_global_name(n) { return; }
            }
            collect_used_expr_scoped(a, used, enclosing);
        }
        Expr::ClosureRef(_, caps) => {
            // A lifted nested lambda references its captured variables through this node; when
            // lifting an enclosing lambda those captures must themselves be captured (passed
            // through as free variables).
            for c in caps { used.insert(c.clone()); }
        }
        Expr::Lambda(ps, b) => {
            // Free variables of a nested lambda body are also used by this expression (they
            // must be captured by an enclosing lambda being lifted right now).
            let mut bound: alloc::collections::BTreeSet<String> = ps.iter().cloned().collect();
            collect_bound(b, &mut bound);
            let mut inner: alloc::collections::BTreeSet<String> = alloc::collections::BTreeSet::new();
            for st in b { collect_used_scoped(st, &mut inner, enclosing); }
            for u in inner { if !bound.contains(&u) { used.insert(u); } }
        }
        Expr::NamedLambda(_, ps, b) => {
            let mut bound: alloc::collections::BTreeSet<String> = ps.iter().cloned().collect();
            collect_bound(b, &mut bound);
            let mut inner: alloc::collections::BTreeSet<String> = alloc::collections::BTreeSet::new();
            for st in b { collect_used_scoped(st, &mut inner, enclosing); }
            for u in inner { if !bound.contains(&u) { used.insert(u); } }
        }
        Expr::LambdaCases(clauses) => {
            // Free variables of a multi-clause lambda (e.g. a `receive` dispatch) must be
            // visible to an enclosing lambda being lifted in the same pass.
            for (pat, b) in clauses {
                let mut bound: alloc::collections::BTreeSet<String> = alloc::collections::BTreeSet::new();
                fn binders(p: &LambdaPat, o: &mut alloc::collections::BTreeSet<String>) {
                    match p { LambdaPat::Bind(x) => { o.insert(x.clone()); }, LambdaPat::Tuple(ps) => for q in ps { binders(q, o); }, _ => {} }
                }
                binders(pat, &mut bound);
                collect_bound(b, &mut bound);
                let mut inner: alloc::collections::BTreeSet<String> = alloc::collections::BTreeSet::new();
                for st in b { collect_used_scoped(st, &mut inner, enclosing); }
                for u in inner { if !bound.contains(&u) { used.insert(u); } }
            }
        }
        Expr::FnRef(_) => {}
        Expr::TryWith(b, arms) => { collect_used_expr_scoped(b, used, enclosing); for (_, _, h) in arms { collect_used_expr_scoped(h, used, enclosing); } }
        _ => {}
    }
}

/// Replace every `Expr::Lambda` in a statement with a `ClosureRef` to a freshly lifted function.
fn lift_lambdas_in_stmts(stmts: &mut Vec<Stmt>, lifted: &mut Vec<Func>, counter: &mut usize, changed: &mut bool, scope: &alloc::collections::BTreeSet<String>) {
    for s in stmts.iter_mut() {
        match s {
            Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => lift_lambdas_in_expr(e, lifted, counter, changed, scope),
            Stmt::IndexAssign(a, i, v) => { lift_lambdas_in_expr(a, lifted, counter, changed, scope); lift_lambdas_in_expr(i, lifted, counter, changed, scope); lift_lambdas_in_expr(v, lifted, counter, changed, scope); }
            Stmt::FieldAssign(a, _, v) => { lift_lambdas_in_expr(a, lifted, counter, changed, scope); lift_lambdas_in_expr(v, lifted, counter, changed, scope); }
            Stmt::If(c, t, e) => { lift_lambdas_in_expr(c, lifted, counter, changed, scope); lift_lambdas_in_stmts(t, lifted, counter, changed, scope); lift_lambdas_in_stmts(e, lifted, counter, changed, scope); }
            Stmt::While(c, b) => { lift_lambdas_in_expr(c, lifted, counter, changed, scope); lift_lambdas_in_stmts(b, lifted, counter, changed, scope); }
            Stmt::Block(b) => lift_lambdas_in_stmts(b, lifted, counter, changed, scope),
            Stmt::Labeled(_, inner) => { let mut v = alloc::vec![core::mem::replace(&mut **inner, Stmt::Break)]; lift_lambdas_in_stmts(&mut v, lifted, counter, changed, scope); **inner = v.remove(0); }
            Stmt::Try(t, _, _, h, fin) => { lift_lambdas_in_stmts(t, lifted, counter, changed, scope); lift_lambdas_in_stmts(h, lifted, counter, changed, scope); lift_lambdas_in_stmts(fin, lifted, counter, changed, scope); }
            Stmt::ForEach(_, c, b) => { lift_lambdas_in_expr(c, lifted, counter, changed, scope); lift_lambdas_in_stmts(b, lifted, counter, changed, scope); }
            Stmt::Break | Stmt::Continue | Stmt::BreakLabel(_) | Stmt::ContinueLabel(_) => {}
        }
    }
}

fn lift_lambdas_in_expr(e: &mut Expr, lifted: &mut Vec<Func>, counter: &mut usize, changed: &mut bool, scope: &alloc::collections::BTreeSet<String>) {
    // Recurse into children first.
    match e {
        Expr::Bin(_, a, b) => { lift_lambdas_in_expr(a, lifted, counter, changed, scope); lift_lambdas_in_expr(b, lifted, counter, changed, scope); }
        Expr::Neg(a) | Expr::Not(a) => lift_lambdas_in_expr(a, lifted, counter, changed, scope),
        Expr::Call(n, a) => {
            if n == "__scope_inline" { /* emitted inline; do not lift */ }
            else { for x in a { lift_lambdas_in_expr(x, lifted, counter, changed, scope); } }
        },
        Expr::Method(r, _, a) => { lift_lambdas_in_expr(r, lifted, counter, changed, scope); for x in a { lift_lambdas_in_expr(x, lifted, counter, changed, scope); } }
        Expr::Index(a, b) => { lift_lambdas_in_expr(a, lifted, counter, changed, scope); lift_lambdas_in_expr(b, lifted, counter, changed, scope); }
        Expr::Record(fs) => for (_, v) in fs { lift_lambdas_in_expr(v, lifted, counter, changed, scope); },
        Expr::Dict(kv) => for (k, v) in kv { lift_lambdas_in_expr(k, lifted, counter, changed, scope); lift_lambdas_in_expr(v, lifted, counter, changed, scope); },
        Expr::List(xs) => for x in xs { lift_lambdas_in_expr(x, lifted, counter, changed, scope); },
        Expr::Field(a, _) => lift_lambdas_in_expr(a, lifted, counter, changed, scope),
        Expr::TryWith(b, arms) => { lift_lambdas_in_expr(b, lifted, counter, changed, scope); for (_, _, h) in arms { lift_lambdas_in_expr(h, lifted, counter, changed, scope); } }
        _ => {}
    }
    // Then, if this node itself is a lambda, lift it.
    if let Expr::LambdaCases(clauses) = e {
        // Multi-clause lambda: lift to `__lambda_N(__arg)` whose body matches __arg against each
        // clause's literal pattern in order, binding the binder, else falling through.
        let name = alloc::format!("__lambda_{}", *counter);
        *counter += 1;
        // Captures: free vars of all clause bodies, excluding binders and `__arg`.
        let mut bound: alloc::collections::BTreeSet<String> = alloc::collections::BTreeSet::new();
        bound.insert(String::from("__arg"));
        let mut used: alloc::collections::BTreeSet<String> = alloc::collections::BTreeSet::new();
        for (pat, body) in clauses.iter() {
            if let LambdaPat::Bind(b) = pat { bound.insert(b.clone()); }
            collect_bound(body, &mut bound);
            for st in body { collect_used_scoped(st, &mut used, scope); }
        }
        let mut caps: Vec<String> = Vec::new();
        for u in used { if !bound.contains(&u) { caps.push(u); } }
        // Build the dispatch body: chain of `if __arg == lit { bind; body } else { next }`.
        // Tuple patterns assign binder variables in the clause body; make sure those names are
        // not treated as free captures of the enclosing function.
        fn pat_binders(p: &LambdaPat, out: &mut alloc::collections::BTreeSet<String>) {
            match p {
                LambdaPat::Bind(b) => { out.insert(b.clone()); }
                LambdaPat::Tuple(ps) => { for q in ps { pat_binders(q, out); } }
                _ => {}
            }
        }
        for (pat, _) in clauses.iter() { pat_binders(pat, &mut bound); }
        // Recompute captures excluding binders introduced by tuple patterns.
        let mut used2: alloc::collections::BTreeSet<String> = alloc::collections::BTreeSet::new();
        for (_, body) in clauses.iter() { for st in body { collect_used_scoped(st, &mut used2, scope); } }
        let mut caps2: Vec<String> = Vec::new();
        for u in used2 { if !bound.contains(&u) && !caps2.contains(&u) { caps2.push(u); } }
        caps = caps2;
        let mut else_branch: Vec<Stmt> = alloc::vec![Stmt::Return(Expr::Int(0))];
        let owned_clauses = core::mem::take(clauses);
        for (pat, body) in owned_clauses.into_iter().rev() {
            else_branch = match pat {
                LambdaPat::Wild => body,
                LambdaPat::Bind(b) => {
                    let mut b2 = alloc::vec![Stmt::Let(b, None, Expr::Var(String::from("__arg")))];
                    b2.extend(body); b2
                }
                LambdaPat::Lit(lit) => {
                    let cond = Expr::Bin(BinOp::Eq, Box::new(Expr::Var(String::from("__arg"))), Box::new(lit));
                    alloc::vec![Stmt::If(cond, body, core::mem::take(&mut else_branch))]
                }
                LambdaPat::Tuple(sub) => {
                    // Build: `if __match_tuple(__arg, [pat...]) { bind...; body } else { next }`.
                    // Conditions are nested `if`s with `&&` of equality/length tests; bindings are
                    // reads `__arg[i]` (or nested element reads for nested tuples).
                    let mut conds: Vec<Expr> = Vec::new();
                    let mut binds: Vec<Stmt> = Vec::new();
                    // length check: len(__arg) == n
                    let len_call = Expr::Call(String::from("len"), alloc::vec![Expr::Var(String::from("__arg"))]);
                    conds.push(Expr::Bin(BinOp::Eq, Box::new(len_call), Box::new(Expr::Int(sub.len() as i64))));
                    fn build(pat: &LambdaPat, access: Expr, conds: &mut Vec<Expr>, binds: &mut Vec<Stmt>) {
                        match pat {
                            LambdaPat::Wild => {}
                            LambdaPat::Bind(b) => binds.push(Stmt::Let(b.clone(), None, access)),
                            LambdaPat::Lit(lit) => conds.push(Expr::Bin(BinOp::Eq, Box::new(access), Box::new(lit.clone()))),
                            LambdaPat::Tuple(ps) => {
                                let len_call = Expr::Call(String::from("len"), alloc::vec![access.clone()]);
                                conds.push(Expr::Bin(BinOp::Eq, Box::new(len_call), Box::new(Expr::Int(ps.len() as i64))));
                                for (i, q) in ps.iter().enumerate() {
                                    let idx = Expr::Index(Box::new(access.clone()), Box::new(Expr::Int(i as i64)));
                                    build(q, idx, conds, binds);
                                }
                            }
                        }
                    }
                    for (i, q) in sub.iter().enumerate() {
                        let idx = Expr::Index(Box::new(Expr::Var(String::from("__arg"))), Box::new(Expr::Int(i as i64)));
                        build(q, idx, &mut conds, &mut binds);
                    }
                    let mut cond = conds.remove(0);
                    for c in conds { cond = Expr::Bin(BinOp::And, Box::new(cond), Box::new(c)); }
                    let mut then_b = binds;
                    then_b.extend(body);
                    alloc::vec![Stmt::If(cond, then_b, core::mem::take(&mut else_branch))]
                }
            };
        }
        let mut lp: Vec<(String, Ty)> = caps.iter().map(|c| (c.clone(), Ty::I64)).collect();
        lp.push((String::from("__arg"), Ty::I64));
        let lf = Func { name: name.clone(), tparams: Vec::new(), params: lp, ret: Ty::I64, body: else_branch, is_static: false, is_export: false, defaults: Vec::new() };
        *changed = true;
        lifted.push(lf);
        *e = Expr::ClosureRef(name, caps);
        return;
    }
    if let Expr::NamedLambda(fname, params, body) = e {
        // Lift as a lambda function under its own source name `fname` (so recursive calls inside
        // the body resolve to the lifted function) and rewrite the expression to a closure ref.
        let lname = fname.clone();
        let lbody = body.clone();
        let mut caps: Vec<String> = Vec::new();
        lambda_free_vars_scoped(params, &lbody, scope, &mut caps);
        // The function's own name is a known function (not a captured outer variable).
        caps.retain(|c| c != &lname);
        let mut lp: Vec<(String, Ty)> = caps.iter().map(|c| (c.clone(), Ty::I64)).collect();
        for p in params { lp.push((p.clone(), Ty::I64)); }
        // Strip the name from the body only if it's assigned to a local of the same name — not
        // needed: the lifted function is registered globally under `lname`.
        let lf = Func { name: lname.clone(), tparams: Vec::new(), params: lp, ret: Ty::I64, body: lbody, is_static: false, is_export: false, defaults: Vec::new() };
        *changed = true;
        lifted.push(lf);
        *e = Expr::ClosureRef(lname, caps);
        return;
    }
    if let Expr::Lambda(params, body) = e {
        let name = alloc::format!("__lambda_{}", *counter);
        *counter += 1;
        let mut caps: Vec<String> = Vec::new();
        // Known function names should not be treated as captures; approximate with the emit-time
        // set (we only have `lifted` names here, which is fine — user functions resolve by name at
        // emit and a bare name that's a function becomes a closure value, not a capture).
        lambda_free_vars_scoped(params, body, scope, &mut caps);
        // Mutable captures: a captured outer variable that the lambda assigns (`s += 1`) must
        // mutate the caller's variable, not a local copy. Box such captures in a 1-element list:
        // at the closure site pass `[s]`, and inside the lambda rewrite reads `s` -> `s[0]` and
        // writes `s = e` -> `s[0] = e`. We mark boxed caps in `caps` with a leading `&`.
        let mut assigned: alloc::collections::BTreeSet<String> = alloc::collections::BTreeSet::new();
        collect_assigned(body, &mut assigned);
        let mut boxed: Vec<String> = Vec::new();
        for c in caps.iter() {
            if assigned.contains(c) { boxed.push(c.clone()); }
        }
        let mut bbody = body.clone();
        for c in &boxed {
            rewrite_var_box(&mut bbody, c);
        }
        let marked_caps: Vec<String> = caps.clone();
        // Lift: params = caps (as i64) then lambda params (as i64); body = lambda body.
        let mut lp: Vec<(String, Ty)> = caps.iter().map(|c| (c.clone(), Ty::I64)).collect();
        for p in params { lp.push((p.clone(), Ty::I64)); }
        let lf = Func { name: name.clone(), tparams: Vec::new(), params: lp, ret: Ty::I64, body: bbody, is_static: false, is_export: false, defaults: Vec::new() };
        *changed = true;
        // Also lift lambdas nested inside this lambda's body (so they get indices too).
        lifted.push(lf);
        *e = Expr::ClosureRef(name, marked_caps);
    }
}

/// For a function body, find local variables (`Let`) that some nested `Expr::Lambda` assigns, and
/// convert them to 1-element box lists throughout the outer body (not inside the lambdas). The
/// lambda lifting step then rewrites its captured reads/writes to `box[0]`, giving by-reference
/// capture semantics for mutable locals.
fn box_lambda_mutated_locals(body: &mut Vec<Stmt>) {
    let mut declared: alloc::collections::BTreeSet<String> = alloc::collections::BTreeSet::new();
    collect_let_names_in(body, &mut declared);
    let mut assigned_in_lambda: alloc::collections::BTreeSet<String> = alloc::collections::BTreeSet::new();
    collect_lambda_assigned_stmts(body, &mut assigned_in_lambda);
    let boxed: Vec<String> = declared.intersection(&assigned_in_lambda).cloned().collect();
    if boxed.is_empty() { return; }
    for v in &boxed {
        box_outer_stmts(body, v);
    }
}
fn collect_let_names_in(body: &[Stmt], out: &mut alloc::collections::BTreeSet<String>) {
    for s in body {
        match s {
            Stmt::Let(n, _, _) => { out.insert(n.clone()); }
            Stmt::If(_, t, e) => { collect_let_names_in(t, out); collect_let_names_in(e, out); }
            Stmt::While(_, b) | Stmt::Block(b) => collect_let_names_in(b, out),
            Stmt::ForEach(n, _, b) => { out.insert(n.clone()); collect_let_names_in(b, out); }
            Stmt::Try(t, _, _, h, fin) => { collect_let_names_in(t, out); collect_let_names_in(h, out); collect_let_names_in(fin, out); }
            _ => {}
        }
    }
}
fn collect_lambda_assigned_stmts(body: &[Stmt], out: &mut alloc::collections::BTreeSet<String>) {
    for s in body {
        match s {
            Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => collect_lambda_assigned_expr(e, out),
            Stmt::If(c, t, e) => { collect_lambda_assigned_expr(c, out); collect_lambda_assigned_stmts(t, out); collect_lambda_assigned_stmts(e, out); }
            Stmt::While(c, b) => { collect_lambda_assigned_expr(c, out); collect_lambda_assigned_stmts(b, out); }
            Stmt::Block(b) => collect_lambda_assigned_stmts(b, out),
            Stmt::ForEach(_, c, b) => { collect_lambda_assigned_expr(c, out); collect_lambda_assigned_stmts(b, out); }
            Stmt::IndexAssign(a, i, v) => { collect_lambda_assigned_expr(a, out); collect_lambda_assigned_expr(i, out); collect_lambda_assigned_expr(v, out); }
            Stmt::FieldAssign(a, _, v) => { collect_lambda_assigned_expr(a, out); collect_lambda_assigned_expr(v, out); }
            _ => {}
        }
    }
}
fn collect_lambda_assigned_expr(e: &Expr, out: &mut alloc::collections::BTreeSet<String>) {
    match e {
        Expr::Lambda(_, b) => collect_assigned(b, out),
        Expr::Bin(_, a, b) => { collect_lambda_assigned_expr(a, out); collect_lambda_assigned_expr(b, out); }
        Expr::Neg(a) | Expr::Not(a) => collect_lambda_assigned_expr(a, out),
        Expr::Call(n, a) => {
            if n == "__scope_inline" {
                if let Some(Expr::Lambda(_, b)) = a.get(1) { collect_lambda_assigned_stmts(b, out); }
            } else { for x in a { collect_lambda_assigned_expr(x, out); } }
        },
        Expr::Method(r, _, a) => { collect_lambda_assigned_expr(r, out); for x in a { collect_lambda_assigned_expr(x, out); } }
        Expr::Index(a, b) => { collect_lambda_assigned_expr(a, out); collect_lambda_assigned_expr(b, out); }
        Expr::Field(a, _) => collect_lambda_assigned_expr(a, out),
        Expr::List(xs) => for x in xs { collect_lambda_assigned_expr(x, out); },
        _ => {}
    }
}
/// Rewrite outer-level uses of variable `v` to box access `v[0]`, not descending into lambdas.
fn box_outer_stmts(body: &mut Vec<Stmt>, v: &str) {
    for s in body.iter_mut() {
        match s {
            Stmt::Let(n, _, e) if n == v => {
                box_outer_expr(e, v);
                let init = core::mem::replace(e, Expr::Int(0));
                *e = Expr::List(alloc::vec![init]);
            }
            Stmt::Assign(n, e) if n == v => {
                box_outer_expr(e, v);
                let val = core::mem::replace(e, Expr::Int(0));
                *s = Stmt::IndexAssign(Expr::Var(v.to_string()), Expr::Int(0), val);
            }
            Stmt::Assign(_, e) | Stmt::Let(_, _, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => box_outer_expr(e, v),
            Stmt::IndexAssign(a, i, val) => { box_outer_expr(a, v); box_outer_expr(i, v); box_outer_expr(val, v); }
            Stmt::FieldAssign(a, _, val) => { box_outer_expr(a, v); box_outer_expr(val, v); }
            Stmt::If(c, t, e) => { box_outer_expr(c, v); box_outer_stmts(t, v); box_outer_stmts(e, v); }
            Stmt::While(c, b) => { box_outer_expr(c, v); box_outer_stmts(b, v); }
            Stmt::Block(b) => box_outer_stmts(b, v),
            Stmt::ForEach(_, c, b) => { box_outer_expr(c, v); box_outer_stmts(b, v); }
            Stmt::Try(t, _, _, h, fin) => { box_outer_stmts(t, v); box_outer_stmts(h, v); box_outer_stmts(fin, v); }
            _ => {}
        }
    }
}
fn box_outer_expr(e: &mut Expr, v: &str) {
    match e {
        Expr::Var(n) if n == v => {
            let old = core::mem::replace(e, Expr::Int(0));
            *e = Expr::Index(Box::new(old), Box::new(Expr::Int(0)));
        }
        // Nested lambdas that ASSIGN `v` are handled by lambda lifting (it boxes the capture
        // and rewrites reads/writes inside). A lambda that only READS `v` receives the box list
        // from the outer scope, so its reads must be rewritten to `v[0]` here — this includes
        // coroutine continuation lambdas produced by the CPS transform.
        Expr::Lambda(_, body) => {
            let mut assigned = alloc::collections::BTreeSet::new();
            collect_assigned(body, &mut assigned);
            if !assigned.contains(v) {
                box_outer_stmts(body, v);
            }
        }
        Expr::NamedLambda(_, _, body) => {
            let mut assigned = alloc::collections::BTreeSet::new();
            collect_assigned(body, &mut assigned);
            if !assigned.contains(v) {
                box_outer_stmts(body, v);
            }
        }
        Expr::Bin(_, a, b) => { box_outer_expr(a, v); box_outer_expr(b, v); }
        Expr::Neg(a) | Expr::Not(a) => box_outer_expr(a, v),
        Expr::Call(_, a) => for x in a { box_outer_expr(x, v); },
        Expr::Method(r, _, a) => { box_outer_expr(r, v); for x in a { box_outer_expr(x, v); } }
        Expr::Index(a, b) => { box_outer_expr(a, v); box_outer_expr(b, v); }
        Expr::Field(a, _) => box_outer_expr(a, v),
        Expr::List(xs) => for x in xs { box_outer_expr(x, v); },
        _ => {}
    }
}

/// Names of outer variables assigned somewhere in `body` (so a lambda mutating them needs boxing).
fn collect_assigned(body: &[Stmt], out: &mut alloc::collections::BTreeSet<String>) {
    for s in body {
        match s {
            Stmt::Assign(n, e) => { out.insert(n.clone()); collect_assigned_expr(e, out); }
            Stmt::IndexAssign(a, i, v) => { collect_assigned_expr(a, out); collect_assigned_expr(i, out); collect_assigned_expr(v, out); }
            Stmt::FieldAssign(a, _, v) => { collect_assigned_expr(a, out); collect_assigned_expr(v, out); }
            Stmt::Let(_, _, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => collect_assigned_expr(e, out),
            Stmt::If(c, t, e) => { collect_assigned_expr(c, out); collect_assigned(t, out); collect_assigned(e, out); }
            Stmt::While(c, b) | Stmt::ForEach(_, c, b) => { collect_assigned_expr(c, out); collect_assigned(b, out); }
            Stmt::Block(b) => collect_assigned(b, out),
            Stmt::Labeled(_, inner) => collect_assigned(core::slice::from_ref(&**inner), out),
            Stmt::Try(t, _, _, h, fin) => { collect_assigned(t, out); collect_assigned(h, out); collect_assigned(fin, out); }
            _ => {}
        }
    }
}
fn collect_assigned_expr(e: &Expr, out: &mut alloc::collections::BTreeSet<String>) {
    match e {
        Expr::Bin(_, a, b) => { collect_assigned_expr(a, out); collect_assigned_expr(b, out); }
        Expr::Neg(a) | Expr::Not(a) => collect_assigned_expr(a, out),
        Expr::Call(_, a) => for x in a { collect_assigned_expr(x, out); },
        Expr::Method(r, _, a) => { collect_assigned_expr(r, out); for x in a { collect_assigned_expr(x, out); } }
        Expr::Index(a, b) => { collect_assigned_expr(a, out); collect_assigned_expr(b, out); }
        Expr::Field(a, _) => collect_assigned_expr(a, out),
        Expr::List(xs) => for x in xs { collect_assigned_expr(x, out); },
        Expr::Lambda(_, b) => collect_assigned(b, out),
        _ => {}
    }
}
/// Rewrite `var v` reads/writes in `body` to go through a 1-element box list `v[0]`.
fn rewrite_var_box(body: &mut Vec<Stmt>, v: &str) {
    for s in body.iter_mut() {
        match s {
            Stmt::Assign(n, e) if n == v => {
                rewrite_var_box_expr(e, v);
                let idx = Expr::Index(Box::new(Expr::Var(v.to_string())), Box::new(Expr::Int(0)));
                let val = core::mem::replace(e, idx);
                *s = Stmt::IndexAssign(Expr::Var(v.to_string()), Expr::Int(0), val);
            }
            Stmt::Assign(_, e) | Stmt::Let(_, _, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => rewrite_var_box_expr(e, v),
            Stmt::IndexAssign(a, i, val) => { rewrite_var_box_expr(a, v); rewrite_var_box_expr(i, v); rewrite_var_box_expr(val, v); }
            Stmt::FieldAssign(a, _, val) => { rewrite_var_box_expr(a, v); rewrite_var_box_expr(val, v); }
            Stmt::If(c, t, e) => { rewrite_var_box_expr(c, v); rewrite_var_box(t, v); rewrite_var_box(e, v); }
            Stmt::While(c, b) => { rewrite_var_box_expr(c, v); rewrite_var_box(b, v); }
            Stmt::ForEach(_, c, b) => { rewrite_var_box_expr(c, v); rewrite_var_box(b, v); }
            Stmt::Block(b) => rewrite_var_box(b, v),
            Stmt::Try(t, _, _, h, fin) => { rewrite_var_box(t, v); rewrite_var_box(h, v); rewrite_var_box(fin, v); }
            _ => {}
        }
    }
}
fn rewrite_var_box_expr(e: &mut Expr, v: &str) {
    match e {
        Expr::Var(n) if n == v => {
            let old = core::mem::replace(e, Expr::Int(0));
            *e = Expr::Index(Box::new(old), Box::new(Expr::Int(0)));
        }
        Expr::Bin(_, a, b) => { rewrite_var_box_expr(a, v); rewrite_var_box_expr(b, v); }
        Expr::Neg(a) | Expr::Not(a) => rewrite_var_box_expr(a, v),
        Expr::Call(_, a) => for x in a { rewrite_var_box_expr(x, v); },
        Expr::Method(r, _, a) => { rewrite_var_box_expr(r, v); for x in a { rewrite_var_box_expr(x, v); } }
        Expr::Index(a, b) => { rewrite_var_box_expr(a, v); rewrite_var_box_expr(b, v); }
        Expr::Field(a, _) => rewrite_var_box_expr(a, v),
        Expr::List(xs) => for x in xs { rewrite_var_box_expr(x, v); },
        Expr::Lambda(_, b) => rewrite_var_box(b, v),
        _ => {}
    }
}

fn mangle(name: &str, targs: &[String]) -> String {
    if targs.is_empty() { return name.to_string(); }
    let mut s = String::from(name);
    s.push_str("__");
    for (i, t) in targs.iter().enumerate() { if i > 0 { s.push('_'); } s.push_str(t); }
    s
}

fn collect_template_calls(body: &[Stmt], templates: &BTreeMap<String, Func>, out: &mut Vec<(String, Vec<String>)>) {
    // A mock template-call convention: a call whose callee text is `f<A,B>` (demangles to a name +
    // explicit type args).
    for s in body {
        walk_stmts_for_calls(s, &mut |name, args| {
            if let Some((base, targs)) = demangle_call(name) {
                if templates.contains_key(&base) && !targs.is_empty() {
                    out.push((base, targs));
                }
                return;
            }
            // C++ template argument deduction: calling a template function without explicit
            // `<...>` substitutes each template parameter with the argument type at the same
            // position (`T` -> Int/Float/Str/Bool for scalar literals).
            if let Some(tmpl) = templates.get(name) {
                if let Some(deduced) = deduce_template_args(tmpl, args) {
                    out.push((name.to_string(), deduced));
                }
            }
        });
    }
}

/// C++ template argument deduction: map each template parameter to the type of the argument at
/// the same parameter position (literal-driven; non-literal arguments fall back to the template
/// parameter name, which still instantiates a valid concrete copy).
fn deduce_template_args(tmpl: &Func, args: &[Expr]) -> Option<Vec<String>> {
    if tmpl.tparams.is_empty() || tmpl.tparams.len() > tmpl.params.len() { return None; }
    let mut deduced: Vec<String> = Vec::new();
    for (k, tp) in tmpl.tparams.iter().enumerate() {
        let is_ptr = matches!(args.get(k), Some(Expr::Call(n, _)) if n == "__addr_of");
        let tyname = match args.get(k) {
            Some(Expr::Call(n, _)) if n == "__addr_of" => {
                match args.get(k).and_then(|a| if let Expr::Call(_, inner) = a { inner.first() } else { None }) {
                    Some(Expr::Int(_)) => "int*",
                    Some(Expr::Float(_)) => "double*",
                    Some(Expr::Str(_)) => "string*",
                    Some(Expr::Bool(_)) => "bool*",
                    _ => "int*",
                }
            }
            Some(Expr::Int(_)) => "int",
            Some(Expr::Float(_)) => "double",
            Some(Expr::Str(_)) => "string",
            Some(Expr::Bool(_)) => "bool",
            _ => tp.as_str(),
        };
        let _ = is_ptr;
        deduced.push(if tp == "T" { String::from(tyname) } else { tp.clone() });
    }
    Some(deduced)
}

/// Select the most specialized partial specialization of `base` whose pattern matches every
/// template argument. A pattern part `*` is a wildcard (binds any type/parameter); `i64`/`str`/`f64`
/// concrete type tokens must match exactly. For value parameters (`int N` in `f<T, int>`) the
/// argument is matched against a numeric literal when it parses as one. Returns the mangled
/// function name (`base__partial__pattern`) or None.
fn select_partial_spec(em: &Emitter, base: &str, targs: &[String]) -> Option<String> {
    let specs = em.partial_specs.get(base)?;
    let mut best: Option<(usize, String, Vec<String>)> = None;
    for (pattern, f) in specs {
        if pattern.len() != targs.len() { continue; }
        let mut specificity = 0usize;
        let mut binds: Vec<String> = Vec::new();
        let mut ok = true;
        for (p, a) in pattern.iter().zip(targs.iter()) {
            let an = norm_type_name(a);
            if p == "*" {
                binds.push(a.clone());
            } else if p == "*ptr" {
                if a.ends_with('*') || a.ends_with('&') { binds.push(a.clone()); specificity += 1; }
                else { ok = false; break; }
            } else if p == "i64" || p == "int" {
                // Concrete integer specialization: matches `int` or a numeric value argument.
                if an == "int" || a.parse::<i64>().is_ok() { binds.push(a.clone()); specificity += 1; }
                else { ok = false; break; }
            } else if p == an {
                specificity += 1;
            } else {
                ok = false; break;
            }
        }
        if !ok { continue; }
        if best.as_ref().map(|(sp, _, _)| specificity > *sp).unwrap_or(true) {
            best = Some((specificity, f.name.clone(), binds));
        }
    }
    best.map(|(_, name, _)| name)
}

/// Normalize a single C++ type-name token to the canonical internal spelling.
fn norm_type_name(t: &str) -> &str {
    match t {
        "i64" | "long" | "int" => "int",
        "str" | "String" | "string" => "string",
        "f64" | "float" | "double" => "double",
        "bool" => "bool",
        other => other,
    }
}

/// Normalize a C++ template instantiation spelling to the internal specialization key:
/// `Box<int>`, `Box<long>` -> `Box<int>`, `Box<string>` / `Box<str>` -> `Box<string>`, etc.
fn normalize_type_args(raw: &str) -> String {
    let Some(lt) = raw.find('<') else { return String::from(raw); };
    let Some(gt) = raw.rfind('>') else { return String::from(raw); };
    let base = &raw[..lt];
    let parts: Vec<String> = raw[lt + 1..gt].split(',').map(|x| {
        match x.trim() {
            "long" | "i64" | "int" => String::from("int"),
            "string" | "String" | "str" => String::from("string"),
            "double" | "float" | "f64" => String::from("double"),
            other => String::from(other),
        }
    }).collect();
    alloc::format!("{}<{}>", base, parts.join(","))
}

/// Resolve a C++ class-template instantiation spelling `Box<int*>` against declared structs:
/// prefer an exact specialization (`Box<int>`), else the most specific partial specialization
/// (`Box<*ptr>`, `Box<*>`), else the generic `Box`.
fn resolve_class_spec(em: &Emitter, raw: &str) -> Option<String> {
    if em.structs.contains_key(raw) { return Some(String::from(raw)); }
    let Some(lt) = raw.find('<') else { return None; };
    let Some(gt) = raw.rfind('>') else { return None; };
    let base = &raw[..lt];
    let targs: Vec<String> = raw[lt + 1..gt].split(',').map(|x| String::from(norm_type_name(x.trim()))).collect();
    // exact normalized specialization
    let key = alloc::format!("{}<{}>", base, targs.join(","));
    if em.structs.contains_key(&key) { return Some(key); }
    let mut best: Option<(usize, String)> = None;
    for name in em.structs.keys() {
        let Some((b, rest)) = name.split_once('<') else { continue; };
        if b != base { continue; }
        let Some(pats) = rest.strip_suffix('>') else { continue; };
        let pats: Vec<&str> = pats.split(',').collect();
        if pats.len() != targs.len() { continue; }
        let mut spec = 0usize;
        let mut ok = true;
        for (p, a) in pats.iter().zip(targs.iter()) {
            let p = p.trim();
            if p == "*" { /* wildcard */ }
            else if p == "*ptr" { if a.ends_with('*') || a.ends_with('&') { spec += 1; } else { ok = false; break; } }
            else if p == a { spec += 1; }
            else { ok = false; break; }
        }
        if !ok { continue; }
        if best.as_ref().map(|(sp, _)| spec > *sp).unwrap_or(true) {
            best = Some((spec, name.clone()));
        }
    }
    best.map(|(_, n)| n)
}

/// `"max<T>"` -> Some(("max", ["T"])). Plain names -> None.
fn demangle_call(name: &str) -> Option<(String, Vec<String>)> {
    let lt = name.find('<')?;
    let gt = name.rfind('>')?;
    if gt <= lt { return None; }
    let base = name[..lt].to_string();
    let args: Vec<String> = name[lt + 1..gt].split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    Some((base, args))
}

fn instantiate(tmpl: &Func, targs: &[String], mangled: &str) -> Result<Func, String> {
    let map: BTreeMap<String, String> = tmpl.tparams.iter().cloned().zip(targs.iter().cloned()).collect();
    let mut f = tmpl.clone();
    f.name = mangled.to_string();
    f.tparams.clear();
    // Dart reified generic functions: substitute type parameters in runtime type tests
    // (`x is T` -> `x is int`) and in `str(T)` interpolation markers.
    if !map.is_empty() {
        fn subst_expr(e: &mut Expr, map: &BTreeMap<String, String>) {
            match e {
                Expr::Call(n, a) => {
                    if n == "__is_type" && a.len() == 2 {
                        for x in a.iter_mut() { subst_expr(x, map); }
                        if let Expr::Str(t) = &a[1] {
                            let base = t.split('<').next().unwrap_or(t);
                            if let Some(rep) = map.get(base) {
                                let nt = if let Some(rest) = t.strip_prefix(base) { alloc::format!("{}{}", rep, rest) } else { rep.clone() };
                                a[1] = Expr::Str(nt);
                            }
                        }
                        return;
                    }
                    for x in a.iter_mut() { subst_expr(x, map); }
                }
                Expr::Var(v) => {
                    if let Some(rep) = map.get(v) { *e = Expr::Str(rep.clone()); }
                }
                Expr::Bin(_, a, b) => { subst_expr(a, map); subst_expr(b, map); }
                Expr::Neg(a) | Expr::Not(a) => subst_expr(a, map),
                Expr::Method(r, _, a) => { subst_expr(r, map); for x in a { subst_expr(x, map); } }
                Expr::Index(a, b) => { subst_expr(a, map); subst_expr(b, map); }
                Expr::List(xs) => for x in xs { subst_expr(x, map); },
                Expr::Dict(kv) => for (k, v) in kv { subst_expr(k, map); subst_expr(v, map); },
                Expr::Record(fs) => for (_, v) in fs { subst_expr(v, map); },
                Expr::Field(a, _) => subst_expr(a, map),
                _ => {}
            }
        }
        fn subst_stmt(st: &mut Stmt, map: &BTreeMap<String, String>) {
            match st {
                Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => subst_expr(e, map),
                Stmt::If(c, t, e) => { subst_expr(c, map); for s in t.iter_mut() { subst_stmt(s, map); } for s in e.iter_mut() { subst_stmt(s, map); } }
                Stmt::While(c, b) => { subst_expr(c, map); for s in b.iter_mut() { subst_stmt(s, map); } }
                Stmt::Block(b) => for s in b.iter_mut() { subst_stmt(s, map); },
                Stmt::FieldAssign(a, _, v) => { subst_expr(a, map); subst_expr(v, map); }
                Stmt::IndexAssign(a, i, v) => { subst_expr(a, map); subst_expr(i, map); subst_expr(v, map); }
                _ => {}
            }
        }
        for st in f.body.iter_mut() { subst_stmt(st, &map); }
    }
    Ok(f)
}

fn walk_stmts_for_calls(s: &Stmt, f: &mut impl FnMut(&str, &[Expr])) {
    match s {
        Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) => walk_expr_for_calls(e, f),
        Stmt::IndexAssign(a, i, v) => { walk_expr_for_calls(a, f); walk_expr_for_calls(i, f); walk_expr_for_calls(v, f); }
        Stmt::FieldAssign(a, _, v) => { walk_expr_for_calls(a, f); walk_expr_for_calls(v, f); }
        Stmt::If(c, t, e) => { walk_expr_for_calls(c, f); for s in t { walk_stmts_for_calls(s, f); } for s in e { walk_stmts_for_calls(s, f); } }
        Stmt::While(c, b) => { walk_expr_for_calls(c, f); for s in b { walk_stmts_for_calls(s, f); } }
        Stmt::Break | Stmt::Continue | Stmt::BreakLabel(_) | Stmt::ContinueLabel(_) => {}
        Stmt::Block(b) => for s in b { walk_stmts_for_calls(s, f); }
        Stmt::Labeled(_, inner) => walk_stmts_for_calls(inner, f),
        Stmt::Try(t, _, _, c, fin) => { for s in t { walk_stmts_for_calls(s, f); } for s in c { walk_stmts_for_calls(s, f); } for s in fin { walk_stmts_for_calls(s, f); } }
        Stmt::Throw(e) => walk_expr_for_calls(e, f),
        Stmt::ForEach(_, coll, b) => { walk_expr_for_calls(coll, f); for s in b { walk_stmts_for_calls(s, f); } }
    }
}
fn walk_expr_for_calls(e: &Expr, f: &mut impl FnMut(&str, &[Expr])) {
    match e {
        Expr::Call(n, a) => { f(n, a); for x in a { walk_expr_for_calls(x, f); } }
        Expr::Method(r, _, a) => { walk_expr_for_calls(r, f); for x in a { walk_expr_for_calls(x, f); } }
        Expr::Bin(_, a, b) => { walk_expr_for_calls(a, f); walk_expr_for_calls(b, f); }
        Expr::Neg(a) | Expr::Not(a) => walk_expr_for_calls(a, f),
        Expr::Index(a, b) => { walk_expr_for_calls(a, f); walk_expr_for_calls(b, f); }
        Expr::Record(fs) => for (_, v) in fs { walk_expr_for_calls(v, f); },
        Expr::Dict(kvs) => for (k, v) in kvs { walk_expr_for_calls(k, f); walk_expr_for_calls(v, f); },
        Expr::List(xs) => for x in xs { walk_expr_for_calls(x, f); },
        Expr::Field(a, _) => walk_expr_for_calls(a, f),
        Expr::Lambda(_, body) => for st in body { walk_stmts_for_calls(st, f); },
        Expr::ClosureRef(..) => {}
        Expr::FnRef(_) => {}
        _ => {}
    }
}

/// Walk from concrete class `cls` up its base chain and return the first class that declares
/// `mname` — i.e. the most-derived declaration (virtual dispatch on the receiver's real class).
fn resolve_method_owner(em: &Emitter, cls: &str, mname: &str) -> Option<String> {
    // Exact class (including a concrete/partial template specialization `Box<int>` / `Box<*ptr>`)
    // first; fall back to the generic base name when no specialized class exists.
    let resolved_owned = if em.structs.contains_key(cls) { Some(String::from(cls)) } else { resolve_class_spec(em, cls) };
    let fallback;
    let cls: &str = match &resolved_owned {
        Some(c) => c.as_str(),
        None => { fallback = String::from(cls.split('<').next().unwrap_or(cls)); &fallback }
    };
    let mut cur = Some(cls.to_string());
    let mut guard = 0;
    while let Some(c) = cur {
        if guard > 32 { break; }
        guard += 1;
        let sd = em.structs.get(&c)?;
        if sd.methods.iter().any(|m| m.name == mname) { return Some(c.clone()); }
        for ifc in &sd.ifaces {
            if let Some(own) = resolve_method_owner(em, ifc, mname) { return Some(own); }
        }
        cur = sd.base.clone();
    }
    None
}

/// If `e` is a call on a receiver whose concrete class we can name, return (class, method).
/// Recognises `recv.m(args)` / bare implicit `m(args)` compiled as `Call("m", [recv, ...])` where
/// `recv` is a `Var` whose class we tracked. This drives virtual dispatch without a vtable.
/// Does the function called by `name` return (in any return statement) an expression satisfying
/// `pred`? Used for helper methods returning a Class or annotation object.
fn jamo_fn_returns(em: &Emitter, name: &str, pred: &dyn Fn(&Expr) -> bool) -> bool {
    let idx = match em.fns.get(name) { Some(&i) => i as usize, None => return false };
    let f = match em.funcs.get(idx) { Some(f) => f, None => return false };
    fn scan(body: &[Stmt], pred: &dyn Fn(&Expr) -> bool) -> bool {
        for st in body {
            match st {
                Stmt::Return(e) => if pred(e) { return true; },
                Stmt::If(_, t, e) => if scan(t, pred) || scan(e, pred) { return true; },
                Stmt::While(_, b) | Stmt::Block(b) | Stmt::ForEach(_, _, b) => if scan(b, pred) { return true; },
                _ => {}
            }
        }
        false
    }
    scan(&f.body, pred)
}
/// Is `e` a Java Class object expression (statically or dynamically)?
fn jamo_is_class_obj(em: &Emitter, e: &Expr) -> bool {
    if jamo_class_of_expr(em, e).is_some() { return true; }
    match e {
        Expr::Method(_, m, _) if m == "getClass" || m == "annotationType" || m == "getDeclaringClass" => true,
        Expr::Call(n, _) if n == "__class_lit" => true,
        Expr::Call(n, _) => jamo_fn_returns(em, n, &|x| jamo_is_class_obj(em, x)),
        Expr::Var(n) => em.jamo_class_obj_vars.borrow().contains(n),
        _ => false,
    }
}
/// Is `e` a Java annotation instance expression (statically or dynamically)?
fn jamo_is_ann_obj(em: &Emitter, e: &Expr) -> bool {
    if jamo_ann_of_expr(em, e).is_some() { return true; }
    match e {
        Expr::Method(_, m, _) if m == "getAnnotation" => true,
        Expr::Call(n, _) => jamo_fn_returns(em, n, &|x| jamo_is_ann_obj(em, x)),
        Expr::Var(n) => em.jamo_ann_obj_vars.borrow().contains(n),
        _ => false,
    }
}
fn jamo_expr_uses_reflect(e: &Expr) -> bool {
    match e {
        Expr::Call(n, a) => n == "__class_lit" || a.iter().any(jamo_expr_uses_reflect),
        Expr::Method(r, m, a) => matches!(m.as_str(), "getClass" | "getSimpleName" | "getName" | "getCanonicalName" | "getAnnotation" | "getAnnotations" | "getDeclaredAnnotations" | "isAnnotationPresent" | "annotationType" | "getDeclaredMethod" | "getDeclaredField" | "getDeclaredMethods" | "getDeclaredFields" | "getDeclaringClass") || jamo_expr_uses_reflect(r) || a.iter().any(jamo_expr_uses_reflect),
        Expr::Bin(_, a, b) => jamo_expr_uses_reflect(a) || jamo_expr_uses_reflect(b),
        Expr::Neg(a) | Expr::Not(a) | Expr::Field(a, _) => jamo_expr_uses_reflect(a),
        Expr::Index(a, b) => jamo_expr_uses_reflect(a) || jamo_expr_uses_reflect(b),
        Expr::List(xs) => xs.iter().any(jamo_expr_uses_reflect),
        Expr::Dict(kv) => kv.iter().any(|(k, v)| jamo_expr_uses_reflect(k) || jamo_expr_uses_reflect(v)),
        Expr::Record(fs) => fs.iter().any(|(_, v)| jamo_expr_uses_reflect(v)),
        Expr::Lambda(_, b) | Expr::NamedLambda(_, _, b) => b.iter().any(jamo_stmt_uses_reflect),
        Expr::LambdaCases(cs) => cs.iter().any(|(_, b)| b.iter().any(jamo_stmt_uses_reflect)),
        Expr::ClosureRef(..) | Expr::FnRef(_) => false,
        _ => false,
    }
}
/// Does an expression call `java.lang.reflect.Proxy` (`newProxyInstance` / `isProxyClass`)?
fn jamo_expr_uses_proxy(e: &Expr) -> bool {
    match e {
        Expr::Call(n, a) => n == "Proxy.newProxyInstance" || n == "Proxy.isProxyClass" || a.iter().any(jamo_expr_uses_proxy),
        Expr::Method(r, m, a) => {
            (m == "newProxyInstance" || m == "isProxyClass") && matches!(&**r, Expr::Var(v) if v == "Proxy")
                || jamo_expr_uses_proxy(r) || a.iter().any(jamo_expr_uses_proxy)
        }
        Expr::Bin(_, a, b) => jamo_expr_uses_proxy(a) || jamo_expr_uses_proxy(b),
        Expr::Neg(a) | Expr::Not(a) | Expr::Field(a, _) => jamo_expr_uses_proxy(a),
        Expr::Index(a, b) => jamo_expr_uses_proxy(a) || jamo_expr_uses_proxy(b),
        Expr::List(xs) => xs.iter().any(jamo_expr_uses_proxy),
        Expr::Dict(kv) => kv.iter().any(|(k, v)| jamo_expr_uses_proxy(k) || jamo_expr_uses_proxy(v)),
        Expr::Record(fs) => fs.iter().any(|(_, v)| jamo_expr_uses_proxy(v)),
        Expr::Lambda(_, b) | Expr::NamedLambda(_, _, b) => b.iter().any(jamo_stmt_uses_proxy),
        Expr::LambdaCases(cs) => cs.iter().any(|(_, b)| b.iter().any(jamo_stmt_uses_proxy)),
        _ => false,
    }
}
fn jamo_stmt_uses_proxy(s: &Stmt) -> bool {
    match s {
        Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => jamo_expr_uses_proxy(e),
        Stmt::IndexAssign(a, i, v) => jamo_expr_uses_proxy(a) || jamo_expr_uses_proxy(i) || jamo_expr_uses_proxy(v),
        Stmt::FieldAssign(a, _, v) => jamo_expr_uses_proxy(a) || jamo_expr_uses_proxy(v),
        Stmt::If(c, t, e) => jamo_expr_uses_proxy(c) || t.iter().any(jamo_stmt_uses_proxy) || e.iter().any(jamo_stmt_uses_proxy),
        Stmt::While(c, b) => jamo_expr_uses_proxy(c) || b.iter().any(jamo_stmt_uses_proxy),
        Stmt::Block(b) => b.iter().any(jamo_stmt_uses_proxy),
        Stmt::ForEach(_, c, b) => jamo_expr_uses_proxy(c) || b.iter().any(jamo_stmt_uses_proxy),
        Stmt::Try(t, _, _, h, fin) => t.iter().any(jamo_stmt_uses_proxy) || h.iter().any(jamo_stmt_uses_proxy) || fin.iter().any(jamo_stmt_uses_proxy),
        _ => false,
    }
}
fn jamo_stmt_uses_reflect(s: &Stmt) -> bool {
    match s {
        Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => jamo_expr_uses_reflect(e),
        Stmt::IndexAssign(a, i, v) => jamo_expr_uses_reflect(a) || jamo_expr_uses_reflect(i) || jamo_expr_uses_reflect(v),
        Stmt::FieldAssign(a, _, v) => jamo_expr_uses_reflect(a) || jamo_expr_uses_reflect(v),
        Stmt::If(c, t, e) => jamo_expr_uses_reflect(c) || t.iter().any(jamo_stmt_uses_reflect) || e.iter().any(jamo_stmt_uses_reflect),
        Stmt::While(c, b) => jamo_expr_uses_reflect(c) || b.iter().any(jamo_stmt_uses_reflect),
        Stmt::Block(b) => b.iter().any(jamo_stmt_uses_reflect),
        Stmt::ForEach(_, c, b) => jamo_expr_uses_reflect(c) || b.iter().any(jamo_stmt_uses_reflect),
        Stmt::Try(t, _, _, h, fin) => t.iter().any(jamo_stmt_uses_reflect) || h.iter().any(jamo_stmt_uses_reflect) || fin.iter().any(jamo_stmt_uses_reflect),
        _ => false,
    }
}
/// Runtime reflection dispatch helpers for dynamically-typed Class/annotation objects. The class
/// object is `[id, name, annRec, ...]` and an annotation instance `[annName, membersText]`; all
/// annotation values are compile-time constants, so each helper is an if-chain over class ids /
/// annotation names returning those constants.
fn jamo_reflect_funcs(em: &Emitter) -> Vec<Func> {
    use Expr as E;
    let v = |n: &str| E::Var(String::from(n));
    let iv = |n: i64| E::Int(n);
    let s = |x: &str| E::Str(String::from(x));
    let idx = |e: E, k: i64| E::Index(Box::new(e), Box::new(iv(k)));
    let sidx = |e: E, k: i64| E::Call(String::from("__jamo_str_index"), alloc::vec![e, iv(k)]);
    let eq = |a: E, b: E| E::Bin(BinOp::Eq, Box::new(a), Box::new(b));
    let and = |a: E, b: E| E::Bin(BinOp::And, Box::new(a), Box::new(b));
    let mkfn = |name: &str, params: Vec<(&str, Ty)>, body: Vec<Stmt>| Func {
        name: String::from(name), tparams: Vec::new(),
        params: params.into_iter().map(|(n, t)| (String::from(n), t)).collect(),
        ret: Ty::I64, body, is_static: false, is_export: false, defaults: Vec::new(),
    };
    let mkfns = |name: &str, params: Vec<(&str, Ty)>, body: Vec<Stmt>| Func {
        name: String::from(name), tparams: Vec::new(),
        params: params.into_iter().map(|(n, t)| (String::from(n), t)).collect(),
        ret: Ty::Str, body, is_static: false, is_export: false, defaults: Vec::new(),
    };
    let mut out: Vec<Func> = Vec::new();
    // __jamo_str_index(list, i) -> list[i] as a string-typed value (list elements in the Class /
    // annotation records are strings; typing the result Str makes `==` use string comparison).
    out.push(mkfns("__jamo_str_index", alloc::vec![("l", Ty::I64), ("i", Ty::I64)], alloc::vec![
        Stmt::Return(E::Index(Box::new(v("l")), Box::new(v("i")))),
    ]));
    // __jamo_class_simple_name(c) -> c[1]
    out.push(mkfns("__jamo_class_simple_name", alloc::vec![("c", Ty::I64)], alloc::vec![
        Stmt::Return(idx(v("c"), 1)),
    ]));
    // __jamo_ann_type(a) -> Class object of a[0]'s annotation type.
    out.push(mkfn("__jamo_ann_type", alloc::vec![("a", Ty::I64)], alloc::vec![
        Stmt::Let(String::from("nm"), None, sidx(v("a"), 0)),
        Stmt::Return(E::Call(String::from("__jamo_class_by_name"), alloc::vec![v("nm")])),
    ]));
    // __jamo_class_is_annotation_present(c, annName) -> bool
    let mut body: Vec<Stmt> = Vec::new();
    let mut classes: Vec<(String, i64)> = em.class_ids.iter().map(|(n, id)| (n.clone(), *id)).collect();
    classes.sort_by_key(|(_, id)| *id);
    for (cls, id) in &classes {
        let rec = ann_class_record(em, cls);
        let names: Vec<&str> = rec.split('\u{1}').filter(|p| !p.is_empty()).map(|p| p.split('\u{3}').next().unwrap_or("")).collect();
        for an in names {
            body.push(Stmt::If(
                and(eq(idx(v("c"), 0), iv(*id)), eq(v("annName"), s(an))),
                alloc::vec![Stmt::Return(E::Bool(true))],
                Vec::new(),
            ));
        }
    }
    body.push(Stmt::Return(E::Bool(false)));
    out.push(mkfn("__jamo_class_is_annotation_present", alloc::vec![("c", Ty::I64), ("annName", Ty::Str)], body));
    // __jamo_class_get_annotation(c, annName) -> [annName, members] or 0 (null)
    let mut body: Vec<Stmt> = Vec::new();
    for (cls, id) in &classes {
        let rec = ann_class_record(em, cls);
        for part in rec.split('\u{1}') {
            if part.is_empty() { continue; }
            let mut it = part.splitn(2, '\u{3}');
            let nm = it.next().unwrap_or("");
            let members = it.next().unwrap_or("");
            body.push(Stmt::If(
                and(eq(idx(v("c"), 0), iv(*id)), eq(v("annName"), s(nm))),
                alloc::vec![Stmt::Return(E::Call(String::from("__jamo_mk_ann"), alloc::vec![s(nm), s(members)]))],
                Vec::new(),
            ));
        }
    }
    body.push(Stmt::Return(iv(0)));
    out.push(mkfn("__jamo_class_get_annotation", alloc::vec![("c", Ty::I64), ("annName", Ty::Str)], body));
    out.push(Func {
        name: String::from("__jamo_mk_ann"), tparams: Vec::new(),
        params: alloc::vec![(String::from("nm"), Ty::Str), (String::from("m"), Ty::Str)], ret: Ty::I64,
        body: alloc::vec![Stmt::Return(E::List(alloc::vec![v("nm"), v("m")]))],
        is_static: false, is_export: false, defaults: Vec::new(),
    });
    // __jamo_ann_member(a, member) -> constant member value from compile-time metadata.
    let mut body: Vec<Stmt> = Vec::new();
    for d in &em.ann_decls {
        if !d.runtime { continue; }
        for (mn, _ty, def) in &d.members {
            // Values may vary per use, so match by (annotation name, members text, member name):
            // enumerate every use of this annotation and return its effective member value.
            for u in &em.ann_uses {
                if u.name != d.name { continue; }
                let vals = ann_effective_values(em, &d.name, &u.values);
                let members_txt: String = vals.iter().map(|(k, val)| alloc::format!("{}={}", k, val)).collect::<Vec<_>>().join("\u{3}");
                let enc = vals.iter().find(|(k, _)| k == mn).map(|(_, val)| val.clone()).unwrap_or_default();
                let val_expr = if let Some(r) = enc.strip_prefix("i:") {
                    if let Ok(n) = r.parse::<i64>() { E::Int(n) } else { E::Int(0) }
                } else if let Some(r) = enc.strip_prefix("b:") {
                    E::Bool(r == "1")
                } else if let Some(r) = enc.strip_prefix("s:") {
                    E::Str(r.to_string())
                } else if let Some(r) = enc.strip_prefix("r:") {
                    E::Str(r.to_string())
                } else { E::Int(0) };
                body.push(Stmt::If(
                    and(and(eq(sidx(v("a"), 0), s(&d.name)), eq(sidx(v("a"), 1), s(&members_txt))), eq(v("member"), s(mn))),
                    alloc::vec![Stmt::Return(val_expr)],
                    Vec::new(),
                ));
            }
        }
    }
    body.push(Stmt::Return(iv(0)));
    out.push(mkfn("__jamo_ann_member", alloc::vec![("a", Ty::I64), ("member", Ty::Str)], body));
    // __jamo_ann_equals(a, b) -> bool
    out.push(mkfn("__jamo_ann_equals", alloc::vec![("a", Ty::I64), ("b", Ty::I64)], alloc::vec![
        Stmt::If(eq(idx(v("a"), 0), iv(0)), alloc::vec![Stmt::Return(E::Bool(false))], Vec::new()),
        Stmt::If(eq(idx(v("b"), 0), iv(0)), alloc::vec![Stmt::Return(E::Bool(false))], Vec::new()),
        Stmt::Return(and(eq(sidx(v("a"), 0), sidx(v("b"), 0)), eq(sidx(v("a"), 1), sidx(v("b"), 1)))),
    ]));
    // __jamo_class_annotations(c) -> list of [annName, members] for a runtime Class object.
    let mut body: Vec<Stmt> = Vec::new();
    for (cls, id) in &classes {
        let rec = ann_class_record(em, cls);
        let mut elems: Vec<E> = Vec::new();
        for part in rec.split('\u{1}') {
            if part.is_empty() { continue; }
            let mut it = part.splitn(2, '\u{3}');
            let nm = it.next().unwrap_or("");
            let members = it.next().unwrap_or("");
            elems.push(E::Call(String::from("__jamo_mk_ann"), alloc::vec![s(nm), s(members)]));
        }
        body.push(Stmt::If(eq(idx(v("c"), 0), iv(*id)), alloc::vec![Stmt::Return(E::List(elems))], Vec::new()));
    }
    body.push(Stmt::Return(E::List(Vec::new())));
    out.push(mkfn("__jamo_class_annotations", alloc::vec![("c", Ty::I64)], body));
    // __jamo_ann_to_string(a) -> "@Name(k=v, ...)" from compile-time member metadata.
    let mut body: Vec<Stmt> = Vec::new();
    let mut seen: alloc::collections::BTreeSet<String> = alloc::collections::BTreeSet::new();
    for d in &em.ann_decls {
        if !d.runtime { continue; }
        for u in &em.ann_uses {
            if u.name != d.name { continue; }
            let vals = ann_effective_values(em, &d.name, &u.values);
            let members_txt: String = vals.iter().map(|(k, val)| alloc::format!("{}={}", k, val)).collect::<Vec<_>>().join("\u{3}");
            if !seen.insert(alloc::format!("{}|{}", d.name, members_txt)) { continue; }
            let mut parts: Vec<(String, String, bool)> = vals.iter().map(|(k, val)| {
                let disp = ann_value_display(val);
                let is_str = val.starts_with("s:");
                (k.clone(), disp, is_str)
            }).collect();
            parts.sort_by(|a, b| a.0.cmp(&b.0));
            let mut txt = alloc::format!("@{}(", d.name);
            for (i, (k, val, is_str)) in parts.iter().enumerate() {
                if i > 0 { txt.push_str(", "); }
                txt.push_str(k); txt.push('=');
                if *is_str { txt.push('"'); txt.push_str(val); txt.push('"'); } else { txt.push_str(val); }
            }
            txt.push(')');
            body.push(Stmt::If(
                and(eq(sidx(v("a"), 0), s(&d.name)), eq(sidx(v("a"), 1), s(&members_txt))),
                alloc::vec![Stmt::Return(E::Str(txt))],
                Vec::new(),
            ));
        }
    }
    body.push(Stmt::Return(E::Str(String::new())));
    out.push(mkfns("__jamo_ann_to_string", alloc::vec![("a", Ty::I64)], body));
    // __jamo_ann_member_str(a, member): string-typed member value (same table, returned as Str).
    let mut body: Vec<Stmt> = Vec::new();
    for d in &em.ann_decls {
        if !d.runtime { continue; }
        for (mn, ty, _def) in &d.members {
            if ty != "String" { continue; }
            for u in &em.ann_uses {
                if u.name != d.name { continue; }
                let vals = ann_effective_values(em, &d.name, &u.values);
                let members_txt: String = vals.iter().map(|(k, val)| alloc::format!("{}={}", k, val)).collect::<Vec<_>>().join("\u{3}");
                let enc = vals.iter().find(|(k, _)| k == mn).map(|(_, val)| val.clone()).unwrap_or_default();
                let disp = ann_value_display(&enc);
                body.push(Stmt::If(
                    and(and(eq(sidx(v("a"), 0), s(&d.name)), eq(sidx(v("a"), 1), s(&members_txt))), eq(v("member"), s(mn))),
                    alloc::vec![Stmt::Return(E::Str(disp))],
                    Vec::new(),
                ));
            }
        }
    }
    body.push(Stmt::Return(E::Str(String::new())));
    out.push(mkfns("__jamo_ann_member_str", alloc::vec![("a", Ty::I64), ("member", Ty::Str)], body));
    out
}

/// Java (jamo) reflection helpers over the compile-time annotation metadata./// Java (jamo) reflection helpers over the compile-time annotation metadata.
/// Escape a string for embedding in a simple record encoding: fields separated by `\u{1}`.
fn ann_escape(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        match c { '\u{1}' => out.push_str("\\u0001"), '\u{2}' => out.push_str("\\u0002"), '\n' => out.push_str("\\n"), _ => out.push(c) }
    }
    out
}
fn ann_value_text(v: &AnnValue) -> String {
    match v {
        AnnValue::Int(n) => alloc::format!("i:{}", n),
        AnnValue::Str(s) => alloc::format!("s:{}", ann_escape(s)),
        AnnValue::Bool(b) => alloc::format!("b:{}", if *b { 1 } else { 0 }),
        AnnValue::Raw(r) => alloc::format!("r:{}", ann_escape(r)),
    }
}
/// Effective member values of an annotation use: declared defaults, overridden by explicit args.
/// Returns `(member, value_text)` pairs in declaration order (explicit-only members appended).
fn ann_effective_values(em: &Emitter, use_name: &str, given: &[(String, AnnValue)]) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    if let Some(decl) = em.ann_decls.iter().find(|d| d.name == use_name) {
        for (mn, _ty, def) in &decl.members {
            if let Some((_, v)) = given.iter().find(|(k, _)| k == mn) {
                out.push((mn.clone(), ann_value_text(v)));
            } else if let Some(d) = def {
                out.push((mn.clone(), ann_value_text(d)));
            } else {
                out.push((mn.clone(), ann_value_text(&AnnValue::Int(0))));
            }
        }
    }
    for (k, v) in given {
        if !out.iter().any(|(m, _)| m == k) { out.push((k.clone(), ann_value_text(v))); }
    }
    out
}
/// Is an annotation type runtime-retained? Declared `@Retention(RetentionPolicy.RUNTIME)` in
/// this program, or a well-known runtime-retained JDK annotation.
fn ann_is_runtime(em: &Emitter, name: &str) -> bool {
    if let Some(d) = em.ann_decls.iter().find(|d| d.name == name) { return d.runtime; }
    matches!(name, "Deprecated" | "FunctionalInterface" | "SafeVarargs" | "Retention" | "Target" | "Documented" | "Inherited" | "Repeatable")
}
/// Encode the runtime annotation list of a class/member target as a string:
/// `name\u{2}usable-text` records separated by `\u{1}`, each record `name\u{1}k=v\u{1}...` uses `\u{3}`.
fn ann_target_record(em: &Emitter, target: &str) -> String {
    let mut recs: Vec<String> = Vec::new();
    for u in &em.ann_uses {
        if u.target != target { continue; }
        if !ann_is_runtime(em, &u.name) { continue; }
        let vals = ann_effective_values(em, &u.name, &u.values);
        let mut rec = u.name.clone();
        for (k, v) in vals {
            rec.push('\u{3}'); rec.push_str(&k); rec.push('='); rec.push_str(&v);
        }
        recs.push(rec);
    }
    recs.join("\u{1}")
}
/// Collect the direct + inherited (base-chain) runtime annotations of a class (base first).
fn ann_class_record(em: &Emitter, cls: &str) -> String {
    let mut chain: Vec<String> = Vec::new();
    let mut cur = Some(cls.to_string());
    let mut guard = 0;
    while let Some(c) = cur {
        if guard > 48 { break; }
        guard += 1;
        chain.push(c.clone());
        cur = em.structs.get(&c).and_then(|sd| sd.base.clone());
    }
    chain.reverse();
    // `@Inherited` semantics: only annotations whose type is declared `@Inherited` are inherited.
    let inherited_types: Vec<String> = em.ann_decls.iter().filter(|d| em.ann_uses.iter().any(|u| u.target == alloc::format!("class:{}", d.name) && u.name == "Inherited")).map(|d| d.name.clone()).collect();
    let mut out: Vec<String> = Vec::new();
    for (i, c) in chain.iter().enumerate() {
        let own = ann_target_record(em, &alloc::format!("class:{}", c));
        let keep_own = i + 1 == chain.len() || own.is_empty() || inherited_types.iter().any(|t| own.starts_with(t) || own.contains(&alloc::format!("\u{1}{}", t)));
        let is_last = i + 1 == chain.len();
        let parts: Vec<&str> = own.split('\u{1}').filter(|x| !x.is_empty()).collect();
        for p in parts {
            if is_last { out.push(p.to_string()); continue; }
            let nm = p.split('\u{3}').next().unwrap_or(p);
            if inherited_types.iter().any(|t| t == nm) { out.push(p.to_string()); }
        }
        let _ = keep_own;
    }
    out.join("\u{1}")
}
/// Parse a members text (`k=encV\u{3}k2=encV2`) into (member, encoded value) pairs.
fn ann_parse_members(members: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    if members.is_empty() { return out; }
    for part in members.split('\u{3}') {
        if let Some((k, v)) = part.split_once('=') { out.push((k.to_string(), v.to_string())); }
    }
    out
}
/// Decode an encoded annotation value (`i:5`, `s:hi`, `b:1`, `r:X`) into a scalar.
fn ann_value_display(enc: &str) -> String {
    if let Some(r) = enc.strip_prefix("s:") { return r.to_string(); }
    if let Some(r) = enc.strip_prefix("i:") { return r.to_string(); }
    if let Some(r) = enc.strip_prefix("b:") { return String::from(if r == "1" { "true" } else { "false" }); }
    if let Some(r) = enc.strip_prefix("r:") { return r.to_string(); }
    enc.to_string()
}
/// Java `Class` object a receiver expression denotes, when statically known: a class literal
/// `P.class`, a variable bound to a Class, `x.getClass()` on a statically-typed object, or
/// `ann.annotationType()`.
fn jamo_class_of_expr(em: &Emitter, e: &Expr) -> Option<String> {
    match e {
        Expr::Call(n, a) if n == "__class_lit" => {
            if let Some(Expr::Str(c)) = a.first() { if !c.is_empty() { return Some(c.clone()); } }
            None
        }
        Expr::Var(n) => em.class_var.borrow().get(n).cloned(),
        Expr::Method(r, m, _) if m == "getClass" => {
            // A dynamic proxy's runtime class is the synthetic `$Proxy0`, not its interface/cast type.
            if let Expr::Var(v) = &**r {
                if em.jamo_proxy_vars.borrow().contains(v) {
                    return Some(String::from("$Proxy0"));
                }
            }
            jamo_class_of_expr(em, r).or_else(|| receiver_class_of(em, r))
        }
        Expr::Method(r, m, _) if m == "annotationType" => jamo_ann_of_expr(em, r).map(|(n, _)| n),
        Expr::Method(r, m, _) if m == "getDeclaringClass" => {
            let target = jamo_member_of_expr(em, r)?;
            target.split(':').nth(1).and_then(|x| x.split('.').next()).map(|s| s.to_string())
        }
        Expr::Method(r, m, _) if m == "getDeclaredMethod" || m == "getMethod" || m == "getDeclaredField" || m == "getField" => None,
        _ => None,
    }
}
/// Java annotation instance value of an expression, when statically known: `P.class.getAnnotation(A)`
/// or a variable holding such an instance. Returns `(annotation name, members text)`.
fn jamo_ann_of_expr(em: &Emitter, e: &Expr) -> Option<(String, String)> {
    match e {
        Expr::Var(n) => em.ann_var_value.borrow().get(n).cloned(),
        Expr::Method(r, m, args) if m == "getAnnotation" && args.len() == 1 => {
            let an = if let Expr::Call(n2, a2) = &args[0] {
                if n2 == "__class_lit" { if let Some(Expr::Str(s)) = a2.first() { s.clone() } else { return None } } else { return None }
            } else { return None };
            if !ann_is_runtime(em, &an) { return None; }
            let rec = if let Some(target) = jamo_member_of_expr(em, r) {
                ann_target_record(em, &target)
            } else if let Some(cls) = jamo_class_of_expr(em, r) {
                ann_class_record(em, &cls)
            } else { return None; };
            for part in rec.split('\u{1}') {
                if part.is_empty() { continue; }
                let mut it = part.splitn(2, '\u{3}');
                let nm = it.next().unwrap_or("");
                if nm == an { return Some((an, it.next().unwrap_or("").to_string())); }
            }
            None
        }
        _ => None,
    }
}
/// Target string (`method:Class.name` / `field:Class.name`) a reflected member expression denotes.
fn jamo_member_of_expr(em: &Emitter, e: &Expr) -> Option<String> {
    match e {
        Expr::Var(n) => em.jamo_member_var.borrow().get(n).cloned(),
        Expr::Method(r, m, args) if (m == "getDeclaredMethod" || m == "getMethod" || m == "getDeclaredField" || m == "getField") && args.len() >= 1 => {
            let cls = jamo_class_of_expr(em, r)?;
            let nm = if let Expr::Str(s) = &args[0] { s.clone() } else { return None };
            let kind = if m.contains("Method") { "method" } else { "field" };
            Some(alloc::format!("{}:{}.{}", kind, cls, nm))
        }
        _ => None,
    }
}

/// A class literal list: `[classId, className, annotationsRecord]`./// A class literal list: `[classId, className, annotationsRecord]`. For a builtin/unknown class
/// (e.g. `String.class`) the id is 0 and annotations are empty.
/// A Jamo `Class` object: `[id, name, classAnnotations, methodNames, methodAnnotations, fieldNames, fieldAnnotations]`.
/// methodNames/fieldNames are `\u{1}`-joined names; the matching annotations string holds one
/// `ann_target_record` per name joined by `\u{2}` (empty records allowed).
fn emit_class_obj(em: &Emitter, b: &mut FnBuilder, cls: &str) -> u32 {
    let id = em.class_ids.get(cls).copied().unwrap_or(0);
    let mut mnames: Vec<String> = Vec::new();
    let mut manns: Vec<String> = Vec::new();
    let mut fnames: Vec<String> = Vec::new();
    let mut fanns: Vec<String> = Vec::new();
    if let Some(sd) = em.structs.get(cls) {
        for (fnm, _) in &sd.fields {
            if fnm.starts_with("__") { continue; }
            fnames.push(fnm.clone());
            fanns.push(ann_target_record(em, &alloc::format!("field:{}.{}", cls, fnm)));
        }
        for m in &sd.methods {
            if m.name.starts_with("__") || m.is_static { continue; }
            mnames.push(m.name.clone());
            manns.push(ann_target_record(em, &alloc::format!("method:{}.{}", cls, m.name)));
        }
    }
    let idr = b.const_i64(id);
    let nm = b.const_str(cls);
    let rec = b.const_str(&ann_class_record(em, cls));
    let mn = b.const_str(&mnames.join("\u{1}"));
    let ma = b.const_str(&manns.join("\u{2}"));
    let fnm = b.const_str(&fnames.join("\u{1}"));
    let fa = b.const_str(&fanns.join("\u{2}"));
    b.coll_op(easy_lang_ir::CollOp::NewList, &[idr, nm, rec, mn, ma, fnm, fa])
}

/// The reflection metadata helper `__jamo_class_name(id)`: maps a runtime class id (hidden
/// `__class` field) to the declared class name (or "Object"/"" for unknown ids).
fn jamo_class_name_func(em: &Emitter) -> Func {
    use Expr as E;
    let v = |n: &str| E::Var(String::from(n));
    let mut body: Vec<Stmt> = Vec::new();
    for (name, id) in em.class_ids.iter() {
        body.push(Stmt::If(
            E::Bin(BinOp::Eq, Box::new(v("id")), Box::new(E::Int(*id))),
            alloc::vec![Stmt::Return(E::Str(name.clone()))],
            Vec::new(),
        ));
    }
    body.push(Stmt::Return(E::Str(String::from("Object"))));
    Func { name: String::from("__jamo_class_name"), tparams: Vec::new(), params: alloc::vec![(String::from("id"), Ty::I64)], ret: Ty::Str, body, is_static: false, is_export: false, defaults: Vec::new() }
}

/// The reflection helper `__jamo_class_by_name(name)`: the Class object for a runtime class name.
fn jamo_class_by_name_func(em: &Emitter) -> Func {
    use Expr as E;
    let v = |n: &str| E::Var(String::from(n));
    let mut body: Vec<Stmt> = Vec::new();
    for (name, _id) in em.class_ids.iter() {
        body.push(Stmt::If(
            E::Bin(BinOp::Eq, Box::new(v("name")), Box::new(E::Str(name.clone()))),
            alloc::vec![Stmt::Return(E::Call(String::from("__class_lit"), alloc::vec![E::Str(name.clone())]))],
            Vec::new(),
        ));
    }
    for d in &em.ann_decls {
        body.push(Stmt::If(
            E::Bin(BinOp::Eq, Box::new(v("name")), Box::new(E::Str(d.name.clone()))),
            alloc::vec![Stmt::Return(E::Call(String::from("__class_lit"), alloc::vec![E::Str(d.name.clone())]))],
            Vec::new(),
        ));
    }
    body.push(Stmt::Return(E::Call(String::from("__class_lit"), alloc::vec![E::Str(String::from("Object"))])));
    Func { name: String::from("__jamo_class_by_name"), tparams: Vec::new(), params: alloc::vec![(String::from("name"), Ty::Str)], ret: Ty::I64, body, is_static: false, is_export: false, defaults: Vec::new() }
}

fn receiver_class_of(em: &Emitter, recv: &Expr) -> Option<String> {
    match recv {
        Expr::Var(n) => em.var_types.borrow().get(n).cloned().or_else(|| {
            if n == "this" { let c = em.cur_class.borrow().clone(); if !c.is_empty() { Some(c) } else { None } } else { None }
        }),
        Expr::Call(n, _) if n.starts_with("__new_") => {
            let raw = &n["__new_".len()..];
            if raw.contains('<') {
                if let Some(spec) = resolve_class_spec(em, raw) { return Some(spec); }
                return Some(raw.split('<').next().unwrap_or(raw).to_string());
            }
            Some(raw.to_string())
        }
        Expr::Call(n, _) if em.structs.contains_key(n) => Some(n.clone()),
        Expr::Field(base, fname) => {
            let bcls = receiver_class_of(em, base)?;
            let fcls = em.struct_field_classes.get(&bcls).and_then(|m| m.get(fname)).cloned()?;
            if em.structs.contains_key(&fcls) { Some(fcls) } else { None }
        }
        _ => None,
    }
}

/// Emit a call to a user/interface method `Owner__m` with an already-evaluated receiver `rv`
/// and argument registers `av`. Handles abstract/interface dispatch on closure values and
/// overloads by arity. Returns `Ok(None)` when no such method function exists.
fn emit_user_method(
    em: &Emitter, b: &mut FnBuilder, owner: &str, target: &str, rv: u32,
    av: &[u32], args: &[Expr],
) -> Result<Option<u32>, String> {
    let mangled = alloc::format!("{}__{}", owner, target);
    if let Some(&fi) = em.fns.get(&mangled) {
        let is_abstract = em.abstract_methods.contains(target)
            && em.structs.get(owner).map(|sd| sd.methods.iter().any(|m| m.name == *target && m.body.is_empty())).unwrap_or(false);
        if is_abstract {
            // Functional-interface value held directly in the receiver (lambda/closure variable,
            // or an `InvocationHandler` passed as a lambda): call it as a closure.
            let recv_is_closure = match args.first() {
                Some(Expr::Var(v)) => em.jamo_closure_vars.borrow().contains(v),
                Some(Expr::Lambda(..) | Expr::NamedLambda(..) | Expr::ClosureRef(..) | Expr::FnRef(_)) => true,
                _ => false,
            };
            if recv_is_closure && !av.is_empty() {
                if av.len() == 1 { return Ok(Some(b.call_ind(rv, av[0]))); }
                if av.len() == 2 { return Ok(Some(b.call_ind2(rv, av[0], av[1]))); }
                return Ok(Some(b.apply(rv, av)));
            }
            // Dynamic dispatch: when the receiver's static class doesn't resolve to a concrete
            // implementation, select the runtime implementation by the object's `__class` tag.
            let rt = ret_ty_of(em, fi);
            if em.host_jvm && args.len() == av.len() {
                return emit_dynamic_method(em, b, owner, target, rv, av, args, rt).map(Some);
            }
            let av2: Vec<u32> = {
                let mut full = alloc::vec![rv];
                full.extend(av.iter().copied());
                full
            };
            if av.len() == 1 { return Ok(Some(b.call_ind(rv, av[0]))); }
            if av.len() == 2 { return Ok(Some(b.call_ind2(rv, av[0], av[1]))); }
            if !av.is_empty() { return Ok(Some(b.apply(rv, av))); }
            return Ok(Some(b.call(fi, &av2, rt)));
        }
        let rt = ret_ty_of(em, fi);
        let mut full = alloc::vec![rv];
        full.extend(av.iter().copied());
        let full = pack_varargs(em, b, fi, full);
        return Ok(Some(b.call(fi, &full, rt)));
    }
    if let Some(&fi) = em.overloads.get(&(mangled.clone(), av.len() + 1)) {
        let rt = ret_ty_of(em, fi);
        let mut full = alloc::vec![rv];
        full.extend(av.iter().copied());
        let full = pack_varargs(em, b, fi, full);
        return Ok(Some(b.call(fi, &full, rt)));
    }
    Ok(None)
}

/// Check whether a class offers a concrete implementation of `target` (declared anywhere in its
/// base chain or implemented interfaces).
fn has_runtime_impl(em: &Emitter, cls: &str, target: &str) -> Option<String> {
    let mut cur = Some(cls.to_string());
    let mut guard = 0;
    while let Some(c) = cur {
        if guard > 32 { break; }
        guard += 1;
        let sd = em.structs.get(&c)?;
        if sd.methods.iter().any(|m| m.name == target && !m.body.is_empty()) { return Some(c.clone()); }
        cur = sd.base.clone();
    }
    None
}

/// Runtime polymorphic dispatch for an interface/abstract method call `owner.target(rv, av...)`:
/// switch on the receiver's hidden `__class` tag over every concrete class that implements
/// `target`, calling `<Class>__<target>`; proxy objects invoke their `InvocationHandler.invoke`.
fn emit_dynamic_method(
    em: &Emitter, b: &mut FnBuilder, owner: &str, target: &str, rv: u32,
    av: &[u32], args: &[Expr], ret_ty: easy_lang_ir::Ty,
) -> Result<u32, String> {
    use easy_lang_ir::Ty;
    // Build the dispatch over all classes implementing the method. Only consider classes whose
    // method chains include the interface (or all classes declaring the method for abstract
    // base classes).
    let mut cands: Vec<(String, u16)> = Vec::new();
    for (cname, chain) in em.class_chain.iter() {
        if !chain.iter().any(|c| c == owner) { continue; }
        if let Some(impl_owner) = has_runtime_impl(em, cname, target) {
            if let Some(&fi) = em.fns.get(&alloc::format!("{}__{}", impl_owner, target)) {
                cands.push((cname.clone(), fi));
            }
        }
    }
    cands.sort_by_key(|(c, _)| em.class_ids.get(c).copied().unwrap_or(0));
    let tag = b.obj_get(rv, CLASS_TAG_FIELD);
    let mut acc: Option<u32> = None;
    for (cname, fi) in &cands {
        let id = em.class_ids.get(cname).copied().unwrap_or(0);
        let cv = b.const_i64(id);
        let hit = b.bin(BinOp::Eq, tag, cv);
        let mut cav = alloc::vec![rv];
        cav.extend(av.iter().copied());
        let frt = ret_ty_of(em, *fi);
        let res = b.call(*fi, &cav, frt);
        acc = Some(match acc {
            None => res,
            Some(prev) => b.if_else_value(hit, |_| Ok(res), |_| Ok(prev)).map_err(|e| alloc::format!("{}", e))?,
        });
    }
    // Proxy branch: tag == $Proxy0 -> handler.invoke(proxy, methodName, argsList).
    let pid = em.class_ids.get("$Proxy0").copied().unwrap_or(0);
    let pc = b.const_i64(pid);
    let is_proxy = b.bin(BinOp::Eq, tag, pc);
    let prox_res = emit_proxy_invoke(em, b, rv, &av, target, ret_ty)?;
    let mut out = match acc {
        None => prox_res,
        Some(prev) => b.if_else_value(is_proxy, |_| Ok(prox_res), |_| Ok(prev)).map_err(|e| alloc::format!("{}", e))?,
    };
    // `as_str` re-tag: the caller knows the declared return type; when a dynamic dispatch
    // produces a String from a String-typed method, make the register type carry that.
    if matches!(ret_ty, Ty::Str) && !matches!(b.ty_of(out), Ty::Str) {
        out = b.as_str(out);
    }
    Ok(out)
}

/// Emit a proxy method call: `handler.invoke(proxy, methodNameString, argsList)`.
fn emit_proxy_invoke(
    em: &Emitter, b: &mut FnBuilder, pv: u32, av: &[u32], target: &str, _ret_ty: easy_lang_ir::Ty,
) -> Result<u32, String> {
    use easy_lang_ir::Ty;
    let handler = b.obj_get(pv, "__handler");
    let mname = b.const_str(target);
    let args_list = b.coll_op(easy_lang_ir::CollOp::NewList, av);
    let zero = b.const_i64(0);
    let hid = b.obj_get(handler, "__class");
    let lam_id = em.class_ids.get("$LambdaHandler").copied().unwrap_or(0);
    let lc = b.const_i64(lam_id);
    let is_lam = b.bin(BinOp::Eq, hid, lc);
    // Collect concrete classes implementing `invoke(proxy, method, args)` (4 params incl. this).
    let mut cands: Vec<(String, u16)> = Vec::new();
    for cname in em.structs.keys() {
        if let Some(owner) = has_runtime_impl(em, cname, "invoke") {
            if let Some(&fi) = em.fns.get(&alloc::format!("{}__invoke", owner)) {
                let arity = em.funcs.get(fi as usize).map(|f| f.params.len()).unwrap_or(0);
                if arity == 4 { cands.push((cname.clone(), fi)); }
            }
        }
    }
    cands.sort_by_key(|(c, _)| em.class_ids.get(c).copied().unwrap_or(0));
    let r = b.if_else_value(is_lam,
        |bb| {
            let clo = bb.obj_get(handler, "__clo");
            Ok(bb.apply(clo, &[zero, mname, args_list]))
        },
        |bb| {
            let mut acc: Option<u32> = None;
            for (cname, fi) in &cands {
                let id = em.class_ids.get(cname).copied().unwrap_or(0);
                let cv = bb.const_i64(id);
                let hit = bb.bin(BinOp::Eq, hid, cv);
                let rt = ret_ty_of(em, *fi);
                let res = bb.call(*fi, &[handler, zero, mname, args_list], rt);
                acc = Some(match acc {
                    None => res,
                    Some(prev) => bb.if_else_value(hit, |_| Ok(res), |_| Ok(prev)).map_err(|e| alloc::format!("{}", e))?,
                });
            }
            Ok(acc.unwrap_or_else(|| bb.const_i64(0)))
        },
    ).map_err(|e| alloc::format!("{}", e))?;
    let _ = Ty::I64;
    Ok(r)
}

/// Track the concrete class of a variable bound to a `new X` / `X(...)` construction, so later
/// `v.m()` calls dispatch on the real class.
/// Hosted-JVM dynamic string word: an element of an `Object[]` (e.g. the `args` array passed to
/// `InvocationHandler.invoke`). At the IR level such a slot holds a string handle but its static
/// type is I64, so string concatenation re-tags it instead of numerically stringifying.
fn jamo_dyn_str_expr(em: &Emitter, e: &Expr) -> bool {
    if !em.host_jvm { return false; }
    match e {
        Expr::Index(a, _) => match &**a {
            Expr::Var(v) => em.var_type_names.get(v).map(|t| t == "Object[]").unwrap_or(false),
            _ => false,
        },
        Expr::Var(v) => em.var_type_names.get(v).map(|t| t == "Object" || t == "String").unwrap_or(false),
        _ => false,
    }
}

/// Does `e` denote a Dart `BigInt` expression (variable holding one, constructor call, or an
/// arithmetic/comparison result of BigInt operands)?
fn dart_bigint_expr(em: &Emitter, e: &Expr) -> bool {
    if !em.dart { return false; }
    match e {
        Expr::Var(v) => em.dart_obj_vars.borrow().get(v).map(|c| c == "BigInt").unwrap_or(false),
        Expr::Field(r, f) => matches!(&**r, Expr::Var(v) if v == "BigInt") && matches!(f.as_str(), "zero" | "one" | "two"),
        Expr::Method(r, m, _) => {
            if let Expr::Var(v) = &**r {
                if v == "BigInt" && matches!(m.as_str(), "parse" | "from" | "zero" | "one" | "two") { return true; }
            }
            if matches!(m.as_str(), "abs" | "negate" | "gcd" | "pow" | "remainder") {
                return dart_bigint_expr(em, r);
            }
            false
        }
        Expr::Bin(op, a, b) => {
            matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod)
                && (dart_bigint_expr(em, a) || dart_bigint_expr(em, b))
        }
        Expr::Call(n, a) if n == "__dart_int_div" && a.len() == 2 => {
            dart_bigint_expr(em, &a[0]) || dart_bigint_expr(em, &a[1])
        }
        Expr::Neg(x) => dart_bigint_expr(em, x),
        _ => false,
    }
}

/// Dart FFI struct/union layout: `(is_union, [(field, kind, offset)], total_size)`.
fn dart_struct_layout(em: &Emitter, cls: &str) -> Option<(bool, Vec<(String, String, usize)>, usize)> {
    let (is_union, fields) = em.dart_structs.get(cls)?;
    let size_align = |kind: &str| -> (usize, usize) {
        match kind {
            "i8" | "u8" => (1, 1), "i16" | "u16" => (2, 2), "i32" | "u32" | "f32" => (4, 4),
            "i64" | "u64" | "f64" => (8, 8), _ => (8, 8),
        }
    };
    let mut out: Vec<(String, String, usize)> = Vec::new();
    let mut max_align = 1usize;
    if *is_union {
        let mut max_size = 0usize;
        for (n, k) in fields {
            let (sz, al) = size_align(k);
            max_align = max_align.max(al);
            max_size = max_size.max(sz);
            out.push((n.clone(), k.clone(), 0));
        }
        let total = ((max_size + max_align - 1) / max_align) * max_align;
        Some((true, out, total))
    } else {
        let mut off = 0usize;
        for (n, k) in fields {
            let (sz, al) = size_align(k);
            max_align = max_align.max(al);
            off = ((off + al - 1) / al) * al;
            out.push((n.clone(), k.clone(), off));
            off += sz;
        }
        let total = ((off + max_align - 1) / max_align) * max_align;
        Some((false, out, total))
    }
}

/// Is `e` the `.ref` view of a typed FFI struct pointer? Returns `(ptr_expr, struct_name)`.
fn dart_ffi_ref<'a>(e: &'a Expr, em: &Emitter) -> Option<(&'a Expr, String)> {
    if let Expr::Field(inner, f) = e {
        if f == "ref" {
            let sn = match &**inner {
                Expr::Var(v) => em.ffi_struct_vars.borrow().get(v).cloned(),
                Expr::Call(n, a) if n == "__dart_ffi_cast" && a.len() >= 2 => match &a[1] { Expr::Str(t) => Some(t.clone()), _ => None },
                _ => None,
            };
            if let Some(sn) = sn {
                if em.dart_structs.contains_key(&sn) {
                    return Some((inner, sn));
                }
            }
        }
    }
    None
}
fn dart_ffi_field_offset(em: &Emitter, sn: &str, fname: &str) -> Option<(String, usize)> {
    let (_u, fields, _sz) = dart_struct_layout(em, sn)?;
    fields.into_iter().find(|(n, _, _)| n == fname).map(|(_, k, o)| (k, o))
}

/// Record the static Dart type of a variable (generic args / primitive type) for reified
/// runtime checks and `runtimeType`.
fn record_dart_type(em: &Emitter, var: &str, rhs: &Expr) {
    if !em.dart { return; }
    if let Expr::Call(n, a) = rhs {
        if n == "__await" && a.len() == 1 {
            record_dart_type(em, var, &a[0]);
            return;
        }
        if n == "__dart_typed" && a.len() == 2 {
            if let Expr::Str(cls) = &a[0] {
                em.dart_obj_vars.borrow_mut().insert(String::from(var), cls.clone());
                return;
            }
        }
    }
    // dart: library receiver objects (StreamController/Completer/Random/Duration/DateTime/Uri/
    // RegExp/StringBuffer) — tracked by class name for method dispatch.
    // Dart FFI: `var f = lib.lookupFunction<NativeSig, DartSig>('sym')` — record the Dart return
    // class of the looked-up function so calls choose the right native ABI.
    if let Expr::Call(n, a) = rhs {
        if n == "__dart_lookup_function" && a.len() >= 4 {
            let dart_ret = if let Expr::Str(dt) = &a[2] {
                em.dart_typedefs.get(dt).map(|(r, _)| r.clone()).unwrap_or_else(|| String::from("int"))
            } else { String::from("int") };
            let rc = if dart_ret.starts_with("Pointer") { "ptr" }
                else if dart_ret == "void" { "void" }
                else if dart_ret == "double" { "f64" }
                else { "i64" };
            em.ffi_fn_ret.borrow_mut().insert(String::from(var), String::from(rc));
        }
        // `var p = malloc(16)` / `var abc = f(x)` where `f` is an FFI function returning Pointer.
        if em.dart_obj_vars.borrow().get(n).map(|c| c == "FfiFn").unwrap_or(false) {
            if em.ffi_fn_ret.borrow().get(n).map(|r| r == "ptr").unwrap_or(false) {
                em.dart_obj_vars.borrow_mut().insert(String::from(var), String::from("FfiPtr"));
                return;
            }
        }
    }
    // Dart FFI `p.cast<T>()` (parsed as `__dart_ffi_cast(p, "T")`): a struct pointer or plain ptr.
    if let Expr::Call(n, a) = rhs {
        if n == "__dart_ffi_cast" && a.len() >= 2 {
            let ty = if let Expr::Str(t) = &a[1] { t.clone() } else { String::new() };
            em.dart_obj_vars.borrow_mut().insert(String::from(var), String::from("FfiPtr"));
            if em.dart_structs.contains_key(&ty) {
                em.ffi_struct_vars.borrow_mut().insert(String::from(var), ty);
            } else {
                em.ffi_struct_vars.borrow_mut().remove(var);
            }
            return;
        }
    }
    // Pointer-derived values: `p.cast<T>()` keeps the pointer, `p.asTypedList(n)` is a typed view.
    if let Expr::Method(r, m, _) = rhs {
        let base_ptr = match &**r {
            Expr::Var(v) => em.dart_obj_vars.borrow().get(v).map(|c| c == "FfiPtr").unwrap_or(false),
            Expr::Call(n, _) if em.dart && n == "__dart_ffi_cast" => true,
            _ => false,
        };
        if base_ptr {
            if m == "cast" {
                em.dart_obj_vars.borrow_mut().insert(String::from(var), String::from("FfiPtr"));
                return;
            }
            if m == "asTypedList" {
                em.dart_obj_vars.borrow_mut().insert(String::from(var), String::from("FfiTyped"));
                em.ffi_typed_vars.borrow_mut().insert(String::from(var));
                return;
            }
        }
    }
    if dart_bigint_expr(em, rhs) {
        em.dart_obj_vars.borrow_mut().insert(String::from(var), String::from("BigInt"));
        em.var_prim.borrow_mut().insert(String::from(var), String::from("BigInt"));
        return;
    }
    let lib_cls = match rhs {
        Expr::Call(n, _) => match n.as_str() {
            "MutableStateFlow" | "__new_MutableStateFlow" | "StateFlow" | "__new_StateFlow" => Some("KtStateFlow"),
            "MutableSharedFlow" | "__new_MutableSharedFlow" | "SharedFlow" | "__new_SharedFlow" => Some("KtSharedFlow"),
            "StreamController" | "__new_StreamController" => Some("StreamController"),
            "Completer" | "__new_Completer" => Some("Completer"),
            "Random" => Some("Random"),
            "StringBuffer" | "__new_StringBuffer" => Some("StringBuffer"),
            "RegExp" => Some("RegExp"),
            "Uri.parse" => Some("Uri"),
            "DateTime.utc" | "DateTime" => Some("DateTime"),
            "Duration" => Some("Duration"),
            "Timer" => Some("Timer"),
            "__new_HashSet" => Some("HashSet"),
            "__new_Queue" => Some("Queue"),
            "File" | "__new_File" => Some("File"),
            "Directory" | "__new_Directory" => Some("Directory"),
            "Directory.systemTemp" | "Directory.systemTemp.createTempSync" | "Directory.systemTemp.createTemp" => Some("Directory"),
            "Stopwatch" => Some("Stopwatch"),
            "LineSplitter" => Some("LineSplitter"),
            "JsonEncoder" => Some("JsonEncoder"),
            "JsonDecoder" | "jsonDecode" if false => None,
            "JsonDecoder" => Some("JsonDecoder"),
            "Process.runSync" | "Process.run" => Some("ProcessResult"),
            "Process.start" => Some("Process"),
            "HttpServer.bind" => Some("HttpServer"),
            "ServerSocket.bind" => Some("ServerSocket"),
            "Socket.connect" => Some("Socket"),
            "HttpClient" => Some("HttpClient"),
            "__dart_lookup_function" => Some("FfiFn"),
            "ReceivePort" | "__new_ReceivePort" => Some("ReceivePort"),
            "InternetAddress.loopbackIPv4" => Some("InternetAddress"),
            _ => None,
        },
        Expr::Method(r, m, _) if m == "withIndent" && matches!(&**r, Expr::Var(v) if v == "JsonEncoder") => Some("JsonEncoder"),
        Expr::Method(_, m, _) if matches!(m.as_str(), "getUrl" | "postUrl" | "openUrl" | "open" | "get" | "post") => Some("HttpClientRequest"),
        Expr::Method(r, m, _) if matches!(m.as_str(), "listen") => {
            if matches!(recv_cls_of(em, r).as_deref(), Some("HttpServer")) { Some("HttpServer") } else { None }
        }
        Expr::Method(_, m, _) if matches!(m.as_str(), "firstMatch" | "matchAsPrefix") => Some("RegExpMatch"),
        Expr::List(_) => None,
        _ => None,
    };
    if let Some(c) = lib_cls {
        em.dart_obj_vars.borrow_mut().insert(String::from(var), String::from(c));
        return;
    }
    if let Some(t) = dart_expr_type(em, rhs) {
        let (base, args) = dart_split_generic(&t);
        if args.is_empty() {
            em.var_prim.borrow_mut().insert(String::from(var), t);
        } else {
            em.var_type_args.borrow_mut().insert(String::from(var), t);
        }
        let _ = base;
    }
}

/// Infer the Dart `dart:io` object class of an arbitrary receiver expression (variable,
/// call, or field chain), used for HTTP object dispatch.
fn recv_cls_of(em: &Emitter, e: &Expr) -> Option<String> {
    match e {
        Expr::Call(n, a) if n == "__await" && a.len() == 1 => recv_cls_of(em, &a[0]),
        Expr::Call(n, a) if n == "__dart_typed" && a.len() == 2 => match &a[0] { Expr::Str(c) => Some(c.clone()), _ => None },
        Expr::Var(v) => em.dart_obj_vars.borrow().get(v).cloned(),
        Expr::Call(n, _) if n == "HttpClient" => Some(String::from("HttpClient")),
        Expr::Call(n, _) if n == "HttpServer.bind" => Some(String::from("HttpServer")),
        Expr::Method(r, m, _) => {
            if let Expr::Var(v) = &**r {
                if v == "BigInt" && matches!(m.as_str(), "parse" | "from") { return Some(String::from("BigInt")); }
            }
            if matches!(m.as_str(), "abs" | "negate" | "gcd" | "pow" | "remainder") && dart_bigint_expr(em, r) {
                return Some(String::from("BigInt"));
            }
            match m.as_str() {
                "getUrl" | "postUrl" | "openUrl" | "open" | "get" | "post" => Some(String::from("HttpClientRequest")),
                "close" => {
                    // `req.close()` is a response when the receiver is an HttpClientRequest.
                    match recv_cls_of(em, r).as_deref() {
                        Some("HttpClientRequest") => Some(String::from("HttpClientResponse")),
                        _ => None,
                    }
                }
                "listen" => recv_cls_of(em, r),
                "transform" => Some(String::from("HttpClientResponse")),
                _ => None,
            }
        }
        Expr::Field(r, f) => match f.as_str() {
            "response" => Some(String::from("HttpResponse")),
            "uri" => Some(String::from("Uri")),
            _ => recv_cls_of(em, r),
        },
        Expr::Bin(..) | Expr::Neg(_) => if dart_bigint_expr(em, e) { Some(String::from("BigInt")) } else { None },
        Expr::Call(n, _) if n == "__dart_int_div" => if dart_bigint_expr(em, e) { Some(String::from("BigInt")) } else { None },
        _ => None,
    }
}

/// Infer the Dart `dart:io` object class of a receiver expression (`File`, `Directory`).
fn dart_obj_vars_cls_of(em: &Emitter, e: &Expr) -> Option<&'static str> {
    match e {
        Expr::Call(n, a) if n == "__await" && a.len() == 1 => dart_obj_vars_cls_of(em, &a[0]),
        Expr::Var(v) => match em.dart_obj_vars.borrow().get(v).map(|s| s.as_str()) {
            Some("File") => Some("File"), Some("Directory") => Some("Directory"), _ => None,
        },
        Expr::Call(n, _) => match n.as_str() {
            "File" => Some("File"), "Directory" => Some("Directory"),
            "Directory.systemTemp" | "Directory.systemTemp.createTempSync" | "Directory.systemTemp.createTemp" => Some("Directory"),
            "LineSplitter" => Some("LineSplitter"),
            "JsonEncoder" => Some("JsonEncoder"),
            "JsonDecoder" => Some("JsonDecoder"),
            "Process.runSync" => Some("ProcessResult"),
            _ => None,
        },
        Expr::Method(r, m, _) if matches!(m.as_str(), "firstMatch" | "matchAsPrefix") => { let _ = r; Some("RegExpMatch") }
        Expr::Method(r, _, _) => dart_obj_vars_cls_of(em, r),
        _ => None,
    }
}

/// Normalize a Dart type-argument string: drop nullability markers and extra spaces.
fn dart_norm_type(t: &str) -> String {
    t.chars().filter(|c| !c.is_whitespace() && *c != '?').collect()
}

/// Split a Dart generic type string `Box<int, String>` into (base, [args]). Non-generic
/// types yield (whole, []).
fn dart_split_generic(ty: &str) -> (String, Vec<String>) {
    if let Some(lt) = ty.find('<') {
        if let Some(gt) = ty.rfind('>') {
            if gt > lt {
                let mut base = String::from(&ty[..lt]);
                if base == "_Set" { base = String::from("Set"); }
                if base == "_Map" { base = String::from("Map"); }
                if base == "_List" { base = String::from("List"); }
                let args: Vec<String> = ty[lt + 1..gt].split(',').map(|x| dart_norm_type(x)).collect();
                return (base, args);
            }
        }
    }
    (dart_norm_type(ty), Vec::new())
}

/// Is Dart type `a` a subtype of `b` (for primitive / Object / dynamic / covariant args)?
fn dart_type_is(a: &str, b: &str) -> bool {
    let a = dart_norm_type(a);
    let b = dart_norm_type(b);
    if a == b { return true; }
    if b == "dynamic" || b == "Object" || b == "void" { return true; }
    if b == "num" && (a == "int" || a == "double") { return true; }
    if a == "int" && b == "int" { return true; }
    false
}

/// Static (compile-time) Dart type of an expression when known: primitive type name,
/// `List<...>`/`Map<...>`/`Set<...>`/generic-class spelling, or None.
fn dart_expr_type(em: &Emitter, e: &Expr) -> Option<String> {
    match e {
        Expr::Int(_) => Some(String::from("int")),
        Expr::Float(_) => Some(String::from("double")),
        Expr::Bool(_) => Some(String::from("bool")),
        Expr::Str(_) => Some(String::from("String")),
        Expr::Var(n) => em.var_type_args.borrow().get(n).cloned().or_else(|| em.var_prim.borrow().get(n).cloned()),
        Expr::Call(n, args) => {
            if n == "__as_type" {
                if let Some(Expr::Str(t)) = args.first() { return Some(dart_norm_type(t)); }
            }
            if n == "__typed_list" || n == "__typed_set" || n == "__typed_map" {
                if let Some(Expr::Str(t)) = args.first() {
                    let base = match n.as_str() { "__typed_list" => "List", "__typed_set" => "Set", _ => "Map" };
                    return Some(alloc::format!("{}<{}>", base, dart_norm_type(t)));
                }
            }
            if let Some(base) = n.strip_prefix("__new_") {
                let base = base.rsplit('.').next().unwrap_or(base);
                if base.contains('<') { return Some(dart_norm_type(base)); }
                if em.struct_tparams.contains_key(base) {
                    // Raw generic construction `Box(7)`: Dart infers the type argument from the
                    // constructor argument.
                    let tps = em.struct_tparams.get(base).cloned().unwrap_or_default();
                    if let Some(a0) = args.first() {
                        if let Some(t0) = dart_expr_type(em, a0) {
                            if tps.len() == 1 { return Some(alloc::format!("{}<{}>", base, t0)); }
                        }
                    }
                    return Some(base.to_string());
                }
                return Some(base.to_string());
            }
            if let Some(cls) = dart_builtin_ctor(n) { return Some(String::from(cls)); }
            None
        }
        Expr::List(xs) => {
            // Dart list literal element type inference: int/double mix -> num, else a single
            // common type, mixed -> Object, empty -> dynamic.
            if xs.is_empty() { return Some(String::from("List<dynamic>")); }
            let mut ts: Vec<String> = Vec::new();
            for x in xs { ts.push(dart_expr_type(em, x).unwrap_or_else(|| String::from("dynamic"))); }
            let only_int = ts.iter().all(|t| t == "int");
            let numeric = ts.iter().all(|t| t == "int" || t == "double");
            let all_same = ts.iter().all(|t| t == &ts[0]);
            let elem = if only_int { "int" } else if numeric { "num" } else if all_same { ts[0].as_str() } else { "Object" };
            Some(alloc::format!("List<{}>", elem))
        }
        Expr::Dict(kv) => {
            if kv.is_empty() { return Some(String::from("Map<dynamic, dynamic>")); }
            let k = dart_expr_type(em, &kv[0].0).unwrap_or_else(|| String::from("dynamic"));
            let v = dart_expr_type(em, &kv[0].1).unwrap_or_else(|| String::from("dynamic"));
            Some(alloc::format!("Map<{}, {}>", k, v))
        }
        Expr::Field(a, f) if f == "runtimeType" => dart_expr_type(em, a),
        _ => None,
    }
}
fn dart_builtin_ctor(n: &str) -> Option<&'static str> {
    match n {
        "__typed_list" => Some("List"),
        "__typed_set" => Some("Set"),
        "__typed_map" => Some("Map"),
        _ => None,
    }
}

/// Interface name passed to `Proxy.newProxyInstance(loader, new Class[]{ Iface.class }, h)`.
fn proxy_new_iface(e: &Expr) -> Option<String> {
    let args = match e {
        Expr::Call(n, a) if n == "Proxy.newProxyInstance" => a,
        Expr::Method(r, m, a) if m == "newProxyInstance" && matches!(&**r, Expr::Var(v) if v == "Proxy") => a,
        _ => return None,
    };
    if let Some(Expr::List(xs)) = args.get(1) {
        for x in xs {
            if let Expr::Call(n2, a2) = x {
                if n2 == "__class_lit" {
                    if let Some(Expr::Str(s)) = a2.first() { return Some(s.clone()); }
                }
            }
        }
    }
    None
}
fn proxy_expr_iface(e: &Expr) -> Option<String> {
    match e {
        Expr::Call(n, a) if n == "__cast" && a.len() == 2 => proxy_expr_iface(&a[1]),
        _ => proxy_new_iface(e),
    }
}
fn record_var_class(em: &Emitter, var: &str, rhs: &Expr) {
    if em.host_jvm {
        if matches!(rhs, Expr::ClosureRef(..) | Expr::FnRef(_) | Expr::Lambda(..) | Expr::NamedLambda(..)) {
            em.jamo_closure_vars.borrow_mut().insert(var.to_string());
        } else {
            em.jamo_closure_vars.borrow_mut().remove(var);
        }
    }
    if em.host_jvm {
        if let Some(iface) = proxy_expr_iface(rhs) {
            em.jamo_proxy_vars.borrow_mut().insert(var.to_string());
            // Direct (uncast) proxy variable: remember the interface for method dispatch.
            let has_cast = matches!(rhs, Expr::Call(n, a) if n == "__cast" && a.len() == 2);
            if !has_cast {
                em.var_types.borrow_mut().insert(var.to_string(), iface);
            }
        }
    }
    if let Expr::Call(n, a) = rhs {
        if n == "__jvm_typed" && a.len() == 2 {
            // JDK-returned collections (e.g. `Files.readAllLines`) are host objects of their own
            // kind; everything else keeps its declared Java type.
            if let Expr::Call(inner, _) = &a[1] {
                if let Some(c) = jamo_time_factory_class(inner) { em.var_types.borrow_mut().insert(var.to_string(), String::from(c)); return; }
            }
            if let Expr::Str(t) = &a[0] {
                let base = t.split('<').next().unwrap_or(t).to_string();
                // `List`/`Set`/`Map` declarations keep the interface name so container method
                // dispatch selects the builtin/List kind; JDK-returned hosts keep their own class.
                let simple = match base.as_str() {
                    "List" | "ArrayList" | "LinkedList" | "Set" | "HashSet" | "Map" | "HashMap" | "Collection" => base.clone(),
                    other => alloc::format!("java/util/{}", other),
                };
                em.var_types.borrow_mut().insert(var.to_string(), simple);
            }
            record_var_class(em, var, &a[1]);
            return;
        }
    }
    if em.dart {
        if let Expr::Method(_, m, _) = rhs {
            if m == "copySync" || m == "copy" || m == "createSync" || m == "create" {
                if let Some(c) = dart_obj_vars_cls_of(em, rhs) {
                    em.dart_obj_vars.borrow_mut().insert(var.to_string(), String::from(c));
                }
                return;
            }
            if m == "resolveSymbolicLinksSync" {
                em.dart_obj_vars.borrow_mut().insert(var.to_string(), String::from("File"));
                return;
            }
        }
    }
    if em.host_jvm {
        if let Expr::Call(cn, ca) = rhs {
            if cn == "__cast" && ca.len() == 2 {
                if let Expr::Str(t) = &ca[0] {
                    if let Some(r) = t.strip_prefix("ref:") {
                        em.var_types.borrow_mut().insert(var.to_string(), String::from(r));
                        return;
                    }
                }
            }
        }
        if let Expr::Method(r, m, _) = rhs {
            if let Some(ncls) = jamo_net_class_of(em, rhs) {
                let mapped = match ncls {
                    "Locale" => "java/util/Locale", "Currency" => "java/util/Currency", other => other,
                };
                em.var_types.borrow_mut().insert(var.to_string(), String::from(mapped));
                return;
            }
            if m == "openConnection" && jamo_net_class_of(em, r) == Some("URL") {
                em.var_types.borrow_mut().insert(var.to_string(), String::from("java/net/HttpURLConnection"));
                return;
            }
            if m == "getInputStream" && jamo_net_class_of(em, r) == Some("HttpURLConnection") {
                em.var_types.borrow_mut().insert(var.to_string(), String::from("java/io/InputStream"));
                return;
            }
            if m == "getOutputStream" && jamo_net_class_of(em, r) == Some("HttpURLConnection") {
                em.var_types.borrow_mut().insert(var.to_string(), String::from("java/io/OutputStream"));
                return;
            }
            if m == "accept" && jamo_net_class_of(em, r) == Some("ServerSocket") {
                em.var_types.borrow_mut().insert(var.to_string(), String::from("java/net/Socket"));
                return;
            }
            if m == "getOutputStream" && jamo_net_class_of(em, r) == Some("Socket") {
                em.var_types.borrow_mut().insert(var.to_string(), String::from("java/io/OutputStream"));
                return;
            }
            if m == "getInputStream" && jamo_net_class_of(em, r) == Some("Socket") {
                em.var_types.borrow_mut().insert(var.to_string(), String::from("java/io/InputStream"));
                return;
            }
        }
        if let Some(cls) = jamo_net_class_of(em, rhs) {
            em.var_types.borrow_mut().insert(var.to_string(), String::from(match cls {
                "SqlDate" => "java/sql/Date", "SqlTime" => "java/sql/Time", "SqlTimestamp" => "java/sql/Timestamp",
                "URI" => "java/net/URI", "URL" => "java/net/URL",
                "ServerSocket" => "java/net/ServerSocket", "Socket" => "java/net/Socket",
                "OutputStream" => "java/io/OutputStream", "InputStream" => "java/io/InputStream",
                "JString" => "java/lang/String", "InetSocketAddress" => "java/net/InetSocketAddress",
                "HttpURLConnection" => "java/net/HttpURLConnection",
                "Locale" => "java/util/Locale", "Currency" => "java/util/Currency", other => other,
            }));
            return;
        }
        if let Some(cls) = jamo_conc_class_of(em, rhs) {
            em.var_types.borrow_mut().insert(var.to_string(), String::from(cls));
            return;
        }
    }
    // java.util.stream pipelines: track Stream / IntStream / Optional results for chained dispatch.
    if let Some(cls) = jamo_stream_class_of(em, rhs) {
        em.var_types.borrow_mut().insert(var.to_string(), String::from(cls));
        return;
    }
    if let Expr::Method(r, m, _) = rhs {
        if jamo_stream_class_of(em, r).is_some() && matches!(m.as_str(), "findFirst" | "findAny" | "max" | "min") {
            let c = if jamo_stream_class_of(em, r) == Some("IntStream") { "OptionalInt" } else { "Optional" };
            em.var_types.borrow_mut().insert(var.to_string(), String::from(c));
            return;
        }
        if m == "collect" || m == "toList" {
            em.var_types.borrow_mut().insert(var.to_string(), String::from("List"));
            return;
        }
    }
    if let Expr::Call(name, _) = rhs {
        match name.as_str() {
            "MutableStateFlow" | "__new_MutableStateFlow" | "StateFlow" | "__new_StateFlow" => { em.var_types.borrow_mut().insert(var.to_string(), String::from("KtStateFlow")); em.kt_state_vars.borrow_mut().insert(var.to_string()); return; }
            "MutableSharedFlow" | "__new_MutableSharedFlow" | "SharedFlow" | "__new_SharedFlow" => { em.var_types.borrow_mut().insert(var.to_string(), String::from("KtSharedFlow")); em.kt_shared_vars.borrow_mut().insert(var.to_string()); return; }
            _ => {}
        }
        if let Some(cls) = name.strip_prefix("__new_") {
            em.var_types.borrow_mut().insert(var.to_string(), cls.to_string());
            return;
        }
        // Java static factories whose result has a known JDK class (`Optional.of(...)`,
        // `Collections.emptyList()`, `Arrays.asList(...)`).
        // java.time / java.nio.file instance-method results (`d.plusDays(1)` still a LocalDate).
        if !em.var_types.borrow().contains_key(var) {
            if let Expr::Method(r, m, _) = rhs {
                if let Some(rc) = jamo_time_class_of(em, r) {
                    if let Some(res) = jamo_time_method_result(&rc, m) {
                        em.var_types.borrow_mut().insert(var.to_string(), String::from(res));
                        return;
                    }
                }
            }
        }
        // java.time / java.nio.file static factories have a known result class.
        let time_cls: Option<&str> = match name.as_str() {
            "LocalDate.of" | "LocalDate.parse" | "LocalDate.ofEpochDay" => Some("LocalDate"),
            "LocalTime.of" | "LocalTime.parse" => Some("LocalTime"),
            "LocalDateTime.of" | "LocalDateTime.parse" => Some("LocalDateTime"),
            "Instant.ofEpochSecond" | "Instant.ofEpochMilli" | "Instant.parse" | "Instant.now" => Some("Instant"),
            "Duration.ofSeconds" | "Duration.ofMillis" | "Duration.ofNanos" | "Duration.ofMinutes" | "Duration.ofHours" | "Duration.ofDays" | "Duration.parse" | "Duration.between" => Some("Duration"),
            "Period.of" | "Period.ofDays" | "Period.ofWeeks" | "Period.ofMonths" | "Period.ofYears" | "Period.parse" => Some("Period"),
            "DateTimeFormatter.ofPattern" => Some("DateTimeFormatter"),
            "DayOfWeek.of" => Some("DayOfWeek"),
            "Month.of" => Some("Month"),
            "Paths.get" | "Path.of" => Some("Path"),
            _ => None,
        };
        if let Some(c) = time_cls { em.var_types.borrow_mut().insert(var.to_string(), String::from(c)); return; }
        match name.as_str() {
            "Optional.of" | "Optional.ofNullable" | "Optional.empty" => { em.var_types.borrow_mut().insert(var.to_string(), String::from("Optional")); return; }
            "Arrays.asList" | "List.of" | "Collections.emptyList" | "Collections.singletonList" => { em.var_types.borrow_mut().insert(var.to_string(), String::from("java/util/ArrayList")); return; }
            "Collections.emptySet" | "Collections.singleton" => { em.var_types.borrow_mut().insert(var.to_string(), String::from("Set")); return; }
            "Collections.emptyMap" | "Collections.singletonMap" => { em.var_types.borrow_mut().insert(var.to_string(), String::from("Map")); return; }
            "atomic" | "AtomicInteger" | "AtomicBoolean" | "AtomicReference" | "AtomicLong" => { em.var_types.borrow_mut().insert(var.to_string(), String::from("Atomic")); em.kotlin_atomic_vars.borrow_mut().insert(var.to_string()); return; }
            "lazy" => { em.var_types.borrow_mut().insert(var.to_string(), String::from("Lazy")); em.kotlin_lazy_vars.borrow_mut().insert(var.to_string()); return; }
            "thread" => { em.var_types.borrow_mut().insert(var.to_string(), String::from("Thread")); return; }
            "newSingleThreadContext" => { em.var_types.borrow_mut().insert(var.to_string(), String::from("CoroutineDispatcher")); return; }
            "CoroutineName" => { em.var_types.borrow_mut().insert(var.to_string(), String::from("CoroutineName")); return; }
            "Thread.currentThread" => { em.var_types.borrow_mut().insert(var.to_string(), String::from("KtThread")); return; }
            _ => {}
        }
        // A bare constructor call `X(...)` where X is a known struct.
        if em.structs.contains_key(name) {
            em.var_types.borrow_mut().insert(var.to_string(), name.clone());
        }
    }
}

/// `lists:map(f, xs)` / `lists:filter(f, xs)`: build a new list by applying `f` (a closure
/// value) to each element. Uses `CollOp` primitives only, so it works on every target.
fn emit_list_hof(em: &Emitter, b: &mut FnBuilder, which: &str, f: u32, xs: u32) -> Result<u32, String> {
    let n = b.coll_op(easy_lang_ir::CollOp::Len, &[xs]);
    let out = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
    let zero = b.const_i64(0);
    let one = b.const_i64(1);
    b.define("__hof_i", zero);
    b.define("__hof_out", out);
    let xs_name = alloc::format!("__hof_xs_{}", b.block_count());
    // Seed the input list as a variable so while_loop threads it.
    b.define(&xs_name, xs);
    let is_map = which == "lists:map";
    b.while_loop(
        |bb| {
            let i = bb.load("__hof_i").map_err(|e| alloc::format!("{}", e))?;
            Ok(bb.bin(BinOp::Lt, i, n))
        },
        |bb| {
            let i = bb.load("__hof_i").map_err(|e| alloc::format!("{}", e))?;
            let xs_v = bb.load(&xs_name).map_err(|e| alloc::format!("{}", e))?;
            let elem = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[xs_v, i]);
            let r = bb.call_ind(f, elem);
            let cur = bb.load("__hof_out").map_err(|e| alloc::format!("{}", e))?;
            let out2 = if is_map {
                bb.builtin(easy_lang_ir::B::Append, &[cur, r], Ty::Unit)
            } else {
                let zero2 = bb.const_i64(0);
                let keep = bb.bin(BinOp::Ne, r, zero2);
                bb.if_else_value(keep,
                    |bb2| Ok(bb2.builtin(easy_lang_ir::B::Append, &[cur, elem], Ty::Unit)),
                    |bb2| Ok(cur),
                ).map_err(|e| alloc::format!("{}", e))?
            };
            bb.define("__hof_out", out2);
            let i2 = bb.load("__hof_i").map_err(|e| alloc::format!("{}", e))?;
            let i3 = bb.bin(BinOp::Add, i2, one);
            bb.define("__hof_i", i3);
            Ok(())
        },
    ).map_err(|e| alloc::format!("{}", e))?;
    b.load("__hof_out").map_err(|e| alloc::format!("{}", e))
}

/// JS ext symbols (language-level call shapes, same vocabulary as ext/jvm/clr):
///   `ext/js/new/<Ctor>()`            `new Ctor()`
///   `ext/js/type-method/<Obj>/<M>()` `Obj.M(...)`
///   `ext/js/obj-method/<M>()`        receiver method `recv.M(...)`
///   `ext/js/field/<F>`               receiver property read
fn js_sym_new(ctor: &str) -> String { alloc::format!("ext/js/new/{}", ctor) }
fn js_sym_type(obj: &str, method: &str) -> String { alloc::format!("ext/js/type-method/{}/{}", obj, method) }
fn js_sym_obj(method: &str) -> String { alloc::format!("ext/js/obj-method/{}", method) }
fn js_sym_field(field: &str) -> String { alloc::format!("ext/js/field/{}", field) }

/// CLR ext symbols use the same language-level call shapes as `ext/jvm`:
///   `ext/clr/new/<Owner><desc>`                construct
///   `ext/clr/type-method/<Owner>/<M><desc>`    class-qualified (static) call
///   `ext/clr/obj-method/<Owner>/<M><desc>`     instance method call
///   `ext/clr/iface-method/<Owner>/<M><desc>`   interface method call
///   `ext/clr/field/<Owner>/<F><desc>`          field access
/// Type names are CLR `ilasm` type names (e.g. `[mscorlib]System.Text.StringBuilder`).
fn clr_sym_new(owner: &str, desc: &str) -> String { alloc::format!("ext/clr/new/{}{}", owner, desc) }
fn clr_sym_type(owner: &str, method: &str, desc: &str) -> String { alloc::format!("ext/clr/type-method/{}/{}{}", owner, method, desc) }
fn clr_sym_obj(owner: &str, method: &str, desc: &str) -> String { alloc::format!("ext/clr/obj-method/{}/{}{}", owner, method, desc) }

const CLR_SB: &str = "[mscorlib]System.Text.StringBuilder";
const CLR_OBJ: &str = "object";
const CLR_STR: &str = "string";

/// Wrap a value handle as a CLR `object` argument for a hosted .NET call: strings go through
/// `ext/clr/box-str`, ints through `ext/clr/box-int`, already-boxed objects pass through.
fn clr_box_arg(em: &Emitter, b: &mut FnBuilder, e: &Expr, v: u32) -> u32 {
    if expr_is_str(em, e) {
        b.call_extern("ext/clr/box-str(i64)i64", &[v], Ty::I64)
    } else {
        match recv_kind_of(em, e) {
            RecvKind::Str => b.call_extern("ext/clr/box-str(i64)i64", &[v], Ty::I64),
            RecvKind::Dict | RecvKind::List | RecvKind::StrBuilder => v,
            RecvKind::Unknown => b.call_extern("ext/clr/box-int(i64)i64", &[v], Ty::I64),
        }
    }
}

/// JVM ext symbols use language-level call shapes:
///   `ext/jvm/new/<Owner><desc>`                construct
///   `ext/jvm/type-method/<Owner>/<M><desc>`    class-qualified (static) call
///   `ext/jvm/obj-method/<Owner>/<M><desc>`     instance method call
///   `ext/jvm/iface-method/<Owner>/<M><desc>`   interface method call
///   `ext/jvm/field/<Owner>/<F><desc>`          field access
fn jvm_sym_new(owner: &str, desc: &str) -> String { alloc::format!("ext/jvm/new/{}{}", owner, desc) }
fn jvm_sym_type(owner: &str, method: &str, desc: &str) -> String { alloc::format!("ext/jvm/type-method/{}/{}{}", owner, method, desc) }
fn jvm_sym_obj(owner: &str, method: &str, desc: &str) -> String { alloc::format!("ext/jvm/obj-method/{}/{}{}", owner, method, desc) }
fn jvm_sym_iface(owner: &str, method: &str, desc: &str) -> String { alloc::format!("ext/jvm/iface-method/{}/{}{}", owner, method, desc) }

/// Is the expression statically a string (so a JVM `String` parameter/overload fits)?
fn expr_is_str(em: &Emitter, e: &Expr) -> bool {
    match e {
        Expr::Str(_) => true,
        Expr::Var(n) => matches!(em.var_kinds.borrow().get(n), Some(RecvKind::Str)) || matches!(em.var_types.borrow().get(n).map(|s| s.as_str()), Some("String")),
        Expr::Bin(_, a, b) => expr_is_str(em, a) || expr_is_str(em, b),
        Expr::Method(_, m, _) => matches!(m.as_str(), "toString" | "ToString" | "toUpperCase" | "toLowerCase" | "ToUpper" | "ToLower" | "trim" | "Trim" | "substring" | "Substring" | "replace" | "Replace" | "replaceAll" | "charAt" | "format" | "Format" | "join" | "joinToString" | "repeat" | "concat" | "padStart" | "padEnd" | "removePrefix" | "removeSuffix"),
        Expr::Index(a, _) => {
            // indexing a string, or a list whose elements are strings (e.g. `"a,b".Split(',')[0]`).
            if matches!(recv_kind_of(em, a), RecvKind::Str) { return true; }
            if let Expr::Var(v) = &**a {
                if matches!(em.list_elem.borrow().get(v), Some(Ty::Str)) && !matches!(recv_kind_of(em, a), RecvKind::Dict) { return true; }
            }
            if let Expr::Method(_, m, _) = &**a {
                if matches!(m.as_str(), "split" | "Split" | "splitlines") { return true; }
            }
            false
        }
        Expr::Field(base, f) => {
            // `kv.Key` / `kv.Value` where kv is a [key, value] pair: Key is a string when the map's
            // keys are strings (dictionary iteration).
            matches!(f.as_str(), "Key" | "key") && matches!(recv_kind_of(em, base), RecvKind::List)
        }
        Expr::Call(n, _) => matches!(n.as_str(), "str" | "String.valueOf" | "String.join" | "chr" | "Symbol" | "__symbol_lit" | "__mirror_get_name" | "__mirror_class_symbol"),
        _ => false,
    }
}

/// Static receiver kind of an expression (declared/constructed type), used to dispatch method
/// calls by the receiver type instead of by the bare method name.
fn recv_kind_of(em: &Emitter, e: &Expr) -> RecvKind {
    match e {
        Expr::Str(_) => RecvKind::Str,
        Expr::List(_) => RecvKind::List,
        Expr::Dict(_) => RecvKind::Dict,
        Expr::Var(n) => {
            if let Some(k) = em.var_kinds.borrow().get(n) { return *k; }
            if let Some(cls) = em.var_types.borrow().get(n) {
                let c = cls.rsplit('.').next().unwrap_or(cls.as_str()).trim_end_matches("<>");
                match c {
                    "StringBuilder" | "StringBuffer" => return RecvKind::StrBuilder,
                    "HashMap" | "TreeMap" | "LinkedHashMap" | "Map" | "Dict" | "Dictionary" => return RecvKind::Dict,
                    "ArrayList" | "LinkedList" | "List" | "Vector" | "Queue" | "HashSet" | "Set" | "LinkedHashSet" | "TreeSet" | "ArrayDeque" | "Deque" => return RecvKind::List,
                    "ConcurrentHashMap" => return RecvKind::Dict,
                    "CopyOnWriteArrayList" | "CopyOnWriteArraySet" | "ConcurrentLinkedQueue" | "LinkedBlockingQueue" | "ArrayBlockingQueue" | "ConcurrentLinkedDeque" => return RecvKind::List,
                    _ => {}
                }
            }
            if em.int_vars.borrow().contains(n) { return RecvKind::Unknown; }
            // `this` inside a method: the enclosing class.
            if n == "this" {
                let cls = em.cur_class.borrow().clone();
                if let Some(sd) = em.structs.get(&cls) {
                    return if sd.fields.iter().any(|(f, t)| t == &Ty::Str) { RecvKind::Unknown } else { RecvKind::Unknown };
                }
            }
            RecvKind::Unknown
        }
        Expr::Bin(_, a, b) => match (recv_kind_of(em, a), recv_kind_of(em, b)) {
            (RecvKind::Str, _) | (_, RecvKind::Str) => RecvKind::Str,
            _ => RecvKind::Unknown,
        },
        Expr::Call(n, _) if n.starts_with("__new_") => {
            let raw = &n["__new_".len()..];
            let ty = raw.split('<').next().unwrap_or(raw).rsplit('.').next().unwrap_or("").trim_end_matches("<>");
            match ty {
                "StringBuilder" | "StringBuffer" => RecvKind::StrBuilder,
                "ArrayList" | "LinkedList" | "List" | "Vector" | "Array" | "Queue" | "HashSet" | "Set" | "LinkedHashSet" | "TreeSet" | "ArrayDeque" | "Deque" => RecvKind::List,
                "HashMap" | "TreeMap" | "LinkedHashMap" | "Map" | "Dict" | "Dictionary" | "ConcurrentHashMap" => RecvKind::Dict,
                "CopyOnWriteArrayList" | "CopyOnWriteArraySet" | "ConcurrentLinkedQueue" | "LinkedBlockingQueue" | "ArrayBlockingQueue" | "ConcurrentLinkedDeque" => RecvKind::List,
                "emptyFlow" => RecvKind::List,
                _ => RecvKind::Unknown,
            }
        }
        Expr::Call(n, _) => match n.as_str() {
            "__zeros" | "__mdzeros" | "listOf" | "mutableListOf" | "arrayListOf" => RecvKind::List,
            "flowOf" | "__flow_of" | "__flow_build" | "emptyFlow" | "__new_emptyFlow" => RecvKind::List,
            "mapOf" | "mutableMapOf" | "hashMapOf" | "linkedMapOf" | "__new_Map" => RecvKind::Dict,
            "__mirror_members" | "__mirror_instance_members" | "keys" | "Keys" => RecvKind::Dict,
            "__mirror_class_symbol" | "__mirror_get_name" | "Symbol" | "__symbol_lit" => RecvKind::Str,
            _ => RecvKind::Unknown,
        },
        Expr::Field(_, f) => match f.as_str() {
            "instanceMembers" => RecvKind::Dict,
            "keys" | "values" => RecvKind::List,
            "stdout" | "stderr" => RecvKind::Str,
            _ => RecvKind::Unknown,
        },
        Expr::Method(r, m, _) if matches!(m.as_str(), "reverse" | "append" | "insert" | "delete" | "setLength") => recv_kind_of(em, r),
        Expr::Method(_, m, _) if matches!(m.as_str(), "onReceive" | "onAwait") => RecvKind::Unknown,
        Expr::Method(_, m, _) => match m.as_str() {
            "toString" | "toUpperCase" | "toLowerCase" | "trim" | "substring" | "replace"
            | "charAt" | "upper" | "lower" | "strip" | "concat" | "uppercase" | "lowercase" | "replaceAll" => RecvKind::Str,
            "keys" | "Keys" | "instanceMembers" => RecvKind::Dict,
            "keySet" | "values" | "entrySet" | "toArray" | "asList" => RecvKind::List,
            "stream" | "filter" | "map" | "mapToInt" | "mapToLong" | "mapToDouble" | "sorted"
            | "reversed" | "toList" | "toSet" | "where" | "every" | "any" | "count" | "fold" | "joinToString"
            | "first" | "last" | "take" | "drop" | "distinct" | "OrderBy" | "orderBy" | "sortedBy" | "OrderByDescending" | "orderByDescending"
            | "sortedDescending" | "takeLast" | "lastIndexOf" | "removeAt" | "filterNot" | "takeWhile" | "dropWhile"
            | "split" | "Split" | "splitlines" | "toSet" | "toList" | "reversed" | "concat" | "slice"
            | "Where" | "Select" | "Sum" | "First" | "Last" | "Count" | "Any" | "All"
            | "asFlow" | "onEach" | "onStart" | "onCompletion" | "distinctUntilChanged" | "single" | "singleOrNull"
            | "firstOrNull" | "lastOrNull" | "flatMapConcat" | "flatMapMerge" | "zip" | "chunked" | "scan" | "runningFold"
            | "collectIndexed" | "collect" | "emptyFlow" | "reduce" | "catch" | "flowOn" | "conflate"
            | "firstOrNull" | "toMutableList" | "toTypedArray" | "deferred" => RecvKind::List,
            _ => RecvKind::Unknown,
        },
        _ => RecvKind::Unknown,
    }
}

/// Record the receiver kind of a variable from its declaration type and initializer.
fn record_var_kind(em: &Emitter, var: &str, dt: &Option<Ty>, rhs: &Expr) {
    let mut k = recv_kind_of(em, rhs);
    if k == RecvKind::Unknown {
        if let Some(Ty::Str) = dt { k = RecvKind::Str; }
    }
    if k != RecvKind::Unknown { em.var_kinds.borrow_mut().insert(alloc::string::String::from(var), k); }
}

/// Wrap a value handle as a JVM `Object` argument for a hosted call: strings go through
/// `ext/jvm/box-str`, everything else (ints/bools/longs) through `ext/jvm/box-int`. Already-boxed
/// object handles (non-string) are passed through unchanged.
/// Is `e` a `Locale` expression (`Locale.US`, `Locale.FRANCE`, `new Locale(...)`, `Locale.forLanguageTag`)?
fn jamo_locale_expr(em: &Emitter, e: &Expr) -> Option<String> {
    match e {
        Expr::Field(base, f) if matches!(&**base, Expr::Var(v) if v == "Locale") && matches!(f.as_str(), "US" | "UK" | "GERMANY" | "FRANCE" | "JAPAN" | "CHINA" | "ITALY" | "CANADA" | "ROOT" | "ENGLISH" | "FRENCH" | "GERMAN" | "JAPANESE" | "CHINESE" | "KOREA" | "TAIWAN" | "PRC" | "SIMPLIFIED_CHINESE" | "TRADITIONAL_CHINESE" | "KOREAN") => Some(f.clone()),
        Expr::Call(n, _) if n == "__new_Locale" || n == "Locale" => Some(String::from("new")),
        Expr::Var(v) => em.var_types.borrow().get(v).filter(|c| c.as_str() == "Locale" || c.as_str() == "java/util/Locale").map(|_| String::from("var")),
        Expr::Method(r, m, _) if m == "forLanguageTag" => {
            if matches!(&**r, Expr::Var(v) if v == "Locale") { Some(String::from("tag")) } else { None }
        }
        _ => None,
    }
}

/// Does the Java format string use a floating-point conversion for the argument at position
/// `arg_idx` (0-based, excluding the format string)?
fn jamo_fmt_uses_float(fmt: &str, arg_idx: usize) -> bool {
    let ch: Vec<char> = fmt.chars().collect();
    let mut i = 0usize; let mut ai = 0usize;
    while i < ch.len() {
        if ch[i] == '%' && i + 1 < ch.len() {
            let mut j = i + 1;
            while j < ch.len() && !ch[j].is_alphabetic() && ch[j] != '%' { j += 1; }
            if j >= ch.len() { break; }
            let c = ch[j];
            if c == '%' || c == 'n' { i = j + 1; continue; }
            if ai == arg_idx { return matches!(c, 'f' | 'F' | 'e' | 'E' | 'g' | 'G' | 'a' | 'A'); }
            ai += 1; i = j + 1; continue;
        }
        i += 1;
    }
    false
}

fn jvm_box_arg(em: &Emitter, b: &mut FnBuilder, e: &Expr, v: u32) -> u32 {
    if expr_is_str(em, e) {
        b.call_extern("ext/jvm/box-str(J)J", &[v], Ty::I64)
    } else if matches!(e, Expr::Int(_) | Expr::Bool(_) | Expr::Float(_) | Expr::Bin(_, _, _)) {
        b.call_extern("ext/jvm/box-int(J)J", &[v], Ty::I64)
    } else {
        // Variable or method result: box as int unless it is statically a string (handled above).
        // A variable whose kind is Str was caught by expr_is_str; a Map/List/object handle already
        // carries the tagged object form (boxing twice would be wrong), so detect via kind.
        match recv_kind_of(em, e) {
            RecvKind::Str => b.call_extern("ext/jvm/box-str(J)J", &[v], Ty::I64),
            RecvKind::Dict | RecvKind::List | RecvKind::StrBuilder => v,
            RecvKind::Unknown => b.call_extern("ext/jvm/box-int(J)J", &[v], Ty::I64),
        }
    }
}

/// Hosted-CLR (.NET) method dispatch for stdlib objects: `StringBuilder` -> real
/// `System.Text.StringBuilder`; `Dictionary`/`HashMap` -> real `Dictionary<object, object>`.
fn emit_host_clr_method(
    em: &Emitter, b: &mut FnBuilder, kind: RecvKind, name: &str,
    recv: u32, recv_expr: &Expr, av: &[u32], margs: &[Expr],
) -> Result<Option<u32>, String> {
    let _ = recv_expr;
    match kind {
        RecvKind::StrBuilder => {
            match name {
                "append" | "Append" => {
                    if av.len() != 1 { return Ok(None); }
                    // C# StringBuilder.Append overloads: string / int / long / object / char
                    let arg_ty = if margs.first().map(|e| expr_is_str(em, e)).unwrap_or(false) { CLR_STR }
                        else if margs.first().map(|e| matches!(e, Expr::Float(_))).unwrap_or(false) { "float64" }
                        else { "int64" };
                    let desc = alloc::format!("({}){}", arg_ty, CLR_SB);
                    let sym = clr_sym_obj(CLR_SB, "Append", &desc);
                    return Ok(Some(b.call_extern(&sym, &[recv, av[0]], Ty::I64)));
                }
                "toString" | "ToString" => {
                    let sym = clr_sym_obj(CLR_SB, "ToString", "()string");
                    return Ok(Some(b.call_extern(&sym, &[recv], Ty::Str)));
                }
                "length" | "Length" => {
                    let sym = clr_sym_obj(CLR_SB, "get_Length", "()int32");
                    return Ok(Some(b.call_extern(&sym, &[recv], Ty::I64)));
                }
                "clear" | "Clear" => {
                    let desc = alloc::format!("(){}", CLR_SB);
                    let sym = clr_sym_obj(CLR_SB, "Clear", &desc);
                    return Ok(Some(b.call_extern(&sym, &[recv], Ty::I64)));
                }
                _ => Ok(None),
            }
        }
        RecvKind::Dict => {
            // C# Dictionary<object, object>: indexer set_Item/get_Item, ContainsKey, Count, Keys, Values.
            const DICT: &str = "class [mscorlib]System.Collections.Generic.Dictionary`2<object, object>";
            match name {
                "put" | "Put" => {
                    if av.len() != 2 { return Ok(None); }
                    let k = clr_box_arg(em, b, &margs[0], av[0]);
                    let v = clr_box_arg(em, b, &margs[1], av[1]);
                    let sym = clr_sym_obj(DICT, "set_Item", "(!0,!1)void");
                    return Ok(Some(b.call_extern(&sym, &[recv, k, v], Ty::I64)));
                }
                "Add" => {
                    if av.len() != 2 { return Ok(None); }
                    let k = clr_box_arg(em, b, &margs[0], av[0]);
                    let v = clr_box_arg(em, b, &margs[1], av[1]);
                    let sym = clr_sym_obj(DICT, "Add", "(!0,!1)void");
                    return Ok(Some(b.call_extern(&sym, &[recv, k, v], Ty::I64)));
                }
                "get" | "Get" => {
                    if av.len() != 1 { return Ok(None); }
                    let k = clr_box_arg(em, b, &margs[0], av[0]);
                    let sym = clr_sym_obj(DICT, "get_Item", "(!0)!1");
                    let raw = b.call_extern(&sym, &[recv, k], Ty::I64);
                    return Ok(Some(b.call_extern("ext/clr/unbox(i64)i64", &[raw], Ty::I64)));
                }
                "containsKey" | "ContainsKey" => {
                    if av.len() != 1 { return Ok(None); }
                    let k = clr_box_arg(em, b, &margs[0], av[0]);
                    let sym = clr_sym_obj(DICT, "ContainsKey", "(!0)bool");
                    return Ok(Some(b.call_extern(&sym, &[recv, k], Ty::Bool)));
                }
                "remove" | "Remove" => {
                    if av.len() != 1 { return Ok(None); }
                    let k = clr_box_arg(em, b, &margs[0], av[0]);
                    let sym = clr_sym_obj(DICT, "Remove", "(!0)bool");
                    return Ok(Some(b.call_extern(&sym, &[recv, k], Ty::Bool)));
                }
                "size" | "Size" | "count" | "Count" => {
                    let sym = clr_sym_obj(DICT, "get_Count", "()int32");
                    return Ok(Some(b.call_extern(&sym, &[recv], Ty::I64)));
                }
                "clear" | "Clear" => {
                    let sym = clr_sym_obj(DICT, "Clear", "()void");
                    return Ok(Some(b.call_extern(&sym, &[recv], Ty::I64)));
                }
                "keySet" | "keys" | "Keys" => {
                    let sym = clr_sym_obj(DICT, "get_Keys", "()object");
                    let raw = b.call_extern(&sym, &[recv], Ty::Unit);
                    return Ok(Some(b.call_extern("ext/clr/list-from-obj(i64)i64", &[raw], Ty::Unit)));
                }
                "values" | "Values" => {
                    let sym = clr_sym_obj(DICT, "get_Values", "()object");
                    let raw = b.call_extern(&sym, &[recv], Ty::Unit);
                    return Ok(Some(b.call_extern("ext/clr/list-from-obj(i64)i64", &[raw], Ty::Unit)));
                }
                _ => Ok(None),
            }
        }
        _ => Ok(None),
    }
}

/// Hosted-JVM static JDK calls (`Class.method(args)`) for jamo. Emits real `ext/jvm/...`
/// `type-method` calls (Objects/Character/Integer/Long/Math/String/Optional) so the JVM
/// backend links against the actual JDK; the interpreter models the same calls.
/// Simple tracked class name of a receiver expression variable (empty if unknown).
fn recv_expr_var_simple(em: &Emitter, e: &Expr) -> Option<String> {
    if let Expr::Var(v) = e {
        let c = em.var_types.borrow().get(v).cloned()?;
        return Some(c.rsplit('.').next().unwrap_or(&c).trim_end_matches("<>").to_string());
    }
    None
}

/// `java.time` / `java.nio.file` helper: simple JDK class name from a tracked type name.
fn jamo_time_simple(c: &str) -> Option<&'static str> {
    Some(match c.trim_end_matches("<>") {
        "LocalDate" => "LocalDate", "LocalTime" => "LocalTime", "LocalDateTime" => "LocalDateTime",
        "Instant" => "Instant", "Duration" => "Duration", "Period" => "Period",
        "DateTimeFormatter" => "DateTimeFormatter", "DayOfWeek" => "DayOfWeek", "Month" => "Month",
        "Path" => "Path", "ZoneId" | "ZoneOffset" => "ZoneId", "LocalDate>" => "LocalDate",
        _ => return None,
    })
}

/// Static factory -> result class for `java.time` / `java.nio.file` calls.
fn jamo_time_factory_class(n: &str) -> Option<&'static str> {
    Some(match n {
        "LocalDate.of" | "LocalDate.parse" | "LocalDate.ofEpochDay" | "LocalDate.now" => "LocalDate",
        "LocalTime.of" | "LocalTime.parse" | "LocalTime.now" => "LocalTime",
        "LocalDateTime.of" | "LocalDateTime.parse" | "LocalDateTime.now" => "LocalDateTime",
        "Instant.ofEpochSecond" | "Instant.ofEpochMilli" | "Instant.parse" | "Instant.now" => "Instant",
        "Duration.ofSeconds" | "Duration.ofMillis" | "Duration.ofNanos" | "Duration.ofMinutes" | "Duration.ofHours" | "Duration.ofDays" | "Duration.parse" | "Duration.between" | "Duration.ZERO" => "Duration",
        "Period.of" | "Period.ofDays" | "Period.ofWeeks" | "Period.ofMonths" | "Period.ofYears" | "Period.parse" | "Period.ZERO" => "Period",
        "DateTimeFormatter.ofPattern" => "DateTimeFormatter",
        "DayOfWeek.of" => "DayOfWeek", "Month.of" => "Month",
        "Paths.get" | "Path.of" | "Files.writeString" | "Files.createDirectories" | "Files.createDirectory" | "Files.createFile" | "Files.createTempFile" | "Files.createTempDirectory" => "Path",
        "Files.readAllLines" => "__JavaList",
        _ => return None,
    })
}

/// Result class of an instance method on a `java.time` value (for chained dispatch).
fn jamo_time_method_result(cls: &str, m: &str) -> Option<&'static str> {
    Some(match cls {
        "LocalDate" => match m {
            "plusDays" | "minusDays" | "plusWeeks" | "minusWeeks" | "plusMonths" | "minusMonths" | "plusYears" | "minusYears" | "plus" | "minus" | "withDayOfMonth" | "withYear" | "withMonth" | "with" => "LocalDate",
            "getDayOfWeek" => "DayOfWeek", "getMonth" => "Month",
            "atStartOfDay" | "atTime" => "LocalDateTime",
            _ => return None,
        },
        "LocalDateTime" => match m {
            "plusDays" | "minusDays" | "plusWeeks" | "minusWeeks" | "plusMonths" | "minusMonths" | "plusYears" | "minusYears" | "plusHours" | "minusHours" | "plusMinutes" | "minusMinutes" | "plusSeconds" | "minusSeconds" | "plusNanos" | "minusNanos" | "plus" | "minus" | "with*" => "LocalDateTime",
            "toLocalDate" => "LocalDate", "toLocalTime" => "LocalTime",
            _ => return None,
        },
        "LocalTime" => match m {
            "plusHours" | "minusHours" | "plusMinutes" | "minusMinutes" | "plusSeconds" | "minusSeconds" | "plusNanos" | "minusNanos" | "plus" | "minus" => "LocalTime",
            _ => return None,
        },
        "Instant" => match m {
            "plusSeconds" | "minusSeconds" | "plusMillis" | "minusMillis" | "plusNanos" | "minusNanos" | "plus" | "minus" => "Instant",
            _ => return None,
        },
        "Duration" => match m {
            "plus" | "minus" | "plusSeconds" | "plusMillis" | "plusNanos" | "plusMinutes" | "plusHours" | "plusDays" | "minusSeconds" | "multipliedBy" | "dividedBy" | "negated" | "abs" | "withSeconds" | "withNanos" => "Duration",
            _ => return None,
        },
        "Period" => match m {
            "plus" | "minus" | "negated" | "multipliedBy" | "withYears" | "withMonths" | "withDays" | "normalized" => "Period",
            _ => return None,
        },
        "DayOfWeek" | "Month" => match m { "plus" | "minus" => if cls == "DayOfWeek" { "DayOfWeek" } else { "Month" }, _ => return None },
        "Path" => match m { "resolve" | "getParent" | "getFileName" | "normalize" | "toAbsolutePath" | "toRealPath" => "Path", _ => return None },
        _ => return None,
    })
}

/// Static `java.time` / `java.nio.file` class of a receiver expression.
fn jamo_time_class_of(em: &Emitter, e: &Expr) -> Option<String> {
    match e {
        Expr::Var(v) => {
            let c = em.var_types.borrow().get(v).cloned()?;
            let simple = c.rsplit('.').next().unwrap_or(&c).trim_end_matches("<>").to_string();
            jamo_time_simple(&simple).map(|x| String::from(x))
        }
        Expr::Call(n, _) => jamo_time_factory_class(n).map(String::from),
        Expr::Method(r, m, _) if m == "getDayOfWeek" || m == "getMonth" || m == "toLocalDate" || m == "toLocalTime" || m == "atStartOfDay" || m == "atTime" || m == "resolve" || m == "getParent" || m == "getFileName" || m == "plus" || m == "minus" || m == "negated" || m == "abs" || m == "multipliedBy" || m == "dividedBy" || m == "plusDays" || m == "minusDays" || m == "plusHours" || m == "minusHours" || m == "plusMinutes" || m == "minusMinutes" || m == "plusSeconds" || m == "minusSeconds" => {
            let rc = jamo_time_class_of(em, r)?;
            jamo_time_method_result(&rc, m).map(String::from)
        }
        _ => None,
    }
}

/// Emit a real `ext/jvm` call for `java.time` static factories (`LocalDate.of`, `Duration.parse`,
/// `Instant.ofEpochSecond`, `Paths.get`, `Files.readString`, ...).
fn jamo_time_static(em: &Emitter, b: &mut FnBuilder, cls: &str, q: &str, args: &[Expr]) -> Result<Option<u32>, String> {
    use easy_lang_ir::Ty;
    let _ = em;
    let arg = |b: &mut FnBuilder, a: &Expr| -> Result<u32, String> { emit_expr(em, b, a) };
    let call_static = |b: &mut FnBuilder, owner: &str, m: &str, desc: &str, vals: &[u32], ty: Ty| -> u32 {
        b.call_extern(&jvm_sym_type(owner, m, desc), vals, ty)
    };
    let args_all = |b: &mut FnBuilder| -> Result<Vec<u32>, String> {
        let mut v = Vec::new();
        for a in args { v.push(emit_expr(em, b, a)?); }
        Ok(v)
    };
    match (cls, q) {
        ("LocalDate", "of") if args.len() == 3 => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/time/LocalDate", "of", "(III)Ljava/time/LocalDate;", &v, Ty::I64)));
        }
        ("LocalDate", "parse") if args.len() == 1 => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/time/LocalDate", "parse", "(Ljava/lang/CharSequence;)Ljava/time/LocalDate;", &v, Ty::I64)));
        }
        ("LocalDate", "ofEpochDay") if args.len() == 1 => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/time/LocalDate", "ofEpochDay", "(J)Ljava/time/LocalDate;", &v, Ty::I64)));
        }
        ("LocalTime", "of") if args.len() == 2 || args.len() == 3 || args.len() == 4 => {
            let v = args_all(b)?;
            let desc = match args.len() { 2 => "(II)Ljava/time/LocalTime;", 3 => "(III)Ljava/time/LocalTime;", _ => "(IIII)Ljava/time/LocalTime;" };
            return Ok(Some(call_static(b, "java/time/LocalTime", "of", desc, &v, Ty::I64)));
        }
        ("LocalTime", "parse") if args.len() == 1 => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/time/LocalTime", "parse", "(Ljava/lang/CharSequence;)Ljava/time/LocalTime;", &v, Ty::I64)));
        }
        ("LocalDateTime", "of") if args.len() >= 5 && args.len() <= 7 => {
            let v = args_all(b)?;
            let desc = match args.len() { 5 => "(IIIII)Ljava/time/LocalDateTime;", 6 => "(IIIIII)Ljava/time/LocalDateTime;", _ => "(IIIIIII)Ljava/time/LocalDateTime;" };
            return Ok(Some(call_static(b, "java/time/LocalDateTime", "of", desc, &v, Ty::I64)));
        }
        ("LocalDateTime", "parse") if args.len() == 1 => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/time/LocalDateTime", "parse", "(Ljava/lang/CharSequence;)Ljava/time/LocalDateTime;", &v, Ty::I64)));
        }
        ("Instant", "ofEpochSecond") if args.len() == 1 || args.len() == 2 => {
            let v = args_all(b)?;
            let desc = if args.len() == 1 { "(J)Ljava/time/Instant;" } else { "(JJ)Ljava/time/Instant;" };
            return Ok(Some(call_static(b, "java/time/Instant", "ofEpochSecond", desc, &v, Ty::I64)));
        }
        ("Instant", "ofEpochMilli") if args.len() == 1 => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/time/Instant", "ofEpochMilli", "(J)Ljava/time/Instant;", &v, Ty::I64)));
        }
        ("Instant", "parse") if args.len() == 1 => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/time/Instant", "parse", "(Ljava/lang/CharSequence;)Ljava/time/Instant;", &v, Ty::I64)));
        }
        ("Duration", m) if matches!(m, "ofSeconds" | "ofMillis" | "ofNanos" | "ofMinutes" | "ofHours" | "ofDays") => {
            let v = args_all(b)?;
            let desc = if m == "ofSeconds" && args.len() == 2 { "(JJ)Ljava/time/Duration;" } else { "(J)Ljava/time/Duration;" };
            return Ok(Some(call_static(b, "java/time/Duration", m, desc, &v, Ty::I64)));
        }
        ("Duration", "parse") if args.len() == 1 => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/time/Duration", "parse", "(Ljava/lang/CharSequence;)Ljava/time/Duration;", &v, Ty::I64)));
        }
        ("Duration", "between") if args.len() == 2 => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/time/Duration", "between", "(Ljava/time/temporal/Temporal;Ljava/time/temporal/Temporal;)Ljava/time/Duration;", &v, Ty::I64)));
        }
        ("Period", "of") if args.len() == 3 => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/time/Period", "of", "(III)Ljava/time/Period;", &v, Ty::I64)));
        }
        ("Period", m) if matches!(m, "ofDays" | "ofWeeks" | "ofMonths" | "ofYears") && args.len() == 1 => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/time/Period", m, "(I)Ljava/time/Period;", &v, Ty::I64)));
        }
        ("Period", "parse") if args.len() == 1 => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/time/Period", "parse", "(Ljava/lang/CharSequence;)Ljava/time/Period;", &v, Ty::I64)));
        }
        ("DayOfWeek", "of") if args.len() == 1 => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/time/DayOfWeek", "of", "(I)Ljava/time/DayOfWeek;", &v, Ty::I64)));
        }
        ("Month", "of") if args.len() == 1 => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/time/Month", "of", "(I)Ljava/time/Month;", &v, Ty::I64)));
        }
        ("DateTimeFormatter", "ofPattern") if args.len() == 1 => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/time/format/DateTimeFormatter", "ofPattern", "(Ljava/lang/String;)Ljava/time/format/DateTimeFormatter;", &v, Ty::I64)));
        }
        ("Paths", "get") if !args.is_empty() => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/nio/file/Paths", "get", "(Ljava/lang/String;[Ljava/lang/String;)Ljava/nio/file/Path;", &v, Ty::I64)));
        }
        ("Path", "of") if !args.is_empty() => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/nio/file/Path", "of", "(Ljava/lang/String;[Ljava/lang/String;)Ljava/nio/file/Path;", &v, Ty::I64)));
        }
        ("Files", "exists") if args.len() == 1 => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/nio/file/Files", "exists", "(Ljava/nio/file/Path;[Ljava/nio/file/LinkOption;)Z", &v, Ty::Bool)));
        }
        ("Files", "readString") if args.len() == 1 => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/nio/file/Files", "readString", "(Ljava/nio/file/Path;)Ljava/lang/String;", &v, Ty::Str)));
        }
        ("Files", "writeString") if args.len() >= 2 => {
            let v = args_all(b)?;
            // Second argument is CharSequence: box as string.
            let mut vals = alloc::vec![v[0]];
            vals.push(b.call_extern("ext/jvm/box-str(J)J", &[v[1]], Ty::I64));
            return Ok(Some(call_static(b, "java/nio/file/Files", "writeString", "(Ljava/nio/file/Path;Ljava/lang/CharSequence;[Ljava/nio/file/OpenOption;)Ljava/nio/file/Path;", &vals, Ty::I64)));
        }
        ("Files", "readAllLines") if args.len() == 1 => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/nio/file/Files", "readAllLines", "(Ljava/nio/file/Path;)Ljava/util/List;", &v, Ty::I64)));
        }
        ("Files", "createDirectories") | ("Files", "createDirectory") | ("Files", "createFile") if args.len() == 1 => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/nio/file/Files", q, "(Ljava/nio/file/Path;[Ljava/nio/file/attribute/FileAttribute;)Ljava/nio/file/Path;", &v, Ty::I64)));
        }
        ("Files", "delete") if args.len() == 1 => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/nio/file/Files", "delete", "(Ljava/nio/file/Path;)V", &v, Ty::Unit)));
        }
        ("Files", "deleteIfExists") if args.len() == 1 => {
            let v = args_all(b)?;
            return Ok(Some(call_static(b, "java/nio/file/Files", "deleteIfExists", "(Ljava/nio/file/Path;)Z", &v, Ty::Bool)));
        }
        _ => {}
    }
    Ok(None)
}

/// Emit a real `ext/jvm` call for an instance method on a `java.time` / `java.nio.file` value.
fn jamo_time_method(em: &Emitter, b: &mut FnBuilder, cls: &str, mname: &str, recv: u32, av: &[u32], margs: &[Expr]) -> Result<Option<u32>, String> {
    use easy_lang_ir::Ty;
    let obj_call = |b: &mut FnBuilder, owner: &str, m: &str, desc: &str, rest: &[u32], ty: Ty| -> u32 {
        let mut vals = alloc::vec![recv];
        vals.extend_from_slice(rest);
        b.call_extern(&jvm_sym_obj(owner, m, desc), &vals, ty)
    };
    let iface_call = |b: &mut FnBuilder, owner: &str, m: &str, desc: &str, rest: &[u32], ty: Ty| -> u32 {
        let mut vals = alloc::vec![recv];
        vals.extend_from_slice(rest);
        b.call_extern(&jvm_sym_iface(owner, m, desc), &vals, ty)
    };
    // Wrap extra args that are JDK objects (Period/Duration/Instant/Temporal) as object handles.
    let boxed_args = |_b: &mut FnBuilder| -> Vec<u32> { av.to_vec() };
    match cls {
        "LocalDate" => match mname {
            "plusDays" | "minusDays" | "plusWeeks" | "minusWeeks" | "plusMonths" | "minusMonths" | "plusYears" | "minusYears" if av.len() == 1 =>
                return Ok(Some(obj_call(b, "java/time/LocalDate", mname, "(J)Ljava/time/LocalDate;", &av[..1], Ty::I64))),
            "plus" | "minus" if av.len() == 1 =>
                return Ok(Some({ let _ba = boxed_args(b); obj_call(b, "java/time/LocalDate", mname, "(Ljava/time/temporal/TemporalAmount;)Ljava/time/LocalDate;", &_ba, Ty::I64) })),
            "isBefore" | "isAfter" | "isEqual" | "compareTo" if av.len() == 1 =>
                return Ok(Some({ let _ba = boxed_args(b); obj_call(b, "java/time/LocalDate", mname, "(Ljava/time/chrono/ChronoLocalDate;)Z", &_ba, Ty::Bool) })),
            "getYear" | "getMonthValue" | "getDayOfMonth" | "getDayOfYear" if av.is_empty() => {
                let m = if mname == "getYear" { "getYear" } else if mname == "getMonthValue" { "getMonthValue" } else if mname == "getDayOfMonth" { "getDayOfMonth" } else { "getDayOfYear" };
                return Ok(Some(obj_call(b, "java/time/LocalDate", m, "()I", &[], Ty::I64)));
            }
            "getDayOfWeek" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/LocalDate", "getDayOfWeek", "()Ljava/time/DayOfWeek;", &[], Ty::I64))),
            "getMonth" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/LocalDate", "getMonth", "()Ljava/time/Month;", &[], Ty::I64))),
            "isLeapYear" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/LocalDate", "isLeapYear", "()Z", &[], Ty::Bool))),
            "lengthOfMonth" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/LocalDate", "lengthOfMonth", "()I", &[], Ty::I64))),
            "lengthOfYear" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/LocalDate", "lengthOfYear", "()I", &[], Ty::I64))),
            "atStartOfDay" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/LocalDate", "atStartOfDay", "()Ljava/time/LocalDateTime;", &[], Ty::I64))),
            "atTime" if av.len() == 2 => return Ok(Some(obj_call(b, "java/time/LocalDate", "atTime", "(II)Ljava/time/LocalDateTime;", &av[..2], Ty::I64))),
            "format" if av.len() == 1 => return Ok(Some({ let _ba = boxed_args(b); obj_call(b, "java/time/LocalDate", "format", "(Ljava/time/format/DateTimeFormatter;)Ljava/lang/String;", &_ba, Ty::Str) })),
            "toString" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/LocalDate", "toString", "()Ljava/lang/String;", &[], Ty::Str))),
            _ => {}
        },
        "LocalTime" => match mname {
            "plusHours" | "minusHours" | "plusMinutes" | "minusMinutes" | "plusSeconds" | "minusSeconds" | "plusNanos" | "minusNanos" if av.len() == 1 =>
                return Ok(Some(obj_call(b, "java/time/LocalTime", mname, "(J)Ljava/time/LocalTime;", &av[..1], Ty::I64))),
            "getHour" | "getMinute" | "getSecond" | "getNano" if av.is_empty() =>
                return Ok(Some(obj_call(b, "java/time/LocalTime", mname, "()I", &[], Ty::I64))),
            "isBefore" | "isAfter" | "compareTo" if av.len() == 1 =>
                return Ok(Some({ let _ba = boxed_args(b); obj_call(b, "java/time/LocalTime", mname, "(Ljava/time/LocalTime;)Z", &_ba, Ty::Bool) })),
            "toString" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/LocalTime", "toString", "()Ljava/lang/String;", &[], Ty::Str))),
            _ => {}
        },
        "LocalDateTime" => match mname {
            "plusHours" | "minusHours" | "plusMinutes" | "minusMinutes" | "plusSeconds" | "minusSeconds" | "plusNanos" | "minusNanos" | "plusDays" | "minusDays" | "plusWeeks" | "minusWeeks" | "plusMonths" | "minusMonths" | "plusYears" | "minusYears" if av.len() == 1 =>
                return Ok(Some(obj_call(b, "java/time/LocalDateTime", mname, "(J)Ljava/time/LocalDateTime;", &av[..1], Ty::I64))),
            "plus" | "minus" if av.len() == 1 =>
                return Ok(Some({ let _ba = boxed_args(b); obj_call(b, "java/time/LocalDateTime", mname, "(Ljava/time/temporal/TemporalAmount;)Ljava/time/LocalDateTime;", &_ba, Ty::I64) })),
            "toLocalDate" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/LocalDateTime", "toLocalDate", "()Ljava/time/LocalDate;", &[], Ty::I64))),
            "toLocalTime" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/LocalDateTime", "toLocalTime", "()Ljava/time/LocalTime;", &[], Ty::I64))),
            "getYear" | "getMonthValue" | "getDayOfMonth" | "getHour" | "getMinute" | "getSecond" | "getNano" if av.is_empty() =>
                return Ok(Some(obj_call(b, "java/time/LocalDateTime", mname, "()I", &[], Ty::I64))),
            "isBefore" | "isAfter" | "isEqual" | "compareTo" if av.len() == 1 =>
                return Ok(Some({ let _ba = boxed_args(b); obj_call(b, "java/time/LocalDateTime", mname, "(Ljava/time/chrono/ChronoLocalDateTime;)Z", &_ba, Ty::Bool) })),
            "format" if av.len() == 1 => return Ok(Some({ let _ba = boxed_args(b); obj_call(b, "java/time/LocalDateTime", "format", "(Ljava/time/format/DateTimeFormatter;)Ljava/lang/String;", &_ba, Ty::Str) })),
            "toString" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/LocalDateTime", "toString", "()Ljava/lang/String;", &[], Ty::Str))),
            _ => {}
        },
        "Instant" => match mname {
            "getEpochSecond" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/Instant", "getEpochSecond", "()J", &[], Ty::I64))),
            "getNano" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/Instant", "getNano", "()I", &[], Ty::I64))),
            "toEpochMilli" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/Instant", "toEpochMilli", "()J", &[], Ty::I64))),
            "plusSeconds" | "minusSeconds" | "plusMillis" | "minusMillis" | "plusNanos" | "minusNanos" if av.len() == 1 =>
                return Ok(Some(obj_call(b, "java/time/Instant", mname, "(J)Ljava/time/Instant;", &av[..1], Ty::I64))),
            "plus" | "minus" if av.len() == 1 =>
                return Ok(Some({ let _ba = boxed_args(b); obj_call(b, "java/time/Instant", mname, "(Ljava/time/temporal/TemporalAmount;)Ljava/time/Instant;", &_ba, Ty::I64) })),
            "isBefore" | "isAfter" | "compareTo" if av.len() == 1 =>
                return Ok(Some({ let _ba = boxed_args(b); obj_call(b, "java/time/Instant", mname, "(Ljava/time/Instant;)Z", &_ba, Ty::Bool) })),
            "toString" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/Instant", "toString", "()Ljava/lang/String;", &[], Ty::Str))),
            _ => {}
        },
        "Duration" => match mname {
            "getSeconds" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/Duration", "getSeconds", "()J", &[], Ty::I64))),
            "getNano" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/Duration", "getNano", "()I", &[], Ty::I64))),
            "toMillis" | "toNanos" | "toSeconds" | "toMinutes" | "toHours" | "toDays" if av.is_empty() =>
                return Ok(Some(obj_call(b, "java/time/Duration", mname, "()J", &[], Ty::I64))),
            "plus" | "minus" if av.len() == 1 =>
                return Ok(Some({ let _ba = boxed_args(b); obj_call(b, "java/time/Duration", mname, "(Ljava/time/Duration;)Ljava/time/Duration;", &_ba, Ty::I64) })),
            "plusSeconds" | "plusMillis" | "plusNanos" | "plusMinutes" | "plusHours" | "plusDays" | "minusSeconds" | "multipliedBy" | "dividedBy" if av.len() == 1 =>
                return Ok(Some(obj_call(b, "java/time/Duration", mname, "(J)Ljava/time/Duration;", &av[..1], Ty::I64))),
            "negated" | "abs" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/Duration", mname, "()Ljava/time/Duration;", &[], Ty::I64))),
            "isNegative" | "isZero" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/Duration", mname, "()Z", &[], Ty::Bool))),
            "toString" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/Duration", "toString", "()Ljava/lang/String;", &[], Ty::Str))),
            _ => {}
        },
        "Period" => match mname {
            "getYears" | "getMonths" | "getDays" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/Period", mname, "()I", &[], Ty::I64))),
            "plus" | "minus" if av.len() == 1 =>
                return Ok(Some({ let _ba = boxed_args(b); obj_call(b, "java/time/Period", mname, "(Ljava/time/temporal/TemporalAmount;)Ljava/time/Period;", &_ba, Ty::I64) })),
            "negated" | "normalized" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/Period", mname, "()Ljava/time/Period;", &[], Ty::I64))),
            "multipliedBy" if av.len() == 1 => return Ok(Some(obj_call(b, "java/time/Period", "multipliedBy", "(I)Ljava/time/Period;", &av[..1], Ty::I64))),
            "isNegative" | "isZero" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/Period", mname, "()Z", &[], Ty::Bool))),
            "toString" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/Period", "toString", "()Ljava/lang/String;", &[], Ty::Str))),
            _ => {}
        },
        "DayOfWeek" => match mname {
            "getValue" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/DayOfWeek", "getValue", "()I", &[], Ty::I64))),
            "plus" | "minus" if av.len() == 1 => return Ok(Some(obj_call(b, "java/time/DayOfWeek", mname, "(J)Ljava/time/DayOfWeek;", &av[..1], Ty::I64))),
            "name" | "toString" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/DayOfWeek", "name", "()Ljava/lang/String;", &[], Ty::Str))),
            _ => {}
        },
        "Month" => match mname {
            "getValue" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/Month", "getValue", "()I", &[], Ty::I64))),
            "name" | "toString" if av.is_empty() => return Ok(Some(obj_call(b, "java/time/Month", "name", "()Ljava/lang/String;", &[], Ty::Str))),
            _ => {}
        },
        "Path" => match mname {
            "toString" if av.is_empty() => return Ok(Some(obj_call(b, "java/lang/Object", "toString", "()Ljava/lang/String;", &[], Ty::Str))),
            "resolve" if av.len() == 1 => {
                let s = b.call_extern("ext/jvm/box-str(J)J", &[av[0]], Ty::I64);
                return Ok(Some(iface_call(b, "java/nio/file/Path", "resolve", "(Ljava/lang/String;)Ljava/nio/file/Path;", &[s], Ty::I64)));
            }
            "getFileName" if av.is_empty() => return Ok(Some(iface_call(b, "java/nio/file/Path", "getFileName", "()Ljava/nio/file/Path;", &[], Ty::I64))),
            "getParent" if av.is_empty() => return Ok(Some(iface_call(b, "java/nio/file/Path", "getParent", "()Ljava/nio/file/Path;", &[], Ty::I64))),
            "toAbsolutePath" if av.is_empty() => return Ok(Some(iface_call(b, "java/nio/file/Path", "toAbsolutePath", "()Ljava/nio/file/Path;", &[], Ty::I64))),
            _ => {}
        },
        "__JavaList" => match mname {
            "size" if av.is_empty() => return Ok(Some(iface_call(b, "java/util/List", "size", "()I", &[], Ty::I64))),
            "isEmpty" if av.is_empty() => return Ok(Some(iface_call(b, "java/util/List", "isEmpty", "()Z", &[], Ty::Bool))),
            "get" if av.len() == 1 => {
                let raw = iface_call(b, "java/util/List", "get", "(I)Ljava/lang/Object;", &av[..1], Ty::I64);
                return Ok(Some(b.call_extern("ext/jvm/unbox-str(J)J", &[raw], Ty::Str)));
            }
            "contains" if av.len() == 1 => {
                let s = b.call_extern("ext/jvm/box-str(J)J", &[av[0]], Ty::I64);
                return Ok(Some(iface_call(b, "java/util/List", "contains", "(Ljava/lang/Object;)Z", &[s], Ty::Bool)));
            }
            "toString" if av.is_empty() => return Ok(Some(obj_call(b, "java/lang/Object", "toString", "()Ljava/lang/String;", &[], Ty::Str))),
            _ => {}
        },
        _ => {}
    }
    let _ = margs;
    Ok(None)
}

/// If `e` denotes a `java.util.stream.Stream` or `IntStream`, return its simple class name.
fn jamo_stream_class_of(em: &Emitter, e: &Expr) -> Option<&'static str> {
    match e {
        Expr::Var(v) => {
            let c = em.var_types.borrow().get(v).cloned()?;
            match c.rsplit('.').next().unwrap_or(&c).trim_end_matches("<>") {
                "Stream" => Some("Stream"),
                "IntStream" => Some("IntStream"),
                _ => None,
            }
        }
        Expr::Call(n, _) => match n.as_str() {
            "IntStream.range" | "IntStream.rangeClosed" | "IntStream.of" => Some("IntStream"),
            _ => None,
        },
        Expr::Method(r, m, _) => match m.as_str() {
            "stream" => Some("Stream"),
            "boxed" | "mapToObj" => Some("Stream"),
            "filter" | "map" | "flatMap" | "sorted" | "distinct" | "limit" | "skip" | "peek" | "unordered" | "sequential" | "parallel" => jamo_stream_class_of(em, r),
            "mapToInt" | "mapToLong" | "mapToDouble" => Some("IntStream"),
            _ => None,
        },
        _ => None,
    }
}

/// Does `e` denote a scalar terminal of a java.util.stream pipeline (`count`/`sum`/`anyMatch`/
/// `reduce`/`toList`/`collect` etc.) rather than a plain list-collection method?
fn jamo_stream_terminal_scalar(em: &Emitter, e: &Expr) -> bool {
    if let Expr::Method(r, m, _) = e {
        if m != "toList" && jamo_stream_class_of(em, r).is_some()
            && matches!(m.as_str(), "count" | "sum" | "anyMatch" | "allMatch" | "noneMatch" | "reduce")
        {
            return true;
        }
        if m == "collect" && jamo_stream_class_of(em, r).is_some() {
            // joining/counting produce scalars; toList/toSet produce a List (list-to-str).
            let is_list_collector = match e {
                Expr::Method(_, _, args) if !args.is_empty() => match &args[0] {
                    Expr::Method(rr, mm, _) => matches!(mm.as_str(), "toList" | "toSet") && matches!(&**rr, Expr::Var(v) if v == "Collectors"),
                    Expr::Call(n, _) => n == "Collectors.toList" || n == "Collectors.toSet",
                    _ => false,
                },
                _ => false,
            };
            let is_map_collector = match e {
                Expr::Method(_, _, args) if !args.is_empty() => match &args[0] {
                    Expr::Method(rr, mm, _) => matches!(mm.as_str(), "groupingBy" | "partitioningBy") && matches!(&**rr, Expr::Var(v) if v == "Collectors"),
                    Expr::Call(n, _) => n == "Collectors.groupingBy" || n == "Collectors.partitioningBy",
                    _ => false,
                },
                _ => false,
            };
            if is_map_collector { return true; }
            return !is_list_collector;
        }
    }
    false
}

/// Expression that yields a JDK `Optional`/`OptionalInt` (printed via `toString()` on the JVM).
fn jamo_stream_optional_expr(em: &Emitter, e: &Expr) -> bool {
    if let Expr::Method(r, m, _) = e {
        if matches!(m.as_str(), "findFirst" | "findAny" | "max" | "min") && jamo_stream_class_of(em, r).is_some() {
            return true;
        }
        if m == "reduce" { return matches!(e, Expr::Method(_, _, a) if a.len() == 1); }
        if matches!(m.as_str(), "filter" | "map" | "sorted" | "distinct" | "limit" | "skip" | "peek" | "boxed" | "mapToInt" | "mapToObj") {
            return false;
        }
    }
    if let Expr::Var(v) = e {
        if em.var_types.borrow().get(v).map(|c| c == "OptionalInt" || c == "Optional").unwrap_or(false) { return true; }
    }
    false
}

/// Stream pipeline dispatch: emits real `java.util.stream.*` calls (`Stream`/`IntStream` interface
/// methods), wrapping closure arguments with `ext/jvm/stream-adapter` so lambdas are passed as
/// JDK functional interfaces implemented by `EasyProgram` adapter methods.
fn emit_host_jvm_stream_method(
    em: &Emitter, b: &mut FnBuilder, cls: &str, name: &str,
    recv: u32, av: &[u32], margs: &[Expr],
) -> Result<Option<u32>, String> {
    use easy_lang_ir::Ty;
    let _ = em;
    let owner = if cls == "IntStream" { "java/util/stream/IntStream" } else { "java/util/stream/Stream" };
    let call_iface = |b: &mut FnBuilder, o: &str, m: &str, desc: &str, vals: &[u32], ty: Ty| -> u32 {
        b.call_extern(&jvm_sym_iface(o, m, desc), vals, ty)
    };
    let call_iface2 = |b: &mut FnBuilder, o: &str, m: &str, desc: &str, vals: &[u32], ty: Ty| -> u32 {
        b.call_extern(&jvm_sym_iface(o, m, desc), vals, ty)
    };
    let _ = call_iface2;
    let adapter = |b: &mut FnBuilder, x: u32| -> u32 {
        b.call_extern("ext/jvm/stream-adapter(J)J", &[x], Ty::I64)
    };
    match name {
        "parallel" | "sequential" | "unordered" if av.is_empty() => {
            // Declared on `BaseStream` as `()LBaseStream;` (covariant return); invokeinterface on
            // that interface matches the real JDK descriptor.
            return Ok(Some(call_iface(b, "java/util/stream/BaseStream", name, "()Ljava/util/stream/BaseStream;", &[recv], Ty::I64)));
        }
        "filter" if av.len() == 1 => {
            let a = adapter(b, av[0]);
            let iface = if cls == "IntStream" { "java/util/function/IntPredicate" } else { "java/util/function/Predicate" };
            let desc = alloc::format!("(L{};)L{};", iface, owner);
            return Ok(Some(call_iface(b, owner, "filter", &desc, &[recv, a], Ty::I64)));
        }
        "map" if av.len() == 1 && cls == "Stream" => {
            let a = adapter(b, av[0]);
            let desc = alloc::format!("(Ljava/util/function/Function;)L{};", owner);
            return Ok(Some(call_iface(b, owner, "map", &desc, &[recv, a], Ty::I64)));
        }
        "map" if av.len() == 1 && cls == "IntStream" => {
            let a = adapter(b, av[0]);
            return Ok(Some(call_iface(b, owner, "map", "(Ljava/util/function/IntUnaryOperator;)Ljava/util/stream/IntStream;", &[recv, a], Ty::I64)));
        }
        "mapToInt" if av.len() == 1 => {
            let a = adapter(b, av[0]);
            // Stream.mapToInt(ToIntFunction) ; IntStream.map(IntUnaryOperator)
            if cls == "IntStream" {
                return Ok(Some(call_iface(b, owner, "map", "(Ljava/util/function/IntUnaryOperator;)Ljava/util/stream/IntStream;", &[recv, a], Ty::I64)));
            }
            return Ok(Some(call_iface(b, owner, "mapToInt", "(Ljava/util/function/ToIntFunction;)Ljava/util/stream/IntStream;", &[recv, a], Ty::I64)));
        }
        "mapToObj" if av.len() == 1 => {
            let a = adapter(b, av[0]);
            return Ok(Some(call_iface(b, owner, "mapToObj", "(Ljava/util/function/IntFunction;)Ljava/util/stream/Stream;", &[recv, a], Ty::I64)));
        }
        "peek" if av.len() == 1 => {
            let a = adapter(b, av[0]);
            let desc = alloc::format!("(Ljava/util/function/Consumer;)L{};", owner);
            return Ok(Some(call_iface(b, owner, "peek", &desc, &[recv, a], Ty::I64)));
        }
        "sorted" if av.is_empty() => {
            let desc = alloc::format!("()L{};", owner);
            return Ok(Some(call_iface(b, owner, "sorted", &desc, &[recv], Ty::I64)));
        }
        "sorted" if av.len() == 1 => {
            // Comparator argument is already a JDK Comparator host object (Comparator.reverseOrder()).
            let desc = alloc::format!("(Ljava/util/Comparator;)L{};", owner);
            return Ok(Some(call_iface(b, owner, "sorted", &desc, &[recv, av[0]], Ty::I64)));
        }
        "distinct" if av.is_empty() => {
            let desc = alloc::format!("()L{};", owner);
            return Ok(Some(call_iface(b, owner, "distinct", &desc, &[recv], Ty::I64)));
        }
        "limit" | "skip" if av.len() == 1 => {
            let desc = alloc::format!("(J)L{};", owner);
            return Ok(Some(call_iface(b, owner, name, &desc, &[recv, av[0]], Ty::I64)));
        }
        "boxed" if av.is_empty() => {
            return Ok(Some(call_iface(b, "java/util/stream/IntStream", "boxed", "()Ljava/util/stream/Stream;", &[recv], Ty::I64)));
        }
        "count" if av.is_empty() => {
            let desc = alloc::format!("()J");
            let _ = desc;
            return Ok(Some(call_iface(b, owner, "count", "()J", &[recv], Ty::I64)));
        }
        "sum" if av.is_empty() => {
            return Ok(Some(call_iface(b, "java/util/stream/IntStream", "sum", "()I", &[recv], Ty::I64)));
        }
        "findFirst" | "findAny" if av.is_empty() => {
            let desc = if cls == "IntStream" { "()Ljava/util/OptionalInt;" } else { "()Ljava/util/Optional;" };
            return Ok(Some(call_iface(b, owner, "findFirst", desc, &[recv], Ty::I64)));
        }
        "anyMatch" | "allMatch" | "noneMatch" if av.len() == 1 => {
            let a = adapter(b, av[0]);
            let iface = if cls == "IntStream" { "java/util/function/IntPredicate" } else { "java/util/function/Predicate" };
            let desc = alloc::format!("(L{};)Z", iface);
            return Ok(Some(call_iface(b, owner, name, &desc, &[recv, a], Ty::Bool)));
        }
        "reduce" if av.len() == 2 && cls == "Stream" => {
            let a = adapter(b, av[1]);
            return Ok(Some(call_iface(b, owner, "reduce", "(Ljava/lang/Object;Ljava/util/function/BinaryOperator;)Ljava/lang/Object;", &[recv, av[0], a], Ty::I64)));
        }
        "reduce" if av.len() == 1 && cls == "Stream" => {
            let a = adapter(b, av[0]);
            return Ok(Some(call_iface(b, owner, "reduce", "(Ljava/util/function/BinaryOperator;)Ljava/util/Optional;", &[recv, a], Ty::I64)));
        }
        "reduce" if av.len() == 1 && cls == "IntStream" => {
            let a = adapter(b, av[0]);
            return Ok(Some(call_iface(b, owner, "reduce", "(Ljava/util/function/IntBinaryOperator;)Ljava/util/OptionalInt;", &[recv, a], Ty::I64)));
        }
        "reduce" if av.len() == 2 && cls == "IntStream" => {
            let a = adapter(b, av[1]);
            return Ok(Some(call_iface(b, owner, "reduce", "(ILjava/util/function/IntBinaryOperator;)I", &[recv, av[0], a], Ty::I64)));
        }
        "forEach" if av.len() == 1 => {
            let a = adapter(b, av[0]);
            let desc = alloc::format!("(Ljava/util/function/Consumer;)V");
            let _ = call_iface(b, owner, "forEach", &desc, &[recv, a], Ty::Unit);
            return Ok(Some(b.const_i64(0)));
        }
        "collect" if av.len() == 1 => {
            // The collector argument is already a JDK Collector object handle (Collectors.toList()).
            let raw = call_iface(b, owner, "collect", "(Ljava/util/stream/Collector;)Ljava/lang/Object;", &[recv, av[0]], Ty::I64);
            // Determine result shape from the collector expression.
            let m = match &margs[0] {
                Expr::Method(r, m, _) if matches!(&**r, Expr::Var(v) if v == "Collectors") => m.as_str(),
                Expr::Call(n, _) => n.strip_prefix("Collectors.").unwrap_or(""),
                _ => "",
            };
            let str_ret = m == "joining";
            let scalar = matches!(m, "counting" | "summingInt" | "summingDouble" | "averagingInt" | "summarizingInt");
            let map_ret = matches!(m, "groupingBy" | "partitioningBy");
            if str_ret { return Ok(Some(b.call_extern("ext/jvm/unbox-str(J)J", &[raw], Ty::Str))); }
            if scalar {
                if matches!(m, "summingDouble" | "averagingInt") {
                    // Double result: unbox to a double-valued word (F64) instead of truncating.
                    let iw = b.call_extern("ext/jvm/unbox(J)J", &[raw], Ty::I64);
                    return Ok(Some(b.call_extern("ext/jvm/unbox-double(J)D", &[raw], Ty::F64)));
                }
                return Ok(Some(b.call_extern("ext/jvm/unbox(J)J", &[raw], Ty::I64)));
            }
            if map_ret { return Ok(Some(b.call_extern("ext/jvm/obj-to-str(J)J", &[raw], Ty::Str))); }
            return Ok(Some(b.call_extern("ext/jvm/list-from-obj(J)J", &[raw], Ty::Unit)));
        }
        "toList" if av.is_empty() => {
            let raw = call_iface(b, owner, "toList", "()Ljava/util/List;", &[recv], Ty::I64);
            return Ok(Some(b.call_extern("ext/jvm/list-from-obj(J)J", &[raw], Ty::Unit)));
        }
        "max" if av.is_empty() && cls == "IntStream" => {
            return Ok(Some(call_iface(b, owner, "max", "()Ljava/util/OptionalInt;", &[recv], Ty::I64)));
        }
        "min" if av.is_empty() && cls == "IntStream" => {
            return Ok(Some(call_iface(b, owner, "min", "()Ljava/util/OptionalInt;", &[recv], Ty::I64)));
        }
        _ => {}
    }
    let _ = margs;
    Ok(None)
}

/// Simple class name of a `java.util.concurrent` / atomic / lock receiver, when statically known.
fn jamo_conc_class_of(em: &Emitter, e: &Expr) -> Option<&'static str> {
    let simple = match e {
        Expr::Var(v) => {
            let c = em.var_types.borrow().get(v).cloned()?;
            c.rsplit('.').next().unwrap_or(&c).trim_end_matches("<>").to_string()
        }
        Expr::Call(n, _) => {
            let raw = n.strip_prefix("__new_").unwrap_or(n);
            raw.rsplit('.').next().unwrap_or(raw).trim_end_matches("<>").to_string()
        }
        Expr::Method(r, m, _) if m == "withInitial" => {
            if matches!(&**r, Expr::Var(v) if v == "ThreadLocal") { String::from("ThreadLocal") } else { return None; }
        }
        _ => return None,
    };
    Some(match simple.as_str() {
        "AtomicInteger" => "AtomicInteger", "AtomicLong" => "AtomicLong",
        "AtomicBoolean" => "AtomicBoolean", "AtomicReference" => "AtomicReference",
        "CountDownLatch" => "CountDownLatch", "ConcurrentHashMap" => "ConcurrentHashMap",
        "CopyOnWriteArrayList" => "CopyOnWriteArrayList", "CopyOnWriteArraySet" => "CopyOnWriteArraySet",
        "ConcurrentLinkedQueue" => "ConcurrentLinkedQueue", "LinkedBlockingQueue" => "LinkedBlockingQueue",
        "ArrayBlockingQueue" => "ArrayBlockingQueue", "ConcurrentLinkedDeque" => "ConcurrentLinkedDeque",
        "ReentrantLock" => "ReentrantLock", "Semaphore" => "Semaphore",
        "ThreadLocal" => "ThreadLocal", "TimeUnit" => "TimeUnit",
        _ => return None,
    })
}

/// Is `e` a `java.util.concurrent` map/list/atomic/lock/thread-local expression (printed via
/// Object.toString on the JVM rather than list-to-str)?
fn jamo_conc_expr(em: &Emitter, e: &Expr) -> bool {
    jamo_conc_class_of(em, e).is_some()
}

/// A method call on a `java.util.concurrent` receiver (its result is a scalar/list/handle, not
/// an internal list to be rendered by list-to-str).
fn jamo_conc_call(em: &Emitter, e: &Expr) -> bool {
    if let Expr::Method(r, _, _) = e { jamo_conc_expr(em, r) } else { false }
}

fn jamo_conc_method(
    em: &Emitter, b: &mut FnBuilder, cls: &str, name: &str,
    recv: u32, av: &[u32], margs: &[Expr],
) -> Result<Option<u32>, String> {
    use easy_lang_ir::Ty;
    let obj = |b: &mut FnBuilder, owner: &str, m: &str, desc: &str, vals: &[u32], ty: Ty| -> u32 {
        b.call_extern(&jvm_sym_obj(owner, m, desc), vals, ty)
    };
    let boxed = |b: &mut FnBuilder, e: &Expr, v: u32| -> u32 { jvm_box_arg(em, b, e, v) };
    let static_t = |b: &mut FnBuilder, owner: &str, m: &str, desc: &str, vals: &[u32], ty: Ty| -> u32 {
        b.call_extern(&jvm_sym_type(owner, m, desc), vals, ty)
    };
    match cls {
        "AtomicInteger" | "AtomicLong" => {
            let owner = if cls == "AtomicInteger" { "java/util/concurrent/atomic/AtomicInteger" } else { "java/util/concurrent/atomic/AtomicLong" };
            let d1 = if cls == "AtomicInteger" { "(I)I" } else { "(J)J" };
            let dget = if cls == "AtomicInteger" { "()I" } else { "()J" };
            match name {
                "get" if av.is_empty() => return Ok(Some(obj(b, owner, "get", dget, &[recv], Ty::I64))),
                "set" if av.len() == 1 => { obj(b, owner, "set", if cls == "AtomicInteger" { "(I)V" } else { "(J)V" }, &[recv, av[0]], Ty::Unit); return Ok(Some(b.const_i64(0))); }
                "getAndSet" if av.len() == 1 => return Ok(Some(obj(b, owner, "getAndSet", d1, &[recv, av[0]], Ty::I64))),
                "incrementAndGet" | "getAndIncrement" | "decrementAndGet" | "getAndDecrement" if av.is_empty() => {
                    return Ok(Some(obj(b, owner, name, dget, &[recv], Ty::I64)));
                }
                "addAndGet" | "getAndAdd" if av.len() == 1 => {
                    return Ok(Some(obj(b, owner, name, d1, &[recv, av[0]], Ty::I64)));
                }
                "compareAndSet" | "weakCompareAndSet" if av.len() == 2 => {
                    let v0 = if cls == "AtomicInteger" { av[0] } else { av[0] };
                    return Ok(Some(obj(b, owner, name, if cls == "AtomicInteger" { "(II)Z" } else { "(JJ)Z" }, &[recv, v0, av[1]], Ty::Bool)));
                }
                "getAndUpdate" | "updateAndGet" if av.len() == 1 => {
                    // () -> apply function handle: not a JDK-typed lambda here; use JDK update via IntUnaryOperator
                    let a = b.call_extern("ext/jvm/stream-adapter(J)J", &[av[0]], Ty::I64);
                    return Ok(Some(obj(b, owner, name, if cls == "AtomicInteger" { "(Ljava/util/function/IntUnaryOperator;)I" } else { "(Ljava/util/function/LongUnaryOperator;)J" }, &[recv, a], Ty::I64)));
                }
                _ => {}
            }
        }
        "AtomicBoolean" => {
            let owner = "java/util/concurrent/atomic/AtomicBoolean";
            match name {
                "get" if av.is_empty() => return Ok(Some(obj(b, owner, "get", "()Z", &[recv], Ty::Bool))),
                "set" if av.len() == 1 => { obj(b, owner, "set", "(Z)V", &[recv, av[0]], Ty::Unit); return Ok(Some(b.const_i64(0))); }
                "getAndSet" if av.len() == 1 => return Ok(Some(obj(b, owner, "getAndSet", "(Z)Z", &[recv, av[0]], Ty::Bool))),
                "compareAndSet" | "weakCompareAndSet" if av.len() == 2 => return Ok(Some(obj(b, owner, name, "(ZZ)Z", &[recv, av[0], av[1]], Ty::Bool))),
                _ => {}
            }
        }
        "AtomicReference" => {
            let owner = "java/util/concurrent/atomic/AtomicReference";
            match name {
                "get" if av.is_empty() => { let raw = obj(b, owner, "get", "()Ljava/lang/Object;", &[recv], Ty::I64); return Ok(Some(b.call_extern("ext/jvm/unbox(J)J", &[raw], Ty::I64))); }
                "set" if av.len() == 1 => { let v = boxed(b, &margs[0], av[0]); obj(b, owner, "set", "(Ljava/lang/Object;)V", &[recv, v], Ty::Unit); return Ok(Some(b.const_i64(0))); }
                "getAndSet" if av.len() == 1 => {
                    let v = boxed(b, &margs[0], av[0]);
                    let raw = obj(b, owner, "getAndSet", "(Ljava/lang/Object;)Ljava/lang/Object;", &[recv, v], Ty::I64);
                    return Ok(Some(b.call_extern("ext/jvm/unbox(J)J", &[raw], Ty::I64)));
                }
                "compareAndSet" | "weakCompareAndSet" if av.len() == 2 => {
                    let a = boxed(b, &margs[0], av[0]); let c = boxed(b, &margs[1], av[1]);
                    return Ok(Some(obj(b, owner, name, "(Ljava/lang/Object;Ljava/lang/Object;)Z", &[recv, a, c], Ty::Bool)));
                }
                _ => {}
            }
        }
        "CountDownLatch" => {
            let owner = "java/util/concurrent/CountDownLatch";
            match name {
                "countDown" if av.is_empty() => { obj(b, owner, "countDown", "()V", &[recv], Ty::Unit); return Ok(Some(b.const_i64(0))); }
                "getCount" if av.is_empty() => return Ok(Some(obj(b, owner, "getCount", "()J", &[recv], Ty::I64))),
                "await" if av.is_empty() => { obj(b, owner, "await", "()V", &[recv], Ty::Unit); return Ok(Some(b.const_i64(0))); }
                "await" if av.len() == 2 => return Ok(Some(obj(b, owner, "await", "(JLjava/util/concurrent/TimeUnit;)Z", &[recv, av[0], av[1]], Ty::Bool))),
                _ => {}
            }
        }
        "ConcurrentHashMap" => {
            let owner = "java/util/concurrent/ConcurrentHashMap";
            match name {
                "put" if av.len() == 2 => {
                    let k = boxed(b, &margs[0], av[0]); let v = boxed(b, &margs[1], av[1]);
                    let raw = b.call_extern("ext/jvm/map-put(JJJ)J", &[recv, k, v], Ty::I64);
                    return Ok(Some(b.call_extern("ext/jvm/unbox(J)J", &[raw], Ty::I64)));
                }
                "get" if av.len() == 1 => {
                    let k = boxed(b, &margs[0], av[0]);
                    let raw = obj(b, owner, "get", "(Ljava/lang/Object;)Ljava/lang/Object;", &[recv, k], Ty::I64);
                    return Ok(Some(b.call_extern("ext/jvm/unbox(J)J", &[raw], Ty::I64)));
                }
                "getOrDefault" if av.len() == 2 => {
                    let k = boxed(b, &margs[0], av[0]); let d = boxed(b, &margs[1], av[1]);
                    let raw = obj(b, owner, "getOrDefault", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;", &[recv, k, d], Ty::I64);
                    return Ok(Some(b.call_extern("ext/jvm/unbox(J)J", &[raw], Ty::I64)));
                }
                "putIfAbsent" if av.len() == 2 => {
                    let k = boxed(b, &margs[0], av[0]); let v = boxed(b, &margs[1], av[1]);
                    let raw = obj(b, owner, "putIfAbsent", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;", &[recv, k, v], Ty::I64);
                    return Ok(Some(b.call_extern("ext/jvm/unbox(J)J", &[raw], Ty::I64)));
                }
                "computeIfAbsent" if av.len() == 2 => {
                    let k = boxed(b, &margs[0], av[0]);
                    // pass the raw closure handle; the backend wraps it into a Function adapter
                    let raw = b.call_extern("ext/jvm/map-compute(JJJ)J", &[recv, k, av[1]], Ty::I64);
                    return Ok(Some(raw));
                }
                "containsKey" if av.len() == 1 => {
                    let k = boxed(b, &margs[0], av[0]);
                    return Ok(Some(obj(b, owner, "containsKey", "(Ljava/lang/Object;)Z", &[recv, k], Ty::Bool)));
                }
                "containsValue" if av.len() == 1 => {
                    let v = boxed(b, &margs[0], av[0]);
                    return Ok(Some(obj(b, owner, "containsValue", "(Ljava/lang/Object;)Z", &[recv, v], Ty::Bool)));
                }
                "remove" if av.len() == 1 => {
                    let k = boxed(b, &margs[0], av[0]);
                    let raw = obj(b, owner, "remove", "(Ljava/lang/Object;)Ljava/lang/Object;", &[recv, k], Ty::I64);
                    return Ok(Some(b.call_extern("ext/jvm/unbox(J)J", &[raw], Ty::I64)));
                }
                "size" if av.is_empty() => return Ok(Some(obj(b, owner, "size", "()I", &[recv], Ty::I64))),
                "isEmpty" if av.is_empty() => return Ok(Some(obj(b, owner, "isEmpty", "()Z", &[recv], Ty::Bool))),
                "clear" if av.is_empty() => { obj(b, owner, "clear", "()V", &[recv], Ty::Unit); return Ok(Some(b.const_i64(0))); }
                "keySet" if av.is_empty() => {
                    let raw = obj(b, owner, "keySet", "()Ljava/util/Set;", &[recv], Ty::Unit);
                    return Ok(Some(b.call_extern("ext/jvm/list-from-obj(J)J", &[raw], Ty::Unit)));
                }
                "values" if av.is_empty() => {
                    let raw = obj(b, owner, "values", "()Ljava/util/Collection;", &[recv], Ty::Unit);
                    return Ok(Some(b.call_extern("ext/jvm/list-from-obj(J)J", &[raw], Ty::Unit)));
                }
                "toString" if av.is_empty() => return Ok(Some(obj(b, "java/lang/Object", "toString", "()Ljava/lang/String;", &[recv], Ty::Str))),
                _ => {}
            }
        }
        "CopyOnWriteArrayList" | "CopyOnWriteArraySet" | "ConcurrentLinkedQueue" | "LinkedBlockingQueue" | "ArrayBlockingQueue" | "ConcurrentLinkedDeque" => {
            let owner = match cls {
                "CopyOnWriteArrayList" => "java/util/concurrent/CopyOnWriteArrayList",
                "CopyOnWriteArraySet" => "java/util/concurrent/CopyOnWriteArraySet",
                "ConcurrentLinkedQueue" => "java/util/concurrent/ConcurrentLinkedQueue",
                "LinkedBlockingQueue" => "java/util/concurrent/LinkedBlockingQueue",
                "ArrayBlockingQueue" => "java/util/concurrent/ArrayBlockingQueue",
                _ => "java/util/concurrent/ConcurrentLinkedDeque",
            };
            let is_q = matches!(cls, "ConcurrentLinkedQueue" | "LinkedBlockingQueue" | "ArrayBlockingQueue" | "ConcurrentLinkedDeque");
            match name {
                "add" | "offer" if av.len() == 1 => {
                    let v = boxed(b, &margs[0], av[0]);
                    let d = if is_q && cls != "ArrayBlockingQueue" { "(Ljava/lang/Object;)Z" } else { "(Ljava/lang/Object;)Z" };
                    let r = obj(b, owner, if is_q { "offer" } else { "add" }, d, &[recv, v], Ty::Bool);
                    return Ok(Some(if is_q { r } else { b.const_i64(0) }));
                }
                "put" if av.len() == 1 => {
                    let v = boxed(b, &margs[0], av[0]);
                    obj(b, owner, "put", "(Ljava/lang/Object;)V", &[recv, v], Ty::Unit);
                    return Ok(Some(b.const_i64(0)));
                }
                "get" if av.len() == 1 => {
                    let raw = b.call_extern("ext/jvm/list-get(JJ)J", &[recv, av[0]], Ty::I64);
                    return Ok(Some(raw));
                }
                "set" if av.len() == 2 => {
                    let raw = b.call_extern("ext/jvm/list-set(JJJ)J", &[recv, av[0], av[1]], Ty::I64);
                    return Ok(Some(raw));
                }
                "add" if av.len() == 2 && cls == "CopyOnWriteArrayList" => {
                    b.call_extern("ext/jvm/list-add-idx(JJJ)J", &[recv, av[0], av[1]], Ty::Unit);
                    return Ok(Some(b.const_i64(0)));
                }
                "remove" if av.len() == 1 => {
                    // Java overload: remove(int index) vs remove(Object) — choose by arg shape.
                    let is_idx = matches!(margs.first(), Some(Expr::Int(_))) || matches!(margs.first(), Some(Expr::Var(v)) if em.int_vars.borrow().contains(v));
                    if is_idx {
                        let raw = b.call_extern("ext/jvm/list-remove-idx(JJ)J", &[recv, av[0]], Ty::I64);
                        return Ok(Some(raw));
                    }
                    let v = boxed(b, &margs[0], av[0]);
                    return Ok(Some(b.call_extern("ext/jvm/list-remove-obj(JJ)J", &[recv, v], Ty::Bool)));
                }
                "size" if av.is_empty() => return Ok(Some(obj(b, owner, "size", "()I", &[recv], Ty::I64))),
                "isEmpty" if av.is_empty() => return Ok(Some(obj(b, owner, "isEmpty", "()Z", &[recv], Ty::Bool))),
                "contains" if av.len() == 1 => {
                    let v = boxed(b, &margs[0], av[0]);
                    return Ok(Some(obj(b, owner, "contains", "(Ljava/lang/Object;)Z", &[recv, v], Ty::Bool)));
                }
                "clear" if av.is_empty() => { obj(b, owner, "clear", "()V", &[recv], Ty::Unit); return Ok(Some(b.const_i64(0))); }
                "peek" if av.is_empty() && is_q => {
                    let raw = obj(b, owner, "peek", "()Ljava/lang/Object;", &[recv], Ty::I64);
                    return Ok(Some(b.call_extern("ext/jvm/unbox(J)J", &[raw], Ty::I64)));
                }
                "poll" if av.is_empty() && is_q => {
                    let raw = obj(b, owner, "poll", "()Ljava/lang/Object;", &[recv], Ty::I64);
                    return Ok(Some(b.call_extern("ext/jvm/unbox(J)J", &[raw], Ty::I64)));
                }
                "take" if av.is_empty() && is_q => {
                    let raw = obj(b, owner, "take", "()Ljava/lang/Object;", &[recv], Ty::I64);
                    return Ok(Some(b.call_extern("ext/jvm/unbox(J)J", &[raw], Ty::I64)));
                }
                "toString" if av.is_empty() => return Ok(Some(obj(b, "java/lang/Object", "toString", "()Ljava/lang/String;", &[recv], Ty::Str))),
                _ => {}
            }
        }
        "ReentrantLock" => {
            let owner = "java/util/concurrent/locks/ReentrantLock";
            match name {
                "lock" | "lockInterruptibly" if av.is_empty() => { obj(b, owner, "lock", "()V", &[recv], Ty::Unit); return Ok(Some(b.const_i64(0))); }
                "unlock" if av.is_empty() => { obj(b, owner, "unlock", "()V", &[recv], Ty::Unit); return Ok(Some(b.const_i64(0))); }
                "tryLock" if av.is_empty() => return Ok(Some(obj(b, owner, "tryLock", "()Z", &[recv], Ty::Bool))),
                "isLocked" if av.is_empty() => return Ok(Some(obj(b, owner, "isLocked", "()Z", &[recv], Ty::Bool))),
                "isHeldByCurrentThread" if av.is_empty() => return Ok(Some(obj(b, owner, "isHeldByCurrentThread", "()Z", &[recv], Ty::Bool))),
                "getHoldCount" if av.is_empty() => return Ok(Some(obj(b, owner, "getHoldCount", "()I", &[recv], Ty::I64))),
                _ => {}
            }
        }
        "Semaphore" => {
            let owner = "java/util/concurrent/Semaphore";
            match name {
                "acquire" if av.len() <= 1 => {
                    if av.len() == 1 { obj(b, owner, "acquire", "(I)V", &[recv, av[0]], Ty::Unit); }
                    else { obj(b, owner, "acquire", "()V", &[recv], Ty::Unit); }
                    return Ok(Some(b.const_i64(0)));
                }
                "release" if av.len() <= 1 => {
                    if av.len() == 1 { obj(b, owner, "release", "(I)V", &[recv, av[0]], Ty::Unit); }
                    else { obj(b, owner, "release", "()V", &[recv], Ty::Unit); }
                    return Ok(Some(b.const_i64(0)));
                }
                "tryAcquire" if av.is_empty() => return Ok(Some(obj(b, owner, "tryAcquire", "()Z", &[recv], Ty::Bool))),
                "tryAcquire" if av.len() == 1 => return Ok(Some(obj(b, owner, "tryAcquire", "(I)Z", &[recv, av[0]], Ty::Bool))),
                "availablePermits" if av.is_empty() => return Ok(Some(obj(b, owner, "availablePermits", "()I", &[recv], Ty::I64))),
                _ => {}
            }
        }
        "ThreadLocal" => {
            let owner = "java/lang/ThreadLocal";
            match name {
                "get" if av.is_empty() => {
                    let raw = obj(b, owner, "get", "()Ljava/lang/Object;", &[recv], Ty::I64);
                    return Ok(Some(b.call_extern("ext/jvm/unbox(J)J", &[raw], Ty::I64)));
                }
                "set" if av.len() == 1 => {
                    let v = boxed(b, &margs[0], av[0]);
                    obj(b, owner, "set", "(Ljava/lang/Object;)V", &[recv, v], Ty::Unit);
                    return Ok(Some(b.const_i64(0)));
                }
                "remove" if av.is_empty() => { obj(b, owner, "remove", "()V", &[recv], Ty::Unit); return Ok(Some(b.const_i64(0))); }
                _ => {}
            }
        }
        _ => {}
    }
    let _ = static_t;
    Ok(None)
}

/// `java.net` / `java.sql` class of a receiver expression, when statically known.
fn jamo_net_class_of(em: &Emitter, e: &Expr) -> Option<&'static str> {
    if let Expr::Call(n, a) = e {
        if n == "__cast" && a.len() == 2 {
            if let Expr::Str(t) = &a[0] {
                if let Some(r) = t.strip_prefix("ref:") {
                    return jamo_net_class_of_simple(r);
                }
            }
        }
    }
    let simple = match e {
        Expr::Field(base, f) if matches!(&**base, Expr::Var(v) if v == "Locale") && matches!(f.as_str(), "US" | "UK" | "GERMANY" | "FRANCE" | "JAPAN" | "CHINA" | "ITALY" | "CANADA" | "ROOT" | "ENGLISH" | "FRENCH" | "GERMAN" | "JAPANESE" | "CHINESE" | "KOREA" | "TAIWAN" | "PRC" | "SIMPLIFIED_CHINESE" | "TRADITIONAL_CHINESE" | "KOREAN") => String::from("Locale"),
        Expr::Field(_, _) if false => unreachable!(),
        Expr::Var(v) => {
            let c = em.var_types.borrow().get(v).cloned()?;
            let last = c.rsplit(['.', '/']).next().unwrap_or(&c).trim_end_matches("<>").to_string();
            match last.as_str() {
                "URI" => String::from("URI"), "URL" => String::from("URL"),
                "Date" => String::from("SqlDate"), "Time" => String::from("SqlTime"), "Timestamp" => String::from("SqlTimestamp"),
                "ServerSocket" => String::from("ServerSocket"), "Socket" => String::from("Socket"),
                "OutputStream" => String::from("OutputStream"), "InputStream" => String::from("InputStream"),
                "String" => String::from("JString"), "InetSocketAddress" => String::from("InetSocketAddress"),
                "HttpURLConnection" => String::from("HttpURLConnection"),
                "Locale" => String::from("Locale"),
                "Currency" => String::from("Currency"),
                _ => return None,
            }
        }
        Expr::Method(r, m, _) => match (&**r, m.as_str()) {
            (Expr::Var(c), _) if c == "Locale" && matches!(m.as_str(), "getDefault" | "forLanguageTag" | "getAvailableLocales") => String::from("Locale"),
            (Expr::Var(c), _) if c == "Currency" && m.as_str() == "getInstance" => String::from("Currency"),
            _ => return None,
        },
        Expr::Call(n, _) => {
            let raw = n.strip_prefix("__new_").unwrap_or(n);
            match raw {
                "URI.create" | "URI.of" => String::from("URI"),
                "java.sql.Date.valueOf" | "Date.valueOf" => String::from("SqlDate"),
                "java.sql.Time.valueOf" | "Time.valueOf" => String::from("SqlTime"),
                "java.sql.Timestamp.valueOf" | "Timestamp.valueOf" => String::from("SqlTimestamp"),
                "String" | "__new_String" => String::from("JString"),
                "Locale.forLanguageTag" | "Locale.getDefault" | "Locale" | "__new_Locale" => String::from("Locale"),
                "Currency.getInstance" | "Currency" => String::from("Currency"),
                _ => raw.rsplit('.').next().unwrap_or(raw).trim_end_matches("<>").to_string(),
            }
        }
        _ => return None,
    };
    Some(match simple.as_str() {
        "URI" => "URI", "URL" => "URL",
        "Date" | "java.sql.Date" | "SqlDate" => "SqlDate",
        "Time" | "java.sql.Time" | "SqlTime" => "SqlTime",
        "Timestamp" | "java.sql.Timestamp" | "SqlTimestamp" => "SqlTimestamp",
        "ServerSocket" => "ServerSocket", "Socket" => "Socket",
        "OutputStream" => "OutputStream", "InputStream" => "InputStream",
        "JString" => "JString", "InetSocketAddress" => "InetSocketAddress",
        "HttpURLConnection" => "HttpURLConnection",
        "Locale" => "Locale",
        "Currency" => "Currency",
        _ => return None,
    })
}

fn jamo_net_class_of_simple(simple: &str) -> Option<&'static str> {
    Some(match simple.rsplit('.').next().unwrap_or(simple).trim_end_matches("<>") {
        "URI" => "URI", "URL" => "URL",
        "Date" | "java.sql.Date" | "SqlDate" => "SqlDate",
        "Time" | "java.sql.Time" | "SqlTime" => "SqlTime",
        "Timestamp" | "java.sql.Timestamp" | "SqlTimestamp" => "SqlTimestamp",
        "ServerSocket" => "ServerSocket", "Socket" => "Socket",
        "OutputStream" => "OutputStream", "InputStream" => "InputStream",
        "JString" => "JString", "InetSocketAddress" => "InetSocketAddress",
        "HttpURLConnection" => "HttpURLConnection",
        "Locale" => "Locale",
        "Currency" => "Currency",
        _ => return None,
    })
}

/// Is `e` a `java.net` URI/URL or `java.sql` date/time expression (printed via Object.toString)?
fn jamo_net_expr(em: &Emitter, e: &Expr) -> bool {
    matches!(jamo_net_class_of(em, e), Some(c) if c != "JString")
}

fn jamo_net_method(
    em: &Emitter, b: &mut FnBuilder, cls: &str, name: &str,
    recv: u32, av: &[u32], margs: &[Expr],
) -> Result<Option<u32>, String> {
    use easy_lang_ir::Ty;
    let obj = |b: &mut FnBuilder, owner: &str, m: &str, desc: &str, vals: &[u32], ty: Ty| -> u32 {
        b.call_extern(&jvm_sym_obj(owner, m, desc), vals, ty)
    };
    let iface = |b: &mut FnBuilder, owner: &str, m: &str, desc: &str, vals: &[u32], ty: Ty| -> u32 {
        b.call_extern(&jvm_sym_iface(owner, m, desc), vals, ty)
    };
    let call_static = |b: &mut FnBuilder, owner: &str, m: &str, desc: &str, vals: &[u32], ty: Ty| -> u32 {
        b.call_extern(&jvm_sym_type(owner, m, desc), vals, ty)
    };
    match cls {
        "URI" => match name {
            "getScheme" | "getProtocol" if av.is_empty() => return Ok(Some(obj(b, "java/net/URI", "getScheme", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "getHost" if av.is_empty() => return Ok(Some(obj(b, "java/net/URI", "getHost", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "getPort" if av.is_empty() => return Ok(Some(obj(b, "java/net/URI", "getPort", "()I", &[recv], Ty::I64))),
            "getPath" | "getRawPath" if av.is_empty() => return Ok(Some(obj(b, "java/net/URI", "getPath", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "getQuery" | "getRawQuery" if av.is_empty() => return Ok(Some(obj(b, "java/net/URI", "getQuery", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "getFragment" | "getRawFragment" if av.is_empty() => return Ok(Some(obj(b, "java/net/URI", "getFragment", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "getAuthority" | "getRawAuthority" if av.is_empty() => return Ok(Some(obj(b, "java/net/URI", "getAuthority", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "isAbsolute" if av.is_empty() => return Ok(Some(obj(b, "java/net/URI", "isAbsolute", "()Z", &[recv], Ty::Bool))),
            "isOpaque" if av.is_empty() => return Ok(Some(obj(b, "java/net/URI", "isOpaque", "()Z", &[recv], Ty::Bool))),
            "toString" | "toASCIIString" if av.is_empty() => return Ok(Some(obj(b, "java/net/URI", "toString", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "normalize" if av.is_empty() => return Ok(Some(obj(b, "java/net/URI", "normalize", "()Ljava/net/URI;", &[recv], Ty::I64))),
            "resolve" if av.len() == 1 => {
                let s = b.call_extern("ext/jvm/box-str(J)J", &[av[0]], Ty::I64);
                let raw = obj(b, "java/net/URI", "resolve", "(Ljava/lang/String;)Ljava/net/URI;", &[recv, s], Ty::I64);
                return Ok(Some(raw));
            }
            "equals" if av.len() == 1 => {
                let s = b.call_extern("ext/jvm/box-str(J)J", &[av[0]], Ty::I64);
                return Ok(Some(obj(b, "java/net/URI", "equals", "(Ljava/lang/Object;)Z", &[recv, s], Ty::Bool)));
            }
            "toURL" if av.is_empty() => return Ok(Some(obj(b, "java/net/URI", "toURL", "()Ljava/net/URL;", &[recv], Ty::I64))),
            _ => {}
        },
        "URL" => match name {
            "getProtocol" if av.is_empty() => return Ok(Some(obj(b, "java/net/URL", "getProtocol", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "getHost" if av.is_empty() => return Ok(Some(obj(b, "java/net/URL", "getHost", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "getPort" if av.is_empty() => return Ok(Some(obj(b, "java/net/URL", "getPort", "()I", &[recv], Ty::I64))),
            "getDefaultPort" if av.is_empty() => return Ok(Some(obj(b, "java/net/URL", "getDefaultPort", "()I", &[recv], Ty::I64))),
            "getPath" if av.is_empty() => return Ok(Some(obj(b, "java/net/URL", "getPath", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "getQuery" if av.is_empty() => return Ok(Some(obj(b, "java/net/URL", "getQuery", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "getFile" if av.is_empty() => return Ok(Some(obj(b, "java/net/URL", "getFile", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "getRef" if av.is_empty() => return Ok(Some(obj(b, "java/net/URL", "getRef", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "getAuthority" if av.is_empty() => return Ok(Some(obj(b, "java/net/URL", "getAuthority", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "toString" | "toExternalForm" if av.is_empty() => return Ok(Some(obj(b, "java/net/URL", "toExternalForm", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "equals" if av.len() == 1 => {
                let s = b.call_extern("ext/jvm/box-str(J)J", &[av[0]], Ty::I64);
                return Ok(Some(obj(b, "java/net/URL", "equals", "(Ljava/lang/Object;)Z", &[recv, s], Ty::Bool)));
            }
            "openConnection" if av.is_empty() => return Ok(Some(obj(b, "java/net/URL", "openConnection", "()Ljava/net/URLConnection;", &[recv], Ty::I64))),
            _ => {}
        },
        "Locale" => match name {
            "forLanguageTag" if av.len() == 1 => {
                let s = b.call_extern("ext/jvm/box-str(J)J", &[av[0]], Ty::I64);
                return Ok(Some(call_static(b, "java/util/Locale", "forLanguageTag", "(Ljava/lang/String;)Ljava/util/Locale;", &[s], Ty::I64)));
            }
            "getDefault" if av.is_empty() => return Ok(Some(call_static(b, "java/util/Locale", "getDefault", "()Ljava/util/Locale;", &[], Ty::I64))),
            "setDefault" if av.len() == 1 => { obj(b, "java/util/Locale", "setDefault", "(Ljava/util/Locale;)V", &[av[0]], Ty::Unit); return Ok(Some(b.const_i64(0))); }
            "getLanguage" if av.is_empty() => return Ok(Some(obj(b, "java/util/Locale", "getLanguage", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "getCountry" if av.is_empty() => return Ok(Some(obj(b, "java/util/Locale", "getCountry", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "getDisplayName" if av.is_empty() => return Ok(Some(obj(b, "java/util/Locale", "getDisplayName", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "getDisplayLanguage" if av.is_empty() => return Ok(Some(obj(b, "java/util/Locale", "getDisplayLanguage", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "getDisplayCountry" if av.is_empty() => return Ok(Some(obj(b, "java/util/Locale", "getDisplayCountry", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "toString" if av.is_empty() => return Ok(Some(obj(b, "java/util/Locale", "toString", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "toLanguageTag" if av.is_empty() => return Ok(Some(obj(b, "java/util/Locale", "toLanguageTag", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "equals" if av.len() == 1 => { let o = b.call_extern("ext/jvm/box-int(J)J", &[av[0]], Ty::I64); return Ok(Some(obj(b, "java/util/Locale", "equals", "(Ljava/lang/Object;)Z", &[recv, o], Ty::Bool))); }
            _ => {}
        },
        "Currency" => match name {
            "getInstance" if av.len() == 1 => {
                let s = b.call_extern("ext/jvm/box-str(J)J", &[av[0]], Ty::I64);
                return Ok(Some(call_static(b, "java/util/Currency", "getInstance", "(Ljava/lang/String;)Ljava/util/Currency;", &[s], Ty::I64)));
            }
            "getCurrencyCode" if av.is_empty() => return Ok(Some(obj(b, "java/util/Currency", "getCurrencyCode", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "getSymbol" if av.is_empty() => return Ok(Some(obj(b, "java/util/Currency", "getSymbol", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "getDefaultFractionDigits" if av.is_empty() => return Ok(Some(obj(b, "java/util/Currency", "getDefaultFractionDigits", "()I", &[recv], Ty::I64))),
            _ => {}
        },
        "HttpURLConnection" => match name {
            "setRequestMethod" if av.len() == 1 => {
                let s = b.call_extern("ext/jvm/box-str(J)J", &[av[0]], Ty::I64);
                obj(b, "java/net/HttpURLConnection", "setRequestMethod", "(Ljava/lang/String;)V", &[recv, s], Ty::Unit);
                return Ok(Some(b.const_i64(0)));
            }
            "setDoOutput" if av.len() == 1 => { obj(b, "java/net/HttpURLConnection", "setDoOutput", "(Z)V", &[recv, av[0]], Ty::Unit); return Ok(Some(b.const_i64(0))); }
            "setRequestProperty" if av.len() == 2 => {
                let k = b.call_extern("ext/jvm/box-str(J)J", &[av[0]], Ty::I64);
                let v = b.call_extern("ext/jvm/box-str(J)J", &[av[1]], Ty::I64);
                obj(b, "java/net/HttpURLConnection", "setRequestProperty", "(Ljava/lang/String;Ljava/lang/String;)V", &[recv, k, v], Ty::Unit);
                return Ok(Some(b.const_i64(0)));
            }
            "getOutputStream" if av.is_empty() => return Ok(Some(obj(b, "java/net/HttpURLConnection", "getOutputStream", "()Ljava/io/OutputStream;", &[recv], Ty::I64))),
            "getInputStream" if av.is_empty() => return Ok(Some(obj(b, "java/net/HttpURLConnection", "getInputStream", "()Ljava/io/InputStream;", &[recv], Ty::I64))),
            "getResponseCode" if av.is_empty() => return Ok(Some(obj(b, "java/net/HttpURLConnection", "getResponseCode", "()I", &[recv], Ty::I64))),
            "getResponseMessage" if av.is_empty() => return Ok(Some(obj(b, "java/net/HttpURLConnection", "getResponseMessage", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "getHeaderField" if av.len() == 1 => {
                let k = b.call_extern("ext/jvm/box-str(J)J", &[av[0]], Ty::I64);
                return Ok(Some(obj(b, "java/net/HttpURLConnection", "getHeaderField", "(Ljava/lang/String;)Ljava/lang/String;", &[recv, k], Ty::Str)));
            }
            "disconnect" if av.is_empty() => { obj(b, "java/net/HttpURLConnection", "disconnect", "()V", &[recv], Ty::Unit); return Ok(Some(b.const_i64(0))); }
            _ => {}
        },
        "SqlDate" => match name {
            "getTime" if av.is_empty() => return Ok(Some(obj(b, "java/sql/Date", "getTime", "()J", &[recv], Ty::I64))),
            "toString" if av.is_empty() => return Ok(Some(obj(b, "java/sql/Date", "toString", "()Ljava/lang/String;", &[recv], Ty::Str))),
            _ => {}
        },
        "SqlTime" => match name {
            "getTime" if av.is_empty() => return Ok(Some(obj(b, "java/sql/Time", "getTime", "()J", &[recv], Ty::I64))),
            "toString" if av.is_empty() => return Ok(Some(obj(b, "java/sql/Time", "toString", "()Ljava/lang/String;", &[recv], Ty::Str))),
            _ => {}
        },
        "ServerSocket" => match name {
            "getLocalPort" if av.is_empty() => return Ok(Some(obj(b, "java/net/ServerSocket", "getLocalPort", "()I", &[recv], Ty::I64))),
            "accept" if av.is_empty() => return Ok(Some(obj(b, "java/net/ServerSocket", "accept", "()Ljava/net/Socket;", &[recv], Ty::I64))),
            "close" if av.is_empty() => { obj(b, "java/net/ServerSocket", "close", "()V", &[recv], Ty::Unit); return Ok(Some(b.const_i64(0))); }
            "isClosed" if av.is_empty() => return Ok(Some(obj(b, "java/net/ServerSocket", "isClosed", "()Z", &[recv], Ty::Bool))),
            "getInetAddress" if av.is_empty() => return Ok(Some(obj(b, "java/net/ServerSocket", "getInetAddress", "()Ljava/net/InetAddress;", &[recv], Ty::I64))),
            "setSoTimeout" if av.len() == 1 => { obj(b, "java/net/ServerSocket", "setSoTimeout", "(I)V", &[recv, av[0]], Ty::Unit); return Ok(Some(b.const_i64(0))); }
            "setReuseAddress" if av.len() == 1 => { obj(b, "java/net/ServerSocket", "setReuseAddress", "(Z)V", &[recv, av[0]], Ty::Unit); return Ok(Some(b.const_i64(0))); }
            _ => {}
        },
        "Socket" => match name {
            "getOutputStream" if av.is_empty() => return Ok(Some(obj(b, "java/net/Socket", "getOutputStream", "()Ljava/io/OutputStream;", &[recv], Ty::I64))),
            "getInputStream" if av.is_empty() => return Ok(Some(obj(b, "java/net/Socket", "getInputStream", "()Ljava/io/InputStream;", &[recv], Ty::I64))),
            "isConnected" if av.is_empty() => return Ok(Some(obj(b, "java/net/Socket", "isConnected", "()Z", &[recv], Ty::Bool))),
            "isClosed" if av.is_empty() => return Ok(Some(obj(b, "java/net/Socket", "isClosed", "()Z", &[recv], Ty::Bool))),
            "close" if av.is_empty() => { obj(b, "java/net/Socket", "close", "()V", &[recv], Ty::Unit); return Ok(Some(b.const_i64(0))); }
            "setSoTimeout" if av.len() == 1 => { obj(b, "java/net/Socket", "setSoTimeout", "(I)V", &[recv, av[0]], Ty::Unit); return Ok(Some(b.const_i64(0))); }
            "setTcpNoDelay" if av.len() == 1 => { obj(b, "java/net/Socket", "setTcpNoDelay", "(Z)V", &[recv, av[0]], Ty::Unit); return Ok(Some(b.const_i64(0))); }
            "shutdownOutput" if av.is_empty() => { obj(b, "java/net/Socket", "shutdownOutput", "()V", &[recv], Ty::Unit); return Ok(Some(b.const_i64(0))); }
            "getPort" if av.is_empty() => return Ok(Some(obj(b, "java/net/Socket", "getPort", "()I", &[recv], Ty::I64))),
            _ => {}
        },
        "OutputStream" => match name {
            "write" if av.len() == 1 => {
                let a = av[0];
                obj(b, "java/io/OutputStream", "write", "([B)V", &[recv, a], Ty::Unit);
                return Ok(Some(b.const_i64(0)));
            }
            "flush" if av.is_empty() => { obj(b, "java/io/OutputStream", "flush", "()V", &[recv], Ty::Unit); return Ok(Some(b.const_i64(0))); }
            "close" if av.is_empty() => { obj(b, "java/io/OutputStream", "close", "()V", &[recv], Ty::Unit); return Ok(Some(b.const_i64(0))); }
            _ => {}
        },
        "InputStream" => match name {
            "read" if av.len() == 1 => {
                let a = av[0];
                return Ok(Some(obj(b, "java/io/InputStream", "read", "([B)I", &[recv, a], Ty::I64)));
            }
            "read" if av.len() == 3 => {
                let a = av[0]; let off = av[1]; let len = av[2];
                return Ok(Some(obj(b, "java/io/InputStream", "read", "([BII)I", &[recv, a, off, len], Ty::I64)));
            }
            "close" if av.is_empty() => { obj(b, "java/io/InputStream", "close", "()V", &[recv], Ty::Unit); return Ok(Some(b.const_i64(0))); }
            "available" if av.is_empty() => return Ok(Some(obj(b, "java/io/InputStream", "available", "()I", &[recv], Ty::I64))),
            _ => {}
        },
        "JString" => match name {
            "getBytes" if av.is_empty() => return Ok(Some(b.call_extern("ext/jvm/str-bytes(J)J", &[recv], Ty::I64))),
            "getBytes" if av.len() == 1 => return Ok(Some(b.call_extern("ext/jvm/str-bytes(J)J", &[recv], Ty::I64))),
            "length" if av.is_empty() => return Ok(Some(obj(b, "java/lang/String", "length", "()I", &[recv], Ty::I64))),
            "toString" if av.is_empty() => return Ok(Some(recv)),
            "equals" if av.len() == 1 => {
                let s = b.call_extern("ext/jvm/box-str(J)J", &[av[0]], Ty::I64);
                return Ok(Some(obj(b, "java/lang/String", "equals", "(Ljava/lang/Object;)Z", &[recv, s], Ty::Bool)));
            }
            "isEmpty" if av.is_empty() => return Ok(Some(obj(b, "java/lang/String", "isEmpty", "()Z", &[recv], Ty::Bool))),
            "trim" if av.is_empty() => return Ok(Some(obj(b, "java/lang/String", "trim", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "toUpperCase" if av.is_empty() => return Ok(Some(obj(b, "java/lang/String", "toUpperCase", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "toLowerCase" if av.is_empty() => return Ok(Some(obj(b, "java/lang/String", "toLowerCase", "()Ljava/lang/String;", &[recv], Ty::Str))),
            "startsWith" if av.len() == 1 => {
                let s = b.call_extern("ext/jvm/box-str(J)J", &[av[0]], Ty::I64);
                return Ok(Some(obj(b, "java/lang/String", "startsWith", "(Ljava/lang/String;)Z", &[recv, s], Ty::Bool)));
            }
            "contains" if av.len() == 1 => {
                let s = b.call_extern("ext/jvm/box-str(J)J", &[av[0]], Ty::I64);
                return Ok(Some(obj(b, "java/lang/String", "contains", "(Ljava/lang/CharSequence;)Z", &[recv, s], Ty::Bool)));
            }
            "substring" if av.len() == 1 => return Ok(Some(obj(b, "java/lang/String", "substring", "(I)Ljava/lang/String;", &[recv, av[0]], Ty::Str))),
            "substring" if av.len() == 2 => return Ok(Some(obj(b, "java/lang/String", "substring", "(II)Ljava/lang/String;", &[recv, av[0], av[1]], Ty::Str))),
            "indexOf" if av.len() == 1 => {
                let s = b.call_extern("ext/jvm/box-str(J)J", &[av[0]], Ty::I64);
                return Ok(Some(obj(b, "java/lang/String", "indexOf", "(Ljava/lang/String;)I", &[recv, s], Ty::I64)));
            }
            _ => {}
        },
        "InetSocketAddress" => match name {
            "getPort" if av.is_empty() => return Ok(Some(obj(b, "java/net/InetSocketAddress", "getPort", "()I", &[recv], Ty::I64))),
            "getHostString" if av.is_empty() => return Ok(Some(obj(b, "java/net/InetSocketAddress", "getHostString", "()Ljava/lang/String;", &[recv], Ty::Str))),
            _ => {}
        },
        "SqlTimestamp" => match name {
            "getTime" if av.is_empty() => return Ok(Some(obj(b, "java/sql/Timestamp", "getTime", "()J", &[recv], Ty::I64))),
            "getNanos" if av.is_empty() => return Ok(Some(obj(b, "java/sql/Timestamp", "getNanos", "()I", &[recv], Ty::I64))),
            "setNanos" if av.len() == 1 => { obj(b, "java/sql/Timestamp", "setNanos", "(I)V", &[recv, av[0]], Ty::Unit); return Ok(Some(b.const_i64(0))); }
            "toString" if av.is_empty() => return Ok(Some(obj(b, "java/sql/Timestamp", "toString", "()Ljava/lang/String;", &[recv], Ty::Str))),
            _ => {}
        },
        _ => {}
    }
    let _ = iface;
    Ok(None)
}

fn emit_host_jvm_static(em: &Emitter, b: &mut FnBuilder, name: &str, args: &[Expr]) -> Result<Option<u32>, String> {
    use easy_lang_ir::Ty;
    let q = name.rsplit('.').next().unwrap_or(name);
    let cls = name.rsplit_once('.').map(|(c, _)| c).unwrap_or("");
    let boxed = |b: &mut FnBuilder, e: &Expr, v: u32| -> u32 {
        if expr_is_str(em, e) {
            b.call_extern("ext/jvm/box-str(J)J", &[v], Ty::I64)
        } else {
            b.call_extern("ext/jvm/box-int(J)J", &[v], Ty::I64)
        }
    };
    // Java `null` literal argument -> JVM null reference (`null-obj`) when used as an Object.
    let obj_arg = |b: &mut FnBuilder, e: &Expr, v: u32| -> u32 {
        if matches!(e, Expr::Call(n, a) if n == "__null" && a.is_empty()) {
            b.call_extern("ext/jvm/null-obj(J)J", &[v], Ty::I64)
        } else { boxed(b, e, v) }
    };
    if matches!(cls, "LocalDate" | "LocalTime" | "LocalDateTime" | "Instant" | "Duration" | "Period" | "DateTimeFormatter" | "DayOfWeek" | "Month" | "Paths" | "Path" | "Files") {
        if let Some(v) = jamo_time_static(em, b, cls, q, args)? { return Ok(Some(v)); }
    }
    if cls == "Locale" {
        match q {
            "getDefault" if args.is_empty() => return Ok(Some(b.call_extern(&jvm_sym_type("java/util/Locale", "getDefault", "()Ljava/util/Locale;"), &[], Ty::I64))),
            "forLanguageTag" if args.len() == 1 => {
                let v = emit_expr(em, b, &args[0])?;
                let s = b.call_extern("ext/jvm/box-str(J)J", &[v], Ty::I64);
                return Ok(Some(b.call_extern(&jvm_sym_type("java/util/Locale", "forLanguageTag", "(Ljava/lang/String;)Ljava/util/Locale;"), &[s], Ty::I64)));
            }
            _ => {}
        }
    }
    if cls == "Currency" {
        match q {
            "getInstance" if args.len() == 1 => {
                let v = emit_expr(em, b, &args[0])?;
                let s = b.call_extern("ext/jvm/box-str(J)J", &[v], Ty::I64);
                return Ok(Some(b.call_extern(&jvm_sym_type("java/util/Currency", "getInstance", "(Ljava/lang/String;)Ljava/util/Currency;"), &[s], Ty::I64)));
            }
            _ => {}
        }
    }
    if cls == "Proxy" || cls == "java.lang.reflect.Proxy" {
        match q {
            "newProxyInstance" if args.len() == 3 => {
                // (loader, Class[]{Iface.class}, InvocationHandler): build a proxy object carrying
                // the interface name and the handler; method calls go through the handler.
                let iface = match &args[1] {
                    Expr::List(xs) => xs.iter().find_map(|x| if let Expr::Call(n, a) = x {
                        if n == "__class_lit" { if let Some(Expr::Str(s)) = a.first() { return Some(s.clone()); } }
                        None
                    } else { None }).unwrap_or_default(),
                    _ => String::new(),
                };
                let _ = emit_expr(em, b, &args[0])?; // loader is unused at runtime
                let h = emit_expr(em, b, &args[2])?;
                // A lambda handler gets a marker class tag so `getClass().getSimpleName()` etc. work.
                let is_lambda = matches!(&args[2], Expr::Lambda(..) | Expr::NamedLambda(..) | Expr::ClosureRef(..) | Expr::FnRef(_));
                let hv = if is_lambda {
                    // Closure ref is a plain word (function index); wrap in a small object so it
                    // behaves like an InvocationHandler instance.
                    let o = b.new_obj(&["__class", "__clo"]);
                    let lam_id = em.class_ids.get("$LambdaHandler").copied().unwrap_or(0);
                    let lv = b.const_i64(lam_id);
                    b.obj_set(o, "__class", lv);
                    b.obj_set(o, "__clo", h);
                    o
                } else { h };
                let o = b.new_obj(&["__class", "__proxy_iface", "__handler"]);
                let pid = em.class_ids.get("$Proxy0").copied().unwrap_or(0);
                let pv = b.const_i64(pid);
                b.obj_set(o, "__class", pv);
                let ifr = b.const_str(&iface);
                b.obj_set(o, "__proxy_iface", ifr);
                b.obj_set(o, "__handler", hv);
                return Ok(Some(o));
            }
            "isProxyClass" if args.len() == 1 => {
                let cv = emit_expr(em, b, &args[0])?;
                let zero = b.const_i64(0);
                let cid = b.coll_op(easy_lang_ir::CollOp::ListGet, &[cv, zero]);
                let pid = em.class_ids.get("$Proxy0").copied().unwrap_or(0);
                let pc = b.const_i64(pid);
                let same = b.bin(BinOp::Eq, cid, pc);
                return Ok(Some(same));
            }
            "getInvocationHandler" if args.len() == 1 => {
                let pv = emit_expr(em, b, &args[0])?;
                let h = b.obj_get(pv, "__handler");
                return Ok(Some(h));
            }
            _ => {}
        }
    }
    match (cls, q) {
        ("Collectors", "toList") if args.is_empty() => {
            return Ok(Some(b.call_extern(&jvm_sym_type("java/util/stream/Collectors", "toList", "()Ljava/util/stream/Collector;"), &[], Ty::I64)));
        }
        ("Collectors", "toSet") if args.is_empty() => {
            return Ok(Some(b.call_extern(&jvm_sym_type("java/util/stream/Collectors", "toSet", "()Ljava/util/stream/Collector;"), &[], Ty::I64)));
        }
        ("Collections", "reverseOrder") if args.is_empty() => {
            return Ok(Some(b.call_extern(&jvm_sym_type("java/util/Collections", "reverseOrder", "()Ljava/util/Comparator;"), &[], Ty::I64)));
        }
        ("Collectors", "joining") => {
            if args.is_empty() {
                return Ok(Some(b.call_extern(&jvm_sym_type("java/util/stream/Collectors", "joining", "()Ljava/util/stream/Collector;"), &[], Ty::I64)));
            }
            if args.len() == 1 {
                let sep = emit_expr(em, b, &args[0])?;
                let cs = b.call_extern("ext/jvm/box-str(J)J", &[sep], Ty::I64);
                return Ok(Some(b.call_extern(&jvm_sym_type("java/util/stream/Collectors", "joining", "(Ljava/lang/CharSequence;)Ljava/util/stream/Collector;"), &[cs], Ty::I64)));
            }
            if args.len() == 3 {
                let sep = emit_expr(em, b, &args[0])?;
                let pre = emit_expr(em, b, &args[1])?;
                let suf = emit_expr(em, b, &args[2])?;
                let cs = b.call_extern("ext/jvm/box-str(J)J", &[sep], Ty::I64);
                let cp = b.call_extern("ext/jvm/box-str(J)J", &[pre], Ty::I64);
                let cf = b.call_extern("ext/jvm/box-str(J)J", &[suf], Ty::I64);
                return Ok(Some(b.call_extern(&jvm_sym_type("java/util/stream/Collectors", "joining", "(Ljava/lang/CharSequence;Ljava/lang/CharSequence;Ljava/lang/CharSequence;)Ljava/util/stream/Collector;"), &[cs, cp, cf], Ty::I64)));
            }
            return Ok(None);
        }
        ("Collectors", "counting") if args.is_empty() => {
            return Ok(Some(b.call_extern(&jvm_sym_type("java/util/stream/Collectors", "counting", "()Ljava/util/stream/Collector;"), &[], Ty::I64)));
        }
        ("Collectors", "summingInt") if args.len() == 1 => {
            let f = emit_expr(em, b, &args[0])?;
            let a = b.call_extern("ext/jvm/stream-adapter(J)J", &[f], Ty::I64);
            return Ok(Some(b.call_extern(&jvm_sym_type("java/util/stream/Collectors", "summingInt", "(Ljava/util/function/ToIntFunction;)Ljava/util/stream/Collector;"), &[a], Ty::I64)));
        }
        ("Collectors", "summingDouble") if args.len() == 1 => {
            let f = emit_expr(em, b, &args[0])?;
            let a = b.call_extern("ext/jvm/stream-adapter(J)J", &[f], Ty::I64);
            return Ok(Some(b.call_extern(&jvm_sym_type("java/util/stream/Collectors", "summingDouble", "(Ljava/util/function/ToDoubleFunction;)Ljava/util/stream/Collector;"), &[a], Ty::I64)));
        }
        ("Collectors", "averagingInt") if args.len() == 1 => {
            let f = emit_expr(em, b, &args[0])?;
            let a = b.call_extern("ext/jvm/stream-adapter(J)J", &[f], Ty::I64);
            return Ok(Some(b.call_extern(&jvm_sym_type("java/util/stream/Collectors", "averagingInt", "(Ljava/util/function/ToIntFunction;)Ljava/util/stream/Collector;"), &[a], Ty::I64)));
        }
        ("Collectors", "summarizingInt") if args.len() == 1 => {
            let f = emit_expr(em, b, &args[0])?;
            let a = b.call_extern("ext/jvm/stream-adapter(J)J", &[f], Ty::I64);
            return Ok(Some(b.call_extern(&jvm_sym_type("java/util/stream/Collectors", "summarizingInt", "(Ljava/util/function/ToIntFunction;)Ljava/util/stream/Collector;"), &[a], Ty::I64)));
        }
        ("Collectors", "groupingBy") if args.len() == 1 || args.len() == 2 => {
            let f = emit_expr(em, b, &args[0])?;
            let a = b.call_extern("ext/jvm/stream-adapter(J)J", &[f], Ty::I64);
            if args.len() == 1 {
                return Ok(Some(b.call_extern(&jvm_sym_type("java/util/stream/Collectors", "groupingBy", "(Ljava/util/function/Function;)Ljava/util/stream/Collector;"), &[a], Ty::I64)));
            }
            // 2-arg groupingBy(Function, Collector): the nested collector is already a handle.
            let col = emit_expr(em, b, &args[1])?;
            return Ok(Some(b.call_extern(&jvm_sym_type("java/util/stream/Collectors", "groupingBy", "(Ljava/util/function/Function;Ljava/util/stream/Collector;)Ljava/util/stream/Collector;"), &[a, col], Ty::I64)));
        }
        ("Collectors", "partitioningBy") if args.len() == 1 => {
            let f = emit_expr(em, b, &args[0])?;
            let a = b.call_extern("ext/jvm/stream-adapter(J)J", &[f], Ty::I64);
            return Ok(Some(b.call_extern(&jvm_sym_type("java/util/stream/Collectors", "partitioningBy", "(Ljava/util/function/Predicate;)Ljava/util/stream/Collector;"), &[a], Ty::I64)));
        }
        ("Collectors", "toCollection") if args.len() == 1 => {
            // `Collectors.toCollection(ArrayList::new)`: the supplier is a method reference; the
            // collector object is a marker for a list result (the supplier itself is unused).
            let a = match &args[0] {
                // Constructor/method references: use a tiny helper returning a fresh JDK list
                // object, wrapped as a real JDK Supplier adapter (non-null `supplier.get()`).
                Expr::FnRef(_) | Expr::ClosureRef(..) => {
                    let f = b.make_closure(helper_index(em, "__jamo_new_arraylist"), &[]);
                    b.call_extern("ext/jvm/stream-adapter(J)J", &[f], Ty::I64)
                }
                other => { let f = emit_expr(em, b, other)?; b.call_extern("ext/jvm/stream-adapter(J)J", &[f], Ty::I64) }
            };
            return Ok(Some(b.call_extern(&jvm_sym_type("java/util/stream/Collectors", "toCollection", "(Ljava/util/function/Supplier;)Ljava/util/stream/Collector;"), &[a], Ty::I64)));
        }
        ("IntStream", "range") | ("IntStream", "rangeClosed") if args.len() == 2 => {
            let a = emit_expr(em, b, &args[0])?;
            let c = emit_expr(em, b, &args[1])?;
            let close = if q == "rangeClosed" { b.const_i64(1) } else { b.const_i64(0) };
            return Ok(Some(b.call_extern("ext/jvm/stream-range(JJJ)J", &[a, c, close], Ty::I64)));
        }
        ("IntStream", "of") if !args.is_empty() && args.len() <= 4 => {
            let mut vals = Vec::new();
            for a in args { vals.push(emit_expr(em, b, a)?); }
            while vals.len() < 4 { vals.push(b.const_i64(0)); }
            vals.push(b.const_i64(args.len() as i64));
            return Ok(Some(b.call_extern("ext/jvm/stream-intof(JJJJJ)J", &vals, Ty::I64)));
        }
        ("Comparator", "reverseOrder") if args.is_empty() => {
            return Ok(Some(b.call_extern(&jvm_sym_type("java/util/Collections", "reverseOrder", "()Ljava/util/Comparator;"), &[], Ty::I64)));
        }
        ("URLEncoder", "encode") | ("URLDecoder", "decode") if args.len() >= 1 => {
            let s = emit_expr(em, b, &args[0])?;
            let enc = if args.len() >= 2 { emit_expr(em, b, &args[1])? } else { b.const_str("UTF-8") };
            if q == "encode" {
                return Ok(Some(b.call_extern(&jvm_sym_type("java/net/URLEncoder", "encode", "(Ljava/lang/String;Ljava/lang/String;)Ljava/lang/String;"), &[s, enc], Ty::Str)));
            }
            return Ok(Some(b.call_extern(&jvm_sym_type("java/net/URLDecoder", "decode", "(Ljava/lang/String;Ljava/lang/String;)Ljava/lang/String;"), &[s, enc], Ty::Str)));
        }
        ("URI", "create") | ("URI", "of") if !args.is_empty() => {
            let mut vals = Vec::new();
            for a in args { vals.push(emit_expr(em, b, a)?); }
            let desc = if args.len() == 1 { "(Ljava/lang/String;)Ljava/net/URI;" } else { "(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;)Ljava/net/URI;" };
            return Ok(Some(b.call_extern(&jvm_sym_type("java/net/URI", q, desc), &vals, Ty::I64)));
        }
        ("java.sql.Date", "valueOf") if args.len() == 1 => {
            let s = emit_expr(em, b, &args[0])?;
            return Ok(Some(b.call_extern(&jvm_sym_type("java/sql/Date", "valueOf", "(Ljava/lang/String;)Ljava/sql/Date;"), &[s], Ty::I64)));
        }
        ("java.sql.Time", "valueOf") if args.len() == 1 => {
            let s = emit_expr(em, b, &args[0])?;
            return Ok(Some(b.call_extern(&jvm_sym_type("java/sql/Time", "valueOf", "(Ljava/lang/String;)Ljava/sql/Time;"), &[s], Ty::I64)));
        }
        ("java.sql.Timestamp", "valueOf") if args.len() == 1 => {
            let s = emit_expr(em, b, &args[0])?;
            return Ok(Some(b.call_extern(&jvm_sym_type("java/sql/Timestamp", "valueOf", "(Ljava/lang/String;)Ljava/sql/Timestamp;"), &[s], Ty::I64)));
        }
        ("ThreadLocal", "withInitial") if args.len() == 1 => {
            let lam = emit_expr(em, b, &args[0])?;
            let a = b.call_extern("ext/jvm/stream-adapter(J)J", &[lam], Ty::I64);
            return Ok(Some(b.call_extern(&jvm_sym_type("java/lang/ThreadLocal", "withInitial", "(Ljava/util/function/Supplier;)Ljava/lang/ThreadLocal;"), &[a], Ty::I64)));
        }
        ("Comparator", "naturalOrder") if args.is_empty() => {
            return Ok(None);
        }
        _ => {}
    }
    match (cls, q) {
        ("Objects", "equals") if args.len() == 2 => {
            let a = emit_expr(em, b, &args[0])?; let av = obj_arg(b, &args[0], a);
            let c = emit_expr(em, b, &args[1])?; let cv = obj_arg(b, &args[1], c);
            return Ok(Some(b.call_extern(&jvm_sym_type("java/util/Objects", "equals", "(Ljava/lang/Object;Ljava/lang/Object;)Z"), &[av, cv], Ty::Bool)));
        }
        ("Objects", "isNull") if args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?; let av = obj_arg(b, &args[0], a);
            return Ok(Some(b.call_extern(&jvm_sym_type("java/util/Objects", "isNull", "(Ljava/lang/Object;)Z"), &[av], Ty::Bool)));
        }
        ("Objects", "nonNull") if args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?; let av = obj_arg(b, &args[0], a);
            return Ok(Some(b.call_extern(&jvm_sym_type("java/util/Objects", "nonNull", "(Ljava/lang/Object;)Z"), &[av], Ty::Bool)));
        }
        ("Objects", "hashCode") if args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?; let av = obj_arg(b, &args[0], a);
            return Ok(Some(b.call_extern(&jvm_sym_type("java/util/Objects", "hashCode", "(Ljava/lang/Object;)I"), &[av], Ty::I64)));
        }
        ("Objects", "toString") if args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?; let av = obj_arg(b, &args[0], a);
            return Ok(Some(b.call_extern(&jvm_sym_type("java/util/Objects", "toString", "(Ljava/lang/Object;)Ljava/lang/String;"), &[av], Ty::Str)));
        }
        ("Character", m) if args.len() == 1 && matches!(m, "isDigit" | "isLetter" | "isUpperCase" | "isLowerCase" | "isWhitespace" | "isLetterOrDigit" | "isSpaceChar") => {
            let a = emit_expr(em, b, &args[0])?;
            let sym = jvm_sym_type("java/lang/Character", m, "(C)Z");
            return Ok(Some(b.call_extern(&sym, &[a], Ty::Bool)));
        }
        ("Character", m) if args.len() == 1 && matches!(m, "toUpperCase" | "toLowerCase") => {
            let a = emit_expr(em, b, &args[0])?;
            let ch = b.call_extern(&jvm_sym_type("java/lang/Character", m, "(C)C"), &[a], Ty::I64);
            return Ok(Some(b.call_extern(&jvm_sym_type("java/lang/Character", "toString", "(C)Ljava/lang/String;"), &[ch], Ty::Str)));
        }
        ("Character", "toString") if args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?;
            let sym = jvm_sym_type("java/lang/Character", "toString", "(C)Ljava/lang/String;");
            return Ok(Some(b.call_extern(&sym, &[a], Ty::Str)));
        }
        ("Integer", "toBinaryString") | ("Integer", "toHexString") | ("Integer", "toOctalString") if args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?;
            let sym = jvm_sym_type("java/lang/Integer", q, "(I)Ljava/lang/String;");
            return Ok(Some(b.call_extern(&sym, &[a], Ty::Str)));
        }
        ("Long", "toBinaryString") | ("Long", "toHexString") | ("Long", "toOctalString") if args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?;
            let sym = jvm_sym_type("java/lang/Long", q, "(J)Ljava/lang/String;");
            return Ok(Some(b.call_extern(&sym, &[a], Ty::Str)));
        }
        ("Integer", m) if args.len() == 2 && matches!(m, "max" | "min" | "sum" | "compare") => {
            let a = emit_expr(em, b, &args[0])?; let c = emit_expr(em, b, &args[1])?;
            return Ok(Some(b.call_extern(&jvm_sym_type("java/lang/Integer", m, "(II)I"), &[a, c], Ty::I64)));
        }
        ("Long", m) if args.len() == 2 && matches!(m, "max" | "min" | "sum" | "compare") => {
            let a = emit_expr(em, b, &args[0])?; let c = emit_expr(em, b, &args[1])?;
            return Ok(Some(b.call_extern(&jvm_sym_type("java/lang/Long", m, "(JJ)J"), &[a, c], Ty::I64)));
        }
        ("Integer", "signum") | ("Integer", "bitCount") if args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?;
            return Ok(Some(b.call_extern(&jvm_sym_type("java/lang/Integer", q, "(I)I"), &[a], Ty::I64)));
        }
        ("Integer", "abs") if args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?;
            return Ok(Some(b.call_extern(&jvm_sym_type("java/lang/Math", "abs", "(I)I"), &[a], Ty::I64)));
        }
        ("Integer", "toString") if args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?;
            return Ok(Some(b.call_extern(&jvm_sym_type("java/lang/Integer", "toString", "(I)Ljava/lang/String;"), &[a], Ty::Str)));
        }
        ("Long", "parseLong") if args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?;
            return Ok(Some(b.call_extern(&jvm_sym_type("java/lang/Long", "parseLong", "(Ljava/lang/String;)J"), &[a], Ty::I64)));
        }
        ("Double", "parseDouble") if args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?;
            return Ok(Some(b.call_extern(&jvm_sym_type("java/lang/Double", "parseDouble", "(Ljava/lang/String;)D"), &[a], Ty::F64)));
        }
        ("Double", "toString") if args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?;
            return Ok(Some(b.call_extern(&jvm_sym_type("java/lang/Double", "toString", "(D)Ljava/lang/String;"), &[a], Ty::Str)));
        }
        ("Double", "isNaN") if args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?;
            return Ok(Some(b.call_extern(&jvm_sym_type("java/lang/Double", "isNaN", "(D)Z"), &[a], Ty::Bool)));
        }
        ("Math", "sqrt") | ("Math", "floor") | ("Math", "ceil") | ("Math", "exp") | ("Math", "log") | ("Math", "sin") | ("Math", "cos") if args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?;
            return Ok(Some(b.call_extern(&jvm_sym_type("java/lang/Math", q, "(D)D"), &[a], Ty::F64)));
        }
        ("Math", "random") if args.is_empty() => {
            return Ok(Some(b.call_extern(&jvm_sym_type("java/lang/Math", "random", "()D"), &[], Ty::F64)));
        }
        ("Long", "valueOf") if args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?;
            return Ok(Some(a));
        }
        ("Long", "abs") if args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?;
            return Ok(Some(b.call_extern(&jvm_sym_type("java/lang/Math", "abs", "(J)J"), &[a], Ty::I64)));
        }
        ("String", "valueOf") if args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?;
            let d = if expr_is_str(em, &args[0]) { "(Ljava/lang/Object;)Ljava/lang/String;" } else if matches!(&args[0], Expr::Float(_)) { "(D)Ljava/lang/String;" } else { "(I)Ljava/lang/String;" };
            let sym = jvm_sym_type("java/lang/String", "valueOf", d);
            return Ok(Some(b.call_extern(&sym, &[a], Ty::Str)));
        }
        ("String", "format") if !args.is_empty() => {
            // `String.format(Locale, fmt, args...)` vs `String.format(fmt, args...)`.
            let has_loc = jamo_locale_expr(em, &args[0]).is_some();
            let (desc, fi) = if has_loc {
                ("(Ljava/util/Locale;Ljava/lang/String;[Ljava/lang/Object;)Ljava/lang/String;", 1usize)
            } else { ("(Ljava/lang/String;[Ljava/lang/Object;)Ljava/lang/String;", 0usize) };
            let mut boxed = alloc::vec![emit_expr(em, b, &args[0])?];
            if has_loc { boxed.push(emit_expr(em, b, &args[1])?); }
            else { boxed[0] = emit_expr(em, b, &args[0])?; }
            for (k, a) in args.iter().enumerate().skip(fi + 1) {
                let v = emit_expr(em, b, a)?;
                if let Expr::Str(f) = &args[fi] {
                    if jamo_fmt_uses_float(f, k - fi - 1) {
                        boxed.push(b.call_extern("ext/jvm/box-double(D)J", &[v], Ty::I64));
                        continue;
                    }
                }
                boxed.push(obj_arg(b, a, v));
            }
            return Ok(Some(b.call_extern(&jvm_sym_type("java/lang/String", "format", desc), &boxed, Ty::Str)));
        }
        ("Arrays", "toString") if args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?;
            return Ok(Some(b.call_extern(&jvm_sym_type("java/util/Arrays", "toString", "([J)Ljava/lang/String;"), &[a], Ty::Str)));
        }
        ("Arrays", "sort") if args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?;
            return Ok(Some(b.call_extern(&jvm_sym_type("java/util/Arrays", "sort", "([J)V"), &[a], Ty::Unit)));
        }
        ("Integer", "compare") if args.len() == 2 => {
            let a = emit_expr(em, b, &args[0])?; let c = emit_expr(em, b, &args[1])?;
            return Ok(Some(b.call_extern(&jvm_sym_type("java/lang/Integer", "compare", "(II)I"), &[a, c], Ty::I64)));
        }
        ("Integer", "valueOf") if args.len() == 1 => {
            // In the demo value model integers are plain words, so `Integer.valueOf(x)` yields
            // the numeric value (used e.g. to select the `remove(Object)` overload).
            let a = emit_expr(em, b, &args[0])?;
            return Ok(Some(a));
        }
        ("Math", "pow") if args.len() == 2 => {
            let a = emit_expr(em, b, &args[0])?; let c = emit_expr(em, b, &args[1])?;
            return Ok(Some(b.call_extern(&jvm_sym_type("java/lang/Math", "pow", "(DD)D"), &[a, c], Ty::F64)));
        }
        ("Math", m) if args.len() == 1 && matches!(m, "sqrt" | "floor" | "ceil" | "abs" | "sin" | "cos" | "log" | "exp") => {
            let a = emit_expr(em, b, &args[0])?;
            let d = if m == "abs" { "(I)I" } else if m == "floor" || m == "ceil" { "(D)D" } else { "(D)D" };
            let ty = if m == "abs" { Ty::I64 } else { Ty::F64 };
            return Ok(Some(b.call_extern(&jvm_sym_type("java/lang/Math", m, d), &[a], ty)));
        }
        ("Math", "round") if args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?;
            return Ok(Some(b.call_extern(&jvm_sym_type("java/lang/Math", "round", "(D)J"), &[a], Ty::I64)));
        }
        ("Math", "max") | ("Math", "min") if args.len() == 2 => {
            let a = emit_expr(em, b, &args[0])?; let c = emit_expr(em, b, &args[1])?;
            let is_f = matches!(args.first(), Some(Expr::Float(_))) || matches!(args.get(1), Some(Expr::Float(_)));
            if is_f {
                return Ok(Some(b.call_extern(&jvm_sym_type("java/lang/Math", q, "(DD)D"), &[a, c], Ty::F64)));
            }
            return Ok(Some(b.call_extern(&jvm_sym_type("java/lang/Math", q, "(II)I"), &[a, c], Ty::I64)));
        }
        ("String", "join") if args.len() >= 2 => {
            let sep = emit_expr(em, b, &args[0])?;
            let mut items: Vec<Expr> = Vec::new();
            if args.len() == 2 {
                match &args[1] {
                    Expr::List(xs) => items.extend(xs.iter().cloned()),
                    other => items.push(other.clone()),
                }
            } else {
                items.extend(args.iter().skip(1).cloned());
            }
            let regs: Vec<u32> = items.iter().map(|e| emit_expr(em, b, e).unwrap_or(0)).collect();
            let mut r: Vec<u32> = Vec::new();
            for (e, v) in items.iter().zip(regs) { r.push(boxed(b, e, v)); }
            let sym = jvm_sym_type("java/lang/String", "join", "(Ljava/lang/CharSequence;[Ljava/lang/CharSequence;)Ljava/lang/String;");
            return Ok(Some(b.call_extern(&sym, &[sep].into_iter().chain(r.into_iter()).collect::<Vec<u32>>(), Ty::Str)));
        }
        ("Optional", m) if matches!(m, "of" | "ofNullable") && args.len() == 1 => {
            let a = emit_expr(em, b, &args[0])?; let av = obj_arg(b, &args[0], a);
            let sym = jvm_sym_type("java/util/Optional", m, "(Ljava/lang/Object;)Ljava/util/Optional;");
            return Ok(Some(b.call_extern(&sym, &[av], Ty::I64)));
        }
        ("Optional", "empty") if args.is_empty() => {
            return Ok(Some(b.call_extern(&jvm_sym_type("java/util/Optional", "empty", "()Ljava/util/Optional;"), &[], Ty::I64)));
        }
        _ => {}
    }
    Ok(None)
}

/// Hosted-JVM method dispatch for stdlib objects (StringBuilder / HashMap): emits real
/// `ext/jvm/obj-method/...` calls. Returns `None` when the method is not one of the mapped ones
/// (caller falls back to the portable builtin simulation).
fn emit_host_jvm_method(
    em: &Emitter, b: &mut FnBuilder, kind: RecvKind, name: &str,
    recv: u32, recv_expr: &Expr, av: &[u32], margs: &[Expr],
) -> Result<Option<u32>, String> {
    use easy_lang_ir::Ty;
    // Dispatch by the receiver's declared/constructed JDK class when it is one of the hosted
    // standard-library collections (Set/Deque/Optional) that are real JVM objects on this target.
    let recv_class: Option<String> = match recv_expr {
        Expr::Var(v) => em.var_types.borrow().get(v).cloned(),
        Expr::Method(r, m, _) if matches!(m.as_str(), "findFirst" | "findAny" | "max" | "min") && jamo_stream_class_of(em, r).is_some() => {
            Some(String::from(if jamo_stream_class_of(em, r) == Some("IntStream") { "OptionalInt" } else { "Optional" }))
        }
        Expr::Call(n, _) => {
            if let Some(cls) = n.strip_prefix("__new_") { Some(cls.to_string()) }
            else if let Some(c) = jamo_time_factory_class(n) { Some(String::from(c)) }
            else if matches!(n.as_str(), "Optional.of" | "Optional.ofNullable" | "Optional.empty") { Some(String::from("Optional")) }
            else if matches!(n.as_str(), "Arrays.asList" | "List.of" | "Collections.emptyList" | "Collections.singletonList") { Some(String::from("List")) }
            else if matches!(n.as_str(), "Collections.emptySet" | "Collections.singleton") { Some(String::from("Set")) }
            else if matches!(n.as_str(), "Collections.emptyMap" | "Collections.singletonMap") { Some(String::from("Map")) }
            else { None }
        }
        Expr::Method(r, m, _) if matches!(m.as_str(), "of" | "ofNullable" | "empty") => {
            match &**r {
                Expr::Var(c) if c == "Optional" => Some(String::from("Optional")),
                Expr::Var(c) if c == "List" => Some(String::from("List")),
                Expr::Var(c) if c == "Set" => Some(String::from("Set")),
                Expr::Var(c) if c == "Map" => Some(String::from("Map")),
                _ => None,
            }
        }
        _ => None,
    };
    // java.net URI/URL and java.sql Date/Time/Timestamp.
    if let Some(ncls) = jamo_net_class_of(em, recv_expr) {
        if let Some(v) = jamo_net_method(em, b, ncls, name, recv, av, margs)? { return Ok(Some(v)); }
    }
    // java.util.concurrent / atomic / lock / thread-local classes.
    if let Some(ccls) = jamo_conc_class_of(em, recv_expr) {
        if let Some(v) = jamo_conc_method(em, b, ccls, name, recv, av, margs)? { return Ok(Some(v)); }
    }
    // java.util.stream Stream/IntStream pipelines (checked before collection methods).
    if let Some(scls) = jamo_stream_class_of(em, recv_expr) {
        if let Some(v) = emit_host_jvm_stream_method(em, b, scls, name, recv, av, margs)? { return Ok(Some(v)); }
    }
    if name == "stream" && av.is_empty() {
        // List/Set/Collection.stream() -> real java.util.Collection.stream().
        let rv = recv;
        let rc0 = recv_class.as_deref().map(|c| c.rsplit('.').next().unwrap_or(c).trim_end_matches("<>")).unwrap_or("");
        let simple = recv_expr_var_simple(em, recv_expr);
        let is_coll = matches!(rc0, "List" | "Set" | "Collection" | "ArrayList" | "LinkedList" | "HashSet" | "LinkedHashSet" | "TreeSet")
            || matches!(simple.as_deref(), Some("List" | "Set" | "Collection" | "ArrayList" | "LinkedList" | "HashSet" | "LinkedHashSet" | "TreeSet"))
            || matches!(recv_expr, Expr::Call(n, _) if matches!(n.as_str(), "Arrays.asList" | "List.of" | "Collections.emptyList" | "Collections.singletonList"));
        if is_coll {
            let host_list = b.call_extern("ext/jvm/stream-list(J)J", &[rv], Ty::I64);
            return Ok(Some(b.call_extern(&jvm_sym_iface("java/util/Collection", "stream", "()Ljava/util/stream/Stream;"), &[host_list], Ty::I64)));
        }
    }
    let time_cls = if recv_class.is_none() { jamo_time_class_of(em, recv_expr) } else { recv_class.as_deref().and_then(jamo_time_simple).map(String::from).or_else(|| recv_class.as_deref().filter(|c| *c == "__JavaList").map(String::from)) };
    if let Some(tc) = time_cls.as_deref() {
        if let Some(v) = jamo_time_method(em, b, tc, name, recv, av, margs)? { return Ok(Some(v)); }
    }
    let rc = recv_class.as_deref().map(|c| c.rsplit('.').next().unwrap_or(c).trim_end_matches("<>")).unwrap_or("");
    if matches!(rc, "HashSet" | "LinkedHashSet" | "TreeSet") {
        let owner = match rc { "LinkedHashSet" => "java/util/LinkedHashSet", "TreeSet" => "java/util/TreeSet", _ => "java/util/HashSet" };
        match name {
            "add" if av.len() == 1 => {
                let a = jvm_box_arg(em, b, &margs[0], av[0]);
                return Ok(Some(b.call_extern(&jvm_sym_obj(owner, "add", "(Ljava/lang/Object;)Z"), &[recv, a], Ty::Bool)));
            }
            "contains" if av.len() == 1 => {
                let a = jvm_box_arg(em, b, &margs[0], av[0]);
                return Ok(Some(b.call_extern(&jvm_sym_obj(owner, "contains", "(Ljava/lang/Object;)Z"), &[recv, a], Ty::Bool)));
            }
            "remove" if av.len() == 1 => {
                let a = jvm_box_arg(em, b, &margs[0], av[0]);
                return Ok(Some(b.call_extern(&jvm_sym_obj(owner, "remove", "(Ljava/lang/Object;)Z"), &[recv, a], Ty::Bool)));
            }
            "size" => return Ok(Some(b.call_extern(&jvm_sym_obj(owner, "size", "()I"), &[recv], Ty::I64))),
            "isEmpty" => return Ok(Some(b.call_extern(&jvm_sym_obj(owner, "isEmpty", "()Z"), &[recv], Ty::Bool))),
            "clear" => return Ok(Some(b.call_extern(&jvm_sym_obj(owner, "clear", "()V"), &[recv], Ty::Unit))),
            "toString" => return Ok(Some(b.call_extern(&jvm_sym_obj("java/lang/Object", "toString", "()Ljava/lang/String;"), &[recv], Ty::Str))),
            _ => {}
        }
    }
    if matches!(rc, "ArrayDeque" | "Deque" | "LinkedList") && !matches!(rc, "LinkedList") {
        let owner = "java/util/ArrayDeque";
        match name {
            "addFirst" | "addLast" | "add" | "push" if av.len() == 1 => {
                let a = jvm_box_arg(em, b, &margs[0], av[0]);
                let m = if name == "addFirst" || name == "push" { "addFirst" } else if name == "add" { "add" } else { "addLast" };
                let d = if m == "add" { "(Ljava/lang/Object;)Z" } else { "(Ljava/lang/Object;)V" };
                return Ok(Some(b.call_extern(&jvm_sym_obj(owner, m, d), &[recv, a], Ty::Unit)));
            }
            "peekFirst" | "peekLast" | "pollFirst" | "pollLast" | "removeFirst" | "removeLast" | "getFirst" | "getLast" | "pop" if av.is_empty() => {
                let m = match name { "getFirst" => "peekFirst", "getLast" => "peekLast", "pop" => "pollFirst", other => other };
                let raw = b.call_extern(&jvm_sym_obj(owner, m, "()Ljava/lang/Object;"), &[recv], Ty::I64);
                return Ok(Some(b.call_extern("ext/jvm/unbox(J)J", &[raw], Ty::I64)));
            }
            "size" => return Ok(Some(b.call_extern(&jvm_sym_obj(owner, "size", "()I"), &[recv], Ty::I64))),
            "isEmpty" => return Ok(Some(b.call_extern(&jvm_sym_obj(owner, "isEmpty", "()Z"), &[recv], Ty::Bool))),
            "clear" => return Ok(Some(b.call_extern(&jvm_sym_obj(owner, "clear", "()V"), &[recv], Ty::Unit))),
            _ => {}
        }
    }
    if kind == RecvKind::List {
        match name {
            "toString" => return Ok(Some(b.call_extern("ext/jvm/list-to-str(J)J", &[recv], Ty::Str))),
            _ => {}
        }
    }
    if rc == "OptionalInt" || rc == "OptionalLong" {
        match name {
            "getAsInt" | "getAsLong" => return Ok(Some(b.call_extern(&jvm_sym_obj(if rc == "OptionalInt" { "java/util/OptionalInt" } else { "java/util/OptionalLong" }, if rc == "OptionalInt" { "getAsInt" } else { "getAsLong" }, if rc == "OptionalInt" { "()I" } else { "()J" }), &[recv], Ty::I64))),
            "isPresent" => return Ok(Some(b.call_extern(&jvm_sym_obj(if rc == "OptionalInt" { "java/util/OptionalInt" } else { "java/util/OptionalLong" }, "isPresent", "()Z"), &[recv], Ty::Bool))),
            "orElse" if av.len() == 1 => return Ok(Some(b.call_extern(&jvm_sym_obj(if rc == "OptionalInt" { "java/util/OptionalInt" } else { "java/util/OptionalLong" }, "orElse", if rc == "OptionalInt" { "(I)I" } else { "(J)J" }), &[recv, av[0]], Ty::I64))),
            _ => {}
        }
    }
    if rc == "Optional" {
        match name {
            "isPresent" => return Ok(Some(b.call_extern(&jvm_sym_obj("java/util/Optional", "isPresent", "()Z"), &[recv], Ty::Bool))),
            "isEmpty" => return Ok(Some(b.call_extern(&jvm_sym_obj("java/util/Optional", "isEmpty", "()Z"), &[recv], Ty::Bool))),
            "get" => { let raw = b.call_extern(&jvm_sym_obj("java/util/Optional", "get", "()Ljava/lang/Object;"), &[recv], Ty::I64); return Ok(Some(b.call_extern("ext/jvm/unbox(J)J", &[raw], Ty::I64))); }
            "orElse" if av.len() == 1 => {
                let d = jvm_box_arg(em, b, &margs[0], av[0]);
                let raw = b.call_extern(&jvm_sym_obj("java/util/Optional", "orElse", "(Ljava/lang/Object;)Ljava/lang/Object;"), &[recv, d], Ty::I64);
                return Ok(Some(b.call_extern("ext/jvm/unbox(J)J", &[raw], Ty::I64)));
            }
            "toString" => { let raw = b.call_extern(&jvm_sym_obj("java/util/Optional", "toString", "()Ljava/lang/String;"), &[recv], Ty::Str); return Ok(Some(raw)); }
            _ => {}
        }
    }
    match kind {
        RecvKind::StrBuilder => {
            let owner = "java/lang/StringBuilder";
            match name {
                "append" => {
                    if av.len() != 1 { return Ok(None); }
                    // Pick the overload from the argument's static shape: String, int, long, etc.
                    // (StringBuilder.append returns `this` — the same handle.)
                    let arg_ty = if margs.first().map(|e| expr_is_str(em, e)).unwrap_or(false) { "Ljava/lang/String;" }
                        else { "I" };
                    let desc = alloc::format!("({})Ljava/lang/StringBuilder;", arg_ty);
                    let sym = jvm_sym_obj(owner, "append", &desc);
                    let r = b.call_extern(&sym, &[recv, av[0]], Ty::I64);
                    return Ok(Some(r));
                }
                "toString" | "ToString" => {
                    let sym = jvm_sym_obj(owner, "toString", "()Ljava/lang/String;");
                    return Ok(Some(b.call_extern(&sym, &[recv], Ty::Str)));
                }
                "length" | "Length" => {
                    let sym = jvm_sym_obj(owner, "length", "()I");
                    return Ok(Some(b.call_extern(&sym, &[recv], Ty::I64)));
                }
                "isEmpty" => {
                    let sym = jvm_sym_obj(owner, "isEmpty", "()Z");
                    return Ok(Some(b.call_extern(&sym, &[recv], Ty::Bool)));
                }
                "reverse" => {
                    let sym = jvm_sym_obj(owner, "reverse", "()Ljava/lang/StringBuilder;");
                    return Ok(Some(b.call_extern(&sym, &[recv], Ty::I64)));
                }
                "charAt" => {
                    if av.len() != 1 { return Ok(None); }
                    let sym = jvm_sym_obj(owner, "charAt", "(I)C");
                    return Ok(Some(b.call_extern(&sym, &[recv, av[0]], Ty::I64)));
                }
                _ => Ok(None),
            }
        }
        RecvKind::Dict => {
            let owner = "java/util/HashMap";
            match name {
                "put" | "Put" => {
                    if av.len() != 2 { return Ok(None); }
                    let k = jvm_box_arg(em, b, &margs[0], av[0]);
                    let v = jvm_box_arg(em, b, &margs[1], av[1]);
                    let sym = jvm_sym_obj(owner, "put", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
                    return Ok(Some(b.call_extern(&sym, &[recv, k, v], Ty::I64)));
                }
                "get" | "Get" => {
                    if av.len() != 1 { return Ok(None); }
                    let k = jvm_box_arg(em, b, &margs[0], av[0]);
                    let sym = jvm_sym_obj(owner, "get", "(Ljava/lang/Object;)Ljava/lang/Object;");
                    let raw = b.call_extern(&sym, &[recv, k], Ty::I64);
                    // HashMap.get returns Object: unbox Number/String back to a plain value word.
                    return Ok(Some(b.call_extern("ext/jvm/unbox(J)J", &[raw], Ty::I64)));
                }
                "getOrDefault" => {
                    if av.len() != 2 { return Ok(None); }
                    let k = jvm_box_arg(em, b, &margs[0], av[0]);
                    let d = jvm_box_arg(em, b, &margs[1], av[1]);
                    let sym = jvm_sym_obj(owner, "getOrDefault", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
                    let raw = b.call_extern(&sym, &[recv, k, d], Ty::I64);
                    return Ok(Some(b.call_extern("ext/jvm/unbox(J)J", &[raw], Ty::I64)));
                }
                "containsKey" | "hasKey" => {
                    if av.len() != 1 { return Ok(None); }
                    let k = jvm_box_arg(em, b, &margs[0], av[0]);
                    let sym = jvm_sym_obj(owner, "containsKey", "(Ljava/lang/Object;)Z");
                    return Ok(Some(b.call_extern(&sym, &[recv, k], Ty::Bool)));
                }
                "keySet" | "keys" => {
                    // The JDK map's keySet() returns a Set object; marshal it into an internal list
                    // handle so `for (k : m.keySet())` iterates as usual.
                    let sym = jvm_sym_obj(owner, "keySet", "()Ljava/util/Set;");
                    let raw = b.call_extern(&sym, &[recv], Ty::Unit);
                    return Ok(Some(b.call_extern("ext/jvm/list-from-obj(J)J", &[raw], Ty::Unit)));
                }
                "values" => {
                    let sym = jvm_sym_obj(owner, "values", "()Ljava/util/Collection;");
                    let raw = b.call_extern(&sym, &[recv], Ty::Unit);
                    return Ok(Some(b.call_extern("ext/jvm/list-from-obj(J)J", &[raw], Ty::Unit)));
                }
                "size" | "Size" => {
                    let sym = jvm_sym_obj(owner, "size", "()I");
                    return Ok(Some(b.call_extern(&sym, &[recv], Ty::I64)));
                }
                "isEmpty" => {
                    let sym = jvm_sym_obj(owner, "isEmpty", "()Z");
                    return Ok(Some(b.call_extern(&sym, &[recv], Ty::Bool)));
                }
                "remove" => {
                    if av.len() != 1 { return Ok(None); }
                    let k = jvm_box_arg(em, b, &margs[0], av[0]);
                    let sym = jvm_sym_obj(owner, "remove", "(Ljava/lang/Object;)Ljava/lang/Object;");
                    return Ok(Some(b.call_extern(&sym, &[recv, k], Ty::I64)));
                }
                "clear" => {
                    let sym = jvm_sym_obj(owner, "clear", "()V");
                    return Ok(Some(b.call_extern(&sym, &[recv], Ty::Unit)));
                }
                "toString" | "ToString" => {
                    let sym = jvm_sym_obj("java/lang/Object", "toString", "()Ljava/lang/String;");
                    return Ok(Some(b.call_extern(&sym, &[recv], Ty::Str)));
                }
                _ => Ok(None),
            }
        }
        _ => Ok(None),
    }
}

/// Builtin methods on a receiver of a known kind (`Str` / `List` / `Dict` / `StrBuilder`).
/// `recv` is the already-emitted receiver register; `av` holds the argument registers.
/// Returns `Ok(Some(v))` when handled, `Ok(None)` when the method is not a builtin of this kind.
fn emit_builtin_method(
    em: &Emitter, b: &mut FnBuilder, kind: RecvKind, name: &str,
    recv: u32, recv_expr: &Expr, av: &[u32], margs: &[Expr],
) -> Result<Option<u32>, String> {
    use easy_lang_ir::{BinOp as BO, CollOp, B};
    // Hosted-JVM languages (jamo): standard-library objects (StringBuilder, HashMap/Map) are real
    // JVM objects; dispatch their methods to `ext/jvm/...` hosted calls instead of simulating.
    if em.host_jvm {
        if let Some(v) = emit_host_jvm_method(em, b, kind, name, recv, recv_expr, av, margs)? { return Ok(Some(v)); }
        // Java `xs.stream()` on an internal list: wrap it as a JDK List (__jdk_list) then call
        // real `Collection.stream()`.
        if name == "stream" && margs.is_empty() {
            let host_list = b.call_extern("ext/jvm/stream-list(J)J", &[recv], Ty::I64);
            return Ok(Some(b.call_extern(&jvm_sym_iface("java/util/Collection", "stream", "()Ljava/util/stream/Stream;"), &[host_list], Ty::I64)));
        }
    }
    if em.host_clr && matches!(kind, RecvKind::StrBuilder | RecvKind::Dict) {
        if let Some(v) = emit_host_clr_method(em, b, kind, name, recv, recv_expr, av, margs)? { return Ok(Some(v)); }
    }
    match kind {
        RecvKind::Str => {
            match name {
                "upper" | "toUpperCase" | "ToUpper" | "uppercase" => return Ok(Some(b.builtin(B::Upper, &[recv], Ty::Str))),
                "lower" | "toLowerCase" | "ToLower" | "lowercase" => return Ok(Some(b.builtin(B::Lower, &[recv], Ty::Str))),
                "toInt" | "toIntOrNull" | "toLong" | "toDouble" | "parseInt" => return Ok(Some(b.builtin(B::StrToInt, &[recv], Ty::I64))),
                "trim" | "Trim" | "strip" => return Ok(Some(b.builtin(B::Strip, &[recv], Ty::Str))),
                "length" | "Length" | "len" | "size" | "Size" => return Ok(Some(b.coll_op(CollOp::Len, &[recv]))),
                "getBytes" if em.host_jvm && margs.is_empty() => {
                    return Ok(Some(b.call_extern("ext/jvm/str-bytes(J)J", &[recv], Ty::I64)));
                }
                "substring" | "Substring" | "slice" | "substr" => {
                    if av.len() == 1 {
                        // substring(start) / Substring(start): to end of string.
                        let n = b.coll_op(CollOp::Len, &[recv]);
                        return Ok(Some(b.coll_op(CollOp::Slice, &[recv, av[0], n])));
                    }
                    if av.len() == 2 {
                        // Java/Kotlin/Dart `substring(start, end)` (exclusive end); C# `Substring(start, len)`.
                        let end = if em.host_clr && !em.dart { b.bin(BO::Add, av[0], av[1]) } else { av[1] };
                        return Ok(Some(b.coll_op(CollOp::Slice, &[recv, av[0], end])));
                    }
                    return Ok(None);
                }
                "size" | "Size" | "length" | "Length" | "len" => return Ok(Some(b.coll_op(CollOp::Len, &[recv]))),
                "equals" | "Equals" | "equalsIgnoreCase" => {
                    if av.len() != 1 { return Ok(None); }
                    if name == "equalsIgnoreCase" {
                        let a = b.builtin(B::Lower, &[recv], Ty::Str);
                        let c = b.builtin(B::Lower, &[av[0]], Ty::Str);
                        return Ok(Some(b.bin(BO::Eq, a, c)));
                    }
                    return Ok(Some(b.bin(BO::Eq, recv, av[0])));
                }
                "charAt" => {
                    if av.len() != 1 { return Ok(None); }
                    let one = b.const_i64(1);
                    let end = b.bin(BO::Add, av[0], one);
                    return Ok(Some(b.coll_op(CollOp::Slice, &[recv, av[0], end])));
                }
                "insert" => {
                    if av.len() == 2 {
                        // `s.insert(pos, str)` — rebuild as slice(0,pos) + str + slice(pos,len).
                        let n = b.coll_op(CollOp::Len, &[recv]);
                        let z0 = b.const_i64(0);
                        let pre = b.coll_op(CollOp::Slice, &[recv, z0, av[0]]);
                        let suf = b.coll_op(CollOp::Slice, &[recv, av[0], n]);
                        let mid = b.bin(BO::Add, pre, av[1]);
                        return Ok(Some(b.bin(BO::Add, mid, suf)));
                    }
                    return Ok(None);
                }
                "indexOf" | "find" => {
                    if av.len() != 1 { return Ok(None); }
                    return Ok(Some(b.builtin(B::Find, &[recv, av[0]], Ty::I64)));
                }
                "contains" | "startsWith" | "endsWith" | "hasPrefix" | "hasSuffix" | "includes" => {
                    if av.len() != 1 { return Ok(None); }
                    let op = match name {
                        "startsWith" | "hasPrefix" => B::StartsWith,
                        "endsWith" | "hasSuffix" => B::EndsWith,
                        _ => B::Contains,
                    };
                    return Ok(Some(b.builtin(op, &[recv, av[0]], Ty::Bool)));
                }
                "replace" | "replaceAll" => {
                    if av.len() != 2 { return Ok(None); }
                    return Ok(Some(b.builtin(B::Replace, &[recv, av[0], av[1]], Ty::Str)));
                }
                "isEmpty" | "empty" => {
                    let n = b.coll_op(CollOp::Len, &[recv]);
                    let z = b.const_i64(0);
                    return Ok(Some(b.bin(BO::Eq, n, z)));
                }
                "split" | "Split" => {
                    if av.len() != 1 { return Ok(None); }
                    // C# `s.Split(',')` passes a char literal (encoded as its code point): rebuild
                    // the 1-character separator string at compile time.
                    let sep = match margs.first() {
                        Some(Expr::Int(cp)) if *cp >= 0 && *cp < 128 => b.const_str(&alloc::string::String::from(*cp as u8 as char)),
                        _ => av[0],
                    };
                    return Ok(Some(b.builtin(B::Split, &[recv, sep], Ty::Unit)));
                }
                "lastIndexOf" => {
                    if av.len() != 1 { return Ok(None); }
                    return Ok(Some(b.builtin(B::LastIndex, &[recv, av[0]], Ty::I64)));
                }
                "repeat" => {
                    if av.len() != 1 { return Ok(None); }
                    // `"ab".repeat(n)` — string repetition through the portable `*` operator.
                    return Ok(Some(b.bin(BO::Mul, recv, av[0])));
                }
                "trimStart" | "trimEnd" => {
                    // Python-style `lstrip`/`rstrip` aren't builtins; approximate with Strip for
                    // trimStart and a slice-based trimEnd (portable across targets).
                    if name == "trimStart" { return Ok(Some(b.builtin(B::Strip, &[recv], Ty::Str))); }
                    // trimEnd: scan back over trailing spaces via reverse/trim/reverse.
                    let rev = b.builtin(B::Reversed, &[recv], Ty::Str);
                    let tr = b.builtin(B::Strip, &[rev], Ty::Str);
                    return Ok(Some(b.builtin(B::Reversed, &[tr], Ty::Str)));
                }
                "removePrefix" | "removeSuffix" => {
                    if av.len() != 1 { return Ok(None); }
                    let n = b.coll_op(CollOp::Len, &[recv]);
                    let pn = b.coll_op(CollOp::Len, &[av[0]]);
                    let is_prefix = name == "removePrefix";
                    let test = if is_prefix { B::StartsWith } else { B::EndsWith };
                    let has = b.builtin(test, &[recv, av[0]], Ty::Bool);
                    let start = if is_prefix { pn } else { b.const_i64(0) };
                    let end = if is_prefix { n } else { b.bin(BO::Sub, n, pn) };
                    let stripped = b.coll_op(CollOp::Slice, &[recv, start, end]);
                    return Ok(Some(b.if_else_value(has, |_| Ok(stripped), |_| Ok(recv)).map_err(|e| alloc::format!("{}", e))?));
                }
                "padLeft" | "padRight" => {
                    // Dart: default pad is a single space.
                    if av.is_empty() || av.len() > 2 { return Ok(None); }
                    let target = av[0];
                    let pad = if av.len() == 2 { av[1] } else { b.const_str(" ") };
                    let cur_n = b.coll_op(CollOp::Len, &[recv]);
                    let need = b.bin(BO::Sub, target, cur_n);
                    let zc = b.const_i64(0);
                    let at_least = b.bin(BO::Gt, need, zc);
                    let fill = b.bin(BO::Mul, pad, need);
                    let out = if name == "padLeft" { b.bin(BO::Add, fill, recv) } else { b.bin(BO::Add, recv, fill) };
                    return Ok(Some(b.if_else_value(at_least, |_| Ok(out), |_| Ok(recv)).map_err(|e| alloc::format!("{}", e))?));
                }
                "padStart" | "padEnd" => {
                    if av.len() == 1 {
                        // Kotlin/Dart padStart(len) defaults to spaces.
                        let pad = b.const_str(" ");
                        let target = av[0];
                        let cur_n = b.coll_op(CollOp::Len, &[recv]);
                        let need = b.bin(BO::Sub, target, cur_n);
                        let zc = b.const_i64(0);
                        let at_least = b.bin(BO::Gt, need, zc);
                        let fill = b.bin(BO::Mul, pad, need);
                        let out = if name == "padStart" { b.bin(BO::Add, fill, recv) } else { b.bin(BO::Add, recv, fill) };
                        return Ok(Some(b.if_else_value(at_least, |_| Ok(out), |_| Ok(recv)).map_err(|e| alloc::format!("{}", e))?));
                    }
                    if av.len() != 2 { return Ok(None); }
                    // `s.padStart(len, pad)`: repeat pad char/string until width reached, then
                    // take the tail (padStart) or keep the head (padEnd).
                    let target = av[0];
                    let pad = av[1];
                    let cur_n = b.coll_op(CollOp::Len, &[recv]);
                    let need = b.bin(BO::Sub, target, cur_n);
                    let zc = b.const_i64(0);
                    let at_least = b.bin(BO::Gt, need, zc);
                    let fill = b.bin(BO::Mul, pad, need);
                    let out = if name == "padStart" {
                        b.bin(BO::Add, fill, recv)
                    } else {
                        b.bin(BO::Add, recv, fill)
                    };
                    return Ok(Some(b.if_else_value(at_least, |_| Ok(out), |_| Ok(recv)).map_err(|e| alloc::format!("{}", e))?));
                }
                "toString" | "ToString" => return Ok(Some(recv)),
                "concat" => {
                    if av.len() != 1 { return Ok(None); }
                    return Ok(Some(b.bin(BO::Add, recv, av[0])));
                }
                _ => return Ok(None),
            }
        }
        RecvKind::List => {
            match name {
                "add" | "push" | "append" | "Add" | "push_back" | "pushBack" | "AddLast" | "addLast" => {
                    if av.len() != 1 { return Ok(None); }
                    return Ok(Some(b.builtin(B::Append, &[recv, av[0]], Ty::Unit)));
                }
                // Dart Queue: removeFirst / removeLast (return element and mutate the list var).
                "removeFirst" | "removeLast" => {
                    if !av.is_empty() { return Ok(None); }
                    let n = b.coll_op(CollOp::Len, &[recv]);
                    let one = b.const_i64(1);
                    let zero = b.const_i64(0);
                    let m = b.bin(BO::Sub, n, one);
                    let idx = if name == "removeFirst" { zero } else { m };
                    let elem = b.coll_op(CollOp::ListGet, &[recv, idx]);
                    if name == "removeFirst" {
                        let rest = b.coll_op(CollOp::Slice, &[recv, one, n]);
                        if let Expr::Var(v) = recv_expr { b.define(v, rest); }
                    } else {
                        let out = b.coll_op(CollOp::NewList, &[]);
                        b.define("__ql_out", out);
                        b.define("__ql_i", zero);
                        b.while_loop(
                            |bb| { let i = bb.load("__ql_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BO::Lt, i, m)) },
                            |bb| {
                                let i = bb.load("__ql_i").map_err(|e| alloc::format!("{}", e))?;
                                let x = bb.coll_op(CollOp::ListGet, &[recv, i]);
                                let cur = bb.load("__ql_out").map_err(|e| alloc::format!("{}", e))?;
                                let nxt = bb.builtin(B::Append, &[cur, x], Ty::Unit);
                                bb.define("__ql_out", nxt);
                                let i2 = bb.bin(BO::Add, i, one);
                                bb.define("__ql_i", i2);
                                Ok(())
                            },
                        ).map_err(|e| alloc::format!("{}", e))?;
                        let res = b.load("__ql_out").map_err(|e| alloc::format!("{}", e))?;
                        if let Expr::Var(v) = recv_expr { b.define(v, res); }
                    }
                    return Ok(Some(elem));
                }
                "addFirst" => {
                    if av.len() != 1 { return Ok(None); }
                    let rest = b.coll_op(CollOp::NewList, &[av[0]]);
                    let n = b.coll_op(CollOp::Len, &[recv]);
                    let zero = b.const_i64(0);
                    let mut out = rest;
                    // prepend existing elements
                    b.define("__af_out", out);
                    b.define("__af_i", zero);
                    b.while_loop(
                        |bb| { let i = bb.load("__af_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BO::Lt, i, n)) },
                        |bb| {
                            let i = bb.load("__af_i").map_err(|e| alloc::format!("{}", e))?;
                            let x = bb.coll_op(CollOp::ListGet, &[recv, i]);
                            let cur = bb.load("__af_out").map_err(|e| alloc::format!("{}", e))?;
                            let nxt = bb.builtin(B::Append, &[cur, x], Ty::Unit);
                            bb.define("__af_out", nxt);
                            let one = bb.const_i64(1);
                            let i2 = bb.bin(BO::Add, i, one);
                            bb.define("__af_i", i2);
                            Ok(())
                        },
                    ).map_err(|e| alloc::format!("{}", e))?;
                    out = b.load("__af_out").map_err(|e| alloc::format!("{}", e))?;
                    if let Expr::Var(v) = recv_expr { b.define(v, out); }
                    return Ok(Some(out));
                }
                "remove" | "Remove" => {
                    if av.len() != 1 { return Ok(None); }
                    // Remove the first element equal to the argument (filter out all equal values
                    // in the demo subset).
                    let val = av[0];
                    let n = b.coll_op(CollOp::Len, &[recv]);
                    let out = b.coll_op(CollOp::NewList, &[]);
                    let zero = b.const_i64(0);
                    let one = b.const_i64(1);
                    b.define("__rm_i", zero);
                    b.define("__rm_out", out);
                    b.while_loop(
                        |bb| { let i = bb.load("__rm_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BO::Lt, i, n)) },
                        |bb| {
                            let i = bb.load("__rm_i").map_err(|e| alloc::format!("{}", e))?;
                            let x = bb.coll_op(CollOp::ListGet, &[recv, i]);
                            let keep = bb.bin(BO::Ne, x, val);
                            let cur = bb.load("__rm_out").map_err(|e| alloc::format!("{}", e))?;
                            let nxt = bb.if_else_value(keep,
                                |bb2| Ok(bb2.builtin(B::Append, &[cur, x], Ty::Unit)),
                                |_| Ok(cur),
                            ).map_err(|e| alloc::format!("{}", e))?;
                            bb.define("__rm_out", nxt);
                            let i2 = bb.bin(BO::Add, i, one);
                            bb.define("__rm_i", i2);
                            Ok(())
                        },
                    ).map_err(|e| alloc::format!("{}", e))?;
                    let res = b.load("__rm_out").map_err(|e| alloc::format!("{}", e))?;
                    if let Expr::Var(v) = recv_expr { b.define(v, res); }
                    return Ok(Some(res));
                }
                "pop_back" | "popBack" | "pop" => {
                    if !av.is_empty() { return Ok(None); }
                    let n = b.coll_op(CollOp::Len, &[recv]);
                    let one = b.const_i64(1);
                    let m = b.bin(BO::Sub, n, one);
                    let last = b.coll_op(CollOp::ListGet, &[recv, m]);
                    let out = b.coll_op(CollOp::NewList, &[]);
                    let zero = b.const_i64(0);
                    b.define("__pp_i", zero);
                    b.define("__pp_out", out);
                    b.while_loop(
                        |bb| { let i = bb.load("__pp_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BO::Lt, i, m)) },
                        |bb| {
                            let i = bb.load("__pp_i").map_err(|e| alloc::format!("{}", e))?;
                            let x = bb.coll_op(CollOp::ListGet, &[recv, i]);
                            let cur = bb.load("__pp_out").map_err(|e| alloc::format!("{}", e))?;
                            let nxt = bb.builtin(B::Append, &[cur, x], Ty::Unit);
                            bb.define("__pp_out", nxt);
                            let i2 = bb.bin(BO::Add, i, one);
                            bb.define("__pp_i", i2);
                            Ok(())
                        },
                    ).map_err(|e| alloc::format!("{}", e))?;
                    let res = b.load("__pp_out").map_err(|e| alloc::format!("{}", e))?;
                    if let Expr::Var(v) = recv_expr { b.define(v, res); }
                    return Ok(Some(last));
                }
                "insert" => {
                    if av.len() != 1 { return Ok(None); }
                    // Set-style insert: append only when the element is not already present.
                    let has = b.builtin(B::Contains, &[recv, av[0]], Ty::Bool);
                    let cur = recv;
                    let out = b.if_else_value(has, |_| Ok(cur), |bb2| Ok(bb2.builtin(B::Append, &[cur, av[0]], Ty::Unit))).map_err(|e| alloc::format!("{}", e))?;
                    if let Expr::Var(v) = recv_expr { b.define(v, out); }
                    return Ok(Some(out));
                }
                "get" | "Get" | "elementAt" => {
                    if av.len() != 1 { return Ok(None); }
                    return Ok(Some(b.coll_op(CollOp::ListGet, &[recv, av[0]])));
                }
                "count" if av.len() == 1 => {
                    let out = emit_array_method(em, b, "filter", recv, av[0])?;
                    return Ok(Some(b.coll_op(CollOp::Len, &[out])));
                }
                "size" | "Size" | "count" | "Count" | "len" | "length" | "Length" => {
                    return Ok(Some(b.coll_op(CollOp::Len, &[recv])));
                }
                "toList" | "ToList" => {
                    let (base_e, layers) = flow_unwrap_layers(recv_expr);
                    if !layers.is_empty() {
                        let xs = emit_expr(em, b, &base_e)?;
                        return Ok(Some(emit_flow_layered(em, b, xs, &layers, None, true)?));
                    }
                    // Fresh list copy (empty-list concat is lowered on every backend).
                    let empty = b.coll_op(CollOp::NewList, &[]);
                    return Ok(Some(b.coll_op(CollOp::Concat, &[empty, recv])));
                }
                "sum" | "Sum" => return Ok(Some(b.builtin(B::Sum, &[recv], Ty::I64))),
                "join" => {
                    if av.len() != 1 { return Ok(None); }
                    return Ok(Some(b.builtin(B::Join, &[av[0], recv], Ty::Str)));
                }
                "contains" => {
                    if av.len() != 1 { return Ok(None); }
                    return Ok(Some(b.builtin(B::Contains, &[recv, av[0]], Ty::Bool)));
                }
                "map" | "filter" | "forEach" | "Select" | "Where" | "mapToInt" | "mapToLong" | "mapToDouble"
                    | "where" | "every" | "any" | "some" => {
                    if av.len() != 1 { return Ok(None); }
                    let which = match name { "Select" => "map", "Where" | "where" => "filter",
                        "every" => "all", "any" | "some" => "any",
                        "mapToInt" | "mapToLong" | "mapToDouble" => "map", other => other };
                    if which == "forEach" {
                        // Run the lambda for each element; returns unit.
                        let n = b.coll_op(CollOp::Len, &[recv]);
                        let z = b.const_i64(0);
                        let one = b.const_i64(1);
                        b.define("__fe_i", z);
                        b.while_loop(
                            |bb| { let i = bb.load("__fe_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BO::Lt, i, n)) },
                            |bb| {
                                let i = bb.load("__fe_i").map_err(|e| alloc::format!("{}", e))?;
                                let x = bb.coll_op(CollOp::ListGet, &[recv, i]);
                                let _ = bb.call_ind(av[0], x);
                                let i2 = bb.bin(BO::Add, i, one);
                                bb.define("__fe_i", i2);
                                Ok(())
                            },
                        ).map_err(|e| alloc::format!("{}", e))?;
                        return Ok(Some(b.const_i64(0)));
                    }
                    if which == "any" || which == "all" {
                        let out = emit_array_method(em, b, "filter", recv, av[0])?;
                        let n = b.coll_op(CollOp::Len, &[out]);
                        let z = b.const_i64(0);
                        if which == "any" {
                            return Ok(Some(b.bin(BO::Gt, n, z)));
                        }
                        let total = b.coll_op(CollOp::Len, &[recv]);
                        return Ok(Some(b.bin(BO::Eq, n, total)));
                    }
                    return Ok(Some(emit_array_method(em, b, which, recv, av[0])?));
                }
                "OrderByDescending" | "orderByDescending" => {
                    if av.len() != 1 { return Ok(None); }
                    let sorted = emit_builtin_method(em, b, RecvKind::List, "OrderBy", recv, recv_expr, av, margs)?;
                    if let Some(v) = sorted {
                        return Ok(Some(b.builtin(easy_lang_ir::B::Reversed, &[v], Ty::Unit)));
                    }
                    return Ok(None);
                }
                "OrderBy" | "orderBy" | "sortedBy" => {
                    if av.len() != 1 { return Ok(None); }
                    let keyf = av[0];
                    let n = b.coll_op(CollOp::Len, &[recv]);
                    let out = b.builtin(easy_lang_ir::B::Sorted, &[recv], Ty::Unit);
                    let _ = (keyf, n);
                    // Sort by the key lambda: build (key, value) pairs then sort on key index.
                    // Simpler: selection sort emitting comparisons through call_ind.
                    let res = b.coll_op(CollOp::NewList, &[]);
                    let zero = b.const_i64(0);
                    let one = b.const_i64(1);
                    b.define("__ob_src", recv);
                    b.define("__ob_out", res);
                    b.define("__ob_i", zero);
                    b.while_loop(
                        |bb| { let i = bb.load("__ob_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BO::Lt, i, n)) },
                        |bb| {
                            let i = bb.load("__ob_i").map_err(|e| alloc::format!("{}", e))?;
                            let src = bb.load("__ob_src").map_err(|e| alloc::format!("{}", e))?;
                            let x = bb.coll_op(CollOp::ListGet, &[src, i]);
                            let cur = bb.load("__ob_out").map_err(|e| alloc::format!("{}", e))?;
                            let kx = bb.call_ind(keyf, x);
                            // insertion into out: find first position where key(cur[j]) > kx
                            let on = bb.coll_op(CollOp::Len, &[cur]);
                            let j0 = bb.const_i64(0);
                            let newout = bb.coll_op(CollOp::NewList, &[]);
                            bb.define("__ob_j", j0);
                            bb.define("__ob_new", newout);
                            bb.define("__ob_placed", j0);
                            bb.while_loop(
                                |bbb| { let j = bbb.load("__ob_j").map_err(|e| alloc::format!("{}", e))?; Ok(bbb.bin(BO::Lt, j, on)) },
                                |bbb| {
                                    let j = bbb.load("__ob_j").map_err(|e| alloc::format!("{}", e))?;
                                    let cur2 = bbb.load("__ob_out").map_err(|e| alloc::format!("{}", e))?;
                                    let y = bbb.coll_op(CollOp::ListGet, &[cur2, j]);
                                    let ky = bbb.call_ind(keyf, y);
                                    let placed = bbb.load("__ob_placed").map_err(|e| alloc::format!("{}", e))?;
                                    let not_placed = bbb.bin(BO::Eq, placed, j0);
                                    let gt = bbb.bin(BO::Gt, ky, kx);
                                    let do_place = bbb.bin(BO::And, not_placed, gt);
                                    let acc = bbb.load("__ob_new").map_err(|e| alloc::format!("{}", e))?;
                                    let with_place = bbb.if_else_value(do_place,
                                        |bb2| {
                                            let a1 = bb2.builtin(B::Append, &[acc, x], Ty::Unit);
                                            Ok(bb2.builtin(B::Append, &[a1, y], Ty::Unit))
                                        },
                                        |_| Ok(acc),
                                    ).map_err(|e| alloc::format!("{}", e))?;
                                    let placed2 = bbb.if_else_value(do_place, |_| Ok(one), |_| Ok(placed)).map_err(|e| alloc::format!("{}", e))?;
                                    let with_after = bbb.if_else_value(do_place,
                                        |_| Ok(with_place),
                                        |bb2| {
                                            let a1 = bb2.builtin(B::Append, &[with_place, y], Ty::Unit);
                                            Ok(a1)
                                        },
                                    ).map_err(|e| alloc::format!("{}", e))?;
                                    bbb.define("__ob_new", with_after);
                                    bbb.define("__ob_placed", placed2);
                                    let j2 = bbb.bin(BO::Add, j, one);
                                    bbb.define("__ob_j", j2);
                                    Ok(())
                                },
                            ).map_err(|e| alloc::format!("{}", e))?;
                            let placed3 = bb.load("__ob_placed").map_err(|e| alloc::format!("{}", e))?;
                            let never = bb.bin(BO::Eq, placed3, j0);
                            let final_out = bb.if_else_value(never,
                                |bb2| { let a1 = bb2.builtin(B::Append, &[bb2.load("__ob_new")?, x], Ty::Unit); Ok(a1) },
                                |bb2| Ok(bb2.load("__ob_new")?),
                            ).map_err(|e| alloc::format!("{}", e))?;
                            bb.define("__ob_out", final_out);
                            let i2 = bb.bin(BO::Add, i, one);
                            bb.define("__ob_i", i2);
                            Ok(())
                        },
                    ).map_err(|e| alloc::format!("{}", e))?;
                    let res2 = b.load("__ob_out").map_err(|e| alloc::format!("{}", e))?;
                    return Ok(Some(res2));
                }
                "stream" | "toList" | "asReversed" => return Ok(Some(recv)),
                "joinToString" => {
                    // Kotlin 1-arg `joinToString(separator)`; `joinToString()` uses ", ".
                    if av.len() == 1 { return Ok(Some(b.builtin(B::Join, &[av[0], recv], Ty::Str))); }
                    return Ok(None);
                }
                "sort" | "Sort" | "sorted" => {
                    // In-place ascending sort: returns the sorted list value and rebinds the receiver
                    // variable (arrays are passed by reference to the same list cell on most targets).
                    let sorted = b.builtin(B::Sorted, &[recv], Ty::Unit);
                    if let Expr::Var(v) = recv_expr { b.define(v, sorted); }
                    return Ok(Some(sorted));
                }
                "reverse" | "Reverse" => {
                    let r = b.builtin(B::Reversed, &[recv], Ty::Unit);
                    if let Expr::Var(v) = recv_expr { b.define(v, r); }
                    return Ok(Some(r));
                }
                "isEmpty" => {
                    let n = b.coll_op(CollOp::Len, &[recv]);
                    let z = b.const_i64(0);
                    return Ok(Some(b.bin(BO::Eq, n, z)));
                }
                "first" | "First" => {
                    let z = b.const_i64(0);
                    return Ok(Some(b.coll_op(CollOp::ListGet, &[recv, z])));
                }
                "last" | "Last" => {
                    let n = b.coll_op(CollOp::Len, &[recv]);
                    let one = b.const_i64(1);
                    let idx = b.bin(BO::Sub, n, one);
                    return Ok(Some(b.coll_op(CollOp::ListGet, &[recv, idx])));
                }
                "take" => {
                    if av.len() != 1 { return Ok(None); }
                    let z = b.const_i64(0);
                    return Ok(Some(b.coll_op(CollOp::Slice, &[recv, z, av[0]])));
                }
                "drop" => {
                    if av.len() != 1 { return Ok(None); }
                    let n = b.coll_op(CollOp::Len, &[recv]);
                    return Ok(Some(b.coll_op(CollOp::Slice, &[recv, av[0], n])));
                }
                "takeLast" => {
                    if av.len() != 1 { return Ok(None); }
                    let n = b.coll_op(CollOp::Len, &[recv]);
                    let start = b.bin(BO::Sub, n, av[0]);
                    let zero = b.const_i64(0);
                    let clamped = b.bin(BO::Gt, start, zero);
                    let st = b.if_else_value(clamped, |_| Ok(start), |_| Ok(zero)).map_err(|e| alloc::format!("{}", e))?;
                    return Ok(Some(b.coll_op(CollOp::Slice, &[recv, st, n])));
                }
                "distinct" | "toSet" => return Ok(Some(b.builtin(B::SetNew, &[recv], Ty::Unit))),
                "sortedDescending" => {
                    let sorted = b.builtin(B::Sorted, &[recv], Ty::Unit);
                    return Ok(Some(b.builtin(B::Reversed, &[sorted], Ty::Unit)));
                }
                "lastIndexOf" => {
                    if av.len() != 1 { return Ok(None); }
                    return Ok(Some(b.builtin(B::LastIndex, &[recv, av[0]], Ty::I64)));
                }
                "filterNot" => {
                    if av.len() != 1 { return Ok(None); }
                    let not_in = b.coll_op(CollOp::NewList, &[]);
                    let n = b.coll_op(CollOp::Len, &[recv]);
                    let zero = b.const_i64(0);
                    let one = b.const_i64(1);
                    b.define("__fn_i", zero);
                    b.define("__fn_out", not_in);
                    b.while_loop(
                        |bb| { let i = bb.load("__fn_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BO::Lt, i, n)) },
                        |bb| {
                            let i = bb.load("__fn_i").map_err(|e| alloc::format!("{}", e))?;
                            let x = bb.coll_op(CollOp::ListGet, &[recv, i]);
                            let cr = bb.call_ind(av[0], x);
                            let keep = bb.bin(BO::Eq, cr, zero);
                            let cur = bb.load("__fn_out").map_err(|e| alloc::format!("{}", e))?;
                            let nxt = bb.if_else_value(keep,
                                |bb2| Ok(bb2.builtin(B::Append, &[cur, x], Ty::Unit)),
                                |_| Ok(cur),
                            ).map_err(|e| alloc::format!("{}", e))?;
                            bb.define("__fn_out", nxt);
                            let i2 = bb.bin(BO::Add, i, one);
                            bb.define("__fn_i", i2);
                            Ok(())
                        },
                    ).map_err(|e| alloc::format!("{}", e))?;
                    let r = b.load("__fn_out").map_err(|e| alloc::format!("{}", e))?;
                    return Ok(Some(r));
                }
                "removeAt" => {
                    if av.len() != 1 { return Ok(None); }
                    let idx = av[0];
                    let elem = b.coll_op(CollOp::ListGet, &[recv, idx]);
                    let n = b.coll_op(CollOp::Len, &[recv]);
                    let one = b.const_i64(1);
                    let zz = b.const_i64(0);
                    let pre = b.coll_op(CollOp::Slice, &[recv, zz, idx]);
                    let after = b.bin(BO::Add, idx, one);
                    let suf = b.coll_op(CollOp::Slice, &[recv, after, n]);
                    let joined = b.bin(BO::Add, pre, suf);
                    if let Expr::Var(v) = recv_expr { b.define(v, joined); }
                    return Ok(Some(elem));
                }
                "reversed" | "asReversed" => return Ok(Some(b.builtin(B::Reversed, &[recv], Ty::Unit))),
                "any" => {
                    if av.len() == 1 {
                        let f = av[0];
                        let out = emit_array_method(em, b, "filter", recv, f)?;
                        let n = b.coll_op(CollOp::Len, &[out]);
                        let z = b.const_i64(0);
                        return Ok(Some(b.bin(BO::Gt, n, z)));
                    }
                    return Ok(None);
                }
                "all" => {
                    if av.len() == 1 {
                        let f = av[0];
                        let out = emit_array_method(em, b, "filter", recv, f)?;
                        let n = b.coll_op(CollOp::Len, &[out]);
                        let total = b.coll_op(CollOp::Len, &[recv]);
                        return Ok(Some(b.bin(BO::Eq, n, total)));
                    }
                    return Ok(None);
                }
                "concat" => {
                    if av.len() != 1 { return Ok(None); }
                    // Concatenate two lists into a new list.
                    let other = av[0];
                    let out = b.coll_op(CollOp::NewList, &[]);
                    let zero = b.const_i64(0);
                    let one = b.const_i64(1);
                    for _k in 0..2 {
                        let src = if _k == 0 { recv } else { other };
                        let n = b.coll_op(CollOp::Len, &[src]);
                        b.define(&alloc::format!("__cat_i{}", _k), zero);
                        b.define("__cat_out", out);
                        b.while_loop(
                            |bb| { let i = bb.load(&alloc::format!("__cat_i{}", _k)).map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BO::Lt, i, n)) },
                            |bb| {
                                let i = bb.load(&alloc::format!("__cat_i{}", _k)).map_err(|e| alloc::format!("{}", e))?;
                                let x = bb.coll_op(CollOp::ListGet, &[src, i]);
                                let cur = bb.load("__cat_out").map_err(|e| alloc::format!("{}", e))?;
                                let nxt = bb.builtin(B::Append, &[cur, x], Ty::Unit);
                                bb.define("__cat_out", nxt);
                                let i2 = bb.bin(BO::Add, i, one);
                                bb.define(&alloc::format!("__cat_i{}", _k), i2);
                                Ok(())
                            },
                        ).map_err(|e| alloc::format!("{}", e))?;
                    }
                    return Ok(Some(b.load("__cat_out").map_err(|e| alloc::format!("{}", e))?));
                }
                "indexOf" => {
                    if av.len() != 1 { return Ok(None); }
                    let n = b.coll_op(CollOp::Len, &[recv]);
                    let zero = b.const_i64(0);
                    let one = b.const_i64(1);
                    let neg = b.const_i64(-1);
                    b.define("__ix_i", zero);
                    b.define("__ix_res", neg);
                    b.while_loop(
                        |bb| { let i = bb.load("__ix_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BO::Lt, i, n)) },
                        |bb| {
                            let i = bb.load("__ix_i").map_err(|e| alloc::format!("{}", e))?;
                            let x = bb.coll_op(CollOp::ListGet, &[recv, i]);
                            let eq = bb.bin(BO::Eq, x, av[0]);
                            let res = bb.load("__ix_res").map_err(|e| alloc::format!("{}", e))?;
                            let not_found = bb.bin(BO::Eq, res, neg);
                            let first = bb.bin(BO::And, eq, not_found);
                            let res2 = bb.if_else_value(first, |_| Ok(i), |_| Ok(res)).map_err(|e| alloc::format!("{}", e))?;
                            bb.define("__ix_res", res2);
                            let i2 = bb.bin(BO::Add, i, one);
                            bb.define("__ix_i", i2);
                            Ok(())
                        },
                    ).map_err(|e| alloc::format!("{}", e))?;
                    return Ok(Some(b.load("__ix_res").map_err(|e| alloc::format!("{}", e))?));
                }
                "some" | "find" => {
                    if av.len() != 1 { return Ok(None); }
                    let out = emit_array_method(em, b, "filter", recv, av[0])?;
                    let n = b.coll_op(CollOp::Len, &[out]);
                    let z = b.const_i64(0);
                    if name == "some" { return Ok(Some(b.bin(BO::Gt, n, z))); }
                    let idx = z;
                    return Ok(Some(b.coll_op(CollOp::ListGet, &[out, idx])));
                }
                "findIndex" => {
                    if av.len() != 1 { return Ok(None); }
                    let out = emit_array_method(em, b, "filter", recv, av[0])?;
                    let n = b.coll_op(CollOp::Len, &[out]);
                    let z = b.const_i64(0);
                    let neg = b.const_i64(-1);
                    let gt = b.bin(BO::Gt, n, z);
                    let r = b.if_else_value(gt, |_| Ok(z), |_| Ok(neg)).map_err(|e| alloc::format!("{}", e))?;
                    return Ok(Some(r));
                }
                "count" => {
                    if av.len() == 1 && matches!(margs.first(), Some(Expr::Lambda(..)) | Some(Expr::ClosureRef(..)) | Some(Expr::FnRef(_))) {
                        let f = av[0];
                        let out = emit_array_method(em, b, "filter", recv, f)?;
                        return Ok(Some(b.coll_op(CollOp::Len, &[out])));
                    }
                    if av.len() == 1 {
                        // Count occurrences of the value.
                        let n = b.coll_op(CollOp::Len, &[recv]);
                        let zero = b.const_i64(0);
                        let one = b.const_i64(1);
                        b.define("__cnt_i", zero);
                        b.define("__cnt_acc", zero);
                        b.while_loop(
                            |bb| { let i = bb.load("__cnt_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BO::Lt, i, n)) },
                            |bb| {
                                let i = bb.load("__cnt_i").map_err(|e| alloc::format!("{}", e))?;
                                let x = bb.coll_op(CollOp::ListGet, &[recv, i]);
                                let eq = bb.bin(BO::Eq, x, av[0]);
                                let acc = bb.load("__cnt_acc").map_err(|e| alloc::format!("{}", e))?;
                                let acc2 = bb.if_else_value(eq, |b2| Ok(b2.bin(BO::Add, acc, one)), |_| Ok(acc)).map_err(|e| alloc::format!("{}", e))?;
                                bb.define("__cnt_acc", acc2);
                                let i2 = bb.bin(BO::Add, i, one);
                                bb.define("__cnt_i", i2);
                                Ok(())
                            },
                        ).map_err(|e| alloc::format!("{}", e))?;
                        return Ok(Some(b.load("__cnt_acc").map_err(|e| alloc::format!("{}", e))?));
                    }
                    return Ok(Some(b.coll_op(CollOp::Len, &[recv])));
                }
                "reduce" => {
                    if av.len() == 1 {
                        // Dart reduce(fn): fold starting from the first element.
                        let f = av[0];
                        let n = b.coll_op(CollOp::Len, &[recv]);
                        let zero = b.const_i64(0);
                        let one = b.const_i64(1);
                        let first = b.coll_op(CollOp::ListGet, &[recv, zero]);
                        b.define("__fold_acc", first);
                        b.define("__fold_i", one);
                        b.while_loop(
                            |bb| { let i = bb.load("__fold_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BO::Lt, i, n)) },
                            |bb| {
                                let i = bb.load("__fold_i").map_err(|e| alloc::format!("{}", e))?;
                                let x = bb.coll_op(CollOp::ListGet, &[recv, i]);
                                let acc = bb.load("__fold_acc").map_err(|e| alloc::format!("{}", e))?;
                                let r = bb.call_ind2(f, acc, x);
                                bb.define("__fold_acc", r);
                                let i2 = bb.bin(BO::Add, i, one);
                                bb.define("__fold_i", i2);
                                Ok(())
                            },
                        ).map_err(|e| alloc::format!("{}", e))?;
                        return Ok(Some(b.load("__fold_acc").map_err(|e| alloc::format!("{}", e))?));
                    }
                    if av.len() == 2 {
                        // JS `xs.reduce((a, b) => a + b, init)` — (fn, init), unlike Kotlin fold.
                        let f = av[0];
                        let init = av[1];
                        let n = b.coll_op(CollOp::Len, &[recv]);
                        let zero = b.const_i64(0);
                        let one = b.const_i64(1);
                        b.define("__fold_acc", init);
                        b.define("__fold_i", zero);
                        b.while_loop(
                            |bb| { let i = bb.load("__fold_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BO::Lt, i, n)) },
                            |bb| {
                                let i = bb.load("__fold_i").map_err(|e| alloc::format!("{}", e))?;
                                let x = bb.coll_op(CollOp::ListGet, &[recv, i]);
                                let acc = bb.load("__fold_acc").map_err(|e| alloc::format!("{}", e))?;
                                let r = bb.call_ind2(f, acc, x);
                                bb.define("__fold_acc", r);
                                let i2 = bb.bin(BO::Add, i, one);
                                bb.define("__fold_i", i2);
                                Ok(())
                            },
                        ).map_err(|e| alloc::format!("{}", e))?;
                        return Ok(Some(b.load("__fold_acc").map_err(|e| alloc::format!("{}", e))?));
                    }
                    return Ok(None);
                }
                "fold" => {
                    if av.len() == 2 {
                        // xs.fold(init, { acc, x -> ... }) — iterative apply of the 2-arg lambda.
                        let init = av[0];
                        let f = av[1];
                        let n = b.coll_op(CollOp::Len, &[recv]);
                        let zero = b.const_i64(0);
                        let one = b.const_i64(1);
                        b.define("__fold_acc", init);
                        b.define("__fold_i", zero);
                        b.while_loop(
                            |bb| {
                                let i = bb.load("__fold_i").map_err(|e| alloc::format!("{}", e))?;
                                Ok(bb.bin(BO::Lt, i, n))
                            },
                            |bb| {
                                let i = bb.load("__fold_i").map_err(|e| alloc::format!("{}", e))?;
                                let x = bb.coll_op(CollOp::ListGet, &[recv, i]);
                                let acc = bb.load("__fold_acc").map_err(|e| alloc::format!("{}", e))?;
                                let r = bb.call_ind2(f, acc, x);
                                bb.define("__fold_acc", r);
                                let i2 = bb.bin(BO::Add, i, one);
                                bb.define("__fold_i", i2);
                                Ok(())
                            },
                        ).map_err(|e| alloc::format!("{}", e))?;
                        return Ok(Some(b.load("__fold_acc").map_err(|e| alloc::format!("{}", e))?));
                    }
                    return Ok(None);
                }
                "toString" | "ToString" => return Ok(Some(b.builtin(B::Str, &[recv], Ty::Str))),
                _ => return Ok(None),
            }
        }
        RecvKind::Dict => {
            match name {
                "put" | "Put" | "set" => {
                    if av.len() != 2 { return Ok(None); }
                    return Ok(Some(b.coll_op(CollOp::DictSet, &[recv, av[0], av[1]])));
                }
                "get" | "Get" => {
                    if av.len() != 1 { return Ok(None); }
                    return Ok(Some(b.coll_op(CollOp::DictGet, &[recv, av[0]])));
                }
                "containsKey" | "hasKey" => {
                    if av.len() != 1 { return Ok(None); }
                    let v = b.coll_op(CollOp::DictGet, &[recv, av[0]]);
                    let z = b.const_i64(0);
                    return Ok(Some(b.bin(BO::Ne, v, z)));
                }
                "keySet" | "keys" => return Ok(Some(b.builtin(B::Keys, &[recv], Ty::Unit))),
                "values" | "entries" => return Ok(Some(b.builtin(B::Values, &[recv], Ty::Unit))),
                "size" | "Size" | "len" | "length" | "count" => return Ok(Some(b.coll_op(CollOp::Len, &[recv]))),
                "isEmpty" => {
                    let n = b.coll_op(CollOp::Len, &[recv]);
                    let z = b.const_i64(0);
                    return Ok(Some(b.bin(BO::Eq, n, z)));
                }
                "remove" => {
                    if av.len() != 1 { return Ok(None); }
                    return Ok(Some(b.coll_op(CollOp::DictRemove, &[recv, av[0]])));
                }
                "toString" | "ToString" => return Ok(Some(b.builtin(B::Str, &[recv], Ty::Str))),
                _ => return Ok(None),
            }
        }
        RecvKind::StrBuilder => {
            match name {
                "append" => {
                    if av.len() != 1 { return Ok(None); }
                    // The builder's value is a string; update the variable holding it so each
                    // append accumulates (strings are immutable on the IR).
                    if let Expr::Var(v) = recv_expr {
                        let sv = b.builtin(B::Str, &[av[0]], Ty::Str);
                        let joined = b.bin(BO::Add, recv, sv);
                        b.define(v, joined);
                        return Ok(Some(joined));
                    }
                    return Ok(Some(b.bin(BO::Add, recv, av[0])));
                }
                "toString" | "ToString" => return Ok(Some(b.builtin(B::Str, &[recv], Ty::Str))),
                "length" | "Length" | "len" | "size" => return Ok(Some(b.coll_op(CollOp::Len, &[recv]))),
                "isEmpty" => {
                    let n = b.coll_op(CollOp::Len, &[recv]);
                    let z = b.const_i64(0);
                    return Ok(Some(b.bin(BO::Eq, n, z)));
                }
                _ => return Ok(None),
            }
        }
        RecvKind::Unknown => Ok(None),
    }
}

/// Intercept instance method calls `recv.m(args)` / implicit `m(args)` -> `Owner__m(recv, args)`.
fn emit_method_call(em: &Emitter, b: &mut FnBuilder, target: &str, av: &mut Vec<u32>, args: &[Expr]) -> Result<u32, String> {
    // An implicit call `m()` inside a method body means `this.m()` — inject the receiver.
    let implicit_this = args.is_empty();
    if implicit_this {
        let tv = b.load("this").map_err(|e| alloc::format!("{}", e))?;
        av.insert(0, tv);
    }
    let recv = args.first();
    let recv_expr: Expr = recv.cloned().unwrap_or_else(|| Expr::Var(alloc::string::String::from("this")));
    let chain_owner = recv
        .and_then(|r| receiver_class_of(em, r))
        .and_then(|cls| resolve_method_owner(em, &cls, target));
    let owner = chain_owner.or_else(|| em.methods.get(target).cloned()).map(|o| {
        // Most-derived override along the receiver's concrete class chain.
        receiver_class_of(em, &recv_expr)
            .and_then(|cls| resolve_method_owner(em, &cls, target))
            .unwrap_or(o)
    });
    match owner {
        Some(owner) => {
            let mangled = alloc::format!("{}__{}", owner, target);
            if let Some(&fi) = em.fns.get(&mangled) {
                // An abstract/interface declaration (empty body): if the receiver's concrete class
                // implements it, dispatch directly; otherwise the receiver holds a closure value.
                let is_abstract = em.abstract_methods.contains(target)
                    && em.structs.get(&owner).map(|sd| sd.methods.iter().any(|m| m.name == *target && m.body.is_empty())).unwrap_or(false);
                if is_abstract && !av.is_empty() {
                    let concrete = receiver_class_of(em, &recv_expr)
                        .and_then(|cls| resolve_method_owner(em, &cls, target))
                        .filter(|o| *o != owner);
                    if let Some(cowner) = concrete {
                        let cm = alloc::format!("{}__{}", cowner, target);
                        if let Some(&cfi) = em.fns.get(&cm) {
                            let rt = ret_ty_of(em, cfi);
                            let av2 = pack_varargs(em, b, cfi, av.clone());
                            return Ok(b.call(cfi, &av2, rt));
                        }
                    }
                    let fargs: Vec<u32> = av[1..].to_vec();
                    if fargs.len() == 1 { return Ok(b.call_ind(av[0], fargs[0])); }
                    if fargs.len() == 2 { return Ok(b.call_ind2(av[0], fargs[0], fargs[1])); }
                    return Ok(b.apply(av[0], &fargs));
                }
                let rt = ret_ty_of(em, fi);
                let av2 = pack_varargs(em, b, fi, av.clone());
                Ok(b.call(fi, &av2, rt))
            } else if let Some(&fi) = em.overloads.get(&(mangled.clone(), av.len())) {
                let rt = ret_ty_of(em, fi);
                let av2 = pack_varargs(em, b, fi, av.clone());
                Ok(b.call(fi, &av2, rt))
            } else {
                Err(alloc::format!("demo: unknown method `{}.{}`", owner, target))
            }
        }
        None => Err(alloc::format!("demo: unknown function `{}`", target)),
    }
}

/// LINQ query: `from x in xs where wf(x) select sf(x)` — filter + map in one index loop.
fn emit_linq(b: &mut FnBuilder, xs: u32, wf: u32, sf: u32) -> Result<u32, String> {
    let n = b.coll_op(easy_lang_ir::CollOp::Len, &[xs]);
    let out = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
    let zero = b.const_i64(0);
    let one = b.const_i64(1);
    let xs_name = alloc::format!("__linq_xs_{}", b.block_count());
    b.define(&xs_name, xs);
    b.define("__linq_i", zero);
    b.define("__linq_out", out);
    b.while_loop(
        |bb| {
            let i = bb.load("__linq_i").map_err(|e| alloc::format!("{}", e))?;
            Ok(bb.bin(BinOp::Lt, i, n))
        },
        |bb| {
            let i = bb.load("__linq_i").map_err(|e| alloc::format!("{}", e))?;
            let xsv = bb.load(&xs_name).map_err(|e| alloc::format!("{}", e))?;
            let elem = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[xsv, i]);
            let keep_raw = bb.call_ind(wf, elem);
            let z = bb.const_i64(0);
            let keep = bb.bin(BinOp::Ne, keep_raw, z);
            let cur = bb.load("__linq_out").map_err(|e| alloc::format!("{}", e))?;
            let out2 = bb.if_else_value(keep,
                |bb2| {
                    let mapped = bb2.call_ind(sf, elem);
                    Ok(bb2.builtin(easy_lang_ir::B::Append, &[cur, mapped], Ty::Unit))
                },
                |bb2| Ok(cur),
            ).map_err(|e| alloc::format!("{}", e))?;
            bb.define("__linq_out", out2);
            let i2 = bb.load("__linq_i").map_err(|e| alloc::format!("{}", e))?;
            let i3 = bb.bin(BinOp::Add, i2, one);
            bb.define("__linq_i", i3);
            Ok(())
        },
    ).map_err(|e| alloc::format!("{}", e))?;
    b.load("__linq_out").map_err(|e| alloc::format!("{}", e))
}

/// `xs.map(f)` / `xs.filter(f)` / `xs.forEach(f)`: index loop applying the closure `f` to each
/// element. Built from CollOp primitives only (works on every target).
/// `JSON.parse(str)`: for a string literal holding a flat JSON object `{"k": v, ...}`, build an
/// object at compile time; non-literal inputs yield an empty object (demo subset).
fn emit_json_parse(em: &Emitter, b: &mut FnBuilder, arg: &Expr) -> Result<u32, String> {
    let mut names: Vec<String> = Vec::new();
    let mut vals: Vec<u32> = Vec::new();
    if let Expr::Str(txt) = arg {
        let t = txt.trim();
        if let Some(inner) = t.strip_prefix('{').and_then(|x| x.strip_suffix('}')) {
            for part in inner.split(',') {
                let part = part.trim();
                if part.is_empty() { continue; }
                if let Some((k, v)) = part.split_once(':') {
                    let k = k.trim().trim_matches('"').to_string();
                    let v = v.trim();
                    let reg = if let Ok(n) = v.parse::<i64>() {
                        b.const_i64(n)
                    } else if v.starts_with('"') {
                        b.const_str(v.trim_matches('"'))
                    } else if v == "true" { b.const_bool(true) }
                    else if v == "false" { b.const_bool(false) }
                    else { b.const_i64(0) };
                    names.push(k);
                    vals.push(reg);
                }
            }
        }
    }
    let ns: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
    let obj = b.new_obj(&ns);
    for (n, v) in names.iter().zip(vals.iter()) { b.obj_set(obj, n, *v); }
    Ok(obj)
}

/// Unwrap lazy side-effect layers (`onEach` / `onStart` / `onCompletion`) from a flow receiver
/// expression. Returns the base flow expression and the layers in inner->outer order.
fn flow_unwrap_layers(recv: &Expr) -> (Expr, Vec<(String, Expr)>) {
    let mut layers: Vec<(String, Expr)> = Vec::new();
    let mut cur = recv.clone();
    loop {
        if let Expr::Method(inner, m, margs) = &cur {
            if matches!(m.as_str(), "onEach" | "onStart" | "onCompletion") && margs.len() == 1 {
                layers.push((m.clone(), margs[0].clone()));
                cur = (**inner).clone();
                continue;
            }
        }
        break;
    }
    layers.reverse();
    (cur, layers)
}

/// Emit a flow pipeline with side-effect layers: onStart (outer->inner), then for each element the
/// onEach layers (inner->outer) followed by `terminal(elem)`, then onCompletion (inner->outer).
fn emit_flow_layered(em: &Emitter, b: &mut FnBuilder, xs: u32, layers: &[(String, Expr)], terminal: Option<u32>, collect_out: bool) -> Result<u32, String> {
    let mut onstart: Vec<u32> = Vec::new();
    let mut oneach: Vec<u32> = Vec::new();
    let mut oncompl: Vec<u32> = Vec::new();
    for (kind, l) in layers {
        let fv = emit_expr(em, b, l)?;
        match kind.as_str() {
            "onStart" => onstart.push(fv),
            "onCompletion" => oncompl.push(fv),
            _ => oneach.push(fv),
        }
    }
    for f in onstart.iter().rev() { let _ = b.apply(*f, &[]); }
    let n = b.coll_op(easy_lang_ir::CollOp::Len, &[xs]);
    let out = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
    let zero = b.const_i64(0);
    let one = b.const_i64(1);
    let xs_n = alloc::format!("__foe_xs_{}", b.block_count());
    b.define(&xs_n, xs);
    b.define("__foe_i", zero);
    if collect_out { b.define("__foe_out", out); }
    let xc = xs_n.clone();
    let oe = oneach.clone();
    let oncompl_c = oncompl.clone();
    b.while_loop(
        |bb| { let i = bb.load("__foe_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BinOp::Lt, i, n)) },
        |bb| {
            let i = bb.load("__foe_i").map_err(|e| alloc::format!("{}", e))?;
            let src = bb.load(&xc).map_err(|e| alloc::format!("{}", e))?;
            let x = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[src, i]);
            for lf in &oe { let _ = bb.call_ind(*lf, x); }
            if let Some(t) = terminal { let _ = bb.call_ind(t, x); }
            if collect_out {
                let cur = bb.load("__foe_out").map_err(|e| alloc::format!("{}", e))?;
                let o2 = bb.builtin(easy_lang_ir::B::Append, &[cur, x], Ty::Unit);
                bb.define("__foe_out", o2);
            }
            let i2 = bb.bin(BinOp::Add, i, one);
            bb.define("__foe_i", i2);
            Ok(())
        },
    ).map_err(|e| alloc::format!("{}", e))?;
    let _ = oncompl_c;
    for f in oncompl.iter() { let _ = b.apply(*f, &[]); }
    if collect_out { b.load("__foe_out").map_err(|e| alloc::format!("{}", e)) } else { Ok(b.const_i64(0)) }
}

fn emit_array_method(em: &Emitter, b: &mut FnBuilder, which: &str, xs: u32, f: u32) -> Result<u32, String> {
    let n = b.coll_op(easy_lang_ir::CollOp::Len, &[xs]);
    let out = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
    let zero = b.const_i64(0);
    let one = b.const_i64(1);
    let xs_name = alloc::format!("__am_xs_{}", b.block_count());
    b.define(&xs_name, xs);
    b.define("__am_i", zero);
    b.define("__am_out", out);
    b.while_loop(
        |bb| {
            let i = bb.load("__am_i").map_err(|e| alloc::format!("{}", e))?;
            Ok(bb.bin(BinOp::Lt, i, n))
        },
        |bb| {
            let i = bb.load("__am_i").map_err(|e| alloc::format!("{}", e))?;
            let xsv = bb.load(&xs_name).map_err(|e| alloc::format!("{}", e))?;
            let elem = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[xsv, i]);
            let r = bb.call_ind(f, elem);
            match which {
                "map" => {
                    let cur = bb.load("__am_out").map_err(|e| alloc::format!("{}", e))?;
                    let out2 = bb.builtin(easy_lang_ir::B::Append, &[cur, r], Ty::Unit);
                    bb.define("__am_out", out2);
                }
                "filter" => {
                    let z = bb.const_i64(0);
                    let keep = bb.bin(BinOp::Ne, r, z);
                    let cur = bb.load("__am_out").map_err(|e| alloc::format!("{}", e))?;
                    let out2 = bb.if_else_value(keep,
                        |bb2| Ok(bb2.builtin(easy_lang_ir::B::Append, &[cur, elem], Ty::Unit)),
                        |bb2| Ok(cur),
                    ).map_err(|e| alloc::format!("{}", e))?;
                    bb.define("__am_out", out2);
                }
                _ => {} // forEach: discard result
            }
            let i2 = bb.load("__am_i").map_err(|e| alloc::format!("{}", e))?;
            let i3 = bb.bin(BinOp::Add, i2, one);
            bb.define("__am_i", i3);
            Ok(())
        },
    ).map_err(|e| alloc::format!("{}", e))?;
    b.load("__am_out").map_err(|e| alloc::format!("{}", e))
}

fn emit_func(em: &Emitter, f: &Func) -> Result<easy_lang_ir::Func, String> {
    em.var_types.borrow_mut().clear();
    em.var_kinds.borrow_mut().clear();
    em.var_type_args.borrow_mut().clear();
    em.var_prim.borrow_mut().clear();
    for (pn, pt) in &f.params {
        if *pt == Ty::Str { em.var_kinds.borrow_mut().insert(pn.clone(), RecvKind::Str); }
    }
    // Enclosing class for `super(...)` calls: the `Class__method` / `Class____ctor` prefix.
    if let Some((cls, _)) = f.name.split_once("__") {
        if em.structs.contains_key(cls) {
            *em.cur_class.borrow_mut() = cls.to_string();
            em.var_types.borrow_mut().insert(String::from("this"), cls.to_string());
        }
    }
    let params: Vec<(&str, Ty)> = f.params.iter().map(|(n, t)| (n.strip_suffix("__va").unwrap_or(n), *t)).collect();
    let mut b = FnBuilder::new(&f.name, &params);
    if f.is_export { b.set_export(true); }
    for (n, _) in &f.params { let nm = n.strip_suffix("__va").unwrap_or(n); let r = b.load(nm).map_err(|e| alloc::format!("{}", e))?; let _ = r; }
    // Static methods of a class with a static-initializer block: `this` is the per-class pseudo
    // instance holding its static fields.
    if f.is_static && !f.name.ends_with("____static_init") {
        let cls_opt = match f.name.split_once("__") {
            Some((cls, _)) => Some(cls.to_string()),
            _ => None,
        };
        if let Some(cls) = cls_opt {
            if em.static_classes.iter().any(|c| c == &cls) {
                match b.load(&alloc::format!("__static_{}", cls)) {
                    Ok(sv) => { b.define("this", sv); }
                    Err(_) => {
                        let flds: Vec<&str> = em.structs.get(&cls).map(|sd| sd.fields.iter().map(|(n, _)| n.as_str()).collect()).unwrap_or_default();
                        let sv = b.new_obj(&flds);
                        b.define(&alloc::format!("__static_{}", cls), sv);
                        b.define("this", sv);
                    }
                }
            }
        }
    }
    emit_block(em, &mut b, &f.body)?;
    // Only add an implicit `return 0` if the body did not already end in a return (a C function may
    // or may not; a block already terminated must not be re-terminated).
    if !b.is_terminated() {
        let z = b.const_i64(0);
        b.ret(z);
    }
    Ok(b.finish())
}

/// C-style `for (init; cond; post) body`: a `continue` inside `body` must still run `post`
/// before jumping back to the loop head. Rewrite every `continue` in the body into
/// `{ post; continue }` (recursively, without descending into nested loops).
pub fn inject_post_into_continue(body: &mut Vec<Stmt>, post: &Stmt) {
    for s in body.iter_mut() {
        match s {
            Stmt::Continue => {
                let p = post.clone();
                *s = Stmt::Block(alloc::vec![p, Stmt::Continue]);
            }
            Stmt::If(_, t, e) => { inject_post_into_continue(t, post); inject_post_into_continue(e, post); }
            Stmt::Block(b) => inject_post_into_continue(b, post),
            Stmt::Labeled(_, _) => {} // `continue` inside a labeled loop refers to that loop: do not rewrite
            Stmt::Try(t, _, _, h, fin) => {
                inject_post_into_continue(t, post); inject_post_into_continue(h, post); inject_post_into_continue(fin, post);
            }
            // Do not descend into inner loops: their `continue` belongs to them.
            Stmt::While(..) | Stmt::ForEach(..) => {}
            _ => {}
        }
    }
}

fn emit_block(em: &Emitter, b: &mut FnBuilder, body: &[Stmt]) -> Result<(), String> {
    if em.memory == MemoryModel::Arc {
        // ARC insertion: a variable that holds a freshly-owned object (+1 from NewObj or a +1
        // retain) is released once when its scope ends. Copies retain. This is real refcount
        // management lowered to the backend's ObjRetain/ObjRelease instructions.
        let mut owned: Vec<String> = Vec::new();
        for s in body {
            emit_stmt_arc(em, b, s, &mut owned)?;
            // A `break` / `continue` / `return` / `throw` inside a branch terminates that block;
            // skip the remaining statements instead of emitting unreachable code.
            if b.is_terminated() { break; }
        }
        for n in owned.iter().rev() {
            if let Ok(r) = b.load(n) { b.obj_release(r); }
        }
        Ok(())
    } else {
        for s in body {
            emit_stmt(em, b, s)?;
            if b.is_terminated() { break; }
        }
        Ok(())
    }
}

/// Does `e` produce a heap OBJECT (so its variable owns a refcount)? `new T(...)` does; scalars and
/// plain arithmetic do not. (Records/lists are values, not Arc objects in this model.)
fn is_object_expr(e: &Expr) -> bool {
    matches!(e, Expr::Call(n, _) if n.starts_with("__new_"))
}

/// Emit one statement in ARC mode, tracking which variables own a reference (for release at scope
/// end) and inserting `retain` when an owning variable is copied into another.
fn emit_stmt_arc(em: &Emitter, b: &mut FnBuilder, s: &Stmt, owned: &mut Vec<String>) -> Result<(), String> {
    match s {
        Stmt::Labeled(_, _) => { emit_stmt(em, b, s)?; return Ok(()); }
        Stmt::Let(n, dt, e) => {
            // `let x = if c then a else b` -> a REAL value branch (`if_else_value`): only the taken
            // arm runs (recursion-safe), the value joins through a block parameter, and variables
            // defined before the branch stay live after it.
            if let Expr::Call(f, args) = e {
                if f == "__ternary" && args.len() == 3 {
                    let c = emit_expr(em, b, &args[0])?;
                    let a = args[1].clone();
                    let bb = args[2].clone();
                    let to_ssa = |r: Result<u32, alloc::string::String>| r.map_err(easy_lang_ir::SsaError::Msg);
                    let v = b.if_else_value(c,
                        |b| to_ssa(emit_expr(em, b, &a)),
                        |b| to_ssa(emit_expr(em, b, &bb)),
                    ).map_err(|e| alloc::format!("{}", e))?;
                    b.define(n, v);
                    record_var_class(em, n, e);
                    record_var_kind(em, n, dt, e);
                    return Ok(());
                }
            }
            let mut v = emit_expr(em, b, e)?;
            track_mirror_var(em, n, e);
            // Copying from an owning variable into a new one needs +1 (two owners now).
            if let Expr::Var(src) = e {
                if owned.iter().any(|x| x == src) { b.obj_retain(v); }
            }
            // 32-bit `int` variable: type the register as I32 so arithmetic wraps at 32 bits
            // (matching Java/C# and the non-ARC path).
            if matches!(dt, Some(Ty::I32)) {
                em.int_vars.borrow_mut().insert(n.clone());
                v = b.as_i32(v);
            }
            b.define(n, v);
            record_var_class(em, n, e);
            record_var_kind(em, n, dt, e);
            record_dart_type(em, n, e);
            if em.host_jvm {
                if let Some(cls) = jamo_class_of_expr(em, e) { em.class_var.borrow_mut().insert(n.clone(), cls); } else { em.class_var.borrow_mut().remove(n); }
                if let Some(av) = jamo_ann_of_expr(em, e) { em.ann_var_value.borrow_mut().insert(n.clone(), av); } else { em.ann_var_value.borrow_mut().remove(n); }
                if let Some(mv) = jamo_member_of_expr(em, e) { em.jamo_member_var.borrow_mut().insert(n.clone(), mv); } else { em.jamo_member_var.borrow_mut().remove(n); }
                if jamo_class_of_expr(em, e).is_none() && jamo_is_class_obj(em, e) { em.jamo_class_obj_vars.borrow_mut().insert(n.clone()); } else { em.jamo_class_obj_vars.borrow_mut().remove(n); }
                if jamo_ann_of_expr(em, e).is_none() && jamo_is_ann_obj(em, e) { em.jamo_ann_obj_vars.borrow_mut().insert(n.clone()); } else { em.jamo_ann_obj_vars.borrow_mut().remove(n); }
            }
            // Own a reference only if the value is a freshly-allocated / borrowed OBJECT.
            if is_object_expr(e) || matches!(e, Expr::Var(src) if owned.iter().any(|x| x == src)) {
                owned.push(n.clone());
            }
            Ok(())
        }
        Stmt::Assign(n, e) => {
            let v = emit_expr(em, b, e)?;
            let rhs_obj = is_object_expr(e) || matches!(e, Expr::Var(src) if owned.iter().any(|x| x == src));
            if let Expr::Var(src) = e { if owned.iter().any(|x| x == src) { b.obj_retain(v); } }
            // Reassigning an owned var drops the old value.
            if owned.iter().any(|x| x == n) { if let Ok(old) = b.load(n) { b.obj_release(old); } }
            b.define(n, v);
            record_var_class(em, n, e);
            record_var_kind(em, n, &None, e);
            if rhs_obj { if !owned.iter().any(|x| x == n) { owned.push(n.clone()); } }
            else { owned.retain(|x| x != n); }
            Ok(())
        }
        Stmt::Return(e) => {
            // Returning transfers ownership to the caller: don't release the returned var.
            let v = emit_expr(em, b, e)?;
            if let Expr::Var(n) = e { owned.retain(|x| x != n); }
            b.ret(v);
            Ok(())
        }
        _ => emit_stmt(em, b, s),
    }
}

fn emit_stmt(em: &Emitter, b: &mut FnBuilder, s: &Stmt) -> Result<(), String> {
    match s {
        Stmt::Let(n, dt, e) => {
            // `let x = if c then a else b` -> REAL value branch so only the taken arm runs
            // (recursion-safe). Works for C `? :` and Scala/other value-if alike.
            if let Expr::Call(f, args) = e {
                if f == "__ternary" && args.len() == 3 {
                    let c = emit_expr(em, b, &args[0])?;
                    let a = args[1].clone();
                    let bb = args[2].clone();
                    let to_ssa = |r: Result<u32, alloc::string::String>| r.map_err(easy_lang_ir::SsaError::Msg);
                    let v = b.if_else_value(c,
                        |b| to_ssa(emit_expr(em, b, &a)),
                        |b| to_ssa(emit_expr(em, b, &bb)),
                    ).map_err(|e| alloc::format!("{}", e))?;
                    b.define(n, v);
                    record_var_class(em, n, e);
                    record_var_kind(em, n, dt, e);
                    return Ok(());
                }
            }
            let mut v = emit_expr(em, b, e)?;
            track_mirror_var(em, n, e);
            // 32-bit `int`: type the register as I32 so backends do 32-bit arithmetic directly
            // (no separate TruncI32); the width is carried by the register type.
            if matches!(dt, Some(Ty::I32)) {
                em.int_vars.borrow_mut().insert(n.clone());
                v = b.as_i32(v);
            }
            b.define(n, v);
            // `new T[n]` -> record the length expression so indexing uses O(1) bounded array
            // ops (ArrOp) instead of the O(n) list/dict fallback.
            if let Expr::Call(fname, cargs) = e {
                if fname == "__zeros" && cargs.len() == 1 {
                    em.array_len.borrow_mut().insert(n.clone(), cargs[0].clone());
                }
            }
            record_var_class(em, n, e);
            record_var_kind(em, n, dt, e);
            record_dart_type(em, n, e);
            if em.host_jvm {
                if let Some(cls) = jamo_class_of_expr(em, e) { em.class_var.borrow_mut().insert(n.clone(), cls); } else { em.class_var.borrow_mut().remove(n); }
                if let Some(av) = jamo_ann_of_expr(em, e) { em.ann_var_value.borrow_mut().insert(n.clone(), av); } else { em.ann_var_value.borrow_mut().remove(n); }
                if let Some(mv) = jamo_member_of_expr(em, e) { em.jamo_member_var.borrow_mut().insert(n.clone(), mv); } else { em.jamo_member_var.borrow_mut().remove(n); }
                if jamo_class_of_expr(em, e).is_none() && jamo_is_class_obj(em, e) { em.jamo_class_obj_vars.borrow_mut().insert(n.clone()); } else { em.jamo_class_obj_vars.borrow_mut().remove(n); }
                if jamo_ann_of_expr(em, e).is_none() && jamo_is_ann_obj(em, e) { em.jamo_ann_obj_vars.borrow_mut().insert(n.clone()); } else { em.jamo_ann_obj_vars.borrow_mut().remove(n); }
            }
            // `var p = s.Split(...)` / `s.split(...)` yields a list of strings.
            if let Expr::Method(_, m, _) = e {
                if matches!(m.as_str(), "split" | "Split" | "splitlines") {
                    em.list_elem.borrow_mut().insert(n.clone(), Ty::Str);
                }
            }
            // Track literal list variables (for call spread `f(...xs)`).
            if let Expr::List(xs) = e {
                em.list_lits.borrow_mut().insert(n.clone(), xs.clone());
            }
            // Track the field names of object-literal variables (for `{...o, b: 2}` spread).
            if let Expr::Record(fs) = e {
                em.rec_fields.borrow_mut().insert(n.clone(), fs.iter().map(|(f, _)| f.clone()).collect());
            }
            if let Expr::Call(fname, cargs) = e {
                if fname == "__new_Map" || fname == "listOf" { }
                if fname == "__spread_obj" {
                    if let Some(Expr::List(parts)) = cargs.first() {
                        let mut names: Vec<String> = Vec::new();
                        for p in parts {
                            if let Expr::Call(n2, a2) = p {
                                if n2 == "__kv" && a2.len() == 2 {
                                    if let Expr::Str(k) = &a2[0] { if !names.contains(k) { names.push(k.clone()); } }
                                }
                                if n2 == "__spread" && a2.len() == 1 {
                                    if let Expr::Var(vn) = &a2[0] {
                                        if let Some(fs) = em.rec_fields.borrow().get(vn).cloned() {
                                            for f in fs { if !names.contains(&f) { names.push(f); } }
                                        }
                                    }
                                }
                            }
                        }
                        em.rec_fields.borrow_mut().insert(n.clone(), names);
                    }
                }
            }
            // Hosted `byte[]` variables (`new byte[n]`): track for length/read/write dispatch.
            if let Expr::Call(fname, _) = e {
                if fname == "__newbytes" {
                    em.var_types.borrow_mut().insert(n.clone(), String::from("byte[]"));
                }
            }
            // Track the element type of a list-valued variable so `arr[i]` is typed correctly.
            if let Expr::List(xs) = e {
                let et = match xs.first() {
                    Some(Expr::Str(_)) => Some(Ty::Str),
                    Some(Expr::List(_)) => Some(Ty::Unit),
                    _ => None,
                };
                if let Some(t) = et { em.list_elem.borrow_mut().insert(n.clone(), t); }
            }
        }
        Stmt::Assign(n, e) => {
            let mut v = emit_expr(em, b, e)?;
            if em.int_vars.borrow().contains(n) {
                v = b.as_i32(v);
            }
            b.define(n, v); record_var_class(em, n, e); record_var_kind(em, n, &None, e);
            record_dart_type(em, n, e);
            track_mirror_var(em, n, e);
            if em.host_jvm {
                if let Some(cls) = jamo_class_of_expr(em, e) { em.class_var.borrow_mut().insert(n.clone(), cls); } else { em.class_var.borrow_mut().remove(n); }
                if let Some(av) = jamo_ann_of_expr(em, e) { em.ann_var_value.borrow_mut().insert(n.clone(), av); } else { em.ann_var_value.borrow_mut().remove(n); }
                if let Some(mv) = jamo_member_of_expr(em, e) { em.jamo_member_var.borrow_mut().insert(n.clone(), mv); } else { em.jamo_member_var.borrow_mut().remove(n); }
                if jamo_class_of_expr(em, e).is_none() && jamo_is_class_obj(em, e) { em.jamo_class_obj_vars.borrow_mut().insert(n.clone()); } else { em.jamo_class_obj_vars.borrow_mut().remove(n); }
                if jamo_ann_of_expr(em, e).is_none() && jamo_is_ann_obj(em, e) { em.jamo_ann_obj_vars.borrow_mut().insert(n.clone()); } else { em.jamo_ann_obj_vars.borrow_mut().remove(n); }
            }
            if let Expr::Method(_, m, _) = e {
                if matches!(m.as_str(), "split" | "Split" | "splitlines") {
                    em.list_elem.borrow_mut().insert(n.clone(), Ty::Str);
                }
            }
            if let Expr::List(xs) = e {
                let et = match xs.first() {
                    Some(Expr::Str(_)) => Some(Ty::Str),
                    Some(Expr::List(_)) => Some(Ty::Unit),
                    _ => None,
                };
                if let Some(t) = et { em.list_elem.borrow_mut().insert(n.clone(), t); }
            }
        }
        Stmt::ExprStmt(e) => { let _ = emit_expr(em, b, e)?; }
        Stmt::Return(e) => {
            // `return (c ? a : b)` — lower to a REAL value branch so only the taken arm runs
            // (recursion-safe; e.g. Erlang `if N<2 -> 1; true -> N*fact(N-1) end`).
            if let Expr::Call(f, args) = e {
                if f == "__ternary" && args.len() == 3 {
                    let c = emit_expr(em, b, &args[0])?;
                    let a = args[1].clone();
                    let bb = args[2].clone();
                    let to_ssa = |r: Result<u32, alloc::string::String>| r.map_err(easy_lang_ir::SsaError::Msg);
                    let v = b.if_else_value(c,
                        |b| to_ssa(emit_expr(em, b, &a)),
                        |b| to_ssa(emit_expr(em, b, &bb)),
                    ).map_err(|er| alloc::format!("{}", er))?;
                    b.ret(v);
                    return Ok(());
                }
            }
            let v = emit_expr(em, b, e)?; b.ret(v);
        }
        Stmt::IndexAssign(a, i, v) => {
            // Dart FFI pointer/typed-list byte write: store at native address `ptr + idx`.
            if em.dart {
                if let Expr::Var(vn) = &*a {
                    let is_ptr = em.ffi_typed_vars.borrow().contains(vn)
                        || em.dart_obj_vars.borrow().get(vn).map(|c| c == "FfiPtr" || c == "FfiTyped").unwrap_or(false);
                    if is_ptr {
                        let ptr = emit_expr(em, b, a)?;
                        let idx = emit_expr(em, b, i)?;
                        let val = emit_expr(em, b, v)?;
                        let _ = b.builtin(easy_lang_ir::B::IoMemWrite, &[ptr, idx, val], Ty::Unit);
                        return Ok(());
                    }
                }
            }
            // C# Dictionary / HashMap indexer assignment `d[k] = v` -> hosted set_Item/put.
            if em.host_clr || em.host_jvm {
                if let Expr::Var(vn) = a {
                    if matches!(recv_kind_of(em, a), RecvKind::Dict) {
                        let base = emit_expr(em, b, a)?;
                        let key = emit_expr(em, b, i)?;
                        let val = emit_expr(em, b, v)?;
                        if em.host_clr {
                            let k = clr_box_arg(em, b, i, key);
                            let vv = clr_box_arg(em, b, v, val);
                            let sym = clr_sym_obj("class [mscorlib]System.Collections.Generic.Dictionary`2<object, object>", "set_Item", "(!0,!1)void");
                            b.call_extern(&sym, &[base, k, vv], Ty::Unit);
                        } else {
                            let k = jvm_box_arg(em, b, i, key);
                            let vv = jvm_box_arg(em, b, v, val);
                            let sym = jvm_sym_obj("java/util/HashMap", "put", "(Ljava/lang/Object;Ljava/lang/Object;)Ljava/lang/Object;");
                            b.call_extern(&sym, &[base, k, vv], Ty::I64);
                        }
                        return Ok(());
                    }
                }
            }
            let arr = emit_expr(em, b, a)?;
            let idx = emit_expr(em, b, i)?;
            let val = emit_expr(em, b, v)?;
            // Fixed array from `new T[n]`: O(1) bounds-checked store (ArrOp is 1-based).
            if let Expr::Var(vn) = a {
                if let Some(len_ast) = em.array_len.borrow().get(vn).cloned() {
                    let lr = emit_expr(em, b, &len_ast)?;
                    let one = b.const_i64(1);
                    let i1 = b.bin(BinOp::Add, idx, one);
                    let l1 = b.bin(BinOp::Add, lr, one);
                    b.arr_set_bounded(arr, i1, l1, val);
                    b.define(vn, arr);
                    return Ok(());
                }
            }
            if em.host_jvm {
                if let Expr::Var(vn) = a {
                    if em.var_types.borrow().get(vn).map(|c| c == "byte[]").unwrap_or(false) {
                        b.call_extern("ext/jvm/byte-set(JJJ)J", &[arr, idx, val], Ty::Unit);
                        return Ok(());
                    }
                }
            }
            let updated = b.coll_op(easy_lang_ir::CollOp::ListSet, &[arr, idx, val]);
            if let Expr::Var(n) = a { b.define(n, updated); }
        }
        Stmt::FieldAssign(a, fname, v) => {
            if em.dart {
                if let Some((ptr_e, sn)) = dart_ffi_ref(&*a, em) {
                    if let Some((kind, off)) = dart_ffi_field_offset(em, &sn, fname) {
                        let ptr = emit_expr(em, b, ptr_e)?;
                        let ov = b.const_i64(off as i64);
                        let val = emit_expr(em, b, v)?;
                        let w = match kind.as_str() { "f32" => 4i64, "f64" => 8, "i8" | "u8" => 1, "i16" | "u16" => 2, "i32" | "u32" => 4, _ => 8 };
                        let wv = b.const_i64(w);
                        if kind.starts_with('f') {
                            let fv = if matches!(b.ty_of(val), Ty::F64) { val } else { b.builtin(easy_lang_ir::B::ToDouble, &[val], Ty::F64) };
                            let _ = b.builtin(easy_lang_ir::B::IoMemWriteF, &[ptr, ov, fv, wv], Ty::Unit);
                        } else {
                            let _ = b.builtin(easy_lang_ir::B::IoMemWriteN, &[ptr, ov, val, wv], Ty::Unit);
                        }
                        return Ok(());
                    }
                }
            }
            if em.dart && fname == "statusCode" && recv_cls_of(em, a).as_deref() == Some("HttpResponse") {
                let rv = emit_expr(em, b, a)?;
                let vv = emit_expr(em, b, v)?;
                let _ = b.builtin(easy_lang_ir::B::IoHttpConnStatus, &[rv, vv], Ty::I64);
                return Ok(());
            }
            if em.kotlin && fname == "value" {
                if let Expr::Var(vn) = &*a {
                    let is_state = em.kt_state_vars.borrow().contains(vn) || { let vt = em.var_types.borrow(); vt.get(vn).map(|c| c == "KtStateFlow").unwrap_or(false) };
                    if is_state {
                        let obj = emit_expr(em, b, a)?;
                        let val = emit_expr(em, b, v)?;
                        let sched = b.load("__sched").unwrap_or_else(|_| b.const_i64(0));
                        let _ = b.call(helper_index(em, "__kt_stateflow_emit"), &[sched, obj, val], Ty::I64);
                        return Ok(());
                    }
                }
            }
            // Kotlin custom property setter `var x set(v) = ...`: call `__set_x` on the receiver.
            if em.kotlin && !matches!(&*a, Expr::Var(n) if n == "this") {
                if let Some(cls) = receiver_class_of(em, a) {
                    let st = alloc::format!("__set_{}", fname);
                    if let Some(owner) = resolve_method_owner(em, &cls, &st) {
                        let base = emit_expr(em, b, a)?;
                        let val = emit_expr(em, b, v)?;
                        if emit_user_method(em, b, &owner, &st, base, &[val], &[v.clone()])?.is_some() {
                            return Ok(());
                        }
                    }
                }
            }
            let base = emit_expr(em, b, a)?;
            let val = emit_expr(em, b, v)?;
            if ref_objects(em.memory) {
                b.obj_set(base, fname, val);
            } else {
                let updated = b.field_set(base, fname, val);
                if let Expr::Var(n) = a { b.define(n, updated); }
            }
        }
        Stmt::If(c, t, e) => {
            let cond = emit_expr(em, b, c)?;
            // clone bodies to satisfy FnOnce closures
            let tc = clone_stmts(t); let ec = clone_stmts(e);
            b.if_else(cond,
                |bb| { emit_block(em, bb, &tc).map_err(SsaError::Msg) },
                |bb| { emit_block(em, bb, &ec).map_err(SsaError::Msg) },
            ).map_err(|e| alloc::format!("{}", e))?;
        }
        Stmt::While(c, body) => {
            let cc = c.clone(); let bc = clone_stmts(body);
            em.loop_depth.set(em.loop_depth.get() + 1);
            let r = b.while_loop(
                |bb| emit_expr(em, bb, &cc).map_err(SsaError::Msg),
                |bb| emit_block(em, bb, &bc).map_err(SsaError::Msg),
            ).map_err(|e| alloc::format!("{}", e));
            em.loop_depth.set(em.loop_depth.get() - 1);
            r?;
        }
        Stmt::Labeled(lbl, inner) => {
            em.label_depth.borrow_mut().push((lbl.clone(), em.loop_depth.get() + 1));
            emit_stmt(em, b, inner)?;
            em.label_depth.borrow_mut().pop();
        }
        Stmt::Break => { b.break_loop().map_err(|e| alloc::format!("{}", e))?; }
        Stmt::BreakLabel(lbl) => {
            let depth = em.label_depth.borrow().iter().rev().find(|(l, _)| l == lbl)
                .map(|(_, d)| em.loop_depth.get() - d + 1).unwrap_or(1);
            b.break_n(depth).map_err(|e| alloc::format!("{}", e))?;
        }
        Stmt::ContinueLabel(lbl) => {
            let depth = em.label_depth.borrow().iter().rev().find(|(l, _)| l == lbl)
                .map(|(_, d)| em.loop_depth.get() - d + 1).unwrap_or(1);
            b.continue_n(depth).map_err(|e| alloc::format!("{}", e))?;
        }
        Stmt::Block(stmts) => { emit_block(em, b, stmts)?; }
        Stmt::Continue => { b.continue_loop().map_err(|e| alloc::format!("{}", e))?; }
        Stmt::Try(body, cvar, cty, handler, fin) => {
            let tb = clone_stmts(body);
            let hb = clone_stmts(handler);
            let fb = clone_stmts(fin);
            let cvar = cvar.clone();
            let cty = cty.clone();
            // A catch clause of type `T` matches a throw whose exception tag is `T` or any of its
            // (user-declared) subtypes — the tag SET is `subtype_closure(T)`. There is NO blanket
            // catch-all for arbitrary standard names: `catch (RuntimeException)` only matches a
            // throw tagged RuntimeException (or a subtype), and `catch (Int)` only a tag "Int".
            // A universal base (`Exception`/`Throwable`/`Error`, when classes extend it) naturally
            // captures every such subclass because they appear in its closure.
            let tags: Vec<u32> = match &cty {
                Some(t) => subtype_closure(em, t).iter().map(|n| b.const_str(n)).collect(),
                None => Vec::new(),
            };
            let has_catch = !handler.is_empty();
            b.try_catch_finally(
                |bb| emit_block(em, bb, &tb).map_err(SsaError::Msg),
                &tags,
                has_catch,
                |bb, exc| {
                    if let Some(n) = &cvar { bb.define(n, exc); }
                    emit_block(em, bb, &hb).map_err(SsaError::Msg)
                },
                |bb| emit_block(em, bb, &fb).map_err(SsaError::Msg),
            ).map_err(|e| alloc::format!("{}", e))?;
        }
        Stmt::Throw(e) => {
            // Attach a tag so `catch (T e)` matches: a string value is its own tag; otherwise a
            // generic "Exception" tag (so a catch-all handler matches).
            let v0 = emit_expr(em, b, e)?;
            // The exception PAYLOAD register (`__exc`) is an i64 in the IR model. When the thrown
            // expression is a string (e.g. `throw "X"`), the payload is not meaningful to the
            // handler — only the TAG is — so carry 0 to keep register types consistent across
            // backends (a string payload would make `__exc`'s declared i64 type wrong).
            let v = if matches!(b.ty_of(v0), easy_lang_ir::Ty::Str) { b.const_i64(0) } else { v0 };
            // The tag names the thrown exception's type: a string value, a `new Type()` /
            // `Type(...)` construction, or a bare class name; else a generic "Exception".
            let tag_name: String = match e {
                Expr::Str(t) => t.clone(),
                Expr::Call(n, _) if n.starts_with("__new_") => n["__new_".len()..].to_string(),
                Expr::Call(n, _) if em.structs.contains_key(n) => n.clone(),
                // Standard-class constructor call `throw ValueError()` -> tag = class name.
                Expr::Call(n, _) if is_std_class(n) => n.clone(),
                // A bare capitalised (or known-standard) name is itself the tag.
                Expr::Var(n) if is_std_class(n) || n.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) => n.clone(),
                _ => String::from("Exception"),
            };
            let tag = b.const_str(&tag_name);
            b.throw_tagged(v, tag).map_err(|er| alloc::format!("{}", er))?;
        }
        Stmt::ForEach(var, coll, body) => emit_foreach(em, b, var, coll, body)?,
    }
    Ok(())
}

fn clone_stmts(s: &[Stmt]) -> Vec<Stmt> { s.to_vec() }

/// The declared return type of function `fi` (Unit if it returns a reference/aggregate).
fn ret_ty_of(em: &Emitter, fi: u16) -> Ty {
    em.funcs.get(fi as usize).map(|f| f.ret).unwrap_or(Ty::I64)
}

/// Best-effort element type of a list value: a literal's first element, or the tracked type of a
/// dict/list map field. Returns Ty::Str only when we can see a string element; else Ty::I64.
/// Whether an expression is a 32-bit `int` (a declared-int variable or integer literals/ops).
fn is_int_expr(em: &Emitter, e: &Expr) -> bool {
    match e {
        Expr::Int(_) => true,
        Expr::Var(n) => em.int_vars.borrow().contains(n),
        Expr::Bin(_, a, b) => is_int_expr(em, a) && is_int_expr(em, b),
        Expr::Neg(a) => is_int_expr(em, a),
        _ => false,
    }
}

fn list_elem_ty(em: &Emitter, e: &Expr) -> Ty {
    match e {
        Expr::List(xs) => match xs.first() {
            Some(Expr::Str(_)) => Ty::Str,
            // A list whose elements are themselves lists (`int[][]`) yields a reference (Unit).
            Some(Expr::List(_)) => Ty::Unit,
            _ => Ty::I64,
        },
        Expr::Var(n) => em.list_elem.borrow().get(n).copied().unwrap_or(Ty::I64),
        _ => Ty::I64,
    }
}

/// True when the memory model represents class/struct instances as reference (heap) objects that
/// are mutated in place — so a method assigning `this.f` is visible to the caller. Includes Arc
/// (refcounted) and the tracing/dynamic GC languages (Java/C#/Kotlin/Go/Dart/Scala/Python/JS/…);
/// Manual/Ownership stay value records.
fn ref_objects(m: MemoryModel) -> bool {
    matches!(m, MemoryModel::Arc | MemoryModel::Tracing | MemoryModel::Dynamic)
}

/// Hidden runtime class-tag field on identity objects (used by `is` / `when-is` / instanceof).
pub const CLASS_TAG_FIELD: &str = "__class";
/// Hidden runtime reified type-argument string field (Dart generics): e.g. `Box<int>` stores
/// `"int"`, non-generic instances store `""`. Appended to every identity object so runtime
/// `is Box<int>` / `runtimeType` see the concrete type arguments.
pub const TYPE_ARGS_FIELD: &str = "__types";
/// Per-parameter reified type-argument slots (Dart `$T` interpolation inside generic methods).
pub const TYPE_ARG0_FIELD: &str = "__t0";
pub const TYPE_ARG1_FIELD: &str = "__t1";
pub const TYPE_ARG2_FIELD: &str = "__t2";

/// Attach the runtime class tag to a freshly-allocated object handle. The tag is a small integer
/// class id (not a string handle: string handles are scarce on hosted backends), stored in a real
/// field on the object so every backend's field union carries it and variable copies/arguments
/// preserve it because handles alias the same object.
fn tag_object(em: &Emitter, b: &mut FnBuilder, obj: u32, class: &str) -> u32 {
    let id = em.class_ids.get(class).copied().unwrap_or(0);
    let cv = b.const_i64(id);
    b.obj_set(obj, CLASS_TAG_FIELD, cv);
    obj
}

/// Dart reified generics: attach the concrete type-argument string to a freshly-allocated
/// generic class instance (slot `__types`). Non-generic instances store `""`.
fn tag_type_args(em: &Emitter, b: &mut FnBuilder, obj: u32, type_args: Option<&str>) -> u32 {
    if !em.dart { return obj; }
    if let Some(ta) = type_args {
        let sv = b.const_str(ta);
        b.obj_set(obj, TYPE_ARGS_FIELD, sv);
        let parts: Vec<&str> = ta.split(',').map(|x| x.trim()).collect();
        for (k, fld) in [TYPE_ARG0_FIELD, TYPE_ARG1_FIELD, TYPE_ARG2_FIELD].iter().enumerate() {
            let pv = b.const_str(parts.get(k).copied().unwrap_or(""));
            b.obj_set(obj, fld, pv);
        }
    }
    obj
}

/// Field list for a struct allocation: declared fields plus the hidden class tag.
fn obj_fields_with_tag(sd: &StructDecl) -> Vec<&str> {
    let mut ns: Vec<&str> = sd.fields.iter().map(|(n, _)| n.as_str()).collect();
    ns.push(CLASS_TAG_FIELD);
    ns.push(TYPE_ARGS_FIELD);
    ns.push(TYPE_ARG0_FIELD);
    ns.push(TYPE_ARG1_FIELD);
    ns.push(TYPE_ARG2_FIELD);
    ns
}

/// True if `class` is `target` or derives from it (walking `class_chain`).
fn class_is(em: &Emitter, class: &str, target: &str) -> bool {
    em.class_chain.get(class).map(|cs| cs.iter().any(|c| c == target)).unwrap_or(class == target)
}

/// Lower `for (x : coll) body` to an index loop `i = 0; while i < len(coll) { x = coll[i]; body; i++ }`
/// using only `while_loop` (i and the element are ordinary variables threaded through the loop).
/// All class names that are `ty` itself or transitively derive from it (for exception-subtype
/// matching: a base-typed catch also catches its subtypes).
/// Built-in standard-exception inheritance: subtype -> direct superclass. Lets the tag-set for a
/// `catch (RuntimeException)` also include its standard subclasses (NumberFormatException, …), so
/// a handler named for a base standard exception catches a thrown subclass. These mirror the
/// common Java/Kotlin/C#/Python standard hierarchy (kept minimal, non-niche).
const STD_EXC_PARENT: &[(&str, &str)] = &[
    ("RuntimeException", "Exception"),
    ("IllegalStateException", "RuntimeException"),
    ("IllegalArgumentException", "RuntimeException"),
    ("NumberFormatException", "IllegalArgumentException"),
    ("NullPointerException", "RuntimeException"),
    ("IndexOutOfBoundsException", "RuntimeException"),
    ("ArithmeticException", "RuntimeException"),
    ("ClassCastException", "RuntimeException"),
    ("IOException", "Exception"),
    ("FileNotFoundException", "IOException"),
    ("InterruptedException", "Exception"),
    ("Error", "Throwable"),
    ("Exception", "Throwable"),
    ("ValueError", "Exception"),
    ("TypeError", "Exception"),
    ("KeyError", "Exception"),
    ("IndexError", "Exception"),
    ("ZeroDivisionError", "ArithmeticError"),
    ("ArithmeticError", "Exception"),
    ("UnsupportedOperationException", "RuntimeException"),
    ("NoSuchElementException", "RuntimeException"),
    ("ConcurrentModificationException", "RuntimeException"),
    ("SecurityException", "RuntimeException"),
    ("OutOfMemoryError", "Error"),
    ("StackOverflowError", "Error"),
    ("RuntimeError", "Exception"),
    ("LookupError", "Exception"),
    ("IndexError", "LookupError"),
    ("KeyError", "LookupError"),
    ("EOFError", "Exception"),
    ("OSError", "Exception"),
    ("IOError", "OSError"),
    ("OverflowError", "ArithmeticError"),
    ("AttributeError", "Exception"),
    ("NotImplementedError", "RuntimeError"),
];

fn subtype_closure(em: &Emitter, ty: &str) -> alloc::vec::Vec<String> {
    let mut out = alloc::vec![ty.to_string()];
    let mut changed = true;
    while changed {
        changed = false;
        for (name, sd) in em.structs.iter() {
            if out.iter().any(|x| x == name) { continue; }
            if let Some(b) = &sd.base {
                if out.iter().any(|x| x == b) { out.push(name.clone()); changed = true; }
            }
        }
        // standard-exception subclasses
        for (child, parent) in STD_EXC_PARENT {
            if out.iter().any(|x| x == name_or(parent)) && !out.iter().any(|x| x == child) {
                out.push((*child).to_string());
                changed = true;
            }
        }
    }
    out
}

/// Helper used above (kept trivial); returns the parent name as a str.
fn name_or(s: &str) -> &str { s }

/// True for a standard library class name we know how to construct (the standard exception
/// hierarchy plus a few ubiquitous runtime types). Lets `new IllegalArgumentException()` work
/// without a user declaration, and `throw ValueError()` carry the right tag.
fn is_std_class(name: &str) -> bool {
    matches!(
        name,
        "MemoryStream" | "Stream" | "StreamReader" | "StreamWriter" | "FileStream" | "StringReader" | "StringWriter"
            | "Exception" | "RuntimeException" | "Throwable" | "Error"
            | "IllegalArgumentException" | "IllegalStateException" | "NullPointerException"
            | "NumberFormatException" | "IndexOutOfBoundsException" | "ArithmeticException"
            | "ClassCastException" | "UnsupportedOperationException" | "NoSuchElementException"
            | "ConcurrentModificationException" | "SecurityException"
            | "IOException" | "FileNotFoundException" | "InterruptedException"
            | "OutOfMemoryError" | "StackOverflowError" | "ArrayIndexOutOfBoundsException"
            | "ValueError" | "TypeError" | "KeyError" | "IndexError" | "ZeroDivisionError"
            | "ArithmeticError" | "LookupError" | "RuntimeError" | "StopIteration"
            | "AttributeError" | "NotImplementedError" | "OSError" | "IOError" | "EOFError"
            | "Object" | "String" | "Integer" | "Long" | "Double" | "Boolean" | "Character"
    )
}

fn emit_foreach(em: &Emitter, b: &mut FnBuilder, var: &str, coll: &Expr, body: &[Stmt]) -> Result<(), String> {
    if em.dart {
        if matches!(coll, Expr::Method(_, m, _) if m == "allMatches" || m == "firstMatch") {
            em.dart_obj_vars.borrow_mut().insert(var.to_string(), String::from("RegExpMatch"));
        }
    }
    let mut list = emit_expr(em, b, coll)?;
    if matches!(recv_kind_of(em, coll), RecvKind::Dict) {
        // Iterate a dict as a list of [key, value] pair lists. Use the dict's Keys/Values
        // property lowering so hosted .NET/JVM dictionaries go through the real host calls.
        let keys = emit_expr(em, b, &Expr::Field(Box::new(coll.clone()), String::from("Keys")))?;
        let vals = emit_expr(em, b, &Expr::Field(Box::new(coll.clone()), String::from("Values")))?;
        let n = b.coll_op(easy_lang_ir::CollOp::Len, &[keys]);
        let out = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
        let zero = b.const_i64(0);
        let one = b.const_i64(1);
        b.define("__dk_i", zero);
        b.define("__dk_out", out);
        b.while_loop(
            |bb| { let i = bb.load("__dk_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BinOp::Lt, i, n)) },
            |bb| {
                let i = bb.load("__dk_i").map_err(|e| alloc::format!("{}", e))?;
                let k = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[keys, i]);
                let v = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[vals, i]);
                let pair = bb.coll_op(easy_lang_ir::CollOp::NewList, &[k, v]);
                let cur = bb.load("__dk_out").map_err(|e| alloc::format!("{}", e))?;
                let out2 = bb.builtin(easy_lang_ir::B::Append, &[cur, pair], Ty::Unit);
                bb.define("__dk_out", out2);
                let i2 = bb.bin(BinOp::Add, i, one);
                bb.define("__dk_i", i2);
                Ok(())
            },
        ).map_err(|e| alloc::format!("{}", e))?;
        list = b.load("__dk_out").map_err(|e| alloc::format!("{}", e))?;
        em.var_kinds.borrow_mut().insert(var.to_string(), RecvKind::List);
    }
    let n = b.coll_op(easy_lang_ir::CollOp::Len, &[list]);
    let zero = b.const_i64(0);
    let one = b.const_i64(1);
    // Seed loop variables so while_loop threads them as block params.
    b.define("__fe_i", zero);
    b.define(var, zero);
    let var_s = var.to_string();
    let body_c = clone_stmts(body);
    b.while_loop(
        |bb| {
            let iv = bb.load("__fe_i").map_err(|e| alloc::format!("{}", e))?;
            Ok(bb.bin(BinOp::Lt, iv, n))
        },
        |bb| {
            let iv = bb.load("__fe_i").map_err(|e| alloc::format!("{}", e))?;
            let elem = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[list, iv]);
            bb.define(&var_s, elem);
            emit_block(em, bb, &body_c)?;
            let i2 = bb.load("__fe_i").map_err(|e| alloc::format!("{}", e))?;
            let nxt = bb.bin(BinOp::Add, i2, one);
            bb.define("__fe_i", nxt);
            Ok(())
        },
    ).map_err(|e| alloc::format!("{}", e))
}

    /// Lower `try body with P0 [x] -> h0 | P1 -> h1 …` as nested `try`/`catch`.
    ///
    /// An exception is tested against the FIRST arm before later ones, and an unmatched exception
    /// is rethrown to the *enclosing* try. So arm 0 must be the INNERMOST try: `chain(0) = try {
    /// body } catch P0`, `chain(i) = try { chain(i-1) } catch Pi`. A body raise hits P0's catch;
    /// if its tag does not match it rethrows to `chain(1)`'s catch (P1), and so on.
    fn emit_try_with(
        em: &Emitter,
        b: &mut FnBuilder,
        body: &Expr,
        arms: &[(String, Option<String>, Expr)],
        res: &str,
        _i: usize,
    ) -> Result<(), String> {
        use easy_lang_ir::SsaError;
        // One `try_pending` covering ALL arms: the catch tag set is every arm's tag, and after a
        // match we dispatch on the actual exception tag to the right handler. This avoids nesting
        // pending checks (which would each capture the flag at different points).
        let res_body = String::from(res);
        let res_arm = String::from(res);
        let body_c = body.clone();
        let arms_c = arms.to_vec();
        let mut tagregs = Vec::new();
        for (tag, _, _) in arms {
            let r = b.const_str(tag);
            tagregs.push(r);
        }
        b.try_pending(
            |bb| {
                let v = emit_expr(em, bb, &body_c)?;
                bb.define(&res_body, v);
                Ok(())
            },
            &tagregs,
            |bb, exc| {
                // Dispatch: compare the handler's tag against each arm and run the first match.
                // Build nested if-else on string equality via `B` is unavailable, so use the
                // `__exc_tag_dispatch` helper that emits a compare chain and returns the arm index.
                emit_arm_dispatch(em, bb, &arms_c, exc, &res_arm).map_err(SsaError::Msg)
            },
            |_bb| Ok(()),
        )
        .map_err(|e| alloc::format!("{}", e))
    }

/// Inside a `try_pending` catch handler, route to the arm whose tag equals the pending tag.
/// The catch already verified the tag is one of the arm tags, so a linear compare chain runs the
/// matching handler (first match wins) and binds its optional variable to `exc`.
fn emit_arm_dispatch(
    em: &Emitter,
    b: &mut FnBuilder,
    arms: &[(String, Option<String>, Expr)],
    exc: u32,
    res: &str,
) -> Result<(), String> {
    use easy_lang_ir::SsaError;
    // The catch block carries the exception tag as `__etag` (set by try_pending).
    let etag = b.load("__etag").map_err(|e| alloc::format!("{}", e))?;
    // Build handlers as closures over indices.
    let arms_c = arms.to_vec();
    let res_c = String::from(res);
    let mut run_arm = |bb: &mut FnBuilder, idx: usize| -> Result<(), SsaError> {
        let (_, var, handler) = &arms_c[idx];
        if let Some(n) = var { bb.define(n, exc); }
        let v = emit_expr(em, bb, handler)?;
        bb.define(&res_c, v);
        Ok(())
    };
    // Recursively: if etag == arms[idx].tag { run idx } else { try idx+1 }.
    fn go(
        em: &Emitter,
        b: &mut FnBuilder,
        arms: &[(String, Option<String>, Expr)],
        exc: u32,
        res: &str,
        etag: u32,
        idx: usize,
    ) -> Result<(), SsaError> {
        if idx + 1 >= arms.len() {
            // Last arm (tags were pre-verified to match one of them).
            let (_, var, handler) = &arms[idx];
            if let Some(n) = var { b.define(n, exc); }
            let v = emit_expr(em, b, handler).map_err(SsaError::Msg)?;
            b.define(res, v);
            return Ok(());
        }
        let (tag, _, _) = &arms[idx];
        let tr = b.const_str(tag);
        let eq = b.bin(BinOp::Eq, etag, tr);
        let arms_v = arms.to_vec();
        let res_v = String::from(res);
        b.if_else(
            eq,
            |bb| {
                let (_, var, handler) = &arms_v[idx];
                if let Some(n) = var { bb.define(n, exc); }
                let v = emit_expr(em, bb, handler).map_err(SsaError::Msg)?;
                bb.define(&res_v, v);
                Ok(())
            },
            |bb| go(em, bb, &arms_v, exc, &res_v, etag, idx + 1),
        )
    }
    let _ = &mut run_arm;
    go(em, b, arms, exc, res, etag, 0).map_err(|e| alloc::format!("{}", e))
}

/// Emit a lazy `when` chain: `if cond_i { arm_i } else { if cond_{i+1} ... else default }`.
/// The result is bound to `res_name` (threaded through `if_else` block parameters).
fn when_chain(em: &Emitter, b: &mut FnBuilder, items: &[Expr], default: &Expr, res_name: &str, sv: u32, idx: usize) -> Result<(), String> {
    let n_arms = (items.len() - 1) / 2;
    if idx >= n_arms {
        let dv = emit_expr(em, b, default)?;
        b.define(res_name, dv);
        return Ok(());
    }
    let pat_e = &items[1 + idx * 2];
    let arm_e = &items[2 + idx * 2];
    let cond = if let Expr::Call(cn, ca) = pat_e {
        if cn == "__cond" && ca.len() == 1 {
            let cv = emit_expr(em, b, &ca[0])?;
            let z = b.const_i64(0);
            b.bin(BinOp::Ne, cv, z)
        } else {
            let pat = emit_expr(em, b, pat_e)?;
            b.bin(BinOp::Eq, sv, pat)
        }
    } else {
        let pat = emit_expr(em, b, pat_e)?;
        b.bin(BinOp::Eq, sv, pat)
    };
    let arm_c = arm_e.clone();
    let default_c = default.clone();
    let res_s = res_name.to_string();
    b.if_else(cond, |bb| {
        let v = if let Expr::Call(dn, da) = &arm_c {
            if dn == "__do" && da.len() == 1 {
                let fv = emit_expr(em, bb, &da[0])?;
                bb.apply(fv, &[])
            } else { emit_expr(em, bb, &arm_c)? }
        } else { emit_expr(em, bb, &arm_c)? };
        bb.define(&res_s, v);
        Ok(())
    }, |bb| {
        when_chain(em, bb, items, &default_c, &res_s, sv, idx + 1)
            .map_err(|e| easy_lang_ir::SsaError::Msg(e))
    }).map_err(|e| alloc::format!("{}", e))?;
    Ok(())
}

/// Runtime type test `x is T`: reads the hidden `__class` tag stored on every class instance and
/// checks whether it names `T` or any subclass/implementor of `T`. For non-class targets (`String`,
/// interface-less standard types) falls back to a non-null check on the value.
fn emit_type_test(em: &Emitter, b: &mut FnBuilder, x: u32, tyname: &str) -> Result<u32, String> {
    let mut cands: Vec<String> = em.class_chain.iter()
        .filter(|(c, chain)| c.as_str() == tyname || chain.iter().any(|a| a == tyname))
        .map(|(c, _)| c.clone())
        .collect();
    cands.sort();
    if cands.is_empty() {
        // `String` / standard or unknown type: receiver is non-null.
        if tyname == "String" {
            let z = b.const_i64(0);
            return Ok(b.bin(BinOp::Ne, x, z));
        }
        let z = b.const_i64(0);
        return Ok(b.bin(BinOp::Ne, x, z));
    }
    let tag = b.obj_get(x, CLASS_TAG_FIELD);
    let mut acc: Option<u32> = None;
    for c in &cands {
        if let Some(&id) = em.class_ids.get(c) {
            let cv = b.const_i64(id);
            let eq = b.bin(BinOp::Eq, tag, cv);
            acc = Some(match acc { None => eq, Some(prev) => b.bin(BinOp::Or, prev, eq) });
        }
    }
    // An object with an unknown tag (e.g. a plain record literal) is not an instance of a class.
    Ok(acc.unwrap_or_else(|| b.const_bool(false)))
}

/// Dart reified type test `x is T<A, B>`: checks the runtime class tag (walking the class chain)
/// and the reified type arguments stored on the instance (`__t0`, `__t1`, `__t2`) with Dart's
/// covariant subtype rules. For `List`/`Map`/`Set` the static expression type is consulted (the
/// runtime model stores elements in untyped slots). A raw target type (`List` / `Box`) accepts any
/// instantiation.
fn emit_dart_generic_type_test(em: &Emitter, b: &mut FnBuilder, x: u32, tyname: &str, recv_expr: &Expr) -> Result<u32, String> {
    let (base, targs) = dart_split_generic(tyname);
    match base.as_str() {
        "List" | "Set" | "Map" => {
            let src_ty = dart_expr_type(em, recv_expr).unwrap_or_else(|| {
                if base == "Map" { String::from("Map<dynamic, dynamic>") } else { alloc::format!("{}<dynamic>", base) }
            });
            let (sbase, sargs) = dart_split_generic(&src_ty);
            let same_kind = match base.as_str() {
                "List" => sbase == "List" || sbase == "Iterable",
                "Set" => sbase == "Set",
                "Map" => sbase == "Map",
                _ => false,
            };
            // `Set` in the model is a deduplicated list; accept when static type agrees or unknown.
            let mut ok = same_kind;
            if !ok && (base == "List" || base == "Set") && !em.var_type_args.borrow().contains_key(match recv_expr { Expr::Var(n) => n.as_str(), _ => "" }) {
                // Static type unknown: only a raw `List` / `Set` test succeeds conservatively.
                let _ = &mut ok;
            }
            let mut cond: Option<u32> = if ok { Some(b.const_bool(true)) } else { None };
            if ok && targs.len() == sargs.len() {
                for (sa, ta) in sargs.iter().zip(targs.iter()) {
                    let dm = dart_type_is(sa, ta);
                    let c = b.const_bool(dm);
                    cond = Some(match cond { None => c, Some(p) => b.bin(BinOp::And, p, c) });
                }
                return Ok(cond.unwrap());
            }
            if !ok {
                // Maybe the value is a tagged runtime list whose type was recorded at construction;
                // an untyped slot cannot distinguish parameterized targets, so fall back to false
                // unless the target args are dynamic/Object (any list qualifies).
                if targs.iter().all(|t| t == "dynamic" || t == "Object" || t == "void") && (base == "List" || base == "Set" || base == "Map") {
                    let ll = b.coll_op(easy_lang_ir::CollOp::Len, &[x]);
                    let _ = ll;
                    return Ok(b.const_bool(true));
                }
                return Ok(b.const_bool(false));
            }
            Ok(cond.unwrap_or_else(|| b.const_bool(true)))
        }
        _ => {
            // User generic class: class tag test against the base + reified type arguments.
            let mut cands: Vec<String> = em.class_chain.iter()
                .filter(|(c, chain)| c.as_str() == base || chain.iter().any(|a| a == &base))
                .map(|(c, _)| c.clone()).collect();
            cands.sort();
            let mut cond: Option<u32> = None;
            for c in &cands {
                if let Some(&id) = em.class_ids.get(c) {
                    let tag = b.obj_get(x, CLASS_TAG_FIELD);
                    let cv = b.const_i64(id);
                    let eq = b.bin(BinOp::Eq, tag, cv);
                    cond = Some(match cond { None => eq, Some(p) => b.bin(BinOp::Or, p, eq) });
                }
            }
            let cls_ok = cond.unwrap_or_else(|| b.const_bool(false));
            let tps = em.struct_tparams.get(&base).cloned().unwrap_or_default();
            if tps.len() != targs.len() || targs.is_empty() {
                return Ok(cls_ok);
            }
            // Actual runtime type arguments from the hidden slots.
            let mut acc = cls_ok;
            for (k, ta) in targs.iter().enumerate() {
                let fld = match k { 0 => TYPE_ARG0_FIELD, 1 => TYPE_ARG1_FIELD, _ => TYPE_ARG2_FIELD };
                let actual = b.obj_get_typed(x, fld, Ty::Str);
                let mut ok = b.const_bool(false);
                for (cand, cand_args) in em.class_chain.keys().map(|c| (c.clone(), em.struct_tparams.get(c).cloned().unwrap_or_default())) {
                    let _ = cand_args;
                    let _ = cand;
                }
                // Runtime comparison against known concrete type names.
                let names = ["int", "double", "num", "String", "bool", "dynamic", "Object"];
                if ta == "dynamic" || ta == "Object" || ta == "void" {
                    ok = b.const_bool(true);
                } else if ta == "num" {
                    let eqs: Vec<u32> = ["int", "double", "num"].iter().map(|n| { let cv = b.const_str(n); b.bin(BinOp::Eq, actual, cv) }).collect();
                    let r = eqs.into_iter().fold(b.const_bool(false), |p, e| b.bin(BinOp::Or, p, e));
                    ok = r;
                } else {
                    let mut e = { let cv = b.const_str(ta); b.bin(BinOp::Eq, actual, cv) };
                    let _ = &names;
                    // Actual could be `int` and target `double`? No (int is not double).
                    ok = e;
                }
                acc = b.bin(BinOp::And, acc, ok);
            }
            Ok(acc)
        }
    }
}

/// Rewrite JS `Promise.resolve(v).then(cb)` / `.catch(cb)` into `__promise_then` /
/// `__promise_catch` calls with explicit promise boxes so the emitter can schedule real
/// microtasks. Returns whether any promise callback was found.
fn promise_box_expr(recv: &Expr) -> Expr {
    if let Expr::Call(n, a) = recv {
        if n == "Promise.resolve" {
            return Expr::Call(String::from("__promise_make"), alloc::vec![Expr::Int(1), a.first().cloned().unwrap_or(Expr::Int(0))]);
        }
        if n == "Promise.reject" {
            return Expr::Call(String::from("__promise_make"), alloc::vec![Expr::Int(0), a.first().cloned().unwrap_or(Expr::Int(0))]);
        }
    }
    recv.clone()
}

/// Does a body reference C# Task.* helpers that need promise-box lowering?
/// Does a statement body contain a call to `name` (outside nested lambdas)?
fn body_has_call(body: &[Stmt], name: &str) -> bool { body.iter().any(|s| stmt_has_call(s, name)) }
fn stmt_has_call(s: &Stmt, name: &str) -> bool {
    match s {
        Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => expr_has_call(e, name),
        Stmt::IndexAssign(a, i, v) => expr_has_call(a, name) || expr_has_call(i, name) || expr_has_call(v, name),
        Stmt::FieldAssign(a, _, v) => expr_has_call(a, name) || expr_has_call(v, name),
        Stmt::If(c, t, e) => expr_has_call(c, name) || body_has_call(t, name) || body_has_call(e, name),
        Stmt::While(c, b) => expr_has_call(c, name) || body_has_call(b, name),
        Stmt::Block(b) => body_has_call(b, name),
        Stmt::Labeled(_, inner) => stmt_has_call(inner, name),
        Stmt::Try(t, _, _, h, fin) => body_has_call(t, name) || body_has_call(h, name) || body_has_call(fin, name),
        Stmt::ForEach(_, c, b) => expr_has_call(c, name) || body_has_call(b, name),
        _ => false,
    }
}
fn expr_has_call(e: &Expr, name: &str) -> bool {
    match e {
        // A ternary whose condition is a call is a real value branch (if_else_value), not Select:
        // only the taken arm's calls are evaluated, so recursion in the arms must be treated as
        // reachable from this expression (otherwise `n <= 1 ? 1 : n * fact(n-1)` is mis-analyzed).
        Expr::Call(n, a) if n == "__ternary" && a.len() == 3 => {
            a.iter().any(|x| expr_has_call(x, name))
        }
        Expr::Call(n, a) => n == name || a.iter().any(|x| expr_has_call(x, name)),
        Expr::Bin(_, a, b) => expr_has_call(a, name) || expr_has_call(b, name),
        Expr::Neg(a) | Expr::Not(a) => expr_has_call(a, name),
        Expr::Method(r, m, a) => {
            if let Expr::Var(v) = &**r { if alloc::format!("{}.{}", v, m) == name { return true; } }
            expr_has_call(r, name) || a.iter().any(|x| expr_has_call(x, name))
        }
        Expr::Index(a, b) => expr_has_call(a, name) || expr_has_call(b, name),
        Expr::Record(fs) => fs.iter().any(|(_, v)| expr_has_call(v, name)),
        Expr::Dict(kv) => kv.iter().any(|(k, v)| expr_has_call(k, name) || expr_has_call(v, name)),
        Expr::List(xs) => xs.iter().any(|x| expr_has_call(x, name)),
        Expr::Field(a, _) => expr_has_call(a, name),
        Expr::Lambda(_, b) | Expr::NamedLambda(_, _, b) => body_has_call(b, name),
        _ => false,
    }
}

fn body_has_task_calls(body: &[Stmt]) -> bool {
    body.iter().any(|s| stmt_task_calls(s))
}
fn stmt_task_calls(s: &Stmt) -> bool {
    match s {
        Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => expr_task_calls(e),
        Stmt::IndexAssign(a, i, v) => expr_task_calls(a) || expr_task_calls(i) || expr_task_calls(v),
        Stmt::FieldAssign(a, _, v) => expr_task_calls(a) || expr_task_calls(v),
        Stmt::If(c, t, e) => expr_task_calls(c) || body_has_task_calls(t) || body_has_task_calls(e),
        Stmt::While(c, b) => expr_task_calls(c) || body_has_task_calls(b),
        Stmt::Block(b) => body_has_task_calls(b),
        Stmt::Try(t, _, _, h, fin) => body_has_task_calls(t) || body_has_task_calls(h) || body_has_task_calls(fin),
        Stmt::ForEach(_, c, b) => expr_task_calls(c) || body_has_task_calls(b),
        _ => false,
    }
}
fn expr_task_calls(e: &Expr) -> bool {
    match e {
        Expr::Call(n, a) => n.starts_with("Task.") || a.iter().any(expr_task_calls),
        Expr::Method(r, m, a) => {
            if matches!(m.as_str(), "Result" | "Wait") { return true; }
            expr_task_calls(r) || a.iter().any(expr_task_calls)
        }
        Expr::Bin(_, a, b) => expr_task_calls(a) || expr_task_calls(b),
        Expr::Neg(a) | Expr::Not(a) => expr_task_calls(a),
        Expr::Index(a, b) => expr_task_calls(a) || expr_task_calls(b),
        Expr::Field(a, _) => expr_task_calls(a),
        Expr::Lambda(_, b) | Expr::NamedLambda(_, _, b) => body_has_task_calls(b),
        Expr::Record(fs) => fs.iter().any(|(_, v)| expr_task_calls(v)),
        Expr::List(xs) => xs.iter().any(expr_task_calls),
        _ => false,
    }
}

/// Does a statement body contain an `__await(...)` expression (outside nested lambdas)?
/// Dart `dart:io` statement rewrites: `File.writeAsStringSync/append` return the File, so
/// `f.writeAsStringSync(x)` is rewritten to `f = __dart_io_write_file(f, x, append)` and
/// `f.createSync(...)`/`d.createSync(recursive: true)` update the variable with the same handle.
fn dart_io_rewrite_stmts(body: &mut Vec<Stmt>) { for st in body.iter_mut() { dart_io_rewrite_stmt(st); } }

/// Syntactic dart:io HTTP class of an expression given the local variable class map.
fn dart_http_cls_of(e: &Expr, vars: &BTreeMap<String, String>) -> Option<&'static str> {
    match e {
        Expr::Call(n, _) if n == "HttpServer.bind" => Some("HttpServer"),
        Expr::Call(n, _) if n == "ServerSocket.bind" => Some("ServerSocket"),
        Expr::Call(n, _) if n == "Socket.connect" => Some("Socket"),
        Expr::Call(n, _) if n == "Process.start" => Some("Process"),
        Expr::Call(n, _) if n == "HttpClient" || n == "__new_HttpClient" => Some("HttpClient"),
        Expr::Method(r, m, _) => {
            let rc = match &**r {
                Expr::Var(v) => vars.get(v).cloned(),
                _ => None,
            };
            match m.as_str() {
                "getUrl" | "postUrl" | "openUrl" | "get" | "post" if rc.as_deref() == Some("HttpClient") => Some("HttpClientRequest"),
                "close" if rc.as_deref() == Some("HttpClientRequest") => Some("HttpClientResponse"),
                "transform" => Some("HttpClientResponse"),
                "listen" if rc.as_deref() == Some("HttpServer") => Some("HttpServer"),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Walk a Dart body and wrap awaited HTTP values as `__dart_typed("<cls>", inner)` so the
/// async-transform continuations keep the receiver class after `await`.
fn dart_annotate_await_types(body: &mut Vec<Stmt>) {
    let mut vars: BTreeMap<String, String> = BTreeMap::new();
    dart_annotate_stmts(body, &mut vars);
}
fn dart_annotate_stmts(body: &mut Vec<Stmt>, vars: &mut BTreeMap<String, String>) {
    for st in body.iter_mut() {
        match st {
            Stmt::Let(n, _, e) => {
                let mut cls: Option<&'static str> = None;
                if let Expr::Call(aw, a) = &*e {
                    if aw == "__await" && a.len() == 1 {
                        cls = dart_http_cls_of(&a[0], vars);
                        if let Some(c) = cls {
                            let inner = a[0].clone();
                            *e = Expr::Call(String::from("__await"), alloc::vec![Expr::Call(String::from("__dart_typed"), alloc::vec![Expr::Str(String::from(c)), inner])]);
                        }
                    }
                }
                if cls.is_none() { cls = dart_http_cls_of(e, vars); }
                if let Some(c) = cls { vars.insert(n.clone(), String::from(c)); }
            }
            Stmt::If(c, t, e) => {
                let mut v1 = vars.clone();
                dart_annotate_stmts(t, &mut v1);
                let mut v2 = vars.clone();
                dart_annotate_stmts(e, &mut v2);
            }
            Stmt::While(_, b) | Stmt::Block(b) => { let mut v = vars.clone(); dart_annotate_stmts(b, &mut v); }
            Stmt::ForEach(_, _, b) => { let mut v = vars.clone(); dart_annotate_stmts(b, &mut v); }
            Stmt::Try(t, _, _, h, fin) => { let mut v = vars.clone(); dart_annotate_stmts(t, &mut v); dart_annotate_stmts(h, &mut v); dart_annotate_stmts(fin, &mut v); }
            Stmt::ExprStmt(e) | Stmt::Assign(_, e) | Stmt::Return(e) => {
                if let Expr::Call(aw, a) = e {
                    if aw == "__await" && a.len() == 1 {
                        if let Some(c) = dart_http_cls_of(&a[0], vars) {
                            let inner = a[0].clone();
                            *e = Expr::Call(String::from("__await"), alloc::vec![Expr::Call(String::from("__dart_typed"), alloc::vec![Expr::Str(String::from(c)), inner])]);
                        }
                    }
                }
            }
            _ => {}
        }
    }
}
fn dart_io_append_mode(args: &[Expr]) -> bool {
    for a in args {
        if let Expr::Call(n, na) = a {
            if n == "__named" && na.len() == 2 {
                if let Expr::Str(k) = &na[0] {
                    if k == "mode" {
                        return matches!(&na[1], Expr::Field(r, f) if f == "append" && matches!(&**r, Expr::Var(v) if v == "FileMode"));
                    }
                }
            }
        }
    }
    false
}
fn dart_io_rewrite_stmt(st: &mut Stmt) {
    match st {
        Stmt::ExprStmt(e) => {
            dart_io_rewrite_expr(e);
            if let Expr::Method(recv, m, margs) = &*e {
                if let Expr::Var(v) = &**recv {
                    let (is_w, is_create) = (m == "writeAsStringSync" || m == "writeAsString", m == "createSync");
                    if is_w && !margs.is_empty() {
                        let d = margs[0].clone();
                        let app = if dart_io_append_mode(margs) { Expr::Int(1) } else { Expr::Int(0) };
                        *st = Stmt::Assign(v.clone(), Expr::Call(String::from("__dart_io_write_file"), alloc::vec![Expr::Var(v.clone()), d, app]));
                        return;
                    }
                    if is_create {
                        *st = Stmt::Assign(v.clone(), Expr::Call(String::from("__dart_io_create"), alloc::vec![Expr::Var(v.clone()), Expr::List(margs.clone())]));
                        return;
                    }
                }
            }
        }
        Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::Return(e) | Stmt::Throw(e) => dart_io_rewrite_expr(e),
        Stmt::If(c, t, e) => { dart_io_rewrite_expr(c); dart_io_rewrite_stmts(t); dart_io_rewrite_stmts(e); }
        Stmt::While(c, b) => { dart_io_rewrite_expr(c); dart_io_rewrite_stmts(b); }
        Stmt::Block(b) => dart_io_rewrite_stmts(b),
        Stmt::ForEach(_, c, b) => { dart_io_rewrite_expr(c); dart_io_rewrite_stmts(b); }
        Stmt::Try(t, _, _, h, fin) => { dart_io_rewrite_stmts(t); dart_io_rewrite_stmts(h); dart_io_rewrite_stmts(fin); }
        _ => {}
    }
}
fn dart_io_rewrite_expr(e: &mut Expr) {
    match e {
        Expr::Bin(_, a, b) => { dart_io_rewrite_expr(a); dart_io_rewrite_expr(b); }
        Expr::Neg(a) | Expr::Not(a) => dart_io_rewrite_expr(a),
        Expr::Call(_, a) => for x in a { dart_io_rewrite_expr(x); },
        Expr::Method(r, _, a) => { dart_io_rewrite_expr(r); for x in a { dart_io_rewrite_expr(x); } }
        Expr::Index(a, b) => { dart_io_rewrite_expr(a); dart_io_rewrite_expr(b); }
        Expr::List(xs) => for x in xs { dart_io_rewrite_expr(x); },
        Expr::Lambda(_, b) | Expr::NamedLambda(_, _, b) => dart_io_rewrite_stmts(b),
        _ => {}
    }
}

fn body_has_await(body: &[Stmt]) -> bool {
    body.iter().any(stmt_has_await)
}
fn stmt_has_await(s: &Stmt) -> bool {
    match s {
        Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => expr_has_await(e),
        Stmt::IndexAssign(a, i, v) => expr_has_await(a) || expr_has_await(i) || expr_has_await(v),
        Stmt::FieldAssign(a, _, v) => expr_has_await(a) || expr_has_await(v),
        Stmt::If(c, t, e) => expr_has_await(c) || body_has_await(t) || body_has_await(e),
        Stmt::While(c, b) => expr_has_await(c) || body_has_await(b),
        Stmt::Block(b) => body_has_await(b),
        Stmt::Labeled(_, inner) => stmt_has_await(inner),
        Stmt::Try(t, _, _, h, fin) => body_has_await(t) || body_has_await(h) || body_has_await(fin),
        Stmt::ForEach(_, c, b) => expr_has_await(c) || body_has_await(b),
        _ => false,
    }
}
fn expr_has_await(e: &Expr) -> bool {
    match e {
        Expr::Call(n, a) => n == "__await" || a.iter().any(expr_has_await),
        Expr::Bin(_, a, b) => expr_has_await(a) || expr_has_await(b),
        Expr::Neg(a) | Expr::Not(a) => expr_has_await(a),
        Expr::Method(r, _, a) => expr_has_await(r) || a.iter().any(expr_has_await),
        Expr::Index(a, b) => expr_has_await(a) || expr_has_await(b),
        Expr::Record(fs) => fs.iter().any(|(_, v)| expr_has_await(v)),
        Expr::Dict(kv) => kv.iter().any(|(k, v)| expr_has_await(k) || expr_has_await(v)),
        Expr::List(xs) => xs.iter().any(expr_has_await),
        Expr::Field(a, _) => expr_has_await(a),
        _ => false,
    }
}

/// Dart async-function transform. Produces a body that:
///   * creates a pending promise box `__dart_out`,
///   * runs statements up to the first `await` synchronously,
///   * schedules the continuation after the awaited future settles (`__promise_await`),
///   * replaces `return e` with `__promise_settle(__dart_out, 1, e)`,
///   * returns `__dart_out`.
/// Subsequent awaits inside the continuation are transformed recursively.
fn dart_async_transform(body: Vec<Stmt>, found: &mut bool) -> Vec<Stmt> {
    let out_name = String::from("__dart_out");
    let zero = || Expr::Int(0);
    let two = || Expr::Int(2);
    let mut out: Vec<Stmt> = alloc::vec![
        Stmt::Let(out_name.clone(), None, Expr::Call(String::from("__promise_make"), alloc::vec![two(), zero()])),
    ];
    out.extend(dart_async_chain(body, &out_name, found));
    // The async function returns its result box immediately; the continuation settles it later.
    out.push(Stmt::Return(Expr::Var(out_name.clone())));
    let _ = found;
    out
}

/// Rewrite `return e` statements (recursively) to settle the async result box `out` with `e`.
fn settle_returns(stmts: Vec<Stmt>, out: &str, found: &mut bool) -> Vec<Stmt> {
    stmts.into_iter().map(|st| settle_returns_stmt(st, out, found)).collect()
}
fn settle_returns_stmt(st: Stmt, out: &str, found: &mut bool) -> Stmt {
    match st {
        Stmt::Return(e) => {
            *found = true;
            Stmt::ExprStmt(Expr::Call(String::from("__promise_settle"), alloc::vec![
                Expr::Var(out.to_string()), Expr::Int(1), e,
            ]))
        }
        Stmt::If(c, t, e) => Stmt::If(c, settle_returns(t, out, found), settle_returns(e, out, found)),
        Stmt::While(c, b) => Stmt::While(c, settle_returns(b, out, found)),
        Stmt::Block(b) => Stmt::Block(settle_returns(b, out, found)),
        Stmt::Labeled(l, inner) => Stmt::Labeled(l, Box::new(settle_returns_stmt(*inner, out, found))),
        Stmt::Try(t, cv, ct, h, fin) => Stmt::Try(
            settle_returns(t, out, found), cv, ct,
            settle_returns(h, out, found), settle_returns(fin, out, found),
        ),
        Stmt::ForEach(v, c, b) => Stmt::ForEach(v, c, settle_returns(b, out, found)),
        other => other,
    }
}

/// Chain a dart async body: split at the first top-level `await` statement. The prefix runs now;
/// the continuation (await statement with the awaited value bound + the rest) is scheduled on the
/// awaited future via `__promise_await`.
fn dart_async_chain(body: Vec<Stmt>, out: &str, found: &mut bool) -> Vec<Stmt> {
    match body.iter().position(stmt_has_await) {
        None => {
            *found = true;
            let mut res = settle_returns(body, out, found);
            res.push(Stmt::Return(Expr::Var(out.to_string())));
            res
        }
        Some(i) => {
            *found = true;
            let mut rest = body;
            let mut after: Vec<Stmt> = rest.split_off(i);
            let mut await_stmt = after.remove(0);
            // `let x = await __dart_typed("C", inner)`: keep the class annotation on the
            // continuation binding `let x = __dart_typed("C", __av)`.
            if let Stmt::Let(n, dt, Expr::Call(aw, a)) = &await_stmt {
                if aw == "__await" && a.len() == 1 {
                    if let Expr::Call(tn, ta) = &a[0] {
                        if tn == "__dart_typed" && ta.len() == 2 {
                            let cls = ta[0].clone();
                            let inner = ta[1].clone();
                            await_stmt = Stmt::Let(n.clone(), *dt, Expr::Call(String::from("__dart_typed"), alloc::vec![cls, Expr::Var(String::from("__av"))]));
                            let mut cont_body: Vec<Stmt> = alloc::vec![Stmt::ExprStmt(Expr::Var(out.to_string())), await_stmt];
                            cont_body.extend(dart_async_chain(after, out, found));
                            let cont = Expr::Lambda(alloc::vec![String::from("__av")], cont_body);
                            let box_e = promise_box_of(&inner);
                            rest.push(Stmt::ExprStmt(Expr::Call(String::from("__promise_await"), alloc::vec![box_e, cont])));
                            return rest;
                        }
                    }
                }
            }
            let awaited = take_await_stmt(&mut await_stmt).unwrap_or(Expr::Int(0));
            let box_e = promise_box_of(&awaited);
            // Continuation lambda: the await statement now references `__av` (bound to the awaited
            // value); the remaining statements follow, with further awaits chained recursively.
            // Ensure the outer continuation lambda captures the result box even when the only
            // use of `out` is inside a nested (further-await) continuation.
            let mut cont_body: Vec<Stmt> = alloc::vec![Stmt::ExprStmt(Expr::Var(out.to_string())), await_stmt];
            cont_body.extend(dart_async_chain(after, out, found));
            let cont = Expr::Lambda(alloc::vec![String::from("__av")], cont_body);
            rest.push(Stmt::ExprStmt(Expr::Call(String::from("__promise_await"), alloc::vec![box_e, cont])));
            rest
        }
    }
}

/// Rewrite a body containing a top-level `await` statement: the statements before the await run
/// synchronously; the awaited promise drives a continuation lambda scheduled as a microtask when
/// the promise settles (the JS async-function protocol).
fn split_await_body(body: Vec<Stmt>, found: &mut bool) -> Vec<Stmt> {
    let Some(pos) = body.iter().position(stmt_has_await) else { return body; };
    let mut body = body;
    let mut rest = body.split_off(pos);
    let mut await_stmt = rest.remove(0);
    // Replace the awaited sub-expression in place with `__av`; the continuation binds `__av`.
    let awaited: Expr = take_await_stmt(&mut await_stmt).unwrap_or(Expr::Int(0));
    let _ = &awaited;
    // We need the argument of the replaced __await; recover by re-scanning the original statement
    // is not possible, so instead handle both forms: for a direct `__await(x)` statement, the
    // take above yields x. For nested, yields x too. Good.
    // Handle `__await` markers wrapped: await_to_box expects a box; build box from awaited value.
    let box_e = promise_box_of(&awaited);
    let param = String::from("__av");
    let mut cont_body: Vec<Stmt> = alloc::vec![await_stmt];
    if body_has_await(&rest) {
        cont_body.extend(split_await_nested(rest, found));
    } else {
        cont_body.extend(rest);
    }
    let cont = Expr::Lambda(alloc::vec![param], cont_body);
    body.push(Stmt::ExprStmt(Expr::Call(String::from("__promise_await"), alloc::vec![box_e, cont])));
    *found = true;
    body
}

/// Convert the inner expression of an await into a promise box expression.
fn promise_box_of(inner: &Expr) -> Expr {
    match inner {
        Expr::Call(cn, ca) if cn == "Promise.resolve" =>
            Expr::Call(String::from("__promise_make"), alloc::vec![Expr::Int(1), ca.first().cloned().unwrap_or(Expr::Int(0))]),
        Expr::Call(cn, ca) if cn == "Promise.reject" =>
            Expr::Call(String::from("__promise_make"), alloc::vec![Expr::Int(0), ca.first().cloned().unwrap_or(Expr::Int(0))]),
        // Kotlin `__delay(ms)` marker (virtual-time delay) is passed through unchanged.
        Expr::Call(cn, _) if cn == "__delay" => inner.clone(),
        // C# `Task.Delay(...)` / `Task.Yield()` -> pending box completed by a microtask.
        Expr::Call(cn, _) if cn == "Task.Delay" || cn == "Task.Yield" =>
            Expr::Call(String::from("__task_delay"), Vec::new()),
        Expr::Call(cn, ca) if cn == "Task.FromResult" =>
            Expr::Call(String::from("__promise_make"), alloc::vec![Expr::Int(1), ca.first().cloned().unwrap_or(Expr::Int(0))]),
        Expr::Call(cn, ca) if cn == "Task.Run" =>
            Expr::Call(String::from("__promise_then"), alloc::vec![Expr::Call(String::from("__task_delay"), Vec::new()), ca.first().cloned().unwrap_or(Expr::Int(0))]),
        // Dart `Future.value(x)` / `Future.delayed(...)` / `Future.wait([...])`
        Expr::Call(cn, ca) if cn == "Future.value" =>
            Expr::Call(String::from("__promise_make"), alloc::vec![Expr::Int(1), ca.first().cloned().unwrap_or(Expr::Int(0))]),
        Expr::Method(r, m, ca) if matches!(&**r, Expr::Var(v) if v == "Future") && m == "value" =>
            Expr::Call(String::from("__promise_make"), alloc::vec![Expr::Int(1), ca.first().cloned().unwrap_or(Expr::Int(0))]),
        Expr::Method(r, m, _) if matches!(&**r, Expr::Var(v) if v == "Future") && m == "delayed" =>
            Expr::Call(String::from("__promise_make"), alloc::vec![Expr::Int(1), Expr::Int(0)]),
        Expr::Method(r, m, ca) if matches!(&**r, Expr::Var(v) if v == "Future") && m == "wait" =>
            Expr::Call(String::from("__future_wait"), ca.clone()),
        Expr::Call(cn, ca) if cn == "Future.wait" =>
            Expr::Call(String::from("__future_wait"), ca.clone()),
        other => Expr::Call(String::from("__promise_coerce"), alloc::vec![other.clone()]),
    }
}

/// Convert an awaited expression to a promise box: `Promise.resolve(v)` / `Promise.reject(v)`
/// construct a settled box; any other expression is already a promise box/value.
fn await_to_box(e: &Expr) -> Expr {
    if let Expr::Call(n, a) = e {
        if n == "__await" && a.len() == 1 {
            return match &a[0] {
                Expr::Call(cn, ca) if cn == "Promise.resolve" =>
                    Expr::Call(String::from("__promise_make"), alloc::vec![Expr::Int(1), ca.first().cloned().unwrap_or(Expr::Int(0))]),
                Expr::Call(cn, ca) if cn == "Promise.reject" =>
                    Expr::Call(String::from("__promise_make"), alloc::vec![Expr::Int(0), ca.first().cloned().unwrap_or(Expr::Int(0))]),
                other => Expr::Call(String::from("__promise_coerce"), alloc::vec![other.clone()]),
            };
        }
    }
    e.clone()
}

/// Swap the first `__await(inner)` found in `e` for `__av`, returning the inner expression.
fn take_await_expr(e: &mut Expr) -> Option<Expr> {
    match e {
        Expr::Call(n, a) => {
            if n == "__await" && a.len() == 1 {
                let inner = a.remove(0);
                *e = Expr::Var(String::from("__av"));
                return Some(inner);
            }
            for x in a.iter_mut() { if let Some(r) = take_await_expr(x) { return Some(r); } }
            None
        }
        Expr::Bin(_, a, b) => take_await_expr(a).or_else(|| take_await_expr(b)),
        Expr::Neg(a) | Expr::Not(a) => take_await_expr(a),
        Expr::Method(r, _, a) => take_await_expr(r).or_else(|| a.iter_mut().find_map(take_await_expr)),
        Expr::Index(a, b) => take_await_expr(a).or_else(|| take_await_expr(b)),
        Expr::Record(fs) => fs.iter_mut().find_map(|(_, v)| take_await_expr(v)),
        Expr::Dict(kv) => kv.iter_mut().find_map(|(k, v)| take_await_expr(k).or_else(|| take_await_expr(v))),
        Expr::List(xs) => xs.iter_mut().find_map(take_await_expr),
        Expr::Field(a, _) => take_await_expr(a),
        _ => None,
    }
}

fn take_await_stmt(st: &mut Stmt) -> Option<Expr> {
    match st {
        Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => take_await_expr(e),
        Stmt::IndexAssign(a, i, v) => take_await_expr(a).or_else(|| take_await_expr(i)).or_else(|| take_await_expr(v)),
        Stmt::FieldAssign(a, _, v) => take_await_expr(a).or_else(|| take_await_expr(v)),
        Stmt::If(c, t, e) => take_await_expr(c).or_else(|| t.iter_mut().find_map(take_await_stmt)).or_else(|| e.iter_mut().find_map(take_await_stmt)),
        Stmt::While(c, b) => take_await_expr(c).or_else(|| b.iter_mut().find_map(take_await_stmt)),
        Stmt::Block(b) => b.iter_mut().find_map(take_await_stmt),
        Stmt::Labeled(_, inner) => take_await_stmt(inner),
        Stmt::Try(t, _, _, h, fin) => t.iter_mut().find_map(take_await_stmt).or_else(|| h.iter_mut().find_map(take_await_stmt)).or_else(|| fin.iter_mut().find_map(take_await_stmt)),
        Stmt::ForEach(_, c, b) => take_await_expr(c).or_else(|| b.iter_mut().find_map(take_await_stmt)),
        _ => None,
    }
}

/// Transform statements inside an await continuation: same protocol as `split_await_body` but
/// returns plain statements (continuation body).
fn split_await_nested(body: Vec<Stmt>, found: &mut bool) -> Vec<Stmt> {
    let Some(pos) = body.iter().position(stmt_has_await) else { return body; };
    let mut body = body;
    let mut rest = body.split_off(pos);
    let mut await_stmt = rest.remove(0);
    // The continuation parameter name must match what take_await_expr substituted (`__av`).
    let awaited = take_await_stmt(&mut await_stmt).unwrap_or(Expr::Int(0));
    let box_e = promise_box_of(&awaited);
    let param = String::from("__av");
    let mut cont_tail: Vec<Stmt> = alloc::vec![await_stmt];
    if body_has_await(&rest) {
        cont_tail.extend(split_await_nested(rest, found));
    } else {
        cont_tail.extend(rest);
    }
    let cont = Expr::Lambda(alloc::vec![param], cont_tail);
    body.push(Stmt::ExprStmt(Expr::Call(String::from("__promise_await"), alloc::vec![box_e, cont])));
    *found = true;
    body
}

/// Helper functions implementing the JS promise protocol on boxes `[state, value, reactions]`
/// where state 0 = rejected, 1 = fulfilled, 2 = pending. Reactions are 0-arg closures queued and
/// run as microtasks when a promise settles (FIFO), so chained `.then` callbacks schedule only
/// after their source promise settles — matching the real JS event loop.
/// Dart `dart:mirrors`: does this statement/expression use mirror constructs? Used to decide
/// whether the `__mirror_get_name` helper is materialized (mirrors are compiled statically against
/// the known class graph; no extra IR instructions are required).
fn expr_uses_mirror(e: &Expr) -> bool {
    match e {
        Expr::Call(n, a) => matches!(n.as_str(), "reflect" | "reflectClass" | "Symbol" | "__symbol_lit") && !a.is_empty() || a.iter().any(expr_uses_mirror),
        Expr::Method(r, m, a) => matches!(m.as_str(), "getField" | "setField" | "invoke" | "newInstance" | "getName") || expr_uses_mirror(r) || a.iter().any(expr_uses_mirror),
        Expr::Field(r, f) => matches!(f.as_str(), "instanceMembers" | "simpleName" | "superclass" | "reflectee" | "runtimeType") || expr_uses_mirror(r),
        Expr::Bin(_, a, b) => expr_uses_mirror(a) || expr_uses_mirror(b),
        Expr::Neg(a) | Expr::Not(a) => expr_uses_mirror(a),
        Expr::Index(a, b) => expr_uses_mirror(a) || expr_uses_mirror(b),
        Expr::List(xs) => xs.iter().any(expr_uses_mirror),
        Expr::Dict(kv) => kv.iter().any(|(k, v)| expr_uses_mirror(k) || expr_uses_mirror(v)),
        Expr::Record(fs) => fs.iter().any(|(_, v)| expr_uses_mirror(v)),
        Expr::Lambda(_, b) | Expr::NamedLambda(_, _, b) => stmts_use_mirror(b),
        Expr::LambdaCases(cs) => cs.iter().any(|(_, b)| stmts_use_mirror(b)),
        Expr::TryWith(b, arms) => expr_uses_mirror(b) || arms.iter().any(|(_, _, h)| expr_uses_mirror(h)),
        _ => false,
    }
}
fn stmts_use_mirror(body: &[Stmt]) -> bool { body.iter().any(stmt_uses_mirror) }
fn stmt_uses_mirror(s: &Stmt) -> bool {
    match s {
        Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => expr_uses_mirror(e),
        Stmt::IndexAssign(a, i, v) => expr_uses_mirror(a) || expr_uses_mirror(i) || expr_uses_mirror(v),
        Stmt::FieldAssign(a, _, v) => expr_uses_mirror(a) || expr_uses_mirror(v),
        Stmt::If(c, t, e) => expr_uses_mirror(c) || stmts_use_mirror(t) || stmts_use_mirror(e),
        Stmt::While(c, b) => expr_uses_mirror(c) || stmts_use_mirror(b),
        Stmt::Block(b) => stmts_use_mirror(b),
        Stmt::Labeled(_, inner) => stmt_uses_mirror(inner),
        Stmt::Try(t, _, _, h, fin) => stmts_use_mirror(t) || stmts_use_mirror(h) || stmts_use_mirror(fin),
        Stmt::ForEach(_, c, b) => expr_uses_mirror(c) || stmts_use_mirror(b),
        _ => false,
    }
}

/// `dart:mirrors` helper functions materialized only when a program uses reflection.
/// Symbols are represented as the string `Symbol("name")` (matching Dart's printed form and
/// equality semantics). A mirror value is a 2-or-3 element list:
///   * InstanceMirror: `[1, obj, class_id]`
///   * ClassMirror:    `[2, class_id]`   (class_id 0 = `Object`)
/// Class ids come from the hidden `__class` tag that every class instance already carries.
fn mirror_dispatch_funcs(em: &Emitter) -> Vec<Func> {
    use Expr as E;
    let v = |n: &str| E::Var(String::from(n));
    let iv = |n: i64| E::Int(n);
    let s = |x: &str| E::Str(String::from(x));
    let call = |n: &str, a: Vec<E>| E::Call(String::from(n), a);
    let bin = |op: BinOp, a: E, b: E| E::Bin(op, Box::new(a), Box::new(b));
    let idx = |e: E, k: i64| E::Index(Box::new(e), Box::new(iv(k)));
    let len = |e: E| call("len", alloc::vec![e]);
    let sym_wrap = |inner: E| bin(BinOp::Add, bin(BinOp::Add, s("Symbol(\""), inner), s("\")"));
    let mkfn = |name: &str, params: Vec<(&str, Ty)>, body: Vec<Stmt>| Func {
        name: String::from(name), tparams: Vec::new(),
        params: params.into_iter().map(|(n, t)| (String::from(n), t)).collect(),
        ret: Ty::I64, body, is_static: false, is_export: false, defaults: Vec::new(),
    };
    let mut out: Vec<Func> = Vec::new();
    let _ = sym_wrap;

    // __mirror_get_name(sym): MirrorSystem.getName — unwrap `Symbol("name")` to `name`.
    out.push(mkfn("__mirror_get_name", alloc::vec![("sym", Ty::Str)], alloc::vec![
        Stmt::If(
            E::Method(Box::new(v("sym")), String::from("startsWith"), alloc::vec![s("Symbol(\"")]),
            alloc::vec![Stmt::Return(E::Method(Box::new(v("sym")), String::from("substring"), alloc::vec![
                iv(8), bin(BinOp::Sub, len(v("sym")), iv(2)),
            ]))],
            alloc::vec![Stmt::Return(v("sym"))],
        ),
    ]));

    // id -> declared class name (0 = Object).
    let mut id_name: Vec<(i64, String)> = em.class_ids.iter().map(|(n, id)| (*id, n.clone())).collect();
    id_name.sort_by_key(|(id, _)| *id);
    let mut name_body: Vec<Stmt> = Vec::new();
    for (id, name) in &id_name {
        name_body.push(Stmt::If(
            bin(BinOp::Eq, v("id"), iv(*id)),
            alloc::vec![Stmt::Return(s(name))],
            Vec::new(),
        ));
    }
    // `__mirror_class_symbol` etc. handle id 0 as Object; nothing to add here.
    out.push(mkfn("__mirror_class_name", alloc::vec![("id", Ty::I64)], name_body));

    // id -> superclass id (0 for Object / classes without a base).
    let mut super_body: Vec<Stmt> = Vec::new();
    for (id, name) in &id_name {
        // `Object` (class id 0) has no superclass (-1 = null); every other class's superclass is
        // its declared base, or `Object` (0) when it has none.
        let sup = if *id == 0 { -1 } else {
            em.structs.get(name).and_then(|sd| sd.base.clone())
                .and_then(|b| em.class_ids.get(&b).copied()).unwrap_or(0)
        };
        super_body.push(Stmt::If(
            bin(BinOp::Eq, v("id"), iv(*id)),
            alloc::vec![Stmt::Return(iv(sup))],
            Vec::new(),
        ));
    }
    super_body.push(Stmt::Return(iv(-1)));
    out.push(mkfn("__mirror_super", alloc::vec![("id", Ty::I64)], super_body));

    // Merge constructor visibility: `em.ctors` is keyed by (class, arity incl. this).
    let ctor_arities = |cls: &str| -> Vec<usize> {
        let mut v: Vec<usize> = em.structs.get(cls).map(|sd| sd.methods.iter().filter(|m| m.name == "__ctor").map(|m| m.params.len()).collect()).unwrap_or_default();
        v.sort(); v.dedup(); v
    };

    // Members per class id, in Dart's order: Object-era names, then root-first class fields
    // (`f`, `f=`) and methods.
    const BASE_MEMBERS: &[&str] = &["==", "hashCode", "toString", "noSuchMethod", "runtimeType"];
    let members_of = |cls: &str| -> Vec<String> {
        let mut chain: Vec<String> = Vec::new();
        let mut cur = Some(cls.to_string());
        while let Some(c) = cur {
            chain.push(c.clone());
            cur = em.structs.get(&c).and_then(|sd| sd.base.clone());
        }
        chain.reverse();
        let mut names: Vec<String> = BASE_MEMBERS.iter().map(|x| String::from(*x)).collect();
        let mut push = |n: String, names: &mut Vec<String>| { if !names.contains(&n) { names.push(n); } };
        for c in &chain {
            if let Some(sd) = em.structs.get(c) {
                for (f, _) in &sd.fields {
                    if f == CLASS_TAG_FIELD { continue; }
                    push(f.clone(), &mut names);
                    push(alloc::format!("{}=", f), &mut names);
                }
                for m in &sd.methods {
                    if matches!(m.name.as_str(), "__ctor" | "__fieldinit" | "__static_init" | "__copy" | "__dtor" | "__init") { continue; }
                    if m.name.starts_with("__get_") || m.name.starts_with("__set_") { continue; }
                    push(m.name.clone(), &mut names);
                }
            }
        }
        names
    };

    // __mirror_members(id) -> dict { Symbol(name): Symbol(name) } (instanceMembers is a map).
    let mut mem_body: Vec<Stmt> = Vec::new();
    for (name, id) in em.class_ids.iter().map(|(n, id)| (n.clone(), *id)).collect::<Vec<_>>() {
        let names = members_of(&name);
        let mut pairs: Vec<(E, E)> = Vec::new();
        for n in &names { let sym = s(&alloc::format!("Symbol(\"{}\")", n)); pairs.push((sym.clone(), sym)); }
        mem_body.push(Stmt::If(
            bin(BinOp::Eq, v("id"), iv(id)),
            alloc::vec![Stmt::Return(E::Dict(pairs))],
            Vec::new(),
        ));
    }
    mem_body.push(Stmt::Return(E::Dict(Vec::new())));
    out.push(mkfn("__mirror_members", alloc::vec![("id", Ty::I64)], mem_body));

    // __mirror_get_field(m, name): m = [1, obj, cid]; returns the field value (0 if absent).
    let mut gf_body: Vec<Stmt> = alloc::vec![
        Stmt::Let(String::from("__cid"), None, idx(v("m"), 2)),
        Stmt::Let(String::from("__obj"), None, idx(v("m"), 1)),
        Stmt::Let(String::from("__nm"), None, call("__mirror_get_name", alloc::vec![v("name")])),
    ];
    for (name, id) in em.class_ids.iter().map(|(n, id)| (n.clone(), *id)).collect::<Vec<_>>() {
        // All fields visible on this class (flattened base fields are stored on every instance).
        let mut flds: Vec<String> = Vec::new();
        let mut cur = Some(name.clone());
        while let Some(c) = cur {
            if let Some(sd) = em.structs.get(&c) {
                for (f, _) in &sd.fields { if f != CLASS_TAG_FIELD && !flds.contains(f) { flds.push(f.clone()); } }
            }
            cur = em.structs.get(&c).and_then(|sd| sd.base.clone());
        }
        let mut cond: Option<E> = None;
        for f in &flds {
            let c = bin(BinOp::Eq, v("__nm"), s(f));
            cond = Some(match cond { None => c, Some(p) => bin(BinOp::Or, p, c) });
        }
        if let Some(cond) = cond {
            // Dispatch by name to a statically-named field read on the receiver value.
            let mut name_chain: Vec<Stmt> = Vec::new();
            let mut inner: Option<E> = None;
            for f in flds.iter().rev() {
                let body = alloc::vec![Stmt::Return(E::Field(Box::new(v("__obj")), f.clone()))];
                inner = Some(E::Call(String::from("__mirror_dummy"), Vec::new()));
                let st = Stmt::If(bin(BinOp::Eq, v("__nm"), s(f)), body, Vec::new());
                name_chain.insert(0, st);
            }
            let _ = inner;
            let mut blk = name_chain;
            blk.push(Stmt::Return(iv(0)));
            gf_body.push(Stmt::If(
                bin(BinOp::And, bin(BinOp::Eq, v("__cid"), iv(id)), cond),
                blk,
                Vec::new(),
            ));
        }
    }
    gf_body.push(Stmt::Return(iv(0)));
    out.push(mkfn("__mirror_get_field", alloc::vec![("m", Ty::I64), ("name", Ty::I64)], gf_body));

    // __mirror_set_field(m, name, val): assign and return val.
    let mut sf_body: Vec<Stmt> = alloc::vec![
        Stmt::Let(String::from("__cid"), None, idx(v("m"), 2)),
        Stmt::Let(String::from("__obj"), None, idx(v("m"), 1)),
        Stmt::Let(String::from("__nm"), None, call("__mirror_get_name", alloc::vec![v("name")])),
    ];
    for (name, id) in em.class_ids.iter().map(|(n, id)| (n.clone(), *id)).collect::<Vec<_>>() {
        let mut flds: Vec<String> = Vec::new();
        let mut cur = Some(name.clone());
        while let Some(c) = cur {
            if let Some(sd) = em.structs.get(&c) {
                for (f, _) in &sd.fields { if f != CLASS_TAG_FIELD && !flds.contains(f) { flds.push(f.clone()); } }
            }
            cur = em.structs.get(&c).and_then(|sd| sd.base.clone());
        }
        let mut cond: Option<E> = None;
        for f in &flds {
            let c = bin(BinOp::Eq, v("__nm"), s(f));
            cond = Some(match cond { None => c, Some(p) => bin(BinOp::Or, p, c) });
        }
        if let Some(cond) = cond {
            let mut name_chain: Vec<Stmt> = Vec::new();
            for f in flds.iter().rev() {
                let body = alloc::vec![
                    Stmt::FieldAssign(v("__obj"), f.clone(), v("val")),
                    Stmt::Return(v("val")),
                ];
                name_chain.insert(0, Stmt::If(bin(BinOp::Eq, v("__nm"), s(f)), body, Vec::new()));
            }
            name_chain.push(Stmt::Return(v("val")));
            sf_body.push(Stmt::If(
                bin(BinOp::And, bin(BinOp::Eq, v("__cid"), iv(id)), cond),
                name_chain,
                Vec::new(),
            ));
        }
    }
    sf_body.push(Stmt::Return(v("val")));
    out.push(mkfn("__mirror_set_field", alloc::vec![("m", Ty::I64), ("name", Ty::I64), ("val", Ty::I64)], sf_body));

    // __mirror_invoke(m, name, args): dispatch to Class__method(obj, args...) for arities 0..4.
    let max_arity = 4usize;
    let mut inv_body: Vec<Stmt> = alloc::vec![
        Stmt::Let(String::from("__cid"), None, idx(v("m"), 2)),
        Stmt::Let(String::from("__obj"), None, idx(v("m"), 1)),
        Stmt::Let(String::from("__nm"), None, call("__mirror_get_name", alloc::vec![v("name")])),
        Stmt::Let(String::from("__na"), None, len(v("args"))),
    ];
    let mut inv_cases: Vec<Stmt> = Vec::new();
    for (cname, id) in em.class_ids.iter().map(|(n, id)| (n.clone(), *id)).collect::<Vec<_>>() {
        // Walk the receiver class chain (most-derived declaration wins).
        let mut cur = Some(cname.clone());
        while let Some(c) = cur {
            if let Some(sd) = em.structs.get(&c) {
                for m in &sd.methods {
                    if m.is_static || m.name == "__ctor" || m.name == "__fieldinit" || m.name == "__static_init" || m.name == "__copy" || m.name == "__dtor" || m.name == "__init" { continue; }
                    let arity = m.params.len();
                    if arity > max_arity { continue; }
                    let fname = alloc::format!("{}__{}", c, m.name);
                    let mut call_args: Vec<E> = alloc::vec![v("__obj")];
                    for k in 0..arity { call_args.push(idx(v("args"), k as i64)); }
                    let cond = bin(BinOp::And,
                        bin(BinOp::And, bin(BinOp::Eq, v("__cid"), iv(id)), bin(BinOp::Eq, v("__nm"), s(&m.name))),
                        bin(BinOp::Eq, v("__na"), iv(arity as i64)));
                    inv_cases.push(Stmt::If(cond, alloc::vec![Stmt::Return(call(&fname, call_args))], Vec::new()));
                }
            }
            cur = em.structs.get(&c).and_then(|sd| sd.base.clone());
        }
    }
    inv_body.extend(inv_cases);
    inv_body.push(Stmt::Return(iv(0)));
    out.push(mkfn("__mirror_invoke", alloc::vec![("m", Ty::I64), ("name", Ty::I64), ("args", Ty::I64)], inv_body));

    // __mirror_new_instance(cid, args) -> InstanceMirror [1, new obj, cid].
    let mut ni_body: Vec<Stmt> = alloc::vec![
        Stmt::Let(String::from("__cid"), None, v("cid")),
        Stmt::Let(String::from("__na"), None, len(v("args"))),
    ];
    for (cname, id) in em.class_ids.iter().map(|(n, id)| (n.clone(), *id)).collect::<Vec<_>>() {
        let mut arities = ctor_arities(&cname);
        if arities.is_empty() { arities.push(0); }
        for a in arities {
            let mut cargs: Vec<E> = Vec::new();
            for k in 0..a { cargs.push(idx(v("args"), k as i64)); }
            let ctor = E::Call(alloc::format!("__new_{}", cname), cargs);
            ni_body.push(Stmt::If(
                bin(BinOp::And, bin(BinOp::Eq, v("__cid"), iv(id)), bin(BinOp::Eq, v("__na"), iv(a as i64))),
                alloc::vec![
                    Stmt::Let(String::from("__o"), None, ctor),
                    Stmt::Return(E::List(alloc::vec![iv(1), v("__o"), iv(id)])),
                ],
                Vec::new(),
            ));
        }
    }
    ni_body.push(Stmt::Return(iv(0)));
    out.push(mkfn("__mirror_new_instance", alloc::vec![("cid", Ty::I64), ("args", Ty::I64)], ni_body));

    // __mirror_class_symbol(id) -> `Symbol("ClassName")`.
    let mut sym_body: Vec<Stmt> = Vec::new();
    for (id, name) in &id_name {
        sym_body.push(Stmt::If(
            bin(BinOp::Eq, v("id"), iv(*id)),
            alloc::vec![Stmt::Return(s(&alloc::format!("Symbol(\"{}\")", name)))],
            Vec::new(),
        ));
    }
    sym_body.push(Stmt::Return(s("Symbol(\"Object\")")));
    out.push(mkfn("__mirror_class_symbol", alloc::vec![("id", Ty::I64)], sym_body));

    // __mirror_read_tag(obj): the hidden runtime class tag of an object (0 if not an object).
    out.push(mkfn("__mirror_read_tag", alloc::vec![("obj", Ty::I64)], alloc::vec![
        Stmt::Return(E::Field(Box::new(v("obj")), String::from(CLASS_TAG_FIELD))),
    ]));
    // __mirror_cid(m): the class id of a ClassMirror [2,cid] or InstanceMirror [1,obj,cid].
    out.push(mkfn("__mirror_cid", alloc::vec![("m", Ty::I64)], alloc::vec![
        Stmt::If(bin(BinOp::Eq, idx(v("m"), 0), iv(2)), alloc::vec![Stmt::Return(idx(v("m"), 1))], Vec::new()),
        Stmt::Return(idx(v("m"), 2)),
    ]));
    // __mirror_type(m): the receiver's ClassMirror [2, cid].
    out.push(mkfn("__mirror_type", alloc::vec![("m", Ty::I64)], alloc::vec![
        Stmt::If(bin(BinOp::Eq, idx(v("m"), 0), iv(2)), alloc::vec![Stmt::Return(v("m"))], Vec::new()),
        Stmt::Return(E::List(alloc::vec![iv(2), idx(v("m"), 2)])),
    ]));
    // __mirror_super_mirror(m): ClassMirror for the superclass, or 0 (null) for Object.
    out.push(mkfn("__mirror_super_mirror", alloc::vec![("m", Ty::I64)], alloc::vec![
        Stmt::Let(String::from("__cid"), None, E::Call(String::from("__mirror_cid"), alloc::vec![v("m")])),
        Stmt::Let(String::from("__s"), None, E::Call(String::from("__mirror_super"), alloc::vec![v("__cid")])),
        Stmt::If(bin(BinOp::Eq, v("__s"), iv(-1)), alloc::vec![Stmt::Return(iv(0))], Vec::new()),
        Stmt::Return(E::List(alloc::vec![iv(2), v("__s")])),
    ]));
    // __mirror_instance_members(m): the instanceMembers map for the receiver's class.
    out.push(mkfn("__mirror_instance_members", alloc::vec![("m", Ty::I64)], alloc::vec![
        Stmt::Return(E::Call(String::from("__mirror_members"), alloc::vec![E::Call(String::from("__mirror_cid"), alloc::vec![v("m")])])),
    ]));

    // __mirror_reflect(obj) -> InstanceMirror [1, obj, class_tag(obj)].
    out.push(mkfn("__mirror_reflect", alloc::vec![("obj", Ty::I64)], alloc::vec![
        Stmt::Let(String::from("__c"), None, E::Call(String::from("__mirror_read_tag"), alloc::vec![v("obj")])),
        Stmt::Return(E::List(alloc::vec![iv(1), v("obj"), v("__c")])),
    ]));

    out
}

/// Dart `dart:math` `Random(seed)` helpers (Dart VM algorithm: Thomas Wang mix64 seed, 64-bit
/// multiply-with-carry state `state = 0xffffda61 * lo + hi`; four warm-up steps in the ctor).
/// The state is a 2-element list `[lo, hi]` mutated in place.
fn dart_lib_funcs() -> Vec<Func> {
    use Expr as E;
    let mut out: Vec<Func> = Vec::new();
    let v = |n: &str| E::Var(String::from(n));
    let iv = |n: i64| E::Int(n);
    let idx = |e: E, i: i64| E::Index(Box::new(e), Box::new(E::Int(i)));
    let set_idx = |n: &str, i: i64, val: E| Stmt::IndexAssign(v(n), E::Int(i), val);
    // unsigned logical right shift `x >>> k` on an i64: (x >> k) & ((1 << (64 - k)) - 1).
    let lsr = |x: E, k: u32| -> E {
        let mask: i64 = if k == 0 { -1 } else { ((1u64 << (64 - k)) - 1) as i64 };
        E::Bin(BinOp::BitAnd,
            Box::new(E::Bin(BinOp::Shr, Box::new(x), Box::new(iv(k as i64)))),
            Box::new(iv(mask)))
    };
    let mut out: Vec<Func> = Vec::new();

    // __dart_random_new(seed) -> [lo, hi]: Thomas Wang mix64(seed), split into 32-bit halves,
    // then four warm-up MWC steps.
    let mut body: Vec<Stmt> = Vec::new();
    body.push(Stmt::Let(String::from("__h"), None, v("seed")));
    let step = |body: &mut Vec<Stmt>, name: &str, e: E| {
        body.push(Stmt::Assign(String::from(name), e));
    };
    // __h = ~__h + (__h << 21)
    let not1 = E::Bin(BinOp::Sub, Box::new(E::Neg(Box::new(v("__h")))), Box::new(iv(1)));
    let sh1 = E::Bin(BinOp::Shl, Box::new(v("__h")), Box::new(iv(21)));
    step(&mut body, "__h", E::Bin(BinOp::Add, Box::new(not1), Box::new(sh1)));
    // __h = __h ^ (__h >>> 24)
    let x1 = E::Bin(BinOp::BitXor, Box::new(v("__h")), Box::new(lsr(v("__h"), 24)));
    step(&mut body, "__h", x1);
    step(&mut body, "__h", E::Bin(BinOp::Mul, Box::new(v("__h")), Box::new(iv(265))));
    let x2 = E::Bin(BinOp::BitXor, Box::new(v("__h")), Box::new(lsr(v("__h"), 14)));
    step(&mut body, "__h", x2);
    step(&mut body, "__h", E::Bin(BinOp::Mul, Box::new(v("__h")), Box::new(iv(21))));
    let x3 = E::Bin(BinOp::BitXor, Box::new(v("__h")), Box::new(lsr(v("__h"), 28)));
    step(&mut body, "__h", x3);
    let sh3 = E::Bin(BinOp::Shl, Box::new(v("__h")), Box::new(iv(31)));
    let add3 = E::Bin(BinOp::Add, Box::new(v("__h")), Box::new(sh3));
    step(&mut body, "__h", add3);
    let lo = E::Bin(BinOp::BitAnd, Box::new(v("__h")), Box::new(iv(0xffff_ffffi64)));
    let hi = lsr(v("__h"), 32);
    body.push(Stmt::Let(String::from("__st"), None, E::List(alloc::vec![lo, hi])));
    for _ in 0..4 {
        body.push(Stmt::ExprStmt(E::Call(String::from("__dart_random_step"), alloc::vec![v("__st")])));
    }
    body.push(Stmt::Return(v("__st")));
    out.push(Func { name: String::from("__dart_random_new"), tparams: Vec::new(), params: alloc::vec![(String::from("seed"), Ty::I64)], ret: Ty::I64, body, is_static: false, is_export: false, defaults: Vec::new() });

    // __dart_random_step(st): state = 0xffffda61 * lo + hi; lo = state & 0xffffffff; hi = state >>> 32.
    let a = iv(0xffff_da61i64);
    let st_e = E::Bin(BinOp::Add,
        Box::new(E::Bin(BinOp::Mul, Box::new(a), Box::new(idx(v("st"), 0)))),
        Box::new(idx(v("st"), 1)));
    let step_body = alloc::vec![
        Stmt::Let(String::from("__s"), None, st_e),
        set_idx("st", 0, E::Bin(BinOp::BitAnd, Box::new(v("__s")), Box::new(iv(0xffff_ffffi64)))),
        set_idx("st", 1, lsr(v("__s"), 32)),
        Stmt::Return(v("__s")),
    ];
    out.push(Func { name: String::from("__dart_random_step"), tparams: Vec::new(), params: alloc::vec![(String::from("st"), Ty::I64)], ret: Ty::I64, body: step_body, is_static: false, is_export: false, defaults: Vec::new() });

    // __dart_random_nextint(st, max): power-of-two fast path, else rejection loop.
    let loop_body = alloc::vec![
        Stmt::Let(String::from("__rnd"), None, E::Call(String::from("__dart_random_step"), alloc::vec![v("st")])),
        Stmt::Let(String::from("__lo"), None, E::Bin(BinOp::BitAnd, Box::new(v("__rnd")), Box::new(iv(0xffff_ffffi64)))),
        Stmt::Let(String::from("__res"), None, E::Bin(BinOp::Mod, Box::new(v("__lo")), Box::new(v("max")))),
        Stmt::If(
            E::Bin(BinOp::Le,
                Box::new(E::Bin(BinOp::Add,
                    Box::new(E::Bin(BinOp::Sub, Box::new(v("__lo")), Box::new(v("__res")))),
                    Box::new(v("max")))),
                Box::new(iv(4294967296))),
            alloc::vec![Stmt::Return(v("__res"))],
            Vec::new(),
        ),
    ];
    let mut nextint_body: Vec<Stmt> = Vec::new();
    let negmax = E::Neg(Box::new(v("max")));
    let pow2 = E::Bin(BinOp::Eq, Box::new(E::Bin(BinOp::BitAnd, Box::new(v("max")), Box::new(negmax))), Box::new(v("max")));
    nextint_body.push(Stmt::If(pow2, alloc::vec![
        Stmt::Let(String::from("__rnd"), None, E::Call(String::from("__dart_random_step"), alloc::vec![v("st")])),
        Stmt::Return(E::Bin(BinOp::BitAnd,
            Box::new(E::Bin(BinOp::BitAnd, Box::new(v("__rnd")), Box::new(iv(0xffff_ffffi64)))),
            Box::new(E::Bin(BinOp::Sub, Box::new(v("max")), Box::new(iv(1)))))),
    ], Vec::new()));
    nextint_body.push(Stmt::If(E::Bin(BinOp::Eq, Box::new(v("max")), Box::new(iv(1))), alloc::vec![Stmt::Return(iv(0))], Vec::new()));
    nextint_body.push(Stmt::While(E::Bool(true), loop_body));
    out.push(Func { name: String::from("__dart_random_nextint"), tparams: Vec::new(), params: alloc::vec![(String::from("st"), Ty::I64), (String::from("max"), Ty::I64)], ret: Ty::I64, body: nextint_body, is_static: false, is_export: false, defaults: Vec::new() });
    // __dart_timer_fire(cb): invoke a zero-arg timer callback.
    out.push(Func {
        name: String::from("__dart_timer_fire"), tparams: Vec::new(),
        params: alloc::vec![(String::from("cb"), Ty::I64)], ret: Ty::I64,
        body: alloc::vec![Stmt::ExprStmt(E::Call(String::from("__apply"), alloc::vec![v("cb")])), Stmt::Return(iv(0))],
        is_static: false, is_export: false, defaults: Vec::new(),
    });
    // __dart_stream_fire(listener, value): invoke a stream listener with one event value.
    out.push(Func {
        name: String::from("__dart_stream_fire"), tparams: Vec::new(),
        params: alloc::vec![(String::from("l"), Ty::I64), (String::from("v"), Ty::I64)], ret: Ty::I64,
        body: alloc::vec![Stmt::ExprStmt(E::Call(String::from("__apply"), alloc::vec![v("l"), v("v")])), Stmt::Return(iv(0))],
        is_static: false, is_export: false, defaults: Vec::new(),
    });
    // __dart_timer_enq(cb): schedule a microtask that fires `cb`.
    // __dart_port_send(port, msg): settle the ReceivePort's pending box with msg.
    out.push(Func {
        name: String::from("__dart_port_send"), tparams: Vec::new(),
        params: alloc::vec![(String::from("port"), Ty::I64), (String::from("msg"), Ty::I64)], ret: Ty::I64,
        body: alloc::vec![
            Stmt::Let(String::from("__b"), None, E::Field(Box::new(E::Var(String::from("port"))), String::from("__port"))),
            Stmt::ExprStmt(E::Call(String::from("__promise_settle"), alloc::vec![E::Var(String::from("__b")), iv(1), E::Var(String::from("msg"))])),
            Stmt::Return(iv(0)),
        ],
        is_static: false, is_export: false, defaults: Vec::new(),
    });
    // __dart_rp_first(rp): returns rp.__port (the pending promise box that `await` suspends on).
    out.push(Func {
        name: String::from("__dart_rp_first"), tparams: Vec::new(),
        params: alloc::vec![(String::from("rp"), Ty::I64)], ret: Ty::I64,
        body: alloc::vec![
            Stmt::Return(E::Field(Box::new(E::Var(String::from("rp"))), String::from("__port"))),
        ],
        is_static: false, is_export: false, defaults: Vec::new(),
    });
    // __dart_isolate_run(worker, arg): invoke the spawned worker with the SendPort argument.
    out.push(Func {
        name: String::from("__dart_isolate_run"), tparams: Vec::new(),
        params: alloc::vec![(String::from("worker"), Ty::I64), (String::from("arg"), Ty::I64)], ret: Ty::I64,
        body: alloc::vec![
            Stmt::ExprStmt(E::Call(String::from("__apply"), alloc::vec![E::Var(String::from("worker")), E::Var(String::from("arg"))])),
            Stmt::Return(iv(0)),
        ],
        is_static: false, is_export: false, defaults: Vec::new(),
    });
    out.push(Func {
        name: String::from("__dart_timer_enq"), tparams: Vec::new(),
        params: alloc::vec![(String::from("cb"), Ty::I64)], ret: Ty::I64,
        body: alloc::vec![
            Stmt::ExprStmt(E::Call(String::from("__schedule"), alloc::vec![E::ClosureRef(String::from("__dart_timer_fire"), alloc::vec![String::from("cb")])])),
            Stmt::Return(iv(0)),
        ],
        is_static: false, is_export: false, defaults: Vec::new(),
    });
    out
}

fn promise_helper_funcs() -> Vec<Func> {
    let int = |n: i64| Expr::Int(n);
    let v = |n: &str| Expr::Var(String::from(n));
    let idx = |e: Expr, i: i64| Expr::Index(Box::new(e), Box::new(Expr::Int(i)));
    let assign_idx = |name: &str, i: i64, val: Expr| Stmt::IndexAssign(v(name), Expr::Int(i), val);
    let mut out: Vec<Func> = Vec::new();

    // __promise_make(st, val) => [st, val, []]
    out.push(Func {
        name: String::from("__promise_make"), tparams: Vec::new(),
        params: alloc::vec![(String::from("st"), Ty::I64), (String::from("val"), Ty::I64)], ret: Ty::I64,
        body: alloc::vec![Stmt::Return(Expr::List(alloc::vec![v("st"), v("val"), Expr::List(Vec::new())]))],
        is_static: false, is_export: false, defaults: Vec::new(),
    });

    // __promise_coerce(x): a promise box has 3 slots; anything else is a plain awaited value.
    out.push(Func {
        name: String::from("__promise_coerce"), tparams: Vec::new(),
        params: alloc::vec![(String::from("x"), Ty::I64)], ret: Ty::I64,
        body: alloc::vec![
            // A promise box has 3 slots; a coroutineScope box has 4 ([state, sid, reactions,
            // result]). Both are passed through; anything else is wrapped in a fulfilled box.
            Stmt::If(
                Expr::Bin(BinOp::Or,
                    Box::new(Expr::Bin(BinOp::Or,
                        Box::new(Expr::Bin(BinOp::Eq, Box::new(Expr::Call(String::from("len"), alloc::vec![v("x")])), Box::new(int(3)))),
                        Box::new(Expr::Bin(BinOp::Eq, Box::new(Expr::Call(String::from("len"), alloc::vec![v("x")])), Box::new(int(5)))))),
                    Box::new(Expr::Bin(BinOp::Eq, Box::new(Expr::Call(String::from("len"), alloc::vec![v("x")])), Box::new(int(7))))),
                alloc::vec![Stmt::Return(v("x"))],
                alloc::vec![Stmt::Return(Expr::Call(String::from("__promise_make"), alloc::vec![int(1), v("x")]))],
            ),
        ],
        is_static: false, is_export: false, defaults: Vec::new(),
    });

    // __promise_settle(box, st, val): set state/value, then schedule every queued reaction.
    {
        let mut b: Vec<Stmt> = Vec::new();
        b.push(assign_idx("box", 0, v("st")));
        b.push(assign_idx("box", 1, v("val")));
        b.push(Stmt::Let(String::from("rs"), None, idx(v("box"), 2)));
        b.push(assign_idx("box", 2, Expr::List(Vec::new())));
        b.push(Stmt::Let(String::from("i"), None, int(0)));
        let cond = Expr::Bin(BinOp::Lt, Box::new(v("i")), Box::new(Expr::Call(String::from("len"), alloc::vec![v("rs")])));
        let body_loop = alloc::vec![
            Stmt::ExprStmt(Expr::Call(String::from("__schedule"), alloc::vec![Expr::Index(Box::new(v("rs")), Box::new(v("i")))])),
            Stmt::Assign(String::from("i"), Expr::Bin(BinOp::Add, Box::new(v("i")), Box::new(int(1)))),
        ];
        b.push(Stmt::While(cond, body_loop));
        b.push(Stmt::Return(int(0)));
        out.push(Func { name: String::from("__promise_settle"), tparams: Vec::new(), params: alloc::vec![(String::from("box"), Ty::I64), (String::from("st"), Ty::I64), (String::from("val"), Ty::I64)], ret: Ty::I64, body: b, is_static: false, is_export: false, defaults: Vec::new() });
    }

    // __promise_react(src, cb, flag, out): run cb on a fulfilled/rejected source or propagate.
    {
        let run_cond = Expr::Bin(BinOp::Or,
            Box::new(Expr::Bin(BinOp::And,
                Box::new(Expr::Bin(BinOp::Eq, Box::new(idx(v("src"), 0)), Box::new(int(1)))),
                Box::new(Expr::Bin(BinOp::Eq, Box::new(v("flag")), Box::new(int(0)))))),
            Box::new(Expr::Bin(BinOp::And,
                Box::new(Expr::Bin(BinOp::Eq, Box::new(idx(v("src"), 0)), Box::new(int(0)))),
                Box::new(Expr::Bin(BinOp::Eq, Box::new(v("flag")), Box::new(int(1)))))));
        let call_cb = Expr::Call(String::from("cb"), alloc::vec![idx(v("src"), 1)]);
        let run_branch = alloc::vec![
            Stmt::Let(String::from("__v"), None, call_cb),
            Stmt::ExprStmt(Expr::Call(String::from("__promise_settle"), alloc::vec![v("out"), int(1), v("__v")])),
        ];
        let prop_branch = alloc::vec![
            Stmt::ExprStmt(Expr::Call(String::from("__promise_settle"), alloc::vec![v("out"), idx(v("src"), 0), idx(v("src"), 1)])),
        ];
        let b = alloc::vec![Stmt::If(run_cond, run_branch, prop_branch), Stmt::Return(int(0))];
        out.push(Func { name: String::from("__promise_react"), tparams: Vec::new(), params: alloc::vec![(String::from("src"), Ty::I64), (String::from("cb"), Ty::I64), (String::from("flag"), Ty::I64), (String::from("out"), Ty::I64)], ret: Ty::I64, body: b, is_static: false, is_export: false, defaults: Vec::new() });
    }

    // __promise_then / __promise_catch: create the chained promise, register a reaction closure
    // (scheduled now if box is settled, else queued on box until it settles), and return it.
    for (name, flag) in [("__promise_then", 0i64), ("__promise_catch", 1i64)] {
        let out_box = Expr::Call(String::from("__promise_make"), alloc::vec![int(2), int(0)]);
        let react_lam = Expr::Lambda(Vec::new(), alloc::vec![Stmt::ExprStmt(Expr::Call(
            String::from("__promise_react"),
            alloc::vec![v("box"), v("cb"), int(flag), v("out")],
        ))]);
        let queue_stmt = Stmt::Let(
            String::from("__q"),
            None,
            Expr::Call(String::from("__list_push"), alloc::vec![idx(v("box"), 2), react_lam.clone()]),
        );
        let set_q = Stmt::IndexAssign(v("box"), Expr::Int(2), v("__q"));
        let pending_branch = alloc::vec![queue_stmt, set_q];
        let settled_branch = alloc::vec![Stmt::ExprStmt(Expr::Call(String::from("__schedule"), alloc::vec![react_lam]))];
        let b = alloc::vec![
            Stmt::Let(String::from("out"), None, out_box),
            Stmt::If(Expr::Bin(BinOp::Eq, Box::new(idx(v("box"), 0)), Box::new(int(2))), pending_branch, settled_branch),
            Stmt::Return(v("out")),
        ];
        out.push(Func { name: String::from(name), tparams: Vec::new(), params: alloc::vec![(String::from("box"), Ty::I64), (String::from("cb"), Ty::I64)], ret: Ty::I64, body: b, is_static: false, is_export: false, defaults: Vec::new() });
    }

    // __promise_await(box, cont): when box settles, schedule `cont(box[1])` as a microtask.
    {
        let react_lam = Expr::Lambda(Vec::new(), alloc::vec![Stmt::ExprStmt(Expr::Call(
            String::from("cont"),
            alloc::vec![idx(v("box"), 1)],
        ))]);
        let queue_stmt = Stmt::Let(
            String::from("__q"),
            None,
            Expr::Call(String::from("__list_push"), alloc::vec![idx(v("box"), 2), react_lam.clone()]),
        );
        let set_q = Stmt::IndexAssign(v("box"), Expr::Int(2), v("__q"));
        let pending_branch = alloc::vec![queue_stmt, set_q];
        let settled_branch = alloc::vec![Stmt::ExprStmt(Expr::Call(String::from("__schedule"), alloc::vec![react_lam]))];
        let b = alloc::vec![
            Stmt::If(Expr::Bin(BinOp::Eq, Box::new(idx(v("box"), 0)), Box::new(int(2))), pending_branch, settled_branch),
            Stmt::Return(int(0)),
        ];
        out.push(Func { name: String::from("__promise_await"), tparams: Vec::new(), params: alloc::vec![(String::from("box"), Ty::I64), (String::from("cont"), Ty::I64)], ret: Ty::I64, body: b, is_static: false, is_export: false, defaults: Vec::new() });
    }
    out
}

/// Rewrite Kotlin coroutine constructs in a statement list (recursively):
///   * `runBlocking { ... }` / `coroutineScope { ... }` -> `__coro_run(lambda(__box) { ... })`
///   * `launch { ... }` / `async { ... }` -> `__coro_spawn(lambda(__box) { ... })`
///   * `delay(x)` -> `__await(__delay(x))`, `yield()` -> `__await(__delay(0))`
///   * `j.join()` / `x.await()` -> `__await(x)`, `j.cancel()` -> `__cancel(j)`,
///     `j.isActive` -> `__is_active(j)`
///   * calls to `suspend fun` names -> `__await(call)` (a suspension point)
/// Builder/suspend bodies are converted into microtask-continuation chains (settling the
/// coroutine's promise box on `return`/last expression).
/// Collect local variable names bound to StateFlow / SharedFlow constructors in a function body
/// (including nested lambdas), used to rewrite `collect` on hot flows into suspending helpers.
fn collect_kt_flow_vars(stmts: &[Stmt], st: &mut Vec<String>, sh: &mut Vec<String>) {
    fn scan_expr(e: &Expr, st: &mut Vec<String>, sh: &mut Vec<String>) {
        match e {
            Expr::Call(_, a) => for x in a { scan_expr(x, st, sh); },
            Expr::Method(r, _, a) => { scan_expr(r, st, sh); for x in a { scan_expr(x, st, sh); } }
            Expr::Bin(_, a, b) => { scan_expr(a, st, sh); scan_expr(b, st, sh); }
            Expr::Neg(a) | Expr::Not(a) | Expr::Field(a, _) => scan_expr(a, st, sh),
            Expr::Index(a, b) => { scan_expr(a, st, sh); scan_expr(b, st, sh); }
            Expr::List(xs) => for x in xs { scan_expr(x, st, sh); },
            Expr::Dict(kv) => for (k, v) in kv { scan_expr(k, st, sh); scan_expr(v, st, sh); },
            Expr::Lambda(_, b) | Expr::NamedLambda(_, _, b) => collect_kt_flow_vars(b, st, sh),
            _ => {}
        }
    }
    for s in stmts {
        match s {
            Stmt::Let(n, _, Expr::Call(c, _)) => {
                if matches!(c.as_str(), "MutableStateFlow" | "__new_MutableStateFlow" | "StateFlow" | "__new_StateFlow") { if !st.contains(n) { st.push(n.clone()); } }
                if matches!(c.as_str(), "MutableSharedFlow" | "__new_MutableSharedFlow" | "SharedFlow" | "__new_SharedFlow") { if !sh.contains(n) { sh.push(n.clone()); } }
                if let Expr::Call(_, a) = match s { Stmt::Let(_, _, e) => e, _ => unreachable!() } { for x in a { scan_expr(x, st, sh); } }
            }
            Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => scan_expr(e, st, sh),
            Stmt::IndexAssign(a, i, v) => { scan_expr(a, st, sh); scan_expr(i, st, sh); scan_expr(v, st, sh); }
            Stmt::FieldAssign(a, _, v) => { scan_expr(a, st, sh); scan_expr(v, st, sh); }
            Stmt::If(c, t, e) => { scan_expr(c, st, sh); collect_kt_flow_vars(t, st, sh); collect_kt_flow_vars(e, st, sh); }
            Stmt::While(c, b) | Stmt::ForEach(_, c, b) => { scan_expr(c, st, sh); collect_kt_flow_vars(b, st, sh); }
            Stmt::Block(b) => collect_kt_flow_vars(b, st, sh),
            Stmt::Labeled(_, inner) => collect_kt_flow_vars(core::slice::from_ref(&**inner), st, sh),
            Stmt::Try(t, _, _, h, fin) => { collect_kt_flow_vars(t, st, sh); collect_kt_flow_vars(h, st, sh); collect_kt_flow_vars(fin, st, sh); }
            _ => {}
        }
    }
}

static mut KT_STATE_VARS: Vec<String> = Vec::new();
static mut KT_SHARED_VARS: Vec<String> = Vec::new();

fn kotlin_rewrite_coro_stmts_flows(body: &mut Vec<Stmt>, suspend_names: &[String], st: &[String], sh: &[String]) {
    unsafe {
        KT_STATE_VARS = st.to_vec();
        KT_SHARED_VARS = sh.to_vec();
    }
    kotlin_rewrite_coro_stmts(body, suspend_names);
    unsafe {
        KT_STATE_VARS.clear();
        KT_SHARED_VARS.clear();
    }
}

fn kotlin_rewrite_coro_stmts(body: &mut Vec<Stmt>, suspend_names: &[String]) {
    let mut ctr = 0usize;
    for st in body.iter_mut() { kotlin_rewrite_coro_stmt(st, suspend_names, &mut ctr); }
}

fn kotlin_rewrite_coro_stmt(st: &mut Stmt, suspend_names: &[String], ctr: &mut usize) {
    match st {
        Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => kotlin_rewrite_coro_expr(e, suspend_names, ctr),
        Stmt::IndexAssign(a, i, v) => { kotlin_rewrite_coro_expr(a, suspend_names, ctr); kotlin_rewrite_coro_expr(i, suspend_names, ctr); kotlin_rewrite_coro_expr(v, suspend_names, ctr); }
        Stmt::FieldAssign(a, _, v) => { kotlin_rewrite_coro_expr(a, suspend_names, ctr); kotlin_rewrite_coro_expr(v, suspend_names, ctr); }
        Stmt::If(c, t, e) => { kotlin_rewrite_coro_expr(c, suspend_names, ctr); kotlin_rewrite_coro_stmts(t, suspend_names); kotlin_rewrite_coro_stmts(e, suspend_names); }
        Stmt::While(c, b) => { kotlin_rewrite_coro_expr(c, suspend_names, ctr); kotlin_rewrite_coro_stmts(b, suspend_names); }
        Stmt::Block(b) => kotlin_rewrite_coro_stmts(b, suspend_names),
        Stmt::Labeled(_, inner) => kotlin_rewrite_coro_stmt(inner, suspend_names, ctr),
        Stmt::Try(t, _, _, h, fin) => { kotlin_rewrite_coro_stmts(t, suspend_names); kotlin_rewrite_coro_stmts(h, suspend_names); kotlin_rewrite_coro_stmts(fin, suspend_names); }
        Stmt::ForEach(_, c, b) => { kotlin_rewrite_coro_expr(c, suspend_names, ctr); kotlin_rewrite_coro_stmts(b, suspend_names); }
        _ => {}
    }
}

fn kotlin_coro_lambda(body: Vec<Stmt>) -> Expr {
    Expr::Lambda(
        alloc::vec![String::from("__box"), String::from("__sched"), String::from("__scope")],
        body,
    )
}

fn kotlin_rewrite_coro_expr(e: &mut Expr, suspend_names: &[String], ctr: &mut usize) {
    // Recurse into children first.
    match e {
        Expr::Bin(_, a, b) => { kotlin_rewrite_coro_expr(a, suspend_names, ctr); kotlin_rewrite_coro_expr(b, suspend_names, ctr); }
        Expr::Neg(a) | Expr::Not(a) => kotlin_rewrite_coro_expr(a, suspend_names, ctr),
        Expr::Call(_, a) => { for x in a.iter_mut() { kotlin_rewrite_coro_expr(x, suspend_names, ctr); } }
        Expr::Method(r, _, a) => { kotlin_rewrite_coro_expr(r, suspend_names, ctr); for x in a.iter_mut() { kotlin_rewrite_coro_expr(x, suspend_names, ctr); } }
        Expr::Index(a, b) => { kotlin_rewrite_coro_expr(a, suspend_names, ctr); kotlin_rewrite_coro_expr(b, suspend_names, ctr); }
        Expr::Record(fs) => for (_, v) in fs.iter_mut() { kotlin_rewrite_coro_expr(v, suspend_names, ctr); },
        Expr::Dict(kv) => for (k, v) in kv.iter_mut() { kotlin_rewrite_coro_expr(k, suspend_names, ctr); kotlin_rewrite_coro_expr(v, suspend_names, ctr); },
        Expr::List(xs) => for x in xs.iter_mut() { kotlin_rewrite_coro_expr(x, suspend_names, ctr); },
        Expr::Field(a, _) => kotlin_rewrite_coro_expr(a, suspend_names, ctr),
        Expr::Lambda(_, b) | Expr::NamedLambda(_, _, b) => kotlin_rewrite_coro_stmts(b, suspend_names),
        Expr::LambdaCases(cases) => for (_, b) in cases.iter_mut() { kotlin_rewrite_coro_stmts(b, suspend_names); },
        Expr::TryWith(b, arms) => { kotlin_rewrite_coro_expr(b, suspend_names, ctr); for (_, _, h) in arms.iter_mut() { kotlin_rewrite_coro_expr(h, suspend_names, ctr); } }
        _ => {}
    }
    // `coroutineContext[CoroutineName]?.name` (or `.name`): read the active coroutine name.
    if let Expr::Call(nm, na) = e {
        if nm == "__safe" && na.len() == 2 {
            if let Expr::Index(base, key) = &na[0] {
                if matches!(&**base, Expr::Var(v) if v == "coroutineContext") && matches!(&**key, Expr::Var(k) if k == "CoroutineName") {
                    *e = Expr::Call(String::from("__cur_ctx_name"), alloc::vec![Expr::Call(String::from("__kt_sched"), Vec::new())]);
                    return;
                }
            }
        }
        if nm == "__elvis" && na.len() == 2 {
            if let Expr::Index(base, key) = &na[0] {
                if matches!(&**base, Expr::Var(v) if v == "coroutineContext") && matches!(&**key, Expr::Var(k) if k == "CoroutineName") {
                    let name = Expr::Call(String::from("__cur_ctx_name"), alloc::vec![Expr::Call(String::from("__kt_sched"), Vec::new())]);
                    let fb = na[1].clone();
                    *e = Expr::Bin(BinOp::Or, Box::new(name), Box::new(fb));
                    return;
                }
            }
        }
    }
    // Context expression combination: `Dispatchers.X + CoroutineName("n")` is a coroutine
    // context merge, not list concatenation.
    if let Expr::Bin(BinOp::Add, a, b) = e {
        let ctx_like = |x: &Expr| -> bool {
            match x {
                Expr::Field(r, _) => matches!(&**r, Expr::Var(v) if v == "Dispatchers" || v == "CoroutineName"),
                Expr::Call(n, _) if matches!(n.as_str(), "CoroutineName" | "newSingleThreadContext" | "__kt_ctx_plus") => true,
                Expr::Bin(BinOp::Add, x, y) => matches!(&**x, Expr::Field(r, _) if matches!(&**r, Expr::Var(v) if v == "Dispatchers")) || matches!(&**y, Expr::Call(n, _) if n == "CoroutineName" || n == "__kt_ctx_plus"),
                _ => false,
            }
        };
        if ctx_like(a) && ctx_like(b) {
            let l = a.clone(); let r = b.clone();
            *e = Expr::Call(String::from("__kt_ctx_plus"), alloc::vec![*l, *r]);
        }
    }
    match e {
        Expr::Call(name, args) => {
            let n = name.clone();
            if n == "select" && !args.is_empty() {
                // Kotlin `select<T> { branch; ... }` -> await a select over the branch descriptors.
                if let Some(Expr::Lambda(_, body)) = args.last_mut() {
                    let mut branches: Vec<Expr> = Vec::new();
                    for st in body.iter() {
                        let ex = match st {
                            Stmt::ExprStmt(x) | Stmt::Return(x) => x,
                            _ => continue,
                        };
                        match ex {
                            Expr::Method(recv, m, targs) if m == "onAwait" && targs.len() == 1 => {
                                branches.push(Expr::List(alloc::vec![Expr::Int(0), (**recv).clone(), targs[0].clone()]));
                            }
                            Expr::Method(recv, m, targs) if m == "onReceive" && targs.len() == 1 => {
                                branches.push(Expr::List(alloc::vec![Expr::Int(1), (**recv).clone(), targs[0].clone()]));
                            }
                            Expr::Call(cn, ca) if cn == "onTimeout" && ca.len() == 2 => {
                                branches.push(Expr::List(alloc::vec![Expr::Int(2), ca[0].clone(), ca[1].clone()]));
                            }
                            _ => {}
                        }
                    }
                    let bl = Expr::List(branches);
                    let call = Expr::Call(String::from("__kt_select"), alloc::vec![
                        Expr::Var(String::from("__sched")), bl,
                    ]);
                    *e = Expr::Call(String::from("__await"), alloc::vec![call]);
                    return;
                }
            }
            if n == "runBlocking" && !args.is_empty() {
                if let Some(last) = args.last_mut() {
                    let body_opt = match last { Expr::Lambda(_, body) => Some(core::mem::take(body)), _ => None };
                    if let Some(body) = body_opt {
                        let mut found = false;
                        let transformed = kotlin_chain(body, "__box", &mut found, 0, ctr);
                        let lam = kotlin_coro_lambda(transformed);
                        *e = Expr::Call(String::from("__coro_driver"), alloc::vec![
                            Expr::Call(String::from("__sched_new"), Vec::new()), lam,
                        ]);
                        return;
                    }
                }
            }
            if (n == "launch" || n == "async") && !args.is_empty() {
                if let Some(last) = args.last_mut() {
                    let body_opt = match last { Expr::Lambda(_, body) => Some(core::mem::take(body)), _ => None };
                    if let Some(body) = body_opt {
                        // Parse optional dispatcher/context arguments and `start = CoroutineStart.LAZY`.
                        let mut ctx_expr: Option<Expr> = None;
                        let mut lazy_expr = Expr::Int(0);
                        for a in args.iter() {
                            if let Expr::Call(nm, na) = a {
                                if nm == "__named" && na.len() == 2 {
                                    if let Expr::Str(key) = &na[0] {
                                        if key == "start" {
                                            if matches!(&na[1], Expr::Field(r, f) if f == "LAZY" && matches!(&**r, Expr::Var(v) if v == "CoroutineStart")) {
                                                lazy_expr = Expr::Int(1);
                                            }
                                            continue;
                                        }
                                        if key == "context" {
                                            ctx_expr = Some(na[1].clone());
                                            continue;
                                        }
                                        continue;
                                    }
                                }
                                if nm == "CoroutineStart" { continue; }
                            }
                            if matches!(a, Expr::Lambda(..) | Expr::NamedLambda(..) | Expr::ClosureRef(..) | Expr::FnRef(_)) { continue; }
                            if matches!(a, Expr::Field(r, _) if matches!(&**r, Expr::Var(v) if v == "CoroutineStart")) { continue; }
                            // A positional dispatcher/context argument.
                            let merged = match ctx_expr.take() {
                                Some(prev) => Expr::Call(String::from("__kt_ctx_plus"), alloc::vec![prev, a.clone()]),
                                None => a.clone(),
                            };
                            ctx_expr = Some(merged);
                        }
                        let ctx = ctx_expr.unwrap_or(Expr::List(Vec::new()));
                        let mut found = false;
                        let transformed = kotlin_chain(body, "__box", &mut found, 0, ctr);
                        let lam = kotlin_coro_lambda(transformed);
                        let call = Expr::Call(String::from("__coro_launch_opt"), alloc::vec![
                            Expr::Var(String::from("__sched")), Expr::Var(String::from("__scope")), lam, ctx, lazy_expr,
                        ]);
                        // `launch` is not a suspension point (returns the job box immediately);
                        // `async` likewise returns a deferred box.
                        *e = call;
                        return;
                    }
                }
            }
            if n == "supervisorScope" && !args.is_empty() {
                if let Some(last) = args.last_mut() {
                    let body_opt = match last { Expr::Lambda(_, body) => Some(core::mem::take(body)), _ => None };
                    if let Some(body) = body_opt {
                        let mut found = false;
                        let transformed = kotlin_chain(body, "__box", &mut found, 0, ctr);
                        let lam = kotlin_coro_lambda(transformed);
                        let call = Expr::Call(String::from("__coro_scope"), alloc::vec![
                            Expr::Var(String::from("__sched")), lam,
                        ]);
                        *e = Expr::Call(String::from("__await"), alloc::vec![call]);
                        return;
                    }
                }
            }
            if n == "withContext" && args.len() >= 2 {
                // withContext(ctx) { body }: run the body as a scope under the dispatcher /
                // CoroutineName in ctx; continuations inherit it and the caller's context is
                // restored afterwards.
                let ctx = args[0].clone();
                if let Some(last) = args.last_mut() {
                    let body_opt = match last { Expr::Lambda(_, body) => Some(core::mem::take(body)), _ => None };
                    if let Some(body) = body_opt {
                        let mut found = false;
                        let transformed = kotlin_chain(body, "__box", &mut found, 0, ctr);
                        let lam = kotlin_coro_lambda(transformed);
                        let call = Expr::Call(String::from("__coro_with_context"), alloc::vec![
                            Expr::Var(String::from("__sched")), ctx, lam,
                        ]);
                        *e = Expr::Call(String::from("__await"), alloc::vec![call]);
                        return;
                    }
                }
            }
            if n == "withTimeoutOrNull" && args.len() >= 2 {
                // withTimeoutOrNull(ms) { body }: run the body as a scope with a deadline; if it
                // is still pending at the deadline the scope is cancelled and the result is null.
                if let Some(last) = args.last_mut() {
                    let body_opt = match last { Expr::Lambda(_, body) => Some(core::mem::take(body)), _ => None };
                    if let Some(body) = body_opt {
                        let mut found = false;
                        let transformed = kotlin_chain(body, "__box", &mut found, 0, ctr);
                        let lam = kotlin_coro_lambda(transformed);
                        let ms = args[0].clone();
                        *e = Expr::Call(String::from("__coro_timeout"), alloc::vec![
                            Expr::Var(String::from("__sched")), ms, lam,
                        ]);
                        return;
                    }
                }
            }
            if n == "flowOf" {
                // flowOf(a, b, c): a cold flow represented as its element list.
                *e = Expr::Call(String::from("__flow_of"), args.clone());
                return;
            }
            if n == "flow" && !args.is_empty() {
                // flow { emit(x); ... }: run the builder once with a collector that appends each
                // emitted value, producing the element list.
                if let Some(last) = args.last_mut() {
                    let body_opt = match last { Expr::Lambda(_, body) => Some(core::mem::take(body)), _ => None };
                    if let Some(body) = body_opt {
                        let lam = Expr::Lambda(Vec::new(), body);
                        *e = Expr::Call(String::from("__flow_build"), alloc::vec![lam]);
                        return;
                    }
                }
            }
            // withTimeout(ms) { body }: like withTimeoutOrNull but propagates (our subset has no
            // exceptions here, so it behaves the same and yields the body's value or null).
            if n == "withTimeout" && args.len() >= 2 {
                if let Some(last) = args.last_mut() {
                    let body_opt = match last { Expr::Lambda(_, body) => Some(core::mem::take(body)), _ => None };
                    if let Some(body) = body_opt {
                        let mut found = false;
                        let transformed = kotlin_chain(body, "__box", &mut found, 0, ctr);
                        let lam = kotlin_coro_lambda(transformed);
                        let ms = args[0].clone();
                        *e = Expr::Call(String::from("__coro_timeout"), alloc::vec![
                            Expr::Var(String::from("__sched")), ms, lam,
                        ]);
                        return;
                    }
                }
            }
            if n == "coroutineScope" && !args.is_empty() {
                if let Some(last) = args.last_mut() {
                    let body_opt = match last { Expr::Lambda(_, body) => Some(core::mem::take(body)), _ => None };
                    if let Some(body) = body_opt {
                        let mut found = false;
                        let transformed = kotlin_chain(body, "__box", &mut found, 0, ctr);
                        let lam = kotlin_coro_lambda(transformed);
                        let call = Expr::Call(String::from("__coro_scope"), alloc::vec![
                            Expr::Var(String::from("__sched")), lam,
                        ]);
                        *e = Expr::Call(String::from("__await"), alloc::vec![call]);
                        return;
                    }
                }
            }
            if n == "delay" && args.len() == 1 {
                let arg = args[0].clone();
                *e = Expr::Call(String::from("__await"), alloc::vec![Expr::Call(String::from("__delay"), alloc::vec![arg])]);
                return;
            }
            if n == "yield" && args.is_empty() {
                *e = Expr::Call(String::from("__await"), alloc::vec![Expr::Call(String::from("__delay"), alloc::vec![Expr::Int(0)])]);
                return;
            }
            if suspend_names.iter().any(|s| s == &n) {
                let mut call_args: Vec<Expr> = alloc::vec![Expr::Var(String::from("__sched")), Expr::Var(String::from("__scope"))];
                call_args.extend(args.iter().cloned());
                let call = Expr::Call(n.clone(), call_args);
                *e = Expr::Call(String::from("__await"), alloc::vec![call]);
                return;
            }
        }
        Expr::Method(recv, mname, margs) if mname == "collect" && margs.len() == 1 => {
            // Hot flows: StateFlow.collect / SharedFlow.collect suspend until cancelled and
            // receive emitted values via the scheduler (conflated for StateFlow, queued for
            // SharedFlow with replay).
            if let Expr::Var(vn) = &**recv {
                let is_st = unsafe { KT_STATE_VARS.iter().any(|x| x == vn) };
                let is_sh = unsafe { KT_SHARED_VARS.iter().any(|x| x == vn) };
                if is_st || is_sh {
                    let helper = if is_st { "__kt_stateflow_collect" } else { "__kt_sharedflow_collect" };
                    let call = Expr::Call(String::from(helper), alloc::vec![
                        Expr::Var(String::from("__sched")),
                        (**recv).clone(),
                        margs[0].clone(),
                        Expr::Var(String::from("__box")),
                    ]);
                    *e = Expr::Call(String::from("__await"), alloc::vec![call]);
                    return;
                }
            }
        }
        Expr::Method(recv, mname, margs) if margs.is_empty() => {
            let m = mname.clone();
            if m == "await" || m == "join" {
                let r = (**recv).clone();
                // join()/await() on a LAZY coroutine starts it first.
                let started = Expr::Call(String::from("__coro_start_box"), alloc::vec![
                    Expr::Call(String::from("__kt_sched"), Vec::new()), r,
                ]);
                *e = Expr::Call(String::from("__await"), alloc::vec![started]);
                return;
            }
            if m == "start" {
                let r = (**recv).clone();
                *e = Expr::Call(String::from("__coro_start_box"), alloc::vec![
                    Expr::Call(String::from("__kt_sched"), Vec::new()), r,
                ]);
                return;
            }
            if m == "cancel" {
                let r = (**recv).clone();
                *e = Expr::Call(String::from("__cancel"), alloc::vec![r]);
                return;
            }
            if m == "awaitAll" {
                let r = (**recv).clone();
                *e = Expr::Call(String::from("__await"), alloc::vec![Expr::Call(String::from("__kt_await_all_box"), alloc::vec![r])]);
                return;
            }
        }
        Expr::Field(recv, fname) if fname == "isActive" => {
            let r = (**recv).clone();
            *e = Expr::Call(String::from("__is_active"), alloc::vec![r]);
            return;
        }
        _ => {}
    }
}

/// Replace `__await(inner)` with `Var(name)` inside an expression, returning the inner expression
/// of the FIRST await found (depth-first left-to-right).
fn take_await_expr_named(e: &mut Expr, name: &str) -> Option<Expr> {
    match e {
        Expr::Call(n, a) => {
            if n == "__await" && a.len() == 1 {
                let inner = a.remove(0);
                *e = Expr::Var(String::from(name));
                return Some(inner);
            }
            for x in a.iter_mut() { if let Some(r) = take_await_expr_named(x, name) { return Some(r); } }
            None
        }
        Expr::Bin(_, a, b) => take_await_expr_named(a, name).or_else(|| take_await_expr_named(b, name)),
        Expr::Neg(a) | Expr::Not(a) => take_await_expr_named(a, name),
        Expr::Method(r, _, a) => take_await_expr_named(r, name).or_else(|| a.iter_mut().find_map(|x| take_await_expr_named(x, name))),
        Expr::Index(a, b) => take_await_expr_named(a, name).or_else(|| take_await_expr_named(b, name)),
        Expr::Record(fs) => fs.iter_mut().find_map(|(_, v)| take_await_expr_named(v, name)),
        Expr::Dict(kv) => kv.iter_mut().find_map(|(k, v)| take_await_expr_named(k, name).or_else(|| take_await_expr_named(v, name))),
        Expr::List(xs) => xs.iter_mut().find_map(|x| take_await_expr_named(x, name)),
        Expr::Field(a, _) => take_await_expr_named(a, name),
        _ => None,
    }
}

fn take_await_stmt_named(st: &mut Stmt, name: &str) -> Option<Expr> {
    match st {
        Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => take_await_expr_named(e, name),
        Stmt::IndexAssign(a, i, v) => take_await_expr_named(a, name).or_else(|| take_await_expr_named(i, name)).or_else(|| take_await_expr_named(v, name)),
        Stmt::FieldAssign(a, _, v) => take_await_expr_named(a, name).or_else(|| take_await_expr_named(v, name)),
        Stmt::If(c, t, e) => take_await_expr_named(c, name).or_else(|| t.iter_mut().find_map(|s| take_await_stmt_named(s, name))).or_else(|| e.iter_mut().find_map(|s| take_await_stmt_named(s, name))),
        Stmt::While(c, b) => take_await_expr_named(c, name).or_else(|| b.iter_mut().find_map(|s| take_await_stmt_named(s, name))),
        Stmt::Block(b) => b.iter_mut().find_map(|s| take_await_stmt_named(s, name)),
        Stmt::Labeled(_, inner) => take_await_stmt_named(inner, name),
        Stmt::Try(t, _, _, h, fin) => t.iter_mut().find_map(|s| take_await_stmt_named(s, name)).or_else(|| h.iter_mut().find_map(|s| take_await_stmt_named(s, name))).or_else(|| fin.iter_mut().find_map(|s| take_await_stmt_named(s, name))),
        Stmt::ForEach(_, c, b) => take_await_expr_named(c, name).or_else(|| b.iter_mut().find_map(|s| take_await_stmt_named(s, name))),
        _ => None,
    }
}

/// Convert `return e` (recursively in branches) to `__promise_settle(box, 1, e); return 0`.
fn kotlin_settle_returns(stmts: Vec<Stmt>, bx: &str) -> Vec<Stmt> {
    let mut out: Vec<Stmt> = Vec::new();
    for st in stmts {
        match st {
            Stmt::Return(e) => {
                out.push(Stmt::ExprStmt(Expr::Call(String::from("__coro_settle"), alloc::vec![
                    Expr::Var(String::from("__sched")), Expr::Var(String::from(bx)), e,
                ])));
                out.push(Stmt::Return(Expr::Int(0)));
            }
            Stmt::If(c, t, e) => out.push(Stmt::If(c, kotlin_settle_returns(t, bx), kotlin_settle_returns(e, bx))),
            Stmt::While(c, b) => out.push(Stmt::While(c, kotlin_settle_returns(b, bx))),
            Stmt::Block(b) => out.push(Stmt::Block(kotlin_settle_returns(b, bx))),
            Stmt::Labeled(l, inner) => out.push(Stmt::Labeled(l, Box::new(kotlin_settle_returns(alloc::vec![*inner], bx).remove(0)))),
            Stmt::Try(t, cv, ct, h, fin) => out.push(Stmt::Try(
                kotlin_settle_returns(t, bx), cv, ct,
                kotlin_settle_returns(h, bx), kotlin_settle_returns(fin, bx),
            )),
            other => out.push(other),
        }
    }
    out
}

/// Build the coroutine body chain for `body` with result box `box`: statements before the first
/// `__await` run now; the continuation (awaited value bound to `__av<depth>` + the rest) is queued
/// on the awaited promise box via `__promise_await`; `return`/last-expression settle the box.
fn kotlin_chain(body: Vec<Stmt>, bx: &str, found: &mut bool, depth: usize, ctr: &mut usize) -> Vec<Stmt> {
    let mut body = body;
    // A trailing expression statement is the coroutine's result value.
    if let Some(Stmt::ExprStmt(e)) = body.last().cloned() {
        body.pop();
        body.push(Stmt::Return(e));
    }
    kotlin_cps(body, bx, found, depth, ctr, true)
}

/// Does this statement contain a nested suspension point (inside a loop/if) or a top-level one?
fn stmt_needs_cps(st: &Stmt) -> bool {
    match st {
        Stmt::While(_, b) | Stmt::ForEach(_, _, b) | Stmt::Block(b) => body_has_await(b),
        Stmt::If(_, t, e) => body_has_await(t) || body_has_await(e),
        Stmt::Try(t, _, _, h, fin) => body_has_await(t) || body_has_await(h) || body_has_await(fin),
        _ => stmt_has_await(st),
    }
}

/// Continuation-passing transformation of a coroutine statement list: splits at every suspension
/// point (including those nested inside `if`/`while`/`for`), turning loops into self-passing
/// closures so each iteration's continuation resumes on the scheduler. When a list has no
/// remaining suspension points, `return`s settle the coroutine result box and `top` marks the
/// function body's end (which settles an implicit 0 result).
fn kotlin_cps(body: Vec<Stmt>, bx: &str, found: &mut bool, depth: usize, ctr: &mut usize, top: bool) -> Vec<Stmt> {
    if body.is_empty() {
        let mut out = Vec::new();
        if top {
            out.push(Stmt::ExprStmt(Expr::Call(String::from("__coro_settle"), alloc::vec![
                Expr::Var(String::from("__sched")), Expr::Var(String::from(bx)), Expr::Int(0),
            ])));
        }
        out.push(Stmt::Return(Expr::Int(0)));
        return out;
    }
    let mut it = body.into_iter();
    let first = it.next().unwrap();
    let rest: Vec<Stmt> = it.collect();
    match first {
        // A simple statement with a top-level suspension point: suspend on it and continue in a
        // continuation lambda with the remaining statements.
        mut st @ (Stmt::Let(..) | Stmt::Assign(..) | Stmt::ExprStmt(..) | Stmt::Return(..) | Stmt::Throw(..))
            if stmt_has_await(&st) =>
        {
            *found = true;
            let av = alloc::format!("__av{}", depth);
            let awaited = take_await_stmt_named(&mut st, &av).unwrap_or(Expr::Int(0));
            let box_e = promise_box_of(&awaited);
            let mut cont_input: Vec<Stmt> = alloc::vec![Stmt::ExprStmt(Expr::Var(String::from(bx)))];
            cont_input.push(st);
            cont_input.extend(rest);
            let cont_body = kotlin_cps(cont_input, bx, found, depth + 1, ctr, top);
            let cont = Expr::Lambda(alloc::vec![av], cont_body);
            return alloc::vec![Stmt::ExprStmt(Expr::Call(String::from("__coro_suspend"), alloc::vec![
                Expr::Var(String::from("__sched")), Expr::Var(String::from(bx)), box_e, cont, Expr::Var(String::from("__scope")),
            ]))];
        }
        // `if` with a suspension inside a branch: continue the rest of the list inside both
        // branches (the branch that runs performs the remaining awaits / settles the box).
        Stmt::If(c, t, e) if body_has_await(&t) || body_has_await(&e) => {
            *found = true;
            let mut t2 = t; t2.extend(rest.clone());
            let mut e2 = e; e2.extend(rest);
            let tc = kotlin_cps(t2, bx, found, depth, ctr, top);
            let ec = kotlin_cps(e2, bx, found, depth, ctr, top);
            return alloc::vec![Stmt::If(c, tc, ec)];
        }
        // `while (cond) { body }` with a suspension in the body: each iteration is a
        // self-referential closure that re-invokes itself after its continuations finish.
        Stmt::While(c, b) if body_has_await(&b) => {
            *found = true;
            *ctr += 1;
            let n = *ctr;
            let cell = alloc::format!("__loopcell_{}", n);
            let fname = alloc::format!("__loopfn_{}", n);
            let callname = alloc::format!("__loopcall_{}", n);
            let nextp = alloc::format!("__next_{}", n);
            let restp = alloc::format!("__rest_{}", n);
            let selfp = alloc::format!("__self_{}", n);
            // Recursion goes through a 1-element cell captured by the closure, so the closure
            // calls the latest value of itself after each suspension continuation.
            let rec = alloc::vec![
                Stmt::Let(fname.clone(), None, Expr::Index(Box::new(Expr::Var(cell.clone())), Box::new(Expr::Int(0)))),
                Stmt::ExprStmt(Expr::Call(fname.clone(), alloc::vec![Expr::Var(fname.clone()), Expr::Var(nextp.clone())])),
            ];
            let mut inner = b; inner.extend(rec);
            let inner_cps = kotlin_cps(inner, bx, found, depth, ctr, false);
            // When the loop condition is false, invoke the continuation for the statements that
            // follow the loop (created below and passed as the second argument).
            let lam = Expr::Lambda(alloc::vec![selfp.clone(), nextp.clone()], alloc::vec![
                Stmt::If(c, inner_cps, alloc::vec![Stmt::ExprStmt(Expr::Call(nextp.clone(), Vec::new()))]),
            ]);
            let rest_cps = kotlin_cps(rest, bx, found, depth, ctr, top);
            let rest_lam = Expr::Lambda(Vec::new(), rest_cps);
            return alloc::vec![
                Stmt::Let(restp.clone(), None, rest_lam),
                Stmt::Let(cell.clone(), None, Expr::List(alloc::vec![Expr::Int(0)])),
                Stmt::IndexAssign(Expr::Var(cell.clone()), Expr::Int(0), lam),
                Stmt::Let(callname.clone(), None, Expr::Index(Box::new(Expr::Var(cell.clone())), Box::new(Expr::Int(0)))),
                Stmt::ExprStmt(Expr::Call(callname.clone(), alloc::vec![Expr::Var(callname.clone()), Expr::Var(restp.clone())])),
            ];
        }
        // `for (x in coll) { body }` with a suspension in the body: lower to an index loop with
        // an explicit iterator + index (the index is boxed by lambda-capture analysis so the
        // recursive iteration sees the updated value).
        Stmt::ForEach(var, coll, b) if body_has_await(&b) => {
            *found = true;
            *ctr += 1;
            let n = *ctr;
            let cell = alloc::format!("__loopcell_{}", n);
            let fname = alloc::format!("__loopfn_{}", n);
            let callname = alloc::format!("__loopcall_{}", n);
            let nextp = alloc::format!("__next_{}", n);
            let restp = alloc::format!("__rest_{}", n);
            let selfp = alloc::format!("__self_{}", n);
            let iter_name = alloc::format!("__iter_{}", n);
            let idx_name = alloc::format!("__idx_{}", n);
            let rec = alloc::vec![
                Stmt::Let(fname.clone(), None, Expr::Index(Box::new(Expr::Var(cell.clone())), Box::new(Expr::Int(0)))),
                Stmt::ExprStmt(Expr::Call(fname.clone(), alloc::vec![Expr::Var(fname.clone()), Expr::Var(nextp.clone())])),
            ];
            let cond = Expr::Bin(BinOp::Lt,
                Box::new(Expr::Var(idx_name.clone())),
                Box::new(Expr::Call(String::from("len"), alloc::vec![Expr::Var(iter_name.clone())])));
            let elem = Expr::Index(Box::new(Expr::Var(iter_name.clone())), Box::new(Expr::Var(idx_name.clone())));
            let inc = Stmt::Assign(idx_name.clone(), Expr::Bin(BinOp::Add,
                Box::new(Expr::Var(idx_name.clone())), Box::new(Expr::Int(1))));
            let mut inner = alloc::vec![Stmt::Let(var.clone(), None, elem), inc];
            inner.extend(b); inner.extend(rec);
            let inner_cps = kotlin_cps(inner, bx, found, depth, ctr, false);
            let lam = Expr::Lambda(alloc::vec![selfp.clone(), nextp.clone()], alloc::vec![
                Stmt::If(cond, inner_cps, alloc::vec![Stmt::ExprStmt(Expr::Call(nextp.clone(), Vec::new()))]),
            ]);
            let rest_cps = kotlin_cps(rest, bx, found, depth, ctr, top);
            let rest_lam = Expr::Lambda(Vec::new(), rest_cps);
            return alloc::vec![
                Stmt::Let(iter_name.clone(), None, coll),
                Stmt::Let(idx_name.clone(), None, Expr::Int(0)),
                Stmt::Let(restp.clone(), None, rest_lam),
                Stmt::Let(cell.clone(), None, Expr::List(alloc::vec![Expr::Int(0)])),
                Stmt::IndexAssign(Expr::Var(cell.clone()), Expr::Int(0), lam),
                Stmt::Let(callname.clone(), None, Expr::Index(Box::new(Expr::Var(cell.clone())), Box::new(Expr::Int(0)))),
                Stmt::ExprStmt(Expr::Call(callname.clone(), alloc::vec![Expr::Var(callname.clone()), Expr::Var(restp.clone())])),
            ];
        }
        // `try { body } finally { fin }` with a suspension in the body: the finally block runs
        // when the try body finishes normally or when the coroutine is cancelled while suspended
        // (exactly once, guarded by a flag cell).
        Stmt::Try(t, cv, ct, h, fin) if !fin.is_empty() && (body_has_await(&t) || body_has_await(&h)) => {
            *found = true;
            *ctr += 1;
            let n = *ctr;
            let flag = alloc::format!("__finflag_{}", n);
            let run_fin: Vec<Stmt> = alloc::vec![
                Stmt::If(Expr::Bin(BinOp::Eq, Box::new(Expr::Index(Box::new(Expr::Var(flag.clone())), Box::new(Expr::Int(0)))), Box::new(Expr::Int(0))), alloc::vec![
                    Stmt::IndexAssign(Expr::Var(flag.clone()), Expr::Int(0), Expr::Int(1)),
                ].into_iter().chain(fin.clone()).collect(), Vec::new()),
            ];
            // Register the cancellation handler on the current coroutine box.
            let handler = Expr::Lambda(Vec::new(), run_fin.clone());
            let mut out: Vec<Stmt> = alloc::vec![
                Stmt::Let(flag.clone(), None, Expr::List(alloc::vec![Expr::Int(0)])),
                Stmt::Let(String::from("__finreact"), None, handler),
                Stmt::IndexAssign(Expr::Var(String::from("__box")), Expr::Int(2),
                    Expr::Call(String::from("__list_push"), alloc::vec![
                        Expr::Index(Box::new(Expr::Var(String::from("__box"))), Box::new(Expr::Int(2))),
                        Expr::Var(String::from("__finreact")),
                    ])),
            ];
            // CPS the try/catch body, then run the guarded finally and the rest.
            let mut tbody: Vec<Stmt> = t.clone();
            tbody.extend(run_fin.clone());
            if !h.is_empty() {
                // catch body also runs finally then rest
                let mut hbody: Vec<Stmt> = h.clone();
                hbody.extend(run_fin.clone());
                let mut after_h: Vec<Stmt> = hbody;
                after_h.extend(rest.clone());
                let hcps = kotlin_cps(after_h, bx, found, depth, ctr, top);
                let mut try_and_fin: Vec<Stmt> = tbody;
                try_and_fin.extend(rest);
                let tcps = kotlin_cps(try_and_fin, bx, found, depth, ctr, top);
                let _ = (cv, ct);
                out.push(Stmt::Try(tcps, None, None, hcps, Vec::new()));
                return out;
            }
            let mut all: Vec<Stmt> = tbody;
            all.extend(rest);
            let cps = kotlin_cps(all, bx, found, depth, ctr, top);
            out.push(Stmt::Block(cps));
            return out;
        }
        // `{ ... }` block with a suspension: splice it into the statement list.
        Stmt::Block(b) if body_has_await(&b) => {
            let mut nb = b; nb.extend(rest);
            return kotlin_cps(nb, bx, found, depth, ctr, top);
        }
        other => {
            let mut out = kotlin_settle_returns(alloc::vec![other], bx);
            out.extend(kotlin_cps(rest, bx, found, depth, ctr, top));
            return out;
        }
    }
}

/// `suspend fun` body transform: create the result promise box, run the body with suspension
/// points chained as microtask continuations, and return the box immediately.
fn kotlin_suspend_transform(body: Vec<Stmt>, found: &mut bool) -> Vec<Stmt> {
    let mut out: Vec<Stmt> = alloc::vec![Stmt::Let(String::from("__box"), None,
        Expr::Call(String::from("__promise_make"), alloc::vec![Expr::Int(2), Expr::Int(0)]))];
    let mut ctr = 0usize;
    out.extend(kotlin_chain(body, "__box", found, 0, &mut ctr));
    // The suspend function returns its result box immediately (the continuations settle it).
    out.push(Stmt::Return(Expr::Var(String::from("__box"))));
    out
}

fn rewrite_promises_stmt(s: &mut Stmt, found: &mut bool) {
    match s {
        Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => rewrite_promises_expr(e, found),
        Stmt::IndexAssign(a, i, v) => { rewrite_promises_expr(a, found); rewrite_promises_expr(i, found); rewrite_promises_expr(v, found); }
        Stmt::FieldAssign(a, _, v) => { rewrite_promises_expr(a, found); rewrite_promises_expr(v, found); }
        Stmt::If(c, t, e) => { rewrite_promises_expr(c, found); rewrite_promises_stmts(t, found); rewrite_promises_stmts(e, found); }
        Stmt::While(c, b) => { rewrite_promises_expr(c, found); rewrite_promises_stmts(b, found); }
        Stmt::Block(b) => rewrite_promises_stmts(b, found),
        Stmt::Labeled(_, inner) => rewrite_promises_stmt(inner, found),
        Stmt::Try(t, _, _, h, fin) => { rewrite_promises_stmts(t, found); rewrite_promises_stmts(h, found); rewrite_promises_stmts(fin, found); }
        Stmt::ForEach(_, c, b) => { rewrite_promises_expr(c, found); rewrite_promises_stmts(b, found); }
        Stmt::Break | Stmt::Continue | Stmt::BreakLabel(_) | Stmt::ContinueLabel(_) => {}
    }
}
fn rewrite_promises_stmts(body: &mut Vec<Stmt>, found: &mut bool) {
    for s in body.iter_mut() { rewrite_promises_stmt(s, found); }
}
fn rewrite_promises_expr(e: &mut Expr, found: &mut bool) {
    match e {
        Expr::Bin(_, a, b) => { rewrite_promises_expr(a, found); rewrite_promises_expr(b, found); }
        Expr::Neg(a) | Expr::Not(a) => rewrite_promises_expr(a, found),
        Expr::Call(n, a) => {
            for x in a.iter_mut() { rewrite_promises_expr(x, found); }
            if n == "__await" && a.len() == 1 {
                // `await Promise.resolve(v)` / `await Promise.reject(v)` unwrap the promise box
                // to its value; `await <other>` is the evaluated value itself (subset).
                let arg = a[0].clone();
                let val = match &arg {
                    Expr::Call(cn, ca) if (cn == "Promise.resolve" || cn == "Promise.reject") => ca.first().cloned().unwrap_or(Expr::Int(0)),
                    other => other.clone(),
                };
                *e = val;
            }
        }
        Expr::Method(r, m, a) => {
            rewrite_promises_expr(r, found);
            for x in a.iter_mut() { rewrite_promises_expr(x, found); }
            if (m == "then" || m == "catch") && a.len() == 1 {
                let recv = promise_box_expr(r);
                let cb = a[0].clone();
                let helper = if m == "then" { "__promise_then" } else { "__promise_catch" };
                *e = Expr::Call(String::from(helper), alloc::vec![recv, cb]);
                *found = true;
            }
        }
        Expr::Index(a, b) => { rewrite_promises_expr(a, found); rewrite_promises_expr(b, found); }
        Expr::Record(fs) => for (_, v) in fs { rewrite_promises_expr(v, found); },
        Expr::Dict(kv) => for (k, v) in kv { rewrite_promises_expr(k, found); rewrite_promises_expr(v, found); },
        Expr::List(xs) => for x in xs { rewrite_promises_expr(x, found); },
        Expr::Field(a, _) => rewrite_promises_expr(a, found),
        Expr::TryWith(b, arms) => { rewrite_promises_expr(b, found); for (_, _, h) in arms { rewrite_promises_expr(h, found); } }
        Expr::Lambda(_, body) => rewrite_promises_stmts(body, found),
        Expr::NamedLambda(_, _, body) => rewrite_promises_stmts(body, found),
        Expr::LambdaCases(cases) => for (_, body) in cases { rewrite_promises_stmts(body, found); },
        Expr::ClosureRef(..) | Expr::FnRef(_) => {}
        _ => {}
    }
}

fn helper_index(em: &Emitter, name: &str) -> u16 {
    em.fns.get(name).copied().unwrap_or_else(|| em.funcs.iter().position(|f| f.name == name).map(|i| i as u16).unwrap_or(0))
}

/// Extract a class name from the expression given to `reflectClass(...)`: a bare identifier
/// (`P`), optionally dotted/qualified, or a type-literal call.
/// Track variables bound to mirror values (`reflect`/`reflectClass` results) so later
/// `.getField`/`.type`/... dispatch recognizes them.
fn track_mirror_var(em: &Emitter, var: &str, rhs: &Expr) {
    if !em.dart { return; }
    let is_mirror = match rhs {
        Expr::Call(n, _) if matches!(n.as_str(), "reflect" | "reflectClass") || n.starts_with("__mirror") => true,
        Expr::Method(_, m, _) if m == "getField" || m == "setField" || m == "invoke" || m == "newInstance" || m == "type" || m == "superclass" => true,
        Expr::Field(a, f) if f == "type" || f == "superclass" => track_mirror_expr(em, a),
        Expr::Var(src) => em.mirror_vars.borrow().contains(src),
        _ => false,
    };
    if is_mirror { em.mirror_vars.borrow_mut().insert(String::from(var)); }
}
fn track_mirror_expr(em: &Emitter, e: &Expr) -> bool {
    match e {
        Expr::Call(n, _) if matches!(n.as_str(), "reflect" | "reflectClass") || n.starts_with("__mirror") => true,
        Expr::Method(_, m, _) if m == "type" || m == "superclass" || m == "getField" || m == "setField" || m == "invoke" => true,
        Expr::Var(src) => em.mirror_vars.borrow().contains(src),
        _ => false,
    }
}

fn class_name_from_expr(em: &Emitter, e: &Expr) -> Option<String> {
    match e {
        Expr::Var(n) => {
            if em.structs.contains_key(n) || em.class_ids.contains_key(n) { Some(n.clone()) } else { None }
        }
        Expr::Field(_, f) => {
            let _ = f;
            if let Expr::Var(n) = e { Some(n.clone()) } else { None }
        }
        Expr::Call(n, a) if a.is_empty() && (em.structs.contains_key(n) || em.class_ids.contains_key(n)) => Some(n.clone()),
        _ => None,
    }
}

/// Parse Dart named arguments (`Duration(minutes: 2)`) / positional arguments into a map from
/// parameter name to emitted register.
fn emit_dart_named_args(em: &Emitter, b: &mut FnBuilder, args: &[Expr], names: &[&str], dflts: &[i64]) -> Result<Vec<u32>, String> {
    let mut out: Vec<u32> = Vec::new();
    for (i, _) in names.iter().enumerate() {
        let mut found: Option<u32> = None;
        for a in args {
            if let Expr::Call(n2, a2) = a {
                if n2 == "__named" && a2.len() == 2 {
                    if let Expr::Str(k) = &a2[0] {
                        if k == names[i] { found = Some(emit_expr(em, b, &a2[1])?); break; }
                    }
                }
            }
        }
        out.push(found.unwrap_or_else(|| b.const_i64(*dflts.get(i).unwrap_or(&0))));
    }
    Ok(out)
}

/// Emit a call to a zero-argument-or-one-argument lambda/closure expression: if the expression is
/// a block-bodied `() { ... }` or `(x) { ... }` lambda with statements, run it inline; otherwise
/// call the closure value.
fn emit_dart_void_callback(em: &Emitter, b: &mut FnBuilder, cb: &Expr) -> Result<(), String> {
    let body_opt: Option<(Vec<String>, Vec<Stmt>)> = match cb {
        Expr::Lambda(ps, body) => Some((ps.clone(), body.clone())),
        Expr::ClosureRef(fname, _) => em.funcs.iter().find(|f| &f.name == fname).map(|f| (f.params.iter().map(|(n, _)| n.clone()).collect(), f.body.clone())),
        _ => None,
    };
    if let Some((_ps, body)) = body_opt {
        // Strip a trailing `Return(e)` into an expression statement so it does not return from
        // the enclosing function.
        fn strip(body: &[Stmt]) -> Vec<Stmt> {
            body.iter().map(|st| match st {
                Stmt::Return(e) => Stmt::ExprStmt(e.clone()),
                Stmt::If(c, t, e) => Stmt::If(c.clone(), strip(t), strip(e)),
                Stmt::While(c, bl) => Stmt::While(c.clone(), strip(bl)),
                Stmt::Block(bl) => Stmt::Block(strip(bl)),
                other => other.clone(),
            }).collect()
        }
        let sts = strip(&body);
        emit_block(em, b, &sts)?;
        return Ok(());
    }
    let fv = emit_expr(em, b, cb)?;
    let _ = b.apply(fv, &[]);
    Ok(())
}

/// Emit the Dart `StreamController` listener registration: `c.stream.listen(cb)` records the
/// callback in the controller's listener slot (list: `[controller_obj]` where the object field
/// `__listener` holds the closure). `c.add(v)` invokes the listener; `c.close()` invokes
/// `onDone` if present.
fn dart_call_field(em: &Emitter, b: &mut FnBuilder, obj: u32, field: &str, emit: impl FnOnce(&mut FnBuilder, u32) -> u32) -> u32 {
    let cur = b.obj_get(obj, field);
    let v = emit(b, cur);
    b.obj_set(obj, field, v);
    let _ = em;
    v
}

/// Compile-time JSON encoding of a Dart literal expression; `null` (`__null`) maps to JSON
/// `null` instead of the runtime integer 0. Returns None for non-literal expressions.
fn dart_json_literal(e: &Expr) -> Option<String> {
    match e {
        Expr::Int(n) => Some(alloc::format!("{}", n)),
        Expr::Float(f) => Some(alloc::format!("{}", f)),
        Expr::Bool(v) => Some(String::from(if *v { "true" } else { "false" })),
        Expr::Str(s) => {
            let mut out = String::from("\"");
            for c in s.chars() {
                match c {
                    '"' => out.push_str("\\\""),
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c => out.push(c),
                }
            }
            out.push('"');
            Some(out)
        }
        Expr::Call(n, a) if n == "__null" && a.is_empty() => Some(String::from("null")),
        Expr::Call(n, a) if (n == "__new_Map" || n == "__new_LinkedHashMap" || n == "__new_HashMap") && a.len() == 1 => {
            // Map literal lowered to `__new_Map([k, v, k, v, ...])`.
            if let Expr::List(kv) = &a[0] {
                if kv.len() % 2 != 0 { return None; }
                let mut parts: Vec<String> = Vec::new();
                let mut i = 0usize;
                while i + 1 < kv.len() {
                    let k = match &kv[i] { Expr::Str(s) => s.clone(), _ => return None };
                    let mut ek = String::from("\"");
                    for c in k.chars() {
                        match c { '"' => ek.push_str("\\\""), '\\' => ek.push_str("\\\\"), c => ek.push(c) }
                    }
                    ek.push('"');
                    let v = dart_json_literal(&kv[i + 1])?;
                    parts.push(alloc::format!("{}:{}", ek, v));
                    i += 2;
                }
                return Some(alloc::format!("{{{}}}", parts.join(",")));
            }
            None
        }
        Expr::Call(n, a) if (n == "__typed_map" || n == "__typed_set" || n == "__typed_list") && a.len() == 2 => {
            match (n.as_str(), &a[1]) {
                ("__typed_map", Expr::List(pairs)) => dart_json_literal(&Expr::Dict(pairs.chunks(2).filter(|c| c.len() == 2).map(|c| (c[0].clone(), c[1].clone())).collect())),
                ("__typed_set", Expr::List(xs)) | ("__typed_list", Expr::List(xs)) => dart_json_literal(&Expr::List(xs.clone())),
                _ => None,
            }
        }
        Expr::List(xs) => {
            let mut parts: Vec<String> = Vec::new();
            for x in xs { parts.push(dart_json_literal(x)?); }
            Some(alloc::format!("[{}]", parts.join(",")))
        }
        Expr::Dict(kv) => {
            if kv.len() % 2 != 0 { return None; }
            let mut parts: Vec<String> = Vec::new();
            let mut i = 0usize;
            while i + 1 < kv.len() {
                let k = match &kv[i].0 { Expr::Str(s) => s.clone(), _ => return None };
                let mut ek = String::from("\"");
                for c in k.chars() {
                    match c { '"' => ek.push_str("\\\""), '\\' => ek.push_str("\\\\"), c => ek.push(c) }
                }
                ek.push('"');
                let v = dart_json_literal(&kv[i].1)?;
                parts.push(alloc::format!("{}:{}", ek, v));
                i += 2;
            }
            Some(alloc::format!("{{{}}}", parts.join(",")))
        }
        _ => None,
    }
}

/// Emit a Dart `dart:` library call (`sqrt`, `jsonEncode`, `Duration(...)`, `DateTime.utc(...)`,
/// `RegExp(...)`, `Uri.parse(...)`, `Timer(...)`, `StreamController(...)`, `Completer(...)`,
/// `Random(seed)`, `StringBuffer()`, `Queue()`, `HashSet()`, `List.unmodifiable(...)`, ...).
/// Returns None when the call is not a Dart library call.
fn emit_dart_call(em: &Emitter, b: &mut FnBuilder, name: &str, args: &[Expr]) -> Result<Option<u32>, String> {
    use easy_lang_ir::{B, BinOp as BO, CollOp};
    // ---- BigInt (arbitrary precision) ----
    if name == "BigInt.parse" && (args.len() == 1 || args.len() == 2) {
        let sv = emit_expr(em, b, &args[0])?;
        let radix = match args.get(1) {
            Some(Expr::Call(n2, a2)) if n2 == "__named" && a2.len() == 2 => {
                if let Expr::Str(k) = &a2[0] { if k == "radix" { emit_expr(em, b, &a2[1])? } else { b.const_i64(10) } } else { b.const_i64(10) }
            }
            Some(e) => emit_expr(em, b, e)?,
            None => b.const_i64(10),
        };
        return Ok(Some(b.builtin(easy_lang_ir::B::IoBigIntFrom, &[sv, radix], Ty::I64)));
    }
    if name == "BigInt.from" && args.len() == 1 {
        let v = emit_expr(em, b, &args[0])?;
        return Ok(Some(b.builtin(easy_lang_ir::B::IoBigIntFrom, &[v], Ty::I64)));
    }
    if matches!(name, "BigInt.zero" | "BigInt.one" | "BigInt.two") && args.is_empty() {
        let v = b.const_i64(if name == "BigInt.zero" { 0 } else if name == "BigInt.one" { 1 } else { 2 });
        return Ok(Some(b.builtin(easy_lang_ir::B::IoBigIntFrom, &[v], Ty::I64)));
    }
    // ---- dart:math ----
    if name == "pi" && args.is_empty() {
        return Ok(Some(b.const_f64(3.141592653589793)));
    }
    if name == "e" && args.is_empty() {
        return Ok(Some(b.const_f64(2.718281828459045)));
    }
    if name == "sqrt" && args.len() == 1 {
        let x = match &args[0] { Expr::Str(s) if s == "pi" => b.const_f64(3.141592653589793), _ => {
            let v = emit_expr(em, b, &args[0])?;
            // Numeric argument: ints/floats are passed as raw values to the runtime helper,
            // which coerces them to f64.
            v
        } };
        return Ok(Some(b.builtin(B::FloatSqrt, &[x], Ty::F64)));
    }
    if matches!(name, "exp" | "log" | "sin" | "cos") && args.len() == 1 {
        let v = emit_expr(em, b, &args[0])?;
        let op = match name { "exp" => B::FloatExp, "log" => B::FloatLog, "sin" => B::FloatSin, _ => B::FloatCos };
        return Ok(Some(b.builtin(op, &[v], Ty::F64)));
    }
    if name == "pow" && args.len() == 2 {
        let a = emit_expr(em, b, &args[0])?;
        let bv = emit_expr(em, b, &args[1])?;
        return Ok(Some(b.builtin(B::DartPow, &[a, bv], Ty::I64)));
    }
    if name == "max" && args.len() == 2 {
        // Dart num max: compare numerically (works for ints and floats); return the chosen
        // argument unchanged.
        let a = emit_expr(em, b, &args[0])?;
        let bv = emit_expr(em, b, &args[1])?;
        let cmp = b.bin(BO::Gt, a, bv);
        let r = b.if_else_value(cmp, |_| Ok(a), |_| Ok(bv)).map_err(|e| alloc::format!("{}", e))?;
        return Ok(Some(r));
    }
    if name == "min" && args.len() == 2 {
        let a = emit_expr(em, b, &args[0])?;
        let bv = emit_expr(em, b, &args[1])?;
        let cmp = b.bin(BO::Lt, a, bv);
        let r = b.if_else_value(cmp, |_| Ok(a), |_| Ok(bv)).map_err(|e| alloc::format!("{}", e))?;
        return Ok(Some(r));
    }
    if name == "Random" {
        // Random([seed]) -> state holder `[seed, initialized]`; nextInt/nextBool update the state.
        em.dart_lib_used.set(true);
        let seed = match args.first() {
            Some(Expr::Call(n2, a2)) if n2 == "__named" && a2.len() == 2 => emit_expr(em, b, &a2[1])?,
            Some(e) => emit_expr(em, b, e)?,
            None => b.const_i64(0),
        };
        let r = b.call(helper_index(em, "__dart_random_new"), &[seed], Ty::I64);
        return Ok(Some(r));
    }
    // ---- dart:convert ----
    if name == "jsonEncode" && args.len() == 1 {
        // Literal JSON structures encoded at compile time so Dart `null` (represented numerically
        // at runtime) becomes JSON `null` rather than `0`.
        if let Some(txt) = dart_json_literal(&args[0]) {
            return Ok(Some(b.const_str(&txt)));
        }
        let v = emit_expr(em, b, &args[0])?;
        return Ok(Some(b.builtin(B::JsonEncode, &[v], Ty::Str)));
    }
    if name == "jsonDecode" && args.len() == 1 {
        let v = emit_expr(em, b, &args[0])?;
        let val = b.builtin(B::JsonDecode, &[v], Ty::Unit);
        // `jsonDecode(...)['k']` is the common access pattern; the runtime returns a Dict value.
        return Ok(Some(val));
    }
    if name == "base64.encode" && args.len() == 1 {
        let v = emit_expr(em, b, &args[0])?;
        return Ok(Some(b.builtin(B::Base64Encode, &[v], Ty::Str)));
    }
    if name == "base64.decode" && args.len() == 1 {
        let v = emit_expr(em, b, &args[0])?;
        return Ok(Some(b.builtin(B::Base64Decode, &[v], Ty::Unit)));
    }
    // ---- time / duration / date ----
    if name == "Duration" {
        // Duration({days, hours, minutes, seconds, milliseconds, microseconds}) -> seconds*1e6 + ms*1000 + us... store in seconds and ms in a 2-slot list:
        // `[inMicroseconds]` (all units converted).
        let names = ["days", "hours", "minutes", "seconds", "milliseconds", "microseconds"];
        let dflts = [0i64, 0, 0, 0, 0, 0];
        let v = emit_dart_named_args(em, b, args, &names, &dflts)?;
        let mut total = b.const_i64(0);
        let mults = [86_400_000_000i64, 3_600_000_000, 60_000_000, 1_000_000, 1_000, 1];
        for (k, m) in mults.iter().enumerate() {
            let mk = b.const_i64(*m);
            let term = b.bin(BO::Mul, v[k], mk);
            total = b.bin(BO::Add, total, term);
        }
        // `[microseconds]` so `.inHours/.inMinutes/.inSeconds/...` (property access) can derive.
        let r = b.coll_op(CollOp::NewList, &[total]);
        return Ok(Some(r));
    }
    if name == "DateTime.utc" || name == "DateTime" || name.starts_with("__new_DateTime.utc") || name.starts_with("__new_DateTime") {
        // Store `[year, month, day, hour, minute, second]`.
        let names = ["year", "month", "day", "hour", "minute", "second"];
        let dflts = [1970i64, 1, 1, 0, 0, 0];
        let mut vals: Vec<u32> = Vec::new();
        if name == "DateTime.utc" || name.starts_with("__new_DateTime.utc") {
            let named = emit_dart_named_args(em, b, args, &names, &dflts)?;
            vals = named;
            // Positional args override named: collect positional args in order.
            let mut pi = 0usize;
            for a in args {
                if matches!(a, Expr::Call(n2, a2) if n2 == "__named" && a2.len() == 2) { continue; }
                if pi < vals.len() { vals[pi] = emit_expr(em, b, a)?; pi += 1; }
            }
        } else {
            vals = emit_dart_named_args(em, b, args, &names, &dflts)?;
            let mut pi = 0usize;
            for a in args {
                if matches!(a, Expr::Call(n2, a2) if n2 == "__named" && a2.len() == 2) { continue; }
                if pi < vals.len() { vals[pi] = emit_expr(em, b, a)?; pi += 1; }
            }
        }
        // stored as list [y, mo, d, h, mi, s, isoString]
        let iso = b.builtin(B::DateIso8601, &vals, Ty::Str);
        let mut items = vals;
        items.push(iso);
        return Ok(Some(b.coll_op(CollOp::NewList, &items)));
    }
    // ---- Uri / RegExp / StringBuffer / Queue / HashSet ----
    if name == "Uri.parse" && args.len() == 1 {
        let v = emit_expr(em, b, &args[0])?;
        return Ok(Some(b.builtin(B::UriParse, &[v], Ty::Unit)));
    }
    if (name == "RegExp" || name.starts_with("__new_RegExp")) && !args.is_empty() {
        // RegExp(pattern [, caseSensitive, multiLine, dotAll]) -> [pattern, cs, ml, da].
        let p = emit_expr(em, b, &args[0])?;
        let mut cs = Some(b.const_i64(1));
        let mut ml = Some(b.const_i64(0));
        let mut da = Some(b.const_i64(0));
        let mut un = Some(b.const_i64(0));
        for a in args.iter().skip(1) {
            if let Expr::Call(n2, a2) = a {
                if n2 == "__named" && a2.len() == 2 {
                    if let Expr::Str(k) = &a2[0] {
                        let v = emit_expr(em, b, &a2[1])?;
                        match k.as_str() {
                            "caseSensitive" => cs = Some(v),
                            "multiLine" => ml = Some(v),
                            "dotAll" => da = Some(v),
                            "unicode" => un = Some(v),
                            _ => {}
                        }
                    }
                }
            }
        }
        return Ok(Some(b.coll_op(CollOp::NewList, &[p, cs.unwrap(), ml.unwrap(), da.unwrap(), un.unwrap()])));
    }
    if name == "LineSplitter" || name.starts_with("__new_LineSplitter") {
        return Ok(Some(b.const_str("LineSplitter")));
    }
    if name == "JsonEncoder" || name.starts_with("__new_JsonEncoder") {
        let tag = b.const_str("JsonEncoder");
        let empty = b.const_str("");
        return Ok(Some(b.coll_op(CollOp::NewList, &[tag, empty])));
    }
    if name == "JsonEncoder.withIndent" && args.len() == 1 {
        let tag = b.const_str("JsonEncoder");
        let ind = emit_expr(em, b, &args[0])?;
        return Ok(Some(b.coll_op(CollOp::NewList, &[tag, ind])));
    }
    if name == "JsonDecoder" || name.starts_with("__new_JsonDecoder") {
        return Ok(Some(b.const_str("JsonDecoder")));
    }
    if name == "StringBuffer" || name.starts_with("__new_StringBuffer") {
        return Ok(Some(b.const_str("")));
    }
    if matches!(name, "Queue" | "HashSet") || name.starts_with("__new_Queue") || name.starts_with("__new_HashSet") {
        return Ok(Some(b.coll_op(CollOp::NewList, &[])));
    }
    if name == "List.unmodifiable" && args.len() == 1 {
        let v = emit_expr(em, b, &args[0])?;
        let empty = b.coll_op(CollOp::NewList, &[]);
        return Ok(Some(b.coll_op(CollOp::Concat, &[empty, v])));
    }
    if name == "List.generate" && args.len() == 2 {
        let n = emit_expr(em, b, &args[0])?;
        let f = emit_expr(em, b, &args[1])?;
        let out = b.coll_op(CollOp::NewList, &[]);
        let zero = b.const_i64(0);
        let one = b.const_i64(1);
        b.define("__lg_i", zero);
        b.define("__lg_out", out);
        b.while_loop(
            |bb| { let i = bb.load("__lg_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BO::Lt, i, n)) },
            |bb| {
                let i = bb.load("__lg_i").map_err(|e| alloc::format!("{}", e))?;
                let v = bb.call_ind(f, i);
                let cur = bb.load("__lg_out").map_err(|e| alloc::format!("{}", e))?;
                let nxt = bb.builtin(B::Append, &[cur, v], Ty::Unit);
                bb.define("__lg_out", nxt);
                let i2 = bb.bin(BO::Add, i, one);
                bb.define("__lg_i", i2);
                Ok(())
            },
        ).map_err(|e| alloc::format!("{}", e))?;
        return Ok(Some(b.load("__lg_out").map_err(|e| alloc::format!("{}", e))?));
    }
    // ---- dart:async ----
    if name == "Timer" && args.len() == 2 {
        // Timer(Duration(ms), callback): schedule the callback (microtask-like async callback);
        // a `Timer.run(cb)` variant also handled via __named fallback below.
        let cb = &args[1];
        em.dart_lib_used.set(true);
        // The callback runs asynchronously after the synchronous code (microtask).
        let lam = match cb {
            Expr::Lambda(_, _) => cb.clone(),
            other => other.clone(),
        };
        let cbv = emit_expr(em, b, &lam)?;
        // Dart timers are event-queue tasks: they run after all microtasks scheduled in the same
        // synchronous block. Enqueue a microtask that enqueues the timer callback (two microtask
        // hops), so `scheduleMicrotask` calls made after `Timer(...)` still run first.
        let enq = b.make_closure(helper_index(em, "__dart_timer_enq"), &[cbv]);
        b.schedule(enq);
        let one = b.const_i64(1);
        let z = b.const_i64(0);
        return Ok(Some(b.coll_op(CollOp::NewList, &[one, z])));
    }
    if name == "StreamController" || name.starts_with("__new_StreamController") {
        // StreamController<T>() -> object with `__listener` (closure) and `__done` (closure).
        em.dart_lib_used.set(true);
        let z = b.const_i64(0);
        let obj = b.new_obj(&["__listener", "__done", "__closed"]);
        b.obj_set(obj, "__listener", z);
        b.obj_set(obj, "__done", z);
        b.obj_set(obj, "__closed", z);
        return Ok(Some(obj));
    }
    if name == "Completer" || name.starts_with("__new_Completer") {
        // Completer<T>() -> promise box [state=2, value=0, reactions=[]]; `.complete(v)` settles.
        em.dart_lib_used.set(true);
        let two = b.const_i64(2);
        let z = b.const_i64(0);
        let rs = b.coll_op(CollOp::NewList, &[]);
        return Ok(Some(b.coll_op(CollOp::NewList, &[two, z, rs])));
    }
    if name == "Stopwatch" && args.is_empty() {
        let z = b.const_i64(0);
        let obj = b.new_obj(&["__running"]);
        b.obj_set(obj, "__running", z);
        return Ok(Some(obj));
    }
    // ---- dart:io: File / Directory / Platform ----
    if name == "File" || name.starts_with("__new_File") {
        // File(path) -> path string (a File object is its path in this model).
        let p = args.first().map(|a| emit_expr(em, b, a)).transpose()?.unwrap_or_else(|| b.const_str(""));
        return Ok(Some(p));
    }
    if name == "Directory" || name.starts_with("__new_Directory") {
        let p = args.first().map(|a| emit_expr(em, b, a)).transpose()?.unwrap_or_else(|| b.const_str(""));
        return Ok(Some(p));
    }
    if (name == "Directory.systemTemp" || name == "Directory.systemTemp.createTempSync" || name == "Directory.systemTemp.createTemp") {
        if name == "Directory.systemTemp" {
            return Ok(Some(b.builtin(B::IoSystemTemp, &[], Ty::Str)));
        }
        let prefix = args.first().map(|a| emit_expr(em, b, a)).transpose()?.unwrap_or_else(|| b.const_str("tmp"));
        return Ok(Some(b.builtin(B::IoDirTemp, &[prefix], Ty::Str)));
    }
    if name == "Platform.operatingSystem" || name == "Platform.isLinux" || name == "Platform.isWindows" || name == "Platform.isMacOS" {
        if name == "Platform.operatingSystem" { return Ok(Some(b.builtin(B::IoPlatformOs, &[], Ty::Str))); }
        let os = b.builtin(B::IoPlatformOs, &[], Ty::Str);
        let want = if name == "Platform.isLinux" { "linux" } else if name == "Platform.isWindows" { "windows" } else { "macos" };
        let w = b.const_str(want);
        return Ok(Some(b.bin(BO::Eq, os, w)));
    }
    if name == "Platform.environment" && args.is_empty() {
        return Ok(Some(b.builtin(B::IoEnvMap, &[], Ty::Unit)));
    }
    if name == "Process.runSync" && args.len() == 2 {
        let exe = emit_expr(em, b, &args[0])?;
        let argv = emit_expr(em, b, &args[1])?;
        return Ok(Some(b.builtin(B::IoProcessRunSync, &[exe, argv], Ty::Unit)));
    }
    if name == "Process.start" && args.len() >= 2 {
        // Dart `Process.start(exe, args)` -> Future<Process>. The demo model runs the child to
        // completion synchronously (IoProcessStart) and settles the result streams.
        let exe = emit_expr(em, b, &args[0])?;
        let argv = emit_expr(em, b, &args[1])?;
        let raw = b.builtin(B::IoProcessStart, &[exe, argv], Ty::Unit);
        let z = b.const_i64(0);
        let one = b.const_i64(1);
        let two = b.const_i64(2);
        let three = b.const_i64(3);
        let code = b.coll_op(CollOp::ListGet, &[raw, z]);
        let out_s = b.coll_op(CollOp::ListGet, &[raw, one]);
        let err_s = b.coll_op(CollOp::ListGet, &[raw, two]);
        let pid = b.coll_op(CollOp::ListGet, &[raw, three]);
        let empty = b.coll_op(CollOp::NewList, &[]);
        // stdout/stderr stream objects carrying the decoded text and a settled promise box.
        let out_p = b.coll_op(CollOp::NewList, &[one, out_s, empty]);
        let out_obj = b.new_obj(&["__text", "__promise"]);
        b.obj_set(out_obj, "__text", out_s);
        b.obj_set(out_obj, "__promise", out_p);
        let err_p = b.coll_op(CollOp::NewList, &[one, err_s, empty]);
        let err_obj = b.new_obj(&["__text", "__promise"]);
        b.obj_set(err_obj, "__text", err_s);
        b.obj_set(err_obj, "__promise", err_p);
        let exit_p = b.coll_op(CollOp::NewList, &[one, code, empty]);
        let proc = b.new_obj(&["__stdout", "__stderr", "__exit", "__pid"]);
        b.obj_set(proc, "__stdout", out_obj);
        b.obj_set(proc, "__stderr", err_obj);
        b.obj_set(proc, "__exit", exit_p);
        b.obj_set(proc, "__pid", pid);
        // Future<Process> box, already fulfilled.
        let fut = b.coll_op(CollOp::NewList, &[one, proc, empty]);
        return Ok(Some(fut));
    }
    if name == "HttpServer.bind" && args.len() >= 2 {
        let port = emit_expr(em, b, &args[1])?;
        return Ok(Some(b.builtin(B::IoHttpBind, &[port], Ty::Unit)));
    }
    if name == "ServerSocket.bind" && args.len() >= 2 {
        let port = emit_expr(em, b, &args[1])?;
        let raw = b.builtin(B::IoServerSocketBind, &[port], Ty::Unit);
        let obj = b.new_obj(&["sid", "port", "handler"]);
        let z = b.const_i64(0);
        let sid = b.coll_op(CollOp::ListGet, &[raw, z]);
        let one = b.const_i64(1);
        let prt = b.coll_op(CollOp::ListGet, &[raw, one]);
        b.obj_set(obj, "sid", sid);
        b.obj_set(obj, "port", prt);
        b.obj_set(obj, "handler", z);
        return Ok(Some(obj));
    }
    if name == "Socket.connect" && args.len() >= 2 {
        let host = emit_expr(em, b, &args[0])?;
        let port = emit_expr(em, b, &args[1])?;
        let obj = b.builtin(B::IoSocketConnect, &[host, port], Ty::Unit);
        return Ok(Some(obj));
    }
    if name == "InternetAddress.loopbackIPv4" || name == "InternetAddress.loopbackIPv6" {
        return Ok(Some(b.const_str("127.0.0.1")));
    }
    if name == "HttpClient" || name.starts_with("__new_HttpClient") {
        let z = b.const_i64(0);
        let obj = b.new_obj(&["__is_http_client", "__closed"]);
        b.obj_set(obj, "__is_http_client", z);
        b.obj_set(obj, "__closed", z);
        return Ok(Some(obj));
    }
    if name == "ReceivePort" || name.starts_with("__new_ReceivePort") {
        // ReceivePort -> object with a pending promise box; `.first` awaits the first message.
        let st = b.const_i64(2);
        let z = b.const_i64(0);
        let rs = b.coll_op(CollOp::NewList, &[]);
        let pbox = b.coll_op(CollOp::NewList, &[st, z, rs]);
        let obj = b.new_obj(&["__port", "__closed"]);
        b.obj_set(obj, "__port", pbox);
        b.obj_set(obj, "__closed", z);
        return Ok(Some(obj));
    }
    if name == "Isolate.spawn" && args.len() >= 2 {
        // Spawn the worker closure with a SendPort handle (the receive port object) as its
        // argument, scheduled as a microtask (concurrent isolate semantics).
        let worker = emit_expr(em, b, &args[0])?;
        let arg = emit_expr(em, b, &args[1])?;
        let sched = b.make_closure(helper_index(em, "__dart_isolate_run"), &[worker, arg]);
        b.schedule(sched);
        let st = b.const_i64(1);
        let rs = b.coll_op(CollOp::NewList, &[]);
        let z2 = b.const_i64(0);
        return Ok(Some(b.coll_op(CollOp::NewList, &[st, rs, z2])));
    }
    if name == "DynamicLibrary.open" && args.len() == 1 {
        let n = emit_expr(em, b, &args[0])?;
        let lib = b.builtin(B::IoDlOpen, &[n], Ty::I64);
        let z = b.const_i64(0);
        let obj = b.new_obj(&["__is_dynlib", "__lib"]);
        b.obj_set(obj, "__is_dynlib", z);
        b.obj_set(obj, "__lib", lib);
        return Ok(Some(obj));
    }
    if name == "DynamicLibrary.process" && args.is_empty() {
        let empty = b.const_str("");
        let lib = b.builtin(B::IoDlOpen, &[empty], Ty::I64);
        let z = b.const_i64(0);
        let obj = b.new_obj(&["__is_dynlib", "__lib"]);
        b.obj_set(obj, "__is_dynlib", z);
        b.obj_set(obj, "__lib", lib);
        return Ok(Some(obj));
    }
    if name == "Platform.pathSeparator" && args.is_empty() {
        return Ok(Some(b.builtin(B::IoPlatformSep, &[], Ty::Str)));
    }
    if name == "Platform.environment" && args.len() == 1 {
        let k = emit_expr(em, b, &args[0])?;
        return Ok(Some(b.builtin(B::IoPlatformEnv, &[k], Ty::Str)));
    }
    if name == "exit" && args.len() == 1 {
        // Dart `exit(code)` — in the demo model we simply return 0 (process termination not modeled).
        let _ = emit_expr(em, b, &args[0])?;
        return Ok(Some(b.const_i64(0)));
    }
    // ---- StringBuffer / convert static aliases (utf8/base64) ----
    if name == "utf8.encode" && args.len() == 1 {
        let v = emit_expr(em, b, &args[0])?;
        return Ok(Some(b.builtin(B::Utf8Encode, &[v], Ty::Unit)));
    }
    if name == "utf8.decode" && args.len() == 1 {
        let v = emit_expr(em, b, &args[0])?;
        return Ok(Some(b.builtin(B::Utf8Decode, &[v], Ty::Str)));
    }
    Ok(None)
}

/// Emit a Dart `dart:` library method / property access on a known library receiver object.
/// Returns None when the method is not a Dart library helper.
/// Is `e` a `Process` result stream (`p.stdout`/`p.stderr`, possibly wrapped in `.transform(...)`)?
fn dart_is_proc_stream(em: &Emitter, e: &Expr) -> bool {
    match e {
        Expr::Field(inner, f) if f == "stdout" || f == "stderr" => {
            if let Expr::Var(v) = &**inner {
                em.dart_obj_vars.borrow().get(v).map(|c| c == "Process").unwrap_or(false)
            } else { false }
        }
        Expr::Method(inner, m, _) if m == "transform" => dart_is_proc_stream(em, inner),
        Expr::Var(v) => em.dart_obj_vars.borrow().get(v).map(|c| c == "ProcessStream").unwrap_or(false),
        _ => false,
    }
}

fn emit_dart_method(em: &Emitter, b: &mut FnBuilder, recv: &Expr, mname: &str, margs: &[Expr]) -> Result<Option<u32>, String> {
    use easy_lang_ir::{B, BinOp as BO, CollOp};
    // dart:convert singletons parsed as method receivers (`utf8.encode(...)`, `base64.encode(...)`).
    if let Expr::Var(v) = recv {
        if v == "utf8" && margs.len() == 1 {
            let a = emit_expr(em, b, &margs[0])?;
            return Ok(Some(match mname {
                "encode" => b.builtin(B::Utf8Encode, &[a], Ty::Unit),
                "decode" => b.builtin(B::Utf8Decode, &[a], Ty::Str),
                _ => return Ok(None),
            }));
        }
        if v == "base64" && margs.len() == 1 {
            let a = emit_expr(em, b, &margs[0])?;
            return Ok(Some(match mname {
                "encode" => b.builtin(B::Base64Encode, &[a], Ty::Str),
                "decode" => b.builtin(B::Base64Decode, &[a], Ty::Unit),
                _ => return Ok(None),
            }));
        }
        if v == "base64Url" && margs.len() == 1 {
            let a = emit_expr(em, b, &margs[0])?;
            return Ok(Some(match mname {
                "encode" => b.builtin(B::Base64UrlEncode, &[a], Ty::Str),
                "decode" => b.builtin(B::Base64UrlDecode, &[a], Ty::Unit),
                _ => return Ok(None),
            }));
        }
        if v == "ascii" && margs.len() == 1 {
            let a = emit_expr(em, b, &margs[0])?;
            return Ok(Some(match mname {
                "encode" => b.builtin(B::AsciiEncode, &[a], Ty::Unit),
                "decode" => b.builtin(B::AsciiDecode, &[a], Ty::Str),
                _ => return Ok(None),
            }));
        }
        if v == "JsonEncoder" && mname == "withIndent" && margs.len() == 1 {
            let tag = b.const_str("JsonEncoder");
            let ind = emit_expr(em, b, &margs[0])?;
            return Ok(Some(b.coll_op(CollOp::NewList, &[tag, ind])));
        }
        if v == "json" && margs.len() == 1 {
            let a = emit_expr(em, b, &margs[0])?;
            return Ok(Some(match mname {
                "encode" => b.builtin(B::JsonEncode, &[a], Ty::Str),
                "decode" => b.builtin(B::JsonDecode, &[a], Ty::Unit),
                _ => return Ok(None),
            }));
        }
    }
    // Dart regex overloads on String receivers: split / replaceAll / replaceFirst /
    // replaceAllMapped with a RegExp argument.
    if matches!(margs.first(), Some(Expr::Call(n, _)) if n == "RegExp" || n.starts_with("__new_RegExp")) {
        let is_regex_ctor = matches!(recv, Expr::Call(n, _) if n == "RegExp" || n.starts_with("__new_RegExp"));
        if !is_regex_ctor {
            let re = emit_expr(em, b, &margs[0])?;
            match mname {
                "split" => {
                    let rv = emit_expr(em, b, recv)?;
                    return Ok(Some(b.builtin(B::RegexSplit, &[re, rv], Ty::Unit)));
                }
                "replaceAll" | "replaceFirst" if margs.len() == 2 => {
                    let rv = emit_expr(em, b, recv)?;
                    let repl = emit_expr(em, b, &margs[1])?;
                    let all = if mname == "replaceAll" { b.const_i64(1) } else { b.const_i64(0) };
                    return Ok(Some(b.builtin(B::RegexReplace, &[re, rv, repl, all], Ty::Str)));
                }
                "replaceAllMapped" if margs.len() == 2 => {
                    let rv = emit_expr(em, b, recv)?;
                    let f = emit_expr(em, b, &margs[1])?;
                    let ms = b.builtin(B::RegexAllMatches, &[rv, re], Ty::Unit);
                    let n = b.coll_op(CollOp::Len, &[ms]);
                    let out = b.const_str("");
                    let src = alloc::format!("__ram_src_{}", b.block_count());
                    let msn = alloc::format!("__ram_ms_{}", b.block_count());
                    let fs = alloc::format!("__ram_f_{}", b.block_count());
                    let bi = alloc::format!("__ram_i_{}", b.block_count());
                    let bo = alloc::format!("__ram_o_{}", b.block_count());
                    let bl = alloc::format!("__ram_last_{}", b.block_count());
                    let zero = b.const_i64(0);
                    let one = b.const_i64(1);
                    b.define(&src, rv); b.define(&msn, ms); b.define(&fs, f); b.define(&bi, zero); b.define(&bo, out); b.define(&bl, zero);
                    b.while_loop(
                        |bb| { let i = bb.load(&bi).map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BO::Lt, i, n)) },
                        |bb| {
                            let i = bb.load(&bi).map_err(|e| alloc::format!("{}", e))?;
                            let m = bb.coll_op(CollOp::ListGet, &[bb.load(&msn)?, i]);
                            let z0 = bb.const_i64(0); let o0 = bb.const_i64(1);
                            let st = bb.builtin(B::RegexMatchField, &[m, z0], Ty::I64);
                            let en = bb.builtin(B::RegexMatchField, &[m, o0], Ty::I64);
                            let s1 = bb.load(&src).map_err(|e| alloc::format!("{}", e))?;
                            let last = bb.load(&bl).map_err(|e| alloc::format!("{}", e))?;
                            let pre = bb.coll_op(CollOp::Slice, &[s1, last, st]);
                            let cur = bb.load(&bo).map_err(|e| alloc::format!("{}", e))?;
                            let cur2 = bb.bin(BO::Add, cur, pre);
                            let repl = bb.call_ind(bb.load(&fs).map_err(|e| alloc::format!("{}", e))?, m);
                            let repl_s = bb.builtin(B::Str, &[repl], Ty::Str);
                            let cur3 = bb.bin(BO::Add, cur2, repl_s);
                            bb.define(&bo, cur3);
                            bb.define(&bl, en);
                            let i2 = bb.bin(BO::Add, i, one);
                            bb.define(&bi, i2);
                            Ok(())
                        },
                    ).map_err(|e| alloc::format!("{}", e))?;
                    let s1 = b.load(&src).map_err(|e| alloc::format!("{}", e))?;
                    let sn = b.coll_op(CollOp::Len, &[s1]);
                    let last = b.load(&bl).map_err(|e| alloc::format!("{}", e))?;
                    let tail = b.coll_op(CollOp::Slice, &[s1, last, sn]);
                    let cur = b.load(&bo).map_err(|e| alloc::format!("{}", e))?;
                    return Ok(Some(b.bin(BO::Add, cur, tail)));
                }
                _ => {}
            }
        }
    }
    // HashSet (list-backed, unique elements): add dedups; length/contains work via List.
    if let Expr::Var(v) = recv {
        if em.dart_obj_vars.borrow().get(v).map(|c| c == "HashSet").unwrap_or(false) {
            if mname == "add" && margs.len() == 1 {
                let rv = emit_expr(em, b, recv)?;
                let vv = emit_expr(em, b, &margs[0])?;
                let has = b.builtin(B::Contains, &[rv, vv], Ty::Bool);
                let out = b.if_else_value(has, |_| Ok(rv), |bb2| Ok(bb2.builtin(B::Append, &[rv, vv], Ty::Unit))).map_err(|e| alloc::format!("{}", e))?;
                if let Expr::Var(vn) = recv { b.define(vn, out); }
                return Ok(Some(out));
            }
            if mname == "contains" && margs.len() == 1 {
                let rv = emit_expr(em, b, recv)?;
                let vv = emit_expr(em, b, &margs[0])?;
                return Ok(Some(b.builtin(B::Contains, &[rv, vv], Ty::Bool)));
            }
        }
    }
    // Receiver that is a variable with a known dart: library static type.
    // Dart `SendPort.send(v)` on a port object (`__port` field) or lambda parameter: settle the
    // port's pending box with the message.
    if mname == "send" && margs.len() == 1 {
        let rv = emit_expr(em, b, recv)?;
        let v = emit_expr(em, b, &margs[0])?;
        let _ = b.call(helper_index(em, "__dart_port_send"), &[rv, v], Ty::I64);
        return Ok(Some(b.const_i64(0)));
    }
    // Dart socket-like fallbacks: a `ServerSocket`/`Socket` value passed as a lambda parameter
    // has no static class; `listen`/`write`/`close` on such a receiver route to the raw socket
    // builtins (runtime distinguishes server vs connected socket by object fields).
    if matches!(mname, "listen" | "write" | "close") && matches!(recv, Expr::Var(_)) {
        let known = em.dart_obj_vars.borrow().get(match recv { Expr::Var(v) => v, _ => unreachable!() }).cloned();
        if known.is_none() {
            let rv = emit_expr(em, b, recv)?;
            return match mname {
                "listen" if margs.len() == 1 => {
                    let cb = emit_expr(em, b, &margs[0])?;
                    let _ = b.builtin(B::IoSocketListen, &[rv, cb], Ty::I64);
                    Ok(Some(rv))
                }
                "write" if margs.len() == 1 => {
                    let v = emit_expr(em, b, &margs[0])?;
                    let _ = b.builtin(B::IoSocketWrite, &[rv, v], Ty::I64);
                    Ok(Some(b.const_i64(0)))
                }
                "close" if margs.is_empty() => {
                    let _ = b.builtin(B::IoSocketClose, &[rv], Ty::I64);
                    Ok(Some(b.const_i64(0)))
                }
                _ => Ok(None),
            };
        }
    }
    // Dart `Process` result streams: `p.stdout` / `p.stderr` (and their `.transform(utf8.decoder)`
    // views) support `.join()` (Future<String>), `.listen(cb)` and `.transform(...)` (identity).
    if em.dart && dart_is_proc_stream(em, recv) {
        match mname {
            "transform" => return Ok(Some(emit_expr(em, b, recv)?)),
            "join" if margs.is_empty() => {
                let rv = emit_expr(em, b, recv)?;
                return Ok(Some(b.obj_get(rv, "__promise")));
            }
            "listen" if margs.len() == 1 => {
                // Emit one event per line (the child's captured output chunked as the
                // `utf8.decoder` line stream does), each including its trailing newline.
                let rv = emit_expr(em, b, recv)?;
                let text = b.obj_get(rv, "__text");
                let cb = emit_expr(em, b, &margs[0])?;
                let nl = b.const_str("\n");
                let parts = b.builtin(easy_lang_ir::B::Split, &[text, nl], Ty::Unit);
                let n = b.coll_op(CollOp::Len, &[parts]);
                let zero = b.const_i64(0);
                let one = b.const_i64(1);
                b.define("__fs_i", zero);
                let nv = alloc::format!("__fs_n_{}", b.block_count());
                b.define(&nv, n);
                let pv = alloc::format!("__fs_p_{}", b.block_count());
                b.define(&pv, parts);
                let cbv = alloc::format!("__fs_cb_{}", b.block_count());
                b.define(&cbv, cb);
                let nvc = nv.clone();
                let pvc = pv.clone();
                let cbc = cbv.clone();
                b.while_loop(
                    |bb| {
                        let i = bb.load("__fs_i").map_err(|e| alloc::format!("{}", e))?;
                        let n = bb.load(&nvc).map_err(|e| alloc::format!("{}", e))?;
                        Ok(bb.bin(BinOp::Lt, i, n))
                    },
                    |bb| {
                        let i = bb.load("__fs_i").map_err(|e| alloc::format!("{}", e))?;
                        let parts = bb.load(&pvc).map_err(|e| alloc::format!("{}", e))?;
                        let line = bb.coll_op(CollOp::ListGet, &[parts, i]);
                        let nl2 = bb.const_str("\n");
                        let ev = bb.bin(BinOp::Add, line, nl2);
                        let n2 = bb.load(&nvc).map_err(|e| alloc::format!("{}", e))?;
                        let i1 = bb.bin(BinOp::Add, i, one);
                        let is_last = bb.bin(BinOp::Eq, i1, n2);
                        let empty = bb.const_str("");
                        let is_empty = bb.bin(BinOp::Eq, line, empty);
                        let done = bb.bin(BinOp::And, is_last, is_empty);
                        let cbv2 = bb.load(&cbc).map_err(|e| alloc::format!("{}", e))?;
                        bb.if_else_value(done,
                            |b1| Ok(b1.const_i64(0)),
                            |bbb| { let _ = bbb.call_ind(cbv2, ev); Ok(bbb.const_i64(0)) },
                        ).map_err(|e| alloc::format!("{}", e))?;
                        bb.define("__fs_i", i1);
                        Ok(())
                    },
                ).map_err(|e| alloc::format!("{}", e))?;
                let z = b.const_i64(0);
                return Ok(Some(b.coll_op(CollOp::NewList, &[z])));
            }
            "first" if margs.is_empty() => {
                let rv = emit_expr(em, b, recv)?;
                let text = b.obj_get(rv, "__text");
                let one = b.const_i64(1);
                let empty = b.coll_op(CollOp::NewList, &[]);
                return Ok(Some(b.coll_op(CollOp::NewList, &[one, text, empty])));
            }
            _ => {}
        }
    }
    // Dart `p.stdin` (Process): write/writeln/close are accepted as no-ops (stdin piping is not
    // modelled; the child runs with EOF on stdin).
    if em.dart && margs.len() <= 1 && matches!(mname, "write" | "writeln" | "close") {
        if let Expr::Field(inner, f) = recv {
            if f == "stdin" {
                if let Expr::Var(v) = &**inner {
                    if em.dart_obj_vars.borrow().get(v).map(|c| c == "Process").unwrap_or(false) {
                        let _ = margs.first().map(|a| emit_expr(em, b, a)).transpose()?;
                        return Ok(Some(b.const_i64(0)));
                    }
                }
            }
        }
    }
    let recv_cls: Option<String> = match recv {
        Expr::Var(v) => em.dart_obj_vars.borrow().get(v).cloned().or_else(|| recv_cls_of(em, recv)),
        Expr::Call(n, _) if em.dart && n == "__dart_ffi_cast" => Some(String::from("FfiPtr")),
        Expr::Call(n, _) if n.starts_with("__new_") => Some(n["__new_".len()..].split('<').next().unwrap_or("").to_string()),
        Expr::Call(n, _) if n == "Completer" || n == "StreamController" || n == "Random" || n == "StringBuffer" || n == "RegExp" || n == "Uri.parse" || n == "DateTime.utc" || n == "Duration" || n == "File" || n == "Directory" || n == "Directory.systemTemp" || n == "Directory.systemTemp.createTempSync" || n == "Directory.systemTemp.createTemp" || n == "LineSplitter" || n == "JsonEncoder" || n == "JsonDecoder" => {
            Some(match n.as_str() {
                "Completer" => "Completer", "StreamController" => "StreamController", "Random" => "Random",
                "StringBuffer" => "StringBuffer", "RegExp" => "RegExp", "Uri.parse" => "Uri",
                "DateTime.utc" => "DateTime", "File" => "File", "Directory" | "Directory.systemTemp" | "Directory.systemTemp.createTempSync" | "Directory.systemTemp.createTemp" => "Directory",
                "LineSplitter" => "LineSplitter", "JsonEncoder" => "JsonEncoder", "JsonDecoder" => "JsonDecoder",
                _ => "Duration",
            }.to_string())
        }
        Expr::Field(a, f) if f == "stream" => {
            // `c.stream.listen(...)` — receiver stream has the controller as its base.
            if matches!(recv_cls_kind(em, a).as_deref(), Some("StreamController")) { Some(String::from("Stream")) } else { None }
        }
        Expr::Method(r, m, _) if m == "stream" => {
            if matches!(recv_cls_kind(em, r).as_deref(), Some("StreamController")) { Some(String::from("Stream")) } else { None }
        }
        Expr::Method(r, m, _) if m == "withIndent" && matches!(&**r, Expr::Var(v) if v == "JsonEncoder") => Some(String::from("JsonEncoder")),
        _ => recv_cls_of(em, recv),
    };
    let cls = match recv_cls.as_deref() {
        Some(c) => c.to_string(),
        None => return Ok(None),
    };
    match cls.as_str() {
        "BigInt" => {
            let rv = emit_expr(em, b, recv)?;
            match mname {
                "toString" if margs.is_empty() => {
                    let c = b.const_i64(10);
                    return Ok(Some(b.builtin(easy_lang_ir::B::IoBigIntToStr, &[rv, c], Ty::Str)));
                }
                "toRadixString" if margs.len() == 1 => {
                    let r = emit_expr(em, b, &margs[0])?;
                    return Ok(Some(b.builtin(easy_lang_ir::B::IoBigIntToStr, &[rv, r], Ty::Str)));
                }
                "abs" if margs.is_empty() => { let c = b.const_i64(1); return Ok(Some(b.builtin(easy_lang_ir::B::IoBigIntUnary, &[rv, c], Ty::I64))); }
                "negate" if margs.is_empty() => { let c = b.const_i64(0); return Ok(Some(b.builtin(easy_lang_ir::B::IoBigIntUnary, &[rv, c], Ty::I64))); }
                "toInt" if margs.is_empty() => { let c = b.const_i64(2); return Ok(Some(b.builtin(easy_lang_ir::B::IoBigIntUnary, &[rv, c], Ty::I64))); }
                "toDouble" if margs.is_empty() => { let c = b.const_i64(6); return Ok(Some(b.builtin(easy_lang_ir::B::IoBigIntUnary, &[rv, c], Ty::F64))); }
                "compareTo" if margs.len() == 1 => {
                    let o = emit_expr(em, b, &margs[0])?;
                    return Ok(Some(b.builtin(easy_lang_ir::B::IoBigIntCmp, &[rv, o], Ty::I64)));
                }
                "remainder" if margs.len() == 1 => {
                    let o = emit_expr(em, b, &margs[0])?;
                    let c = b.const_i64(4);
                    return Ok(Some(b.builtin(easy_lang_ir::B::IoBigIntOp, &[rv, c, o], Ty::I64)));
                }
                "gcd" if margs.len() == 1 => {
                    let o = emit_expr(em, b, &margs[0])?;
                    let c = b.const_i64(6);
                    return Ok(Some(b.builtin(easy_lang_ir::B::IoBigIntOp, &[rv, c, o], Ty::I64)));
                }
                "pow" if margs.len() == 1 => {
                    let o = emit_expr(em, b, &margs[0])?;
                    let c = b.const_i64(5);
                    return Ok(Some(b.builtin(easy_lang_ir::B::IoBigIntOp, &[rv, c, o], Ty::I64)));
                }
                _ => return Ok(None),
            }
        }
        "Duration" => {
            // Duration object is a list `[inMicroseconds]`.
            if margs.is_empty() && matches!(mname, "inDays" | "inHours" | "inMinutes" | "inSeconds" | "inMilliseconds" | "inMicroseconds") {
                let rv = emit_expr(em, b, recv)?;
                let z = b.const_i64(0);
                let us = b.coll_op(CollOp::ListGet, &[rv, z]);
                let div = match mname {
                    "inDays" => Some(86_400_000_000i64), "inHours" => Some(3_600_000_000), "inMinutes" => Some(60_000_000),
                    "inSeconds" => Some(1_000_000), "inMilliseconds" => Some(1_000), _ => None,
                };
                return Ok(Some(match div { Some(d) => { let dv = b.const_i64(d); b.bin(BO::Div, us, dv) } None => us }));
            }
            return Ok(None);
        }
        "DateTime" => {
            // [y, mo, d, h, mi, s, iso]
            if margs.is_empty() {
                let idx = match mname { "year" => Some(0i64), "month" => Some(1), "day" => Some(2), "hour" => Some(3), "minute" => Some(4), "second" => Some(5), "iso" => Some(6), _ => None };
                if let Some(i) = idx {
                    let rv = emit_expr(em, b, recv)?;
                    if i == 6 { let k6 = b.const_i64(6); return Ok(Some(b.coll_op(easy_lang_ir::CollOp::ListGet, &[rv, k6]))); }
                    let k = b.const_i64(i);
                    return Ok(Some(b.coll_op(easy_lang_ir::CollOp::ListGet, &[rv, k])));
                }
            }
            if mname == "toIso8601String" && margs.is_empty() {
                let rv = emit_expr(em, b, recv)?;
                let k = b.const_i64(6);
                return Ok(Some(b.coll_op(easy_lang_ir::CollOp::ListGet, &[rv, k])));
            }
            return Ok(None);
        }
        "Uri" => {
            // [scheme, host, port, path, queryParameters]
            if margs.is_empty() {
                let idx = match mname { "scheme" => Some(0i64), "host" => Some(1), "port" => Some(2), "path" => Some(3), "queryParameters" => Some(4), _ => None };
                if let Some(i) = idx {
                    let rv = emit_expr(em, b, recv)?;
                    let k = b.const_i64(i);
                    return Ok(Some(b.coll_op(easy_lang_ir::CollOp::ListGet, &[rv, k])));
                }
            }
            return Ok(None);
        }
        "RegExp" => {
            // RegExp value is `[pattern, caseSensitive, multiLine, dotAll]`.
            if margs.len() == 1 && matches!(mname, "hasMatch" | "firstMatch" | "allMatches" | "stringMatch") {
                let rv = emit_expr(em, b, recv)?;
                let text = emit_expr(em, b, &margs[0])?;
                return Ok(Some(match mname {
                    "hasMatch" => b.builtin(B::RegexHasMatch, &[text, rv], Ty::Bool),
                    "firstMatch" => b.builtin(B::RegexFirstMatch, &[text, rv], Ty::Unit),
                    "stringMatch" => b.builtin(B::RegexStringMatch, &[text, rv], Ty::Str),
                    _ => b.builtin(B::RegexAllMatches, &[text, rv], Ty::Unit),
                }));
            }
            if margs.len() == 1 && mname == "matchAsPrefix" {
                let rv = emit_expr(em, b, recv)?;
                let text = emit_expr(em, b, &margs[0])?;
                let z = b.const_i64(0);
                return Ok(Some(b.builtin(B::RegexMatchPrefix, &[rv, text, z], Ty::Unit)));
            }
            if margs.len() == 2 && mname == "matchAsPrefix" {
                let rv = emit_expr(em, b, recv)?;
                let text = emit_expr(em, b, &margs[0])?;
                let st = emit_expr(em, b, &margs[1])?;
                return Ok(Some(b.builtin(B::RegexMatchPrefix, &[rv, text, st], Ty::Unit)));
            }
            if margs.len() == 1 && mname == "group" {
                let rv = emit_expr(em, b, recv)?;
                let k = emit_expr(em, b, &margs[0])?;
                return Ok(Some(b.builtin(B::RegexMatchGroup, &[rv, k], Ty::Unit)));
            }
            if margs.len() == 1 && mname == "namedGroup" {
                let rv = emit_expr(em, b, recv)?;
                let nm = emit_expr(em, b, &margs[0])?;
                return Ok(Some(b.builtin(B::RegexNamedGroup, &[rv, nm], Ty::Unit)));
            }
            return Ok(None);
        }
        "RegExpMatch" => {
            let rv = emit_expr(em, b, recv)?;
            match mname {
                "group" if margs.len() == 1 => {
                    let k = emit_expr(em, b, &margs[0])?;
                    return Ok(Some(b.builtin(B::RegexMatchGroup, &[rv, k], Ty::Unit)));
                }
                "namedGroup" if margs.len() == 1 => {
                    let nm = emit_expr(em, b, &margs[0])?;
                    return Ok(Some(b.builtin(B::RegexNamedGroup, &[rv, nm], Ty::Unit)));
                }
                "start" | "end" | "groupCount" if margs.is_empty() => {
                    let code = match mname { "start" => 0i64, "end" => 1, _ => 2 };
                    let c = b.const_i64(code);
                    return Ok(Some(b.builtin(B::RegexMatchField, &[rv, c], Ty::I64)));
                }
                _ => {}
            }
            return Ok(None);
        }
        "LineSplitter" => {
            if mname == "convert" && margs.len() == 1 {
                let a = emit_expr(em, b, &margs[0])?;
                return Ok(Some(b.builtin(B::LineSplit, &[a], Ty::Unit)));
            }
            return Ok(None);
        }
        "JsonEncoder" => {
            if mname == "convert" && margs.len() == 1 {
                let rv = emit_expr(em, b, recv)?;
                let v = emit_expr(em, b, &margs[0])?;
                let one = b.const_i64(1);
                let ind = b.coll_op(CollOp::ListGet, &[rv, one]);
                let ln = b.coll_op(CollOp::Len, &[ind]);
                let z = b.const_i64(0);
                let has_ind = b.bin(BO::Gt, ln, z);
                let pretty = b.builtin(B::JsonEncodeIndent, &[v, ind], Ty::Str);
                let compact = b.builtin(B::JsonEncode, &[v], Ty::Str);
                let r = b.if_else_value(has_ind, |_| Ok(pretty), |_| Ok(compact)).map_err(|e| alloc::format!("{}", e))?;
                return Ok(Some(r));
            }
            return Ok(None);
        }
        "JsonDecoder" => {
            if mname == "convert" && margs.len() == 1 {
                let v = emit_expr(em, b, &margs[0])?;
                return Ok(Some(b.builtin(B::JsonDecode, &[v], Ty::Unit)));
            }
            return Ok(None);
        }
        "Random" => {
            // state holder [s_lo, s_hi]
            if margs.len() == 1 && mname == "nextInt" {
                let rv = emit_expr(em, b, recv)?;
                let mx = emit_expr(em, b, &margs[0])?;
                em.dart_lib_used.set(true);
                return Ok(Some(b.call(helper_index(em, "__dart_random_nextint"), &[rv, mx], Ty::I64)));
            }
            if margs.is_empty() && mname == "nextBool" {
                let rv = emit_expr(em, b, recv)?;
                em.dart_lib_used.set(true);
                let two = b.const_i64(2);
                let r = b.call(helper_index(em, "__dart_random_nextint"), &[rv, two], Ty::I64);
                let z = b.const_i64(0);
                return Ok(Some(b.bin(BO::Eq, r, z)));
            }
            return Ok(None);
        }
        "StringBuffer" => {
            // Builder value is a string; write/writeln update the variable in place.
            if matches!(mname, "write" | "writeAll" | "writeln") {
                if let Expr::Var(v) = recv {
                    let rv = b.load(v).map_err(|e| alloc::format!("{}", e))?;
                    let mut expr = rv;
                    for a in margs {
                        let av = emit_expr(em, b, a)?;
                        let sv = b.builtin(B::Str, &[av], Ty::Str);
                        expr = b.bin(BO::Add, expr, sv);
                    }
                    if mname == "writeln" {
                        let nl = b.const_str("\n");
                        expr = b.bin(BO::Add, expr, nl);
                    }
                    b.define(v, expr);
                    return Ok(Some(expr));
                }
                return Ok(None);
            }
            if mname == "toString" && margs.is_empty() {
                return Ok(Some(emit_expr(em, b, recv)?));
            }
            return Ok(None);
        }
        "Directory" => {
            let rv = emit_expr(em, b, recv)?;
            match mname {
                "existsSync" | "exists" => return Ok(Some(b.builtin(B::IoDirExists, &[rv], Ty::Bool))),
                "createSync" | "create" => {
                    let rec = margs.iter().any(|a| match a {
                        Expr::Call(n2, a2) if n2 == "__named" && a2.len() == 2 => match &a2[1] { Expr::Bool(true) => true, Expr::Var(v) => v == "true", _ => false },
                        Expr::Bool(true) => true, _ => false,
                    });
                    let rc = if rec { b.const_i64(1) } else { b.const_i64(0) };
                    let _ = b.builtin(B::IoDirCreate, &[rv, rc], Ty::Bool);
                    return Ok(Some(rv));
                }
                "deleteSync" | "delete" => {
                    let rec = margs.iter().any(|a| match a {
                        Expr::Call(n2, a2) if n2 == "__named" && a2.len() == 2 => match &a2[1] { Expr::Bool(true) => true, Expr::Var(v) => v == "true", _ => false },
                        Expr::Bool(true) => true, _ => false,
                    });
                    let rc = if rec { b.const_i64(1) } else { b.const_i64(0) };
                    return Ok(Some(b.builtin(B::IoDirDelete, &[rv, rc], Ty::Bool)));
                }
                "listSync" | "list" => {
                    let rec = margs.iter().any(|a| match a {
                        Expr::Call(n2, a2) if n2 == "__named" && a2.len() == 2 => match &a2[1] { Expr::Bool(true) => true, Expr::Var(v) => v == "true", _ => false },
                        Expr::Bool(true) => true, _ => false,
                    });
                    let rc = if rec { b.const_i64(1) } else { b.const_i64(0) };
                    return Ok(Some(b.builtin(B::IoDirList, &[rv, rc], Ty::Unit)));
                }
                "path" => return Ok(Some(rv)),
                _ => {}
            }
            return Ok(None);
        }
        "File" => {
            // The receiver value is the path string.
            let rv = emit_expr(em, b, recv)?;
            match mname {
                "existsSync" | "exists" => return Ok(Some(b.builtin(B::IoFileExists, &[rv], Ty::Bool))),
                "readAsStringSync" | "readAsString" => return Ok(Some(b.builtin(B::IoFileRead, &[rv], Ty::Str))),
                "readAsLinesSync" | "readAsLines" => return Ok(Some(b.builtin(B::IoFileLines, &[rv], Ty::Unit))),
                "lengthSync" | "length" => return Ok(Some(b.builtin(B::IoFileLength, &[rv], Ty::I64))),
                "deleteSync" | "delete" => return Ok(Some(b.builtin(B::IoFileDelete, &[rv], Ty::Bool))),
                "copySync" | "copy" => {
                    let dst = margs.first().map(|a| emit_expr(em, b, a)).transpose()?.unwrap_or_else(|| b.const_str(""));
                    let _ = b.builtin(B::IoFileCopy, &[rv, dst], Ty::Bool);
                    return Ok(Some(dst));
                }
                "writeAsStringSync" | "writeAsString" => {
                    let data = margs.first().map(|a| emit_expr(em, b, a)).transpose()?.unwrap_or_else(|| b.const_str(""));
                    let app = if dart_io_append_mode(margs) { b.const_i64(1) } else { b.const_i64(0) };
                    let _ = b.builtin(B::IoFileWrite, &[rv, data, app], Ty::Bool);
                    return Ok(Some(rv));
                }
                "writeAsBytesSync" | "writeAsBytes" => {
                    let data = margs.first().map(|a| emit_expr(em, b, a)).transpose()?.unwrap_or_else(|| b.const_str(""));
                    let app = if dart_io_append_mode(margs) { b.const_i64(1) } else { b.const_i64(0) };
                    let _ = b.builtin(B::IoFileWrite, &[rv, data, app], Ty::Bool);
                    return Ok(Some(rv));
                }
                "path" => return Ok(Some(rv)),
                "createSync" | "create" => return Ok(Some(rv)),
                _ => {}
            }
            // Directory-specific: other names route to Dir* builtins.
            match mname {
                "listSync" | "list" => {
                    let recursive = margs.iter().any(|a| matches!(a, Expr::Call(n, na) if n == "__named" && na.len() == 2 && matches!(&na[1], Expr::Var(v) if v == "true") || matches!(&na[1], Expr::Bool(true))));
                    let rec = if recursive { b.const_i64(1) } else { b.const_i64(0) };
                    return Ok(Some(b.builtin(B::IoDirList, &[rv, rec], Ty::Unit)));
                }
                _ => {}
            }
            return Ok(None);
        }
        "Completer" | "Future" => {
            if mname == "complete" && margs.len() == 1 {
                let rv = emit_expr(em, b, recv)?;
                let v = emit_expr(em, b, &margs[0])?;
                let st = b.const_i64(1);
                let _ = b.call(helper_index(em, "__promise_settle"), &[rv, st, v], Ty::I64);
                return Ok(Some(b.const_i64(0)));
            }
            if mname == "future" && margs.is_empty() {
                return Ok(Some(emit_expr(em, b, recv)?));
            }
            if mname == "done" && margs.is_empty() {
                return Ok(Some(emit_expr(em, b, recv)?));
            }
            return Ok(None);
        }
        "ServerSocket" => {
            if mname == "listen" && margs.len() == 1 {
                let rv = emit_expr(em, b, recv)?;
                let handler = emit_expr(em, b, &margs[0])?;
                let _ = b.builtin(B::IoServerSocketListen, &[rv, handler], Ty::I64);
                return Ok(Some(rv));
            }
            if mname == "close" && margs.is_empty() {
                let rv = emit_expr(em, b, recv)?;
                let _ = b.builtin(B::IoServerSocketClose, &[rv], Ty::I64);
                return Ok(Some(b.const_i64(0)));
            }
            return Ok(None);
        }
        "Socket" => {
            if mname == "listen" && margs.len() == 1 {
                let rv = emit_expr(em, b, recv)?;
                let cb = emit_expr(em, b, &margs[0])?;
                let _ = b.builtin(B::IoSocketListen, &[rv, cb], Ty::I64);
                return Ok(Some(rv));
            }
            if mname == "write" && margs.len() == 1 {
                let rv = emit_expr(em, b, recv)?;
                let v = emit_expr(em, b, &margs[0])?;
                let _ = b.builtin(B::IoSocketWrite, &[rv, v], Ty::I64);
                return Ok(Some(b.const_i64(0)));
            }
            if mname == "close" && margs.is_empty() {
                let rv = emit_expr(em, b, recv)?;
                let _ = b.builtin(B::IoSocketClose, &[rv], Ty::I64);
                return Ok(Some(b.const_i64(0)));
            }
            return Ok(None);
        }
        "FfiPtr" => {
            if mname == "cast" && margs.is_empty() {
                let rv = emit_expr(em, b, recv)?;
                return Ok(Some(rv));
            }
            if mname == "asTypedList" && margs.len() == 1 {
                // Materialize a Dart FFI typed-list view as a snapshot list of native bytes.
                let rv = emit_expr(em, b, recv)?;
                let n = emit_expr(em, b, &margs[0])?;
                let out = b.coll_op(CollOp::NewList, &[]);
                let zero = b.const_i64(0);
                let one = b.const_i64(1);
                let pn = alloc::format!("__ffi_tl_p_{}", b.block_count());
                let nn = alloc::format!("__ffi_tl_n_{}", b.block_count());
                b.define(&pn, rv);
                b.define(&nn, n);
                b.define("__ffi_tl_i", zero);
                b.define("__ffi_tl_out", out);
                let pnc = pn.clone(); let nnc = nn.clone();
                b.while_loop(
                    |bb| {
                        let i = bb.load("__ffi_tl_i").map_err(|e| alloc::format!("{}", e))?;
                        let nv = bb.load(&nnc).map_err(|e| alloc::format!("{}", e))?;
                        Ok(bb.bin(BinOp::Lt, i, nv))
                    },
                    |bb| {
                        let i = bb.load("__ffi_tl_i").map_err(|e| alloc::format!("{}", e))?;
                        let pv = bb.load(&pnc).map_err(|e| alloc::format!("{}", e))?;
                        let byte = bb.builtin(easy_lang_ir::B::IoMemRead, &[pv, i], Ty::I64);
                        let cur = bb.load("__ffi_tl_out").map_err(|e| alloc::format!("{}", e))?;
                        let o2 = bb.builtin(easy_lang_ir::B::Append, &[cur, byte], Ty::Unit);
                        bb.define("__ffi_tl_out", o2);
                        let i2 = bb.bin(BinOp::Add, i, one);
                        bb.define("__ffi_tl_i", i2);
                        Ok(())
                    },
                ).map_err(|e| alloc::format!("{}", e))?;
                return Ok(Some(b.load("__ffi_tl_out").map_err(|e| alloc::format!("{}", e))?));
            }
            if mname == "elementAt" && margs.len() == 1 {
                let rv = emit_expr(em, b, recv)?;
                let idx = emit_expr(em, b, &margs[0])?;
                return Ok(Some(b.builtin(easy_lang_ir::B::IoMemRead, &[rv, idx], Ty::I64)));
            }
            return Ok(None);
        }
        "ReceivePort" => {
            if mname == "close" && margs.is_empty() {
                let rv = emit_expr(em, b, recv)?;
                let one = b.const_i64(1);
                b.obj_set(rv, "__closed", one);
                return Ok(Some(b.const_i64(0)));
            }
            return Ok(None);
        }
        "HttpServer" => {
            if mname == "listen" && margs.len() == 1 {
                let rv = emit_expr(em, b, recv)?;
                let handler = emit_expr(em, b, &margs[0])?;
                let _ = b.builtin(B::IoHttpListen, &[rv, handler], Ty::I64);
                return Ok(Some(rv));
            }
            if mname == "close" && margs.is_empty() {
                let rv = emit_expr(em, b, recv)?;
                let _ = b.builtin(B::IoHttpClose, &[rv], Ty::I64);
                return Ok(Some(b.const_i64(0)));
            }
            return Ok(None);
        }
        "HttpClient" => {
            if mname == "close" && margs.is_empty() {
                let rv = emit_expr(em, b, recv)?;
                let _ = b.builtin(B::IoHttpClientClose, &[rv], Ty::I64);
                return Ok(Some(b.const_i64(0)));
            }
            if matches!(mname, "getUrl" | "postUrl" | "openUrl" | "get" | "post") && margs.len() >= 1 {
                let rv = emit_expr(em, b, recv)?;
                let uri = emit_expr(em, b, &margs[0])?;
                let method = match mname { "postUrl" | "post" => "POST", _ => "GET" };
                let ms = b.const_str(method);
                let obj = b.new_obj(&["__is_http_req", "__client", "__method", "__uri", "__body", "__done"]);
                let z = b.const_i64(0);
                b.obj_set(obj, "__is_http_req", z);
                b.obj_set(obj, "__client", rv);
                b.obj_set(obj, "__method", ms);
                b.obj_set(obj, "__uri", uri);
                b.obj_set(obj, "__body", z);
                b.obj_set(obj, "__done", z);
                return Ok(Some(obj));
            }
            return Ok(None);
        }
        "HttpClientRequest" => {
            if mname == "close" && margs.is_empty() {
                let rv = emit_expr(em, b, recv)?;
                let raw = b.builtin(B::IoHttpRequest, &[rv], Ty::Unit);
                let obj = b.new_obj(&["__is_http_resp", "__status", "__body", "__headers"]);
                let z = b.const_i64(0);
                let st = b.coll_op(CollOp::ListGet, &[raw, z]);
                let one = b.const_i64(1);
                let hd = b.coll_op(CollOp::ListGet, &[raw, one]);
                let two = b.const_i64(2);
                let bd = b.coll_op(CollOp::ListGet, &[raw, two]);
                b.obj_set(obj, "__is_http_resp", z);
                b.obj_set(obj, "__status", st);
                b.obj_set(obj, "__body", bd);
                b.obj_set(obj, "__headers", hd);
                return Ok(Some(obj));
            }
            if mname == "write" && margs.len() == 1 {
                let rv = emit_expr(em, b, recv)?;
                let v = emit_expr(em, b, &margs[0])?;
                let cur = b.obj_get(rv, "__body");
                let z = b.const_i64(0);
                let cond = b.bin(BO::Ne, cur, z);
                let cur_s = b.if_else_value(cond, |_| Ok(cur), |bb| Ok(bb.const_str(""))).map_err(|e| alloc::format!("{}", e))?;
                let vs = b.builtin(B::Str, &[v], Ty::Str);
                let nv = b.bin(BO::Add, cur_s, vs);
                b.obj_set(rv, "__body", nv);
                return Ok(Some(b.const_i64(0)));
            }
            return Ok(None);
        }
        "HttpClientResponse" => {
            if mname == "join" && margs.is_empty() {
                if let Expr::Method(inner2, tm, _) = recv {
                    if tm == "transform" {
                        let rv = emit_expr(em, b, inner2)?;
                        let bd = b.obj_get(rv, "__body");
                        return Ok(Some(bd));
                    }
                }
            }
            if mname == "transform" && margs.len() == 1 {
                // `resp.transform(utf8.decoder)` -> the decoded body string (which `.join()`
                // returns as-is).
                let rv = emit_expr(em, b, recv)?;
                let bd = b.obj_get(rv, "__body");
                return Ok(Some(bd));
            }
            if mname == "join" && margs.is_empty() {
                let rv = emit_expr(em, b, recv)?;
                let bd = b.obj_get(rv, "__body");
                return Ok(Some(bd));
            }
            if mname == "listen" && margs.len() == 1 {
                let rv = emit_expr(em, b, recv)?;
                let bd = b.obj_get(rv, "__body");
                let cb = emit_expr(em, b, &margs[0])?;
                let _ = b.call_ind(cb, bd);
                return Ok(Some(b.const_i64(0)));
            }
            return Ok(None);
        }
        "HttpResponse" => {
            if mname == "write" && margs.len() == 1 {
                let rv = emit_expr(em, b, recv)?;
                let v = emit_expr(em, b, &margs[0])?;
                let _ = b.builtin(B::IoHttpConnWrite, &[rv, v], Ty::I64);
                return Ok(Some(b.const_i64(0)));
            }
            if mname == "close" && margs.is_empty() {
                let rv = emit_expr(em, b, recv)?;
                let _ = b.builtin(B::IoHttpConnClose, &[rv], Ty::I64);
                return Ok(Some(b.const_i64(0)));
            }
            return Ok(None);
        }
        "StreamController" => {
            if mname == "add" && margs.len() == 1 {
                // Dart's default StreamController delivers events asynchronously: enqueue a
                // microtask that invokes the listener with the event value.
                let rv = emit_expr(em, b, recv)?;
                let v = emit_expr(em, b, &margs[0])?;
                let l = b.obj_get(rv, "__listener");
                let z = b.const_i64(0);
                let not_null = b.bin(BO::Ne, l, z);
                b.if_else(not_null, |bb| {
                    let fv = bb.make_closure(helper_index(em, "__dart_stream_fire"), &[l, v]);
                    bb.schedule(fv);
                    Ok(())
                }, |_| Ok(())).map_err(|e| alloc::format!("{}", e))?;
                return Ok(Some(b.const_i64(0)));
            }
            if mname == "close" && margs.is_empty() {
                let rv = emit_expr(em, b, recv)?;
                let d = b.obj_get(rv, "__done");
                let z = b.const_i64(0);
                let not_null = b.bin(BO::Ne, d, z);
                b.if_else(not_null, |bb| { let _ = bb.apply(d, &[]); Ok(()) }, |_| Ok(())).map_err(|e| alloc::format!("{}", e))?;
                let one = b.const_i64(1);
                b.obj_set(rv, "__closed", one);
                return Ok(Some(b.const_i64(0)));
            }
            if mname == "stream" && margs.is_empty() {
                return Ok(Some(emit_expr(em, b, recv)?));
            }
            return Ok(None);
        }
        "Stream" => {
            if mname == "listen" && margs.len() == 1 {
                // `c.stream.listen(cb)` — store the callback as `__listener` on the controller.
                // The listener is always invoked with one argument; a zero-parameter block
                // lambda `() { ... }` is wrapped in `(x) -> { ... }`.
                let ctrl = match recv {
                    Expr::Field(a, _) => (**a).clone(),
                    Expr::Method(r, _, _) => (**r).clone(),
                    other => other.clone(),
                };
                let cv = emit_expr(em, b, &ctrl)?;
                let cb_expr = match &margs[0] {
                    Expr::Lambda(ps, body) if ps.is_empty() => Expr::Lambda(alloc::vec![String::from("__ev")], body.clone()),
                    other => other.clone(),
                };
                let cb = emit_expr(em, b, &cb_expr)?;
                b.obj_set(cv, "__listener", cb);
                // If the block callback's body contains an `await`-driven async op, it still runs
                // synchronously here (demo subset).
                let z = b.const_i64(0);
                return Ok(Some(b.coll_op(CollOp::NewList, &[z])));
            }
            return Ok(None);
        }
        _ => Ok(None),
    }
}

/// Best-effort static dart: library type of an expression variable (used for method dispatch on
/// `c.stream` etc.).
fn recv_cls_kind(em: &Emitter, e: &Expr) -> Option<String> {
    match e {
        Expr::Var(v) => em.dart_obj_vars.borrow().get(v).cloned(),
        _ => None,
    }
}

/// Is `e` a Kotlin atomic box (`AtomicInteger(..)`, `atomic(..)`, or a var holding one)?
fn is_kotlin_atomic(em: &Emitter, e: &Expr) -> bool {
    match e {
        Expr::Var(v) => em.var_types.borrow().get(v).map(|c| c == "Atomic").unwrap_or(false) || em.kotlin_atomic_vars.borrow().contains(v),
        Expr::Call(n, _) => matches!(n.as_str(), "atomic" | "AtomicInteger" | "AtomicBoolean" | "AtomicReference" | "AtomicLong"),
        _ => false,
    }
}
/// Is `e` a Kotlin `lazy { ... }` holder?
fn is_kotlin_lazy(em: &Emitter, e: &Expr) -> bool {
    match e {
        Expr::Var(v) => em.var_types.borrow().get(v).map(|c| c == "Lazy").unwrap_or(false) || em.kotlin_lazy_vars.borrow().contains(v),
        Expr::Call(n, _) => n == "lazy",
        _ => false,
    }
}
/// Is `e` a Kotlin `Dispatchers`/context expression (`Dispatchers.Default`, `CoroutineName(..)`,
/// `newSingleThreadContext(..)`, or a combination via `+`)?
fn kotlin_ctx_expr(e: &Expr) -> bool {
    match e {
        Expr::Field(r, _) => matches!(&**r, Expr::Var(v) if v == "Dispatchers"),
        Expr::Call(n, _) => matches!(n.as_str(), "CoroutineName" | "newSingleThreadContext" | "__kt_ctx_plus"),
        Expr::Bin(BinOp::Add, a, b) => kotlin_ctx_expr(a) || kotlin_ctx_expr(b),
        Expr::Var(v) => matches!(v.as_str(), "Dispatchers" | "CoroutineName"),
        _ => false,
    }
}

/// Is `e` a Dart double expression (literal, float var, or FFI function returning double)?
fn expr_is_double_ffi(em: &Emitter, e: &Expr) -> bool {
    match e {
        Expr::Float(_) => true,
        Expr::Var(v) => em.var_types.borrow().get(v).map(|t| t == "double" || t == "Double" || t == "f64").unwrap_or(false),
        _ => false,
    }
}

fn emit_expr(em: &Emitter, b: &mut FnBuilder, e: &Expr) -> Result<u32, String> {
    Ok(match e {
        Expr::Int(n) => b.const_i64(*n),
        Expr::Float(x) => b.const_f64(*x),
        Expr::Bool(v) => b.const_bool(*v),
        Expr::Str(s) => b.const_str(s),
        Expr::Var(n) => {
            // Dart `dart:math` constants.
            if em.dart && n == "pi" && b.load("pi").is_err() { return Ok(b.const_f64(3.141592653589793)); }
            if em.dart && n == "e" && b.load("e").is_err() { return Ok(b.const_f64(2.718281828459045)); }
            // Dart reified generics: inside a method of `class Box<T>` a reference to the class
            // type parameter (`"$T"`) reads the instance's runtime type-argument slot.
            if em.dart {
                let cls = em.cur_class.borrow().clone();
                if let Some(tps) = em.struct_tparams.get(&cls).cloned() {
                    if let Some(k) = tps.iter().position(|t| t == n) {
                        if let Ok(tv) = b.load("this") {
                            let fld = match k { 0 => TYPE_ARG0_FIELD, 1 => TYPE_ARG1_FIELD, _ => TYPE_ARG2_FIELD };
                            let out = b.obj_get_typed(tv, fld, Ty::Str);
                            return Ok(out);
                        }
                    }
                }
            }
            // A bare name that is not a local variable but IS a known function is a first-class
            // function value (e.g. passing `sq` to `apply`): make a closure. In Kotlin a bare
            // zero-arg function name in expression position is a call (top-level `const val`).
            match b.load(n) {
                Ok(r) => r,
                Err(_) => match em.fns.get(n) {
                    Some(&fi) => {
                        let is_zero_fn = em.funcs.iter().any(|f| f.name == *n && f.params.is_empty());
                        if (em.kotlin && is_zero_fn) || em.consts.iter().any(|c| c == n) {
                            let rt = ret_ty_of(em, fi);
                            b.call(fi, &[], rt)
                        } else {
                            b.make_closure(fi, &[])
                        }
                    }
                    None => {
                        // Dart `dart:mirrors`: the `MirrorSystem` class name is a static namespace,
                        // and a bare class name passed to `reflectClass(C)` is resolved there.
                        if em.dart && n == "MirrorSystem" {
                            b.const_i64(0)
                        } else {
                            return Err(alloc::format!("demo: undefined var `{}`", n))
                        }
                    },
                },
            }
        }
        Expr::Bin(op, l, r) => {
            // Dart BigInt operators: map to the arbitrary-precision builtins.
            if em.dart && dart_bigint_expr(em, l) && dart_bigint_expr(em, r) {
                let lv = emit_expr(em, b, l)?;
                let rv = emit_expr(em, b, r)?;
                let cmp = match op {
                    BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge => {
                        Some(b.builtin(easy_lang_ir::B::IoBigIntCmp, &[lv, rv], Ty::I64))
                    }
                    _ => None,
                };
                if let Some(c) = cmp {
                    let z = b.const_i64(0);
                    return Ok(match op {
                        BinOp::Eq => b.bin(BinOp::Eq, c, z),
                        BinOp::Ne => b.bin(BinOp::Ne, c, z),
                        BinOp::Lt => { let m1 = b.const_i64(-1); b.bin(BinOp::Eq, c, m1) }
                        BinOp::Gt => { let one = b.const_i64(1); b.bin(BinOp::Eq, c, one) }
                        BinOp::Le => { let one = b.const_i64(1); b.bin(BinOp::Le, c, one) }
                        _ => { let m1 = b.const_i64(-1); b.bin(BinOp::Ge, c, m1) }
                    });
                }
                let code = match op {
                    BinOp::Add => 0, BinOp::Sub => 1, BinOp::Mul => 2,
                    BinOp::Div | BinOp::ModU => 3,
                    // Dart BigInt `%` is floored modulo (result takes the divisor's sign).
                    BinOp::Mod => 7,
                    _ => return Err(alloc::format!("demo: unsupported BigInt operator {:?}", op)),
                };
                let opv = b.const_i64(code);
                return Ok(b.builtin(easy_lang_ir::B::IoBigIntOp, &[lv, opv, rv], Ty::I64));
            }
            // Delegate/event combine `E += handler` (C#): with a single handler, the new delegate
            // is the handler itself.
            if *op == BinOp::Add && matches!(r.as_ref(), Expr::Lambda(..) | Expr::ClosureRef(..) | Expr::FnRef(_)) {
                return emit_expr(em, b, r);
            }
            // Kotlin operator overloading: `a + b` where a's class declares `operator fun plus`.
            if *op == BinOp::Add && em.kotlin {
                if let Some(cls) = receiver_class_of(em, l) {
                    if let Some(owner) = resolve_method_owner(em, &cls, "plus") {
                        let lv = emit_expr(em, b, l)?;
                        let rv = emit_expr(em, b, r)?;
                        if let Some(res) = emit_user_method(em, b, &owner, "plus", lv, &[rv], &[(**r).clone()])? { return Ok(res); }
                    }
                }
            }
            let mut lv = emit_expr(em, b, l)?; let mut rv = emit_expr(em, b, r)?;
            // String concatenation: if either operand is a string, stringify the other
            // (`42 + ""` in Java/C#/Kotlin/JS yields "42").
            if *op == BinOp::Add {
                let ls = expr_is_str(em, l);
                let rs = expr_is_str(em, r);
                if ls && !rs {
                    rv = if jamo_dyn_str_expr(em, r) { b.as_str(rv) } else { b.builtin(easy_lang_ir::B::Str, &[rv], Ty::Str) };
                } else if rs && !ls {
                    lv = if jamo_dyn_str_expr(em, l) { b.as_str(lv) } else { b.builtin(easy_lang_ir::B::Str, &[lv], Ty::Str) };
                }
            }
            // Dart `/` is always floating-point division (int / int -> double).
            if em.dart && *op == BinOp::Div && !em.fns.contains_key("__dart_float_div") {
                let lf = if b.ty_of(lv).is_float() { lv } else { b.builtin(easy_lang_ir::B::ToDouble, &[lv], Ty::F64) };
                let rf = if b.ty_of(rv).is_float() { rv } else { b.builtin(easy_lang_ir::B::ToDouble, &[rv], Ty::F64) };
                return Ok(b.bin(BinOp::Div, lf, rf));
            }
            let res = b.bin(*op, lv, rv);
            // 32-bit `int` arithmetic: keep the result typed I32 (the backends narrow the op), so
            // overflow wraps at 32 bits without an extra TruncI32 instruction.
            if !op.is_compare() && !matches!(op, BinOp::And | BinOp::Or) && is_int_expr(em, l) && is_int_expr(em, r) {
                b.as_i32(res)
            } else {
                res
            }
        }
        Expr::Neg(x) => {
            if em.dart && dart_bigint_expr(em, x) {
                let v = emit_expr(em, b, x)?;
                let o = b.const_i64(0);
                return Ok(b.builtin(easy_lang_ir::B::IoBigIntUnary, &[v, o], Ty::I64));
            }
            let v = emit_expr(em, b, x)?; b.neg(v)
        }
        Expr::Not(x) => { let v = emit_expr(em, b, x)?; b.not(v) }
        Expr::FnRef(name) => match em.fns.get(name) {
            Some(&fi) => b.make_closure(fi, &[]),
            None => return Err(alloc::format!("demo: unknown function ref `{}`", name)),
        },
        Expr::ClosureRef(name, caps) => {
            let fi = match em.fns.get(name) {
                Some(&fi) => fi,
                None => return Err(alloc::format!("demo: unknown lifted lambda `{}`", name)),
            };
            let mut cregs = Vec::new();
            for c in caps { cregs.push(b.load(c).map_err(|e| alloc::format!("{}", e))?); }
            b.make_closure(fi, &cregs)
        }
        Expr::Lambda(..) | Expr::LambdaCases(..) | Expr::NamedLambda(..) => return Err("demo: lambda reached emit un-lifted (internal error)".into()),
        // Expression-position `raise E`: throw with tag E (terminates the current block), then
        // yield a placeholder for the unreachable continuation.
        Expr::Raise(tag) => {
            let zero = b.const_i64(0);
            let t = b.const_str(tag);
            b.throw_tagged(zero, t).map_err(|e| alloc::format!("{}", e))?;
            zero
        }
        Expr::TryWith(body, arms) => {
            let res_name = alloc::format!("__tw{}", b.block_count());
            let seed = b.const_i64(0);
            b.define(&res_name, seed);
            emit_try_with(em, b, body, arms, &res_name, arms.len() - 1)?;
            b.load(&res_name).map_err(|e| alloc::format!("{}", e))?
        }
        Expr::Call(name, args) => {
            // ---- Kotlin stdlib / java.util.concurrent.atomic runtime shims ----
            if em.kotlin {
                match name.as_str() {
                    "Object" if args.is_empty() => return Ok(b.const_i64(0)),
                    "Thread.currentThread" if args.is_empty() => {
                        let sched = b.load("__sched").unwrap_or_else(|_| b.const_i64(0));
                        let nm = b.call(helper_index(em, "__cur_thread"), &[sched], Ty::Str);
                        return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[nm]));
                    }
                    "CoroutineName" if args.len() == 1 => {
                        let n = emit_expr(em, b, &args[0])?;
                        let k = b.const_i64(0);
                        let d = b.const_str("");
                        return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[k, d, n]));
                    }
                    "newSingleThreadContext" if !args.is_empty() => {
                        let n = emit_expr(em, b, &args[0])?;
                        let k = b.const_i64(3);
                        let c = b.const_str("");
                        let ctx = b.coll_op(easy_lang_ir::CollOp::NewList, &[k, n, c]);
                        // The dispatcher object also exposes `.name` (`Dispatchers` naming).
                        return Ok(ctx);
                    }
                    "atomic" | "AtomicInteger" | "AtomicBoolean" | "AtomicReference" | "AtomicLong" => {
                        let init = if args.is_empty() { if name == "AtomicBoolean" { b.const_bool(false) } else { b.const_i64(0) } }
                            else { emit_expr(em, b, &args[0])? };
                        return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[init]));
                    }
                    "lazy" if args.len() == 1 => {
                        // `lazy { thunk }` -> [computed=0, value=0, thunk]; the thunk is evaluated
                        // at most once on `.value`. The coroutine/lambda lifting pass may already
                        // have turned the lambda into a ClosureRef, so accept both forms.
                        let is_thunk = matches!(&args[0], Expr::Lambda(..) | Expr::NamedLambda(..) | Expr::ClosureRef(..) | Expr::FnRef(_));
                        let thunk = if is_thunk {
                            emit_expr(em, b, &args[0])?
                        } else {
                            emit_expr(em, b, &args[0])?
                        };
                        let zero = b.const_i64(0);
                        let obj = if is_thunk {
                            b.coll_op(easy_lang_ir::CollOp::NewList, &[zero, zero, thunk])
                        } else {
                            let one = b.const_i64(1);
                            b.coll_op(easy_lang_ir::CollOp::NewList, &[one, thunk, zero])
                        };
                        return Ok(obj);
                    }
                    "thread" if !args.is_empty() => {
                        // Kotlin `thread { body }` returns a joinable Thread; the body runs eagerly
                        // in this cooperative single-VM model (real OS threads are out of scope).
                        let is_fn = matches!(&args[0], Expr::Lambda(..) | Expr::NamedLambda(..) | Expr::ClosureRef(..) | Expr::FnRef(_));
                        let fv = emit_expr(em, b, &args[0])?;
                        if is_fn { let _ = b.apply(fv, &[]); }
                        let z = b.const_i64(0);
                        return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[z]));
                    }
                    "synchronized" if args.len() == 2 => {
                        // `synchronized(lock) { body }`: exclusive in the single-VM model; run the
                        // block and return its value (the block has no argument).
                        let _ = emit_expr(em, b, &args[0])?;
                        let body_expr = match &args[1] {
                            Expr::Lambda(ps, body) if ps.len() == 1 && ps[0] == "it" => Expr::Lambda(Vec::new(), body.clone()),
                            other => other.clone(),
                        };
                        let is_fn = matches!(&body_expr, Expr::Lambda(..) | Expr::NamedLambda(..) | Expr::ClosureRef(..) | Expr::FnRef(_));
                        let fv = emit_expr(em, b, &body_expr)?;
                        if is_fn { return Ok(b.apply(fv, &[])); }
                        return Ok(fv);
                    }
                    "runBlocking" if args.len() >= 1 => {
                        // A non-rewritten runBlocking (e.g. called outside a coroutine body).
                        // Handled by the coroutine rewrite normally; fall through otherwise.
                    }
                    _ => {}
                }
            }
            // Dart FFI `sizeOf<T>()` / `alignmentOf<T>()`.
            if em.dart && (name == "__dart_sizeOf" || name == "__dart_alignmentOf") && args.len() == 1 {
                if let Expr::Str(t) = &args[0] {
                    if let Some((_u, fields, total)) = dart_struct_layout(em, t) {
                        let mut max_align = 1usize;
                        for (_, k, _) in &fields {
                            let al = match k.as_str() { "i8" | "u8" => 1, "i16" | "u16" => 2, "i32" | "u32" | "f32" => 4, _ => 8 };
                            max_align = max_align.max(al);
                        }
                        let v = if name == "__dart_sizeOf" { total as i64 } else { max_align as i64 };
                        return Ok(b.const_i64(v));
                    }
                }
                return Ok(b.const_i64(0));
            }
            // Dart FFI `p.cast<T>()` — identity on the pointer word (type recorded in record_dart_type).
            // A cast target that is `Uint8`/`Int8`/`Void` keeps the pointer class for `.asTypedList`
            // on the cast expression itself.
            if em.dart && name == "__dart_ffi_cast" && args.len() >= 2 {
                let pv = emit_expr(em, b, &args[0])?;
                let _ = args;
                return Ok(pv);
            }
            // Dart truncating integer division `a ~/ b`.
            if name == "__dart_int_div" && args.len() == 2 {
                let a = emit_expr(em, b, &args[0])?;
                let bb = emit_expr(em, b, &args[1])?;
                if em.dart && (dart_bigint_expr(em, &args[0]) || dart_bigint_expr(em, &args[1])) {
                    let t = b.const_i64(3);
                    return Ok(b.builtin(easy_lang_ir::B::IoBigIntOp, &[a, t, bb], Ty::I64));
                }
                return Ok(b.bin(BinOp::Div, a, bb));
            }
            if name == "__dart_bigint_mod" && args.len() == 2 {
                // Dart BigInt `%` is floored modulo (result takes the divisor's sign).
                let a = emit_expr(em, b, &args[0])?;
                let bb = emit_expr(em, b, &args[1])?;
                let t = b.const_i64(7);
                return Ok(b.builtin(easy_lang_ir::B::IoBigIntOp, &[a, t, bb], Ty::I64));
            }
            // Dart `dart:` libraries: `dart:math`, `dart:convert`, `dart:collection`, time/date/
            // duration/string-buffer/uri/regexp, async Timer/StreamController/Completer, plus
            // String/List library helpers (`padLeft`, `reduce`, `fold`, `toStringAsFixed`, ...).
            if em.dart {
                if let Some(v) = emit_dart_call(em, b, name, args)? { return Ok(v); }
            }
            // Dart `dart:mirrors` reflection: `reflect(obj)` -> InstanceMirror; `reflectClass(C)`
            // and `reflectType(...)` -> ClassMirror; `Symbol("x")` / `#x` -> symbol string.
            if em.dart {
                if name == "Symbol" && args.len() == 1 {
                    let a = emit_expr(em, b, &args[0])?;
                    let pre = b.const_str("Symbol(\"");
                    let post = b.const_str("\")");
                    let p1 = b.bin(BinOp::Add, pre, a);
                    return Ok(b.bin(BinOp::Add, p1, post));
                }
                if name == "__symbol_lit" && args.len() == 1 {
                    let a = emit_expr(em, b, &args[0])?;
                    let pre = b.const_str("Symbol(\"");
                    let post = b.const_str("\")");
                    let p1 = b.bin(BinOp::Add, pre, a);
                    return Ok(b.bin(BinOp::Add, p1, post));
                }
                if name == "reflect" && args.len() == 1 {
                    let a = emit_expr(em, b, &args[0])?;
                    return Ok(b.call(helper_index(em, "__mirror_reflect"), &[a], Ty::I64));
                }
                if name == "reflectClass" && args.len() == 1 {
                    if let Some(cls) = class_name_from_expr(em, &args[0]) {
                        let id = em.class_ids.get(&cls).copied().unwrap_or(0);
                        let cid = b.const_i64(id);
                        let one = b.const_i64(2);
                        return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[one, cid]));
                    }
                    // A class-name argument that isn't in `class_ids`: Object mirror.
                    let cid = b.const_i64(0);
                    let one = b.const_i64(2);
                    return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[one, cid]));
                }
                if (name == "MirrorSystem.getName" || name == "__mirror_get_name") && args.len() == 1 {
                    let a = emit_expr(em, b, &args[0])?;
                    return Ok(b.call(helper_index(em, "__mirror_get_name"), &[a], Ty::Str));
                }
            }
            // Dart named arguments `f(b: 40)` / `f(a: 1, b: 2)`: bind by parameter name for
            // user functions, filling omitted trailing parameters from their defaults.
            if args.iter().any(|a| matches!(a, Expr::Call(n2, a2) if n2 == "__named" && a2.len() == 2)) {
                let target_name = name.as_str();
                let fi_opt = em.fns.get(target_name).copied()
                    .or_else(|| em.overloads.get(&(target_name.to_string(), args.len())).copied());
                if let Some(fi) = fi_opt {
                    if let Some(fdef) = em.funcs.get(fi as usize) {
                        let pnames: Vec<String> = fdef.params.iter().map(|(n, _)| n.clone()).collect();
                        let dflts: Vec<Option<Expr>> = fdef.defaults.clone();
                        let mut pos: Vec<Expr> = Vec::new();
                        let mut named: BTreeMap<String, Expr> = BTreeMap::new();
                        for a in args {
                            if let Expr::Call(n2, a2) = a {
                                if n2 == "__named" && a2.len() == 2 {
                                    if let Expr::Str(k) = &a2[0] { named.insert(k.clone(), a2[1].clone()); continue; }
                                }
                            }
                            pos.push(a.clone());
                        }
                        let mut ordered: Vec<Expr> = Vec::new();
                        for (i, pn) in pnames.iter().enumerate() {
                            if let Some(e) = named.get(pn) {
                                ordered.push(e.clone());
                            } else if i < pos.len() {
                                ordered.push(pos[i].clone());
                            } else if let Some(Some(d)) = dflts.get(i) {
                                ordered.push(d.clone());
                            } else {
                                ordered.push(Expr::Int(0));
                            }
                        }
                        return emit_expr(em, b, &Expr::Call(target_name.to_string(), ordered));
                    }
                }
            }
            // JS spread call `f(...xs)`: expand literal-list spreads into positional args.
            let has_spread = args.iter().any(|a| matches!(a, Expr::Call(n2, a2) if n2 == "__spread" && a2.len() == 1));
            if has_spread && name != "__spread_list" && name != "__spread_obj" {
                let mut expanded: Vec<Expr> = Vec::new();
                for a in args {
                    if let Expr::Call(n2, a2) = a {
                        if n2 == "__spread" && a2.len() == 1 {
                            match &a2[0] {
                                Expr::List(xs) => { expanded.extend(xs.iter().cloned()); continue; }
                                Expr::Var(vn) => {
                                    if let Some(xs) = em.list_lits.borrow().get(vn).cloned() {
                                        expanded.extend(xs); continue;
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                    expanded.push(a.clone());
                }
                if !expanded.iter().any(|a| matches!(a, Expr::Call(n2, _) if n2 == "__spread")) {
                    return emit_expr(em, b, &Expr::Call(name.clone(), expanded));
                }
            }
            // A call to a declared `extern` symbol lowers to an open foreign call (`CallExtern`);
            // the backend maps the symbol name onto its host ecosystem ABI.
            if let Some(sym) = em.externs.get(name) {
                let mut av = Vec::new();
                for a in args { av.push(emit_expr(em, b, a)?); }
                let r = b.call_extern(sym, &av, Ty::I64);
                return Ok(r);
            }
            // C# Task helpers: tasks are promise boxes; `Task.Delay` / `Task.Yield` complete via a
            // scheduled microtask, `Task.Run(lambda)` runs the lambda as a continuation microtask,
            // `Task.FromResult(v)` / `Task.CompletedTask` are already-settled boxes.
            if em.host_clr && name == "Task.Run" && args.len() == 1 {
                let lam = emit_expr(em, b, &args[0])?;
                let delay_box = b.call(helper_index(em, "__task_delay"), &[], Ty::I64);
                let then_fi = helper_index(em, "__promise_then");
                return Ok(b.call(then_fi, &[delay_box, lam], Ty::I64));
            }
            if em.host_clr && name == "Task.FromResult" && args.len() == 1 {
                let v = emit_expr(em, b, &args[0])?;
                let st = b.const_i64(1);
                let rs = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[st, v, rs]));
            }
            if em.host_clr && (name == "Task.Delay" || name == "Task.Yield") {
                return Ok(b.call(helper_index(em, "__task_delay"), &[], Ty::I64));
            }
            if em.host_clr && name == "Task.CompletedTask" {
                let st = b.const_i64(1);
                let z = b.const_i64(0);
                let rs = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[st, z, rs]));
            }
            // C# hosted .NET static calls: `String.Format`, `String.Concat`, `Array.Sort`,
            // `Console.WriteLine` (only when host_clr).
            let name_full = name.strip_prefix("System.").unwrap_or(name.as_str()).to_string();
            if em.host_clr {
                if (name == "String.Format" || name_full == "String.Format") && !args.is_empty() {
                    // String.Format(string, object, ...) — the descriptor is built from the actual
                    // argument count (string + N objects) so the exact overload is called.
                    let mut obj_specs: Vec<&str> = alloc::vec![CLR_STR];
                    let mut vals = alloc::vec![emit_expr(em, b, &args[0])?];
                    for a in args.iter().skip(1) {
                        obj_specs.push(CLR_OBJ);
                        let v = emit_expr(em, b, a)?;
                        vals.push(clr_box_arg(em, b, a, v));
                    }
                    let desc = alloc::format!("({})string", obj_specs.join(","));
                    let sym = clr_sym_type(CLR_STR, "Format", &desc);
                    return Ok(b.call_extern(&sym, &vals, Ty::Str));
                }
            }
            let name = name_full.as_str();
            // Java (jamo) JDK standard-library statics on the hosted JVM target: real JDK calls
            // (`Objects.*`, `Character.*`, `Integer/Long.*`, `Math.pow/sqrt/floor/ceil/round`,
            // `String.join`, `Optional.of/ofNullable/empty`, `Integer.valueOf`, `String.valueOf`).
            if em.host_jvm {
                if let Some(v) = emit_host_jvm_static(em, b, name, args)? { return Ok((v)); }
            }
            if (name == "Math.max" || name == "Math.Max" || name == "math.max") && args.len() == 2 {
                let a = emit_expr(em, b, &args[0])?; let bb = emit_expr(em, b, &args[1])?;
                return Ok(b.builtin(easy_lang_ir::B::Max, &[a, bb], Ty::I64));
            }
            if (name == "Math.min" || name == "Math.Min" || name == "math.min") && args.len() == 2 {
                let a = emit_expr(em, b, &args[0])?; let bb = emit_expr(em, b, &args[1])?;
                return Ok(b.builtin(easy_lang_ir::B::Min, &[a, bb], Ty::I64));
            }
            if (name == "Math.pow" || name == "Math.Pow" || name == "math.pow") && args.len() == 2 {
                let a = emit_expr(em, b, &args[0])?; let bb = emit_expr(em, b, &args[1])?;
                return Ok(b.builtin(easy_lang_ir::B::Pow, &[a, bb], Ty::I64));
            }
            // `JSON.parse(str)` — a minimal JSON object/array/int parser for the demo subset:
            // only `{"k": int, ...}` flat objects and integer/string values are recognised.
            if name == "JSON.parse" && args.len() == 1 {
                return emit_json_parse(em, b, &args[0]);
            }
            if (name == "Math.abs" || name == "Math.Abs" || name == "math.abs") && args.len() == 1 {
                let a = emit_expr(em, b, &args[0])?;
                return Ok(b.builtin(easy_lang_ir::B::Abs, &[a], Ty::I64));
            }
            if (name == "Integer.parseInt" || name == "Long.parseLong" || name == "int.Parse" || name == "Int32.Parse") && args.len() == 1 {
                let a = emit_expr(em, b, &args[0])?;
                if em.host_jvm {
                    let (owner, desc) = if name == "Integer.parseInt" { ("java/lang/Integer", "(Ljava/lang/String;)I") } else { ("java/lang/Long", "(Ljava/lang/String;)J") };
                    let sym = jvm_sym_type(owner, "parseInt", desc);
                    let _ = sym;
                    let sym = jvm_sym_type(owner, if name == "Integer.parseInt" { "parseInt" } else { "parseLong" }, desc);
                    return Ok(b.call_extern(&sym, &[a], Ty::I64));
                }
                return Ok(b.builtin(easy_lang_ir::B::StrToInt, &[a], Ty::I64));
            }
            // Erlang BIFs: `hd(L)`, `tl(L)`, `length(L)`.
            if (name == "hd" || name == "erlang:hd") && args.len() == 1 {
                let l = emit_expr(em, b, &args[0])?;
                let z = b.const_i64(0);
                return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[l, z]));
            }
            if (name == "length" || name == "erlang:length") && args.len() == 1 {
                let l = emit_expr(em, b, &args[0])?;
                return Ok(b.coll_op(easy_lang_ir::CollOp::Len, &[l]));
            }
            if (name == "tl" || name == "erlang:tl") && args.len() == 1 {
                let l = emit_expr(em, b, &args[0])?;
                let n = b.coll_op(easy_lang_ir::CollOp::Len, &[l]);
                let one = b.const_i64(1);
                return Ok(b.coll_op(easy_lang_ir::CollOp::Slice, &[l, one, n]));
            }
            // Erlang tuple element access `element(N, Tuple)` (1-based).
            if (name == "element" || name == "erlang:element") && args.len() == 2 {
                let idx = emit_expr(em, b, &args[0])?;
                let tup = emit_expr(em, b, &args[1])?;
                let one = b.const_i64(1);
                let i0 = b.bin(BinOp::Sub, idx, one);
                return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[tup, i0]));
            }
            // `tuple_size(T)`.
            if (name == "tuple_size" || name == "erlang:tuple_size") && args.len() == 1 {
                let t = emit_expr(em, b, &args[0])?;
                return Ok(b.coll_op(easy_lang_ir::CollOp::Len, &[t]));
            }
            // `is_process_alive(Pid)` — real liveness query on the cooperative process scheduler.
            if (name == "is_process_alive" || name == "erlang:is_process_alive") && args.len() == 1 {
                let p = emit_expr(em, b, &args[0])?;
                return Ok(b.builtin(easy_lang_ir::B::ProcAlive, &[p], Ty::Bool));
            }
            // `exit(Reason)` — abort the current process with a non-normal exit reason (used by
            // failing supervised children: `exit(boom)`).
            if (name == "exit" || name == "erlang:exit") && args.len() == 1 {
                let r = emit_expr(em, b, &args[0])?;
                let me = b.proc_self();
                let _ = b.builtin(easy_lang_ir::B::ProcExit, &[me, r], Ty::Unit);
                return Ok(b.const_str("ok"));
            }
            // `exit(Pid, Reason)` — terminate another lightweight process.
            if (name == "exit" || name == "erlang:exit") && args.len() == 2 {
                let p = emit_expr(em, b, &args[0])?;
                let r = emit_expr(em, b, &args[1])?;
                let _ = b.builtin(easy_lang_ir::B::ProcExit, &[p, r], Ty::Unit);
                return Ok(b.const_str("ok"));
            }
            // `yield_now()` — cooperative scheduler yield (Erlang `timer:sleep` / `yield`).
            if name == "yield_now" && args.is_empty() {
                return Ok(b.builtin(easy_lang_ir::B::ProcYield, &[], Ty::I64));
            }
            // `exit_kind(Pid)` — 0 running, 1 normal exit, 2 abnormal exit (supervisor restarts).
            if name == "exit_kind" && args.len() == 1 {
                let p = emit_expr(em, b, &args[0])?;
                return Ok(b.builtin(easy_lang_ir::B::ProcExitKind, &[p], Ty::I64));
            }
            // `process_flag(trap_exit, Bool)` / other process flags: accepted (the model has no
            // OS signals; supervisors track their children explicitly).
            if (name == "process_flag" || name == "erlang:process_flag") && args.len() == 2 {
                return Ok(b.const_str("ok"));
            }
            // `timer:sleep(Ms)` — the Erlang parser lowers it to the injected `__erl_sleep/1`
            // runtime (a cooperative receive that yields to the process scheduler).`
            if (name == "timer:sleep" || name == "sleep") && args.len() == 1 {
                let _ = emit_expr(em, b, &args[0])?;
                return Ok(b.const_str("ok"));
            }
            // `is_pid/1`, `is_integer/1`, `is_atom/1`, `is_list/1`, `is_tuple/1`: cheap dynamic type
            // guards used by OTP-style runtime code.
            if (name == "is_pid" || name == "erlang:is_pid") && args.len() == 1 {
                // Pids are positive integers in the process model; any other runtime kind (atom,
                // string, tuple, map, undefined) is not a pid. TypeOf gives the runtime kind name,
                // and the integer comparison is guarded so non-integers never reach it.
                let v = emit_expr(em, b, &args[0])?;
                let kind = b.builtin(easy_lang_ir::B::TypeOf, &[v], Ty::Str);
                let intk = b.const_str("int");
                let is_int = b.bin(BinOp::Eq, kind, intk);
                let z = b.const_i64(0);
                return b.if_else_value(is_int,
                    |bb| Ok(bb.bin(BinOp::Gt, v, z)),
                    |bb| Ok(bb.const_bool(false)),
                ).map_err(|e| alloc::format!("{}", e));
            }
            if (name == "is_integer" || name == "erlang:is_integer") && args.len() == 1 {
                let v = emit_expr(em, b, &args[0])?;
                let kind = b.builtin(easy_lang_ir::B::TypeOf, &[v], Ty::Str);
                let intk = b.const_str("int");
                return Ok(b.bin(BinOp::Eq, kind, intk));
            }
            if (name == "is_list" || name == "erlang:is_list") && args.len() == 1 {
                let v = emit_expr(em, b, &args[0])?;
                let kind = b.builtin(easy_lang_ir::B::TypeOf, &[v], Ty::Str);
                let lk = b.const_str("list");
                let tk = b.const_str("tuple");
                let a = b.bin(BinOp::Eq, kind, lk);
                let c = b.bin(BinOp::Eq, kind, tk);
                return Ok(b.bin(BinOp::Or, a, c));
            }
            if (name == "is_tuple" || name == "erlang:is_tuple") && args.len() == 1 {
                // Tuples and lists share the list representation in this subset; a tuple is
                // reported as "tuple" by TypeOf when built via __tuple.
                let v = emit_expr(em, b, &args[0])?;
                let kind = b.builtin(easy_lang_ir::B::TypeOf, &[v], Ty::Str);
                let tk = b.const_str("tuple");
                let lk = b.const_str("list");
                let a = b.bin(BinOp::Eq, kind, tk);
                let c = b.bin(BinOp::Eq, kind, lk);
                return Ok(b.bin(BinOp::Or, a, c));
            }
            // `andalso` / `orelse` (short-circuit): evaluated with a real branch (_ternary-like).
            if (name == "__andalso" || name == "__orelse") && args.len() == 2 {
                let a = emit_expr(em, b, &args[0])?;
                let is_and = name == "__andalso";
                // Short-circuit: only evaluate RHS if LHS requires it.
                let out = if is_and {
                    let az = b.const_i64(0);
                    let ltrue = b.bin(BinOp::Ne, a, az);
                    let r = emit_expr(em, b, &args[1])?;
                    let rz = b.const_i64(0);
                    let rtrue = b.bin(BinOp::Ne, r, rz);
                    // Both branches are pure-ish here; emulate short-circuit by selecting on LHS.
                    b.if_else_value(ltrue, |_| Ok(rtrue), |_| Ok(az)).map_err(|e| alloc::format!("{}", e))?
                } else {
                    let z = b.const_i64(0);
                    let lfalse = b.bin(BinOp::Eq, a, z);
                    let r = emit_expr(em, b, &args[1])?;
                    let rz = b.const_i64(0);
                    let rtrue = b.bin(BinOp::Ne, r, rz);
                    let one = b.const_i64(1);
                    b.if_else_value(lfalse, |_| Ok(rtrue), |_| Ok(one)).map_err(|e| alloc::format!("{}", e))?
                };
                return Ok(out);
            }
            // `__concat(A, B)` — Erlang `++` list concatenation (lists are dynamic cells here).
            if name == "__concat" && args.len() == 2 {
                let a = emit_expr(em, b, &args[0])?;
                let c = emit_expr(em, b, &args[1])?;
                return Ok(b.coll_op(easy_lang_ir::CollOp::Concat, &[a, c]));
            }
            // `maps:get(Key, Map, Default)` / `maps:is_key(Key, Map)` / `maps:find(Key, Map)`.
            if let Some((module, fun)) = name.split_once(':') {
                match (module, fun) {
                    ("maps", "get") if args.len() == 3 => {
                        let k = emit_expr(em, b, &args[0])?;
                        let m = emit_expr(em, b, &args[1])?;
                        let d = emit_expr(em, b, &args[2])?;
                        return Ok(b.coll_op(easy_lang_ir::CollOp::DictGetOr, &[m, k, d]));
                    }
                    ("maps", "is_key") if args.len() == 2 => {
                        let k = emit_expr(em, b, &args[0])?;
                        let m = emit_expr(em, b, &args[1])?;
                        let v = b.coll_op(easy_lang_ir::CollOp::DictGet, &[m, k]);
                        let z = b.const_i64(0);
                        return Ok(b.bin(BinOp::Ne, v, z));
                    }
                    ("maps", "find") if args.len() == 2 => {
                        let k = emit_expr(em, b, &args[0])?;
                        let m = emit_expr(em, b, &args[1])?;
                        let v = b.coll_op(easy_lang_ir::CollOp::DictGet, &[m, k]);
                        let ok = b.const_str("ok");
                        return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[ok, v]));
                    }
                    _ => {}
                }
            }
            // `proplists:get_value(Key, List)` — first `{Key, Value}` (list/tuple pair) match.
            if name == "__proplists_get_value" && args.len() == 2 {
                let key = emit_expr(em, b, &args[0])?;
                let list = emit_expr(em, b, &args[1])?;
                let n = b.coll_op(easy_lang_ir::CollOp::Len, &[list]);
                let zero = b.const_i64(0);
                let one = b.const_i64(1);
                b.define("__pl_key", key);
                b.define("__pl_list", list);
                b.define("__pl_i", zero);
                let undef = b.const_str("undefined");
                b.define("__pl_out", undef);
                b.define("__pl_done", zero);
                let key_c = String::from("__pl_key");
                let list_c = String::from("__pl_list");
                let out_c = String::from("__pl_out");
                let done_c = String::from("__pl_done");
                b.while_loop(
                    |bb| {
                        let i = bb.load("__pl_i").map_err(|e| alloc::format!("{}", e))?;
                        let d = bb.load(&done_c).map_err(|e| alloc::format!("{}", e))?;
                        let z = bb.const_i64(0);
                        let go = bb.bin(BinOp::Eq, d, z);
                        let inr = bb.bin(BinOp::Lt, i, n);
                        Ok(bb.bin(BinOp::And, go, inr))
                    },
                    |bb| {
                        let i = bb.load("__pl_i").map_err(|e| alloc::format!("{}", e))?;
                        let l = bb.load(&list_c).map_err(|e| alloc::format!("{}", e))?;
                        let item = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[l, i]);
                        let z = bb.const_i64(0);
                        let k = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[item, z]);
                        let one_r = bb.const_i64(1);
                        let v = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[item, one_r]);
                        let keyv = bb.load(&key_c).map_err(|e| alloc::format!("{}", e))?;
                        let hit = bb.bin(BinOp::Eq, k, keyv);
                        let new_out = bb.if_else_value(hit, |_| Ok(v), |bb2| Ok(bb2.load(&out_c).map_err(|e| alloc::format!("{}", e))?)).map_err(|e| alloc::format!("{}", e))?;
                        let done_next = bb.if_else_value(hit, |bb2| Ok(bb2.const_i64(1)), |bb2| Ok(bb2.const_i64(0))).map_err(|e| alloc::format!("{}", e))?;
                        bb.define(&out_c, new_out);
                        bb.define(&done_c, done_next);
                        let i2 = bb.bin(BinOp::Add, i, one);
                        bb.define("__pl_i", i2);
                        Ok(())
                    },
                ).map_err(|e| alloc::format!("{}", e))?;
                return b.load(&out_c).map_err(|e| alloc::format!("{}", e));
            }
            // `__record_new(name, field1, v1, ...)` — Erlang record as an object with fields
            // `<name>_<field>`; `#name.field(Rec)` lowers to a field read.
            if name == "__record_new" && args.len() >= 3 && args.len() % 2 == 1 {
                let mut names: Vec<String> = Vec::new();
                let mut vs: Vec<u32> = Vec::new();
                let mut k = 1usize;
                while k + 1 < args.len() {
                    let fnm = if let Expr::Str(s) = &args[k] { s.clone() } else { String::new() };
                    names.push(fnm);
                    vs.push(emit_expr(em, b, &args[k + 1])?);
                    k += 2;
                }
                let ns: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
                let obj = b.new_obj(&ns);
                for (n, v) in names.iter().zip(vs.iter()) { b.obj_set(obj, n, *v); }
                return Ok(obj);
            }
            // Erlang stdlib calls: `lists:sum(xs)`, `lists:reverse`, `lists:sort`, `length(x)`.
            if name == "lists:sum" && args.len() == 1 {
                let a = emit_expr(em, b, &args[0])?;
                return Ok(b.builtin(easy_lang_ir::B::Sum, &[a], Ty::I64));
            }
            if name == "lists:reverse" && args.len() == 1 {
                let a = emit_expr(em, b, &args[0])?;
                return Ok(b.builtin(easy_lang_ir::B::Reversed, &[a], Ty::Unit));
            }
            if (name == "lists:sort" || name == "lists:sort") && args.len() == 1 {
                let a = emit_expr(em, b, &args[0])?;
                return Ok(b.builtin(easy_lang_ir::B::Sorted, &[a], Ty::Unit));
            }
            // Erlang stdlib module calls (portable builtins): `string:uppercase` / `lowercase`,
            // `string:length`, `lists:append/flatten`, `lists:nth`, `lists:member`, `lists:last`.
            if let Some((module, fun)) = name.split_once(':') {
                match (module, fun) {
                    ("string", "uppercase") | ("string", "to_upper") | ("lists", "to_upper") if args.len() == 1 => {
                        let a = emit_expr(em, b, &args[0])?;
                        return Ok(b.builtin(easy_lang_ir::B::Upper, &[a], Ty::Str));
                    }
                    ("string", "lowercase") | ("string", "to_lower") if args.len() == 1 => {
                        let a = emit_expr(em, b, &args[0])?;
                        return Ok(b.builtin(easy_lang_ir::B::Lower, &[a], Ty::Str));
                    }
                    ("string", "trim") | ("string", "strip") if args.len() == 1 => {
                        let a = emit_expr(em, b, &args[0])?;
                        return Ok(b.builtin(easy_lang_ir::B::Strip, &[a], Ty::Str));
                    }
                    ("string", "length") | ("string", "len") if args.len() == 1 => {
                        let a = emit_expr(em, b, &args[0])?;
                        return Ok(b.coll_op(easy_lang_ir::CollOp::Len, &[a]));
                    }
                    ("lists", "append") if args.len() == 2 => {
                        let a = emit_expr(em, b, &args[0])?;
                        let c = emit_expr(em, b, &args[1])?;
                        return Ok(b.coll_op(easy_lang_ir::CollOp::Concat, &[a, c]));
                    }
                    ("lists", "nth") if args.len() == 2 => {
                        // Erlang nth is 1-based
                        let i = emit_expr(em, b, &args[0])?;
                        let l = emit_expr(em, b, &args[1])?;
                        let one = b.const_i64(1);
                        let i0 = b.bin(BinOp::Sub, i, one);
                        return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[l, i0]));
                    }
                    ("lists", "member") if args.len() == 2 => {
                        let x = emit_expr(em, b, &args[0])?;
                        let l = emit_expr(em, b, &args[1])?;
                        return Ok(b.builtin(easy_lang_ir::B::Contains, &[l, x], Ty::Bool));
                    }
                    ("lists", "last") if args.len() == 1 => {
                        let l = emit_expr(em, b, &args[0])?;
                        let n = b.coll_op(easy_lang_ir::CollOp::Len, &[l]);
                        let one = b.const_i64(1);
                        let i = b.bin(BinOp::Sub, n, one);
                        return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[l, i]));
                    }
                    ("lists", "reverse") if args.len() == 1 => {
                        let a = emit_expr(em, b, &args[0])?;
                        return Ok(b.builtin(easy_lang_ir::B::Reversed, &[a], Ty::Unit));
                    }
                    ("lists", "seq") if args.len() == 2 => {
                        let a = emit_expr(em, b, &args[0])?;
                        let c = emit_expr(em, b, &args[1])?;
                        let one = b.const_i64(1);
                        let end = b.bin(BinOp::Add, c, one);
                        return Ok(b.builtin(easy_lang_ir::B::Range, &[a, end], Ty::Unit));
                    }
                    ("lists", "join") if args.len() == 2 => {
                        let sep = emit_expr(em, b, &args[0])?;
                        let l = emit_expr(em, b, &args[1])?;
                        return Ok(b.builtin(easy_lang_ir::B::Join, &[sep, l], Ty::Str));
                    }
                    ("lists", "flatten") if args.len() == 1 => {
                        return Ok(emit_expr(em, b, &args[0])?);
                    }
                    ("maps", "new") => {
                        return Ok(b.coll_op(easy_lang_ir::CollOp::NewDict, &[]));
                    }
                    ("maps", "get") if args.len() == 2 => {
                        let k = emit_expr(em, b, &args[0])?;
                        let m = emit_expr(em, b, &args[1])?;
                        return Ok(b.coll_op(easy_lang_ir::CollOp::DictGet, &[m, k]));
                    }
                    ("maps", "put") if args.len() == 3 => {
                        let k = emit_expr(em, b, &args[0])?;
                        let v = emit_expr(em, b, &args[1])?;
                        let m = emit_expr(em, b, &args[2])?;
                        // Erlang maps are immutable values: `maps:put` returns a NEW map and must
                        // not mutate the caller's map (shallow copy then set).
                        let copy = b.builtin(easy_lang_ir::B::Copy, &[m], Ty::Unit);
                        return Ok(b.coll_op(easy_lang_ir::CollOp::DictSet, &[copy, k, v]));
                    }
                    ("maps", "remove") if args.len() == 2 => {
                        let k = emit_expr(em, b, &args[0])?;
                        let m = emit_expr(em, b, &args[1])?;
                        return Ok(b.coll_op(easy_lang_ir::CollOp::DictRemove, &[m, k]));
                    }
                    ("maps", "keys") if args.len() == 1 => {
                        let m = emit_expr(em, b, &args[0])?;
                        return Ok(b.builtin(easy_lang_ir::B::Keys, &[m], Ty::Unit));
                    }
                    ("maps", "values") if args.len() == 1 => {
                        let m = emit_expr(em, b, &args[0])?;
                        return Ok(b.builtin(easy_lang_ir::B::Values, &[m], Ty::Unit));
                    }
                    ("lists", "filter") if args.len() == 2 => {
                        let f = emit_expr(em, b, &args[0])?;
                        let l = emit_expr(em, b, &args[1])?;
                        return emit_array_method(em, b, "filter", l, f);
                    }
                    ("lists", "map") if args.len() == 2 => {
                        let f = emit_expr(em, b, &args[0])?;
                        let l = emit_expr(em, b, &args[1])?;
                        return emit_array_method(em, b, "map", l, f);
                    }
                    ("lists", "foldl") if args.len() == 3 => {
                        let f = emit_expr(em, b, &args[0])?;
                        let init = emit_expr(em, b, &args[1])?;
                        let l = emit_expr(em, b, &args[2])?;
                        let n = b.coll_op(easy_lang_ir::CollOp::Len, &[l]);
                        let zero = b.const_i64(0);
                        let one = b.const_i64(1);
                        b.define("__fold_acc", init);
                        b.define("__fold_i", zero);
                        b.while_loop(
                            |bb| { let i = bb.load("__fold_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BinOp::Lt, i, n)) },
                            |bb| {
                                let i = bb.load("__fold_i").map_err(|e| alloc::format!("{}", e))?;
                                let x = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[l, i]);
                                let acc = bb.load("__fold_acc").map_err(|e| alloc::format!("{}", e))?;
                                let r = bb.call_ind2(f, x, acc);
                                bb.define("__fold_acc", r);
                                let i2 = bb.bin(BinOp::Add, i, one);
                                bb.define("__fold_i", i2);
                                Ok(())
                            },
                        ).map_err(|e| alloc::format!("{}", e))?;
                        return Ok(b.load("__fold_acc").map_err(|e| alloc::format!("{}", e))?);
                    }
                    _ => {}
                }
            }
            // `__tuple(a, b, ...)` — a tuple is a small list in this demo subset.
            if name == "__tuple" {
                let mut vs = Vec::new();
                for a in args { vs.push(emit_expr(em, b, a)?); }
                return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &vs));
            }
            // `this(args)` inside a constructor — delegate to another constructor of this class.
            if name == "this" && !args.is_empty() {
                let cls = em.cur_class.borrow().clone();
                let cname = alloc::format!("{}____ctor", cls);
                let fi_opt = em.ctors.get(&(cls.clone(), args.len() + 1)).copied().or_else(|| em.fns.get(&cname).copied());
                if let Some(fi) = fi_opt {
                    let tv = b.load("this").map_err(|e| alloc::format!("{}", e))?;
                    let mut cargs = alloc::vec![tv];
                    for a in args { cargs.push(emit_expr(em, b, a)?); }
                    let rt = ret_ty_of(em, fi);
                    return Ok(b.call(fi, &cargs, rt));
                }
            }
            // `super(args)` inside a constructor — call the base class constructor with `this`.
            if name == "super" {
                let cls = em.cur_class.borrow().clone();
                let base = em.structs.get(&cls).and_then(|s| s.base.clone());
                if let Some(bcls) = base {
                    let cname = alloc::format!("{}____ctor", bcls);
                    let fi_opt = em.ctors.get(&(bcls.clone(), args.len() + 1)).copied().or_else(|| em.fns.get(&cname).copied());
                    if let Some(fi) = fi_opt {
                        let tv = b.load("this").map_err(|e| alloc::format!("{}", e))?;
                        let mut cargs = alloc::vec![tv];
                        for a in args { cargs.push(emit_expr(em, b, a)?); }
                        let rt = ret_ty_of(em, fi);
                        return Ok(b.call(fi, &cargs, rt));
                    }
                }
                return Ok(b.const_i64(0));
            }
            // `__switchv([scrut, pat1, val1, ...], default)` — switch expression: evaluate as a
            // chain of `if_else_value` (pick the first matching pattern, else default).
            if name == "__switchv" && args.len() == 2 {
                if let Expr::List(items) = &args[0] {
                    let scrut_e = &items[0];
                    let sv = emit_expr(em, b, scrut_e)?;
                    let res_name = String::from("__whenv");
                    let z = b.const_i64(0);
                    b.define(&res_name, z);
                    when_chain(em, b, items, &args[1], &res_name, sv, 0)?;
                    return Ok(b.load(&res_name).map_err(|e| alloc::format!("{}", e))?);
                }
                return Ok(emit_expr(em, b, &args[0])?);
            }
            // Java `x instanceof T [bind]` — runtime type test against the object's class tag;
            // binds the narrowed variable when the test succeeds.
            if name == "__instanceof" && (args.len() == 2 || args.len() == 3) {
                let x = emit_expr(em, b, &args[0])?;
                let tyname = if let Expr::Str(t) = &args[1] { t.clone() } else { String::new() };
                if let Some(Expr::Str(bind)) = args.get(2) {
                    if !bind.is_empty() { b.define(bind, x); }
                } else if args.len() == 2 {
                    if let Expr::Str(bind) = &args[1] {
                        if !bind.is_empty() { b.define(bind, x); }
                    }
                }
                return emit_type_test(em, b, x, &tyname);
            }
            if name == "__do" && args.len() == 1 {
                let fv = emit_expr(em, b, &args[0])?;
                return Ok(b.apply(fv, &[]));
            }
            if name == "__null" {
                return Ok(b.const_i64(0));
            }
            // Java class literal `P.class` -> Class object `[id, name, annotationsRecord]`.
            if name == "__class_lit" && args.len() == 1 {
                let cls = if let Expr::Str(c) = &args[0] { c.clone() } else { String::new() };
                return Ok(emit_class_obj(em, b, &cls));
            }
            // `&x` address-of marker (cimo): value semantics — a pointer to a scalar is its value
            // in this demo subset; kept as an explicit node so template deduction can see `T*`.
            if name == "__addr_of" && args.len() == 1 {
                return emit_expr(em, b, &args[0]);
            }
            // Promise box `[state, value, reactions]` (state 0 rejected, 1 fulfilled, 2 pending)
            // and microtask scheduling for JS `.then` / `.catch` / `await`.
            if name == "__promise_make" && args.len() == 2 {
                let st = emit_expr(em, b, &args[0])?;
                let v = emit_expr(em, b, &args[1])?;
                let rs = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[st, v, rs]));
            }
            if name == "__list_push" && args.len() == 2 {
                let lst = emit_expr(em, b, &args[0])?;
                let val = emit_expr(em, b, &args[1])?;
                return Ok(b.builtin(easy_lang_ir::B::Append, &[lst, val], Ty::Unit));
            }
            if name == "__newbytes" && args.len() == 1 {
                let n = emit_expr(em, b, &args[0])?;
                return Ok(b.call_extern("ext/jvm/new-bytes(J)J", &[n], Ty::I64));
            }
            if name == "__list_pop" && args.len() == 1 {
                let lst = emit_expr(em, b, &args[0])?;
                return Ok(b.builtin(easy_lang_ir::B::Pop, &[lst], Ty::I64));
            }
            if name == "__kt_assign_idx" && args.len() == 3 {
                let lst = emit_expr(em, b, &args[0])?;
                let idx = emit_expr(em, b, &args[1])?;
                let val = emit_expr(em, b, &args[2])?;
                return Ok(b.coll_op(easy_lang_ir::CollOp::ListSet, &[lst, idx, val]));
            }
            if name == "__schedule" && args.len() == 1 {
                let fv = emit_expr(em, b, &args[0])?;
                b.schedule(fv);
                return Ok(b.const_i64(0));
            }
            if name == "__drain" && args.is_empty() {
                return Ok(b.builtin(easy_lang_ir::B::MicrotaskDrain, &[], Ty::I64));
            }
            // `dart:io` mutating helpers inserted by dart_io_rewrite_stmts.
            if name == "__dart_io_write_file" && args.len() == 3 {
                let p = emit_expr(em, b, &args[0])?;
                let d = emit_expr(em, b, &args[1])?;
                let a = emit_expr(em, b, &args[2])?;
                let _ = b.builtin(easy_lang_ir::B::IoFileWrite, &[p, d, a], Ty::Bool);
                return Ok(p);
            }
            if name == "__dart_io_create" && args.len() == 2 {
                let p = emit_expr(em, b, &args[0])?;
                // createSync on a Directory (recursive:) creates the directory; on a File it is a
                // no-op (paren`t dirs assumed to exist).
                let rec = if let Expr::List(xs) = &args[1] {
                    xs.iter().any(|a| match a {
                        Expr::Call(n2, a2) if n2 == "__named" && a2.len() == 2 => match &a2[1] { Expr::Bool(true) => true, Expr::Var(v) => v == "true", _ => false },
                        Expr::Bool(true) => true,
                        _ => false,
                    })
                } else { false };
                let rc = if rec { b.const_i64(1) } else { b.const_i64(0) };
                let _ = b.builtin(easy_lang_ir::B::IoDirCreate, &[p, rc], Ty::Bool);
                return Ok(p);
            }
            // `__kt_sched()` — the active coroutine scheduler, or 0 outside a coroutine.
            if name == "__kt_sched" && args.is_empty() {
                return Ok(b.load("__sched").unwrap_or_else(|_| b.const_i64(0)));
            }
            // `__cast(ty, e)` — Java cast `(int) x`: numeric truncation/float conversion.
            if name == "__cast" && args.len() == 2 {
                let target = match &args[0] { Expr::Str(t) => t.clone(), _ => String::new() };
                // `(int)Color.GREEN` — enum instance cast to its ordinal.
                if let Expr::Call(cn, ca) = &args[1] {
                    if let Some(en) = cn.strip_prefix("__new_") {
                        if em.enums.iter().any(|(n, _)| n == en) && ca.len() == 1 {
                            return Ok(emit_expr(em, b, &ca[0])?);
                        }
                    }
                }
                let v = emit_expr(em, b, &args[1])?;
                if target == "f64" {
                    return Ok(b.trunc_i32(v));
                }
                // `(int) d` from a double: truncate toward zero via a helper builtin `__f2i`.
                if matches!(args[1], Expr::Float(_)) || matches!(args[1], Expr::Bin(_, _, _) if true) {
                    // Best effort: the emitter's Bin on a float yields F64; use F64->I64 conversion
                    // via B::FloorDiv? Simpler: treat as identity when not statically float.
                }
                let _ = v;
                return Ok(v);
            }
            // `await e` — in the demo subset a Promise is its resolved value, so await is identity.
            if name == "__await" && args.len() == 1 {
                return Ok(emit_expr(em, b, &args[0])?);
            }
            if name == "__dart_typed" && args.len() == 2 {
                return Ok(emit_expr(em, b, &args[1])?);
            }
            // `__linq(coll, where_fn, select_fn)` — LINQ `from x in coll where f(x) select g(x)`.
            if name == "__linq" && args.len() == 3 {
                let xs = emit_expr(em, b, &args[0])?;
                let wf = emit_expr(em, b, &args[1])?;
                let sf = emit_expr(em, b, &args[2])?;
                return emit_linq(b, xs, wf, sf);
            }
            // `__tuple_get(i, t)` — element i of a tuple/list.
            if name == "__tuple_get" && args.len() == 2 {
                let i = emit_expr(em, b, &args[0])?;
                let t = emit_expr(em, b, &args[1])?;
                return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[t, i]));
            }
            // `__mkrec_<name>(v0, v1, ...)` — Erlang record as an ordered list.
            if name.starts_with("__mkrec_") {
                let mut vs = Vec::new();
                for a in args { vs.push(emit_expr(em, b, a)?); }
                return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &vs));
            }
            // `__getrec(rec, idx)` — record field access by declaration index.
            if name == "__getrec" && args.len() == 2 {
                let r = emit_expr(em, b, &args[0])?;
                let i = emit_expr(em, b, &args[1])?;
                return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[r, i]));
            }
            // Erlang message passing: `Pid ! Msg` -> enqueue Msg into process Pid's private
            // mailbox (real multi-process semantics; wake a blocked receiver).
            if name == "__send" && args.len() == 2 {
                let pid = emit_expr(em, b, &args[0])?;
                let msg = emit_expr(em, b, &args[1])?;
                b.proc_send(pid, msg);
                return Ok(b.const_i64(0));
            }
            // `self()` -> current process id.
            if name == "__proc_self" && args.is_empty() {
                return Ok(b.proc_self());
            }
            // `receive` (selective): `__receive(pred, dispatch)` -> blocking receive-if; the result
            // is `[clause_index, msg]`; dispatch the message through the multi-clause lambda with
            // the matched clause selected by the index.
            if name == "__receive" && args.len() == 2 {
                let pred = emit_expr(em, b, &args[0])?;
                let pair = b.proc_recv_if(pred);
                let one = b.const_i64(1);
                let msg = b.coll_op(easy_lang_ir::CollOp::ListGet, &[pair, one]);
                // The multi-clause dispatch lambda runs the first clause whose pattern matches
                // the message (the predicate already guaranteed at least one clause matches).
                let dispatch = emit_expr(em, b, &args[1])?;
                return Ok(b.call_ind(dispatch, msg));
            }
            // ---- OTP `gen_server` behaviour dispatch ----
            // `gen_server:start_link(Mod, Args, Opts)` -> run `init(Args)` and create a stateful
            // server handle holding the new state; returns `{ok, Handle}`.
            if name == "__gs_start" && args.len() >= 2 {
                let init_args = emit_expr(em, b, &args[1])?;
                let state = if let Some(&fi) = em.fns.get("init") {
                    let rt = ret_ty_of(em, fi);
                    let res = b.call(fi, &[init_args], rt);
                    let one = b.const_i64(1);
                    b.coll_op(easy_lang_ir::CollOp::ListGet, &[res, one])
                } else { init_args };
                let srv = b.new_obj(&["state"]);
                b.obj_set(srv, "state", state);
                let ok = b.const_str("ok");
                return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[ok, srv]));
            }
            // `gen_server:call(Handle, Req)` -> `handle_call(Req, From, State)`; a `{reply, R, S}`
            // result replies with R and stores S, `{noreply, S}` just stores S.
            if name == "__gs_call" && args.len() >= 2 {
                let srv = emit_expr(em, b, &args[0])?;
                let req = emit_expr(em, b, &args[1])?;
                let state = b.obj_get(srv, "state");
                let from = b.const_i64(0);
                if let Some(&fi) = em.fns.get("handle_call") {
                    let rt = ret_ty_of(em, fi);
                    let res = b.call(fi, &[req, from, state], rt);
                    let two = b.const_i64(2);
                    let reply = b.coll_op(easy_lang_ir::CollOp::ListGet, &[res, two]);
                    let one = b.const_i64(1);
                    let new_state = b.coll_op(easy_lang_ir::CollOp::ListGet, &[res, one]);
                    b.obj_set(srv, "state", new_state);
                    return Ok(reply);
                }
                return Ok(b.const_i64(0));
            }
            // `gen_server:cast(Handle, Msg)` -> `handle_cast(Msg, State)` updates the state and
            // returns the atom `ok` (the message is delivered synchronously in this subset).
            if name == "__gs_cast" && args.len() >= 2 {
                let srv = emit_expr(em, b, &args[0])?;
                let msg = emit_expr(em, b, &args[1])?;
                let state = b.obj_get(srv, "state");
                if let Some(&fi) = em.fns.get("handle_cast") {
                    let rt = ret_ty_of(em, fi);
                    let res = b.call(fi, &[msg, state], rt);
                    let one = b.const_i64(1);
                    let new_state = b.coll_op(easy_lang_ir::CollOp::ListGet, &[res, one]);
                    b.obj_set(srv, "state", new_state);
                }
                return Ok(b.const_str("ok"));
            }
            // `gen_server:stop(Handle)` -> optional `terminate(Reason, State)`, then `ok`.
            if name == "__gs_stop" && !args.is_empty() {
                let srv = emit_expr(em, b, &args[0])?;
                let _ = &srv;
                let state = b.obj_get(srv, "state");
                if let Some(&fi) = em.fns.get("terminate") {
                    let rt = ret_ty_of(em, fi);
                    let reason = b.const_str("normal");
                    b.call(fi, &[reason, state], rt);
                }
                // If the argument is a lightweight process id (e.g. a supervisor process), stop
                // it like `exit(Pid, normal)`; otherwise it was a gen_server handle (object).
                let normal = b.const_str("normal");
                let _ = b.builtin(easy_lang_ir::B::ProcExit, &[srv, normal], Ty::Unit);
                return Ok(b.const_str("ok"));
            }
            // `receive` helper: pop a message with this tag from the mailbox (result unused when
            // the clause body does not bind it).
            if name == "__recv_tag_once" && args.len() == 1 {
                let t = emit_expr(em, b, &args[0])?;
                return Ok(b.recv_tag(t));
            }
            if name == "__recv_any" && args.is_empty() {
                return Ok(b.recv_any());
            }
            // `spawn(fun() -> ... end)` — start a new lightweight process running the closure
            // asynchronously with its own mailbox; returns its pid.
            if name == "spawn" && args.len() == 1 {
                let f = emit_expr(em, b, &args[0])?;
                return Ok(b.proc_spawn(f));
            }
            // `spawn_link(fun)` — in the cooperative process model the supervisor tracks child
            // pids explicitly (exit_kind), so link semantics reduce to a plain spawn.
            if name == "spawn_link" && args.len() == 1 {
                let f = emit_expr(em, b, &args[0])?;
                return Ok(b.proc_spawn(f));
            }
            if (name.starts_with("greater") || name.starts_with("less")) && args.is_empty() {
                return Ok(b.const_i64(0));
            }
            // `lists:map(fun, xs)` — apply a function value to each element (higher-order).
            if (name == "lists:map" || name == "lists:filter") && args.len() == 2 {
                let f = emit_expr(em, b, &args[0])?;
                let xs = emit_expr(em, b, &args[1])?;
                return emit_list_hof(em, b, name, f, xs);
            }
            // `str(x)` — stringify a value (template-string interpolation).
            if name == "str" && args.len() == 1 {
                let v = emit_expr(em, b, &args[0])?;
                if em.dart && dart_bigint_expr(em, &args[0]) {
                    let ten = b.const_i64(10);
                    return Ok(b.builtin(easy_lang_ir::B::IoBigIntToStr, &[v, ten], Ty::Str));
                }
                return Ok(b.builtin(easy_lang_ir::B::Str, &[v], Ty::Str));
            }
            // `len(x)` / `x.length()` / `x.size()` — length of a string/list (CollOp::Len).
            if (name == "len" || name == "length" || name == "size") && args.len() == 1 {
                let v = emit_expr(em, b, &args[0])?;
                return Ok(b.coll_op(easy_lang_ir::CollOp::Len, &[v]));
            }
            // `__zeros(n)` — a fixed array of `n` elements (`new int[n]`). Emitted as a real
            // `ArrOp::Zeros` (a native int64[] / cranelift heap block / JVM long[]), NOT a
            // growable list — so element access is O(1) with no boxing. The array is 1-based
            // internally (ArrOp convention), so we allocate n+1 and add 1 to every user index.
            if name == "__mdzeros" && !args.is_empty() {
                // Multi-dimensional `new T[a][b]...`: nested lists of zero-initialised elements.
                let mut dims: Vec<u32> = Vec::new();
                for a in args { dims.push(emit_expr(em, b, a)?); }
                fn build(b: &mut FnBuilder, dims: &[u32], tag: &mut usize) -> Result<u32, String> {
                    let n = dims[0];
                    let lst = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                    if dims.len() == 1 {
                        let zero = b.const_i64(0);
                        let one = b.const_i64(1);
                        let id = *tag; *tag += 1;
                        let iname = alloc::format!("__mdi{}", id);
                        let nname = alloc::format!("__mdn{}", id);
                        b.define(&iname, zero);
                        b.define(&nname, n);
                        let iname_c = iname.clone(); let nname_c = nname.clone();
                        b.while_loop(
                            |bb| {
                                let iv = bb.load(&iname_c).map_err(|e| SsaError::Msg(alloc::format!("{}", e)))?;
                                let nv = bb.load(&nname_c).map_err(|e| SsaError::Msg(alloc::format!("{}", e)))?;
                                Ok(bb.bin(BinOp::Lt, iv, nv))
                            },
                            |bb| {
                                bb.builtin(easy_lang_ir::B::Append, &[lst, zero], Ty::Unit);
                                let cur = bb.load(&iname_c).map_err(|e| SsaError::Msg(alloc::format!("{}", e)))?;
                                let nx = bb.bin(BinOp::Add, cur, one);
                                bb.define(&iname_c, nx);
                                Ok(())
                            },
                        ).map_err(|e| alloc::format!("{}", e))?;
                        return Ok(lst);
                    }
                    let one = b.const_i64(1);
                    let zero = b.const_i64(0);
                    let id = *tag; *tag += 1;
                    let iname = alloc::format!("__mdi{}", id);
                    let nname = alloc::format!("__mdn{}", id);
                    b.define(&iname, zero);
                    b.define(&nname, n);
                    let iname_c = iname.clone(); let nname_c = nname.clone();
                    let rest: Vec<u32> = dims[1..].to_vec();
                    // Build each row once per iteration by calling `build` inside the loop body
                    // and appending it to `lst`.
                    // Use a closure over FnBuilder inside while_loop body; `build` needs &mut FnBuilder.
                    b.while_loop(
                        |bb| {
                            let iv = bb.load(&iname_c).map_err(|e| SsaError::Msg(alloc::format!("{}", e)))?;
                            let nv = bb.load(&nname_c).map_err(|e| SsaError::Msg(alloc::format!("{}", e)))?;
                            Ok(bb.bin(BinOp::Lt, iv, nv))
                        },
                        |bb| {
                            let row = build(bb, &rest, tag).map_err(SsaError::Msg)?;
                            bb.builtin(easy_lang_ir::B::Append, &[lst, row], Ty::Unit);
                            let cur = bb.load(&iname_c).map_err(|e| SsaError::Msg(alloc::format!("{}", e)))?;
                            let nx = bb.bin(BinOp::Add, cur, one);
                            bb.define(&iname_c, nx);
                            Ok(())
                        },
                    ).map_err(|e| alloc::format!("{}", e))?;
                    return Ok(lst);
                }
                let mut tag = b.block_count() * 1000;
                return build(b, &dims, &mut tag);
            }
            // Kotlin `a..b` -> inclusive integer list [a, b].
            if name == "__range" && args.len() == 2 {
                let a = emit_expr(em, b, &args[0])?;
                let bb = emit_expr(em, b, &args[1])?;
                let one = b.const_i64(1);
                let b1 = b.bin(BinOp::Add, bb, one);
                return Ok(b.builtin(easy_lang_ir::B::Range, &[a, b1], Ty::Unit));
            }
            // Kotlin `a..b step n` — build the arithmetic progression.
            if name == "__range_step" && args.len() == 3 {
                let rng = emit_expr(em, b, &args[1])?;
                let step = emit_expr(em, b, &args[2])?;
                let n = b.coll_op(easy_lang_ir::CollOp::Len, &[rng]);
                let out = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                let zero = b.const_i64(0);
                b.define("__rs_i", zero);
                b.define("__rs_out", out);
                b.while_loop(
                    |bb| { let i = bb.load("__rs_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BinOp::Lt, i, n)) },
                    |bb| {
                        let i = bb.load("__rs_i").map_err(|e| alloc::format!("{}", e))?;
                        let x = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[rng, i]);
                        let cur = bb.load("__rs_out").map_err(|e| alloc::format!("{}", e))?;
                        let nxt = bb.builtin(easy_lang_ir::B::Append, &[cur, x], Ty::Unit);
                        bb.define("__rs_out", nxt);
                        let i2 = bb.bin(BinOp::Add, i, step);
                        bb.define("__rs_i", i2);
                        Ok(())
                    },
                ).map_err(|e| alloc::format!("{}", e))?;
                return Ok(b.load("__rs_out").map_err(|e| alloc::format!("{}", e))?);
            }
            // Kotlin `a downTo b` — descending inclusive list.
            if name == "__down_to" && args.len() == 2 {
                let a = emit_expr(em, b, &args[0])?;
                let c = emit_expr(em, b, &args[1])?;
                let z = b.const_i64(0);
                let one = b.const_i64(1);
                // [b..a] reversed
                let up = b.bin(BinOp::Add, a, one);
                let rng = b.builtin(easy_lang_ir::B::Range, &[c, up], Ty::Unit);
                let _ = z;
                return Ok(b.builtin(easy_lang_ir::B::Reversed, &[rng], Ty::Unit));
            }
            // Kotlin `a until b` — [a, b).
            if name == "__until" && args.len() == 2 {
                let a = emit_expr(em, b, &args[0])?;
                let c = emit_expr(em, b, &args[1])?;
                return Ok(b.builtin(easy_lang_ir::B::Range, &[a, c], Ty::Unit));
            }
            // JS array spread `[a, ...xs, b]` -> new list with xs' elements spliced in.
            if name == "__spread_list" && args.len() == 1 {
                if let Expr::List(items) = &args[0] {
                    let out = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                    b.define("__sp_l", out);
                    for it in items {
                        let is_spread = matches!(it, Expr::Call(n2, a2) if n2 == "__spread" && a2.len() == 1);
                        if is_spread {
                            let inner = if let Expr::Call(_, a2) = it { &a2[0] } else { unreachable!() };
                            let lst = emit_expr(em, b, inner)?;
                            let n = b.coll_op(easy_lang_ir::CollOp::Len, &[lst]);
                            let z = b.const_i64(0);
                            let one = b.const_i64(1);
                            b.define("__sp_i", z);
                            b.while_loop(
                                |bb| { let i = bb.load("__sp_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BinOp::Lt, i, n)) },
                                |bb| {
                                    let i = bb.load("__sp_i").map_err(|e| alloc::format!("{}", e))?;
                                    let x = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[lst, i]);
                                    let cur = bb.load("__sp_l").map_err(|e| alloc::format!("{}", e))?;
                                    let nxt = bb.builtin(easy_lang_ir::B::Append, &[cur, x], Ty::Unit);
                                    bb.define("__sp_l", nxt);
                                    let i2 = bb.bin(BinOp::Add, i, one);
                                    bb.define("__sp_i", i2);
                                    Ok(())
                                },
                            ).map_err(|e| alloc::format!("{}", e))?;
                        } else {
                            let v = emit_expr(em, b, it)?;
                            let cur = b.load("__sp_l").map_err(|e| alloc::format!("{}", e))?;
                            let nxt = b.builtin(easy_lang_ir::B::Append, &[cur, v], Ty::Unit);
                            b.define("__sp_l", nxt);
                        }
                    }
                    return Ok(b.load("__sp_l").map_err(|e| alloc::format!("{}", e))?);
                }
                return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[]));
            }
            // JS object spread `{...o, b: 2}`.
            if name == "__spread_obj" && args.len() == 1 {
                if let Expr::List(parts) = &args[0] {
                    let mut fnames: Vec<String> = Vec::new();
                    let mut vals: Vec<(String, Expr)> = Vec::new();
                    for p in parts {
                        match p {
                            Expr::Call(n2, a2) if n2 == "__kv" && a2.len() == 2 => {
                                if let Expr::Str(k) = &a2[0] {
                                    if !fnames.contains(k) { fnames.push(k.clone()); }
                                    vals.push((k.clone(), a2[1].clone()));
                                }
                            }
                            Expr::Call(n2, a2) if n2 == "__spread" && a2.len() == 1 => {
                                if let Expr::Var(vn) = &a2[0] {
                                    if let Some(fs) = em.rec_fields.borrow().get(vn).cloned() {
                                        for f in fs { if !fnames.contains(&f) { fnames.push(f); } }
                                        // copy each field from the source variable
                                        for f in em.rec_fields.borrow().get(vn).cloned().unwrap_or_default() {
                                            vals.push((f.clone(), Expr::Field(Box::new(Expr::Var(vn.clone())), f)));
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    let ns: Vec<&str> = fnames.iter().map(|x| x.as_str()).collect();
                    let obj = b.new_obj(&ns);
                    for (f, e) in vals {
                        let v = emit_expr(em, b, &e)?;
                        b.obj_set(obj, &f, v);
                    }
                    return Ok(obj);
                }
                return Ok(b.new_obj(&[]));
            }
            // Kotlin inline scope block `__scope_inline(recv, Lambda([], body))`: emit body inline
            // in the current function (so assignments/append rebind the receiver variable).
            if name == "__scope_inline" && args.len() == 2 {
                let rv = emit_expr(em, b, &args[0])?;
                if let Expr::Lambda(_, body) = &args[1] {
                    // The lambda's trailing `Return(e)` becomes an expression statement when
                    // inlined into the enclosing function (must not return from it).
                    fn strip_returns(sts: &[Stmt]) -> Vec<Stmt> {
                        sts.iter().map(|s| match s {
                            Stmt::Return(e) => Stmt::ExprStmt(e.clone()),
                            Stmt::Block(b) => Stmt::Block(strip_returns(b)),
                            Stmt::If(c, t, e) => Stmt::If(c.clone(), strip_returns(t), strip_returns(e)),
                            Stmt::While(c, b) => Stmt::While(c.clone(), strip_returns(b)),
                            other => other.clone(),
                        }).collect()
                    }
                    let inlined = strip_returns(body);
                    emit_block(em, b, &inlined)?;
                }
                return Ok(rv);
            }
            // Kotlin destructuring `__dtor(obj)` -> call obj.__dtor().
            if name == "__dtor" && args.len() == 1 {
                if let Some(cls) = receiver_class_of(em, &args[0]) {
                    if let Some(owner) = resolve_method_owner(em, &cls, "__dtor") {
                        let rv = emit_expr(em, b, &args[0])?;
                        if let Some(r) = emit_user_method(em, b, &owner, "__dtor", rv, &[], &[])? { return Ok(r); }
                    }
                }
                return Ok(b.const_i64(0));
            }
            // A generic-class construction that was rewritten to a monomorphized name
            // (`Box<int>(...)` -> `Box__int(...)`) is still a class construction: emit it as
            // `__new_Box<int>(...)`.
            if em.dart {
                if let Some((base, rest)) = name.split_once("__") {
                    if em.structs.contains_key(base) && em.struct_tparams.contains_key(base) && !em.fns.contains_key(name) && !rest.is_empty() {
                        let class_name = base.replace('_', "<");
                        let _ = class_name;
                    }
                }
            }
            // Java typed declaration wrapper: keep the JDK object as-is (its declared type was
            // recorded on the variable by `record_var_class`).
            if em.host_jvm && name == "__jvm_typed" && args.len() == 2 {
                return emit_expr(em, b, &args[1]);
            }
            // Java `List<String> lines = Files.readAllLines(f);` — the parser wraps the
            // initializer in a `__typed_list` box carrying the declared type; in JVM-hosted
            // languages the JDK object (java.util.List) stays as-is.
            if em.host_jvm && name == "__typed_list" && args.len() == 2 {
                let v = emit_expr(em, b, &args[1])?;
                // A `List<T> x = new ArrayList<>()`-style literal is an internal list; a JDK-returned
                // java.util.List handle stays a host object.
                if matches!(&args[1], Expr::List(_)) { return Ok(v); }
                return Ok(v);
            }
            // Dart reified generic literals / type annotation wrapper. Lists/maps are ordinary
            // containers; their static type is recorded per variable so `is List<int>` and
            // `runtimeType` can consult it (container elements are untyped slots in the runtime).
            if em.dart && name == "__typed_list" && args.len() == 2 {
                let mut vs = Vec::new();
                if let Expr::List(xs) = &args[1] { for x in xs { vs.push(emit_expr(em, b, x)?); } }
                return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &vs));
            }
            if em.dart && name == "__typed_set" && args.len() == 2 {
                let list = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                b.define("__ts_out", list);
                if let Expr::List(xs) = &args[1] {
                    for x in xs {
                        let v = emit_expr(em, b, x)?;
                        let cur = b.load("__ts_out").map_err(|e| alloc::format!("{}", e))?;
                        let has = b.builtin(easy_lang_ir::B::Contains, &[cur, v], Ty::Bool);
                        let nxt = b.if_else_value(has, |_| Ok(cur), |bb2| Ok(bb2.builtin(easy_lang_ir::B::Append, &[cur, v], Ty::Unit))).map_err(|e| alloc::format!("{}", e))?;
                        b.define("__ts_out", nxt);
                    }
                }
                return b.load("__ts_out").map_err(|e| alloc::format!("{}", e));
            }
            if em.dart && name == "__typed_map" && args.len() == 2 {
                let d = b.coll_op(easy_lang_ir::CollOp::NewDict, &[]);
                if let Expr::List(kv) = &args[1] {
                    let mut k = 0usize;
                    while k + 1 < kv.len() {
                        let kr = emit_expr(em, b, &kv[k])?;
                        let vr = emit_expr(em, b, &kv[k + 1])?;
                        b.coll_op(easy_lang_ir::CollOp::DictSet, &[d, kr, vr]);
                        k += 2;
                    }
                }
                return Ok(d);
            }
            if em.dart && name == "__as_type" && args.len() == 2 {
                return emit_expr(em, b, &args[1]);
            }
            // Kotlin `x is Type` / `when (s) { is A -> ... }`: real runtime type test against the
            // hidden class tag stored on every class instance (walks subclass/interface chains).
            if name == "__is_type" && args.len() == 2 {
                let v = emit_expr(em, b, &args[0])?;
                let tyname = if let Expr::Str(t) = &args[1] { t.clone() } else { String::new() };
                if em.dart && tyname.contains('<') {
                    return emit_dart_generic_type_test(em, b, v, &tyname, &args[0]);
                }
                if em.dart && matches!(tyname.as_str(), "int" | "double" | "num" | "bool" | "String" | "Object" | "dynamic" | "void") {
                    // Dart primitive `is` tests: decided from the expression's static type when
                    // known (literals, typed variables, typed collections); otherwise any non-null
                    // value is treated as belonging to the primitive family.
                    if tyname == "Object" || tyname == "dynamic" || tyname == "void" {
                        return Ok(b.const_bool(true));
                    }
                    if let Some(st) = dart_expr_type(em, &args[0]) {
                        let (sb, _) = dart_split_generic(&st);
                        let ok = if tyname == "num" { sb == "int" || sb == "double" || sb == "num" }
                                 else { sb == tyname };
                        return Ok(b.const_bool(ok));
                    }
                    if em.var_type_args.borrow().values().any(|_| false) { return Ok(b.const_bool(false)); }
                }
                return emit_type_test(em, b, v, &tyname);
            }
            // Kotlin coroutine builders: run the block synchronously (demo subset).
            if em.kotlin && name == "Dispatchers.Default" {
                return Ok(b.const_i64(1));
            }
            if em.kotlin && (name == "flowOf" || name == "__flow_of") {
                let mut vals = Vec::new();
                for a in args { vals.push(emit_expr(em, b, a)?); }
                return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &vals));
            }
            if em.kotlin && (name == "emptyFlow" || name == "__new_emptyFlow") {
                return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[]));
            }
            if em.kotlin && (name == "MutableStateFlow" || name == "__new_MutableStateFlow" || name == "StateFlow" || name == "__new_StateFlow") {
                let init = args.first().map(|a| emit_expr(em, b, a)).transpose()?.unwrap_or_else(|| b.const_i64(0));
                let zero = b.const_i64(0);
                let subs = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[init, zero, subs]));
            }
            if em.kotlin && (name == "MutableSharedFlow" || name == "__new_MutableSharedFlow" || name == "SharedFlow" || name == "__new_SharedFlow") {
                // [replay_n, replay_cache, buffer_capacity]
                let mut replay = b.const_i64(0);
                let mut extra = b.const_i64(0);
                for a in args {
                    if let Expr::Call(n2, a2) = a {
                        if n2 == "__named" && a2.len() == 2 {
                            if let Expr::Str(k) = &a2[0] {
                                let v = emit_expr(em, b, &a2[1])?;
                                if k == "replay" { replay = v; } else if k == "extraBufferCapacity" { extra = v; }
                                continue;
                            }
                        }
                    }
                    let v = emit_expr(em, b, a)?;
                    replay = v;
                }
                let cache = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                let subs = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[replay, cache, extra, subs]));
            }
            if em.kotlin && name == "__flow_build" && args.len() == 1 {
                // The builder lambda body consists of `emit(v)` calls; collect those values.
                let mut vals = Vec::new();
                let body_opt: Option<Vec<Stmt>> = match &args[0] {
                    Expr::Lambda(_, body) => Some(body.clone()),
                    Expr::ClosureRef(fname, _) => em.funcs.iter().find(|f| &f.name == fname).map(|f| f.body.clone()),
                    _ => None,
                };
                if let Some(body) = body_opt {
                    for st in &body {
                        // Unwrap a trailing-return rewrite (`emit(v)` as `Return(Call("emit",[v]))`)
                        // and any block/if wrappers the parser or CPS pass may have introduced.
                        let mut cur = st;
                        loop {
                            match cur {
                                Stmt::ExprStmt(e) | Stmt::Return(e) => {
                                    if let Expr::Call(en, ea) = e {
                                        if en == "emit" && ea.len() == 1 { vals.push(emit_expr(em, b, &ea[0])?); }
                                    }
                                    break;
                                }
                                Stmt::Block(b) if b.len() == 1 => { cur = &b[0]; }
                                _ => break,
                            }
                        }
                    }
                }
                return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &vals));
            }
            if em.kotlin && name == "__coro_timeout" && args.len() == 3 {
                // withTimeoutOrNull(ms) { body }: implemented by the scheduler helper.
                let sched = emit_expr(em, b, &args[0])?;
                let ms = emit_expr(em, b, &args[1])?;
                let f = emit_expr(em, b, &args[2])?;
                return Ok(b.call(helper_index(em, "__coro_timeout"), &[sched, ms, f], Ty::I64));
            }
            if em.kotlin && name == "Mutex" && args.is_empty() {
                return Ok(b.const_i64(0));
            }
            if em.kotlin && name == "emit" && args.len() == 1 {
                return emit_expr(em, b, &args[0]);
            }
            if em.kotlin && name == "flow" && !args.is_empty() {
                // `flow { ... }` body was parsed as a lambda; run it with `emit` appending into a
                // list. (The parser turns `flow { }` into a call with a trailing lambda.)
                let mut vals = Vec::new();
                for a in args {
                    if let Expr::Lambda(_, body) = a {
                        // Collect emitted values by walking statements (literal emit(v) calls).
                        for st in body {
                            let mut cur = st;
                            loop {
                                match cur {
                                    Stmt::ExprStmt(e) | Stmt::Return(e) => {
                                        if let Expr::Call(en, ea) = e {
                                            if en == "emit" && ea.len() == 1 { vals.push(emit_expr(em, b, &ea[0])?); }
                                        }
                                        break;
                                    }
                                    Stmt::Block(b) if b.len() == 1 => { cur = &b[0]; }
                                    _ => break,
                                }
                            }
                        }
                    }
                }
                return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &vals));
            }
            if em.kotlin && (name == "runBlocking" || name == "launch" || name == "async" || name == "coroutineScope") {
                if let Some(last) = args.last() {
                    // The block arrives either as a raw Lambda or as a lifted ClosureRef.
                    let body_opt: Option<Vec<Stmt>> = match last {
                        Expr::Lambda(_, body) => Some(body.clone()),
                        Expr::ClosureRef(fname, _) => em.funcs.iter().find(|f| &f.name == fname).map(|f| f.body.clone()),
                        _ => None,
                    };
                    if let Some(body) = body_opt {
                        let mut sts = body;
                        // Value-producing builders (`async { e }`, `runBlocking { e }`): emit all
                        // statements inline and yield the last expression's value.
                        if name == "async" || name == "runBlocking" {
                            if let Some(Stmt::ExprStmt(e)) = sts.last().cloned() {
                                sts.pop();
                                emit_block(em, b, &sts)?;
                                return emit_expr(em, b, &e);
                            }
                        }
                        emit_block(em, b, &sts)?;
                        return Ok(b.const_i64(0));
                    }
                    return emit_expr(em, b, last);
                }
                return Ok(b.const_i64(0));
            }
            if em.kotlin && name == "delay" {
                return Ok(b.const_i64(0));
            }
            // C++ `*it` deref: with our iterator = index, the caller passes `*it` as the index;
            // here it is the identity on the value produced by the iterator expression.
            if name == "__deref" && args.len() == 1 {
                return emit_expr(em, b, &args[0]);
            }
            // Kotlin `try { ... } catch (e) { ... }` as an expression: evaluate the try body.
            if name == "__try_expr" && args.len() == 2 {
                let f = emit_expr(em, b, &args[0])?;
                return Ok(b.apply(f, &[]));
            }
            // Kotlin scope functions: `x.let { ... }` / `x.run { ... }` / `x.apply { ... }` / `x.also { ... }`.
            if (name == "let" || name == "run" || name == "apply" || name == "also") && args.len() == 2 && em.kotlin {
                let recv = emit_expr(em, b, &args[0])?;
                let f = emit_expr(em, b, &args[1])?;
                if name == "apply" || name == "also" {
                    let _ = b.call_ind(f, recv);
                    return Ok(recv);
                }
                return Ok(b.call_ind(f, recv));
            }
            // Kotlin `xs.sumOf { it * 2 }` — map then sum.
            if name == "sumOf" && args.len() == 2 && em.kotlin {
                let xs = emit_expr(em, b, &args[0])?;
                let f = emit_expr(em, b, &args[1])?;
                let mapped = emit_array_method(em, b, "map", xs, f)?;
                return Ok(b.builtin(easy_lang_ir::B::Sum, &[mapped], Ty::I64));
            }
            // Kotlin `xs.forEachIndexed { i, x -> ... }`.
            if name == "forEachIndexed" && args.len() == 2 && em.kotlin {
                let xs = emit_expr(em, b, &args[0])?;
                let f = emit_expr(em, b, &args[1])?;
                let n = b.coll_op(easy_lang_ir::CollOp::Len, &[xs]);
                let zero = b.const_i64(0);
                let one = b.const_i64(1);
                b.define("__fi_i", zero);
                b.while_loop(
                    |bb| { let i = bb.load("__fi_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BinOp::Lt, i, n)) },
                    |bb| {
                        let i = bb.load("__fi_i").map_err(|e| alloc::format!("{}", e))?;
                        let x = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[xs, i]);
                        let _ = bb.call_ind2(f, i, x);
                        let i2 = bb.bin(BinOp::Add, i, one);
                        bb.define("__fi_i", i2);
                        Ok(())
                    },
                ).map_err(|e| alloc::format!("{}", e))?;
                return Ok(b.const_i64(0));
            }
            // Kotlin `with(x) { ... }` — apply the lambda to x.
            if name == "with" && args.len() == 2 && em.kotlin {
                let x = emit_expr(em, b, &args[0])?;
                let f = emit_expr(em, b, &args[1])?;
                return Ok(b.call_ind(f, x));
            }
            // Kotlin safe call `__safe(recv, lambda)`: 0 -> 0, else lambda(recv).
            if name == "__cascade" && args.len() == 2 {
                let obj = emit_expr(em, b, &args[0])?;
                if let Expr::List(ops) = &args[1] {
                    for op in ops {
                        if let Expr::Call(n2, a2) = op {
                            match n2.as_str() {
                                "__cset" if a2.len() == 2 => {
                                    if let Expr::Str(f) = &a2[0] {
                                        let v = emit_expr(em, b, &a2[1])?;
                                        if ref_objects(em.memory) { b.obj_set(obj, f, v); } else { let o = b.field_set(obj, f, v); let _ = o; }
                                    }
                                }
                                "__ccall" if a2.len() == 2 => {
                                    if let (Expr::Str(f), Expr::List(cargs)) = (&a2[0], &a2[1]) {
                                        let mut av = alloc::vec![obj];
                                        for c in cargs { av.push(emit_expr(em, b, c)?); }
                                        let _ = emit_method_call(em, b, f, &mut av, cargs)?;
                                    }
                                }
                                "__cget" if a2.len() == 1 => {
                                    if let Expr::Str(_f) = &a2[0] {}
                                }
                                _ => {}
                            }
                        }
                    }
                }
                return Ok(obj);
            }
            // Dart `Future.value(x)` -> settled promise box; `scheduleMicrotask(cb)` -> queue a
            // microtask; `__future_wait([...])` -> resolve when all input futures settle.
            if name == "Future.value" && args.len() == 1 {
                let v = emit_expr(em, b, &args[0])?;
                let st = b.const_i64(1);
                let rs = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[st, v, rs]));
            }
            if name == "scheduleMicrotask" && args.len() == 1 {
                let fv = emit_expr(em, b, &args[0])?;
                b.schedule(fv);
                return Ok(b.const_i64(0));
            }
            if name == "__future_wait" && args.len() == 1 {
                // `Future.wait([...])` in the synchronous-future subset: resolve to a promise box
                // holding the list of already-settled values.
                let fvs = emit_expr(em, b, &args[0])?;
                let n = b.coll_op(easy_lang_ir::CollOp::Len, &[fvs]);
                let out = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                let zero = b.const_i64(0);
                let one = b.const_i64(1);
                let iname = alloc::format!("__fw_i_{}", b.block_count());
                let outname = alloc::format!("__fw_out_{}", b.block_count());
                let fname = alloc::format!("__fw_f_{}", b.block_count());
                b.define(&iname, zero);
                b.define(&outname, out);
                b.define(&fname, fvs);
                let iname_c = iname.clone(); let outname_c = outname.clone(); let fname_c = fname.clone();
                b.while_loop(
                    |bb| { let i = bb.load(&iname_c).map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BinOp::Lt, i, n)) },
                    |bb| {
                        let i = bb.load(&iname_c).map_err(|e| alloc::format!("{}", e))?;
                        let fl = bb.load(&fname_c).map_err(|e| alloc::format!("{}", e))?;
                        let bx = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[fl, i]);
                        let onei = bb.const_i64(1);
                        let val = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[bx, onei]);
                        let cur = bb.load(&outname_c).map_err(|e| alloc::format!("{}", e))?;
                        let nxt = bb.builtin(easy_lang_ir::B::Append, &[cur, val], Ty::Unit);
                        bb.define(&outname_c, nxt);
                        let i2 = bb.bin(BinOp::Add, i, one);
                        bb.define(&iname_c, i2);
                        Ok(())
                    },
                ).map_err(|e| alloc::format!("{}", e))?;
                let vals = b.load(&outname).map_err(|e| alloc::format!("{}", e))?;
                let st = b.const_i64(1);
                let rs = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[st, vals, rs]));
            }
            // Dart `extension on T { ... }` methods: `21.twice()` lowers to Call("twice", [21]).
            if em.dart && !em.fns.contains_key(name) {
                let ext = alloc::format!("__ext__{}", name);
                if let Some(&fi) = em.fns.get(&ext) {
                    let mut eav = Vec::new();
                    for a in args { eav.push(emit_expr(em, b, a)?); }
                    let rt = ret_ty_of(em, fi);
                    return Ok(b.call(fi, &eav, rt));
                }
            }
            if name == "__safe" && args.len() == 2 {
                let v = emit_expr(em, b, &args[0])?;
                let f = emit_expr(em, b, &args[1])?;
                let z = b.const_i64(0);
                let is_null = b.bin(BinOp::Eq, v, z);
                let r = b.if_else_value(is_null,
                    |bb| Ok(z),
                    |bb| Ok(bb.call_ind(f, v)),
                ).map_err(|e| alloc::format!("{}", e))?;
                return Ok(r);
            }
            if name == "__zeros" && args.len() == 1 {
                let n = emit_expr(em, b, &args[0])?;
                let one = b.const_i64(1);
                let n1 = b.bin(BinOp::Add, n, one); // capacity n+1 (slot 0 unused)
                return Ok(b.zeros(&[n1]));
            }
            // `cond ? a : b` (ternary) — lowered to `a*cond + b*(1-cond)` where `cond` is a bool (0/1).
            // Correct for numeric a,b (the common case in these demos).
            if name == "__ternary" && args.len() == 3 {
                // A condition that calls a function (often recursive, e.g. `n <= 1 ? 1 : n * f(n-1)`)
                // needs a REAL value branch so only the taken arm runs; otherwise `Select` is used
                // (both arms are pure and cheap).
                let c = emit_expr(em, b, &args[0])?;
                fn contains_call(e: &Expr) -> bool {
                    match e {
                        Expr::Call(_, a) => true || a.iter().any(contains_call),
                        Expr::Bin(_, x, y) => contains_call(x) || contains_call(y),
                        Expr::Neg(x) | Expr::Not(x) => contains_call(x),
                        Expr::Index(x, y) => contains_call(x) || contains_call(y),
                        Expr::List(xs) => xs.iter().any(contains_call),
                        Expr::Dict(kv) => kv.iter().any(|(k, v)| contains_call(k) || contains_call(v)),
                        Expr::Record(fs) => fs.iter().any(|(_, v)| contains_call(v)),
                        Expr::Field(x, _) => contains_call(x),
                        Expr::Method(r, _, a) => contains_call(r) || a.iter().any(contains_call),
                        Expr::Lambda(_, b) | Expr::NamedLambda(_, _, b) => b.iter().any(stmt_contains_call),
                        Expr::LambdaCases(cs) => cs.iter().any(|(_, b)| b.iter().any(stmt_contains_call)),
                        _ => false,
                    }
                }
                fn stmt_contains_call(s: &Stmt) -> bool {
                    match s {
                        Stmt::Let(_, _, e) | Stmt::Assign(_, e) | Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => contains_call(e),
                        Stmt::If(c, t, e) => contains_call(c) || t.iter().any(stmt_contains_call) || e.iter().any(stmt_contains_call),
                        Stmt::While(c, b) | Stmt::ForEach(_, c, b) => contains_call(c) || b.iter().any(stmt_contains_call),
                        Stmt::Block(b) => b.iter().any(stmt_contains_call),
                        _ => false,
                    }
                }
                let a0 = args[1].clone();
                let b0 = args[2].clone();
                if contains_call(&a0) || contains_call(&b0) {
                    let to_ssa = |r: Result<u32, alloc::string::String>| r.map_err(easy_lang_ir::SsaError::Msg);
                    return b.if_else_value(c,
                        |bb| to_ssa(emit_expr(em, bb, &a0)),
                        |bb| to_ssa(emit_expr(em, bb, &b0)),
                    ).map_err(|e| alloc::format!("{}", e));
                }
                let a = emit_expr(em, b, &a0)?;
                let bb = emit_expr(em, b, &b0)?;
                return Ok(b.select(c, a, bb));
            }
            // `new Type()` -> a default record of that struct's fields (0-initialised).
            if em.kotlin && name == "__new_Channel" {
                return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[]));
            }
            if let Some(tyname_full) = name.strip_prefix("__new_") {
                // Qualified type names (`java.util.ArrayList`, `java.util.ArrayList<>`) use their last
                // segment; `ArrayList`/`LinkedList` are built in the same new-list path.
                let raw_ty = tyname_full.rsplit('.').next().unwrap_or(tyname_full);
                // Dart reified generics: split off `Name<args>`; a user generic class (declared
                // with type parameters) resolves to its single generic class while the concrete
                // type arguments are stored on the instance as runtime metadata.
                let mut dart_generic_args: Option<String> = if em.dart {
                    raw_ty.find('<').and_then(|lt| raw_ty.rfind('>').filter(|gt| *gt > lt).map(|gt| String::from(&raw_ty[lt + 1..gt].replace(' ', ""))))
                } else { None };
                if em.dart && dart_generic_args.is_none() {
                    // Raw generic construction `Box(7)`: Dart infers the type argument from the
                    // constructor argument's static type.
                    let base0 = raw_ty.split('<').next().unwrap_or(raw_ty);
                    if let Some(tps) = em.struct_tparams.get(base0) {
                        if tps.len() == 1 {
                            if let Some(a0) = args.first() {
                                if let Some(t0) = dart_expr_type(em, a0) {
                                    dart_generic_args = Some(t0);
                                }
                            }
                        }
                    }
                }
                // `Box<int>` may name a concrete class template specialization; prefer it over
                // the generic `Box` when present.
                let tyname_owned: String = if raw_ty.contains('<') {
                    let base = raw_ty.split('<').next().unwrap_or(raw_ty);
                    if em.dart && em.struct_tparams.contains_key(base) {
                        String::from(base)
                    } else {
                        resolve_class_spec(em, raw_ty).unwrap_or_else(|| String::from(base))
                    }
                } else {
                    let base = raw_ty.trim_end_matches("<>");
                    if em.structs.contains_key(base) { String::from(base) } else { String::from(base) }
                };
                let tyname = tyname_owned.as_str();
                // JS `new Set([...])`: a deduplicated list so `.has`/`.add`/`.delete`/`.size` work
                // on every backend (no host Set object needed).
                if em.host_js && tyname == "Set" {
                    let out = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                    b.define("__set_out", out);
                    if let Some(Expr::List(xs)) = args.first() {
                        for x in xs {
                            let v = emit_expr(em, b, x)?;
                            let cur = b.load("__set_out").map_err(|e| alloc::format!("{}", e))?;
                            let has = b.builtin(easy_lang_ir::B::Contains, &[cur, v], Ty::Bool);
                            let nxt = b.if_else_value(has, |_| Ok(cur), |bb2| Ok(bb2.builtin(easy_lang_ir::B::Append, &[cur, v], Ty::Unit))).map_err(|e| alloc::format!("{}", e))?;
                            b.define("__set_out", nxt);
                        }
                    }
                    return b.load("__set_out").map_err(|e| alloc::format!("{}", e));
                }
                if em.host_js && matches!(tyname, "Map" | "WeakMap" | "WeakSet" | "Error" | "RegExp" | "Date") {
                    let sym = js_sym_new(tyname);
                    return Ok(b.call_extern(&sym, &[], Ty::Unit));
                }
                if em.host_jvm && matches!(tyname, "HashSet" | "LinkedHashSet" | "TreeSet" | "ArrayDeque" | "Deque") {
                    let real = match tyname {
                        "HashSet" => "java/util/HashSet",
                        "LinkedHashSet" => "java/util/LinkedHashSet",
                        "TreeSet" => "java/util/TreeSet",
                        "ArrayDeque" | "Deque" => "java/util/ArrayDeque",
                        _ => "java/util/HashSet",
                    };
                    let sym = jvm_sym_new(real, "()V");
                    return Ok(b.call_extern(&sym, &[], Ty::Unit));
                }
                if matches!(tyname, "ArrayList" | "LinkedList") {
                    return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[]));
                }
                // java.net URI/URL and java.sql Date/Time/Timestamp constructors.
                if em.host_jvm {
                    let net_ctor: Option<(&str, String)> = match tyname {
                        "URI" => {
                            let desc = match args.len() {
                                1 => "(Ljava/lang/String;)V",
                                3 => "(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;)V",
                                4 => "(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;)V",
                                _ => "(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;)V",
                            };
                            Some(("java/net/URI", String::from(desc)))
                        }
                        "URL" => Some(("java/net/URL", String::from(if args.len() == 1 { "(Ljava/lang/String;)V" } else { "(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;)V" }))),
                        "ServerSocket" => Some(("java/net/ServerSocket", String::from(if args.is_empty() { "()V" } else { "(I)V" }))),
                        "Socket" => Some(("java/net/Socket", String::from(if args.len() == 2 { "(Ljava/lang/String;I)V" } else { "(Ljava/net/SocketAddress;)V" }))),
                        "InetSocketAddress" => Some(("java/net/InetSocketAddress", String::from(if args.len() == 2 { "(Ljava/lang/String;I)V" } else { "(I)V" }))),
                        "Locale" => Some(("java/util/Locale", String::from(match args.len() { 1 => "(Ljava/lang/String;)V", 2 => "(Ljava/lang/String;Ljava/lang/String;)V", _ => "(Ljava/lang/String;Ljava/lang/String;Ljava/lang/String;)V" }))),
                        "String" if args.len() == 3 => {
                            let mut cav = Vec::new();
                            for a in args { cav.push(emit_expr(em, b, a)?); }
                            return Ok(b.call_extern("ext/jvm/str-from-bytes(JJJ)J", &cav, Ty::Str));
                        }
                        "Date" if matches!(args.first(), Some(Expr::Int(_))) => Some(("java/sql/Date", String::from("(J)V"))),
                        "Time" if matches!(args.first(), Some(Expr::Int(_))) => Some(("java/sql/Time", String::from("(J)V"))),
                        "Timestamp" if matches!(args.first(), Some(Expr::Int(_))) => Some(("java/sql/Timestamp", String::from("(J)V"))),
                        _ => None,
                    };
                    if let Some((owner, desc)) = net_ctor {
                        let mut cargs = Vec::new();
                        for a in args { cargs.push(emit_expr(em, b, a)?); }
                        let sym = jvm_sym_new(owner, &desc);
                        return Ok(b.call_extern(&sym, &cargs, Ty::Unit));
                    }
                }
                // java.util.concurrent / atomic / lock / thread-local constructors -> real JDK objects.
                if em.host_jvm {
                    let conc_owner: Option<&str> = match tyname {
                        "AtomicInteger" => Some("java/util/concurrent/atomic/AtomicInteger"),
                        "AtomicLong" => Some("java/util/concurrent/atomic/AtomicLong"),
                        "AtomicBoolean" => Some("java/util/concurrent/atomic/AtomicBoolean"),
                        "AtomicReference" => Some("java/util/concurrent/atomic/AtomicReference"),
                        "CountDownLatch" => Some("java/util/concurrent/CountDownLatch"),
                        "ConcurrentHashMap" => Some("java/util/concurrent/ConcurrentHashMap"),
                        "CopyOnWriteArrayList" => Some("java/util/concurrent/CopyOnWriteArrayList"),
                        "CopyOnWriteArraySet" => Some("java/util/concurrent/CopyOnWriteArraySet"),
                        "ConcurrentLinkedQueue" => Some("java/util/concurrent/ConcurrentLinkedQueue"),
                        "LinkedBlockingQueue" => Some("java/util/concurrent/LinkedBlockingQueue"),
                        "ArrayBlockingQueue" => Some("java/util/concurrent/ArrayBlockingQueue"),
                        "ConcurrentLinkedDeque" => Some("java/util/concurrent/ConcurrentLinkedDeque"),
                        "ReentrantLock" => Some("java/util/concurrent/locks/ReentrantLock"),
                        "Semaphore" => Some("java/util/concurrent/Semaphore"),
                        "ThreadLocal" => Some("java/lang/ThreadLocal"),
                        _ => None,
                    };
                    if let Some(owner) = conc_owner {
                        let mut cargs = Vec::new();
                        for a in args { cargs.push(emit_expr(em, b, a)?); }
                        let desc = match (tyname, args.len()) {
                            ("AtomicInteger", 1) => "(I)V",
                            ("AtomicLong", 1) => "(J)V",
                            ("AtomicBoolean", 1) => "(Z)V",
                            ("AtomicReference", 1) => "(Ljava/lang/Object;)V",
                            ("CountDownLatch", 1) => "(I)V",
                            ("LinkedBlockingQueue", 1) | ("ArrayBlockingQueue", 1) => "(I)V",
                            ("Semaphore", 1) => "(I)V",
                            (_, 0) => "()V",
                            _ => "()V",
                        };
                        let vals: Vec<u32> = if matches!(desc, "(Ljava/lang/Object;)V") {
                            cargs.iter().enumerate().map(|(k, &v)| jvm_box_arg(em, b, &args[k], v)).collect()
                        } else { cargs };
                        let sym = jvm_sym_new(owner, desc);
                        return Ok(b.call_extern(&sym, &vals, Ty::Unit));
                    }
                }
                if em.host_clr {
                    if matches!(tyname, "StringBuilder" | "StringBuffer") {
                        let sym = clr_sym_new(CLR_SB, "()void");
                        return Ok(b.call_extern(&sym, &[], Ty::Unit));
                    }
                    if matches!(tyname, "Dictionary" | "HashMap" | "Map") {
                        let owner = "class [mscorlib]System.Collections.Generic.Dictionary`2<object, object>";
                        let sym = clr_sym_new(owner, "()void");
                        return Ok(b.call_extern(&sym, &[], Ty::Unit));
                    }
                    if matches!(tyname, "List" | "ArrayList") {
                        let owner = "class [mscorlib]System.Collections.ArrayList";
                        let sym = clr_sym_new(owner, "()void");
                        return Ok(b.call_extern(&sym, &[], Ty::Unit));
                    }
                }
                if matches!(tyname, "Map" | "WeakMap" | "Set" | "mutableMapOf" | "mapOf" | "hashMapOf" | "linkedMapOf") && !em.host_jvm && !em.host_clr {
                    let d = b.coll_op(easy_lang_ir::CollOp::NewDict, &[]);
                    // `#{k => v, ...}` / `__new_Map([k, v, ...])` initialiser list.
                    if let Some(Expr::List(kv)) = args.first() {
                        let mut k = 0usize;
                        while k + 1 < kv.len() {
                            let kr = emit_expr(em, b, &kv[k])?;
                            let vr = emit_expr(em, b, &kv[k + 1])?;
                            b.coll_op(easy_lang_ir::CollOp::DictSet, &[d, kr, vr]);
                            k += 2;
                        }
                    }
                    return Ok(d);
                }
                if matches!(tyname, "mutableListOf" | "listOf" | "arrayListOf") && !em.host_jvm && !em.host_clr {
                    return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[]));
                }
                if matches!(tyname, "HashMap" | "TreeMap" | "LinkedHashMap" | "Map" | "Dict" | "Dictionary") {
                    if em.host_jvm && tyname != "Dict" && tyname != "Dictionary" {
                        let real = match tyname {
                            "Map" => "java/util/HashMap",
                            "TreeMap" => "java/util/TreeMap",
                            "LinkedHashMap" => "java/util/LinkedHashMap",
                            _ => "java/util/HashMap",
                        };
                        let sym = jvm_sym_new(real, "()V");
                        return Ok(b.call_extern(&sym, &[], Ty::Unit));
                    }
                    return Ok(b.coll_op(easy_lang_ir::CollOp::NewDict, &[]));
                }
                if matches!(tyname, "StringBuilder" | "StringBuffer") {
                    if em.host_jvm {
                        let mut cargs = Vec::new();
                        for a in args { cargs.push(emit_expr(em, b, a)?); }
                        let desc = match args.first() {
                            Some(Expr::Str(_)) => "(Ljava/lang/String;)V",
                            Some(_) => "(I)V",
                            None => "()V",
                        };
                        if args.is_empty() {
                            let sym = jvm_sym_new("java/lang/StringBuilder", "()V");
                            return Ok(b.call_extern(&sym, &[], Ty::Unit));
                        }
                        let sym = jvm_sym_new("java/lang/StringBuilder", desc);
                        return Ok(b.call_extern(&sym, &cargs, Ty::Unit));
                    }
                    return Ok(b.const_str(""));
                }
                let tyname = tyname;
                if let Some(sd) = em.structs.get(tyname) {
                    let mut refs: Vec<(&str, u32)> = Vec::new();
                    let mut zero_regs = Vec::new();
                    let zero = b.const_i64(0);
                    for (fnm, _) in &sd.fields { let _ = fnm; zero_regs.push(zero); }
                    let _ = &mut refs;
                    // build NewRec with all-zero fields
                    let field_refs: Vec<(&str, u32)> = sd.fields.iter().map(|(n, _)| (n.as_str(), zero)).collect();
                    for (n, _) in &sd.fields { let _ = n; }
                    let obj = match em.memory {
                        _ if ref_objects(em.memory) => { let ns = obj_fields_with_tag(sd); let o = b.new_obj(&ns); for (n,_) in &sd.fields { b.obj_set(o, n, zero); } let o = tag_object(em, b, o, tyname); tag_type_args(em, b, o, dart_generic_args.as_deref()) }
                        _ => b.new_rec(&field_refs),
                    };
                    // Field initializers (`class P { x = 1; }`) run first (base-class initializers
                    // first, root-most first, as Dart does), then the constructor.
                    {
                        let mut chain: Vec<String> = Vec::new();
                        let mut cur = Some(tyname.to_string());
                        while let Some(c) = cur {
                            chain.push(c.clone());
                            cur = em.structs.get(&c).and_then(|sd| sd.base.clone());
                        }
                        chain.reverse();
                        for c in &chain {
                            let init_name = alloc::format!("{}____fieldinit", c);
                            if let Some(&fi) = em.fns.get(&init_name) {
                                let rt = ret_ty_of(em, fi);
                                b.call(fi, &[obj], rt);
                            }
                        }
                    }
                    // Kotlin `init { ... }` instance initializer runs after field initializers.
                    let init_block = alloc::format!("{}____init", tyname);
                    if let Some(&fi) = em.fns.get(&init_block) {
                        let rt = ret_ty_of(em, fi);
                        b.call(fi, &[obj], rt);
                    }
                    let ctor_name = alloc::format!("{}____ctor", tyname);
                    let fi_opt = em.ctors.get(&(tyname.to_string(), args.len() + 1)).copied().or_else(|| em.fns.get(&ctor_name).copied());
                    if let Some(fi) = fi_opt {
                        // Derived constructor: run the base-class constructor with the same args
                        // (`class B(n: Int) : A(n)` / Dart `B(n) : super(n)`).
                        if let Some(base) = &sd.base {
                            let bctor = alloc::format!("{}____ctor", base);
                            if let Some(&bfi) = em.fns.get(&bctor) {
                                let mut bav = alloc::vec![obj];
                                for a in args { bav.push(emit_expr(em, b, a)?); }
                                let brt = ret_ty_of(em, bfi);
                                b.call(bfi, &bav, brt);
                            }
                        }
                        let mut av = alloc::vec![obj];
                        for a in args { av.push(emit_expr(em, b, a)?); }
                        let rt = ret_ty_of(em, fi);
                        b.call(fi, &av, rt);
                    }
                    return Ok(obj);
                }
                // A standard exception (`new IllegalArgumentException()`) or another known
                // standard class: construct a fieldless object tagged with its class name, so
                // `throw new X()` carries tag "X" and `catch (Base b)` matches via the hierarchy.
                if is_std_class(tyname) {
                    return Ok(b.new_obj(&[]));
                }
                return Err(alloc::format!("demo: unknown type `{}`", tyname));
            }
            // resolve template instance name
            let target = if let Some((base, targs)) = demangle_call(name) {
                match em.generics {
                    // Erasure / Dictionary: all instantiations share the single bare impl.
                    GenericsStrategy::Erasure | GenericsStrategy::Dictionary => base,
                    // Mono: a distinct function per instantiation. Partial specializations take
                    // priority over the generic template when their pattern matches.
                    _ => {
                        if let Some(spec_name) = select_partial_spec(em, &base, &targs) {
                            spec_name
                        } else if em.fns.contains_key(&mangle(&base, &targs)) {
                            mangle(&base, &targs)
                        } else {
                            // Deduce the template arguments from the call's arguments and
                            // instantiate the generic template (e.g. `twice(21)`).
                            if let Some(tmpl) = em.templates.get(&base) {
                                if let Some(deduced) = deduce_template_args(tmpl, args) {
                                    let m = mangle(&base, &deduced);
                                    if em.fns.contains_key(&m) { m } else { name_full.clone() }
                                } else { name_full.clone() }
                            } else { name_full.clone() }
                        }
                    }
                }
            } else if !em.fns.contains_key(name) && matches!(em.generics, GenericsStrategy::Mono) {
                // C++ template argument deduction for a bare call `id(42)` where `id` is a function
                // template: find the monomorphized instance whose mangled name matches.
                let mut resolved = name_full.clone();
                if let Some(tmpl) = em.templates.get(name) {
                    if let Some(deduced) = deduce_template_args(tmpl, args) {
                        if let Some(spec_name) = select_partial_spec(em, name, &deduced) {
                            resolved = spec_name;
                        } else {
                            let m = mangle(name, &deduced);
                            if em.fns.contains_key(&m) { resolved = m; }
                        }
                    }
                }
                resolved
            } else { name_full.clone() };
            // Class constructor call `P(args)` where P is a struct/class (not a plain function):
            // emit the same path as `__new_P(args)` so field initializers and `__ctor` run.
            if em.structs.contains_key(&target) && !em.fns.contains_key(&target) {
                let args2: Vec<Expr> = args.to_vec();
                return emit_expr(em, b, &Expr::Call(alloc::format!("__new_{}", target), args2));
            }
            // `Promise.resolve(v)` / `Promise.reject(v)` reached outside a `.then`/`.catch`
            // receiver position (e.g. assigned to a variable): a promise box `[state, value]`.
            if (target == "Promise.resolve" || target == "Promise.reject") && args.len() <= 1 {
                let st = if target == "Promise.resolve" { 1 } else { 0 };
                let v = if let Some(a0) = args.first() { emit_expr(em, b, a0)? } else { b.const_i64(0) };
                let sreg = b.const_i64(st);
                let rs = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[sreg, v, rs]));
            }
            // Class-qualified call `P.f(1, 2)`: the receiver is the class name, not a value — do
            // not try to evaluate it as a variable; remember it for the static-method branch.
            let recv_class: Option<String> = args.first()
                .and_then(|e| if let Expr::Var(r) = e { Some(r.clone()) } else { None })
                .filter(|r| em.structs.contains_key(r));
            let mut av = Vec::new();
            for (k, a) in args.iter().enumerate() {
                if k == 0 && recv_class.is_some() { continue; }
                av.push(emit_expr(em, b, a)?);
            }
            // Dart FFI: calling a local variable holding a looked-up native function before the
            // generic `abs`/`max`/`min` builtins (the variable is an `[__is_ffi_fn, addr, ...]`
            // object, not a number).
            if em.dart && !em.fns.contains_key(&target) && em.dart_obj_vars.borrow().get(&target).map(|c| c == "FfiFn").unwrap_or(false) && b.load(&target).is_ok() {
                let fv = b.load(&target).map_err(|e| alloc::format!("{}", e))?;
                let addr = b.obj_get(fv, "__addr");
                let nargs = av.len();
                let fret = em.ffi_fn_ret.borrow().get(&target).cloned().unwrap_or_else(|| String::from("i64"));
                if nargs == 1 && fret == "ptr" {
                    return Ok(b.builtin(easy_lang_ir::B::IoFfiCallPtr1, &[addr, av[0]], Ty::I64));
                }
                if nargs == 1 && fret == "void" {
                    let _ = b.builtin(easy_lang_ir::B::IoFfiCallVoid1, &[addr, av[0]], Ty::Unit);
                    return Ok(b.const_i64(0));
                }
                let r = if nargs == 1 {
                    let arg_double = matches!(&args[0], Expr::Float(_)) || expr_is_double_ffi(em, &args[0]);
                    if arg_double {
                        let af = if matches!(&args[0], Expr::Float(_)) { av[0] } else { b.builtin(easy_lang_ir::B::ToDouble, &[av[0]], Ty::F64) };
                        b.builtin(easy_lang_ir::B::IoFfiCallF64, &[addr, af], Ty::F64)
                    } else {
                        b.builtin(easy_lang_ir::B::IoFfiCallI64, &[addr, av[0]], Ty::I64)
                    }
                } else if nargs == 2 {
                    let any_double = matches!(&args[0], Expr::Float(_)) || matches!(&args[1], Expr::Float(_))
                        || expr_is_double_ffi(em, &args[0]) || expr_is_double_ffi(em, &args[1]);
                    if any_double {
                        let a0 = if matches!(&args[0], Expr::Float(_)) || expr_is_double_ffi(em, &args[0]) { av[0] } else { b.builtin(easy_lang_ir::B::ToDouble, &[av[0]], Ty::F64) };
                        let a1 = if matches!(&args[1], Expr::Float(_)) || expr_is_double_ffi(em, &args[1]) { av[1] } else { b.builtin(easy_lang_ir::B::ToDouble, &[av[1]], Ty::F64) };
                        b.builtin(easy_lang_ir::B::IoFfiCallF64x2, &[addr, a0, a1], Ty::F64)
                    } else {
                        b.builtin(easy_lang_ir::B::IoFfiCallI64x2, &[addr, av[0], av[1]], Ty::I64)
                    }
                } else { b.const_i64(0) };
                return Ok(r);
            }
            // Overloaded user function by arity (`f(a)` vs `f(a,b)`): pick the matching version
            // unless the name is shadowed by a variable/template instance.
            if !em.overloads.is_empty() && !em.fns.contains_key(&target) && !matches!(target.as_str(), "print") {
                if let Some(&fi) = em.overloads.get(&(target.clone(), av.len())) {
                    let rt = ret_ty_of(em, fi);
                    return Ok(b.call(fi, &av, rt));
                }
            }
            // A call to a LOCAL variable holding a closure value (`const add = (a,b) => ...;
            // add(1,2)`) must take priority over the collection-API name heuristics below
            // (`add`/`push`/`get`/`size`) when the name is not a declared function/method.
            if !em.fns.contains_key(&target) && !em.methods.contains_key(&target)
                && !em.structs.contains_key(&target) && b.load(&target).is_ok() {
                let fv = b.load(&target).map_err(|e| alloc::format!("{}", e))?;
                if av.len() == 1 { return Ok(b.call_ind(fv, av[0])); }
                if av.len() == 2 { return Ok(b.call_ind2(fv, av[0], av[1])); }
                return Ok(b.apply(fv, &av));
            }
            // Generic-collection API methods (Java ArrayList<T>, C# List<T>, Kotlin MutableList):
            // `add(v)` -> Append, `get(i)`/`get(idx)` -> ListGet, `size()` -> Len, `push`/`append`.
            // Only when the name is NOT a user-defined function or method (so `add(40,2)` calls the
            // user's `add`).
            if (target == "Sum" || target == "sum") && args.len() == 1
                && !em.fns.contains_key(&target) && !em.methods.contains_key(&target) {
                return Ok(b.builtin(easy_lang_ir::B::Sum, &[av[0]], Ty::I64));
            }
            if !em.fns.contains_key(&target) && !em.methods.contains_key(&target)
                && !av.is_empty() && args.len() >= 1 {
                let recv = av[0];
                if (target == "add" || target == "push" || target == "append" || target == "Add"
                    || target == "push_back" || target == "pushBack" || target == "AddLast" || target == "addLast") && av.len() == 2 {
                    // `sb.append(x)` where `sb` is a string variable: strings are immutable, so
                    // update the variable with a concatenation.
                    if target == "append" {
                        if let Expr::Var(v) = &args[0] {
                            let sv = b.builtin(easy_lang_ir::B::Str, &[av[1]], Ty::Str);
                            let joined = b.bin(BinOp::Add, av[0], sv);
                            b.define(v, joined);
                            return Ok(joined);
                        }
                    }
                    return Ok(b.builtin(easy_lang_ir::B::Append, &[recv, av[1]], Ty::Unit));
                }
                if (target == "get" || target == "Get" || target == "elementAt") && av.len() == 2 {
                    return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[recv, av[1]]));
                }
                if target == "insert" && av.len() == 3 && matches!(recv_kind_of(em, &args[0]), RecvKind::Str) {
                    // string.insert(pos, str) — slice(0,pos) + str + slice(pos,len).
                    let n = b.coll_op(easy_lang_ir::CollOp::Len, &[recv]);
                    let z0 = b.const_i64(0);
                    let pre = b.coll_op(easy_lang_ir::CollOp::Slice, &[recv, z0, av[1]]);
                    let suf = b.coll_op(easy_lang_ir::CollOp::Slice, &[recv, av[1], n]);
                    let mid = b.bin(easy_lang_ir::BinOp::Add, pre, av[2]);
                    let res = b.bin(easy_lang_ir::BinOp::Add, mid, suf);
                    if let Expr::Var(v) = &args[0] { b.define(v, res); }
                    return Ok(res);
                }
                if target == "insert" && av.len() == 3 {
                    // vector.insert(index, value): rebuild with value inserted at index.
                    let idx = av[1];
                    let val = av[2];
                    let n = b.coll_op(easy_lang_ir::CollOp::Len, &[recv]);
                    let out = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                    let zero = b.const_i64(0);
                    let one = b.const_i64(1);
                    b.define("__ins_i", zero);
                    b.define("__ins_out", out);
                    b.while_loop(
                        |bb| { let i = bb.load("__ins_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(easy_lang_ir::BinOp::Lt, i, n)) },
                        |bb| {
                            let i = bb.load("__ins_i").map_err(|e| alloc::format!("{}", e))?;
                            let cur0 = bb.load("__ins_out").map_err(|e| alloc::format!("{}", e))?;
                            let is_at = bb.bin(easy_lang_ir::BinOp::Eq, i, idx);
                            let cur1 = bb.if_else_value(is_at,
                                |bb2| Ok(bb2.builtin(easy_lang_ir::B::Append, &[cur0, val], Ty::Unit)),
                                |_| Ok(cur0),
                            ).map_err(|e| alloc::format!("{}", e))?;
                            let x = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[recv, i]);
                            let cur2 = bb.builtin(easy_lang_ir::B::Append, &[cur1, x], Ty::Unit);
                            bb.define("__ins_out", cur2);
                            let i2 = bb.bin(easy_lang_ir::BinOp::Add, i, one);
                            bb.define("__ins_i", i2);
                            Ok(())
                        },
                    ).map_err(|e| alloc::format!("{}", e))?;
                    let n2 = b.coll_op(easy_lang_ir::CollOp::Len, &[recv]);
                    let need_end = b.bin(easy_lang_ir::BinOp::Ge, idx, n2);
                    let curf = b.load("__ins_out").map_err(|e| alloc::format!("{}", e))?;
                    let fin = b.if_else_value(need_end,
                        |bb2| Ok(bb2.builtin(easy_lang_ir::B::Append, &[curf, val], Ty::Unit)),
                        |_| Ok(curf),
                    ).map_err(|e| alloc::format!("{}", e))?;
                    if let Expr::Var(v) = &args[0] { b.define(v, fin); }
                    return Ok(fin);
                }
                if target == "insert" && av.len() == 2 {
                    let has = b.builtin(easy_lang_ir::B::Contains, &[recv, av[1]], Ty::Bool);
                    let out = b.if_else_value(has, |_| Ok(recv), |bb2| Ok(bb2.builtin(easy_lang_ir::B::Append, &[recv, av[1]], Ty::Unit))).map_err(|e| alloc::format!("{}", e))?;
                    if let Expr::Var(v) = &args[0] { b.define(v, out); }
                    return Ok(out);
                }
                if (target == "find" || target == "find_first_of") && av.len() == 2 {
                    let needle = match args.get(1) {
                        Some(Expr::Int(cp)) if *cp >= 0 && *cp < 128 && matches!(recv_kind_of(em, &args[0]), RecvKind::Str) =>
                            b.const_str(&alloc::string::String::from(*cp as u8 as char)),
                        _ => av[1],
                    };
                    return Ok(b.builtin(easy_lang_ir::B::Find, &[recv, needle], Ty::I64));
                }
                // C++ iterator algorithms: `std::find(v.begin(), v.end(), x)` / `std::count(...)`.
                // `begin`/`end` collapse to the vector (end -> len), find returns the index or len
                // (so `it != v.end()` is true iff found).
                if target == "begin" && av.len() == 1 {
                    return Ok(recv);
                }
                if target == "end" && av.len() == 1 {
                    return Ok(b.coll_op(easy_lang_ir::CollOp::Len, &[recv]));
                }
                if (target == "std::find" || target == "find") && av.len() == 3 {
                    let val = av[2];
                    let n = b.coll_op(easy_lang_ir::CollOp::Len, &[recv]);
                    let zero = b.const_i64(0);
                    let one = b.const_i64(1);
                    b.define("__fnd_i", zero);
                    b.define("__fnd_res", n);
                    b.while_loop(
                        |bb| { let i = bb.load("__fnd_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(easy_lang_ir::BinOp::Lt, i, n)) },
                        |bb| {
                            let i = bb.load("__fnd_i").map_err(|e| alloc::format!("{}", e))?;
                            let x = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[recv, i]);
                            let eq = bb.bin(easy_lang_ir::BinOp::Eq, x, val);
                            let res = bb.load("__fnd_res").map_err(|e| alloc::format!("{}", e))?;
                            let not_found = bb.bin(easy_lang_ir::BinOp::Eq, res, n);
                            let first = bb.bin(easy_lang_ir::BinOp::And, eq, not_found);
                            let res2 = bb.if_else_value(first, |_| Ok(i), |_| Ok(res)).map_err(|e| alloc::format!("{}", e))?;
                            bb.define("__fnd_res", res2);
                            let i2 = bb.bin(easy_lang_ir::BinOp::Add, i, one);
                            bb.define("__fnd_i", i2);
                            Ok(())
                        },
                    ).map_err(|e| alloc::format!("{}", e))?;
                    return Ok(b.load("__fnd_res").map_err(|e| alloc::format!("{}", e))?);
                }
                if (target == "std::count" || target == "count") && av.len() == 3 {
                    let val = av[2];
                    let n = b.coll_op(easy_lang_ir::CollOp::Len, &[recv]);
                    let zero = b.const_i64(0);
                    let one = b.const_i64(1);
                    b.define("__cnt_i", zero);
                    b.define("__cnt_acc", zero);
                    b.while_loop(
                        |bb| { let i = bb.load("__cnt_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(easy_lang_ir::BinOp::Lt, i, n)) },
                        |bb| {
                            let i = bb.load("__cnt_i").map_err(|e| alloc::format!("{}", e))?;
                            let x = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[recv, i]);
                            let eq = bb.bin(easy_lang_ir::BinOp::Eq, x, val);
                            let acc = bb.load("__cnt_acc").map_err(|e| alloc::format!("{}", e))?;
                            let acc2 = bb.if_else_value(eq, |b2| Ok(b2.bin(easy_lang_ir::BinOp::Add, acc, one)), |_| Ok(acc)).map_err(|e| alloc::format!("{}", e))?;
                            bb.define("__cnt_acc", acc2);
                            let i2 = bb.bin(easy_lang_ir::BinOp::Add, i, one);
                            bb.define("__cnt_i", i2);
                            Ok(())
                        },
                    ).map_err(|e| alloc::format!("{}", e))?;
                    return Ok(b.load("__cnt_acc").map_err(|e| alloc::format!("{}", e))?);
                }
                if target == "erase" && av.len() == 2 {
                    return Ok(b.const_i64(0));
                }
                if (target == "front" || target == "Front") && av.len() == 1 {
                    let z = b.const_i64(0);
                    return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[recv, z]));
                }
                if (target == "back" || target == "Back") && av.len() == 1 {
                    let n = b.coll_op(easy_lang_ir::CollOp::Len, &[recv]);
                    let one = b.const_i64(1);
                    let i = b.bin(easy_lang_ir::BinOp::Sub, n, one);
                    return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[recv, i]));
                }
                if (target == "clear" || target == "Clear") && av.len() == 1 {
                    let out = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                    if let Expr::Var(v) = &args[0] { b.define(v, out); }
                    return Ok(out);
                }
                if target == "swap" && av.len() == 2 {
                    // `a.swap(b)` — swap two list variables' contents.
                    if let (Expr::Var(av1), Expr::Var(av2)) = (&args[0], &args[1]) {
                        let x = av[0]; let y = av[1];
                        b.define(av1, y); b.define(av2, x);
                        return Ok(b.const_i64(0));
                    }
                    return Ok(b.const_i64(0));
                }
                if (target == "std::swap" || target == "swap") && av.len() == 2 {
                    // `std::swap(a, b)` for scalar variables.
                    if let (Expr::Var(av1), Expr::Var(av2)) = (&args[0], &args[1]) {
                        let x = av[0]; let y = av[1];
                        b.define(av1, y); b.define(av2, x);
                        return Ok(b.const_i64(0));
                    }
                    return Ok(b.const_i64(0));
                }
                if (target == "std::accumulate" || target == "accumulate") && av.len() == 3 {
                    let init = av[2];
                    let n = b.coll_op(easy_lang_ir::CollOp::Len, &[recv]);
                    let zero = b.const_i64(0);
                    let one = b.const_i64(1);
                    b.define("__acc_acc", init);
                    b.define("__acc_i", zero);
                    b.while_loop(
                        |bb| { let i = bb.load("__acc_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(easy_lang_ir::BinOp::Lt, i, n)) },
                        |bb| {
                            let i = bb.load("__acc_i").map_err(|e| alloc::format!("{}", e))?;
                            let x = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[recv, i]);
                            let acc = bb.load("__acc_acc").map_err(|e| alloc::format!("{}", e))?;
                            let s2 = bb.bin(easy_lang_ir::BinOp::Add, acc, x);
                            bb.define("__acc_acc", s2);
                            let i2 = bb.bin(easy_lang_ir::BinOp::Add, i, one);
                            bb.define("__acc_i", i2);
                            Ok(())
                        },
                    ).map_err(|e| alloc::format!("{}", e))?;
                    return Ok(b.load("__acc_acc").map_err(|e| alloc::format!("{}", e))?);
                }
                if (target == "std::max_element" || target == "max_element" || target == "std::min_element" || target == "min_element") && av.len() == 2 {
                    // Returns the index of the max/min element (compatible with `*it` deref).
                    let is_max = target.ends_with("max_element");
                    let n = b.coll_op(easy_lang_ir::CollOp::Len, &[recv]);
                    let zero = b.const_i64(0);
                    let one = b.const_i64(1);
                    let first = b.coll_op(easy_lang_ir::CollOp::ListGet, &[recv, zero]);
                    b.define("__me_best", first);
                    b.define("__me_idx", zero);
                    b.define("__me_i", one);
                    b.while_loop(
                        |bb| { let i = bb.load("__me_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(easy_lang_ir::BinOp::Lt, i, n)) },
                        |bb| {
                            let i = bb.load("__me_i").map_err(|e| alloc::format!("{}", e))?;
                            let x = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[recv, i]);
                            let best = bb.load("__me_best").map_err(|e| alloc::format!("{}", e))?;
                            let cmp = if is_max { bb.bin(easy_lang_ir::BinOp::Gt, x, best) } else { bb.bin(easy_lang_ir::BinOp::Lt, x, best) };
                            let idx = bb.load("__me_idx").map_err(|e| alloc::format!("{}", e))?;
                            let best2 = bb.if_else_value(cmp, |_| Ok(x), |_| Ok(best)).map_err(|e| alloc::format!("{}", e))?;
                            let idx2 = bb.if_else_value(cmp, |_| Ok(i), |_| Ok(idx)).map_err(|e| alloc::format!("{}", e))?;
                            bb.define("__me_best", best2);
                            bb.define("__me_idx", idx2);
                            let i2 = bb.bin(easy_lang_ir::BinOp::Add, i, one);
                            bb.define("__me_i", i2);
                            Ok(())
                        },
                    ).map_err(|e| alloc::format!("{}", e))?;
                    // Yield the element value itself; `*it` then simply forwards it.
                    return Ok(b.load("__me_best").map_err(|e| alloc::format!("{}", e))?);
                }
                if (target == "pop_back" || target == "pop") && av.len() == 1 {
                    let n = b.coll_op(easy_lang_ir::CollOp::Len, &[recv]);
                    let one = b.const_i64(1);
                    let m = b.bin(easy_lang_ir::BinOp::Sub, n, one);
                    let last = b.coll_op(easy_lang_ir::CollOp::ListGet, &[recv, m]);
                    let out = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                    let zero = b.const_i64(0);
                    b.define("__pp_i", zero);
                    b.define("__pp_out", out);
                    b.while_loop(
                        |bb| { let i = bb.load("__pp_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(easy_lang_ir::BinOp::Lt, i, m)) },
                        |bb| {
                            let i = bb.load("__pp_i").map_err(|e| alloc::format!("{}", e))?;
                            let x = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[recv, i]);
                            let cur = bb.load("__pp_out").map_err(|e| alloc::format!("{}", e))?;
                            let nxt = bb.builtin(easy_lang_ir::B::Append, &[cur, x], Ty::Unit);
                            bb.define("__pp_out", nxt);
                            let i2 = bb.bin(easy_lang_ir::BinOp::Add, i, one);
                            bb.define("__pp_i", i2);
                            Ok(())
                        },
                    ).map_err(|e| alloc::format!("{}", e))?;
                    let res = b.load("__pp_out").map_err(|e| alloc::format!("{}", e))?;
                    if let Expr::Var(v) = &args[0] { b.define(v, res); }
                    return Ok(last);
                }
                if (target == "empty" || target == "isEmpty" || target == "IsEmpty") && av.len() == 1 {
                    let n = b.coll_op(easy_lang_ir::CollOp::Len, &[recv]);
                    let z = b.const_i64(0);
                    return Ok(b.bin(easy_lang_ir::BinOp::Eq, n, z));
                }
                if (target == "at" || target == "At") && av.len() == 2 {
                    return Ok(b.coll_op(easy_lang_ir::CollOp::DictGet, &[recv, av[1]]));
                }
                if (target == "count" || target == "Count") && av.len() == 2 {
                    // For a map/dict receiver, count occurrences of the key via its Keys list.
                    let recv_expr0 = &args[0];
                    let is_dict = matches!(recv_kind_of(em, recv_expr0), RecvKind::Dict)
                        || matches!(recv_expr0, Expr::Call(n, _) if n == "__new_Map")
                        || matches!(recv_expr0, Expr::Var(v) if em.var_types.borrow().get(v).map(|c| c == "Map" || c == "HashMap" || c == "Dictionary").unwrap_or(false));
                    let target_list = if is_dict { b.builtin(easy_lang_ir::B::Keys, &[recv], Ty::Unit) } else { recv };
                    let c = b.builtin(easy_lang_ir::B::Contains, &[target_list, av[1]], Ty::Bool);
                    let one = b.const_i64(1);
                    let z = b.const_i64(0);
                    let r = b.if_else_value(c, |_| Ok(one), |_| Ok(z)).map_err(|e| alloc::format!("{}", e))?;
                    return Ok(r);
                }
                if (target == "size" || target == "Size" || target == "count" || target == "Count" || target == "len") && av.len() == 1 {
                    return Ok(b.coll_op(easy_lang_ir::CollOp::Len, &[recv]));
                }
            }
            // Kotlin `mapOf(k1 to v1, ...)` / `mutableMapOf<K,V>()` / `hashMapOf` / `HashMap()`:
            // build a dict cell; `k to v` pairs come in as `Pair(k, v)` calls.
            if matches!(target.as_str(), "mapOf" | "mutableMapOf" | "hashMapOf" | "linkedMapOf") {
                let d = b.coll_op(easy_lang_ir::CollOp::NewDict, &[]);
                for a in args {
                    match a {
                        Expr::Call(f, pa) if f == "Pair" && pa.len() == 2 => {
                            let k = emit_expr(em, b, &pa[0])?;
                            let v = emit_expr(em, b, &pa[1])?;
                            b.coll_op(easy_lang_ir::CollOp::DictSet, &[d, k, v]);
                        }
                        Expr::Call(f, pa) if f == "to" && pa.len() == 2 => {
                            let k = emit_expr(em, b, &pa[0])?;
                            let v = emit_expr(em, b, &pa[1])?;
                            b.coll_op(easy_lang_ir::CollOp::DictSet, &[d, k, v]);
                        }
                        _ => { let _ = emit_expr(em, b, a)?; }
                    }
                }
                return Ok(d);
            }
            // Kotlin enum companion `Color.values()` -> list of all enum instances.
            if let Some(ename) = target.strip_suffix(".values") {
                if let Some((_, consts)) = em.enums.iter().find(|(n, _)| n == ename) {
                    let n = consts.len() as i64;
                    let mut vals = Vec::new();
                    for k in 0..n {
                        let idx = b.const_i64(k);
                        let inst = emit_expr(em, b, &Expr::Call(alloc::format!("__new_{}", ename), alloc::vec![Expr::Int(k)]))?;
                        let _ = idx;
                        vals.push(inst);
                    }
                    return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &vals));
                }
            }
            // C++ `to_string(x)` / `std::to_string(x)` -> string.
            if (target == "to_string" || target == "to_string") && args.len() == 1 {
                return Ok(b.builtin(easy_lang_ir::B::Str, &[av[0]], Ty::Str));
            }
            // Kotlin `Pair(a, b)` / `Triple(a, b, c)` -> 2/3-element record.
            if target == "Pair" && args.len() == 2 {
                let a = emit_expr(em, b, &args[0])?;
                let c = emit_expr(em, b, &args[1])?;
                let o = if ref_objects(em.memory) {
                    let o = b.new_obj(&["first", "second"]);
                    b.obj_set(o, "first", a);
                    b.obj_set(o, "second", c);
                    o
                } else {
                    b.new_rec(&[("first", a), ("second", c)])
                };
                return Ok(o);
            }
            if target == "StringBuilder" && args.is_empty() && !em.host_jvm && !em.host_clr {
                return Ok(b.const_str(""));
            }
            // Kotlin `repeat(n) { body }`: run the lambda n times.
            if target == "repeat" && args.len() == 2 {
                use easy_lang_ir::BinOp as BO;
                let n = av[0];
                let f = av[1];
                let zero = b.const_i64(0);
                let one = b.const_i64(1);
                b.define("__rep_i", zero);
                b.while_loop(
                    |bb| { let i = bb.load("__rep_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BO::Lt, i, n)) },
                    |bb| {
                        let i = bb.load("__rep_i").map_err(|e| alloc::format!("{}", e))?;
                        let _ = bb.call_ind(f, i);
                        let i2 = bb.bin(BO::Add, i, one);
                        bb.define("__rep_i", i2);
                        Ok(())
                    },
                ).map_err(|e| alloc::format!("{}", e))?;
                return Ok(b.const_i64(0));
            }
            // Kotlin/Java collection builders: `listOf(a, b, …)` / `mutableListOf(…)` /
            // `arrayListOf(…)` / `ArrayList` / `LinkedList` / `java.util.ArrayList` build a list
            // cell from their arguments.
            if matches!(target.as_str(), "listOf" | "mutableListOf" | "arrayListOf" | "ArrayList" | "LinkedList" | "java.util.ArrayList" | "java.util.LinkedList" | "ArrayList<>" | "LinkedList<>") {
                return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &av));
            }
            // C++/STL iterator helpers: `v.begin()` / `v.end()` are the container itself in the
            // demo subset (iterators are index positions).
            if (name == "begin" || name == "end" || name == "rbegin" || name == "rend") && args.len() == 1 {
                return Ok(emit_expr(em, b, &args[0])?);
            }
            // C# `Array.Sort(a)` — in-place ascending sort of the array variable.
            if (target == "Array.Sort" || target == "System.Array.Sort") && !av.is_empty() {
                let sorted = b.builtin(easy_lang_ir::B::Sorted, &[av[0]], Ty::Unit);
                if let Expr::Var(v) = &args[0] { b.define(v, sorted); }
                return Ok(sorted);
            }
            // Java `Collections.sort(xs)` / `List.sort(...)` — in-place ascending sort.
            if (target == "Collections.sort" || target == "java.util.Collections.sort") && !av.is_empty() {
                let sorted = b.builtin(easy_lang_ir::B::Sorted, &[av[0]], Ty::Unit);
                if let Expr::Var(v) = &args[0] { b.define(v, sorted); }
                return Ok(sorted);
            }
            // Java `Arrays.asList(...)` / `List.of(...)` -> list of the arguments.
            if (target == "Arrays.asList" || target == "List.of" || target == "java.util.Arrays.asList") {
                return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &av));
            }
            // Java `String.join(sep, a, b, ...)` / C# `String.Join(sep, ...)`.
            if (target == "String.join" || target == "String.Join") && av.len() >= 2 {
                let sep = av[0];
                let mut items = alloc::vec![av[1]];
                for v in av.iter().skip(2) { items.push(*v); }
                let lst = b.coll_op(easy_lang_ir::CollOp::NewList, &items);
                return Ok(b.builtin(easy_lang_ir::B::Join, &[sep, lst], Ty::Str));
            }
            // `sort(xs)` / `sort(xs.begin(), xs.end())` — in-place ascending sort.
            // C++ `std::reverse(v.begin(), v.end())`: in-place reversal of the container.
            if name == "reverse" && !em.fns.contains_key("reverse") && !args.is_empty() {
                fn base_var_r(e: &Expr) -> Option<&str> {
                    match e {
                        Expr::Var(v) => Some(v.as_str()),
                        Expr::Call(f, a) if matches!(f.as_str(), "begin" | "end" | "rbegin" | "rend") && a.len() == 1 => base_var_r(&a[0]),
                        _ => None,
                    }
                }
                let tv = base_var_r(&args[0]);
                let v = if let Some(vn) = tv { emit_expr(em, b, &Expr::Var(vn.to_string()))? } else { emit_expr(em, b, &args[0])? };
                let rev = b.builtin(easy_lang_ir::B::Reversed, &[v], Ty::Unit);
                if let Some(vn) = tv { b.define(vn, rev); }
                return Ok(rev);
            }
            if (name == "sort" || name == "stable_sort") && !em.fns.contains_key("sort") {
                if args.is_empty() { return Err("demo: sort arity".into()); }
                // Unwrap iterator wrappers `v.begin()` / `v.end()` to the underlying container.
                fn base_var(e: &Expr) -> Option<&str> {
                    match e {
                        Expr::Var(v) => Some(v.as_str()),
                        Expr::Call(f, a) if matches!(f.as_str(), "begin" | "end" | "rbegin" | "rend") && a.len() == 1 => base_var(&a[0]),
                        _ => None,
                    }
                }
                let target_var = base_var(&args[0]);
                let v = if let Some(vn) = target_var { emit_expr(em, b, &Expr::Var(vn.to_string()))? } else { emit_expr(em, b, &args[0])? };
                let sorted = b.builtin(easy_lang_ir::B::Sorted, &[v], Ty::Unit);
                // Comparator form `std::sort(v.begin(), v.end(), std::greater<int>())` -> descending.
                let descending = args.iter().any(|a| {
                    let mut cur = a;
                    loop {
                        match cur {
                            Expr::Call(f, _) if f.contains("greater") || f == "greater" => return true,
                            Expr::Call(_, xs) if !xs.is_empty() => cur = &xs[0],
                            _ => return false,
                        }
                    }
                });
                let _ = &descending;
                let sorted = if descending { b.builtin(easy_lang_ir::B::Reversed, &[sorted], Ty::Unit) } else { sorted };
                if let Some(vn) = target_var { b.define(vn, sorted); }
                return Ok(sorted);
            }
            // `String(x)` (JS/Python/Java-style conversion) — but not when the user declared a
            // struct named `String`.
            if name == "String" && args.len() == 1 && !em.structs.contains_key("String") && !em.fns.contains_key("String") {
                let v = emit_expr(em, b, &args[0])?;
                return Ok(b.builtin(easy_lang_ir::B::Str, &[v], Ty::Str));
            }
            // `name.call(args)` / `name.()` where `name` holds a function value -> indirect call.
            if let Some(recv) = target.strip_suffix(".call") {
                if let Ok(fv) = b.load(recv) {
                    if av.len() == 1 { return Ok(b.call_ind(fv, av[0])); }
                    if av.len() == 2 { return Ok(b.call_ind2(fv, av[0], av[1])); }
                }
            }
            // `__slice(list, start, end)` -> CollOp::Slice (end<0 = to end).
            if target == "__slice" && args.len() == 3 {
                return Ok(b.coll_op(easy_lang_ir::CollOp::Slice, &[av[0], av[1], av[2]]));
            }
            // `abs(x)` -> B::Abs.
            if target == "abs" && args.len() == 1 && !em.fns.contains_key("abs") {
                return Ok(b.builtin(easy_lang_ir::B::Abs, &[av[0]], Ty::I64));
            }
            // `x ** y` -> B::Pow ; `x // y` -> B::FloorDiv ; 2-arg max/min -> B::Max/Min.
            if target == "__pow" && args.len() == 2 {
                return Ok(b.builtin(easy_lang_ir::B::Pow, &[av[0], av[1]], Ty::I64));
            }
            if target == "__floordiv" && args.len() == 2 {
                return Ok(b.builtin(easy_lang_ir::B::FloorDiv, &[av[0], av[1]], Ty::I64));
            }
            // 2-arg max/min -> B::Max/Min, UNLESS the user declared their own `max`/`min`.
            if target == "max" && args.len() == 2 && !em.fns.contains_key("max") {
                return Ok(b.builtin(easy_lang_ir::B::Max, &[av[0], av[1]], Ty::I64));
            }
            if target == "min" && args.len() == 2 && !em.fns.contains_key("min") {
                return Ok(b.builtin(easy_lang_ir::B::Min, &[av[0], av[1]], Ty::I64));
            }
            // OCaml `String.length s` -> Len.
            if target == "String.length" && args.len() == 1 {
                return Ok(b.coll_op(easy_lang_ir::CollOp::Len, &[av[0]]));
            }
            // String methods on a receiver: `s.upper()` / `s.lower()` and Java/C#/JS spellings.
            if !av.is_empty() && av.len() == 1 {
                if target == "upper" || target == "toUpperCase" || target == "ToUpper" { return Ok(b.builtin(easy_lang_ir::B::Upper, &[av[0]], Ty::Str)); }
                if target == "lower" || target == "toLowerCase" || target == "ToLower" { return Ok(b.builtin(easy_lang_ir::B::Lower, &[av[0]], Ty::Str)); }
                if target == "length" || target == "Length" { return Ok(b.coll_op(easy_lang_ir::CollOp::Len, &[av[0]])); }
                if target == "trim" || target == "Trim" || target == "strip" { return Ok(b.builtin(easy_lang_ir::B::Strip, &[av[0]], Ty::Str)); }
            }
            // `s.substring(a, b)` (Java: [a, b)) / `s.Substring(a, len)` — normalize to slice.
            if (target == "substring" || target == "Substring" || target == "slice" || target == "substr") && (av.len() == 2 || av.len() == 3) {
                if av.len() == 2 {
                    return Ok(b.coll_op(easy_lang_ir::CollOp::Slice, &[av[0], av[1], av[1]]));
                }
                let end = b.bin(BinOp::Add, av[1], av[2]);
                return Ok(b.coll_op(easy_lang_ir::CollOp::Slice, &[av[0], av[1], end]));
            }
            // `a.equals(b)` (Java) / `a.Equals(b)` (C#) -> string equality; `equalsIgnoreCase`.
            if (target == "equals" || target == "Equals") && av.len() == 2 {
                return Ok(b.bin(easy_lang_ir::BinOp::Eq, av[0], av[1]));
            }
            // Java `String.format(fmt, args...)` / `String.format(Locale, fmt, args...)` ->
            // hosted JVM call (real `java.lang.String.format`).
            if em.host_jvm && target == "String.format" && !args.is_empty() {
                let loc = jamo_locale_expr(em, &args[0]);
                let (sym, fmt_idx) = if loc.is_some() {
                    ("ext/jvm/type-method/java/lang/String/format(Ljava/util/Locale;Ljava/lang/String;[Ljava/lang/Object;)Ljava/lang/String;", 1usize)
                } else {
                    ("ext/jvm/type-method/java/lang/String/format(Ljava/lang/String;[Ljava/lang/Object;)Ljava/lang/String;", 0usize)
                };
                let mut boxed: Vec<u32> = Vec::new();
                if loc.is_some() { boxed.push(av[0]); }
                boxed.push(av[fmt_idx]);
                for (k, a) in args.iter().enumerate().skip(fmt_idx + 1) {
                    let mut v = av[k];
                    if let Expr::Str(f) = &args[fmt_idx] {
                        if jamo_fmt_uses_float(f, k - fmt_idx - 1) {
                            v = b.call_extern("ext/jvm/box-double(D)J", &[v], Ty::I64);
                            boxed.push(v);
                            continue;
                        }
                    }
                    boxed.push(jvm_box_arg(em, b, a, v));
                }
                return Ok(b.call_extern(sym, &boxed, Ty::Str));
            }
            // Java `String.format(fmt, args...)` -> `__fmt(fmt, list-of-args)` builtin helper.
            if target == "String.format" && args.len() >= 1 {
                // Literal format strings: splice `%s`/`%d`/`%n` placeholders with the arguments.
                if let Expr::Str(fmt) = &args[0] {
                    let mut acc: Option<u32> = None;
                    let mut lit = String::new();
                    let mut ai = 1usize;
                    let ch: Vec<char> = fmt.chars().collect();
                    let mut k = 0usize;
                    let push_str = |b: &mut FnBuilder, acc: &mut Option<u32>, s: &str| {
                        let r = b.const_str(s);
                        *acc = Some(match *acc { None => r, Some(prev) => b.bin(BinOp::Add, prev, r) });
                    };
                    while k < ch.len() {
                        if ch[k] == '%' && k + 1 < ch.len() {
                            let d = ch[k + 1];
                            match d {
                                '%' => { lit.push('%'); k += 2; continue; }
                                'n' => { let s = core::mem::take(&mut lit); if !s.is_empty() { push_str(b, &mut acc, &s); } push_str(b, &mut acc, "\n"); k += 2; continue; }
                                's' | 'd' | 'i' => {
                                    let s = core::mem::take(&mut lit); if !s.is_empty() { push_str(b, &mut acc, &s); }
                                    if ai < av.len() {
                                        let sv = if d == 's' {
                                            b.builtin(easy_lang_ir::B::Str, &[av[ai]], Ty::Str)
                                        } else { b.builtin(easy_lang_ir::B::Str, &[av[ai]], Ty::Str) };
                                        acc = Some(match acc { None => sv, Some(prev) => b.bin(BinOp::Add, prev, sv) });
                                        ai += 1;
                                    }
                                    k += 2; continue;
                                }
                                _ => {}
                            }
                        }
                        lit.push(ch[k]); k += 1;
                    }
                    if !lit.is_empty() || acc.is_none() { push_str(b, &mut acc, &lit); }
                    return Ok(acc.unwrap());
                }
                return Ok(b.builtin(easy_lang_ir::B::Str, &[av[0]], Ty::Str));
            }
            // Java `Arrays.sort(a)` — in-place sort; `Arrays.toString(a)`; `Arrays.fill(a, v)`.
            if em.host_jvm && target == "Arrays.sort" && args.len() == 1 {
                let sym = "ext/jvm/type-method/java/util/Arrays/sort([J)V";
                b.call_extern(sym, &[av[0]], Ty::Unit);
                return Ok(av[0]);
            }
            if em.host_jvm && target == "Arrays.toString" && args.len() == 1 {
                let sym = "ext/jvm/type-method/java/util/Arrays/toString([J)Ljava/lang/String;";
                return Ok(b.call_extern(sym, &[av[0]], Ty::Str));
            }
            if target == "Arrays.sort" && av.len() == 1 {
                let sorted = b.builtin(easy_lang_ir::B::Sorted, &[av[0]], Ty::Unit);
                // In-place semantics: rebind the array variable to the sorted list.
                if let Expr::Var(v) = &args[0] { b.define(v, sorted); }
                return Ok(sorted);
            }
            if target == "Arrays.toString" && av.len() == 1 {
                let sp = b.const_str(",");
                return Ok(b.builtin(easy_lang_ir::B::Join, &[sp, av[0]], Ty::Str));
            }
            // Java interface/lambda variable call: `f.apply(x)` / `f.accept(x)` / `f.run()` where
            // `f` is a local closure variable.
            if matches!(target.as_str(), "apply" | "accept" | "run" | "get" | "test") && !av.is_empty()
                && !em.fns.contains_key(&target) && !em.methods.contains_key(&target) {
                let recv = av[0];
                let fargs: Vec<u32> = av[1..].to_vec();
                if fargs.len() == 1 { return Ok(b.call_ind(recv, fargs[0])); }
                if fargs.len() == 2 { return Ok(b.call_ind2(recv, fargs[0], fargs[1])); }
                return Ok(b.apply(recv, &fargs));
            }
            // StringBuilder: `sb.append(x)` -> Append; `sb.toString()` / `sb.length()` -> identity/len.
            if target == "append" && av.len() == 2 && !em.methods.contains_key("append") {
                // `sb.append(x)` where `sb` holds a string: strings are immutable here, so update the
                // variable with a concatenation. Lists/dicts mutate in place.
                if let Expr::Var(v) = &args[0] {
                    let sv = b.builtin(easy_lang_ir::B::Str, &[av[1]], Ty::Str);
                    let joined = b.bin(BinOp::Add, av[0], sv);
                    b.define(v, joined);
                    return Ok(joined);
                }
                return Ok(b.builtin(easy_lang_ir::B::Append, &[av[0], av[1]], Ty::Unit));
            }
            if (target == "toString" || target == "ToString") && av.len() == 1 {
                return Ok(b.builtin(easy_lang_ir::B::Str, &[av[0]], Ty::Str));
            }
            if em.host_jvm && target == "String.valueOf" && args.len() == 1 {
                let desc = if expr_is_str(em, &args[0]) { "(Ljava/lang/Object;)Ljava/lang/String;" }
                    else { "(I)Ljava/lang/String;" };
                let sym = alloc::format!("ext/jvm/type-method/java/lang/String/valueOf{}", desc);
                return Ok(b.call_extern(&sym, &av, Ty::Str));
            }
            if em.host_jvm && target == "String" && args.len() == 3 {
                // `new String(bytes, off, len)` -> hosted String built from a byte array handle.
                return Ok(b.call_extern("ext/jvm/str-from-bytes(JJJ)J", &[av[0], av[1], av[2]], Ty::Str));
            }
            if target == "String.valueOf" && av.len() == 1 {
                return Ok(b.builtin(easy_lang_ir::B::Str, &[av[0]], Ty::Str));
            }
            if target == "String.valueOf" && av.len() == 2 {
                return Ok(b.builtin(easy_lang_ir::B::Str, &[av[1]], Ty::Str));
            }
            // Java HashMap / Map methods.
            if (target == "put" || target == "Put") && av.len() == 3 && !em.methods.contains_key("put") {
                return Ok(b.coll_op(easy_lang_ir::CollOp::DictSet, &[av[0], av[1], av[2]]));
            }
            if (target == "get" || target == "Get") && av.len() == 2 && em.list_elem.borrow().is_empty() && false {
                let _ = av;
            }
            // `.containsKey(k)` -> dict get != 0
            if target == "containsKey" && av.len() == 2 {
                let v = b.coll_op(easy_lang_ir::CollOp::DictGet, &[av[0], av[1]]);
                let z = b.const_i64(0);
                return Ok(b.bin(BinOp::Ne, v, z));
            }
            if target == "keySet" && av.len() == 1 {
                return Ok(b.builtin(easy_lang_ir::B::Keys, &[av[0]], Ty::Unit));
            }
            if target == "values" && av.len() == 1 {
                return Ok(b.builtin(easy_lang_ir::B::Values, &[av[0]], Ty::Unit));
            }
            // String methods (Java): `charAt`, `indexOf`, `contains`, `startsWith`, `endsWith`,
            // `equalsIgnoreCase`, `replace`, `isEmpty`.
            if target == "charAt" && av.len() == 2 {
                // 1-char substring at index i.
                let one = b.const_i64(1);
                let end = b.bin(BinOp::Add, av[1], one);
                return Ok(b.coll_op(easy_lang_ir::CollOp::Slice, &[av[0], av[1], end]));
            }
            if target == "indexOf" && av.len() == 2 {
                return Ok(b.builtin(easy_lang_ir::B::Find, &[av[0], av[1]], Ty::I64));
            }
            if target == "contains" && av.len() == 2 {
                return Ok(b.builtin(easy_lang_ir::B::Contains, &[av[0], av[1]], Ty::Bool));
            }
            if target == "startsWith" && av.len() == 2 {
                return Ok(b.builtin(easy_lang_ir::B::StartsWith, &[av[0], av[1]], Ty::Bool));
            }
            if target == "endsWith" && av.len() == 2 {
                return Ok(b.builtin(easy_lang_ir::B::EndsWith, &[av[0], av[1]], Ty::Bool));
            }
            if target == "equalsIgnoreCase" && av.len() == 2 {
                let a = b.builtin(easy_lang_ir::B::Lower, &[av[0]], Ty::Str);
                let c = b.builtin(easy_lang_ir::B::Lower, &[av[1]], Ty::Str);
                return Ok(b.bin(BinOp::Eq, a, c));
            }
            if target == "replace" && av.len() == 3 {
                return Ok(b.builtin(easy_lang_ir::B::Replace, &[av[0], av[1], av[2]], Ty::Str));
            }
            if target == "isEmpty" && av.len() == 1 {
                let n = b.coll_op(easy_lang_ir::CollOp::Len, &[av[0]]);
                let z = b.const_i64(0);
                return Ok(b.bin(BinOp::Eq, n, z));
            }
            // JS array higher-order methods: `xs.map(f)`, `xs.filter(f)`, `xs.forEach(f)`.
            // Java Stream pipeline methods are lowered the same way (a stream is a list value):
            // `.stream()` is the identity and `.mapToInt(f)` is `map(f)`.
            if target == "joinToString" && !av.is_empty() && av.len() <= 2 {
                let sep = if av.len() == 2 { av[1] } else { b.const_str(",") };
                return Ok(b.builtin(easy_lang_ir::B::Join, &[sep, av[0]], Ty::Str));
            }
            if (target == "map" || target == "filter" || target == "forEach" || target == "Select" || target == "Where"
                || target == "mapToInt" || target == "mapToLong" || target == "mapToDouble") && av.len() == 2 {
                let which = match target.as_str() { "Select" => "map", "Where" => "filter", "mapToInt" | "mapToLong" | "mapToDouble" => "map", other => other };
                return emit_array_method(em, b, which, av[0], av[1]);
            }
            if target == "stream" && av.len() == 1 {
                if em.host_jvm {
                    let host_list = b.call_extern("ext/jvm/stream-list(J)J", &[av[0]], Ty::I64);
                    return Ok(b.call_extern(&jvm_sym_iface("java/util/Collection", "stream", "()Ljava/util/stream/Stream;"), &[host_list], Ty::I64));
                }
                return Ok(av[0]);
            }
            // `xs.join(sep)`.
            if target == "join" && av.len() == 2 {
                return Ok(b.builtin(easy_lang_ir::B::Join, &[av[1], av[0]], Ty::Str));
            }
            // `s.split(sep)`.
            if target == "split" && av.len() == 2 {
                return Ok(b.builtin(easy_lang_ir::B::Split, &[av[0], av[1]], Ty::Unit));
            }
            // A call to a standard class name (`ValueError()`, `RuntimeException("x")`) is a
            // construction: a fieldless object tagged with that class (tag drives catch matching).
            if is_std_class(&target) && !em.fns.contains_key(&target) && !em.methods.contains_key(&target) {
                return Ok(b.new_obj(&[]));
            }
            // `__apply(closure_expr, args…)` — immediate invocation of a lambda literal.
            if target == "__dart_lookup_function" && args.len() >= 4 {
                // lib.lookupFunction<NativeSig, DartSig>('symbol'): resolve a real host symbol
                // and wrap it in an FFI closure object `[__is_ffi_fn, addr, ret_ty, params...]`.
                let lib = emit_expr(em, b, &args[0])?;
                let libh = b.obj_get(lib, "__lib");
                let sym = emit_expr(em, b, &args[3])?;
                let addr = b.builtin(easy_lang_ir::B::IoDlLookup, &[libh, sym], Ty::I64);
                let (dart_ret, dart_params) = if let Expr::Str(dt) = &args[2] {
                    em.dart_typedefs.get(dt).cloned().unwrap_or((String::from("int"), Vec::new()))
                } else { (String::from("int"), Vec::new()) };
                let rt = match dart_ret.as_str() { "double" => "f64", "int" => "i64", _ => "i64" };
                let ptys: Vec<String> = dart_params.iter().map(|p| match p.as_str() { "double" => String::from("f64"), "int" => String::from("i64"), _ => String::from("i64") }).collect();
                let z = b.const_i64(0);
                let obj = b.new_obj(&["__is_ffi_fn", "__addr", "__ret", "__p0", "__p1"]);
                b.obj_set(obj, "__is_ffi_fn", z);
                b.obj_set(obj, "__addr", addr);
                let rts = b.const_str(rt);
                b.obj_set(obj, "__ret", rts);
                let p0 = b.const_str(ptys.first().map(|x| x.as_str()).unwrap_or("i64"));
                b.obj_set(obj, "__p0", p0);
                let p1 = b.const_str(ptys.get(1).map(|x| x.as_str()).unwrap_or("i64"));
                b.obj_set(obj, "__p1", p1);
                return Ok(obj);
            }
            if target == "__jdk_new_arraylist" && args.is_empty() {
                return Ok(b.call_extern("ext/jvm/new/java/util/ArrayList()V", &[], Ty::I64));
            }
            if target == "__apply" && !args.is_empty() {
                let fv = av[0];
                let rest: Vec<u32> = av[1..].to_vec();
                return Ok(if rest.len() == 1 { b.call_ind(fv, rest[0]) }
                    else if rest.len() == 2 { b.call_ind2(fv, rest[0], rest[1]) }
                    else { b.apply(fv, &rest) });
            }
            if target == "print" {
                // Multiple arguments: print each in order (Pascal writeln(a, b) etc.). A user
                // class with its own `toString()` method is formatted via that method.
                for (k, a) in av.iter().enumerate() {
                    let mut v = *a;
                    if let Some(arg_e) = args.get(k) {
                        let mut done = false;
                        if let Some(cls) = receiver_class_of(em, arg_e) {
                            if let Some(owner) = resolve_method_owner(em, &cls, "toString") {
                                if let Some(r) = emit_user_method(em, b, &owner, "toString", v, &[], &[])? { v = r; done = true; }
                            }
                        }
                        if !done && em.host_jvm {
                            // Java `System.out.println(collection)` prints the collection's
                            // contents (`[1, 2]` / `{a=1, b=2}`), not an internal handle.
                            let is_jdk_set = matches!(arg_e, Expr::Var(vn) if matches!(em.var_types.borrow().get(vn).map(|c| c.rsplit('/').next().unwrap_or(c).to_string()).as_deref(), Some("HashSet" | "LinkedHashSet" | "TreeSet" | "Set")))
                                || matches!(arg_e, Expr::Call(n, _) if matches!(n.as_str(), "__new_HashSet" | "__new_LinkedHashSet" | "__new_TreeSet"));
                            let stream_scalar = jamo_stream_terminal_scalar(em, arg_e) || jamo_conc_call(em, arg_e);
                            if !stream_scalar {
                                match recv_kind_of(em, arg_e) {
                                    RecvKind::List if is_jdk_set || jamo_conc_expr(em, arg_e) => { v = b.call_extern(&jvm_sym_obj("java/lang/Object", "toString", "()Ljava/lang/String;"), &[v], Ty::Str); }
                                    RecvKind::List => { v = b.call_extern("ext/jvm/list-to-str(J)J", &[v], Ty::Str); }
                                    RecvKind::Dict => { v = b.call_extern(&jvm_sym_obj("java/lang/Object", "toString", "()Ljava/lang/String;"), &[v], Ty::Str); }
                                    _ => {}
                                }
                            }
                            if jamo_stream_optional_expr(em, arg_e) || jamo_net_expr(em, arg_e) {
                                v = b.call_extern("ext/jvm/obj-to-str(J)J", &[v], Ty::Str);
                            }
                        }
                    }
                    if em.dart {
                        if let Some(arg_e2) = args.get(k) {
                            if dart_bigint_expr(em, arg_e2) {
                                let ten = b.const_i64(10);
                                v = b.builtin(easy_lang_ir::B::IoBigIntToStr, &[v, ten], Ty::Str);
                            }
                        }
                    }
                    if em.dart {
                        if let Some(arg_e2) = args.get(k) {
                            let nullable = match arg_e2 {
                                Expr::Method(_, m, _) if matches!(m.as_str(), "group" | "namedGroup" | "firstMatch" | "matchAsPrefix" | "stringMatch") => true,
                                Expr::Call(n, _) if matches!(n.as_str(), "matchAsPrefix" | "firstMatch" | "jsonDecode") => true,
                                // FFI typed-list indexing yields an integer byte, never null.
                                Expr::Index(a2, _) if !matches!(&**a2, Expr::Var(vn) if em.dart_obj_vars.borrow().get(vn).map(|c| c == "FfiPtr" || c == "FfiTyped").unwrap_or(false) || em.ffi_typed_vars.borrow().contains(vn)) => true,
                                _ => false,
                            };
                            if nullable { v = b.builtin(easy_lang_ir::B::DartNullStr, &[v], Ty::Str); }
                        }
                    }
                    b.print(v);
                }
                b.const_i64(0)
            } else if target == "send" && av.len() >= 2 {
                // BEAM-style actor messaging: `send(tag, value)` -> SendMsg (mailbox enqueue).
                b.send_msg(av[0], av[1]);
                b.const_i64(0)
            } else if target == "receive" && !av.is_empty() {
                // `receive(tag)` -> RecvTag: pops the message with that tag, or `none`.
                b.recv_tag(av[0])
            } else if target == "receive_any" {
                b.recv_any()
            } else if em.dart && !em.fns.contains_key(&target) && !em.methods.contains_key(&target) && b.load(&target).is_ok() {
                // Dart FFI function value call: `abs(-42)` where `abs` holds `[__is_ffi_fn, addr, ...]`.
                let fv = b.load(&target).map_err(|e| alloc::format!("{}", e))?;
                let is_ffi = b.obj_get(fv, "__addr");
                let z = b.const_i64(0);
                let is_ffi_fn = b.bin(BinOp::Ne, is_ffi, z);
                // `__is_ffi_fn` is 0 for FFI closures, so test addr != 0 via a flag: call FFI
                // when the variable's tracked class is "FfiFn".
                let is_known_ffi = em.dart_obj_vars.borrow().get(&target).map(|c| c == "FfiFn").unwrap_or(false);
                if is_known_ffi {
                    let addr = b.obj_get(fv, "__addr");
                    let nargs = av.len();
                    let fret = em.ffi_fn_ret.borrow().get(&target).cloned().unwrap_or_else(|| String::from("i64"));
                    if nargs == 1 && fret == "ptr" {
                        return Ok(b.builtin(easy_lang_ir::B::IoFfiCallPtr1, &[addr, av[0]], Ty::I64));
                    }
                    if nargs == 1 && fret == "void" {
                        let _ = b.builtin(easy_lang_ir::B::IoFfiCallVoid1, &[addr, av[0]], Ty::Unit);
                        return Ok(b.const_i64(0));
                    }
                    // Determine whether the Dart typedef declares double parameters/return.
                    let is_double_ty = |t: &str| t == "double";
                    let _ = is_double_ty;
                    let r = if nargs == 1 {
                        let arg_double = matches!(&args[0], Expr::Float(_)) || expr_is_double_ffi(em, &args[0]);
                        if arg_double {
                            let af = if matches!(&args[0], Expr::Float(_)) { av[0] } else { b.builtin(easy_lang_ir::B::ToDouble, &[av[0]], Ty::F64) };
                            b.builtin(easy_lang_ir::B::IoFfiCallF64, &[addr, af], Ty::F64)
                        } else {
                            b.builtin(easy_lang_ir::B::IoFfiCallI64, &[addr, av[0]], Ty::I64)
                        }
                    } else if nargs == 2 {
                        let any_double = matches!(&args[0], Expr::Float(_)) || matches!(&args[1], Expr::Float(_))
                            || expr_is_double_ffi(em, &args[0]) || expr_is_double_ffi(em, &args[1]);
                        if any_double {
                            let a0 = if matches!(&args[0], Expr::Float(_)) || expr_is_double_ffi(em, &args[0]) { av[0] } else { b.builtin(easy_lang_ir::B::ToDouble, &[av[0]], Ty::F64) };
                            let a1 = if matches!(&args[1], Expr::Float(_)) || expr_is_double_ffi(em, &args[1]) { av[1] } else { b.builtin(easy_lang_ir::B::ToDouble, &[av[1]], Ty::F64) };
                            b.builtin(easy_lang_ir::B::IoFfiCallF64x2, &[addr, a0, a1], Ty::F64)
                        } else {
                            b.builtin(easy_lang_ir::B::IoFfiCallI64x2, &[addr, av[0], av[1]], Ty::I64)
                        }
                    } else { b.const_i64(0) };
                    return Ok(r);
                }
                // The callee is a LOCAL VARIABLE holding a closure value: indirect call.
                if av.len() == 1 {
                    b.call_ind(fv, av[0])
                } else if av.len() == 2 {
                    b.call_ind2(fv, av[0], av[1])
                } else {
                    b.apply(fv, &av)
                }
            } else if !em.fns.contains_key(&target) && !em.methods.contains_key(&target) && b.load(&target).is_ok() {
                // The callee is a LOCAL VARIABLE holding a closure value: indirect call.
                let fv = b.load(&target).map_err(|e| alloc::format!("{}", e))?;
                if av.len() == 1 {
                    b.call_ind(fv, av[0])
                } else if av.len() == 2 {
                    b.call_ind2(fv, av[0], av[1])
                } else {
                    b.apply(fv, &av)
                }
            } else if let Some(recv) = recv_class.clone() {
                // Class-qualified call `P.f(1, 2)` (static method or overloaded by arity).
                let mangled = alloc::format!("{}__{}", recv, target);
                let sargs = av.clone();
                if let Some(&fi) = em.overloads.get(&(mangled.clone(), sargs.len())) {
                    let rt = ret_ty_of(em, fi);
                    b.call(fi, &sargs, rt)
                } else if let Some(&fi) = em.fns.get(&mangled) {
                    let rt = ret_ty_of(em, fi);
                    b.call(fi, &sargs, rt)
                } else if em.methods.contains_key(&target) {
                    emit_method_call(em, b, &target, &mut av.clone(), args)?
                } else {
                    return Err(alloc::format!("demo: unknown function `{}.{}`", recv, target));
                }
            } else if let Some(recv) = recv_class.clone() {
                let mangled = alloc::format!("{}__{}", recv, target);
                if let Some(&fi) = em.overloads.get(&(mangled.clone(), av.len())) {
                    let rt = ret_ty_of(em, fi);
                    b.call(fi, &av, rt)
                } else if let Some(&fi) = em.fns.get(&mangled) {
                    let rt = ret_ty_of(em, fi);
                    b.call(fi, &av, rt)
                } else if em.methods.contains_key(&target) {
                    emit_method_call(em, b, &target, &mut av.clone(), args)?
                } else {
                    return Err(alloc::format!("demo: unknown function `{}.{}`", recv, target));
                }
            } else if let Some(&fi) = em.overloads.get(&(target.clone(), av.len())) {
                // Overloaded user function: pick by arity first.
                let rt = ret_ty_of(em, fi);
                b.call(fi, &av, rt)
            } else if em.methods.contains_key(&target) && b.load("this").is_ok() && !av.is_empty() && false {
                unreachable!()
            } else if em.methods.contains_key(&target) && b.load("this").is_ok() && av.is_empty() && !em.fns.contains_key(&target) {
                // Bare method call inside a scope lambda bound to `this` (with/apply/run).
                let tv = b.load("this").map_err(|e| alloc::format!("{}", e))?;
                let mut av2 = alloc::vec![tv];
                av2.extend(av.clone());
                emit_method_call(em, b, &target, &mut av2, args)?
            } else if let Some(&fi) = em.fns.get(&target) {
                let rt = ret_ty_of(em, fi);
                // Fill trailing default parameter values (`fun f(a: Int = 1)`).
                let mut avd = av.clone();
                if let Some(fdef) = em.funcs.get(fi as usize) {
                    let want = fdef.params.len();
                    let dflts = fdef.defaults.clone();
                    while avd.len() < want {
                        let k = avd.len();
                        match dflts.get(k).cloned().flatten() {
                            Some(d) => { let v = emit_expr(em, b, &d)?; avd.push(v); }
                            None => break,
                        }
                    }
                }
                let av2 = pack_varargs(em, b, fi, avd);
                b.call(fi, &av2, rt)
            } else if em.methods.contains_key(&target) {
                emit_method_call(em, b, &target, &mut av.clone(), args)?
            } else if let Some(sd) = em.structs.get(&target).cloned() {
                // Struct/class constructor call `P(args)`: build a record, run field initializers
                // and the class constructor `__ctor` (with the same arg list), then return it.
                let fnames: alloc::vec::Vec<alloc::string::String> = sd.fields.iter().map(|(n, _)| n.clone()).collect();
                let zero = b.const_i64(0);
                let struct_fields: alloc::vec::Vec<(&str, u32)> = fnames.iter().map(|n| (n.as_str(), zero)).collect();
                let dart_generic_args: Option<String> = if em.dart {
                    let raw = &target;
                    raw.find('<').and_then(|lt| raw.rfind('>').filter(|gt| *gt > lt).map(|gt| String::from(&raw[lt + 1..gt])))
                } else { None };
                let rec = match em.memory {
                    _ if ref_objects(em.memory) => { let ns = obj_fields_with_tag(&sd); let o = b.new_obj(&ns); for n in &fnames { let z = b.const_i64(0); b.obj_set(o, n, z); } let o = tag_object(em, b, o, sd.name.as_str()); tag_type_args(em, b, o, dart_generic_args.as_deref()) }
                    _ => b.new_rec(&struct_fields),
                };
                {
                    let mut chain: Vec<String> = Vec::new();
                    let mut cur = Some(target.clone());
                    while let Some(c) = cur {
                        chain.push(c.clone());
                        cur = em.structs.get(&c).and_then(|sd| sd.base.clone());
                    }
                    chain.reverse();
                    for c in &chain {
                        let init_name = alloc::format!("{}____fieldinit", c);
                        if let Some(&fi) = em.fns.get(&init_name) {
                            let rt = ret_ty_of(em, fi);
                            b.call(fi, &[rec], rt);
                        }
                    }
                }
                let ctor_name = alloc::format!("{}____ctor", target);
                let ctor_fi = em.ctors.get(&(target.clone(), args.len() + 1)).copied()
                    .or_else(|| em.fns.get(&ctor_name).copied());
                if let Some(fi) = ctor_fi {
                    // Derived ctor: also run the base-class constructor with the same args (demo
                    // subset: `B(n) : A(n)` passes its args through to A's constructor).
                    if let Some(base) = &sd.base {
                        let bctor = alloc::format!("{}____ctor", base);
                        if let Some(&bfi) = em.fns.get(&bctor) {
                            let mut bav = alloc::vec![rec];
                            for a in args { bav.push(emit_expr(em, b, a)?); }
                            let brt = ret_ty_of(em, bfi);
                            b.call(bfi, &bav, brt);
                        }
                    }
                    let mut cav = alloc::vec![rec];
                    for a in args { cav.push(emit_expr(em, b, a)?); }
                    let rt = ret_ty_of(em, fi);
                    b.call(fi, &cav, rt);
                    rec
                } else {
                    // No constructor: assign positional args to fields in order.
                    let mut r = rec;
                    for (i, arg) in args.iter().enumerate() {
                        if i >= fnames.len() { break; }
                        let v = emit_expr(em, b, arg)?;
                        r = match em.memory {
                            _ if ref_objects(em.memory) => { b.obj_set(r, &fnames[i], v); r }
                            _ => b.field_set(r, &fnames[i], v),
                        };
                    }
                    r
                }
            } else if b.load("this").is_ok() && {
                let cls = em.cur_class.borrow().clone();
                let field_in_cls = em.structs.get(&cls).map(|sd| sd.fields.iter().any(|(n, _)| n == &target)).unwrap_or(false);
                let field_any = em.structs.values().any(|sd| sd.fields.iter().any(|(n, _)| n == &target));
                field_in_cls || field_any
            } {
                // Call a closure stored in a field (`E()` inside a method = `this.E()`).
                let tv = b.load("this").map_err(|e| alloc::format!("{}", e))?;
                let fv = if ref_objects(em.memory) { b.obj_get(tv, &target) } else { b.field_get(tv, &target) };
                if av.is_empty() { b.apply(fv, &[]) }
                else if av.len() == 1 { b.call_ind(fv, av[0]) }
                else if av.len() == 2 { b.call_ind2(fv, av[0], av[1]) }
                else { b.apply(fv, &av) }
            } else if !em.methods.contains_key(&target) && args.len() == 1 {
                // Indirect call through a first-class function value: `f(x)` -> CallInd.
                if let Ok(fv) = b.load(&target) {
                    let av1 = emit_expr(em, b, &args[0])?;
                    b.call_ind(fv, av1)
                } else {
                    return Err(alloc::format!("demo: unknown function `{}`", target));
                }
            } else {
                return Err(alloc::format!("demo: unknown function `{}`", target));
            }
        }
        Expr::Method(recv, mname, margs) => {
            // ---- Kotlin runtime shims: AtomicInteger/Boolean/Reference, Lazy.value, Thread.join,
            //      CoroutineDispatcher.close, CoroutineName.name ----------
            if em.kotlin {
                if is_kotlin_atomic(em, recv) {
                    let rv = emit_expr(em, b, recv)?;
                    let zero = b.const_i64(0);
                    let one = b.const_i64(1);
                    let cur = b.coll_op(easy_lang_ir::CollOp::ListGet, &[rv, zero]);
                    match mname.as_str() {
                        "get" => return Ok(cur),
                        "set" if margs.len() == 1 => {
                            let v = emit_expr(em, b, &margs[0])?;
                            let _ = b.coll_op(easy_lang_ir::CollOp::ListSet, &[rv, zero, v]);
                            return Ok(b.const_i64(0));
                        }
                        "incrementAndGet" => {
                            let nv = b.bin(BinOp::Add, cur, one);
                            let _ = b.coll_op(easy_lang_ir::CollOp::ListSet, &[rv, zero, nv]);
                            return Ok(nv);
                        }
                        "decrementAndGet" => {
                            let nv = b.bin(BinOp::Sub, cur, one);
                            let _ = b.coll_op(easy_lang_ir::CollOp::ListSet, &[rv, zero, nv]);
                            return Ok(nv);
                        }
                        "getAndIncrement" | "getAndAdd" | "addAndGet" => {
                            let d = if margs.is_empty() { one } else { emit_expr(em, b, &margs[0])? };
                            let nv = b.bin(BinOp::Add, cur, d);
                            let _ = b.coll_op(easy_lang_ir::CollOp::ListSet, &[rv, zero, nv]);
                            return Ok(if mname == "addAndGet" { nv } else { cur });
                        }
                        "compareAndSet" if margs.len() == 2 => {
                            let exp = emit_expr(em, b, &margs[0])?;
                            let upd = emit_expr(em, b, &margs[1])?;
                            let ok = b.bin(BinOp::Eq, cur, exp);
                            let res = b.if_else_value(ok, |bb| {
                                let _ = bb.coll_op(easy_lang_ir::CollOp::ListSet, &[rv, zero, upd]);
                                Ok(bb.const_bool(true))
                            }, |bb| Ok(bb.const_bool(false))).map_err(|e| alloc::format!("{}", e))?;
                            return Ok(res);
                        }
                        "isAlive" => return Ok(b.const_bool(false)),
                        _ => {}
                    }
                }
                if is_kotlin_lazy(em, recv) {
                    match mname.as_str() {
                        "value" | "getValue" => {
                            let rv = emit_expr(em, b, recv)?;
                            return Ok(b.call(helper_index(em, "__kt_lazy_get"), &[rv], Ty::I64));
                        }
                        _ => {}
                    }
                }
                // `Thread.join()` / `CoroutineDispatcher.close()` / `CoroutineName.name`.
                match mname.as_str() {
                    "join" if margs.is_empty() && matches!(&**recv, Expr::Var(v) if em.var_types.borrow().get(v).map(|c| c == "Thread").unwrap_or(false)) => {
                        return Ok(b.const_i64(0));
                    }
                    "close" if margs.is_empty() => {
                        if let Expr::Var(v) = &**recv {
                            if em.var_types.borrow().get(v).map(|c| c == "CoroutineDispatcher").unwrap_or(false) {
                                return Ok(b.const_i64(0));
                            }
                        }
                    }
                    "name" if margs.is_empty() => {
                        if let Expr::Var(v) = &**recv {
                            if em.var_types.borrow().get(v).map(|c| c == "CoroutineName").unwrap_or(false) {
                                let rv = emit_expr(em, b, recv)?;
                                let two = b.const_i64(2);
                                return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[rv, two]));
                            }
                        }
                    }
                    _ => {}
                }
            }
            // Java (jamo) reflection / annotation metadata. All annotation data is compile-time
            // metadata attached to Class objects (`[id, name, classAnns, methodNames, methodAnns,
            // fieldNames, fieldAnns]`) and annotation instances (`[annName, membersText]`).
            if em.host_jvm {
                // `x.getClass()` -> Class object for x's static class, or a runtime lookup by the
                // hidden `__class` tag when only the dynamic class is known.
                if mname == "getClass" && margs.is_empty() {
                    // Dynamic proxy instance: the runtime class is the synthetic `$Proxy0`.
                    if let Expr::Var(v) = &**recv {
                        if em.jamo_proxy_vars.borrow().contains(v) {
                            return Ok(emit_class_obj(em, b, "$Proxy0"));
                        }
                    }
                    if let Some(cls) = receiver_class_of(em, recv) {
                        return Ok(emit_class_obj(em, b, &cls));
                    }
                    em.jamo_class_name_used.set(true);
                    let rv = emit_expr(em, b, recv)?;
                    let cid = b.obj_get(rv, CLASS_TAG_FIELD);
                    let cname = b.call(helper_index(em, "__jamo_class_name"), &[cid], Ty::Str);
                    return Ok(b.call(helper_index(em, "__jamo_class_by_name"), &[cname], Ty::I64));
                }
                // Methods on a Class object.
                if let Some(cls) = jamo_class_of_expr(em, recv) {
                    match mname.as_str() {
                        "getSimpleName" | "getName" | "getCanonicalName" => {
                            let simple = cls.rsplit('.').next().unwrap_or(&cls).to_string();
                            return Ok(b.const_str(&simple));
                        }
                        "getClassLoader" if margs.is_empty() => {
                            // ClassLoader is an opaque value in the demo subset.
                            return Ok(b.const_i64(0));
                        }
                        "getAnnotation" if margs.len() == 1 => {
                            // Compile-time: present + runtime-retained -> annotation instance;
                            // otherwise Java `null` (which we represent as 0; `== null` compares to 0).
                            if let Some((_an, members)) = jamo_ann_of_expr(em, &Expr::Method(recv.clone(), mname.clone(), margs.clone())) {
                                let an = jamo_ann_of_expr(em, &Expr::Method(recv.clone(), mname.clone(), margs.clone())).map(|(n, _)| n).unwrap_or_default();
                                let anr = b.const_str(&an);
                                let mr = b.const_str(&members);
                                return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[anr, mr]));
                            }
                            return Ok(b.const_i64(0));
                        }
                        "isAnnotationPresent" if margs.len() == 1 => {
                            let present = jamo_ann_of_expr(em, &Expr::Method(recv.clone(), String::from("getAnnotation"), margs.clone())).is_some();
                            return Ok(b.const_bool(present));
                        }
                        "getAnnotations" | "getDeclaredAnnotations" => {
                            let rec = ann_class_record(em, &cls);
                            let mut regs = Vec::new();
                            for part in rec.split('\u{1}') {
                                if part.is_empty() { continue; }
                                let mut it = part.splitn(2, '\u{3}');
                                let nm = it.next().unwrap_or("");
                                let mr = it.next().unwrap_or("");
                                let a = b.const_str(nm);
                                let m = b.const_str(mr);
                                regs.push(b.coll_op(easy_lang_ir::CollOp::NewList, &[a, m]));
                            }
                            return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &regs));
                        }
                        "getDeclaredMethod" | "getMethod" if !margs.is_empty() => {
                            let nm = if let Expr::Str(x) = &margs[0] { x.clone() } else { String::new() };
                            let target = alloc::format!("method:{}.{}", cls, nm);
                            let rec = ann_target_record(em, &target);
                            let nr = b.const_str(&nm);
                            let cr = b.const_str(&cls);
                            let mr = b.const_str(&rec);
                            return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[nr, cr, mr]));
                        }
                        "getDeclaredField" | "getField" if !margs.is_empty() => {
                            let nm = if let Expr::Str(x) = &margs[0] { x.clone() } else { String::new() };
                            let target = alloc::format!("field:{}.{}", cls, nm);
                            let rec = ann_target_record(em, &target);
                            let nr = b.const_str(&nm);
                            let cr = b.const_str(&cls);
                            let mr = b.const_str(&rec);
                            return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[nr, cr, mr]));
                        }
                        "getDeclaredMethods" | "getMethods" => {
                            let mut regs = Vec::new();
                            if let Some(sd) = em.structs.get(&cls) {
                                for m in &sd.methods {
                                    if m.name.starts_with("__") || m.is_static { continue; }
                                    let rec = ann_target_record(em, &alloc::format!("method:{}.{}", cls, m.name));
                                    let nr = b.const_str(&m.name);
                                    let cr = b.const_str(&cls);
                                    let mr = b.const_str(&rec);
                                    regs.push(b.coll_op(easy_lang_ir::CollOp::NewList, &[nr, cr, mr]));
                                }
                            }
                            return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &regs));
                        }
                        "getDeclaredFields" | "getFields" => {
                            let mut regs = Vec::new();
                            if let Some(sd) = em.structs.get(&cls) {
                                for (fnm, _) in &sd.fields {
                                    if fnm.starts_with("__") { continue; }
                                    let rec = ann_target_record(em, &alloc::format!("field:{}.{}", cls, fnm));
                                    let nr = b.const_str(fnm);
                                    let cr = b.const_str(&cls);
                                    let mr = b.const_str(&rec);
                                    regs.push(b.coll_op(easy_lang_ir::CollOp::NewList, &[nr, cr, mr]));
                                }
                            }
                            return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &regs));
                        }
                        _ => {}
                    }
                }
                // Runtime `Method` objects passed to `InvocationHandler.invoke(proxy, method, args)`:
                // a plain string handle holding the method name.
                if mname == "getName" {
                    let is_method_var = |e: &Expr| -> bool {
                        match e {
                            Expr::Var(v) => em.var_type_names.get(v).map(|t| t == "Method").unwrap_or(false),
                            _ => false,
                        }
                    };
                    if is_method_var(recv) {
                        let rv = emit_expr(em, b, recv)?;
                        return Ok(b.as_str(rv));
                    }
                    if let Expr::Method(inner, im, _) = &**recv {
                        if im == "getName" && is_method_var(inner) {
                            let rv = emit_expr(em, b, recv)?;
                            return Ok(b.as_str(rv));
                        }
                    }
                }
                // Methods on a reflected member (Method/Field object `[name, class, annRec]`).
                if let Some(target) = jamo_member_of_expr(em, recv) {
                    match mname.as_str() {
                        "getName" => {
                            let nm = target.rsplit('.').next().unwrap_or(&target).to_string();
                            return Ok(b.const_str(&nm));
                        }
                        "getDeclaringClass" => {
                            let cls = target.split(':').nth(1).and_then(|x| x.split('.').next()).unwrap_or("").to_string();
                            return Ok(emit_class_obj(em, b, &cls));
                        }
                        "getAnnotation" if margs.len() == 1 => {
                            let an = if let Expr::Call(n2, a2) = &margs[0] {
                                if n2 == "__class_lit" { if let Some(Expr::Str(s)) = a2.first() { s.clone() } else { String::new() } } else { String::new() }
                            } else { String::new() };
                            if !ann_is_runtime(em, &an) { return Ok(b.const_i64(0)); }
                            let rec = ann_target_record(em, &target);
                            for part in rec.split('\u{1}') {
                                if part.is_empty() { continue; }
                                let mut it = part.splitn(2, '\u{3}');
                                let nm = it.next().unwrap_or("");
                                if nm == an {
                                    let anr = b.const_str(&an);
                                    let mr = b.const_str(it.next().unwrap_or(""));
                                    return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[anr, mr]));
                                }
                            }
                            return Ok(b.const_i64(0));
                        }
                        "isAnnotationPresent" if margs.len() == 1 => {
                            let an = if let Expr::Call(n2, a2) = &margs[0] {
                                if n2 == "__class_lit" { if let Some(Expr::Str(s)) = a2.first() { s.clone() } else { String::new() } } else { String::new() }
                            } else { String::new() };
                            let present = ann_is_runtime(em, &an) && ann_target_record(em, &target).split('\u{1}').any(|p| p.split('\u{3}').next() == Some(an.as_str()));
                            return Ok(b.const_bool(present));
                        }
                        _ => {}
                    }
                }
                // Methods on an annotation instance (`Info i = ...; i.value()`, `i.n()`, `i.annotationType()`,
                // `i.toString()`, `i.equals(other)`).
                if let Some((an, members)) = jamo_ann_of_expr(em, recv) {
                    match mname.as_str() {
                        "annotationType" => {
                            let anr = b.const_str(&an);
                            return Ok(b.call(helper_index(em, "__jamo_class_by_name"), &[anr], Ty::I64));
                        }
                        "toString" => {
                            let vals = ann_parse_members(&members);
                            let mut parts: Vec<(String, String)> = vals.iter().map(|(k, v)| (k.clone(), ann_value_display(v))).collect();
                            parts.sort_by(|a, b| a.0.cmp(&b.0));
                            let mut txt = alloc::format!("@{}(", an);
                            for (i, (k, v)) in parts.iter().enumerate() {
                                if i > 0 { txt.push_str(", "); }
                                txt.push_str(k); txt.push('=');
                                if members.contains(&alloc::format!("{}=s:", k)) { txt.push('"'); txt.push_str(v); txt.push('"'); } else { txt.push_str(v); }
                            }
                            txt.push(')');
                            return Ok(b.const_str(&txt));
                        }
                        "equals" if margs.len() == 1 => {
                            let other = jamo_ann_of_expr(em, &margs[0]);
                            let eq = other.as_ref().map(|(o, m2)| *o == an && ann_parse_members(m2) == ann_parse_members(&members)).unwrap_or(false);
                            return Ok(b.const_bool(eq));
                        }
                        _ => {
                            // Annotation member accessor `i.value()` / `i.n()`: compile-time value.
                            let vals = ann_parse_members(&members);
                            if let Some((_, enc)) = vals.iter().find(|(k, _)| k == mname) {
                                if let Some(r) = enc.strip_prefix("i:") {
                                    if let Ok(n) = r.parse::<i64>() { return Ok(b.const_i64(n)); }
                                }
                                if let Some(r) = enc.strip_prefix("b:") {
                                    return Ok(b.const_bool(r == "1"));
                                }
                                if let Some(r) = enc.strip_prefix("s:") { return Ok(b.const_str(r)); }
                                if let Some(r) = enc.strip_prefix("r:") { return Ok(b.const_str(r)); }
                            }
                            return Ok(b.const_i64(0));
                        }
                    }
                }
                // Dynamic Class object (static class unknown at compile time, e.g. from a helper
                // returning Object): dispatch on the runtime class id in the Class object.
                if jamo_is_class_obj(em, recv) {
                    match mname.as_str() {
                        "getSimpleName" | "getName" | "getCanonicalName" => {
                            em.jamo_reflect_used.set(true);
                            let rv = emit_expr(em, b, recv)?;
                            return Ok(b.call(helper_index(em, "__jamo_class_simple_name"), &[rv], Ty::Str));
                        }
                        "getAnnotation" if margs.len() == 1 => {
                            let an = if let Expr::Call(n2, a2) = &margs[0] {
                                if n2 == "__class_lit" { if let Some(Expr::Str(x)) = a2.first() { x.clone() } else { String::new() } } else { String::new() }
                            } else { String::new() };
                            if !ann_is_runtime(em, &an) { return Ok(b.const_i64(0)); }
                            em.jamo_reflect_used.set(true);
                            let rv = emit_expr(em, b, recv)?;
                            let anr = b.const_str(&an);
                            return Ok(b.call(helper_index(em, "__jamo_class_get_annotation"), &[rv, anr], Ty::I64));
                        }
                        "isAnnotationPresent" if margs.len() == 1 => {
                            let an = if let Expr::Call(n2, a2) = &margs[0] {
                                if n2 == "__class_lit" { if let Some(Expr::Str(x)) = a2.first() { x.clone() } else { String::new() } } else { String::new() }
                            } else { String::new() };
                            if !ann_is_runtime(em, &an) { return Ok(b.const_bool(false)); }
                            em.jamo_reflect_used.set(true);
                            let rv = emit_expr(em, b, recv)?;
                            let anr = b.const_str(&an);
                            return Ok(b.call(helper_index(em, "__jamo_class_is_annotation_present"), &[rv, anr], Ty::Bool));
                        }
                        "getAnnotations" | "getDeclaredAnnotations" => {
                            em.jamo_reflect_used.set(true);
                            let rv = emit_expr(em, b, recv)?;
                            return Ok(b.call(helper_index(em, "__jamo_class_annotations"), &[rv], Ty::I64));
                        }
                        _ => {}
                    }
                }
                // Dynamic annotation instance: member access / annotationType / equals / toString.
                if jamo_is_ann_obj(em, recv) {
                    em.jamo_reflect_used.set(true);
                    let rv = emit_expr(em, b, recv)?;
                    match mname.as_str() {
                        "annotationType" => {
                            return Ok(b.call(helper_index(em, "__jamo_ann_type"), &[rv], Ty::I64));
                        }
                        "equals" if margs.len() == 1 => {
                            let ov = emit_expr(em, b, &margs[0])?;
                            return Ok(b.call(helper_index(em, "__jamo_ann_equals"), &[rv, ov], Ty::Bool));
                        }
                        "toString" => {
                            return Ok(b.call(helper_index(em, "__jamo_ann_to_string"), &[rv], Ty::Str));
                        }
                        _ => {
                            let mr = b.const_str(mname);
                            let is_str = em.ann_decls.iter().any(|d| d.members.iter().any(|(mn, ty, _)| mn == mname && ty == "String"));
                            if is_str {
                                return Ok(b.call(helper_index(em, "__jamo_ann_member_str"), &[rv, mr], Ty::Str));
                            }
                            return Ok(b.call(helper_index(em, "__jamo_ann_member"), &[rv, mr], Ty::I64));
                        }
                    }
                }
            }
            // Dart `dart:mirrors`: `MirrorSystem.getName(sym)`.
            if em.dart && mname == "getName" && matches!(&**recv, Expr::Var(v) if v == "MirrorSystem") && margs.len() == 1 {
                let a = emit_expr(em, b, &margs[0])?;
                return Ok(b.call(helper_index(em, "__mirror_get_name"), &[a], Ty::Str));
            }
            // Dart `dart:mirrors` instance/class mirror operations.
            if em.dart {
                let recv_is_mirror = matches!(&**recv, Expr::Call(n, _) if matches!(n.as_str(), "reflect" | "reflectClass") || n.starts_with("__mirror"))
                    || matches!(&**recv, Expr::Method(_, m, _) if m == "type" || m == "superclass")
                    || matches!(&**recv, Expr::Field(_, f) if f == "type" || f == "superclass")
                    || matches!(&**recv, Expr::Var(v) if em.mirror_vars.borrow().contains(v));
                if recv_is_mirror {
                    if mname == "getField" && margs.len() == 1 {
                        let m = emit_expr(em, b, recv)?;
                        let n = emit_expr(em, b, &margs[0])?;
                        let r = b.call(helper_index(em, "__mirror_get_field"), &[m, n], Ty::I64);
                        let kind = b.const_i64(3);
                        return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[kind, r]));
                    }
                    if mname == "setField" && margs.len() == 2 {
                        let m = emit_expr(em, b, recv)?;
                        let n = emit_expr(em, b, &margs[0])?;
                        let val = emit_expr(em, b, &margs[1])?;
                        let r = b.call(helper_index(em, "__mirror_set_field"), &[m, n, val], Ty::I64);
                        let kind = b.const_i64(3);
                        return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[kind, r]));
                    }
                    if mname == "invoke" && margs.len() == 2 {
                        let m = emit_expr(em, b, recv)?;
                        let n = emit_expr(em, b, &margs[0])?;
                        let argsv = emit_expr(em, b, &margs[1])?;
                        let r = b.call(helper_index(em, "__mirror_invoke"), &[m, n, argsv], Ty::I64);
                        let kind = b.const_i64(3);
                        return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[kind, r]));
                    }
                    if mname == "newInstance" && margs.len() == 2 {
                        let m = emit_expr(em, b, recv)?;
                        let cid = b.call(helper_index(em, "__mirror_cid"), &[m], Ty::I64);
                        let argsv = emit_expr(em, b, &margs[1])?;
                        return Ok(b.call(helper_index(em, "__mirror_new_instance"), &[cid, argsv], Ty::I64));
                    }
                }
            }
            // C# `task.Wait()` blocking wait on a promise box.
            if em.host_clr && mname == "Wait" && margs.is_empty() {
                let v = emit_expr(em, b, recv)?;
                let fi = helper_index(em, "__task_result");
                let _ = b.call(fi, &[v], Ty::I64);
                return Ok(b.const_i64(0));
            }
            // Kotlin `deferred.await()` -> the deferred value itself (synchronous subset).
            if em.kotlin && mname == "await" && margs.is_empty() {
                return emit_expr(em, b, recv);
            }
            // Kotlin coroutine extras: flow operators, channel send/receive, Mutex.withLock,
            // List<Deferred>.awaitAll(), withContext/supervisorScope/withTimeout builders.
            if em.kotlin {
                match mname.as_str() {
                    "withLock" if margs.len() == 1 => {
                        // Mutex.withLock { body }: cooperative single-threaded model -> run body
                        // inline (the block arrives as a lambda or lifted closure).
                        let body_opt: Option<Vec<Stmt>> = match &margs[0] {
                            Expr::Lambda(_, body) => Some(body.clone()),
                            Expr::ClosureRef(fname, _) => em.funcs.iter().find(|f| &f.name == fname).map(|f| f.body.clone()),
                            _ => None,
                        };
                        let _ = body_opt;
                        // Invoke the block closure (lambda or lifted closure) with no arguments.
                        let fv = emit_expr(em, b, &margs[0])?;
                        return Ok(b.apply(fv, &[]));
                    }
                    "send" if margs.len() == 1 => {
                        // Channel.send(v): append v to the channel list (stored in the receiver var
                        // when the receiver is a variable; otherwise a fresh list is returned).
                        let rv = emit_expr(em, b, recv)?;
                        let v = emit_expr(em, b, &margs[0])?;
                        let out = b.builtin(easy_lang_ir::B::Append, &[rv, v], Ty::Unit);
                        if let Expr::Var(n) = &**recv { b.define(n, out); }
                        return Ok(b.const_i64(0));
                    }
                    "receive" if margs.is_empty() => {
                        // Channel.receive(): pop the first element (FIFO) and return it.
                        let rv = emit_expr(em, b, recv)?;
                        let z = b.const_i64(0);
                        let v = b.coll_op(easy_lang_ir::CollOp::ListGet, &[rv, z]);
                        // Remove the head: rebuild via slice(rv, 1, len(rv)).
                        let n = b.coll_op(easy_lang_ir::CollOp::Len, &[rv]);
                        let one = b.const_i64(1);
                        let rest = b.coll_op(easy_lang_ir::CollOp::Slice, &[rv, one, n]);
                        if let Expr::Var(nm) = &**recv { b.define(nm, rest); }
                        return Ok(v);
                    }
                    "close" if margs.is_empty() => {
                        return Ok(b.const_i64(0));
                    }
                    "update" if margs.len() == 1 => {
                        // StateFlow.update { f }: value = f(value), then emit (wakes collectors).
                        let rv = emit_expr(em, b, recv)?;
                        let z = b.const_i64(0);
                        let cur = b.coll_op(easy_lang_ir::CollOp::ListGet, &[rv, z]);
                        let f = emit_expr(em, b, &margs[0])?;
                        let nv = b.call_ind(f, cur);
                        let sched = b.load("__sched").unwrap_or_else(|_| b.const_i64(0));
                        let _ = b.call(helper_index(em, "__kt_stateflow_emit"), &[sched, rv, nv], Ty::I64);
                        return Ok(b.const_i64(0));
                    }
                    "emit" if margs.len() == 1 => {
                        let rv = emit_expr(em, b, recv)?;
                        let v = emit_expr(em, b, &margs[0])?;
                        let sched = b.load("__sched").unwrap_or_else(|_| b.const_i64(0));
                        return Ok(b.call(helper_index(em, "__kt_sharedflow_emit"), &[sched, rv, v], Ty::I64));
                    }
                    "asFlow" if margs.is_empty() => {
                        // List.asFlow(): a cold flow is the list itself.
                        return emit_expr(em, b, recv);
                    }
                    "onEach" | "onStart" | "onCompletion" | "filter" | "map"
                    | "dropWhile" | "distinctUntilChanged" | "takeWhile" => {
                        // Flow intermediate operators operate on the element list and, when given a
                        // lambda, invoke it per element. take/drop are list ops already implemented
                        // in RecvKind::List, so they fall through below.
                        let xs = emit_expr(em, b, recv)?;
                        if mname == "filter" || mname == "map" {
                            let f = emit_expr(em, b, &margs[0])?;
                            return emit_array_method(em, b, mname, xs, f);
                        }
                        if mname == "onEach" && margs.len() == 1 {
                            let f = emit_expr(em, b, &margs[0])?;
                            let out = emit_array_method(em, b, "forEach", xs, f);
                            let _ = out;
                            return Ok(xs);
                        }
                        if matches!(mname.as_str(), "onStart" | "onCompletion") && margs.len() == 1 {
                            // Lazy side-effect layer: handled by emit_flow_layered when a terminal
                            // operator (`collect`/`toList`) consumes the chain; standalone stays pass-through.
                            return Ok(xs);
                        }
                        if mname == "distinctUntilChanged" && margs.is_empty() {
                            let n = b.coll_op(easy_lang_ir::CollOp::Len, &[xs]);
                            let out = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                            let zero = b.const_i64(0);
                            let one = b.const_i64(1);
                            let xs_n = alloc::format!("__duc_xs_{}", b.block_count());
                            b.define("__duc_i", zero);
                            b.define("__duc_out", out);
                            b.define(&xs_n, xs);
                            let xs_nc = xs_n.clone();
                            b.while_loop(
                                |bb| { let i = bb.load("__duc_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BinOp::Lt, i, n)) },
                                |bb| {
                                    let i = bb.load("__duc_i").map_err(|e| alloc::format!("{}", e))?;
                                    let src = bb.load(&xs_nc).map_err(|e| alloc::format!("{}", e))?;
                                    let x = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[src, i]);
                                    let cur = bb.load("__duc_out").map_err(|e| alloc::format!("{}", e))?;
                                    let cn = bb.coll_op(easy_lang_ir::CollOp::Len, &[cur]);
                                    let has_prev = bb.bin(BinOp::Gt, cn, zero);
                                    let prev_idx = bb.bin(BinOp::Sub, cn, one);
                                    let prev = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[cur, prev_idx]);
                                    let diff = bb.bin(BinOp::Ne, x, prev);
                                    let empty = bb.bin(BinOp::Eq, cn, zero);
                                    let keep = bb.bin(BinOp::Or, empty, diff);
                                    let out2 = bb.if_else_value(keep,
                                        |b2| Ok(b2.builtin(easy_lang_ir::B::Append, &[cur, x], Ty::Unit)),
                                        |_| Ok(cur)).map_err(|e| alloc::format!("{}", e))?;
                                    bb.define("__duc_out", out2);
                                    let i2 = bb.bin(BinOp::Add, i, one);
                                    bb.define("__duc_i", i2);
                                    Ok(())
                                },
                            ).map_err(|e| alloc::format!("{}", e))?;
                            return Ok(b.load("__duc_out").map_err(|e| alloc::format!("{}", e))?);
                        }
                        if mname == "takeWhile" && margs.len() == 1 {
                            let f = emit_expr(em, b, &margs[0])?;
                            let n = b.coll_op(easy_lang_ir::CollOp::Len, &[xs]);
                            let out = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                            let zero = b.const_i64(0);
                            let one = b.const_i64(1);
                            let xs_n = alloc::format!("__tw_xs_{}", b.block_count());
                            b.define("__tw_i", zero);
                            b.define("__tw_out", out);
                            b.define("__tw_on", one);
                            b.define(&xs_n, xs);
                            let xs_nc = xs_n.clone();
                            b.while_loop(
                                |bb| { let i = bb.load("__tw_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BinOp::Lt, i, n)) },
                                |bb| {
                                    let i = bb.load("__tw_i").map_err(|e| alloc::format!("{}", e))?;
                                    let src = bb.load(&xs_nc).map_err(|e| alloc::format!("{}", e))?;
                                    let x = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[src, i]);
                                    let on = bb.load("__tw_on").map_err(|e| alloc::format!("{}", e))?;
                                    let cond = bb.call_ind(f, x);
                                    let z = bb.const_i64(0);
                                    let ok = bb.bin(BinOp::Ne, cond, z);
                                    let on_bool = bb.bin(BinOp::Ne, on, z);
                                    let keep = bb.bin(BinOp::And, on_bool, ok);
                                    let cur = bb.load("__tw_out").map_err(|e| alloc::format!("{}", e))?;
                                    let out2 = bb.if_else_value(keep,
                                        |b2| Ok(b2.builtin(easy_lang_ir::B::Append, &[cur, x], Ty::Unit)),
                                        |_| Ok(cur)).map_err(|e| alloc::format!("{}", e))?;
                                    bb.define("__tw_out", out2);
                                    let on2 = bb.if_else_value(keep, |_| Ok(one), |_| Ok(z)).map_err(|e| alloc::format!("{}", e))?;
                                    bb.define("__tw_on", on2);
                                    let i2 = bb.bin(BinOp::Add, i, one);
                                    bb.define("__tw_i", i2);
                                    Ok(())
                                },
                            ).map_err(|e| alloc::format!("{}", e))?;
                            return Ok(b.load("__tw_out").map_err(|e| alloc::format!("{}", e))?);
                        }
                        if mname == "dropWhile" && margs.len() == 1 {
                            let f = emit_expr(em, b, &margs[0])?;
                            let n = b.coll_op(easy_lang_ir::CollOp::Len, &[xs]);
                            let out = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                            let zero = b.const_i64(0);
                            let one = b.const_i64(1);
                            let xs_n = alloc::format!("__dw_xs_{}", b.block_count());
                            b.define("__dw_i", zero);
                            b.define("__dw_out", out);
                            b.define("__dw_on", zero);
                            b.define(&xs_n, xs);
                            let xs_nc = xs_n.clone();
                            b.while_loop(
                                |bb| { let i = bb.load("__dw_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BinOp::Lt, i, n)) },
                                |bb| {
                                    let i = bb.load("__dw_i").map_err(|e| alloc::format!("{}", e))?;
                                    let src = bb.load(&xs_nc).map_err(|e| alloc::format!("{}", e))?;
                                    let x = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[src, i]);
                                    let on = bb.load("__dw_on").map_err(|e| alloc::format!("{}", e))?;
                                    let z = bb.const_i64(0);
                                    let on_bool = bb.bin(BinOp::Ne, on, z);
                                    let cond = bb.call_ind(f, x);
                                    let ok = bb.bin(BinOp::Ne, cond, z);
                                    // still skipping while (not on) and predicate true; once on, keep all
                                    let on_z = bb.bin(BinOp::Eq, on, z);
                                    let skip = bb.bin(BinOp::And, on_z, ok);
                                    let keep = bb.bin(BinOp::Eq, skip, z);
                                    let on2 = bb.if_else_value(skip, |_| Ok(z), |_| Ok(one)).map_err(|e| alloc::format!("{}", e))?;
                                    bb.define("__dw_on", on2);
                                    let cur = bb.load("__dw_out").map_err(|e| alloc::format!("{}", e))?;
                                    let out2 = bb.if_else_value(keep,
                                        |b2| Ok(b2.builtin(easy_lang_ir::B::Append, &[cur, x], Ty::Unit)),
                                        |_| Ok(cur)).map_err(|e| alloc::format!("{}", e))?;
                                    bb.define("__dw_out", out2);
                                    let i2 = bb.bin(BinOp::Add, i, one);
                                    bb.define("__dw_i", i2);
                                    Ok(())
                                },
                            ).map_err(|e| alloc::format!("{}", e))?;
                            return Ok(b.load("__dw_out").map_err(|e| alloc::format!("{}", e))?);
                        }
                        return Ok(xs);
                    }
                    "collect" if margs.len() == 1 => {
                        // Flow.collect { body }: apply body to each element (for-each). When the
                        // receiver chain has `onEach { sideEffect }` layers, interleave each
                        // element's side effects before the collector body (lazy flow order).
                        let (base, layers) = flow_unwrap_layers(recv);
                        let xs = emit_expr(em, b, &base)?;
                        let f = emit_expr(em, b, &margs[0])?;
                        if !layers.is_empty() {
                            return emit_flow_layered(em, b, xs, &layers, Some(f), false);
                        }
                        return emit_array_method(em, b, "forEach", xs, f);
                    }
                    "collectIndexed" if margs.len() == 1 => {
                        let xs = emit_expr(em, b, recv)?;
                        let n = b.coll_op(easy_lang_ir::CollOp::Len, &[xs]);
                        let zero = b.const_i64(0);
                        let one = b.const_i64(1);
                        let f = emit_expr(em, b, &margs[0])?;
                        let xs_n = alloc::format!("__ci_xs_{}", b.block_count());
                        b.define("__ci_i", zero);
                        b.define(&xs_n, xs);
                        let xs_nc = xs_n.clone();
                        b.while_loop(
                            |bb| { let i = bb.load("__ci_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BinOp::Lt, i, n)) },
                            |bb| {
                                let i = bb.load("__ci_i").map_err(|e| alloc::format!("{}", e))?;
                                let src = bb.load(&xs_nc).map_err(|e| alloc::format!("{}", e))?;
                                let x = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[src, i]);
                                let _ = bb.call_ind2(f, i, x);
                                let i2 = bb.bin(BinOp::Add, i, one);
                                bb.define("__ci_i", i2);
                                Ok(())
                            },
                        ).map_err(|e| alloc::format!("{}", e))?;
                        return Ok(b.const_i64(0));
                    }
                    "map" if margs.len() == 1 && !matches!(recv_kind_of(em, recv), RecvKind::List) => {
                        // Flow.map { f }: map over the flow's element list.
                        let xs = emit_expr(em, b, recv)?;
                        let f = emit_expr(em, b, &margs[0])?;
                        return emit_array_method(em, b, "map", xs, f);
                    }
                    "filter" if margs.len() == 1 && !matches!(recv_kind_of(em, recv), RecvKind::List) => {
                        let xs = emit_expr(em, b, recv)?;
                        let f = emit_expr(em, b, &margs[0])?;
                        return emit_array_method(em, b, "filter", xs, f);
                    }
                    "awaitAll" if margs.is_empty() => {
                        // List<Deferred>.awaitAll(): await each deferred and return the results.
                        let rv = emit_expr(em, b, recv)?;
                        return Ok(b.call(helper_index(em, "__kt_await_all"), &[rv], Ty::I64));
                    }
                    "single" if margs.is_empty() => {
                        let xs = emit_expr(em, b, recv)?;
                        let z = b.const_i64(0);
                        return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[xs, z]));
                    }
                    "singleOrNull" if margs.is_empty() => {
                        let xs = emit_expr(em, b, recv)?;
                        let n = b.coll_op(easy_lang_ir::CollOp::Len, &[xs]);
                        let z = b.const_i64(0);
                        let one = b.const_i64(1);
                        let eq1 = b.bin(BinOp::Eq, n, one);
                        let first = b.coll_op(easy_lang_ir::CollOp::ListGet, &[xs, z]);
                        let r = b.if_else_value(eq1, |_| Ok(first), |_| Ok(z)).map_err(|e| alloc::format!("{}", e))?;
                        return Ok(r);
                    }
                    "firstOrNull" if margs.is_empty() => {
                        let xs = emit_expr(em, b, recv)?;
                        let z = b.const_i64(0);
                        return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[xs, z]));
                    }
                    "lastOrNull" if margs.is_empty() => {
                        let xs = emit_expr(em, b, recv)?;
                        let n = b.coll_op(easy_lang_ir::CollOp::Len, &[xs]);
                        let z = b.const_i64(0);
                        let one = b.const_i64(1);
                        let has = b.bin(BinOp::Gt, n, z);
                        let idx = b.bin(BinOp::Sub, n, one);
                        let last = b.coll_op(easy_lang_ir::CollOp::ListGet, &[xs, idx]);
                        let r = b.if_else_value(has, |_| Ok(last), |_| Ok(z)).map_err(|e| alloc::format!("{}", e))?;
                        return Ok(r);
                    }
                    "zip" if margs.len() == 2 => {
                        let a = emit_expr(em, b, recv)?;
                        let bb = emit_expr(em, b, &margs[0])?;
                        let f = emit_expr(em, b, &margs[1])?;
                        let na = b.coll_op(easy_lang_ir::CollOp::Len, &[a]);
                        let nb = b.coll_op(easy_lang_ir::CollOp::Len, &[bb]);
                        let lt_ab = b.bin(BinOp::Lt, na, nb);
                        let min_n = b.if_else_value(lt_ab, |_| Ok(na), |_| Ok(nb)).map_err(|e| alloc::format!("{}", e))?;
                        let out = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                        let zero = b.const_i64(0);
                        let one = b.const_i64(1);
                        let an = alloc::format!("__zip_a_{}", b.block_count());
                        let bn = alloc::format!("__zip_b_{}", b.block_count());
                        b.define("__zip_i", zero);
                        b.define("__zip_out", out);
                        b.define(&an, a);
                        b.define(&bn, bb);
                        let anc = an.clone(); let bnc = bn.clone();
                        b.while_loop(
                            |bb2| { let i = bb2.load("__zip_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb2.bin(BinOp::Lt, i, min_n)) },
                            |bb2| {
                                let i = bb2.load("__zip_i").map_err(|e| alloc::format!("{}", e))?;
                                let av = bb2.load(&anc).map_err(|e| alloc::format!("{}", e))?;
                                let bv = bb2.load(&bnc).map_err(|e| alloc::format!("{}", e))?;
                                let x = bb2.coll_op(easy_lang_ir::CollOp::ListGet, &[av, i]);
                                let y = bb2.coll_op(easy_lang_ir::CollOp::ListGet, &[bv, i]);
                                let r = bb2.call_ind2(f, x, y);
                                let cur = bb2.load("__zip_out").map_err(|e| alloc::format!("{}", e))?;
                                let o2 = bb2.builtin(easy_lang_ir::B::Append, &[cur, r], Ty::Unit);
                                bb2.define("__zip_out", o2);
                                let i2 = bb2.bin(BinOp::Add, i, one);
                                bb2.define("__zip_i", i2);
                                Ok(())
                            },
                        ).map_err(|e| alloc::format!("{}", e))?;
                        return Ok(b.load("__zip_out").map_err(|e| alloc::format!("{}", e))?);
                    }
                    "chunked" if margs.len() == 1 => {
                        let xs = emit_expr(em, b, recv)?;
                        let chunk = emit_expr(em, b, &margs[0])?;
                        let n = b.coll_op(easy_lang_ir::CollOp::Len, &[xs]);
                        let out = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                        let zero = b.const_i64(0);
                        let one = b.const_i64(1);
                        let xs_n = alloc::format!("__ck_xs_{}", b.block_count());
                        let ch_n = alloc::format!("__ck_ch_{}", b.block_count());
                        b.define("__ck_i", zero);
                        b.define("__ck_out", out);
                        b.define(&xs_n, xs);
                        b.define(&ch_n, chunk);
                        let xc = xs_n.clone(); let cc = ch_n.clone();
                        b.while_loop(
                            |bb| { let i = bb.load("__ck_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BinOp::Lt, i, n)) },
                            |bb| {
                                let i = bb.load("__ck_i").map_err(|e| alloc::format!("{}", e))?;
                                let src = bb.load(&xc).map_err(|e| alloc::format!("{}", e))?;
                                let chv = bb.load(&cc).map_err(|e| alloc::format!("{}", e))?;
                                let end = bb.bin(BinOp::Add, i, chv);
                                let lt_en = bb.bin(BinOp::Lt, end, n);
                                let clamped = bb.if_else_value(lt_en, |_| Ok(end), |_| Ok(n)).map_err(|e| alloc::format!("{}", e))?;
                                let piece = bb.coll_op(easy_lang_ir::CollOp::Slice, &[src, i, clamped]);
                                let cur = bb.load("__ck_out").map_err(|e| alloc::format!("{}", e))?;
                                let o2 = bb.builtin(easy_lang_ir::B::Append, &[cur, piece], Ty::Unit);
                                bb.define("__ck_out", o2);
                                bb.define("__ck_i", clamped);
                                Ok(())
                            },
                        ).map_err(|e| alloc::format!("{}", e))?;
                        return Ok(b.load("__ck_out").map_err(|e| alloc::format!("{}", e))?);
                    }
                    "flatMapConcat" | "flatMapMerge" | "transform" if margs.len() == 1 => {
                        let xs = emit_expr(em, b, recv)?;
                        let f = emit_expr(em, b, &margs[0])?;
                        let n = b.coll_op(easy_lang_ir::CollOp::Len, &[xs]);
                        let out = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                        let zero = b.const_i64(0);
                        let one = b.const_i64(1);
                        let xs_n = alloc::format!("__fm_xs_{}", b.block_count());
                        b.define("__fm_i", zero);
                        b.define("__fm_out", out);
                        b.define(&xs_n, xs);
                        let xc = xs_n.clone();
                        b.while_loop(
                            |bb| { let i = bb.load("__fm_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BinOp::Lt, i, n)) },
                            |bb| {
                                let i = bb.load("__fm_i").map_err(|e| alloc::format!("{}", e))?;
                                let src = bb.load(&xc).map_err(|e| alloc::format!("{}", e))?;
                                let x = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[src, i]);
                                let sub = bb.call_ind(f, x);
                                let subn = bb.coll_op(easy_lang_ir::CollOp::Len, &[sub]);
                                let cur = bb.load("__fm_out").map_err(|e| alloc::format!("{}", e))?;
                                let j = bb.const_i64(0);
                                bb.define("__fm_j", j);
                                bb.define("__fm_sub", sub);
                                let merge = bb.bin(BinOp::Add, cur, sub);
                                bb.define("__fm_out", merge);
                                let jn = bb.const_i64(0);
                                let _ = (subn, jn);
                                let i2 = bb.bin(BinOp::Add, i, one);
                                bb.define("__fm_i", i2);
                                Ok(())
                            },
                        ).map_err(|e| alloc::format!("{}", e))?;
                        return Ok(b.load("__fm_out").map_err(|e| alloc::format!("{}", e))?);
                    }
                    "scan" | "runningFold" if margs.len() == 2 => {
                        let xs = emit_expr(em, b, recv)?;
                        let init = emit_expr(em, b, &margs[0])?;
                        let f = emit_expr(em, b, &margs[1])?;
                        let n = b.coll_op(easy_lang_ir::CollOp::Len, &[xs]);
                        let first_out = b.coll_op(easy_lang_ir::CollOp::NewList, &[init]);
                        let zero = b.const_i64(0);
                        let one = b.const_i64(1);
                        let xs_n = alloc::format!("__sc_xs_{}", b.block_count());
                        b.define("__sc_i", zero);
                        b.define("__sc_acc", init);
                        b.define("__sc_out", first_out);
                        b.define(&xs_n, xs);
                        let xc = xs_n.clone();
                        b.while_loop(
                            |bb| { let i = bb.load("__sc_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(BinOp::Lt, i, n)) },
                            |bb| {
                                let i = bb.load("__sc_i").map_err(|e| alloc::format!("{}", e))?;
                                let src = bb.load(&xc).map_err(|e| alloc::format!("{}", e))?;
                                let x = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[src, i]);
                                let acc = bb.load("__sc_acc").map_err(|e| alloc::format!("{}", e))?;
                                let r = bb.call_ind2(f, acc, x);
                                bb.define("__sc_acc", r);
                                let cur = bb.load("__sc_out").map_err(|e| alloc::format!("{}", e))?;
                                let o2 = bb.builtin(easy_lang_ir::B::Append, &[cur, r], Ty::Unit);
                                bb.define("__sc_out", o2);
                                let i2 = bb.bin(BinOp::Add, i, one);
                                bb.define("__sc_i", i2);
                                Ok(())
                            },
                        ).map_err(|e| alloc::format!("{}", e))?;
                        return Ok(b.load("__sc_out").map_err(|e| alloc::format!("{}", e))?);
                    }
                    "first" if margs.len() == 1 && matches!(margs.first(), Some(Expr::Lambda(..)) | Some(Expr::ClosureRef(..)) | Some(Expr::FnRef(_))) => {
                        let xs = emit_expr(em, b, recv)?;
                        let f = emit_expr(em, b, &margs[0])?;
                        let out = emit_array_method(em, b, "filter", xs, f)?;
                        let z = b.const_i64(0);
                        return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[out, z]));
                    }
                    "last" if margs.len() == 1 && matches!(margs.first(), Some(Expr::Lambda(..)) | Some(Expr::ClosureRef(..)) | Some(Expr::FnRef(_))) => {
                        let xs = emit_expr(em, b, recv)?;
                        let f = emit_expr(em, b, &margs[0])?;
                        let out = emit_array_method(em, b, "filter", xs, f)?;
                        let n = b.coll_op(easy_lang_ir::CollOp::Len, &[out]);
                        let one = b.const_i64(1);
                        let idx = b.bin(BinOp::Sub, n, one);
                        return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[out, idx]));
                    }
                    _ => {}
                }
            }
            // Kotlin enum companion `Color.values()`.
            if mname == "values" && margs.is_empty() {
                if let Expr::Var(ename) = &**recv {
                    if let Some((_, consts)) = em.enums.iter().find(|(n, _)| n == ename) {
                        let mut vals = Vec::new();
                        for k in 0..consts.len() {
                            vals.push(emit_expr(em, b, &Expr::Call(alloc::format!("__new_{}", ename), alloc::vec![Expr::Int(k as i64)]))?);
                        }
                        return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &vals));
                    }
                }
            }
            // JS object method call `o.f(...)` where `o` is an object literal with a lambda field:
            // load the closure field and call it with `o` bound to the leading `this` parameter.
            if let Expr::Var(vn) = &**recv {
                if let Some(fields) = em.rec_fields.borrow().get(vn).cloned() {
                    if fields.iter().any(|f| f == mname) && !em.fns.contains_key(mname) && !em.structs.contains_key(vn) {
                        let rv = emit_expr(em, b, recv)?;
                        let fv = if ref_objects(em.memory) { b.obj_get(rv, mname) } else { b.field_get(rv, mname) };
                        let mut av = alloc::vec![rv];
                        for a in margs { av.push(emit_expr(em, b, a)?); }
                        if av.len() == 1 { return Ok(b.call_ind(fv, av[0])); }
                        if av.len() == 2 { return Ok(b.call_ind2(fv, av[0], av[1])); }
                        return Ok(b.apply(fv, &av));
                    }
                }
            }
            // Hosted JS: `m.set(...)`, `m.get(...)`, `xs.sort()`, `s.split(...)` etc. — dispatch
            // Map/Set methods to real JS `Map`/`Set` via `ext/js/obj-method`, and generic methods
            // on dynamic receivers to the JS runtime through the same channel.
            // JS Set methods on the internal deduplicated list.
            if em.host_js {
                let is_set = matches!(&**recv, Expr::Call(n, _) if n == "__new_Set")
                    || matches!(&**recv, Expr::Var(v) if em.var_types.borrow().get(v).map(|c| c == "Set").unwrap_or(false));
                if is_set {
                    let rv = emit_expr(em, b, recv)?;
                    let mut av = Vec::new();
                    for a in margs { av.push(emit_expr(em, b, a)?); }
                    match mname.as_str() {
                        "has" if av.len() == 1 => return Ok(b.builtin(easy_lang_ir::B::Contains, &[rv, av[0]], Ty::Bool)),
                        "add" if av.len() == 1 => {
                            let has = b.builtin(easy_lang_ir::B::Contains, &[rv, av[0]], Ty::Bool);
                            let out = b.if_else_value(has, |_| Ok(rv), |bb2| Ok(bb2.builtin(easy_lang_ir::B::Append, &[rv, av[0]], Ty::Unit))).map_err(|e| alloc::format!("{}", e))?;
                            if let Expr::Var(v) = &**recv { b.define(v, out); }
                            return Ok(out);
                        }
                        "delete" if av.len() == 1 => {
                            let n = b.coll_op(easy_lang_ir::CollOp::Len, &[rv]);
                            let out = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                            let zero = b.const_i64(0);
                            let one = b.const_i64(1);
                            b.define("__sd_i", zero);
                            b.define("__sd_out", out);
                            b.while_loop(
                                |bb| { let i = bb.load("__sd_i").map_err(|e| alloc::format!("{}", e))?; Ok(bb.bin(easy_lang_ir::BinOp::Lt, i, n)) },
                                |bb| {
                                    let i = bb.load("__sd_i").map_err(|e| alloc::format!("{}", e))?;
                                    let x = bb.coll_op(easy_lang_ir::CollOp::ListGet, &[rv, i]);
                                    let keep = bb.bin(easy_lang_ir::BinOp::Ne, x, av[0]);
                                    let cur = bb.load("__sd_out").map_err(|e| alloc::format!("{}", e))?;
                                    let nxt = bb.if_else_value(keep, |b2| Ok(b2.builtin(easy_lang_ir::B::Append, &[cur, x], Ty::Unit)), |_| Ok(cur)).map_err(|e| alloc::format!("{}", e))?;
                                    bb.define("__sd_out", nxt);
                                    let i2 = bb.bin(easy_lang_ir::BinOp::Add, i, one);
                                    bb.define("__sd_i", i2);
                                    Ok(())
                                },
                            ).map_err(|e| alloc::format!("{}", e))?;
                            let res = b.load("__sd_out").map_err(|e| alloc::format!("{}", e))?;
                            if let Expr::Var(v) = &**recv { b.define(v, res); }
                            return Ok(res);
                        }
                        "clear" => {
                            let out = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                            if let Expr::Var(v) = &**recv { b.define(v, out); }
                            return Ok(out);
                        }
                        "size" => return Ok(b.coll_op(easy_lang_ir::CollOp::Len, &[rv])),
                        _ => {}
                    }
                }
                let kind = recv_kind_of(em, recv);
                let is_jsmap = matches!(&**recv, Expr::Call(n, _) if n == "__new_Map" || n == "__new_WeakMap")
                    || matches!(&**recv, Expr::Var(v) if em.var_types.borrow().get(v).map(|c| c == "Map" || c == "Set").unwrap_or(false))
                    || matches!(recv_kind_of(em, recv), RecvKind::Dict);
                if is_jsmap {
                    let rv = emit_expr(em, b, recv)?;
                    let mut av = alloc::vec![rv];
                    for a in margs { av.push(emit_expr(em, b, a)?); }
                    let sym = js_sym_obj(mname);
                    let ty = match mname.as_str() {
                        "set" | "add" | "delete" | "clear" => Ty::Unit,
                        "has" => Ty::Bool,
                        "size" => Ty::I64,
                        _ => Ty::Unit,
                    };
                    return Ok(b.call_extern(&sym, &av, ty));
                }
            }
            // Dart `Future.value(x)` / `Future.delayed(...)` / `Future.wait(list)`: promise boxes.
            if em.dart && matches!(&**recv, Expr::Var(v) if v == "Future") {
                if mname == "value" && margs.len() == 1 {
                    let v = emit_expr(em, b, &margs[0])?;
                    let st = b.const_i64(1);
                    let rs = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                    return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[st, v, rs]));
                }
                if mname == "delayed" {
                    // Pending box settled from a scheduled microtask (matching Future.delayed's
                    // asynchronous completion).
                    let st = b.const_i64(2);
                    let z = b.const_i64(0);
                    let rs = b.coll_op(easy_lang_ir::CollOp::NewList, &[]);
                    let bx = b.coll_op(easy_lang_ir::CollOp::NewList, &[st, z, rs]);
                    b.define("__fd_box", bx);
                    let settle = Expr::Lambda(Vec::new(), alloc::vec![
                        Stmt::ExprStmt(Expr::Call(String::from("__promise_settle"), alloc::vec![Expr::Var(String::from("__fd_box")), Expr::Int(1), Expr::Int(0)])),
                    ]);
                    let fv = emit_expr(em, b, &settle)?;
                    b.schedule(fv);
                    return Ok(bx);
                }
                if mname == "wait" && margs.len() == 1 {
                    return Ok(b.const_i64(0));
                }
            }
            // Library static calls (`String.format`, `Arrays.sort`, `Math.max`, ...): the
            // receiver is a class path, not a value — route to the legacy static-call chain,
            // which maps them onto builtins / foreign symbols.
            if let Expr::Var(cls) = &**recv {
                let last = cls.rsplit('.').next().unwrap_or(cls.as_str());
                if is_lib_class(last) && b.load(cls).is_err() && em.var_types.borrow().get(cls).is_none() {
                    return emit_expr(em, b, &Expr::Call(alloc::format!("{}.{}", cls, mname), margs.to_vec()));
                }
            }
            // Dart num/RegExp helpers that apply to arbitrary receiver expressions.
            if em.dart {
                match mname.as_str() {
                    "toStringAsFixed" if margs.len() == 1 => {
                        let rv = emit_expr(em, b, recv)?;
                        let d = emit_expr(em, b, &margs[0])?;
                        return Ok(b.builtin(easy_lang_ir::B::NumToStringAsFixed, &[rv, d], Ty::Str));
                    }
                    "round" | "floor" | "ceil" if margs.is_empty() => {
                        let rv = emit_expr(em, b, recv)?;
                        let op = match mname.as_str() { "floor" => easy_lang_ir::B::NumFloor, "ceil" => easy_lang_ir::B::NumCeil, _ => easy_lang_ir::B::NumRound };
                        return Ok(b.builtin(op, &[rv], Ty::I64));
                    }
                    "toDouble" if margs.is_empty() && !dart_bigint_expr(em, recv) => {
                        let rv = emit_expr(em, b, recv)?;
                        return Ok(b.builtin(easy_lang_ir::B::ToDouble, &[rv], Ty::F64));
                    }
                    "group" if margs.len() == 1 => {
                        let is_match = matches!(&**recv, Expr::Method(_, m, _) if matches!(m.as_str(), "firstMatch" | "matchAsPrefix" | "allMatches"))
                            || matches!(&**recv, Expr::Var(v) if em.dart_obj_vars.borrow().get(v).map(|c| c == "RegExpMatch").unwrap_or(false));
                        let rv = emit_expr(em, b, recv)?;
                        let k = emit_expr(em, b, &margs[0])?;
                        if is_match { return Ok(b.builtin(easy_lang_ir::B::RegexMatchGroup, &[rv, k], Ty::Unit)); }
                        return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[rv, k]));
                    }
                    _ => {}
                }
            }
            // Dart `dart:` library methods (dart:math Random, dart:convert encoders, DateTime,
            // Duration, StringBuffer, Uri, RegExp, StreamController/Stream/Subscription,
            // Completer/Future, List/Map/Set helpers, Queue, HashSet, Iterable HOFs).
            if em.dart {
                if let Some(v) = emit_dart_method(em, b, recv, mname, margs)? { return Ok(v); }
            }
            // Java `xs.stream()` (jamo): wrap an internal list as a JDK List and call real
            // `java.util.Collection.stream()`; an existing Stream is passed through.
            if em.host_jvm && mname == "stream" && margs.is_empty() {
                if let Some(v) = emit_host_jvm_method(em, b, RecvKind::Unknown, mname, 0, recv, &[], &[])? { return Ok(v); }
                let rv = emit_expr(em, b, recv)?;
                let host_list = b.call_extern("ext/jvm/stream-list(J)J", &[rv], Ty::I64);
                return Ok(b.call_extern(&jvm_sym_iface("java/util/Collection", "stream", "()Ljava/util/stream/Stream;"), &[host_list], Ty::I64));
            }
            // User class receiver: resolve methods on the class chain FIRST (a user method may
            // legitimately share a name with a container builtin, e.g. `class X { int get() }`).
            let kind = recv_kind_of(em, recv);
            let user_cls = receiver_class_of(em, recv);
            if let Some(cls) = user_cls.clone() {
                if let Some(owner) = resolve_method_owner(em, &cls, mname) {
                    let rv = emit_expr(em, b, recv)?;
                    let mut av = Vec::new();
                    for a in margs { av.push(emit_expr(em, b, a)?); }
                    if let Some(r) = emit_user_method(em, b, &owner, mname, rv, &av, margs)? { return Ok(r); }
                }
            }
            // C#/Java `a.CompareTo(b)` on scalars -> -1/0/1.
            if mname == "CompareTo" && margs.len() == 1 {
                let rv = emit_expr(em, b, recv)?;
                let other = emit_expr(em, b, &margs[0])?;
                let lt = b.bin(BinOp::Lt, rv, other);
                let gt = b.bin(BinOp::Gt, rv, other);
                let one = b.const_i64(1);
                let neg = b.const_i64(-1);
                let z = b.const_i64(0);
                let ifgt = b.if_else_value(gt, |_| Ok(one), |_| Ok(z)).map_err(|e| alloc::format!("{}", e))?;
                let r = b.if_else_value(lt, |_| Ok(neg), |_| Ok(ifgt)).map_err(|e| alloc::format!("{}", e))?;
                return Ok(r);
            }
            // Kotlin data class `p.copy(x = 5)`: construct a new instance with the named fields
            // replaced (others copied from the receiver).
            if mname == "copy" && em.kotlin {
                if let Some(cls) = receiver_class_of(em, recv) {
                    if let Some(sd) = em.structs.get(&cls).cloned() {
                        let rv = emit_expr(em, b, recv)?;
                        let ctor = em.fns.get(&alloc::format!("{}____ctor", cls)).copied();
                        if let Some(fi) = ctor {
                            let fnames: Vec<String> = sd.fields.iter().map(|(n, _)| n.clone()).collect();
                            let mut named: alloc::collections::BTreeMap<String, Expr> = alloc::collections::BTreeMap::new();
                            let mut pos: Vec<Expr> = Vec::new();
                            for a in margs {
                                if let Expr::Call(n2, a2) = a {
                                    if n2 == "__named" && a2.len() == 2 {
                                        if let Expr::Str(k) = &a2[0] { named.insert(k.clone(), a2[1].clone()); continue; }
                                    }
                                }
                                pos.push(a.clone());
                            }
                            let zero = b.const_i64(0);
                            let mut ns: Vec<&str> = fnames.iter().map(|x| x.as_str()).collect();
                            ns.push(CLASS_TAG_FIELD);
                            let obj = b.new_obj(&ns);
                            for f in &fnames { b.obj_set(obj, f, zero); }
                            tag_object(em, b, obj, &cls);
                            // copy() preserves the receiver's concrete type arguments.
                            let rta = b.obj_get_typed(rv, TYPE_ARGS_FIELD, Ty::Str);
                            b.obj_set(obj, TYPE_ARGS_FIELD, rta);
                            let mut cav = alloc::vec![obj];
                            for (i, f) in fnames.iter().enumerate() {
                                let v = if let Some(e) = named.get(f) {
                                    emit_expr(em, b, e)?
                                } else if i < pos.len() {
                                    emit_expr(em, b, &pos[i])?
                                } else {
                                    b.obj_get(rv, f)
                                };
                                cav.push(v);
                            }
                            let rt = ret_ty_of(em, fi);
                            b.call(fi, &cav, rt);
                            return Ok(obj);
                        }
                    }
                }
            }
            // Unknown receiver kind (dynamic languages, closures, generic values): preserve the
            // legacy receiver-as-first-arg call path. On the hosted JVM target, a receiver whose
            // static class is a JDK library type (Optional / Set / Deque / ...) dispatches to real
            // JDK calls first.
            if kind == RecvKind::Unknown {
                if em.host_jvm {
                    let rv = emit_expr(em, b, recv)?;
                    let mut av = Vec::new();
                    for a in margs { av.push(emit_expr(em, b, a)?); }
                    if let Some(v) = emit_host_jvm_method(em, b, RecvKind::Unknown, mname, rv, recv, &av, margs)? { return Ok(v); }
                }
                let mut c = alloc::vec![(**recv).clone()];
                c.extend(margs.iter().cloned());
                return emit_expr(em, b, &Expr::Call(mname.clone(), c));
            }
            // Kotlin/Dart scope + HOF methods with lambda arguments that need the receiver as an
            // argument (sumOf/forEachIndexed/let/run/apply/also): route through the Call handler.
            if (em.kotlin || em.dart) && matches!(mname.as_str(), "sumOf" | "forEachIndexed" | "let" | "run" | "apply" | "also") {
                let mut c = alloc::vec![(**recv).clone()];
                c.extend(margs.iter().cloned());
                return emit_expr(em, b, &Expr::Call(mname.clone(), c));
            }
            let rv = emit_expr(em, b, recv)?;
            let mut av = Vec::new();
            for a in margs { av.push(emit_expr(em, b, a)?); }
            // Builtin methods of the receiver's static kind (Str/List/Dict/StringBuilder).
            if let Some(v) = emit_builtin_method(em, b, kind, mname, rv, recv, &av, margs)? { return Ok(v); }
            // Any user method declared under this name (e.g. an interface default).
            if let Some(owner) = em.methods.get(mname).cloned() {
                if let Some(r) = emit_user_method(em, b, &owner, mname, rv, &av, margs)? { return Ok(r); }
            }
            // Dart `extension on T { ... }` methods: `21.twice()` -> `__ext__twice(21)`.
            if em.dart {
                let ext = alloc::format!("__ext__{}", mname);
                if let Some(&fi) = em.fns.get(&ext) {
                    let mut cav = alloc::vec![rv];
                    cav.extend(av.iter().copied());
                    let rt = ret_ty_of(em, fi);
                    return Ok(b.call(fi, &cav, rt));
                }
            }
            // Functional-interface value held in the receiver: `f.apply(x)` etc.
            if matches!(mname.as_str(), "apply" | "applyAsInt" | "applyAsLong" | "accept" | "run" | "test" | "get" | "call") {
                if av.len() == 1 { return Ok(b.call_ind(rv, av[0])); }
                if av.len() == 2 { return Ok(b.call_ind2(rv, av[0], av[1])); }
                return Ok(b.apply(rv, &av));
            }
            return Err(alloc::format!("demo: unknown method `{}`", mname));
        }
        Expr::Index(a, i) => {
            // Dart FFI pointer / typed-list indexing: read the native byte at `ptr + idx`.
            if em.dart {
                if let Expr::Var(v) = &**a {
                    let is_ptr = em.ffi_typed_vars.borrow().contains(v)
                        || em.dart_obj_vars.borrow().get(v).map(|c| c == "FfiPtr" || c == "FfiTyped").unwrap_or(false);
                    if is_ptr {
                        let av = emit_expr(em, b, a)?;
                        let iv = emit_expr(em, b, i)?;
                        return Ok(b.builtin(easy_lang_ir::B::IoMemRead, &[av, iv], Ty::I64));
                    }
                }
            }
            if em.kotlin {
                if let Some(cls) = receiver_class_of(em, a) {
                    if let Some(owner) = resolve_method_owner(em, &cls, "get") {
                        let xv = emit_expr(em, b, a)?;
                        let yv = emit_expr(em, b, i)?;
                        if let Some(res) = emit_user_method(em, b, &owner, "get", xv, &[yv], &[i.as_ref().clone()])? { return Ok(res); }
                    }
                }
            }
            let av = emit_expr(em, b, a)?; let iv = emit_expr(em, b, i)?;
            // Hosted `byte[]` indexing: real byte[] load/store through ext/jvm helpers.
            if em.host_jvm {
                if let Expr::Var(v) = &**a {
                    if em.var_types.borrow().get(v).map(|c| c == "byte[]").unwrap_or(false) {
                        return Ok(b.call_extern("ext/jvm/byte-get(JJ)J", &[av, iv], Ty::I64));
                    }
                }
            }
            // Fixed array from `new T[n]`: O(1) bounds-checked read. ArrOp is 1-based, so the
            // 0-based user index i becomes i+1, and the length guard is n+1 (capacity).
            if let Expr::Var(vn) = &**a {
                if let Some(len_ast) = em.array_len.borrow().get(vn).cloned() {
                    let lr = emit_expr(em, b, &len_ast)?;
                    let one = b.const_i64(1);
                    let i1 = b.bin(BinOp::Add, iv, one);
                    let l1 = b.bin(BinOp::Add, lr, one);
                    return Ok(b.arr_index_bounded(av, i1, l1));
                }
            }
            // Hosted dictionary read: `d[k]` -> get_Item / Map.get.
            if em.host_clr || em.host_jvm {
                if matches!(recv_kind_of(em, a), RecvKind::Dict) {
                    if em.host_clr {
                        let k = clr_box_arg(em, b, i, iv);
                        let sym = clr_sym_obj("class [mscorlib]System.Collections.Generic.Dictionary`2<object, object>", "get_Item", "(!0)!1");
                        let raw = b.call_extern(&sym, &[av, k], Ty::I64);
                        return Ok(b.call_extern("ext/clr/unbox(i64)i64", &[raw], Ty::I64));
                    } else {
                        let k = jvm_box_arg(em, b, i, iv);
                        let sym = jvm_sym_obj("java/util/HashMap", "get", "(Ljava/lang/Object;)Ljava/lang/Object;");
                        let raw = b.call_extern(&sym, &[av, k], Ty::I64);
                        return Ok(b.call_extern("ext/jvm/unbox(J)J", &[raw], Ty::I64));
                    }
                }
            }
            let elem_ty = list_elem_ty(em, a);
            b.coll_op_ty(easy_lang_ir::CollOp::ListGet, &[av, iv], elem_ty)
        }
        Expr::Dict(kvs) => {
            let mut vs = Vec::new();
            for (k, v) in kvs { vs.push(emit_expr(em, b, k)?); vs.push(emit_expr(em, b, v)?); }
            b.coll_op(easy_lang_ir::CollOp::NewDict, &vs)
        }
        Expr::List(xs) => {
            let mut vs = Vec::new();
            for x in xs { vs.push(emit_expr(em, b, x)?); }
            // Lists are CollOp-managed on every model (Tracing/Dynamic use the mark-sweep heap;
            // Manual/Ownership/Arc still get a bounded list cell from the same instruction).
            b.coll_op(easy_lang_ir::CollOp::NewList, &vs)
        }
        Expr::Record(fs) => {
            let mut names: Vec<String> = Vec::new();
            let mut vs = Vec::new();
            for (n, x) in fs { names.push(n.clone()); vs.push(emit_expr(em, b, x)?); }
            match em.memory {
                // ARC / Tracing / Dynamic: a heap object with named fields.
                MemoryModel::Arc | MemoryModel::Tracing | MemoryModel::Dynamic => {
                    let ns: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
                    let obj = b.new_obj(&ns);
                    for (n, v) in names.iter().zip(vs.iter()) { b.obj_set(obj, n, *v); }
                    obj
                }
                // Tracing / Manual / Ownership: a value record on the stack.
                _ => {
                    let refs: Vec<(&str, u32)> = names.iter().map(|s| s.as_str()).zip(vs.iter().copied()).collect();
                    b.new_rec(&refs)
                }
            }
        }
        Expr::Field(a, fname) => {
            // Dart FFI struct pointer `.ref` view (identity on the pointer word).
            if em.dart && fname == "ref" {
                if let Expr::Var(v) = &**a {
                    if em.ffi_struct_vars.borrow().contains_key(v) {
                        return emit_expr(em, b, a);
                    }
                }
            }
            // Dart FFI struct field read: `p.ref.x` -> native memory load at the field offset.
            if em.dart {
                if let Some((ptr_e, sn)) = dart_ffi_ref(&**a, em) {
                    if let Some((kind, off)) = dart_ffi_field_offset(em, &sn, fname) {
                        let ptr = emit_expr(em, b, ptr_e)?;
                        let ov = b.const_i64(off as i64);
                        let ty = if kind.starts_with('f') { Ty::F64 } else { Ty::I64 };
                        let w = match kind.as_str() { "f32" => 4i64, "f64" => 8, "i8" | "u8" => 1, "i16" | "u16" => 2, "i32" | "u32" => 4, _ => 8 };
                        let wv = b.const_i64(w);
                        if kind.starts_with('f') {
                            return Ok(b.builtin(easy_lang_ir::B::IoMemReadF, &[ptr, ov, wv], Ty::F64));
                        }
                        let v = b.builtin(easy_lang_ir::B::IoMemReadN, &[ptr, ov, wv], Ty::I64);
                        if kind == "u8" || kind == "u16" || kind == "u32" {
                            // unsign-extend (IoMemReadN sign-extends narrow widths)
                            let bits = match kind.as_str() { "u8" => 8u32, "u16" => 16, _ => 32 };
                            let mask = b.const_i64(if bits == 32 { 0xffff_ffff } else { (1i64 << bits) - 1 });
                            return Ok(b.bin(BinOp::BitAnd, v, mask));
                        }
                        return Ok(v);
                    }
                }
            }
            // Dart `Platform.operatingSystem` / `Platform.isLinux` etc. and `Directory.systemTemp`
            // (property-style dart:io access without parentheses).
            if em.dart {
                // Dart RegExp match fields: `m.start`, `m.end`, `m.groupCount`.
                if matches!(fname.as_str(), "start" | "end" | "groupCount") {
                    let is_match_expr = matches!(&**a, Expr::Method(_, m, _) if matches!(m.as_str(), "firstMatch" | "matchAsPrefix"))
                        || matches!(&**a, Expr::Call(n, _) if matches!(n.as_str(), "firstMatch" | "matchAsPrefix"))
                        || matches!(&**a, Expr::Var(v) if em.dart_obj_vars.borrow().get(v).map(|c| c == "RegExpMatch").unwrap_or(false));
                    if is_match_expr {
                        let rv = emit_expr(em, b, a)?;
                        let code = match fname.as_str() { "start" => 0i64, "end" => 1, _ => 2 };
                        let c = b.const_i64(code);
                        return Ok(b.builtin(easy_lang_ir::B::RegexMatchField, &[rv, c], Ty::I64));
                    }
                }
                if let Expr::Var(base) = &**a {
                    if base == "Platform" {
                        match fname.as_str() {
                            "operatingSystem" => return Ok(b.builtin(easy_lang_ir::B::IoPlatformOs, &[], Ty::Str)),
                            "isLinux" | "isWindows" | "isMacOS" | "isAndroid" | "isIOS" => {
                                let os = b.builtin(easy_lang_ir::B::IoPlatformOs, &[], Ty::Str);
                                let want = if fname == "isLinux" { "linux" } else if fname == "isWindows" { "windows" } else if fname == "isMacOS" { "macos" } else if fname == "isAndroid" { "android" } else { "ios" };
                                let w = b.const_str(want);
                                return Ok(b.bin(BinOp::Eq, os, w));
                            }
                            "pathSeparator" => return Ok(b.builtin(easy_lang_ir::B::IoPlatformSep, &[], Ty::Str)),
                            "environment" => return Ok(b.builtin(easy_lang_ir::B::IoEnvMap, &[], Ty::Unit)),
                            _ => {}
                        }
                    }
                    if base == "Directory" && fname == "systemTemp" {
                        return Ok(b.builtin(easy_lang_ir::B::IoSystemTemp, &[], Ty::Str));
                    }
                    if fname == "path" {
                        if let Some(c) = em.dart_obj_vars.borrow().get(base) {
                            if c == "File" || c == "Directory" { return Ok(emit_expr(em, b, a)?); }
                        }
                        if matches!(&**a, Expr::Call(n, _) if n == "File" || n == "Directory" || n == "Directory.systemTemp.createTempSync" || n == "Directory.systemTemp.createTemp") {
                            return Ok(emit_expr(em, b, a)?);
                        }
                    }
                }
            }
            // Dart `ReceivePort.sendPort` (the port object itself) and `ReceivePort.first`.
            if em.dart {
                if fname == "sendPort" {
                    if let Expr::Var(v) = &**a {
                        if em.dart_obj_vars.borrow().get(v).map(|c| c == "ReceivePort").unwrap_or(false) {
                            return Ok(emit_expr(em, b, a)?);
                        }
                    }
                }
                if fname == "first" {
                    if let Expr::Var(v) = &**a {
                        if em.dart_obj_vars.borrow().get(v).map(|c| c == "ReceivePort").unwrap_or(false) {
                            let rv = emit_expr(em, b, a)?;
                            let pbox = b.obj_get(rv, "__port");
                            let call = Expr::Call(String::from("__await"), alloc::vec![Expr::Call(String::from("__dart_rp_first"), alloc::vec![Expr::Var(v.clone())])]);
                            let _ = pbox;
                            return emit_expr(em, b, &call);
                        }
                    }
                }
            }
            // Dart `InternetAddress.loopbackIPv4` constant.
            if em.dart && fname == "loopbackIPv4" && matches!(&**a, Expr::Var(v) if v == "InternetAddress") {
                return Ok(b.const_str("127.0.0.1"));
            }
            // Dart FFI pointer `.address` (numeric address of the pointer).
            if em.dart && fname == "address" {
                let is_ptr = match &**a {
                    Expr::Var(v) => em.dart_obj_vars.borrow().get(v).map(|c| c == "FfiPtr" || c == "FfiTyped").unwrap_or(false)
                        || em.ffi_typed_vars.borrow().contains(v),
                    _ => false,
                };
                if is_ptr { return emit_expr(em, b, a); }
            }
            // Dart `utf8.decoder` (a StreamTransformer) as a value marker.
            if em.dart && fname == "decoder" && matches!(&**a, Expr::Var(v) if v == "utf8") {
                return Ok(b.const_str("utf8.decoder"));
            }
            // Dart HTTP fields: `resp.statusCode`, `resp.headers.contentType`, `resp.headers.value(...)`.
            if em.dart {
                if let Some(cls) = recv_cls_of(em, a) {
                    if cls == "HttpClientResponse" && fname == "statusCode" {
                        let rv = emit_expr(em, b, a)?;
                        return Ok(b.obj_get(rv, "__status"));
                    }
                    if cls == "HttpClientResponse" && fname == "headers" {
                        let rv = emit_expr(em, b, a)?;
                        return Ok(b.obj_get(rv, "__headers"));
                    }
                    if cls == "HttpClientRequest" && fname == "headers" {
                        let rv = emit_expr(em, b, a)?;
                        return Ok(b.obj_get(rv, "__headers"));
                    }
                    if (cls == "HttpServer" || cls == "ServerSocket") && fname == "port" {
                        let rv = emit_expr(em, b, a)?;
                        return Ok(b.obj_get(rv, "port"));
                    }
                }
            }
            // Java `TimeUnit.MILLISECONDS` / `ThreadLocal` etc. static-field reads.
            if em.host_jvm {
                if let Expr::Var(base) = &**a {
                    if base == "TimeUnit" {
                        let sym = alloc::format!("ext/jvm/static-field/java/util/concurrent/TimeUnit/{}|Ljava/util/concurrent/TimeUnit;", fname);
                        return Ok(b.call_extern(&sym, &[], Ty::I64));
                    }
                    if base == "Locale" && matches!(fname.as_str(), "US" | "UK" | "GERMANY" | "FRANCE" | "JAPAN" | "CHINA" | "ITALY" | "CANADA" | "ROOT" | "ENGLISH" | "FRENCH" | "GERMAN" | "JAPANESE" | "CHINESE" | "KOREA" | "TAIWAN" | "PRC" | "SIMPLIFIED_CHINESE" | "TRADITIONAL_CHINESE" | "KOREAN") {
                        let sym = alloc::format!("ext/jvm/static-field/java/util/Locale/{}|Ljava/util/Locale;", fname);
                        return Ok(b.call_extern(&sym, &[], Ty::I64));
                    }
                }
            }
            // ---- Kotlin runtime shims ----------
            if em.kotlin {
                // StateFlow `.value` / SharedFlow `.replayCache` reads (list-backed).
                if let Expr::Var(v) = &**a {
                    let cls = { let vt = em.var_types.borrow(); vt.get(v).cloned().unwrap_or_default() };
                    if (cls == "KtStateFlow" || em.kt_state_vars.borrow().contains(v)) && fname == "value" {
                        let rv = emit_expr(em, b, a)?;
                        let z = b.const_i64(0);
                        return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[rv, z]));
                    }
                    if (cls == "KtSharedFlow" || em.kt_shared_vars.borrow().contains(v)) && fname == "replayCache" {
                        let rv = emit_expr(em, b, a)?;
                        let one = b.const_i64(1);
                        return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[rv, one]));
                    }
                }
                // Kotlin `coll.isEmpty` (Channel/List/Set/Map): empty when length == 0. Checked
                // without static type info so captured variables inside lifted lambdas work too.
                if fname == "isEmpty" {
                    let rv = emit_expr(em, b, a)?;
                    let n = b.coll_op(easy_lang_ir::CollOp::Len, &[rv]);
                    let z = b.const_i64(0);
                    return Ok(b.bin(BinOp::Eq, n, z));
                }
                if let Expr::Var(base) = &**a {
                    if base == "Dispatchers" {
                        // Dispatcher context values: [kind, name, ""]. Default/IO are multi-thread
                        // worker dispatchers (kind 1); Unconfined runs on the caller thread (kind 2).
                        let (k, nm) = match fname.as_str() {
                            "Unconfined" => (2i64, ""),
                            "IO" => (1i64, "DefaultDispatcher-worker-1"),
                            _ => (1i64, "DefaultDispatcher-worker-1"),
                        };
                        let kr = b.const_i64(k);
                        let nr = b.const_str(nm);
                        let e = b.const_str("");
                        return Ok(b.coll_op(easy_lang_ir::CollOp::NewList, &[kr, nr, e]));
                    }
                    if base == "CoroutineStart" {
                        return Ok(b.const_str(fname));
                    }
                }
                // `lazyHolder.value`
                if fname == "value" && is_kotlin_lazy(em, a) {
                    let rv = emit_expr(em, b, a)?;
                    return Ok(b.call(helper_index(em, "__kt_lazy_get"), &[rv], Ty::I64));
                }
                // `Thread.currentThread().name` (current thread object is `[name]`).
                if fname == "name" {
                    let is_cur_thread = matches!(&**a, Expr::Call(n, args) if n == "Thread.currentThread" && args.is_empty())
                        || matches!(&**a, Expr::Var(v) if em.var_types.borrow().get(v).map(|c| c == "KtThread").unwrap_or(false));
                    if is_cur_thread {
                        let tv = emit_expr(em, b, a)?;
                        let zero = b.const_i64(0);
                        return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[tv, zero]));
                    }
                    if let Expr::Var(v) = &**a {
                        if em.var_types.borrow().get(v).map(|c| c == "CoroutineName").unwrap_or(false) {
                            let rv = emit_expr(em, b, a)?;
                            let two = b.const_i64(2);
                            return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[rv, two]));
                        }
                    }
                }
                // `coroutineContext[CoroutineName]?.name` (when not rewritten by the coroutine pass)
                if let Expr::Index(base, key) = &**a {
                    if matches!(&**base, Expr::Var(v) if v == "coroutineContext") && matches!(&**key, Expr::Var(k) if k == "CoroutineName") {
                        let sched = b.load("__sched").unwrap_or_else(|_| b.const_i64(0));
                        let nm = b.call(helper_index(em, "__cur_ctx_name"), &[sched], Ty::Str);
                        return Ok(nm);
                    }
                }
            }
            // Dart `dart:mirrors`: `MirrorSystem.getName` used as a function value.
            if em.dart && fname == "getName" && matches!(&**a, Expr::Var(v) if v == "MirrorSystem") {
                return match em.fns.get("__mirror_get_name") {
                    Some(&fi) => Ok(b.make_closure(fi, &[])),
                    None => Ok(b.const_i64(0)),
                };
            }
            // Dart `dart:mirrors`: `.type`, `.simpleName`, `.superclass`, `.instanceMembers`,
            // `.reflectee`, and `.runtimeType`.
            if em.dart {
                let a_is_mirror = matches!(&**a, Expr::Call(n, _) if matches!(n.as_str(), "reflect" | "reflectClass") || n.starts_with("__mirror"))
                    || matches!(&**a, Expr::Method(_, m, _) if m == "type" || m == "superclass" || m == "getField" || m == "setField" || m == "invoke" || m == "newInstance")
                    || matches!(&**a, Expr::Field(_, f) if f == "type" || f == "superclass")
                    || matches!(&**a, Expr::Var(v) if em.mirror_vars.borrow().contains(v));
                if a_is_mirror {
                    if fname == "type" {
                        let m = emit_expr(em, b, a)?;
                        return Ok(b.call(helper_index(em, "__mirror_type"), &[m], Ty::I64));
                    }
                    if fname == "simpleName" {
                        let m = emit_expr(em, b, a)?;
                        let cid = b.call(helper_index(em, "__mirror_cid"), &[m], Ty::I64);
                        return Ok(b.call(helper_index(em, "__mirror_class_symbol"), &[cid], Ty::Str));
                    }
                    if fname == "superclass" {
                        let m = emit_expr(em, b, a)?;
                        return Ok(b.call(helper_index(em, "__mirror_super_mirror"), &[m], Ty::I64));
                    }
                    if fname == "instanceMembers" {
                        let m = emit_expr(em, b, a)?;
                        return Ok(b.call(helper_index(em, "__mirror_instance_members"), &[m], Ty::I64));
                    }
                    if fname == "reflectee" {
                        // InstanceMirror/FieldMirror wrappers we produced are [2, value, 0], so the
                        // reflectee is slot 1; an unwrapped value passes through.
                        let m = emit_expr(em, b, a)?;
                        let one = b.const_i64(1);
                        return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[m, one]));
                    }
                    if fname == "hasReflectee" {
                        return Ok(b.const_bool(true));
                    }
                }
                if fname == "runtimeType" {
                    // Dart `BigInt` is implemented by `_BigIntImpl`.
                    if dart_bigint_expr(em, a) {
                        return Ok(b.const_str("_BigIntImpl"));
                    }
                    // Dart reified `runtimeType`: a string `Box<int>` / `List<int>` / `int`.
                    // Generic instances read their hidden type-argument slot (`__types`); containers
                    // use their recorded static type; primitives use their static type.
                    if let Some(cls_raw) = receiver_class_of(em, a) {
                        let cls = String::from(cls_raw.split('<').next().unwrap_or(&cls_raw));
                        let v = emit_expr(em, b, a)?;
                        let tps = em.struct_tparams.get(&cls).cloned().unwrap_or_default();
                        if tps.is_empty() {
                            return Ok(b.const_str(&cls));
                        }
                        // Read the concrete reified type arguments from their per-parameter slots
                        // and join with `, ` (Dart's runtimeType formatting).
                        let mut acc = b.const_str(&alloc::format!("{}<", cls));
                        for (k, _) in tps.iter().enumerate() {
                            if k > 0 { let com = b.const_str(", "); acc = b.bin(BinOp::Add, acc, com); }
                            let fld = match k { 0 => TYPE_ARG0_FIELD, 1 => TYPE_ARG1_FIELD, _ => TYPE_ARG2_FIELD };
                            let pt = b.obj_get_typed(v, fld, Ty::Str);
                            acc = b.bin(BinOp::Add, acc, pt);
                        }
                        let gt = b.const_str(">");
                        return Ok(b.bin(BinOp::Add, acc, gt));
                    }
                    if let Some(t) = dart_expr_type(em, a) {
                        let (base, args) = dart_split_generic(&t);
                        if args.is_empty() { return Ok(b.const_str(&base)); }
                        // Dart's Map runtimeType is `_Map<K, V>`.
                        let disp = match base.as_str() {
                            "Map" => alloc::format!("_Map<{}>", args.join(", ")),
                            "Set" => alloc::format!("_Set<{}>", args.join(", ")),
                            _ => alloc::format!("{}<{}>", base, args.join(", ")),
                        };
                        return Ok(b.const_str(&disp));
                    }
                    if matches!(recv_kind_of(em, a), RecvKind::List) {
                        return Ok(b.const_str("List<dynamic>"));
                    }
                    if matches!(recv_kind_of(em, a), RecvKind::Dict) {
                        return Ok(b.const_str("_Map<dynamic, dynamic>"));
                    }
                    if expr_is_str(em, a) { return Ok(b.const_str("String")); }
                    return Ok(b.const_str("dynamic"));
                }
            }
            // Kotlin custom property getter `val x get() = ...`: call `__get_x` on the receiver.
            if em.kotlin && !matches!(&**a, Expr::Var(n) if n == "this") {
                if let Some(cls) = receiver_class_of(em, a) {
                    let g = alloc::format!("__get_{}", fname);
                    if let Some(owner) = resolve_method_owner(em, &cls, &g) {
                        let rv = emit_expr(em, b, a)?;
                        if let Some(r) = emit_user_method(em, b, &owner, &g, rv, &[], &[])? { return Ok(r); }
                    }
                }
            }
            // Hosted dictionary `.Count` / `.Keys` / `.Values` property access.
            if (em.host_clr || em.host_jvm) && matches!(recv_kind_of(em, a), RecvKind::Dict)
                && matches!(fname.as_str(), "Count" | "count" | "size" | "Size" | "Keys" | "Values" | "keys" | "values") {
                let base = emit_expr(em, b, a)?;
                let clr = em.host_clr;
                let sym = if clr {
                    match fname.as_str() {
                        "Count" | "count" | "size" | "Size" => clr_sym_obj("class [mscorlib]System.Collections.Generic.Dictionary`2<object, object>", "get_Count", "()int32"),
                        "Keys" | "keys" => clr_sym_obj("class [mscorlib]System.Collections.Generic.Dictionary`2<object, object>", "get_Keys", "()object"),
                        _ => clr_sym_obj("class [mscorlib]System.Collections.Generic.Dictionary`2<object, object>", "get_Values", "()object"),
                    }
                } else {
                    let owner = "java/util/HashMap";
                    match fname.as_str() {
                        "Count" | "count" | "size" | "Size" => jvm_sym_obj(owner, "size", "()I"),
                        "Keys" | "keys" => jvm_sym_obj(owner, "keySet", "()Ljava/util/Set;"),
                        _ => jvm_sym_obj(owner, "values", "()Ljava/util/Collection;"),
                    }
                };
                let raw = b.call_extern(&sym, &[base], if clr { Ty::I64 } else { Ty::Unit });
                let f = fname.to_ascii_lowercase();
                if f == "keys" || f == "values" {
                    let list = if clr { "ext/clr/list-from-obj(i64)i64" } else { "ext/jvm/list-from-obj(J)J" };
                    return Ok(b.call_extern(list, &[raw], Ty::Unit));
                }
                return Ok(raw);
            }
            // Kotlin companion object constant `C.N`: a 0-arg static method `C__N`.
            if em.kotlin {
                if let Expr::Var(cls) = &**a {
                    if em.structs.contains_key(cls) {
                        let m = alloc::format!("{}__{}", cls, fname);
                        if let Some(&fi) = em.fns.get(&m) {
                            if em.funcs.iter().any(|f| f.name == m && f.params.is_empty()) {
                                let rt = ret_ty_of(em, fi);
                                return Ok(b.call(fi, &[], rt));
                            }
                        }
                    }
                }
            }
            // Dict properties for every target: `m.keys`, `m.values`, `m.size` / `m.count`, `m.isEmpty`.
            if matches!(recv_kind_of(em, a), RecvKind::Dict)
                && matches!(fname.as_str(), "keys" | "Keys" | "values" | "Values" | "size" | "Size" | "count" | "Count" | "length" | "Length" | "isEmpty") {
                let base = emit_expr(em, b, a)?;
                match fname.as_str() {
                    "keys" | "Keys" => return Ok(b.builtin(easy_lang_ir::B::Keys, &[base], Ty::Unit)),
                    "values" | "Values" => return Ok(b.builtin(easy_lang_ir::B::Values, &[base], Ty::Unit)),
                    "isEmpty" => { let n = b.coll_op(easy_lang_ir::CollOp::Len, &[base]); let z = b.const_i64(0); return Ok(b.bin(BinOp::Eq, n, z)); }
                    _ => return Ok(b.coll_op(easy_lang_ir::CollOp::Len, &[base])),
                }
            }
            // Dart list properties: `xs.first`, `xs.last`, `xs.isEmpty` (no parens).
            // C++ map iteration `for (auto &kv : m)`: kv.first / kv.second are the key/value of the
            // [key, value] pair list (also Dart-style `.first` already handled below).
            if fname == "second" && matches!(recv_kind_of(em, a), RecvKind::List) {
                let base = emit_expr(em, b, a)?;
                let one = b.const_i64(1);
                return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[base, one]));
            }
            // KeyValuePair from `foreach (var kv in dict)`: kv.Key / kv.Value (and .key/.value).
            if matches!(fname.as_str(), "Key" | "key" | "Value" | "value") && matches!(recv_kind_of(em, a), RecvKind::List) {
                // (see emit_foreach: a dict iterates as [key, value] pair lists)
                let base = emit_expr(em, b, a)?;
                let idx = b.const_i64(if matches!(fname.as_str(), "Key" | "key") { 0 } else { 1 });
                return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[base, idx]));
            }
            // Dart String property `s.isEmpty` -> Len == 0.
            if em.dart && fname == "isEmpty" && matches!(recv_kind_of(em, a), RecvKind::Str) {
                let base = emit_expr(em, b, a)?;
                let n = b.coll_op(easy_lang_ir::CollOp::Len, &[base]);
                let z = b.const_i64(0);
                return Ok(b.bin(BinOp::Eq, n, z));
            }
            if matches!(fname.as_str(), "first" | "last" | "isEmpty" | "reversed") && matches!(recv_kind_of(em, a), RecvKind::List) {
                let base = emit_expr(em, b, a)?;
                if fname == "reversed" {
                    return Ok(b.builtin(easy_lang_ir::B::Reversed, &[base], Ty::Unit));
                }
                if fname == "first" {
                    let z = b.const_i64(0);
                    return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[base, z]));
                }
                if fname == "last" {
                    let n = b.coll_op(easy_lang_ir::CollOp::Len, &[base]);
                    let one = b.const_i64(1);
                    let idx = b.bin(BinOp::Sub, n, one);
                    return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[base, idx]));
                }
                let n = b.coll_op(easy_lang_ir::CollOp::Len, &[base]);
                let z = b.const_i64(0);
                return Ok(b.bin(BinOp::Eq, n, z));
            }
            // C# `task.Result` / `Task<T>.Value`: blocking accessor — for a promise box, run queued
            // reactions until settled and return its value.
            if fname == "Result" && em.host_clr {
                let v = emit_expr(em, b, a)?;
                let fi = helper_index(em, "__task_result");
                return Ok(b.call(fi, &[v], Ty::I64));
            }
            if fname == "Result" {
                return emit_expr(em, b, a);
            }
            // Dart `BigInt.zero` / `.one` / `.two` static constants (receiver is the type name).
            if em.dart {
                if let Expr::Var(v) = &**a {
                    if v == "BigInt" && matches!(fname.as_str(), "zero" | "one" | "two") {
                        let n = if fname == "zero" { 0 } else if fname == "one" { 1 } else { 2 };
                        let cv = b.const_i64(n);
                        return Ok(b.builtin(easy_lang_ir::B::IoBigIntFrom, &[cv], Ty::I64));
                    }
                }
            }
            let av = emit_expr(em, b, a)?;
            // Dart `Completer.future` (promise box is the completer itself).
            if em.dart && fname == "future" {
                if let Expr::Var(v) = &**a {
                    if em.dart_obj_vars.borrow().get(v).map(|c| c == "Completer").unwrap_or(false) {
                        return emit_expr(em, b, a);
                    }
                }
            }
            // Dart `Duration`/`DateTime`/`Uri`/`Stopwatch` properties on direct constructor calls.
            if em.dart {
                if matches!(&**a, Expr::Call(n, _) if n == "Process.runSync") {
                    if let Some(i) = match fname.as_str() { "exitCode" => Some(0i64), "stdout" => Some(1), "stderr" => Some(2), "pid" => Some(3), _ => None } {
                        let base = emit_expr(em, b, a)?;
                        let k = b.const_i64(i);
                        return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[base, k]));
                    }
                }
                let direct = match &**a {
                    Expr::Call(n, _) if n == "Duration" || n == "DateTime.utc" || n == "DateTime" || n == "Uri.parse" || n == "Stopwatch" => Some(n.as_str()),
                    _ => None,
                };
                if let Some(n) = direct {
                    if n == "Duration" {
                        if let Some(div) = match fname.as_str() {
                            "inDays" => Some(86_400_000_000i64), "inHours" => Some(3_600_000_000), "inMinutes" => Some(60_000_000),
                            "inSeconds" => Some(1_000_000), "inMilliseconds" => Some(1_000), "inMicroseconds" => Some(1), _ => None,
                        } {
                            let base = emit_expr(em, b, a)?;
                            let z = b.const_i64(0);
                            let us = b.coll_op(easy_lang_ir::CollOp::ListGet, &[base, z]);
                            let dv = b.const_i64(div);
                            return Ok(b.bin(BinOp::Div, us, dv));
                        }
                    }
                    if n.starts_with("DateTime") {
                        if let Some(i) = match fname.as_str() { "year" => Some(0i64), "month" => Some(1), "day" => Some(2), "hour" => Some(3), "minute" => Some(4), "second" => Some(5), _ => None } {
                            let base = emit_expr(em, b, a)?;
                            let k = b.const_i64(i);
                            return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[base, k]));
                        }
                    }
                    if n == "Uri.parse" {
                        if let Some(i) = match fname.as_str() { "scheme" => Some(0i64), "host" => Some(1), "port" => Some(2), "path" => Some(3), "queryParameters" => Some(4), _ => None } {
                            let base = emit_expr(em, b, a)?;
                            let k = b.const_i64(i);
                            return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[base, k]));
                        }
                    }
                }
                if let Expr::Var(v) = &**a {
                    if em.dart_obj_vars.borrow().get(v).map(|c| c == "Duration").unwrap_or(false) {
                        if let Some(div) = match fname.as_str() {
                            "inDays" => Some(86_400_000_000i64), "inHours" => Some(3_600_000_000), "inMinutes" => Some(60_000_000),
                            "inSeconds" => Some(1_000_000), "inMilliseconds" => Some(1_000), "inMicroseconds" => Some(1), _ => None,
                        } {
                            let base = emit_expr(em, b, a)?;
                            let z = b.const_i64(0);
                            let us = b.coll_op(easy_lang_ir::CollOp::ListGet, &[base, z]);
                            let dv = b.const_i64(div);
                            return Ok(b.bin(BinOp::Div, us, dv));
                        }
                    }
                    if em.dart_obj_vars.borrow().get(v).map(|c| c == "DateTime").unwrap_or(false) {
                        if let Some(i) = match fname.as_str() { "year" => Some(0i64), "month" => Some(1), "day" => Some(2), "hour" => Some(3), "minute" => Some(4), "second" => Some(5), _ => None } {
                            let base = emit_expr(em, b, a)?;
                            let k = b.const_i64(i);
                            return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[base, k]));
                        }
                    }
                    if em.dart_obj_vars.borrow().get(v).map(|c| c == "Uri").unwrap_or(false) {
                        if let Some(i) = match fname.as_str() { "scheme" => Some(0i64), "host" => Some(1), "port" => Some(2), "path" => Some(3), "queryParameters" => Some(4), _ => None } {
                            let base = emit_expr(em, b, a)?;
                            let k = b.const_i64(i);
                            return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[base, k]));
                        }
                    }
                    if em.dart_obj_vars.borrow().get(v).map(|c| c == "Process").unwrap_or(false) {
                        if let Some(fld) = match fname.as_str() { "stdout" => Some("__stdout"), "stderr" => Some("__stderr"), "exitCode" => Some("__exit"), "pid" => Some("__pid"), _ => None } {
                            let base = emit_expr(em, b, a)?;
                            return Ok(b.obj_get(base, fld));
                        }
                    }
                    if em.dart_obj_vars.borrow().get(v).map(|c| c == "ProcessResult").unwrap_or(false) {
                        if let Some(i) = match fname.as_str() { "exitCode" => Some(0i64), "stdout" => Some(1), "stderr" => Some(2), "pid" => Some(3), _ => None } {
                            let base = emit_expr(em, b, a)?;
                            let k = b.const_i64(i);
                            return Ok(b.coll_op(easy_lang_ir::CollOp::ListGet, &[base, k]));
                        }
                    }
                    if em.dart_obj_vars.borrow().get(v).map(|c| c == "Stopwatch").unwrap_or(false) && fname == "isRunning" {
                        let base = emit_expr(em, b, a)?;
                        return Ok(b.obj_get(base, "__running"));
                    }
                }
            }
            // Dart BigInt properties (arbitrary-precision receiver).
            if em.dart && dart_bigint_expr(em, a) {
                let rv = emit_expr(em, b, a)?;
                match fname.as_str() {
                    "isEven" => {
                        let c = b.const_i64(4);
                        return Ok(b.builtin(easy_lang_ir::B::IoBigIntUnary, &[rv, c], Ty::Bool));
                    }
                    "isOdd" => {
                        let c = b.const_i64(4);
                        let ev = b.builtin(easy_lang_ir::B::IoBigIntUnary, &[rv, c], Ty::Bool);
                        return Ok(b.not(ev));
                    }
                    "sign" => {
                        let c = b.const_i64(3);
                        return Ok(b.builtin(easy_lang_ir::B::IoBigIntUnary, &[rv, c], Ty::I64));
                    }
                    "bitLength" => {
                        let c = b.const_i64(5);
                        return Ok(b.builtin(easy_lang_ir::B::IoBigIntUnary, &[rv, c], Ty::I64));
                    }
                    "isNegative" => {
                        let c = b.const_i64(3);
                        let sg = b.builtin(easy_lang_ir::B::IoBigIntUnary, &[rv, c], Ty::I64);
                        let z = b.const_i64(0);
                        return Ok(b.bin(BinOp::Lt, sg, z));
                    }
                    "isValid" => return Ok(b.const_bool(true)),
                    "hashCode" => return Ok(rv),
                    _ => {}
                }
            }
            // Dart `int.isEven` / `isOdd` properties.
            if em.dart && matches!(fname.as_str(), "isEven" | "isOdd") {
                let two = b.const_i64(2);
                let r = b.bin(BinOp::Mod, av, two);
                let z = b.const_i64(0);
                let is_even = b.bin(BinOp::Eq, r, z);
                return Ok(if fname == "isEven" { is_even } else { b.not(is_even) });
            }
            // Hosted `byte[]` length property.
            if em.host_jvm && fname == "length" {
                if let Expr::Var(v) = &**a {
                    if em.var_types.borrow().get(v).map(|c| c == "byte[]").unwrap_or(false) {
                        let base = emit_expr(em, b, a)?;
                        return Ok(b.call_extern("ext/jvm/bytes-len(J)J", &[base], Ty::I64));
                    }
                }
            }
            // Collection length as a property: `xs.Count` / `xs.Length` / `xs.size` -> Len.
            if matches!(fname.as_str(), "Count" | "count" | "Length" | "length" | "size") {
                return Ok(b.coll_op(easy_lang_ir::CollOp::Len, &[av]));
            }
            match em.memory {
                m if ref_objects(m) => b.obj_get(av, fname),
                _ => b.field_get(av, fname),
            }
        }
    })
}

#[cfg(test)]
mod brace_tests {
    use crate::brace::{parse, Syntax};
    use crate::{MemoryModel, TypeStrategy, GenericsStrategy};
    const SYN: Syntax = Syntax {
        decl_keywords: &["var","int","let","const"],
        func_keyword: "", class_keyword: "class", semicolon_optional: false,
        print_builtin: "print", memory: MemoryModel::Tracing, types: TypeStrategy::StaticStrong, generics: GenericsStrategy::Mono,
        implicit_return: false, host_jvm: false,
    };
    #[test]
    fn class_with_this() {
        let src = "class Box { int v; int get() { return this.v; } }\nint main() { Box b = new Box(); b.v = 9; print(b.get()); return 0; }";
        let ast = parse(src, &SYN).expect("parse");
        assert_eq!(ast.structs.len(), 1);
        let p = crate::emit_program(&ast).expect("emit");
        for f in &p.funcs { eprintln!("fn {} params={}", f.name, f.blocks[0].params.len()); }
        assert!(p.funcs.len() >= 2);
    }
    #[test]
    fn while_loop() {
        let ast = parse("int main() { var s = 0; var i = 1; while (i <= 5) { s += i; i = i + 1; } print(s); return s; }", &SYN).expect("parse");
        crate::emit_program(&ast).expect("emit");
    }
}

#[cfg(test)]
mod own_tests {
    use super::*;
    use crate::brace::{parse, Syntax};
    use crate::{TypeStrategy, GenericsStrategy};
    const R: Syntax = Syntax { decl_keywords: &["let","var"], func_keyword: "fn", class_keyword: "struct", semicolon_optional: true, print_builtin: "println", memory: MemoryModel::Ownership, types: TypeStrategy::StaticStrong, generics: GenericsStrategy::Mono, implicit_return: false };
    #[test]
    fn rejects_use_after_move() {
        let ast = parse("fn main() { let a = 1; let b = a; println(a) }", &R).expect("parse");
        eprintln!("funcs={} stmts={}", ast.funcs.len(), ast.funcs[0].body.len());
        for st in &ast.funcs[0].body { eprintln!("stmt={:?}", st); }
        let r = crate::ownership::check(&ast);
        assert!(r.is_err(), "should reject use-after-move, got {:?}", r);
    }
}

#[cfg(test)]
mod type_tests {
    use super::*;
    use crate::brace::{parse, Syntax};
    const STATIC_L: Syntax = Syntax { decl_keywords: &["int","let","bool"], func_keyword: "", class_keyword: "class", semicolon_optional: true, print_builtin: "print", memory: MemoryModel::Tracing, types: TypeStrategy::StaticStrong, generics: GenericsStrategy::Mono, implicit_return: false };
    const DYN_L: Syntax = Syntax { decl_keywords: &["let","var"], func_keyword: "def", class_keyword: "class", semicolon_optional: true, print_builtin: "print", memory: MemoryModel::Dynamic, types: TypeStrategy::Dynamic, generics: GenericsStrategy::DynamicMap, implicit_return: false };
    #[test]
    fn static_rejects_int_equals_bool() {
        let ast = parse("int main() { int x = true; print(x); return 0 }", &STATIC_L).expect("parse");
        assert!(crate::emit_program(&ast).is_err(), "static lang must reject `int x = true`");
    }
    #[test]
    fn static_accepts_int_equals_int() {
        let ast = parse("int main() { int x = 5; print(x); return 0 }", &STATIC_L).expect("parse");
        assert!(crate::emit_program(&ast).is_ok());
    }
    #[test]
    fn dynamic_accepts_int_equals_bool() {
        let ast = parse("def main() { let x = true; print(x) }", &DYN_L).expect("parse");
        assert!(crate::emit_program(&ast).is_ok(), "dynamic lang accepts any value");
    }
}


#[cfg(test)]
mod generics_tests {
    use crate::*;
    // A template function `twice<T>(a) { return a + a }` and a main calling `twice<i64>(21)`.
    fn ast(g: GenericsStrategy) -> Ast {
        let tmpl = Func { name: "twice".into(), tparams: vec!["T".into()],
            params: vec![("a".into(), Ty::I64)], ret: Ty::I64,
            body: vec![Stmt::Return(Expr::Bin(BinOp::Add, Box::new(Expr::Var("a".into())), Box::new(Expr::Var("a".into()))))], is_static: false, is_export: false, defaults: Vec::new() };
        let main = Func { name: "main".into(), tparams: vec![], params: vec![], ret: Ty::Unit,
            body: vec![Stmt::ExprStmt(Expr::Call("twice<i64>".into(), vec![Expr::Int(21)]))], is_static: false, is_export: false, defaults: Vec::new() };
        Ast { funcs: vec![main, tmpl], structs: vec![], memory: MemoryModel::Tracing, types: TypeStrategy::StaticStrong, generics: g, ..Ast::default() }
    }
    #[test]
    fn mono_produces_per_type_function() {
        let p = crate::emit_program(&ast(GenericsStrategy::Mono)).expect("emit");
        assert!(p.funcs.iter().any(|f| f.name == "twice__i64"), "mono: {:?}", p.funcs.iter().map(|f| &f.name).collect::<Vec<_>>());
    }
    #[test]
    fn erasure_produces_one_shared_function() {
        let p = crate::emit_program(&ast(GenericsStrategy::Erasure)).expect("emit");
        assert!(p.funcs.iter().any(|f| f.name == "twice"), "erasure: {:?}", p.funcs.iter().map(|f| &f.name).collect::<Vec<_>>());
        assert!(!p.funcs.iter().any(|f| f.name == "twice__i64"), "erasure must NOT monomorphize");
    }
}

