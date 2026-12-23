//! `jamo` — a **Java-like** demo frontend (mock). Core subset only; edge features and the
//! standard library are intentionally dropped. Built on the shared configurable brace parser.
//! Java annotations (`@interface`, `@Retention(RUNTIME)`, `@Inherited`, uses on classes/fields/
//! methods) and a reflection subset (`P.class`, `getClass`, `getSimpleName`/`getName`,
//! `getAnnotation`, `isAnnotationPresent`, `getAnnotations`, `getDeclaredMethod`/`getDeclaredField`,
//! annotation instance members/`equals`/`toString`/`annotationType`) are resolved from compile-time
//! metadata, with runtime class-id dispatch for receivers whose static class is unknown. Java
//! threads (`Thread.start`, `ExecutorService.submit`/`execute`, `Future.get`, `join`, `isAlive`)
//! execute on real host OS threads sharing static/instance fields, atomics and reentrant
//! `synchronized` monitors (`synchronized` blocks/methods, `CountDownLatch`, `ReentrantLock`);
//! `Thread.sleep` and `Thread.currentThread().getName()` reflect the real host thread; object
//! monitor condition variables (`Object.wait()`/`wait(ms)`/`notify()`/`notifyAll()`) work across
//! threads on both the interpreter and the JVM target; virtual threads (`Thread.ofVirtual()`,
//! `Thread.startVirtualThread`, `Thread.Builder.OfVirtual` names, `unstarted`, `isVirtual()`)
//! follow JDK 21+ naming/flag semantics on real host OS threads.
//! Semantic-analysis-driven lowering: `semantic::emit_type_hints` types `var` locals, generic
//! method results and loop variables, and `semantic::emit_lambda_param_hints` propagates inferred
//! lambda parameter classes onto lifted `__lambda_N` bodies (receiver dispatch in stream lambdas);
//! `Stream.of`, comparator lambdas in `sorted(...)` and stream terminals (`Collectors.joining`,
//! `count`, `reduce`) lower to real JDK calls on the JVM target; hosted JDK collections support
//! `Iterator` (`iterator()`/`hasNext()`/`next()`/`remove()`), enhanced-for over `Set`/`Deque`,
//! `List.removeIf`/`replaceAll`/`sort(cmp)`/`subList`/copy-constructor, `ListIterator` with
//! bidirectional traversal/`set`/`add`/`remove`, and `Map.forEach`/`computeIfAbsent`/`compute`/
//! `computeIfPresent`/`merge`/`putIfAbsent`.
//! Standard library: hosted JDK calls for `List`/`Map`/`StringBuilder`/`String.format`/`Arrays`,
//! plus `HashSet`/`ArrayDeque`/`Optional`/`Objects`/`Character`/`Integer`/`Long`/`Math`/`String.join`,
//! `java.time` (`LocalDate`/`LocalTime`/`LocalDateTime`/`Instant`/`Duration`/`Period`,
//! `DateTimeFormatter`), `java.nio.file` (`Paths`/`Path`/`Files`), and `java.util.stream`
//! (`Stream`/`IntStream`/`Collectors` with lambdas adapted to JDK functional interfaces), and
//! `java.util.concurrent` (atomics, `CountDownLatch`, `ConcurrentHashMap`, copy-on-write and
//! concurrent collections, `ReentrantLock`, `Semaphore`, `TimeUnit`, `ThreadLocal`), threads and
//! monitors (`new Thread(runnable[, name])`, `Thread.currentThread`, `sleep`, `start`/`join`,
//! `synchronized` blocks and methods, shared `static` fields, `Executors.new*` + `ExecutorService`
//! `submit`/`execute`/`shutdown`, `Future.get`/`isDone`; JVM target emits real JDK calls and
//! `monitorenter`/`monitorexit`), and
//! `java.net`/`java.sql` (`URLEncoder`/`URLDecoder`, `URI`, `URL`, `java.sql.Date`/`Time`/
//! `Timestamp`), JDBC (`DriverManager`/`Connection`/`Statement`/`PreparedStatement`/`ResultSet`
//! over real SQLite in the interpreter and real `java.sql.*` calls on the JVM target),
//! live `Socket`/`ServerSocket`/`java.io` stream I/O, `HttpURLConnection`
//! HTTP client I/O and `javax.net.ssl.HttpsURLConnection` TLS client I/O (real host TLS in the
//! interpreter, real JDK calls on the JVM target), and `Locale`/`Currency` locale-sensitive formatting on the JVM target,
//! mirrored in the reference interpreter. Java-language surface: enums (`name`/`ordinal`/`switch`),
//! `abstract`/interface dynamic dispatch, generic static methods, unbound method references,
//! `List.of`/`Map.of`, `Map.Entry` iteration, chained `Optional` operations, `try`/`catch`/`finally`
//! with exception messages, and `String[]` arrays. The semantic layer (`Language::analyze`) infers user
//! generic classes, JDK concurrency types (`ExecutorService`/`Future`/`Thread`/atomics),
//! `ThreadLocal` contexts, `var` locals, array element types and declared class field/method
//! return types (exposed as `symbols` with byte ranges and `type_at` hover queries). Lowering
//! consumes those semantic hints (`semantic::emit_type_hints`): inferred `var`/generic-result
//! classes feed the emitter's receiver-class tracking for method dispatch.
#![cfg_attr(target_arch = "wasm32", no_std)]
extern crate alloc;
use alloc::vec::Vec;
use demos_core::{brace, MemoryModel};
use demos_core::brace::Syntax;
use easy_lang_sdk::{easy_lang_plugin, Plugin};

const SYN: Syntax = Syntax {
    decl_keywords: &["int", "long", "short", "byte", "char", "double", "float", "boolean", "String", "var", "final"],
    func_keyword: "",
    class_keyword: "class",
    semicolon_optional: true,
    print_builtin: "System.out.println",
    types: demos_core::TypeStrategy::StaticGeneric,
    generics: demos_core::GenericsStrategy::Erasure,
    memory: MemoryModel::Tracing,
    implicit_return: false,
    host_jvm: true,
    host_clr: false,
    host_js: false,
    kotlin: false,
    dart: false,
};

struct Jamo;
impl Jamo {
    /// Semantic analysis for LSP/IDE: infer declaration/local/lambda types using the embedded
    /// JDK generic signature table, returning a JSON document.
    pub fn analyze(src: &str) -> alloc::string::String {
        match brace::parse(src, &SYN) {
            Ok(ast) => {
                let a = demos_core::semantic::analyze_java_jdk(&ast);
                demos_core::semantic::analysis_to_json_with_symbols(&a, src)
            }
            Err(e) => alloc::format!("{{\"error\":\"{}\"}}", e),
        }
    }
}
impl Plugin for Jamo {
    fn check(&self, src: &str) -> Result<(), &'static str> {
        brace::parse(src, &SYN).map(|_| ()).map_err(|_| "jamo: rejected")
    }
    fn lower(&self, _s: &str) -> Result<&'static str, &'static str> { Err("jamo: use lower_program") }
    fn lower_program(&self, src: &str) -> Option<Vec<u8>> {
        let ast = brace::parse(src, &SYN).ok()?;
        demos_core::emit_program(&ast).ok().and_then(|p| p.encode().ok())
    }
    fn targets(&self) -> u32 { easy_lang_sdk::TARGET_JVM }
}
easy_lang_plugin!(Jamo);

/// Extra wasm export: semantic type analysis JSON (`analyze(src_len) -> out_len` at OUT_BASE).
#[no_mangle]
pub extern "C" fn easy_analyze(len: i32) -> i32 {
    let src = easy_lang_sdk::abi::source(len.max(0) as usize);
    let json = Jamo::analyze(src);
    easy_lang_sdk::abi::emit(&json)
}
