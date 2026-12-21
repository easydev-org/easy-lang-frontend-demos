//! Embedded JVM generic signature table for the JDK stream/collection/function classes used by
//! the semantic type layer. Generated from real `java.base` class files (`Signature` attribute)
//! by `easy-lang-jvm-sig` (`examples/dump_table.rs`) — see `docs/seven-language-alignment-plan.md`.
//! Regenerate with:
//!   jimage extract --dir /tmp/jimg $JAVA_HOME/lib/modules
//!   cargo run --offline -p easy-lang-jvm-sig --example dump_table -- /tmp/jimg/java.base \
//!       > ../easy-lang-frontend-demos/crates/demos-core/data/jdk_stream_table.txt
pub const JDK_SIGNATURE_TABLE: &str = include_str!("../data/jdk_stream_table.txt");
