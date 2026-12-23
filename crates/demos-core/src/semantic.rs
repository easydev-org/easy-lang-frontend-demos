//! Frontend semantic type layer (jamo/Java first): generic `TypeInfo`, a table of external
//! (JDK) generic signatures extracted from class files by the host (`easy-lang-jvm-sig`), and
//! bidirectional inference for expressions, lambdas and `java.util.stream` pipelines so that
//! `list.stream().filter(p -> ...).map(p -> ...).collect(Collectors.toList())` gets a precise
//! type without hand-written annotations. This layer is the shared source for emitters and for
//! LSP queries (`local_types`, `function_types`, `pipeline_types`). It does not touch MIR/IR —
//! those stay machine-width, target-agnostic.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use alloc::vec;
use alloc::boxed::Box;

use crate::{Ast, BinOp, Expr, Stmt, StructDecl, Ty};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TyInfo {
    Int,
    Long,
    Double,
    Float,
    Bool,
    Char,
    Str,
    Unit,
    Null,
    /// Parameterized class/interface: `java.util.List<Person>`.
    Class(String, Vec<TyInfo>),
    Array(Box<TyInfo>),
    /// Type variable (class/method) or unresolved inference variable (`?T#n`).
    TypeVar(String),
    /// Wildcard in a parameter position: `?`, `? extends X`, `? super X`.
    Wildcard(Box<TyInfo>),
    Super(Box<TyInfo>),
    Extends(Box<TyInfo>),
    Fn(Vec<TyInfo>, Box<TyInfo>),
    Unknown,
}

impl TyInfo {
    pub fn class_name(&self) -> Option<&str> {
        match self {
            TyInfo::Class(n, _) => Some(n.as_str()),
            TyInfo::TypeVar(_) | TyInfo::Unknown => None,
            _ => None,
        }
    }
    pub fn short(&self) -> String {
        match self {
            TyInfo::Class(n, _) => n.rsplit('.').next().unwrap_or(n).to_string(),
            _ => self.to_string(),
        }
    }
}

impl core::fmt::Display for TyInfo {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            TyInfo::Int => write!(f, "int"),
            TyInfo::Long => write!(f, "long"),
            TyInfo::Double => write!(f, "double"),
            TyInfo::Float => write!(f, "float"),
            TyInfo::Bool => write!(f, "boolean"),
            TyInfo::Char => write!(f, "char"),
            TyInfo::Str => write!(f, "java.lang.String"),
            TyInfo::Unit => write!(f, "void"),
            TyInfo::Null => write!(f, "null"),
            TyInfo::Unknown => write!(f, "?"),
            TyInfo::Array(e) => write!(f, "{}[]", e),
            TyInfo::TypeVar(n) => write!(f, "{}", n),
            TyInfo::Wildcard(t) => write!(f, "? extends {}", t),
            TyInfo::Super(t) => write!(f, "? super {}", t),
            TyInfo::Extends(t) => write!(f, "? extends {}", t),
            TyInfo::Fn(ps, r) => {
                write!(f, "({}) -> {}", ps.iter().map(|p| p.to_string()).collect::<Vec<_>>().join(", "), r)
            }
            TyInfo::Class(n, args) => {
                if args.is_empty() {
                    write!(f, "{}", n)
                } else {
                    write!(f, "{}<{}>", n, args.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(", "))
                }
            }
        }
    }
}

/// Canonicalise a simple Java type name to its fully-qualified form.
pub fn qualify(name: &str) -> String {
    let n = name.trim();
    if n.contains('.') {
        return n.to_string();
    }
    match n {
        "String" => "java.lang.String",
        "Object" => "java.lang.Object",
        "Integer" => "java.lang.Integer",
        "Long" => "java.lang.Long",
        "Double" => "java.lang.Double",
        "Float" => "java.lang.Float",
        "Boolean" => "java.lang.Boolean",
        "Character" => "java.lang.Character",
        "List" => "java.util.List",
        "ArrayList" => "java.util.ArrayList",
        "LinkedList" => "java.util.LinkedList",
        "Set" => "java.util.Set",
        "HashSet" => "java.util.HashSet",
        "Map" => "java.util.Map",
        "HashMap" => "java.util.HashMap",
        "Collection" => "java.util.Collection",
        "Optional" => "java.util.Optional",
        "Comparator" => "java.util.Comparator",
        "Stream" => "java.util.stream.Stream",
        "IntStream" => "java.util.stream.IntStream",
        "LongStream" => "java.util.stream.LongStream",
        "DoubleStream" => "java.util.stream.DoubleStream",
        "Collectors" => "java.util.stream.Collectors",
        "Collector" => "java.util.stream.Collector",
        "Function" => "java.util.function.Function",
        "Predicate" => "java.util.function.Predicate",
        "Consumer" => "java.util.function.Consumer",
        "Supplier" => "java.util.function.Supplier",
        "BiFunction" => "java.util.function.BiFunction",
        "BiConsumer" => "java.util.function.BiConsumer",
        "ToIntFunction" => "java.util.function.ToIntFunction",
        "UnaryOperator" => "java.util.function.UnaryOperator",
        "BinaryOperator" => "java.util.function.BinaryOperator",
        "Runnable" => "java.lang.Runnable",
        "Thread" => "java.lang.Thread",
        "Executors" => "java.util.concurrent.Executors",
        "ExecutorService" => "java.util.concurrent.ExecutorService",
        "Executor" => "java.util.concurrent.Executor",
        "Future" => "java.util.concurrent.Future",
        "Callable" => "java.util.concurrent.Callable",
        "TimeUnit" => "java.util.concurrent.TimeUnit",
        "AtomicInteger" => "java.util.concurrent.atomic.AtomicInteger",
        "AtomicLong" => "java.util.concurrent.atomic.AtomicLong",
        "AtomicBoolean" => "java.util.concurrent.atomic.AtomicBoolean",
        "AtomicReference" => "java.util.concurrent.atomic.AtomicReference",
        "CountDownLatch" => "java.util.concurrent.CountDownLatch",
        "ConcurrentHashMap" => "java.util.concurrent.ConcurrentHashMap",
        "CopyOnWriteArrayList" => "java.util.concurrent.CopyOnWriteArrayList",
        "ReentrantLock" => "java.util.concurrent.locks.ReentrantLock",
        "ThreadLocal" => "java.lang.ThreadLocal",
        "StringBuilder" => "java.lang.StringBuilder",
        "StringBuffer" => "java.lang.StringBuffer",
        "Arrays" => "java.util.Arrays",
        "Collections" => "java.util.Collections",
        "Objects" => "java.util.Objects",
        "Deque" => "java.util.Deque",
        "ArrayDeque" => "java.util.ArrayDeque",
        "Queue" => "java.util.Queue",
        "TreeSet" => "java.util.TreeSet",
        "LinkedHashSet" => "java.util.LinkedHashSet",
        "TreeMap" => "java.util.TreeMap",
        "LinkedHashMap" => "java.util.LinkedHashMap",
        other => other,
    }
    .to_string()
}

fn short_of(fq: &str) -> &str {
    fq.rsplit('.').next().unwrap_or(fq)
}

// ---------------------------------------------------------------------------------------------
// Type string parser (`List<String>`, `Map<Integer, List<String>>`, `Function<? super T, ? extends R>`)
// ---------------------------------------------------------------------------------------------
struct TP<'a> {
    s: &'a [u8],
    p: usize,
}
impl<'a> TP<'a> {
    fn new(s: &'a str) -> Self {
        TP { s: s.as_bytes(), p: 0 }
    }
    fn ws(&mut self) {
        while self.p < self.s.len() && (self.s[self.p] as char).is_whitespace() {
            self.p += 1;
        }
    }
    fn peek(&mut self) -> Option<u8> {
        self.ws();
        self.s.get(self.p).copied()
    }
    fn ty(&mut self) -> TyInfo {
        match self.peek() {
            None => TyInfo::Unknown,
            Some(b'?') => {
                self.p += 1;
                self.ws();
                // `? extends X` / `? super X`
                let rest = &self.s[self.p..];
                if rest.starts_with(b"extends") {
                    self.p += 7;
                    let t = self.ty();
                    if matches!(t, TyInfo::Unknown) { TyInfo::Wildcard(alloc::boxed::Box::new(TyInfo::Unknown)) } else { TyInfo::Wildcard(alloc::boxed::Box::new(t)) }
                } else if rest.starts_with(b"super") {
                    self.p += 5;
                    let t = self.ty();
                    TyInfo::Super(alloc::boxed::Box::new(t))
                } else {
                    TyInfo::Wildcard(alloc::boxed::Box::new(TyInfo::Unknown))
                }
            }
            Some(_) => {
                let start = self.p;
                while self.p < self.s.len() {
                    let c = self.s[self.p] as char;
                    if c.is_alphanumeric() || c == '_' || c == '$' || c == '.' {
                        self.p += 1;
                    } else {
                        break;
                    }
                }
                let name = core::str::from_utf8(&self.s[start..self.p]).unwrap_or("").to_string();
                if name.is_empty() {
                    self.p += 1;
                    return TyInfo::Unknown;
                }
                let simple = short_of(&name);
                let prim = match name.as_str() {
                    "int" => Some(TyInfo::Int),
                    "long" => Some(TyInfo::Long),
                    "double" => Some(TyInfo::Double),
                    "float" => Some(TyInfo::Float),
                    "boolean" | "bool" => Some(TyInfo::Bool),
                    "char" => Some(TyInfo::Char),
                    "void" => Some(TyInfo::Unit),
                    "String" => Some(TyInfo::Str),
                    _ => None,
                };
                if let Some(pr) = prim {
                    // arrays after primitive
                    let mut t = pr;
                    loop {
                        self.ws();
                        if self.s.get(self.p..).map(|r| r.starts_with(b"[]")).unwrap_or(false) {
                            self.p += 2;
                            t = TyInfo::Array(alloc::boxed::Box::new(t));
                        } else {
                            break;
                        }
                    }
                    return t;
                }
                // Type variable: single uppercase letter (T, R, E, K, V, A, D, U, S) or starts with '?'
                if name.starts_with('?') {
                    return TyInfo::TypeVar(name);
                }
                if name.len() <= 2 && name.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit()) && !name.is_empty() {
                    return TyInfo::TypeVar(name);
                }
                let mut args = Vec::new();
                self.ws();
                if self.peek() == Some(b'<') {
                    self.p += 1;
                    loop {
                        args.push(self.ty());
                        match self.peek() {
                            Some(b',') => {
                                self.p += 1;
                            }
                            Some(b'>') => {
                                self.p += 1;
                                break;
                            }
                            _ => break,
                        }
                    }
                }
                let _ = simple;
                let mut t = TyInfo::Class(qualify(&name), args);
                loop {
                    self.ws();
                    if self.s.get(self.p..).map(|r| r.starts_with(b"[]")).unwrap_or(false) {
                        self.p += 2;
                        t = TyInfo::Array(alloc::boxed::Box::new(t));
                    } else {
                        break;
                    }
                }
                t
            }
        }
    }
}

/// Parse a Java type string into `TyInfo`.
pub fn parse_type(s: &str) -> TyInfo {
    let mut p = TP::new(s);
    p.ty()
}

// ---------------------------------------------------------------------------------------------
// External signature table (text produced by `easy-lang-jvm-sig::to_table`)
// ---------------------------------------------------------------------------------------------
#[derive(Clone, Debug)]
pub struct ExtMethod {
    pub name: String,
    pub is_static: bool,
    pub is_abstract: bool,
    pub type_params: Vec<String>,
    pub params: Vec<TyInfo>,
    pub ret: TyInfo,
}

#[derive(Clone, Debug, Default)]
pub struct ExtClass {
    pub name: String,
    pub type_params: Vec<String>,
    pub super_ty: Option<TyInfo>,
    pub ifaces: Vec<TyInfo>,
    pub methods: BTreeMap<String, Vec<ExtMethod>>,
    pub fields: BTreeMap<String, TyInfo>,
}

#[derive(Clone, Debug, Default)]
pub struct TypeTable {
    pub classes: BTreeMap<String, ExtClass>,
}

impl TypeTable {
    pub fn new() -> Self {
        TypeTable::default()
    }
    /// Parse the text table:
    ///   `C <name><maybe <T,...>> <super-type-or-->`
    ///   `I <class> <iface-type>`
    ///   `F <class> <field> <type>`
    ///   `M <class> <0|1> <name><maybe <T,...>>(<p1>,<p2>) <ret>`
    pub fn parse(text: &str) -> Self {
        let mut t = TypeTable::new();
        for line in text.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            if let Some(rest) = line.strip_prefix("C ") {
                let (head, sup) = rest.split_once(" -> ").unwrap_or((rest, "-"));
                let (name, tps) = split_head_params(head);
                let ent = t.classes.entry(name.clone()).or_default();
                ent.name = name;
                ent.type_params = tps;
                if sup != "-" {
                    ent.super_ty = Some(parse_type(sup));
                }
            } else if let Some(rest) = line.strip_prefix("I ") {
                if let Some((cls, iface)) = rest.split_once(' ') {
                    let ent = t.classes.entry(cls.to_string()).or_default();
                    if ent.name.is_empty() { ent.name = cls.to_string(); }
                    ent.ifaces.push(parse_type(iface));
                }
            } else if let Some(rest) = line.strip_prefix("F ") {
                if let Some((cls, r2)) = rest.split_once(' ') {
                    if let Some((fname, fty)) = r2.split_once(' ') {
                        let ent = t.classes.entry(cls.to_string()).or_default();
                        if ent.name.is_empty() { ent.name = cls.to_string(); }
                        ent.fields.insert(fname.to_string(), parse_type(fty));
                    }
                }
            } else if let Some(rest) = line.strip_prefix("M ") {
                if let Some((cls, r2)) = rest.split_once(' ') {
                    if let Some((st, r3)) = r2.split_once(' ') {
                        if let Some((sig, ret)) = r3.split_once("->") {
                            let sig = sig.trim();
                            let ret = parse_type(ret.trim());
                            let lp = match sig.find('(') {
                                Some(i) => i,
                                None => continue,
                            };
                            let rp = match sig.rfind(')') {
                                Some(i) => i,
                                None => continue,
                            };
                            let head = &sig[..lp];
                            let (name, tps) = split_head_params(head);
                            let plist = &sig[lp + 1..rp];
                            let params = split_top_commas(plist).into_iter().map(|p| parse_type(&p)).collect();
                            let ent = t.classes.entry(cls.to_string()).or_default();
                            if ent.name.is_empty() { ent.name = cls.to_string(); }
                            ent.methods.entry(name.clone()).or_default().push(ExtMethod {
                                name: name.clone(),
                                is_static: st.starts_with('1'),
                                is_abstract: st.as_bytes().get(1).map(|c| *c == b'1').unwrap_or(st == "1"),
                                type_params: tps,
                                params,
                                ret: ret.clone(),
                            });
                        }
                    }
                }
            }
        }
        t
    }

    /// Look up a method on `cls` walking its superclass/interface chain.
    pub fn lookup_method(&self, cls: &str, name: &str, argc: usize) -> Option<(ExtClass, ExtMethod)> {
        let mut seen: Vec<String> = Vec::new();
        self.lookup_method_rec(cls, name, argc, &mut seen)
    }
    fn lookup_method_rec(&self, cls: &str, name: &str, argc: usize, seen: &mut Vec<String>) -> Option<(ExtClass, ExtMethod)> {
        if seen.iter().any(|c| c == cls) {
            return None;
        }
        seen.push(cls.to_string());
        let ent = self.classes.get(cls)?;
        if let Some(ms) = ent.methods.get(name) {
            if let Some(m) = ms.iter().find(|m| m.params.len() == argc) {
                return Some((ent.clone(), m.clone()));
            }
        }
        if let Some(sup) = &ent.super_ty {
            if let TyInfo::Class(sn, _) = sup {
                if let Some(r) = self.lookup_method_rec(sn, name, argc, seen) {
                    return Some(r);
                }
            }
        }
        for ifc in &ent.ifaces {
            if let TyInfo::Class(in_, _) = ifc {
                if let Some(r) = self.lookup_method_rec(in_, name, argc, seen) {
                    return Some(r);
                }
            }
        }
        None
    }
    pub fn lookup_static(&self, cls: &str, name: &str, argc: usize) -> Option<ExtMethod> {
        let ent = self.classes.get(cls)?;
        ent.methods.get(name)?.iter().find(|m| m.params.len() == argc).cloned()
    }
    /// Resolve a functional interface (SAM): returns `(params, ret)` in terms of the interface's
    /// type parameters (usually the single method).
    pub fn sam(&self, iface: &str) -> Option<ExtMethod> {
        let ent = self.classes.get(iface)?;
        let skip = |m: &ExtMethod| m.name == "equals" || m.name == "hashCode" || m.name == "toString"
            || m.name == "<init>" || m.name.starts_with("lambda$") || m.is_static;
        // First: a single abstract instance method (the SAM of a functional interface).
        let abs: Vec<&ExtMethod> = ent.methods.values().flatten().filter(|m| m.is_abstract && !skip(m)).collect();
        if abs.len() == 1 {
            return Some(abs[0].clone());
        }
        // Fallback (hand-written tables without flags): common functional names first.
        for pref in ["apply", "test", "accept", "get", "run", "call", "compare", "applyAsInt", "applyAsLong", "applyAsDouble"] {
            for ms in ent.methods.values() {
                for m in ms {
                    if m.name == pref && !skip(m) {
                        return Some(m.clone());
                    }
                }
            }
        }
        for ms in ent.methods.values() {
            for m in ms {
                if !skip(m) && !m.name.starts_with("and") && !m.name.starts_with("or") {
                    return Some(m.clone());
                }
            }
        }
        // inherited SAM (e.g. UnaryOperator extends Function)
        if let Some(TyInfo::Class(sup, args)) = &ent.super_ty {
            if let Some(mut sam) = self.sam(sup) {
                // substitute super's type params with the args
                if let Ok(sub) = self.class_subst(sup, args) {
                    sam.params = sam.params.iter().map(|p| subst(p, &sub)).collect();
                    sam.ret = subst(&sam.ret, &sub);
                    return Some(sam);
                }
            }
        }
        None
    }
    pub fn class_subst(&self, cls: &str, args: &[TyInfo]) -> Result<BTreeMap<String, TyInfo>, ()> {
        let ent = self.classes.get(cls).ok_or(())?;
        let mut sub = BTreeMap::new();
        for (i, tp) in ent.type_params.iter().enumerate() {
            if let Some(a) = args.get(i) {
                sub.insert(tp.clone(), a.clone());
            }
        }
        // propagate to super type arguments: e.g. List<E> extends Collection<E>
        if let Some(TyInfo::Class(sup, sargs)) = &ent.super_ty {
            let sargs2: Vec<TyInfo> = sargs.iter().map(|a| subst(a, &sub)).collect();
            if let Ok(sub2) = self.class_subst(sup, &sargs2) {
                for (k, v) in sub2 {
                    sub.entry(k).or_insert(v);
                }
            }
        }
        Ok(sub)
    }
}

fn split_head_params(head: &str) -> (String, Vec<String>) {
    let head = head.trim();
    match head.find('<') {
        Some(i) if head.ends_with('>') => {
            let name = head[..i].trim().to_string();
            let inner = &head[i + 1..head.len() - 1];
            let tps = split_top_commas(inner).into_iter().map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
            (name, tps)
        }
        _ => (head.to_string(), Vec::new()),
    }
}

fn split_top_commas(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut cur = String::new();
    for c in s.chars() {
        match c {
            '<' | '(' => {
                depth += 1;
                cur.push(c);
            }
            '>' | ')' => {
                depth -= 1;
                cur.push(c);
            }
            ',' if depth == 0 => {
                out.push(cur.clone());
                cur.clear();
            }
            _ => cur.push(c),
        }
    }
    if !cur.trim().is_empty() {
        out.push(cur);
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Substitution / unification
// ---------------------------------------------------------------------------------------------
pub fn subst(t: &TyInfo, s: &BTreeMap<String, TyInfo>) -> TyInfo {
    match t {
        TyInfo::TypeVar(n) => s.get(n).cloned().unwrap_or_else(|| t.clone()),
        TyInfo::Class(n, args) => TyInfo::Class(n.clone(), args.iter().map(|a| subst(a, s)).collect()),
        TyInfo::Array(e) => TyInfo::Array(alloc::boxed::Box::new(subst(e, s))),
        TyInfo::Wildcard(e) => TyInfo::Wildcard(alloc::boxed::Box::new(subst(e, s))),
        TyInfo::Super(e) => TyInfo::Super(alloc::boxed::Box::new(subst(e, s))),
        TyInfo::Extends(e) => TyInfo::Extends(alloc::boxed::Box::new(subst(e, s))),
        TyInfo::Fn(ps, r) => TyInfo::Fn(ps.iter().map(|p| subst(p, s)).collect(), alloc::boxed::Box::new(subst(r, s))),
        other => other.clone(),
    }
}

/// Bind inference variables by unifying an argument type with a parameter pattern.
fn contains_var(t: &TyInfo, v: &str) -> bool {
    match t {
        TyInfo::TypeVar(n) => n == v,
        TyInfo::Class(_, args) => args.iter().any(|a| contains_var(a, v)),
        TyInfo::Array(e) | TyInfo::Wildcard(e) | TyInfo::Super(e) | TyInfo::Extends(e) => contains_var(e, v),
        TyInfo::Fn(ps, r) => ps.iter().any(|p| contains_var(p, v)) || contains_var(r, v),
        _ => false,
    }
}

/// Strip `? extends`/`? super`/`?` wrappers down to the underlying type (Unknown if unbounded).
pub fn unwrap_wild(t: &TyInfo) -> TyInfo {
    match t {
        TyInfo::Super(e) | TyInfo::Extends(e) | TyInfo::Wildcard(e) => unwrap_wild(e),
        other => other.clone(),
    }
}

pub fn unify_into(arg: &TyInfo, pat: &TyInfo, sub: &mut BTreeMap<String, TyInfo>) {
    let a = resolve(arg, sub);
    let p = resolve(pat, sub);
    if a == p { return; }
    match (&a, &p) {
        (_, TyInfo::Unknown) => {}
        (TyInfo::Unknown, _) => {}
        // An inference variable passed to a `? super X` / `? extends X` parameter is bound to X
        // (not to the wildcard wrapper), so downstream type arguments stay usable.
        (TyInfo::TypeVar(v), TyInfo::Super(inner)) | (TyInfo::TypeVar(v), TyInfo::Extends(inner))
        | (TyInfo::TypeVar(v), TyInfo::Wildcard(inner)) => {
            let inner = unwrap_wild(&resolve(inner, sub));
            if !sub.contains_key(v) && !matches!(inner, TyInfo::Unknown | TyInfo::Null) && !contains_var(&inner, v) {
                sub.insert(v.clone(), inner);
            }
        }
        (TyInfo::TypeVar(v), _) => {
            let p2 = unwrap_wild(&p);
            if !sub.contains_key(v) && !contains_var(&p2, v) && !matches!(p2, TyInfo::Null | TyInfo::Unknown) {
                sub.insert(v.clone(), p2);
            }
        }
        (_, TyInfo::TypeVar(v)) => {
            let a2 = unwrap_wild(&a);
            if !sub.contains_key(v) && !contains_var(&a2, v) && !matches!(a2, TyInfo::Null | TyInfo::Unknown) {
                sub.insert(v.clone(), a2);
            }
        }
        (TyInfo::Wildcard(inner_a), TyInfo::Wildcard(inner_p)) => {
            unify_into(inner_a, inner_p, sub);
        }
        (TyInfo::Wildcard(_), TyInfo::Super(inner)) | (TyInfo::Wildcard(_), TyInfo::Extends(inner))
        | (TyInfo::Wildcard(_), TyInfo::Wildcard(inner)) => {
            // Unbounded wildcard actual vs bounded parameter: infer from the bound if known.
            let a2 = unwrap_wild(&a);
            if !matches!(a2, TyInfo::Unknown) { unify_into(&a2, inner, sub); }
        }
        (_, TyInfo::Wildcard(_)) | (_, TyInfo::Super(_)) | (_, TyInfo::Extends(_)) => {
            // `? super X` / `? extends X` parameter: infer from the contained type when the
            // actual type is concrete (e.g. List<String> into `? super T` -> T = String).
            let inner = match &p {
                TyInfo::Super(x) | TyInfo::Extends(x) | TyInfo::Wildcard(x) => x.as_ref(),
                _ => return,
            };
            let a2 = unwrap_wild(&a);
            if !matches!(a2, TyInfo::Unknown) { unify_into(&a2, inner, sub); }
        }
        (TyInfo::Super(inner_a), TyInfo::Super(inner_p)) => unify_into(inner_a, inner_p, sub),
        (TyInfo::Extends(inner_a), TyInfo::Extends(inner_p)) => unify_into(inner_a, inner_p, sub),
        (TyInfo::Class(na, aa), TyInfo::Class(np, ap)) => {
            if na == np {
                for (x, y) in aa.iter().zip(ap.iter()) {
                    unify_into(x, y, sub);
                }
            }
        }
        (TyInfo::Array(ia), TyInfo::Array(ip)) => unify_into(ia, ip, sub),
        (TyInfo::Class(_, _), TyInfo::Super(inner)) | (TyInfo::Class(_, _), TyInfo::Extends(inner)) => unify_into(&a, inner, sub),
        _ => {}
    }
}

fn resolve(t: &TyInfo, sub: &BTreeMap<String, TyInfo>) -> TyInfo {
    match t {
        TyInfo::TypeVar(n) => match sub.get(n) {
            Some(v) => resolve(v, sub),
            None => t.clone(),
        },
        TyInfo::Class(n, args) => TyInfo::Class(n.clone(), args.iter().map(|a| resolve(a, sub)).collect()),
        TyInfo::Super(e) => TyInfo::Super(alloc::boxed::Box::new(resolve(e, sub))),
        TyInfo::Extends(e) => TyInfo::Extends(alloc::boxed::Box::new(resolve(e, sub))),
        TyInfo::Wildcard(e) => TyInfo::Wildcard(alloc::boxed::Box::new(resolve(e, sub))),
        TyInfo::Array(e) => TyInfo::Array(alloc::boxed::Box::new(resolve(e, sub))),
        _ => t.clone(),
    }
}

// ---------------------------------------------------------------------------------------------
// Inference context
// ---------------------------------------------------------------------------------------------
pub struct Ctx<'a> {
    pub table: &'a TypeTable,
    pub ast: &'a Ast,
    pub env: BTreeMap<String, TyInfo>,
    pub locals: Vec<(String, TyInfo)>,
    pub lambdas: Vec<Vec<(String, TyInfo)>>,
    pub all_lambdas: Vec<Vec<(String, TyInfo)>>,
    pub methods: BTreeMap<String, (Vec<TyInfo>, TyInfo)>,
    /// Current class's type parameters mapped to concrete type arguments (for user generic
    /// classes like `Box<String>`): used when resolving fields/methods/locals.
    cls_subst: BTreeMap<String, TyInfo>,
    fresh: usize,
    /// Shared inference-variable substitution for the whole analysis (globally unique fresh vars).
    tyvars: BTreeMap<String, TyInfo>,
}

fn ty_from_coarse(t: Ty) -> TyInfo {
    match t {
        Ty::I64 => TyInfo::Int,
        Ty::I32 => TyInfo::Int,
        Ty::I16 => TyInfo::Int,
        Ty::I8 => TyInfo::Int,
        Ty::F32 => TyInfo::Float,
        Ty::F64 => TyInfo::Double,
        Ty::Bool => TyInfo::Bool,
        Ty::Str => TyInfo::Str,
        Ty::Unit => TyInfo::Unit,
    }
}

impl<'a> Ctx<'a> {
    pub fn new(ast: &'a Ast, table: &'a TypeTable) -> Self {
        let mut c = Ctx {
            table,
            ast,
            env: BTreeMap::new(),
            locals: Vec::new(),
            lambdas: Vec::new(),
            all_lambdas: Vec::new(),
            methods: BTreeMap::new(),
            cls_subst: BTreeMap::new(),
            fresh: 0,
            tyvars: BTreeMap::new(),
        };
        // Pre-register user classes: fields and methods.
        for st in &ast.structs {
            let _ = st;
        }
        c
    }

    fn fresh_var(&mut self, hint: &str) -> TyInfo {
        self.fresh += 1;
        TyInfo::TypeVar(format!("${}#{}", hint, self.fresh))
    }
    fn rt(&self, t: &TyInfo) -> TyInfo {
        resolve(t, &self.tyvars)
    }
    fn bind(&mut self, arg: &TyInfo, pat: &TyInfo) {
        unify_into(arg, pat, &mut self.tyvars);
    }

    fn find_struct(&self, name: &str) -> Option<&'a StructDecl> {
        let simple = short_of(name);
        self.ast.structs.iter().find(|s| s.name == simple || s.name == name)
    }

    fn struct_field_ty(&self, cls: &str, field: &str) -> TyInfo {
        if let Some(sd) = self.find_struct(cls) {
            if let Some((_, t)) = sd.fields.iter().find(|(n, _)| n == field) {
                return ty_from_coarse(*t);
            }
        }
        // fall back to external class field
        if let Some(ent) = self.table.classes.get(&qualify(cls)) {
            if let Some(t) = ent.fields.get(field) {
                return t.clone();
            }
        }
        TyInfo::Unknown
    }

    fn infer_user_method_ret(&self, cls: &str, method: &str, argc: usize) -> Option<TyInfo> {
        let sd = self.find_struct(cls)?;
        let m = sd.methods.iter().find(|m| m.name == method && m.params.len() == argc)?;
        Some(ty_from_coarse(m.ret))
    }

    /// Declared source type name of a user class field (`Box<T>.value` -> `T`), recorded by the
    /// parser as `field:<Class>.<name>` in `Ast::declared_var_types`.
    fn field_decl_type(&self, cls: &str, fname: &str) -> Option<String> {
        self.ast.declared_var_types.get(&format!("field:{}.{}", short_of(cls), fname)).cloned()
    }

    /// Declared source return type name of a user method (`method:<Class>.<name>`).
    fn method_decl_ret(&self, cls: &str, method: &str) -> Option<String> {
        self.ast.declared_var_types.get(&format!("method:{}.{}", short_of(cls), method)).cloned()
    }

    /// Infer the type of an expression, optionally with an expected (target) type.
    pub fn infer(&mut self, e: &Expr, expected: Option<&TyInfo>) -> TyInfo {
        match e {
            Expr::Int(_) => {
                if matches!(expected, Some(TyInfo::Long)) { TyInfo::Long }
                else if matches!(expected, Some(TyInfo::Double) | Some(TyInfo::Float)) { TyInfo::Double }
                else { TyInfo::Int }
            }
            Expr::Float(_) => TyInfo::Double,
            Expr::Bool(_) => TyInfo::Bool,
            Expr::Str(_) => TyInfo::Str,
            Expr::Call(n, a) if n == "__null" && a.is_empty() => TyInfo::Null,
            Expr::Var(n) => {
                if let Some(t) = self.env.get(n) {
                    return t.clone();
                }
                // class name used as a static receiver
                if self.find_struct(n).is_some() {
                    return TyInfo::Class(n.clone(), Vec::new());
                }
                if n == "System" {
                    return TyInfo::Class(String::from("java.lang.System"), Vec::new());
                }
                // external static class name
                let q = qualify(n);
                if self.table.classes.contains_key(&q) || n.chars().next().map(|c| c.is_uppercase()).unwrap_or(false) {
                    return TyInfo::Class(q, Vec::new());
                }
                TyInfo::Unknown
            }
            Expr::Bin(op, a, b) => {
                if matches!(op, BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Gt | BinOp::Le | BinOp::Ge | BinOp::And | BinOp::Or) {
                    return TyInfo::Bool;
                }
                let ta = self.infer(a, None);
                let tb = self.infer(b, None);
                if matches!(ta, TyInfo::Str) || matches!(tb, TyInfo::Str) {
                    return TyInfo::Str;
                }
                // numeric promotion
                let dbl = matches!(ta, TyInfo::Double | TyInfo::Float) || matches!(tb, TyInfo::Double | TyInfo::Float);
                if dbl {
                    TyInfo::Double
                } else if matches!(ta, TyInfo::Long) || matches!(tb, TyInfo::Long) {
                    TyInfo::Long
                } else {
                    TyInfo::Int
                }
            }
            Expr::Neg(a) => self.infer(a, expected),
            Expr::Not(_) => TyInfo::Bool,
            Expr::List(xs) => {
                let mut elem = expected
                    .and_then(|t| match t {
                        TyInfo::Class(n, args) if n.starts_with("java.util.") || n == "java.util.List" => args.first().cloned(),
                        TyInfo::Array(e) => Some((**e).clone()),
                        _ => None,
                    })
                    .unwrap_or(TyInfo::Unknown);
                for x in xs {
                    let tx = self.infer(x, if matches!(elem, TyInfo::Unknown) { None } else { Some(&elem) });
                    if matches!(elem, TyInfo::Unknown) {
                        elem = tx;
                    }
                }
                TyInfo::Class(String::from("java.util.ArrayList"), vec![elem])
            }
            Expr::Dict(kv) => {
                let mut k = TyInfo::Unknown;
                let mut v = TyInfo::Unknown;
                for (ke, ve) in kv {
                    if matches!(k, TyInfo::Unknown) { k = self.infer(ke, None); }
                    if matches!(v, TyInfo::Unknown) { v = self.infer(ve, None); }
                }
                TyInfo::Class(String::from("java.util.HashMap"), vec![k, v])
            }
            Expr::Record(fs) => {
                let _ = fs;
                TyInfo::Unknown
            }
            Expr::Index(a, _) => match self.infer(a, None) {
                TyInfo::Class(_, args) if !args.is_empty() => args[0].clone(),
                TyInfo::Array(e) => *e,
                TyInfo::Str => TyInfo::Char,
                _ => TyInfo::Unknown,
            },
            Expr::Field(a, fname) => {
                // Enum-ish/static constants
                if let Some(TyInfo::Class(cn, _)) = self.infer_opt_class(a) {
                    if cn == "java.lang.System" && fname == "out" {
                        return TyInfo::Class(String::from("java.io.PrintStream"), Vec::new());
                    }
                    if cn.ends_with("Collectors") || cn == "java.util.stream.Collectors" {
                        return TyInfo::Unknown;
                    }
                    // field on a user class or external class
                    if let Some(sd) = self.find_struct(&cn) {
                        if let Some((_, t)) = sd.fields.iter().find(|(n, _)| n == fname) {
                            // Substitute class type parameters using the receiver's type args
                            // (`Box<String>.value` -> String); the declared source field type
                            // (`T value`) is recorded by the parser as `field:<Class>.<name>`.
                            let mut csub: BTreeMap<String, TyInfo> = BTreeMap::new();
                            let recv_inferred = self.infer(a, None);
                            let recv_ty = self.rt(&recv_inferred);
                            if let TyInfo::Class(_, args) = &recv_ty {
                                let args_r: Vec<TyInfo> = args.iter().map(|x| self.rt(x)).collect();
                                for (tp, a) in sd.tparams.iter().zip(args_r.iter()) {
                                    csub.insert(tp.clone(), a.clone());
                                }
                            }
                            if let Some(src_ty) = self.field_decl_type(&cn, fname) {
                                let ft = parse_type(&src_ty);
                                let sub = self.rt(&subst(&ft, &csub));
                                if !matches!(sub, TyInfo::Unknown) { return sub; }
                            }
                            return self.rt(&subst(&ty_from_coarse(*t), &csub));
                        }
                    }
                    if let Some(t) = self.try_field(&cn, fname) {
                        return t;
                    }
                    // static field constant of the class itself (e.g. Locale.US)
                    if let Some(ent) = self.table.classes.get(&cn) {
                        if let Some(t) = ent.fields.get(fname) {
                            return t.clone();
                        }
                    }
                    return TyInfo::Unknown;
                }
                TyInfo::Unknown
            }
            Expr::Call(name, args) => self.infer_call(name, args, expected),
            Expr::Method(recv, name, args) => self.infer_method(recv, name, args, expected),
            Expr::Lambda(params, body) => {
                let (ptys, rty) = match expected {
                    Some(TyInfo::Fn(ps, r)) => (ps.clone(), (**r).clone()),
                    Some(TyInfo::Class(iface, targs)) => self.sam_sig(iface, targs),
                    _ => (params.iter().map(|_| self.fresh_var("L")).collect::<Vec<_>>(), self.fresh_var("Lret")),
                };
                let saved = self.env.clone();
                let mut bound = Vec::new();
                for (i, p) in params.iter().enumerate() {
                    let t = ptys.get(i).cloned().unwrap_or(TyInfo::Unknown);
                    self.env.insert(p.clone(), t.clone());
                    bound.push((p.clone(), t));
                }
                self.lambdas.push(bound.clone());
                self.all_lambdas.push(bound);
                let ret = self.infer_lambda_body(body, Some(&rty));
                self.lambdas.pop();
                self.env = saved;
                TyInfo::Fn(ptys, alloc::boxed::Box::new(ret))
            }
            Expr::NamedLambda(_, params, body) => {
                let saved = self.env.clone();
                let ptys: Vec<TyInfo> = params.iter().map(|_| self.fresh_var("L")).collect();
                for (p, t) in params.iter().zip(ptys.iter()) {
                    self.env.insert(p.clone(), t.clone());
                }
                let bound: Vec<(String, TyInfo)> = params.iter().zip(ptys.iter()).map(|(p, t)| (p.clone(), t.clone())).collect();
                self.lambdas.push(bound.clone());
                self.all_lambdas.push(bound);
                let ret = self.infer_lambda_body(body, None);
                self.lambdas.pop();
                self.env = saved;
                TyInfo::Fn(ptys, alloc::boxed::Box::new(ret))
            }
            Expr::ClosureRef(_, _) | Expr::FnRef(_) => TyInfo::Unknown,
            Expr::LambdaCases(cs) => {
                if let Some((_, b)) = cs.first() {
                    let saved = self.env.clone();
                    let r = self.infer_lambda_body(b, None);
                    self.env = saved;
                    TyInfo::Fn(Vec::new(), alloc::boxed::Box::new(r))
                } else {
                    TyInfo::Unknown
                }
            }
            _ => TyInfo::Unknown,
        }
    }

    fn infer_opt_class(&mut self, e: &Expr) -> Option<TyInfo> {
        let t = self.infer(e, None);
        match t {
            TyInfo::Class(..) => Some(t),
            _ => None,
        }
    }

    fn try_field(&self, cls: &str, fname: &str) -> Option<TyInfo> {
        // user class
        if let Some(sd) = self.find_struct(cls) {
            if let Some((_, t)) = sd.fields.iter().find(|(n, _)| n == fname) {
                return Some(ty_from_coarse(*t));
            }
        }
        let q = qualify(cls);
        if let Some(ent) = self.table.classes.get(&q) {
            if let Some(t) = ent.fields.get(fname) {
                return Some(t.clone());
            }
            if let Some(sup) = &ent.super_ty {
                if let TyInfo::Class(sn, _) = sup {
                    return self.try_field(sn, fname);
                }
            }
        }
        None
    }

    fn sam_sig(&self, iface: &str, targs: &[TyInfo]) -> (Vec<TyInfo>, TyInfo) {
        let fq = qualify(iface);
        if let Some(sam) = self.table.sam(&fq) {
            let mut sub = self.table.class_subst(&fq, targs).unwrap_or_default();
            // a raw `Function<? super T, ? extends R>` passed as `Fn(Person, R)`: unwrap wildcards
            fn fix(t: &TyInfo) -> TyInfo {
                match t {
                    TyInfo::Super(x) | TyInfo::Extends(x) | TyInfo::Wildcard(x) => fix(x),
                    _ => t.clone(),
                }
            }
            for v in sub.values_mut() {
                *v = fix(v);
            }
            let ps = sam.params.iter().map(|p| fix(&subst(&resolve(p, &sub), &sub))).collect();
            let ret = fix(&subst(&resolve(&sam.ret, &sub), &sub));
            (ps, ret)
        } else {
            (Vec::new(), TyInfo::Unknown)
        }
    }

    fn infer_lambda_body(&mut self, body: &[Stmt], expected: Option<&TyInfo>) -> TyInfo {
        let mut last = TyInfo::Unknown;
        let mut ret_ty: Option<TyInfo> = None;
        for st in body {
            match st {
                Stmt::Return(e) => {
                    let t = self.infer(e, expected);
                    ret_ty = Some(t.clone());
                    last = t;
                }
                Stmt::Let(n, dt, e) => {
                    let decl = dt.map(ty_from_coarse);
                    let t = self.infer(e, decl.as_ref().or(expected));
                    let t = if let Some(d) = decl { if matches!(t, TyInfo::Unknown) { d } else if let (TyInfo::Class(_, da), TyInfo::Class(_, ta)) = (&d, &t) { if !da.is_empty() && ta.is_empty() { d } else { self.widen_with_decl(&d, t) } } else { t } } else { t };
                    self.env.insert(n.clone(), t.clone());
                    self.locals.push((n.clone(), t.clone()));
                    last = t;
                }
                Stmt::ExprStmt(e) => {
                    let t = self.infer(e, None);
                    if !matches!(t, TyInfo::Unit | TyInfo::Unknown) {
                        last = t;
                    }
                }
                Stmt::If(c, t, f) => {
                    let _ = self.infer(c, None);
                    let a = self.infer_lambda_body(t, expected);
                    let b = self.infer_lambda_body(f, expected);
                    if !matches!(a, TyInfo::Unknown) { last = a; } else if !matches!(b, TyInfo::Unknown) { last = b; }
                }
                Stmt::While(c, b) => {
                    let _ = self.infer(c, None);
                    let _ = self.infer_lambda_body(b, None);
                }
                Stmt::Block(b) => {
                    let t = self.infer_lambda_body(b, expected);
                    if !matches!(t, TyInfo::Unknown) { last = t; }
                }
                Stmt::Assign(n, e) => {
                    let t = self.infer(e, None);
                    self.env.insert(n.clone(), t.clone());
                    last = t;
                }
                _ => {}
            }
        }
        ret_ty.unwrap_or(last)
    }

    /// Keep declared generic arguments when the inferred initializer is the raw same class.
    fn widen_with_decl(&self, decl: &TyInfo, inferred: TyInfo) -> TyInfo {
        if let (TyInfo::Class(dn, da), TyInfo::Class(in_, ia)) = (decl, &inferred) {
            if da.is_empty() {
                return inferred;
            }
            // same family (List vs ArrayList etc): keep the declared interface with its args
            let same_family = dn == in_ || (dn.starts_with("java.util.") && in_.starts_with("java.util.") && (dn.ends_with("List") && in_.ends_with("List") || dn.ends_with("Set") && in_.ends_with("Set") || dn.ends_with("Map") && in_.ends_with("Map")));
            if same_family || ia.is_empty() {
                return decl.clone();
            }
        }
        inferred
    }

    fn infer_call(&mut self, name: &str, args: &[Expr], expected: Option<&TyInfo>) -> TyInfo {
        // Wrappers emitted by the parser for Java local declarations / casts.
        if name == "__jvm_typed" && args.len() == 2 {
            if let Expr::Str(t) = &args[0] {
                let declared = parse_type(t);
                // infer rhs for locals/lambda params lists, then trust the explicit declaration
                let _ = self.infer(&args[1], Some(&declared));
                return declared;
            }
        }
        if name == "__cast" && args.len() == 2 {
            if let Expr::Str(t) = &args[0] {
                let t = t.strip_prefix("ref:").unwrap_or(t);
                return parse_type(t);
            }
            return self.infer(&args[1], expected);
        }
        if name == "print" || name == "System.out.println" {
            for a in args {
                let _ = self.infer(a, None);
            }
            return TyInfo::Unit;
        }
        if name.starts_with("__new_") {
            let cls = &name["__new_".len()..];
            let base = cls.split('<').next().unwrap_or(cls);
            let q = qualify(base);
            // Generic user class construction `new Box<String>(...)`: parse explicit type args.
            let mut targs: Vec<TyInfo> = Vec::new();
            if let Some(lt) = cls.find('<') {
                if cls.ends_with('>') {
                    let inner = &cls[lt + 1..cls.len() - 1];
                    if !inner.trim().is_empty() {
                        for part in inner.split(',') {
                            let pt = part.trim();
                            if !pt.is_empty() { targs.push(parse_type(pt)); }
                        }
                    }
                }
            }
            let _ = args.iter().map(|a| self.infer(a, None)).collect::<Vec<_>>();
            return TyInfo::Class(q, targs);
        }
        // Static/qualified call: `Collectors.toList()`, `List.of()`, `String.valueOf()`, ...
        if let Some((owner, method)) = name.rsplit_once('.') {
            let owner_q = qualify(owner);
            if let Some(m) = self.table.lookup_static(&owner_q, method, args.len()).or_else(|| self.table.lookup_method(&owner_q, method, args.len()).map(|(_, m)| m)) {
                return self.invoke_ext(&owner_q, None, &m, args, expected);
            }
            // enum-like / user class statics
            if let Some(sd) = self.find_struct(owner) {
                if let Some(m) = sd.methods.iter().find(|m| m.name == method && m.params.len() == args.len()) {
                    let _ = args.iter().map(|a| self.infer(a, None)).collect::<Vec<_>>();
                    return ty_from_coarse(m.ret);
                }
            }
            // unknown static: still infer arguments (lambdas get fresh vars)
            let _ = args.iter().map(|a| self.infer(a, None)).collect::<Vec<_>>();
            return TyInfo::Unknown;
        }
        // User function call
        if let Some(f) = self.ast.funcs.iter().find(|f| f.name == name && f.params.len() == args.len()) {
            let _ = args.iter().map(|a| self.infer(a, None)).collect::<Vec<_>>();
            return ty_from_coarse(f.ret);
        }
        // common language builtins
        match name {
            "str" | "String" | "toString" => {
                if name == "String" && args.len() == 1 {
                    let t = self.infer(&args[0], None);
                    return t;
                }
                for a in args { let _ = self.infer(a, None); }
                TyInfo::Str
            }
            "len" | "length" | "int" => {
                for a in args { let _ = self.infer(a, None); }
                TyInfo::Int
            }
            _ => {
                for a in args { let _ = self.infer(a, None); }
                TyInfo::Unknown
            }
        }
    }

    /// Instantiate an external (JDK) method against a receiver type + argument expressions,
    /// unifying method/class type variables through the argument (and lambda) types. All type
    /// variables live in the shared `self.tyvars` map so nested generic calls (e.g. `collect(Collectors.toList())`)
    /// bind the same inference variables across levels.
    fn invoke_ext(&mut self, owner: &str, recv: Option<&TyInfo>, m: &ExtMethod, args: &[Expr], expected: Option<&TyInfo>) -> TyInfo {
        // Static method: class type params come from the method's own declaration context; map
        // receiver class params (if any) into a local class substitution.
        let cls_params = self.table.classes.get(owner).map(|c| c.type_params.clone()).unwrap_or_default();
        let mut cls_map: BTreeMap<String, TyInfo> = BTreeMap::new();
        if let Some(rt) = recv {
            let rt = self.rt(rt);
            if let TyInfo::Class(_, rargs) = &rt {
                if rargs.len() == cls_params.len() {
                    for (tp, a) in cls_params.iter().zip(rargs.iter()) {
                        cls_map.insert(tp.clone(), a.clone());
                    }
                }
            }
        }
        self.invoke_with_cls_map(m, &cls_map, args, expected)
    }

    fn invoke_with_cls_map(&mut self, m: &ExtMethod, cls_map: &BTreeMap<String, TyInfo>, args: &[Expr], expected: Option<&TyInfo>) -> TyInfo {
        // 1) apply class substitution, then 2) replace method type params with fresh vars.
        let mut msub: BTreeMap<String, TyInfo> = BTreeMap::new();
        for tp in &m.type_params {
            let fv = self.fresh_var(tp);
            msub.insert(tp.clone(), fv);
        }
        let param_pats: Vec<TyInfo> = m.params.iter().map(|p| subst(&subst(p, cls_map), &msub)).collect();
        let ret_pat = subst(&subst(&m.ret, cls_map), &msub);
        // Target type propagation (before arguments).
        if let Some(exp) = expected {
            let exp = self.rt(exp);
            self.bind(&exp, &self.rt(&ret_pat));
            self.bind(&self.rt(&ret_pat), &exp);
        }
        // 3) infer each argument against its expected parameter pattern and unify.
        for (i, a) in args.iter().enumerate() {
            let pat = self.rt(&param_pats.get(i).cloned().unwrap_or(TyInfo::Unknown));
            let at = match a {
                Expr::Lambda(..) | Expr::NamedLambda(..) | Expr::LambdaCases(..) => {
                    match self.fn_expected(&pat) {
                        Some(fe @ TyInfo::Fn(_, _)) => {
                            let lam = self.infer(a, Some(&fe));
                            if let (TyInfo::Fn(_, lr), TyInfo::Fn(_, p_ret)) = (&lam, &fe) {
                                self.bind(lr, p_ret);
                            }
                            lam
                        }
                        _ => self.infer(a, None),
                    }
                }
                _ => {
                    let exp_arg = if matches!(pat, TyInfo::Unknown) { None } else { Some(pat.clone()) };
                    self.infer(a, exp_arg.as_ref())
                }
            };
            self.bind(&at, &pat);
        }
        let ret = self.rt(&ret_pat);
        self.finish(&ret)
    }

    /// Replace any remaining inference variables (`?X#n`) with Unknown for final reporting.
    fn finish(&self, t: &TyInfo) -> TyInfo {
        let t = self.rt(t);
        match t {
            TyInfo::TypeVar(n) if n.starts_with('$') => TyInfo::Unknown,
            TyInfo::Class(n, args) => TyInfo::Class(n, args.iter().map(|a| self.finish(a)).collect()),
            TyInfo::Array(e) => TyInfo::Array(alloc::boxed::Box::new(self.finish(&e))),
            TyInfo::Super(e) => TyInfo::Super(alloc::boxed::Box::new(self.finish(&e))),
            TyInfo::Extends(e) => TyInfo::Extends(alloc::boxed::Box::new(self.finish(&e))),
            TyInfo::Wildcard(e) => TyInfo::Wildcard(alloc::boxed::Box::new(self.finish(&e))),
            other => other,
        }
    }

    /// Turn a parameter type (which may be a functional interface like `Function<? super T, ? extends R>`)
    /// into the expected lambda type `Fn(params, ret)` using the SAM of that interface.
    fn fn_expected(&mut self, pat: &TyInfo) -> Option<TyInfo> {
        let p = self.rt(pat);
        if let TyInfo::Class(iface, targs) = &p {
            let fq = iface.clone();
            if fq.starts_with("java.util.function.") || fq == "java.util.Comparator" || fq.ends_with("Operator") || fq == "java.lang.Runnable" || fq == "java.util.concurrent.Callable" {
                let sam = self.table.sam(&fq)?;
                let mut isub = self.table.class_subst(&fq, targs).unwrap_or_default();
                for v in isub.values_mut() {
                    *v = self.rt(v);
                }
                let ps = sam.params.iter().map(|x| {
                    let t = subst(&self.rt(x), &isub);
                    match &t {
                        TyInfo::Super(inner) => (**inner).clone(),
                        TyInfo::Extends(inner) | TyInfo::Wildcard(inner) => (**inner).clone(),
                        _ => t,
                    }
                }).collect::<Vec<_>>();
                let rt = subst(&self.rt(&sam.ret), &isub);
                return Some(TyInfo::Fn(ps, alloc::boxed::Box::new(rt)));
            }
        }
        None
    }

    fn infer_method(&mut self, recv: &Expr, name: &str, args: &[Expr], expected: Option<&TyInfo>) -> TyInfo {
        // `var = await`/casts etc. are represented as nested expressions
        let rt = self.infer(recv, None);
        // `Collectors.<static>` handled in infer_call; here receiver is an instance/class value.
        match &rt {
            TyInfo::Class(cn, cargs) => {
                // User class method?
                if let Some(sd) = self.find_struct(cn) {
                    if let Some(m) = sd.methods.iter().find(|m| m.name == name && m.params.len() == args.len()) {
                        let saved = self.env.clone();
                        // Map the class's type parameters to the receiver's type arguments so
                        // `Box<String>.get()` returns `String` (and `T value` is `String`).
                        let mut csub: BTreeMap<String, TyInfo> = BTreeMap::new();
                        for (tp, a) in sd.tparams.iter().zip(cargs.iter()) {
                            csub.insert(tp.clone(), self.rt(a));
                        }
                        let ps: Vec<TyInfo> = m.params.iter().map(|(_, t)| subst(&ty_from_coarse(*t), &csub)).collect();
                        for (i, a) in args.iter().enumerate() {
                            let pat = ps.get(i).cloned().unwrap_or(TyInfo::Unknown);
                            let expected_fn = self.fn_expected(&pat);
                            let at = match a {
                                Expr::Lambda(..) | Expr::NamedLambda(..) | Expr::LambdaCases(..) => match &expected_fn {
                                    Some(fe @ TyInfo::Fn(_, _)) => {
                                        let lam = self.infer(a, Some(fe));
                                        if let (TyInfo::Fn(_, lr), TyInfo::Fn(_, p_ret)) = (&lam, fe) { self.bind(lr, p_ret); }
                                        lam
                                    }
                                    _ => self.infer(a, None),
                                },
                                _ => self.infer(a, if matches!(pat, TyInfo::Unknown) { None } else { Some(&pat) }),
                            };
                            self.bind(&at, &pat);
                        }
                        self.env = saved;
                        // Prefer the declared source return type (`T get()`) so generic class
                        // methods instantiate (`Box<String>.get()` -> String).
                        if let Some(src_ret) = self.method_decl_ret(cn, name) {
                            let rt = parse_type(&src_ret);
                            let sub = self.rt(&subst(&rt, &csub));
                            if !matches!(sub, TyInfo::Unknown) { return sub; }
                        }
                        return self.rt(&subst(&ty_from_coarse(m.ret), &csub));
                    }
                }
                // External JDK method on the class or its supertypes.
                let q = qualify(cn);
                let rt_r = self.rt(&rt);
                let found = self.table.lookup_method(&q, name, args.len());
                if let Some((decl_cls, m)) = found {
                    // Build the class substitution for the declaring class from the receiver's
                    // type args (walking the superclass/interface chain if needed).
                    let mut cls_map: BTreeMap<String, TyInfo> = BTreeMap::new();
                    let rargs: Vec<TyInfo> = match &rt_r {
                        TyInfo::Class(_, a) => a.iter().map(|x| self.rt(x)).collect(),
                        _ => Vec::new(),
                    };
                    let recv_ent_params = self.table.classes.get(&q).map(|c| c.type_params.clone()).unwrap_or_default();
                    // Map receiver class type params to args, then propagate through supertypes.
                    for (tp, a) in recv_ent_params.iter().zip(rargs.iter()) {
                        cls_map.insert(tp.clone(), a.clone());
                    }
                    if decl_cls.name != q {
                        // map by position onto declaring class type params when chain propagation is
                        // unavailable in the table
                        if !rargs.is_empty() && rargs.len() == decl_cls.type_params.len() {
                            for (tp, a) in decl_cls.type_params.iter().zip(rargs.iter()) {
                                cls_map.entry(tp.clone()).or_insert_with(|| a.clone());
                            }
                        }
                        // Propagate through receiver class's supertypes: e.g. Stream<T> extends
                        // BaseStream<T, Stream<T>>; transitive `Stream<T>` -> `Collection<T>`.
                        let mut cur = self.table.classes.get(&q).cloned();
                        let mut guard = 0;
                        while let Some(e) = cur {
                            guard += 1;
                            if guard > 16 { break; }
                            for ifc in &e.ifaces {
                                if let TyInfo::Class(iname, iargs) = ifc {
                                    if iname == &decl_cls.name {
                                        for (tp, a) in decl_cls.type_params.iter().zip(iargs.iter()) {
                                            let v = self.rt(&subst(a, &cls_map)); cls_map.entry(tp.clone()).or_insert(v);
                                        }
                                    }
                                }
                            }
                            if let Some(TyInfo::Class(sn, sargs)) = &e.super_ty {
                                let sref = self.rt(&subst(sargs.first().unwrap_or(&TyInfo::Unknown), &cls_map));
                                if sn == &decl_cls.name {
                                    for (tp, a) in decl_cls.type_params.iter().zip(sargs.iter()) {
                                        let v = self.rt(&subst(a, &cls_map)); cls_map.entry(tp.clone()).or_insert(v);
                                    }
                                }
                                let _ = sref;
                                cur = self.table.classes.get(sn).cloned();
                            } else {
                                cur = None;
                            }
                        }
                    }
                    let ret = self.invoke_with_cls_map(&m, &cls_map, args, expected);
                    return ret;
                }
                // Common Object/collection implicit methods
                match name {
                    "toString" => {
                        let _ = args.iter().map(|a| self.infer(a, None)).collect::<Vec<_>>();
                        return TyInfo::Str;
                    }
                    "equals" => {
                        let _ = args.iter().map(|a| self.infer(a, None)).collect::<Vec<_>>();
                        return TyInfo::Bool;
                    }
                    "hashCode" => return TyInfo::Int,
                    _ => {}
                }
                let _ = args.iter().map(|a| self.infer(a, None)).collect::<Vec<_>>();
                TyInfo::Unknown
            }
            TyInfo::Str => match name {
                "length" => TyInfo::Int,
                "toUpperCase" | "toLowerCase" | "trim" | "substring" | "replace" | "concat" => {
                    let _ = args.iter().map(|a| self.infer(a, None)).collect::<Vec<_>>();
                    TyInfo::Str
                }
                "startsWith" | "endsWith" | "contains" | "isEmpty" | "equals" | "equalsIgnoreCase" => {
                    let _ = args.iter().map(|a| self.infer(a, None)).collect::<Vec<_>>();
                    TyInfo::Bool
                }
                "indexOf" => TyInfo::Int,
                "charAt" => TyInfo::Char,
                "split" => TyInfo::Class(String::from("java.lang.String"), vec![]),
                _ => {
                    let _ = args.iter().map(|a| self.infer(a, None)).collect::<Vec<_>>();
                    TyInfo::Unknown
                }
            },
            TyInfo::Array(elem) => match name {
                "length" => TyInfo::Int,
                _ => {
                    let _ = args.iter().map(|a| self.infer(a, None)).collect::<Vec<_>>();
                    if name == "clone" { rt.clone() } else { let _ = elem; TyInfo::Unknown }
                }
            },
            _ => {
                // Numeric/other builtin methods: infer arguments anyway.
                let _ = args.iter().map(|a| self.infer(a, None)).collect::<Vec<_>>();
                TyInfo::Unknown
            }
        }
    }

}

// ---------------------------------------------------------------------------------------------
// Public entry points (LSP-facing)
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeclInfo {
    pub name: String,
    pub ty: TyInfo,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FunctionInfo {
    pub name: String,
    pub params: Vec<DeclInfo>,
    pub ret: TyInfo,
    /// Local variable declarations with inferred types (in source order).
    pub locals: Vec<DeclInfo>,
    /// Lambdas encountered in the body: their inferred parameter types.
    pub lambdas: Vec<Vec<DeclInfo>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Analysis {
    pub functions: Vec<FunctionInfo>,
    pub classes: Vec<ClassInfo>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClassInfo {
    pub name: String,
    pub fields: Vec<DeclInfo>,
    pub methods: Vec<FunctionInfo>,
}

/// Analyse the AST using the external signature table: infer local/expression/lambda types.
pub fn analyze(ast: &Ast, table: &TypeTable) -> Analysis {
    let mut out = Analysis { functions: Vec::new(), classes: Vec::new() };
    for f in &ast.funcs {
        out.functions.push(analyze_func(ast, table, None, f, &[]));
    }
    for sd in &ast.structs {
        let mut ci = ClassInfo {
            name: sd.name.clone(),
            fields: sd.fields.iter().map(|(n, t)| {
                let ti = ast.declared_var_types.get(&format!("field:{}.{}", sd.name, n))
                    .map(|s| parse_type(s)).unwrap_or_else(|| ty_from_coarse(*t));
                DeclInfo { name: n.clone(), ty: ti }
            }).collect(),
            methods: Vec::new(),
        };
        for m in &sd.methods {
            let mut fi = analyze_func(ast, table, Some(sd), m, &[]);
            if let Some(src_ret) = ast.declared_var_types.get(&format!("method:{}.{}", sd.name, m.name)) {
                fi.ret = parse_type(src_ret);
            }
            ci.methods.push(fi);
        }
        out.classes.push(ci);
    }
    out
}

fn analyze_func(ast: &Ast, table: &TypeTable, cls: Option<&StructDecl>, f: &crate::Func, _extra: &[DeclInfo]) -> FunctionInfo {
    let mut ctx = Ctx::new(ast, table);
    if let Some(sd) = cls {
        // Map the class's own type parameters to TypeVars so member signatures like `T get()`
        // carry the type variable for instantiation at generic call sites.
        for tp in &sd.tparams {
            ctx.cls_subst.insert(tp.clone(), TyInfo::TypeVar(tp.clone()));
        }
        for (n, t) in &sd.fields {
            ctx.env.insert(format!("this.{}", n), ty_from_coarse(*t));
        }
        ctx.env.insert(String::from("this"), TyInfo::Class(sd.name.clone(), sd.tparams.iter().map(|t| TyInfo::TypeVar(t.clone())).collect()));
    }
    let mut params = Vec::new();
    for (n, t) in &f.params {
        let ti = ty_from_coarse(*t);
        ctx.env.insert(n.clone(), ti.clone());
        params.push(DeclInfo { name: n.clone(), ty: ti });
    }
    walk_stmts(&mut ctx, &f.body);
    FunctionInfo {
        name: f.name.clone(),
        params,
        ret: ty_from_coarse(f.ret),
        locals: ctx.locals.into_iter().map(|(name, ty)| DeclInfo { name, ty }).collect(),
        lambdas: ctx.all_lambdas.into_iter().map(|l| l.into_iter().map(|(name, ty)| DeclInfo { name, ty }).collect()).collect(),
    }
}

fn walk_stmts(ctx: &mut Ctx, body: &[Stmt]) {
    for st in body {
        walk_stmt(ctx, st);
    }
}

fn walk_stmt(ctx: &mut Ctx, st: &Stmt) {
    match st {
        Stmt::Let(n, dt, e) => {
            // Prefer the parser's declared source type name (`List<Person>`, `String[]`, ...):
            // the coarse `Ty` lost generics/array info.
            let decl = match ctx.ast.declared_var_types.get(n) {
                Some(src_ty) if !src_ty.is_empty() => Some(parse_type(src_ty)),
                _ => dt.map(ty_from_coarse),
            };
            let t = ctx.infer(e, decl.as_ref());
            let t = if let Some(d) = decl {
                if matches!(t, TyInfo::Unknown) {
                    d
                } else {
                    ctx.widen_with_decl(&d, t)
                }
            } else {
                t
            };
            ctx.env.insert(n.clone(), t.clone());
            ctx.locals.push((n.clone(), t));
        }
        Stmt::Assign(n, e) => {
            let t = ctx.infer(e, None);
            // keep declared type if present
            if !ctx.env.contains_key(n) || matches!(t, TyInfo::Unknown) {
                ctx.env.insert(n.clone(), t);
            }
        }
        Stmt::ExprStmt(e) | Stmt::Return(e) | Stmt::Throw(e) => {
            let _ = ctx.infer(e, None);
        }
        Stmt::IndexAssign(a, i, v) => {
            let _ = ctx.infer(a, None);
            let _ = ctx.infer(i, None);
            let _ = ctx.infer(v, None);
        }
        Stmt::FieldAssign(a, _, v) => {
            let _ = ctx.infer(a, None);
            let _ = ctx.infer(v, None);
        }
        Stmt::If(c, t, f) => {
            let _ = ctx.infer(c, None);
            let saved = ctx.env.clone();
            walk_stmts(ctx, t);
            let after_t = ctx.env.clone();
            ctx.env = saved;
            walk_stmts(ctx, f);
            for (k, v) in after_t {
                ctx.env.entry(k).or_insert(v);
            }
        }
        Stmt::While(c, b) => {
            let _ = ctx.infer(c, None);
            walk_stmts(ctx, b);
        }
        Stmt::Block(b) => walk_stmts(ctx, b),
        Stmt::ForEach(n, c, b) => {
            let ct = ctx.infer(c, None);
            let elem = match ct {
                TyInfo::Class(_, args) if !args.is_empty() => args[0].clone(),
                TyInfo::Array(e) => *e,
                _ => TyInfo::Unknown,
            };
            let saved = ctx.env.clone();
            ctx.env.insert(n.clone(), elem.clone());
            ctx.locals.push((n.clone(), elem));
            walk_stmts(ctx, b);
            ctx.env = saved;
        }
        Stmt::Try(t, _, _, h, fin) => {
            walk_stmts(ctx, t);
            walk_stmts(ctx, h);
            walk_stmts(ctx, fin);
        }
        Stmt::Labeled(_, inner) => walk_stmt(ctx, inner),
        _ => {}
    }
}

/// Convenience: parse an external signature table from text and analyse Java source (parsed by
/// the jamo frontend parser).
pub fn analyze_java(ast: &Ast, table_text: &str) -> Analysis {
    let table = TypeTable::parse(table_text);
    analyze(ast, &table)
}

/// Analyze using the embedded JDK generic signature table (stream/collection/function classes).
pub fn analyze_java_jdk(ast: &Ast) -> Analysis {
    let table = TypeTable::parse(crate::jdk_sig::JDK_SIGNATURE_TABLE);
    analyze(ast, &table)
}

/// Map an inferred `TyInfo` to the emitter's internal class/kind naming (the strings the shared
/// emitter stores in `var_types`/`var_kinds`), for wiring semantic results into lowering.
pub fn emitter_class_of(t: &TyInfo) -> Option<String> {
    match t {
        TyInfo::Str => Some(String::from("String")),
        TyInfo::Bool => Some(String::from("boolean")),
        TyInfo::Int => Some(String::from("int")),
        TyInfo::Long => Some(String::from("long")),
        TyInfo::Double => Some(String::from("double")),
        TyInfo::Float => Some(String::from("float")),
        TyInfo::Char => Some(String::from("char")),
        TyInfo::Array(e) => emitter_class_of(e).map(|x| alloc::format!("{}[]", x)),
        TyInfo::Class(n, _) => {
            let simple = n.rsplit('.').next().unwrap_or(n);
            if n.starts_with("java.") {
                match simple {
                    "List" | "ArrayList" | "LinkedList" | "Set" | "HashSet" | "LinkedHashSet"
                    | "TreeSet" | "Collection" | "Map" | "HashMap" | "TreeMap" | "LinkedHashMap"
                    | "Optional" | "OptionalInt" | "Stream" | "IntStream" | "StringBuilder"
                    | "StringBuffer" | "String" | "Integer" | "Long" | "Double" | "Float"
                    | "Boolean" | "Character" | "Thread" | "ThreadLocal" => Some(simple.to_string()),
                    "Entry" => Some(String::from("MapEntry")),
                    _ => Some(alloc::format!("java/util/{}", simple)),
                }
            } else {
                Some(simple.to_string())
            }
        }
        _ => None,
    }
}

/// Per-function lambda-parameter class hints derived from semantic analysis: every lambda
/// encountered in the function body (including nested ones), flattened to `(param, class)`
/// pairs. The emitter maps these onto lifted `__lambda_N` functions via their origin function,
/// so a lambda parameter `s` inferred as `String` dispatches `s.toUpperCase()`/`s.length()` on
/// the real `String` receiver even when the lambda had no explicit parameter types.
pub fn emit_lambda_param_hints(ast: &Ast) -> BTreeMap<String, Vec<(String, String)>> {
    let a = analyze_java_jdk(ast);
    let mut out: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    let mut push = |key: String, lams: &[Vec<DeclInfo>]| {
        let mut v: Vec<(String, String)> = Vec::new();
        for lam in lams {
            for p in lam {
                if let Some(c) = emitter_class_of(&p.ty) {
                    if !v.iter().any(|(n, _)| n == &p.name) { v.push((p.name.clone(), c.clone())); }
                }
            }
        }
        if !v.is_empty() { out.insert(key, v); }
    };
    for f in &a.functions {
        push(f.name.clone(), &f.lambdas);
    }
    let mut extras: Vec<(String, Vec<(String, String)>)> = Vec::new();
    for c in &a.classes {
        for m in &c.methods {
            let key = if m.name == "__ctor" { alloc::format!("{}____ctor", c.name) }
                else if m.name == "__fieldinit" { alloc::format!("{}____fieldinit", c.name) }
                else { alloc::format!("{}__{}", c.name, m.name) };
            push(key.clone(), &m.lambdas);
            // The emitter renames the entry static `main` method to `main` (or `Main`): share the
            // lambda parameter hints under that key as well so lifted lambdas from main resolve.
            if m.name == "main" || m.name == "Main" {
                let mut v: Vec<(String, String)> = Vec::new();
                for lam in &m.lambdas {
                    for p in lam {
                        if let Some(c) = emitter_class_of(&p.ty) {
                            if !v.iter().any(|(n, _)| n == &p.name) { v.push((p.name.clone(), c)); }
                        }
                    }
                }
                if !v.is_empty() { extras.push((m.name.clone(), v)); }
            }
        }
    }
    for (k, v) in extras { out.entry(k).or_insert(v); }
    out
}

/// Per-function local/parameter class hints derived from semantic analysis, keyed by the
/// emitter's function name (`Class__method` for class members, plain name for top-level funcs).
/// This is how the shared emitter consumes `semantic::Analysis` (inferred `var` types, generic
/// method results, lambda parameters) without re-implementing inference.
pub fn emit_type_hints(ast: &Ast) -> BTreeMap<String, Vec<(String, String)>> {
    let a = analyze_java_jdk(ast);
    let mut out: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    let mut push = |key: String, params: &[DeclInfo], locals: &[DeclInfo]| {
        let mut v: Vec<(String, String)> = Vec::new();
        for d in params.iter().chain(locals.iter()) {
            if let Some(c) = emitter_class_of(&d.ty) {
                if !v.iter().any(|(n, _)| n == &d.name) { v.push((d.name.clone(), c)); }
            }
        }
        if !v.is_empty() { out.insert(key, v); }
    };
    for f in &a.functions {
        push(f.name.clone(), &f.params, &f.locals);
    }
    let mut extras: Vec<(String, Vec<(String, String)>)> = Vec::new();
    for c in &a.classes {
        for m in &c.methods {
            let key = if m.name == "__ctor" { alloc::format!("{}____ctor", c.name) }
                else if m.name == "__fieldinit" { alloc::format!("{}____fieldinit", c.name) }
                else { alloc::format!("{}__{}", c.name, m.name) };
            push(key, &m.params, &m.locals);
            // The emitter renames the entry static `main` method to `main` (or `Main`): share the
            // inferred local/parameter type hints under that key too so `var` locals and generic
            // results in main get their inferred JDK classes.
            if m.name == "main" || m.name == "Main" {
                let mut v: Vec<(String, String)> = Vec::new();
                for d in m.params.iter().chain(m.locals.iter()) {
                    if let Some(c) = emitter_class_of(&d.ty) {
                        if !v.iter().any(|(n, _)| n == &d.name) { v.push((d.name.clone(), c)); }
                    }
                }
                if !v.is_empty() { extras.push((m.name.clone(), v)); }
            }
        }
    }
    for (k, v) in extras { out.entry(k).or_insert(v); }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_generic_types() {
        assert_eq!(parse_type("String"), TyInfo::Str);
        assert_eq!(parse_type("List<Person>").to_string(), "java.util.List<Person>");
        assert_eq!(
            parse_type("Map<Integer, List<String>>").to_string(),
            "java.util.Map<java.lang.Integer, java.util.List<java.lang.String>>"
        );
        assert_eq!(
            parse_type("Function<? super T, ? extends R>").to_string(),
            "java.util.function.Function<? super T, ? extends R>"
        );
    }

    #[test]
    fn unify_wildcards() {
        let mut sub = BTreeMap::new();
        let arg = parse_type("Collector<String, ?, List<String>>");
        let pat = parse_type("Collector<? super T, A, R>");
        unify_into(&arg, &pat, &mut sub);
        assert_eq!(sub.get("T").map(|t| t.to_string()), Some("java.lang.String".into()));
        assert_eq!(sub.get("R").map(|t| t.to_string()), Some("java.util.List<java.lang.String>".into()));
    }
}


/// One identifier occurrence in source mapped to its inferred type (LSP hover/goto-def data).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpannedSymbol {
    pub name: String,
    pub ty: TyInfo,
    /// Byte offsets in the source text (`start..end`).
    pub start: usize,
    pub end: usize,
    /// `true` for the declaration occurrence (first occurrence), `false` for uses.
    pub is_decl: bool,
}

fn is_ident_char(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_' || c == b'$'
}

/// Lex identifier tokens with byte spans (skips comments and string/char literals).
fn ident_tokens(src: &str) -> Vec<(String, usize, usize)> {
    let b = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        let c = b[i];
        if c == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
            while i < b.len() && b[i] != b'\n' { i += 1; }
            continue;
        }
        if c == b'/' && i + 1 < b.len() && b[i + 1] == b'*' {
            i += 2;
            while i + 1 < b.len() && !(b[i] == b'*' && b[i + 1] == b'/') { i += 1; }
            i += 2;
            continue;
        }
        if c == b'"' || c == b'\'' {
            let q = c;
            i += 1;
            while i < b.len() {
                if b[i] == b'\\' { i += 2; continue; }
                if b[i] == q { i += 1; break; }
                i += 1;
            }
            continue;
        }
        if c.is_ascii_alphabetic() || c == b'_' || c == b'$' {
            let s = i;
            while i < b.len() && is_ident_char(b[i]) { i += 1; }
            out.push((core::str::from_utf8(&b[s..i]).unwrap_or("").to_string(), s, i));
            continue;
        }
        i += 1;
    }
    out
}

/// Build a symbol table with source byte ranges: every identifier occurrence that resolves to a
/// known declaration (params, locals, lambda params, fields, class names) gets its inferred type.
pub fn collect_symbols(src: &str, a: &Analysis) -> Vec<SpannedSymbol> {
    let mut known: BTreeMap<String, TyInfo> = BTreeMap::new();
    fn add(known: &mut BTreeMap<String, TyInfo>, d: &DeclInfo) {
        if !matches!(d.ty, TyInfo::Unknown) {
            known.entry(d.name.clone()).or_insert_with(|| d.ty.clone());
        }
    }
    for f in &a.functions {
        for p in &f.params { add(&mut known, p); }
        for l in &f.locals { add(&mut known, l); }
        for lam in &f.lambdas { for p in lam { add(&mut known, p); } }
    }
    for c in &a.classes {
        known.entry(c.name.clone()).or_insert_with(|| TyInfo::Class(c.name.clone(), Vec::new()));
        for fld in &c.fields { add(&mut known, fld); }
        for m in &c.methods {
            for p in &m.params { add(&mut known, p); }
            for l in &m.locals { add(&mut known, l); }
            for lam in &m.lambdas { for p in lam { add(&mut known, p); } }
        }
    }
    let mut seen_decl: BTreeMap<String, bool> = BTreeMap::new();
    let mut out = Vec::new();
    for (name, start, end) in ident_tokens(src) {
        if let Some(ty) = known.get(&name) {
            let is_decl = !seen_decl.contains_key(&name);
            seen_decl.entry(name.clone()).or_insert(is_decl);
            out.push(SpannedSymbol { name, ty: ty.clone(), start, end, is_decl });
        }
    }
    out
}

/// Type at a byte offset (hover): the symbol whose range contains `offset`, or the identifier
/// token starting at `offset`; `None` when the position is not a known declaration/use.
pub fn type_at(src: &str, a: &Analysis, offset: usize) -> Option<TyInfo> {
    let syms = collect_symbols(src, a);
    if let Some(s) = syms.iter().find(|s| offset >= s.start && offset < s.end) {
        return Some(s.ty.clone());
    }
    let syms2 = syms;
    let _ = syms2;
    None
}

/// Serialize an `Analysis` as a compact JSON document (for LSP/IDE consumers):
///   {"functions":[{"name":..,"params":[{"name":..,"type":".."}],"ret":"..","locals":[...],"lambdas":[[{..}]]}],
///    "classes":[{"name":..,"fields":[...],"methods":[..]}]}
pub fn analysis_to_json(a: &Analysis) -> String { analysis_to_json_with_symbols(a, "") }

/// Like [`analysis_to_json`], adding a `"symbols"` array with source byte ranges (when `src` is
/// provided) for hover/goto-definition queries.
pub fn analysis_to_json_with_symbols(a: &Analysis, src: &str) -> String {
    fn esc(s: &str) -> String {
        let mut o = String::new();
        for c in s.chars() {
            match c {
                '"' => o.push_str("\\\""),
                '\\' => o.push_str("\\\\"),
                '\n' => o.push_str("\\n"),
                c => o.push(c),
            }
        }
        o
    }
    fn decls(v: &[DeclInfo]) -> String {
        let parts: Vec<String> = v.iter().map(|d| format!("{{\"name\":\"{}\",\"type\":\"{}\"}}", esc(&d.name), esc(&d.ty.to_string()))).collect();
        format!("[{}]", parts.join(","))
    }
    fn func(f: &FunctionInfo) -> String {
        let lams: Vec<String> = f.lambdas.iter().map(|l| decls(l)).collect();
        format!(
            "{{\"name\":\"{}\",\"params\":{},\"ret\":\"{}\",\"locals\":{},\"lambdas\":[{}]}}",
            esc(&f.name), decls(&f.params), esc(&f.ret.to_string()), decls(&f.locals), lams.join(",")
        )
    }
    let fns: Vec<String> = a.functions.iter().map(func).collect();
    let cls: Vec<String> = a.classes.iter().map(|c| {
        let ms: Vec<String> = c.methods.iter().map(func).collect();
        format!("{{\"name\":\"{}\",\"fields\":{},\"methods\":[{}]}}", esc(&c.name), decls(&c.fields), ms.join(","))
    }).collect();
    let syms: Vec<String> = if src.is_empty() { Vec::new() } else {
        collect_symbols(src, a).into_iter().map(|s| format!(
            "{{\"name\":\"{}\",\"type\":\"{}\",\"start\":{},\"end\":{},\"decl\":{}}}",
            esc(&s.name), esc(&s.ty.to_string()), s.start, s.end, if s.is_decl { "true" } else { "false" }
        )).collect()
    };
    format!("{{\"functions\":[{}],\"classes\":[{}],\"symbols\":[{}]}}", fns.join(","), cls.join(","), syms.join(","))
}

/// Compact JSON for one hover query: `{"type":"...","name":"..."}` or `{"type":null}`.
pub fn type_at_json(src: &str, a: &Analysis, offset: usize) -> Option<String> {
    fn esc(s: &str) -> String {
        let mut o = String::new();
        for c in s.chars() {
            match c {
                '"' => o.push_str("\\\""),
                '\\' => o.push_str("\\\\"),
                '\n' => o.push_str("\\n"),
                c => o.push(c),
            }
        }
        o
    }
    let syms = collect_symbols(src, a);
    let s = syms.iter().find(|s| offset >= s.start && offset < s.end)?;
    Some(format!("{{\"name\":\"{}\",\"type\":\"{}\"}}", esc(&s.name), esc(&s.ty.to_string())))
}
