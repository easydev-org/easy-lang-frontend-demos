//! **Static type checking** (for demos whose `TypeStrategy` is static). A real frontend pass over
//! the `Ast`: it infers a coarse type (`Int`/`Bool`/`Str`/`Float`) for each expression and rejects
//! assignments/returns whose types clash — e.g. `int x = true`. Runs only when the language is
//! statically typed; dynamic languages skip it (matching Python/Ruby/JS behaviour).
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};

use crate::{Ast, BinOp, Expr, Func, Stmt, Ty, TypeStrategy};

/// Coarse static type used for checking (maps to the IR `Ty` family).
#[derive(Clone, Copy, PartialEq, Debug)]
enum CT { Int, Bool, Str, Float, Any }

fn from_ty(t: Ty) -> CT {
    match t {
        Ty::Bool => CT::Bool,
        Ty::Str => CT::Str,
        Ty::F32 | Ty::F64 => CT::Float,
        // `void` and `java.lang.Object` (untyped reference) accept any value.
        Ty::Unit => CT::Any,
        _ => CT::Int,
    }
}

pub fn check(ast: &Ast) -> Result<(), String> {
    match ast.types {
        TypeStrategy::Dynamic => return Ok(()),    // dynamic languages: no static type errors
        TypeStrategy::WeakStatic => return Ok(()), // C: implicit conversions allowed (weak)
        _ => {}
    }
    for f in &ast.funcs { check_func(f)?; }
    for s in &ast.structs { for m in &s.methods { check_func(m)?; } }
    Ok(())
}

fn check_func(f: &Func) -> Result<(), String> {
    let mut env: BTreeMap<String, CT> = BTreeMap::new();
    for (p, t) in &f.params { env.insert(p.clone(), from_ty(*t)); }
    check_block(&f.body, &mut env, Some(from_ty(f.ret)), &f.name)
}

fn check_block(body: &[Stmt], env: &mut BTreeMap<String, CT>, ret: Option<CT>, fname: &str) -> Result<(), String> {
    for s in body { check_stmt(s, env, ret, fname)?; }
    Ok(())
}

/// Infer the type of an expression; `Any` when unknown (never triggers an error).
fn infer(e: &Expr, env: &BTreeMap<String, CT>) -> CT {
    match e {
        Expr::Int(_) => CT::Int,
        Expr::Float(_) => CT::Float,
        Expr::Bool(_) => CT::Bool,
        Expr::Str(_) => CT::Str,
        Expr::Call(n, a) if n == "__null" && a.is_empty() => CT::Any,
        Expr::FnRef(_) => CT::Any,
        Expr::Lambda(..) | Expr::NamedLambda(..) | Expr::ClosureRef(..) | Expr::LambdaCases(..) => CT::Any,
        // `raise E` diverges (value type is irrelevant); `try…with` yields its last arm's type.
        Expr::Raise(_) => CT::Any,
        Expr::TryWith(body, arms) => {
            if let Some((_, _, last)) = arms.last() { infer(last, env) } else { infer(body, env) }
        }
        Expr::Var(n) => env.get(n).copied().unwrap_or(CT::Any),
        Expr::Bin(op, a, b) => {
            // Comparisons and logical operators yield a Bool.
            if op.is_compare() || matches!(op, BinOp::And | BinOp::Or) {
                return CT::Bool;
            }
            let ta = infer(a, env); let tb = infer(b, env);
            // comparison/logical -> Bool; else unify arithmetic (Bool/Str with Int is a clash,
            // but we only flag the clearest case below; `Any` disables checks).
            match (ta, tb) {
                // String concatenation is Str when either side is a string (the other is stringified).
                (CT::Str, _) | (_, CT::Str) => CT::Str,
                (CT::Float, _) | (_, CT::Float) => CT::Float,
                _ => CT::Int,
            }
        }
        Expr::Neg(a) => infer(a, env),
        Expr::Not(_) => CT::Bool,
        Expr::Call(..) => CT::Any,
        Expr::Method(..) => CT::Any,
        Expr::Index(..) => CT::Any,
        Expr::Record(_) | Expr::Dict(_) | Expr::List(_) => CT::Any,
        Expr::Field(..) => CT::Any,
    }
}

fn compatible(declared: CT, actual: CT) -> bool {
    if actual == CT::Any || declared == CT::Any { return true; }
    if declared == actual { return true; }
    // numeric widening int<->float is fine in static languages
    matches!((declared, actual), (CT::Float, CT::Int) | (CT::Int, CT::Float))
}

fn check_stmt(s: &Stmt, env: &mut BTreeMap<String, CT>, ret: Option<CT>, fname: &str) -> Result<(), String> {
    match s {
        Stmt::Let(n, decl_ty, e) => {
            let at = infer(e, env);
            if let Some(dt) = decl_ty {
                let d = from_ty(*dt);
                if !compatible(d, at) {
                    return Err(format!("type error in `{}`: `{}` declared {:?}, got {:?}", fname, n, d, at));
                }
                env.insert(n.clone(), d);
            } else if !env.contains_key(n) {
                env.insert(n.clone(), at);
            }
            Ok(())
        }
        Stmt::Assign(n, e) => {
            let at = infer(e, env);
            if let Some(&dt) = env.get(n) {
                if !compatible(dt, at) {
                    return Err(format!("type error in `{}`: assign {:?} to `{}`:{:?}", fname, at, n, dt));
                }
            }
            Ok(())
        }
        Stmt::Return(e) => {
            if let Some(rt) = ret {
                let at = infer(e, env);
                if !compatible(rt, at) {
                    return Err(format!("type error in `{}`: return {:?}, expected {:?}", fname, at, rt));
                }
            }
            Ok(())
        }
        Stmt::If(c, t, e) => { check_block(t, env, ret, fname)?; check_block(e, env, ret, fname)?; Ok(()) }
        Stmt::While(c, b) => { check_block(b, env, ret, fname)?; Ok(()) }
        Stmt::Labeled(_, inner) => check_stmt(inner, env, ret, fname),
        Stmt::Block(b) => check_block(b, env, ret, fname),
        _ => Ok(()),
    }
}
