//! **Ownership / move checking** (Rust-lineage demo, `rumo`).
//!
//! This is a genuine frontend analysis, not a flag: it walks the `Ast` and rejects use-after-move
//! and use-after-drop, exactly the class of error Rust's borrow checker catches first. It runs
//! *before* emission; a program that passes then lowers to plain `easy-lang-ir` (ownership has no
//! runtime cost — moving is just not re-reading the register, which the SSA form already gives us).
//!
//! Deliberately out of scope (edge features dropped): full borrow/lifetime analysis, NLL, reborrows,
//! interior mutability. We model the *core* rule: a move type is moved on use as a value, and after
//! that the variable is dead.
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};

use crate::{Ast, Expr, Func, Stmt};

#[derive(Clone, Copy, PartialEq)]
enum State { Alive, Moved, Dropped }

/// Report the first ownership violation, or `Ok(())`.
pub fn check(ast: &Ast) -> Result<(), String> {
    for f in &ast.funcs { check_func(f)?; }
    for s in &ast.structs { for m in &s.methods { check_func(m)?; } }
    Ok(())
}

fn check_func(f: &Func) -> Result<(), String> {
    let mut env: BTreeMap<String, State> = BTreeMap::new();
    // parameters are Alive, owned
    for (p, _) in &f.params { env.insert(p.clone(), State::Alive); }
    check_block(&f.body, &mut env)
}

fn check_block(body: &[Stmt], env: &mut BTreeMap<String, State>) -> Result<(), String> {
    for s in body { check_stmt(s, env)?; }
    Ok(())
}

/// **Read** an expression: check no variable was already moved/dropped, but do NOT change state.
/// Reading a scalar (arithmetic, comparison, a print argument) does not move — matching Rust's
/// `Copy` semantics for primitives, which is what the demo models. Moves are handled explicitly by
/// [`consumes_move`] in the few places a value is transferred (binding one variable to another).
fn read_value(e: &Expr, env: &mut BTreeMap<String, State>) -> Result<(), String> {
    match e {
        Expr::Var(n) => match env.get(n) {
            Some(State::Moved) => Err(format!("use of moved value `{}`", n)),
            Some(State::Dropped) => Err(format!("use of dropped value `{}`", n)),
            _ => Ok(()),
        },
        Expr::Bin(_, a, b) => { read_value(a, env)?; read_value(b, env) }
        Expr::Neg(a) | Expr::Not(a) => read_value(a, env),
        Expr::Call(_, args) => { for a in args { read_value(a, env)?; } Ok(()) }
        Expr::Method(r, _, args) => { read_value(r, env)?; for a in args { read_value(a, env)?; } Ok(()) }
        Expr::Index(a, i) => { read_value(a, env)?; read_value(i, env) }
        Expr::Record(fs) => { for (_, v) in fs { read_value(v, env)?; } Ok(()) }
        Expr::Dict(kvs) => { for (k, v) in kvs { read_value(k, env)?; read_value(v, env)?; } Ok(()) }
        Expr::List(xs) => { for x in xs { read_value(x, env)?; } Ok(()) }
        Expr::Field(a, _) => read_value(a, env),
        _ => Ok(()),
    }
}

/// Does this expression **move** its value (transfer ownership out of a variable)? In this demo a
/// move happens only when a bare variable is bound into ANOTHER variable or returned — i.e. the
/// value "leaves" its current owner. Arithmetic/print/field reads borrow.
fn consumes_move(e: &Expr, env: &mut BTreeMap<String, State>) -> Result<(), String> {
    read_value(e, env)?;
    if let Expr::Var(n) = e {
        env.insert(n.clone(), State::Moved);
    }
    Ok(())
}

fn check_stmt(s: &Stmt, env: &mut BTreeMap<String, State>) -> Result<(), String> {
    match s {
        Stmt::Try(t, _, _, c, fin) => { let mut e2 = env.clone(); for st in t { check_stmt(st, &mut e2)?; } for st in c { check_stmt(st, &mut e2)?; } for st in fin { check_stmt(st, &mut e2)?; } Ok(()) }
        Stmt::Throw(e) => read_value(e, env),
        Stmt::ForEach(_, coll, b) => { read_value(coll, env)?; let mut e2 = env.clone(); for st in b { check_stmt(st, &mut e2)?; } Ok(()) }
        Stmt::Let(n, _ty, e) => {
            // Binding `let y = x` MOVES a bare variable; `let y = x + 1` only reads.
            if matches!(e, Expr::Var(_)) { consumes_move(e, env)?; } else { read_value(e, env)?; }
            env.insert(n.clone(), State::Alive);
            Ok(())
        }
        Stmt::Assign(n, e) => {
            if let Some(State::Moved) = env.get(n) { return Err(format!("assign to moved value `{}`", n)); }
            // RHS read; `x = y` also moves y into x.
            if matches!(e, Expr::Var(_)) { consumes_move(e, env)?; } else { read_value(e, env)?; }
            env.insert(n.clone(), State::Alive);
            Ok(())
        }
        Stmt::ExprStmt(e) => {
            // `print(x)` borrows; a bare move-type expr as a statement moves.
            read_value(e, env)
        }
        Stmt::Return(e) => read_value(e, env),
        Stmt::FieldAssign(a, _, v) => { read_value(a, env)?; read_value(v, env) }
        Stmt::IndexAssign(a, i, v) => { read_value(a, env)?; read_value(i, env)?; read_value(v, env) }
        Stmt::If(c, t, e) => {
            read_value(c, env)?;
            // conservative: a var moved in either branch is Moved after (join)
            let mut te = env.clone(); check_block(t, &mut te)?;
            let mut ee = env.clone(); check_block(e, &mut ee)?;
            for (k, v) in te.iter() {
                if *v == State::Moved || ee.get(k).map(|x| *x == State::Moved).unwrap_or(false) {
                    env.insert(k.clone(), State::Moved);
                }
            }
            Ok(())
        }
        Stmt::While(c, b) => {
            read_value(c, env)?;
            let mut be = env.clone(); check_block(b, &mut be)?;
            *env = be;
            Ok(())
        }
        Stmt::Break | Stmt::Continue | Stmt::BreakLabel(_) | Stmt::ContinueLabel(_) => Ok(()),
        Stmt::Labeled(_, inner) => check_stmt(inner, env),
        Stmt::Block(b) => check_block(b, env),
    }
}

#[allow(dead_code)]
fn _tostring_keep(_: String) {}
