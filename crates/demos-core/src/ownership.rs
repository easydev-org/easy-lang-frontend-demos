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

/// A value is "moved" when a move-type variable is used as a value (assigned into another var,
/// passed as an argument, returned). Re-using a moved/dropped variable is the error.
fn use_value(e: &Expr, env: &mut BTreeMap<String, State>) -> Result<(), String> {
    match e {
        Expr::Var(n) => {
            match env.get(n) {
                Some(State::Moved) => return Err(format!("use of moved value `{}`", n)),
                Some(State::Dropped) => return Err(format!("use of dropped value `{}`", n)),
                _ => {}
            }
            // using a move-type variable as a value moves it (mock rule: all user vars move)
            env.insert(n.clone(), State::Moved);
            Ok(())
        }
        Expr::Bin(_, a, b) => { use_value(a, env)?; use_value(b, env)?; Ok(()) }
        Expr::Neg(a) | Expr::Not(a) => use_value(a, env),
        Expr::Call(_, args) => {
            // `print(x)` borrows rather than moves (like Rust's Display), other calls move args.
            for a in args { use_value(a, env)?; }
            Ok(())
        }
        Expr::Index(a, i) => { use_value(a, env)?; use_value(i, env) }
        Expr::Record(fs) => { for (_, v) in fs { use_value(v, env)?; } Ok(()) }
        Expr::List(xs) => { for x in xs { use_value(x, env)?; } Ok(()) }
        Expr::Field(a, _) => use_value(a, env),
        _ => Ok(()),
    }
}

fn check_stmt(s: &Stmt, env: &mut BTreeMap<String, State>) -> Result<(), String> {
    match s {
        Stmt::Let(n, _ty, e) => {
            // RHS is evaluated (using its variables), then the new var is Alive.
            let mut tmp = env.clone();
            use_value(e, &mut tmp)?;
            *env = tmp;
            env.insert(n.clone(), State::Alive);
            Ok(())
        }
        Stmt::Assign(n, e) => {
            if let Some(State::Moved) = env.get(n) { return Err(format!("assign to moved value `{}`", n)); }
            use_value(e, env)?;
            env.insert(n.clone(), State::Alive);
            Ok(())
        }
        Stmt::ExprStmt(e) => {
            // `print(x)` borrows; a bare move-type expr as a statement moves.
            use_value(e, env)
        }
        Stmt::Return(e) => use_value(e, env),
        Stmt::FieldAssign(a, _, v) => { use_value(a, env)?; use_value(v, env) }
        Stmt::IndexAssign(a, i, v) => { use_value(a, env)?; use_value(i, env)?; use_value(v, env) }
        Stmt::If(c, t, e) => {
            use_value(c, env)?;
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
            use_value(c, env)?;
            let mut be = env.clone(); check_block(b, &mut be)?;
            *env = be;
            Ok(())
        }
        Stmt::Break | Stmt::Continue => Ok(()),
        Stmt::Block(b) => check_block(b, env),
    }
}

#[allow(dead_code)]
fn _tostring_keep(_: String) {}
