//! Decision 21: one environment plan per function, which every tier follows.
//!
//! V8 (`Scope::Lookup`, `ContextChainLength`), SpiderMonkey (`EnvironmentCoordinate`,
//! `GetAliasedVar`) and JSC (`resolve_scope`/`get_from_scope`) each have one scope analysis
//! that decides which bindings live in an environment record, whether a scope makes a record at
//! all, and the record's slots; every tier builds records that way, so a (hops, slot) proven
//! once holds for every closure of a function. Here the compiled tiers make a function's record
//! from its `ActivationPlan` and the tree-walker makes its own, so the plan below is what both
//! follow:
//!
//! - [`PlanKind::Public`]: the function's activation is a record in every tier, and its first
//!   bindings, slot for slot, are [`FunctionPlan::prefix`]: the function-level bindings that an
//!   inner function names (and `this` when an inner arrow reads it). The compiled tiers order
//!   their `ActivationPlan` so; the tree-walker inserts the prefix first.
//! - [`PlanKind::Private`]: nothing in the activation is named by an inner function. Compiled
//!   code makes no record; the tree-walker's record is marked private, and a closure made in it
//!   takes the nearest record that is not private as its [[Environment]] (`closure_env`), as if
//!   the record did not exist.
//! - [`PlanKind::Opaque`]: anything else (a direct eval or `with` anywhere inside, parameter
//!   expressions, an arrow reading `new.target`, a derived constructor, a generator or async
//!   function, whose compiled body makes a second activation, ...): the records stay
//!   as each tier makes them, and no static address crosses the function's scope.
//!
//! Each function's [`OuterContext`] lists the planned records from its [[Environment]] outward,
//! as its enclosing function's plan found them; a name an inner function reads resolves through
//! it to a static (hops, slot) when only planned records lie on the path. Sloppy direct eval and
//! `with` make the scopes they could shadow opaque, so their names keep the name caches, which
//! are the guard (SpiderMonkey's rule: `EmitterScope.cpp`'s dynamic fallbacks).

use super::*;
use std::cell::OnceCell;

/// A function's plan and outer context, cached on its AST (shared by every heap: both are
/// syntactic).
#[derive(Default, Debug)]
pub(crate) struct FunctionScopes {
    plan: OnceCell<Rc<FunctionPlan>>,
    /// Set by the enclosing function's plan, when that plan was made.
    outer: OnceCell<Rc<OuterContext>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlanKind {
    Opaque,
    Private,
    Public,
}

/// One planned binding of a record: its name and whether a read must test it for TDZ.
#[derive(Debug)]
pub(crate) struct PlanBinding {
    pub(crate) name: Rc<str>,
    /// A `let`/`const`/`class` (or `this`, uninitialized in a derived constructor) may be read
    /// before its initialization: a read tests the empty word.
    pub(crate) lexical: bool,
    /// An assignment may store into it: not a `const` or `using` binding, a class's own name, a
    /// function expression's self-name or `this`, whose stores keep the checked path that
    /// throws (or ignores a sloppy self-name store).
    pub(crate) mutable: bool,
}

#[derive(Debug)]
pub(crate) struct FunctionPlan {
    pub(crate) kind: PlanKind,
    /// A public activation's leading bindings, slot for slot, in canonical (name) order.
    pub(crate) prefix: Rc<[PlanBinding]>,
    /// A public activation's in-place capacity for the tree-walker: at least every binding its
    /// FunctionDeclarationInstantiation can make, so that its record never spills.
    pub(crate) capacity: usize,
    /// Why an opaque plan is (for `TRUST_JS_SCOPE_LOG`).
    pub(crate) why: &'static str,
    /// The capture analysis the plan came from (which admits eval and `with`), which compiling
    /// the function reuses.
    pub(crate) scan: Option<Rc<PlanScan>>,
}

/// A function's capture analysis (`CaptureScan::run`'s results, with `with`'s presence).
#[derive(Debug)]
pub(crate) struct PlanScan {
    pub(crate) captured: crate::fasthash::FastSet<String>,
    pub(crate) env_this: bool,
    pub(crate) homed: Vec<(String, bool)>,
    pub(crate) runtime: crate::fasthash::FastSet<String>,
    pub(crate) direct_eval: bool,
    pub(crate) with: bool,
}

impl FunctionPlan {
    fn opaque(why: &'static str, scan: Option<Rc<PlanScan>>) -> Rc<Self> {
        Rc::new(Self {
            kind: PlanKind::Opaque,
            prefix: Rc::from(Vec::new()),
            capacity: 0,
            why,
            scan,
        })
    }
}

/// The planned records around a function, innermost first: what lies between its
/// [[Environment]] and the first scope that is not planned (a barrier), as far as static
/// addressing may look.
#[derive(Debug)]
pub(crate) struct OuterContext {
    /// Each record's planned bindings, slot for slot; a record may hold others after them.
    records: Vec<Rc<[PlanBinding]>>,
    /// The enclosing function's context, which continues after `records`; `None` is a barrier.
    parent: Option<Rc<OuterContext>>,
    /// Why the context ends after `records` without a parent, when a plan found a barrier
    /// there (for `TRUST_JS_SCOPE_LOG`).
    stop: Option<&'static str>,
    /// The context ends at the realm's global environment: a Script's own inner functions'
    /// contexts end in one (`plan_script`), and theirs inherit it.
    global: bool,
}

/// A name's static address from a function's [[Environment]]: `hops` parent links, then `slot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OuterAddress {
    pub(crate) hops: u16,
    pub(crate) slot: u16,
    pub(crate) lexical: bool,
    /// The binding is mutable (`PlanBinding::mutable`): a store may write it in place.
    pub(crate) mutable: bool,
}

impl OuterContext {
    /// The static address of `name`, if only planned records lie between the function's
    /// [[Environment]] and the record that binds it.
    pub(crate) fn resolve(&self, name: &str) -> Option<OuterAddress> {
        let mut hops = 0usize;
        let mut context = Some(self);
        while let Some(current) = context {
            for record in &current.records {
                if let Some(slot) = record.iter().position(|binding| &*binding.name == name) {
                    return Some(OuterAddress {
                        hops: u16::try_from(hops).ok()?,
                        slot: u16::try_from(slot).ok()?,
                        lexical: record[slot].lexical,
                        mutable: record[slot].mutable,
                    });
                }
                hops += 1;
            }
            context = current.parent.as_deref();
        }
        None
    }

    /// The number of records from the function's [[Environment]] to the realm's global
    /// environment, when `name` is bound in none of them and they are all planned: the name is
    /// the global environment's, which a read can then search directly (as V8's LdaGlobal,
    /// SpiderMonkey's GetGName and JSC's global resolve types do).
    pub(crate) fn resolve_global(&self, name: &str) -> Option<u16> {
        if self.resolve(name).is_some() {
            return None;
        }
        let mut hops = 0usize;
        let mut context = self;
        loop {
            hops += context.records.len();
            match context.parent.as_deref() {
                Some(parent) => context = parent,
                None => break,
            }
        }
        (context.global && context.stop.is_none())
            .then(|| u16::try_from(hops).ok())
            .flatten()
    }

    /// Where a resolution of a name it does not bind stops (for `TRUST_JS_SCOPE_LOG`).
    pub(crate) fn stop(&self) -> &'static str {
        let mut context = self;
        while let Some(parent) = context.parent.as_deref() {
            context = parent;
        }
        context.stop.unwrap_or("end of the planned records")
    }
}

impl crate::ast::Function {
    /// The function's plan, made on first use (see the module docs). `derived` says whether the
    /// function is a derived class's constructor, which keeps its records as each tier makes them.
    pub(crate) fn scope_plan(&self, derived: bool) -> &FunctionPlan {
        self.scopes.plan.get_or_init(|| {
            let plan = plan(self, derived);
            if super::scope_log_enabled() {
                eprintln!(
                    "[scope-plan] {}@{} {:?} {} prefix={}",
                    self.name.as_deref().unwrap_or("<anonymous>"),
                    self.start,
                    plan.kind,
                    plan.why,
                    plan.prefix.len()
                );
            }
            plan
        })
    }

    /// A completed syntax-only capture analysis, without planning a function on this path.
    pub(super) fn cached_capture_scan(&self) -> Option<&PlanScan> {
        self.scopes.plan.get()?.scan.as_deref()
    }

    /// The planned records around the function (see [`OuterContext`]), if its enclosing
    /// function's plan recorded them.
    pub(crate) fn outer_context_rc(&self) -> Option<Rc<OuterContext>> {
        self.scopes.outer.get().cloned()
    }
}

/// The binding a named function expression's self-name record holds (see
/// `Interp::make_function_named`).
fn self_name_record(function: &crate::ast::Function) -> Rc<[PlanBinding]> {
    Rc::from(vec![PlanBinding {
        name: Rc::from(function.name.as_deref().unwrap_or_default()),
        lexical: false,
        mutable: false,
    }])
}

/// The binding an object literal method's home record holds (`%homeobject%`).
fn home_record() -> Rc<[PlanBinding]> {
    Rc::from(vec![PlanBinding {
        name: Rc::from("%homeobject%"),
        lexical: false,
        mutable: false,
    }])
}

/// The records a class's constructor, method or accessor closes over, innermost first, as
/// `Interp::begin_class_evaluation` and `finish_class_evaluation` make them in every tier: the
/// instance or static record (the home object and the class's own `%`-named bindings), the
/// private-name record (`#`-named), and the class-name record, which binds the class's name, in
/// its TDZ until the class is defined. None binds a name an identifier can spell but the last.
fn class_records(name: Option<&Rc<str>>) -> [Rc<[PlanBinding]>; 3] {
    let none: Rc<[PlanBinding]> = Rc::from(Vec::new());
    let named = match name {
        Some(name) => Rc::from(vec![PlanBinding {
            name: name.clone(),
            lexical: true,
            mutable: false,
        }]),
        None => none.clone(),
    };
    [none.clone(), none, named]
}

fn plan(function: &crate::ast::Function, derived: bool) -> Rc<FunctionPlan> {
    if !scope_plans_enabled() {
        return FunctionPlan::opaque("plans off", None);
    }
    if function.self_hosted || function.default_ctor {
        return FunctionPlan::opaque("built-in", None);
    }
    let mut scan = CaptureScan::new(function, true);
    scan.children = Some(Vec::new());
    let Some((captured, env_this, homed, runtime, direct_eval, scan)) =
        CaptureScan::run_scan(scan, function)
    else {
        return FunctionPlan::opaque("capture analysis", None);
    };
    let analysis = Rc::new(PlanScan {
        captured: captured.clone(),
        env_this,
        homed: homed.clone(),
        runtime,
        direct_eval,
        with: scan.saw_with,
    });
    let opaque = if derived {
        Some("derived constructor")
    } else if crate::interpreter::params_have_expr(&function.params)
        && !parameter_expressions_safe(function)
    {
        Some("parameter expressions")
    } else if function.scan_flags() & (crate::ast::SCAN_NEW_TARGET | crate::ast::SCAN_HOME) != 0 {
        // `new.target` and `super` (a derived constructor's `super()` among them) are found by
        // walking the records, from the arrows that read them too; keep those records whole.
        Some("new.target or super")
    } else if direct_eval || scan.saw_with {
        Some("direct eval or with")
    } else {
        None
    };
    if let Some(why) = opaque {
        // Inner functions keep their own self-name and home records.
        record_children(function, &scan, None, Some(why));
        return FunctionPlan::opaque(why, Some(analysis));
    }
    // The function-level bindings an inner function can name: its own name (a function
    // expression's) lives in its self-name record instead, outside the activation.
    let mut declared = crate::fasthash::FastSet::default();
    for name in crate::interpreter::param_bound_names(&function.params) {
        declared.insert(name);
    }
    if !function.is_arrow {
        declared.insert("arguments".to_string());
    }
    if !hoisted_vars(&function.body, true, function.is_strict, &mut declared) {
        return FunctionPlan::opaque("hoisting", Some(analysis));
    }
    let blocked = crate::interpreter::param_bound_names(&function.params);
    let hoist = crate::interpreter::collect_hoist_ops(&function.body, function.is_strict, &blocked);
    for op in &hoist {
        if let HoistOp::AnnexB(name, _) = op {
            declared.insert(name.clone());
        }
    }
    let mut lexicals = crate::fasthash::FastSet::default();
    scan.declare_lexicals(&function.body, &mut lexicals);
    // The body's immutable top-level lexicals: `const`, `using` and `await using`.
    let mut immutable = crate::fasthash::FastSet::default();
    for statement in function.body.iter() {
        if let Stmt::VarDecl {
            kind: DeclKind::Const | DeclKind::Using | DeclKind::AwaitUsing,
            decls,
        } = statement
        {
            for (pattern, _) in decls {
                pat_idents(pattern, &mut immutable);
            }
        }
    }
    let mut prefix: Vec<PlanBinding> = captured
        .iter()
        .filter(|name| declared.contains(*name) || lexicals.contains(*name))
        .map(|name| PlanBinding {
            name: Rc::from(name.as_str()),
            lexical: lexicals.contains(name) && !declared.contains(name),
            mutable: !immutable.contains(name),
        })
        .collect();
    if env_this && !function.is_arrow {
        prefix.push(PlanBinding {
            name: Rc::from("this"),
            lexical: true,
            mutable: false,
        });
    }
    prefix.sort_by(|left, right| left.name.cmp(&right.name));
    let public = !prefix.is_empty() || !homed.is_empty();
    let coroutine = function.is_generator || function.is_async;
    let scan_flags = function.scan_flags();
    // A sloppy body that reads `arguments` with simple formals: whether its compiled form keeps
    // the formals in an activation depends on how it uses the object (`compile_inner`).
    let mapped = !function.is_strict
        && !function.is_arrow
        && scan_flags & crate::ast::SCAN_ARGUMENTS != 0
        && !function.params.is_empty()
        && function.params.iter().all(|parameter| {
            !parameter.rest
                && parameter.default.is_none()
                && matches!(parameter.pattern, Pattern::Ident(_))
        });
    let kind = if coroutine {
        // A compiled generator or async function makes an activation of its own, in its own
        // order, below the record FunctionDeclarationInstantiation made (`Chunk::make_activation`):
        // its closures' records differ between tiers, so their reads keep the name caches.
        record_children(function, &scan, None, Some("coroutine"));
        return FunctionPlan::opaque("coroutine", Some(analysis));
    } else if public {
        PlanKind::Public
    } else if mapped {
        record_children(function, &scan, None, Some("mapped arguments"));
        return FunctionPlan::opaque("mapped arguments", Some(analysis));
    } else {
        PlanKind::Private
    };
    // Every binding FunctionDeclarationInstantiation can make: formals, hoisted names, body
    // lexicals, and the activation's own (`this`, `arguments`, `new.target`, the super markers).
    let capacity = blocked.len() + hoist.len() + lexicals.len() + 8;
    if kind == PlanKind::Public && capacity > crate::interpreter::MAX_INLINE_SLOTS {
        record_children(function, &scan, None, Some("activation too large"));
        return FunctionPlan::opaque("activation too large", Some(analysis));
    }
    let prefix: Rc<[PlanBinding]> = Rc::from(prefix);
    record_children(
        function,
        &scan,
        (kind == PlanKind::Public).then(|| prefix.clone()),
        None,
    );
    Rc::new(FunctionPlan {
        kind,
        prefix,
        capacity,
        why: "",
        scan: Some(analysis),
    })
}

/// Give each inner function the scan met directly in `function`'s body its outer context: its
/// own self-name or home record, then (unless a barrier or `stop` intervenes) `activation`, a
/// public activation's planned bindings, and `function`'s own outer context.
fn record_children(
    function: &crate::ast::Function,
    scan: &CaptureScan,
    activation: Option<Rc<[PlanBinding]>>,
    stop: Option<&'static str>,
) {
    let outer = function.scopes.outer.get().cloned();
    for (child, barrier, kind) in scan.children.as_deref().unwrap_or_default() {
        // SAFETY: the scan borrowed `function`'s AST, which owns every child it met.
        let child = unsafe { &**child };
        let mut records = Vec::new();
        let mut stop = barrier.or(stop);
        if child.needs_self_environment() {
            records.push(self_name_record(child));
        } else {
            match kind {
                ChildRecords::Home if child.observes_home_object() => records.push(home_record()),
                ChildRecords::ClassMember(name) => {
                    records.extend(class_records(name.as_ref()));
                    // A private activation is a record in the tree-walker only, and the class's
                    // records close over it there: the outer context ends with the class's.
                    if stop.is_none() && activation.is_none() {
                        stop = Some("class in a private function");
                    }
                }
                ChildRecords::Home | ChildRecords::Plain => {}
            }
        }
        let parent = if stop.is_none() {
            records.extend(activation.clone());
            outer.clone()
        } else {
            None
        };
        let _ = child.scopes.outer.set(Rc::new(OuterContext {
            records,
            parent,
            stop,
            global: false,
        }));
    }
}

/// Decision 21: a Script's own inner functions get outer contexts that end at the realm's
/// global environment, in which ScriptEvaluation runs the body (spec.html, ScriptEvaluation and
/// GlobalDeclarationInstantiation): a name that no planned record on the way binds is the
/// global environment's (`OuterContext::resolve_global`). The usual barriers apply (blocks
/// with lexicals, `with`, classes, ...); a direct eval in the Script can only add global
/// bindings, which the global environment's search finds. Called once per Script, before its
/// body runs; the contexts are syntactic, shared by every realm that runs the Script.
pub(crate) fn plan_script(body: &[Stmt], strict: bool) {
    if !scope_plans_enabled() {
        return;
    }
    let script = crate::bytecode::script_function(body, strict);
    let mut scan = CaptureScan::new(&script, true);
    scan.children = Some(Vec::new());
    scan.shallow_children = true;
    let Some((.., scan)) = CaptureScan::run_scan(scan, &script) else {
        return;
    };
    let _ = script.scopes.outer.set(Rc::new(OuterContext {
        records: Vec::new(),
        parent: None,
        stop: None,
        global: true,
    }));
    record_children(&script, &scan, None, None);
}

/// `TRUST_JS_SCOPE_PLANS=0` turns Decision 21's plans off: every function is opaque.
pub(crate) fn scope_plans_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("TRUST_JS_SCOPE_PLANS").as_deref() != Ok("0"))
}
