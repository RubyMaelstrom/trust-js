//! Settled AST loop backedges enter a new baseline chunk without replaying a head.
//!
//! The enclosing Rust evaluator retains its scopes, handlers and resources. This chunk owns
//! only operations after the transfer, including each newly entered iteration's cleanup.
//! ECMA-262 §§14.7.2.2, 14.7.3.2, 14.7.4.3 and 14.7.5.7 (local snapshot e28783d5).
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RootKind {
    While,
    DoWhile,
    For,
    ForIn,
    ForOf,
}

/// Borrowed syntax only: the cold path neither clones the AST nor analyzes the subtree.
#[derive(Clone, Copy)]
pub(crate) enum Source<'a> {
    While(&'a Expr, &'a Stmt),
    DoWhile(&'a Stmt, &'a Expr),
    For(
        Option<&'a ForInit>,
        Option<&'a Expr>,
        Option<&'a Expr>,
        &'a Stmt,
    ),
    ForInOf(Option<DeclKind>, &'a Pattern, &'a Stmt, bool),
}

impl Source<'_> {
    fn kind(&self) -> RootKind {
        match self {
            Self::While(..) => RootKind::While,
            Self::DoWhile(..) => RootKind::DoWhile,
            Self::For(..) => RootKind::For,
            Self::ForInOf(_, _, _, true) => RootKind::ForOf,
            Self::ForInOf(_, _, _, false) => RootKind::ForIn,
        }
    }

    fn owned(&self) -> (RootKind, Stmt) {
        match self {
            Self::While(test, body) => (
                RootKind::While,
                Stmt::While {
                    test: (*test).clone(),
                    body: Box::new(LoopBody::new((*body).clone())),
                },
            ),
            Self::DoWhile(body, test) => (
                RootKind::DoWhile,
                Stmt::DoWhile {
                    body: Box::new(LoopBody::new((*body).clone())),
                    test: (*test).clone(),
                },
            ),
            Self::For(init, test, update, body) => (
                RootKind::For,
                Stmt::For {
                    init: init.map(|init| Box::new(init.clone())),
                    test: test.cloned(),
                    update: update.cloned(),
                    body: Box::new(LoopBody::new((*body).clone())),
                },
            ),
            Self::ForInOf(decl, left, body, of) => (
                if *of {
                    RootKind::ForOf
                } else {
                    RootKind::ForIn
                },
                Stmt::ForInOf {
                    decl: *decl,
                    left: (*left).clone(),
                    right: Expr::Undefined,
                    of: *of,
                    is_await: false,
                    body: Box::new(LoopBody::new((*body).clone())),
                },
            ),
        }
    }
}

pub(crate) enum Seed<'a> {
    None,
    ForIn(&'a Value, &'a crate::eval::ForInKeys, u32),
    ForOf(&'a Value, &'a Value),
}

/// When a tree-walked loop leaves the tree-walker: one bounded admission attempt per dynamic
/// loop execution. A loop of a function's own body charges each backedge to the function's
/// tier-up budget, which its calls spend too (`FunctionRuntime::tier_budget_spent`); once the
/// budget is spent the function compiles, and while it has code a header visit of any of its
/// tree-walked loops is admitted, so the call moves into the compiled function at a body-level
/// loop and into the loop's fragment elsewhere. Every loop is also admitted after 128
/// backedges of one execution, the only rule for a function that does not compile and for code
/// outside functions. Failed compilation leaves the settled AST phase untouched; no source-text
/// or process-global executable cache is involved.
pub(crate) struct Admission {
    remaining: u32,
    /// The function whose budget this loop spends, while its tier is undecided or compiled.
    owner: Option<Owner>,
}

struct Owner {
    function: Rc<Function>,
    threshold: u32,
    /// The function's size in tier-up units (`Function::tier_units`).
    units: u64,
    /// The call path would compile the function for this activation: not a derived
    /// constructor's, whose bodies compile apart, nor a closure's under `with`.
    compiles: bool,
    /// The next header visit is the loop's first, not an executed backedge.
    first: bool,
}

/// Only execution-policy facts are copied. This is not a new ECMAScript execution context:
/// ScriptOrModule, Realm, PrivateEnvironment, FunctionEnvironment (this/super/new.target),
/// VariableEnvironment and the active with/eval chain remain those of the parked evaluator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Context {
    strict: bool,
    async_generator: bool,
    tail_calls: bool,
}

pub(super) struct Plan {
    pub(super) chunk: Rc<Chunk>,
    pub(super) source_bytes: usize,
    pub(super) completion_slot: u16,
    pub(super) seed_slots: Vec<u16>,
    pub(super) private_slots: Vec<(Rc<str>, u16)>,
    pub(super) active: std::cell::Cell<usize>,
}

impl Context {
    pub(super) fn current(i: &Interp) -> Self {
        Self {
            strict: i.strict,
            async_generator: i.in_async_gen_body && crate::coroutine::in_async_gen(),
            tail_calls: i.tco_ok && !i.using_stack.iter().any(|frame| !frame.is_empty()),
        }
    }
}

impl Admission {
    pub(crate) fn new(i: &Interp, site: &LoopSite) -> Self {
        if matches!(i.tier, Tier::Interp) {
            return Self {
                remaining: 0,
                owner: None,
            };
        }
        // The first visit is the initial header, not an executed backedge.
        Self {
            remaining: 129,
            owner: owner(i, site),
        }
    }

    #[inline]
    pub(crate) fn ready(&mut self) -> bool {
        if self.remaining == 0 {
            return false;
        }
        if let Some(owner) = &mut self.owner {
            if owner.spent() {
                self.remaining = 0;
                return true;
            }
        }
        self.remaining -= 1;
        self.remaining == 0
    }
}

impl Owner {
    /// Count this header visit's backedge; whether the function's budget is spent, compiling
    /// it the first time, or it already has code.
    #[inline]
    fn spent(&mut self) -> bool {
        let runtime = self.function.runtime();
        if !std::mem::replace(&mut self.first, false) {
            runtime
                .backedges
                .set(runtime.backedges.get().saturating_add(1));
        }
        if let Some(code) = runtime.code.get() {
            return code.is_some();
        }
        if !runtime.tier_budget_spent(runtime.calls.get(), self.threshold, self.units) {
            return false;
        }
        drop(runtime);
        self.tier_up();
        true
    }

    #[cold]
    fn tier_up(&self) {
        if self.compiles {
            let runtime = self.function.runtime();
            if runtime.code.get().is_none() {
                let _ = runtime.code.set(crate::interpreter::tier_compile(
                    &self.function,
                    false,
                    "loop budget",
                ));
            }
        }
    }
}

/// The function whose tree-walked activation runs `site`, when the loop is in that function's
/// own body: not a direct eval's, nor a Script's that a host runs inside the call. A site
/// remembers its function after the first ask (`LoopSite::owner`).
fn owner(i: &Interp, site: &LoopSite) -> Option<Owner> {
    let frame = i.fn_frames.last()?;
    let callee = frame.callee();
    let callee = callee.borrow();
    let crate::value::ObjectKind::User(user) = &callee.kind else {
        return None;
    };
    let function = &user.func;
    if function.is_async || function.is_generator {
        return None;
    }
    let key = Rc::as_ptr(function) as usize;
    match site.owner() {
        0 => {
            let owned = function_owns_loop(function, site);
            site.set_owner(if owned { key } else { LoopSite::NO_FUNCTION });
            if !owned {
                return None;
            }
        }
        owner if owner != key => return None,
        _ => {}
    }
    Some(Owner {
        function: Rc::clone(function),
        threshold: i.tier_threshold,
        units: function.tier_units(),
        compiles: !(frame.construct && callee.class_kind() == crate::value::CLASS_DERIVED)
            && !user.env.borrow().under_with(),
        first: true,
    })
}

/// Called only after Admission::ready at an exact settled phase. An error before commitment
/// belongs to the parked AST loop; after Some, the fragment owns all remaining loop cleanup.
pub(crate) fn enter(
    i: &mut Interp,
    site: &LoopSite,
    source: Source<'_>,
    labels: &[&str],
    env: &Env,
    completion: &Value,
    seed: Seed<'_>,
) -> Result<Option<crate::interpreter::Completion>, Abrupt> {
    // Hosts may change tier policy from a callback during this loop. Admission evidence is
    // not authority to compile after an explicit switch to the interpreter-only tier.
    if matches!(i.tier, Tier::Interp) {
        return Ok(None);
    }
    i.interrupt_poll_force()?;
    if let Some(completion) = super::try_function_osr(i, site, env)? {
        return Ok(Some(completion));
    }
    let token = site.token();
    let realm = i.global;
    let context = Context::current(i);
    let kind = source.kind();
    let plan = match i
        .fragment_cache
        .lookup(token, &realm, kind, context, labels)
    {
        super::fragment_cache::Lookup::Unsupported => return Ok(None),
        super::fragment_cache::Lookup::Plan(plan) => {
            #[cfg(test)]
            TEST_FRAGMENT_CACHE_HITS.with(|counter| counter.set(counter.get() + 1));
            plan
        }
        super::fragment_cache::Lookup::Miss => {
            #[cfg(test)]
            TEST_FRAGMENT_COMPILES.with(|counter| counter.set(counter.get() + 1));
            let started = crate::jit::perf_stage_start();
            let private = function_private_bindings(i, site, &source, env);
            let compiled = compile_with_private(source, labels, context, &private)
                .or_else(|| compile_with_private(source, labels, context, &[]));
            crate::jit::perf_bytecode_compile_end(started, compiled.is_some());
            i.interrupt_poll_force()?;
            let Some((chunk, completion_slot, seed_slots, private_slots)) = compiled else {
                i.fragment_cache
                    .unsupported(token, &realm, kind, context, labels);
                return Ok(None);
            };
            let source_bytes = crate::memory::fragment_plan_source_charge(&chunk);
            let plan = Rc::new(Plan {
                chunk,
                source_bytes,
                completion_slot,
                seed_slots,
                private_slots,
                active: std::cell::Cell::new(0),
            });
            i.fragment_cache
                .running(token, &realm, kind, context, labels, &plan);
            plan
        }
    };
    plan.active.set(plan.active.get() + 1);
    let chunk = &plan.chunk;
    let completion_slot = plan.completion_slot;
    let seed_slots = &plan.seed_slots;
    #[cfg(test)]
    TEST_FRAGMENT_ENTRIES.with(|counter| counter.set(counter.get() + 1));
    #[cfg(test)]
    if !plan.private_slots.is_empty() {
        TEST_PRIVATE_FRAGMENT_ENTRIES.with(|counter| counter.set(counter.get() + 1));
    }

    // No make_run_env, ScriptEvaluation, FDI, binding initialization, iterator acquisition or
    // receiver binding occurs here. Rust-owned outer environments remain collector roots.
    let mut current_env = *env;
    let cap_env = *env;
    let (mut slots, mut stack) = i.vm_pool.pop().unwrap_or_default();
    debug_assert!(slots.is_empty() && stack.is_empty());
    slots.resize_with(chunk.n_slots, || std::cell::Cell::new(Value::Undefined));
    slots.write_value(completion_slot as usize, *completion);
    // Proven private homes can live in frame slots while this loop runs. Keep their original
    // records pinned and publish the final values before any parked AST catch/finally resumes.
    let mut private = Vec::with_capacity(plan.private_slots.len());
    for (name, slot) in &plan.private_slots {
        let before = private.len();
        let mut cursor = Some(*env);
        while let Some(environment) = cursor {
            let scope = environment.borrow();
            if let Some(binding) = scope.vars.get(name) {
                slots.write_value(
                    *slot as usize,
                    if binding.initialized() {
                        binding.value()
                    } else {
                        Value::Empty
                    },
                );
                private.push((environment, name.clone(), *slot));
                break;
            }
            cursor = scope.parent;
        }
        assert_eq!(
            private.len(),
            before + 1,
            "private fragment binding must remain present"
        );
    }
    match seed {
        Seed::None => debug_assert!(seed_slots.is_empty()),
        Seed::ForIn(source, keys, cursor) => {
            slots.write_value(seed_slots[0] as usize, *source);
            slots.write_value(seed_slots[1] as usize, keys.clone().into_value());
            slots.write_value(seed_slots[2] as usize, Value::Num(cursor as f64));
        }
        Seed::ForOf(iterator, next) => {
            slots.write_value(seed_slots[0] as usize, *iterator);
            slots.write_value(seed_slots[1] as usize, *next);
        }
    }
    let mut pc = 0;
    let mut handlers = Vec::new();
    let mut disposal_frames = Vec::new();
    let mut class_states = (0..chunk.class_plans.len())
        .map(|_| None)
        .collect::<Vec<_>>();
    let mut references = (0..chunk.n_refs)
        .map(|_| crate::eval::PreparedReferenceSlot::default())
        .collect::<Vec<_>>();
    let mut tiering = crate::tiering::VmTiering::new();
    // The exact projected records stay parked while shared slot Cells are canonical. This
    // also preserves sloppy ordinary/legacy argument maps when the fragment moves a formal.
    let aliases = if private.is_empty() {
        None
    } else {
        let registry = i.borrowed_parameters.get_or_insert_with(Default::default);
        Some(unsafe { registry.enter(&private, &slots) })
    };
    // LoadThis is lexical in every fragment, including a not-yet-initialized derived receiver.
    let run_once = i.fn_frames.last().is_some_and(|frame| {
        let callee = frame.callee();
        let borrowed = callee.borrow();
        matches!(&borrowed.kind, crate::value::ObjectKind::User(user)
            if user.func.run_once && function_owns_loop(&user.func, site))
    });
    let native = matches!(i.tier, Tier::Jit) && !run_once;
    let result = drive_vm(
        i,
        chunk,
        &mut current_env,
        &cap_env,
        &mut references,
        &slots,
        &mut stack,
        &mut pc,
        &(Value::Undefined),
        &mut handlers,
        &mut disposal_frames,
        &mut class_states,
        None,
        false,
        native.then_some(&mut tiering),
    );
    drop(aliases);
    slots.clear();
    stack.clear();
    if i.vm_pool.len() < 64 {
        i.vm_pool.push((slots, stack));
    }
    if matches!(&result, Err(Abrupt::Interrupt(_))) {
        // Cancellation must not initiate an extra metadata walk; no structural failure is cached.
        super::fragment_cache::Cache::abandon(&plan);
    } else {
        i.fragment_cache
            .finish(token, &realm, kind, context, labels, &plan);
    }
    let result = match result {
        Ok(VmStep::FragmentExit(FragmentExitKind::Normal, value)) => Ok(value),
        Ok(VmStep::FragmentExit(FragmentExitKind::Break(name), value)) => Err(Abrupt::Break(
            Some(chunk.names[name as usize].to_string()),
            value,
        )),
        Ok(VmStep::FragmentExit(FragmentExitKind::Continue(name), value)) => Err(Abrupt::Continue(
            Some(chunk.names[name as usize].to_string()),
            value,
        )),
        Ok(VmStep::Return(value) | VmStep::ResumeReturn(value)) => Err(Abrupt::Return(value)),
        Ok(VmStep::BareReturn) => Err(Abrupt::Return(Value::Undefined)),
        Err(error) => Err(error),
        Ok(_) => unreachable!("synchronous loop fragment escaped without a typed completion"),
    };
    Ok(Some(result))
}

#[cfg(test)]
thread_local! {
    pub(crate) static TEST_FRAGMENT_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(crate) static TEST_PRIVATE_FRAGMENT_ENTRIES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(crate) static TEST_FRAGMENT_COMPILES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(crate) static TEST_FRAGMENT_CACHE_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(crate) static TEST_FRAGMENT_PLAN_REUSE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
fn compile(
    source: Source<'_>,
    labels: &[&str],
    context: Context,
) -> Option<(Rc<Chunk>, u16, Vec<u16>)> {
    let (chunk, completion, seeds, _) = compile_with_private(source, labels, context, &[])?;
    Some((chunk, completion, seeds))
}

fn function_owns_loop(function: &Function, site: &LoopSite) -> bool {
    let mut pending = function.body.iter().collect::<Vec<_>>();
    while let Some(statement) = pending.pop() {
        if let Some(body) = statement.loop_body() {
            if std::ptr::eq(&body.site, site) {
                return true;
            }
            pending.push(&body.statement);
            continue;
        }
        match statement {
            Stmt::Block(body) => pending.extend(body),
            Stmt::If { cons, alt, .. } => {
                pending.push(cons);
                if let Some(alt) = alt {
                    pending.push(alt);
                }
            }
            Stmt::Try {
                block,
                handler,
                finalizer,
            } => {
                pending.extend(block);
                if let Some((_, body)) = handler {
                    pending.extend(body);
                }
                if let Some(body) = finalizer {
                    pending.extend(body);
                }
            }
            Stmt::Switch { cases, .. } => {
                for case in cases {
                    pending.extend(&case.body);
                }
            }
            Stmt::Labeled { body, .. }
            | Stmt::With { body, .. }
            | Stmt::ExportDecl(body)
            | Stmt::ExportDefault(body) => pending.push(body),
            _ => {}
        }
    }
    false
}

fn function_private_bindings(
    i: &Interp,
    site: &LoopSite,
    source: &Source<'_>,
    env: &Env,
) -> Vec<(Rc<str>, bool)> {
    let Some(frame) = i.fn_frames.last() else {
        return Vec::new();
    };
    let callee = frame.callee();
    let (function, closure) = match &callee.borrow().kind {
        crate::value::ObjectKind::User(user) => (user.func.clone(), user.env),
        _ => return Vec::new(),
    };
    if env.borrow().under_with() || !function_owns_loop(&function, site) {
        return Vec::new();
    }
    // Reuse the owning function's completed syntax analysis, even when this Realm has
    // no fragment for the loop yet. The live bindings below still belong to this call
    // (ECMA-262 ResolveBinding and FunctionDeclarationInstantiation).
    let fresh_scan;
    let (captured, runtime_lexicals) = match function.cached_capture_scan() {
        Some(scan) if scan.direct_eval || scan.with => return Vec::new(),
        Some(scan) => {
            #[cfg(test)]
            TEST_FRAGMENT_PLAN_REUSE.with(|count| count.set(count.get() + 1));
            (&scan.captured, &scan.runtime)
        }
        None => {
            fresh_scan = CaptureScan::run(&function, false);
            let Some((captured, _, _, runtime_lexicals, false)) = &fresh_scan else {
                return Vec::new();
            };
            (captured, runtime_lexicals)
        }
    };
    let root = crate::interpreter::nearest_var_env(env);
    if Env::ptr_eq(&root, &closure)
        || Env::ptr_eq(&root, &i.global_env)
        || root.borrow().parent.is_none()
    {
        return Vec::new();
    }
    let mut names = root
        .borrow()
        .vars
        .iter()
        .filter(|(name, binding)| {
            let name = name.text();
            !name.starts_with('%')
                && name != "this"
                && name != "arguments"
                && !binding.is_import()
                && !binding.deletable()
                && !captured.contains(&*name)
                && !runtime_lexicals.contains(&*name)
        })
        .map(|(name, binding)| (Rc::<str>::from(&*name.text()), !binding.mutable()))
        .take(64)
        .collect::<Vec<_>>();
    if let Source::For(
        Some(ForInit::VarDecl {
            kind: DeclKind::Let | DeclKind::Const,
            decls,
        }),
        ..,
    ) = source
    {
        let mut head = crate::fasthash::FastSet::default();
        for (pattern, _) in decls {
            pat_idents(pattern, &mut head);
        }
        for name in head {
            if captured.contains(&name) || runtime_lexicals.contains(&name) {
                continue;
            }
            let mut cursor = Some(*env);
            while let Some(environment) = cursor {
                let scope = environment.borrow();
                if let Some(binding) = scope.vars.get(name.as_str()) {
                    names.retain(|(old, _)| old.as_ref() != name);
                    names.push((Rc::from(name.as_str()), !binding.mutable()));
                    break;
                }
                cursor = scope.parent;
            }
        }
    }
    // A surrounding block/catch can shadow a function home. Both the value and its immutable
    // binding rules belong to that exact nearest record, rather than the root's same name.
    for (name, is_const) in &mut names {
        let mut cursor = Some(*env);
        while let Some(environment) = cursor {
            let scope = environment.borrow();
            if let Some(binding) = scope.vars.get(name) {
                *is_const = !binding.mutable();
                break;
            }
            cursor = scope.parent;
        }
    }
    names
}

#[test]
fn fragment_capture_plan_agrees_with_the_strict_scan() {
    let examples = [
        (r#"function run(seed, readSeed = () => seed) {
            let live = readSeed(), separate = seed;
            class Reader { value() { return live; } }
            for (let index = 0; index < 10; index++) {
                live += index;
                const iteration = () => index;
                separate += iteration();
            }
            return new Reader().value() + separate;
        }"#, false, false),
        ("function run() { let live = 1; return () => eval('live'); }", true, false),
        ("function run(scope) { let live = 1; return function () { with (scope) { return live; } }; }", false, true),
    ];
    for (source, direct_eval, with) in examples {
        let body = crate::parse_host_script(source, false)
            .unwrap_or_else(|error| panic!("fixture parse failed: {}", error.message));
        let Stmt::FuncDecl(function) = &body[0] else {
            panic!("fixture declares a function");
        };
        // An uninitialized plan takes the original strict-scan route and that
        // scan does not populate the plan.
        assert!(function.cached_capture_scan().is_none());
        let strict = CaptureScan::run(function, false);
        assert!(function.cached_capture_scan().is_none());
        assert_eq!(strict.is_none(), direct_eval || with);

        let plan = function.scope_plan(false);
        let cached = function.cached_capture_scan();
        if !super::scope_plan::scope_plans_enabled() {
            assert!(cached.is_none());
            continue;
        }
        let cached = cached.expect("syntax-only plan");
        assert!(std::ptr::eq(cached, plan.scan.as_deref().unwrap()));
        assert_eq!((cached.direct_eval, cached.with), (direct_eval, with));
        if let Some((captured, _, _, runtime, false)) = strict {
            assert!(captured.contains("live"));
            assert_eq!(cached.captured, captured);
            assert_eq!(cached.runtime, runtime);
        }
    }
}

fn compile_with_private(
    source: Source<'_>,
    labels: &[&str],
    context: Context,
    private: &[(Rc<str>, bool)],
) -> Option<(Rc<Chunk>, u16, Vec<u16>, Vec<(Rc<str>, u16)>)> {
    let (kind, source) = source.owned();
    let mut c = Compiler {
        // Fragments borrow a tree-walker frame and never know its function. Self-hosted
        // built-ins compile on their first call, so they reach the tree-walker only in the
        // interpreter-only tier, which compiles no fragments; their intrinsics' native forms
        // would in any case have the same semantics.
        self_hosted: false,
        lean_new_target: false,
        rest_slot: None,
        arguments_length_only: false,
        strict: context.strict,
        fragment_entry: true,
        borrowed_parameter_aliases: !context.strict && !private.is_empty(),
        fragment_root: Some(kind),
        lexical_this: true,
        fragment_async_generator: context.async_generator,
        fragment_tail_calls: context.tail_calls,
        direct_eval: true,
        reuse_activation: true,
        pending_labels: labels.iter().map(|label| (*label).to_owned()).collect(),
        ..Compiler::default()
    };
    c.push_compile_scope();
    let mut private_slots = Vec::with_capacity(private.len());
    for (name, is_const) in private {
        let slot = c.fresh_slot(name);
        c.scope_bind(name, slot, *is_const);
        // Admission can occur before a later body-level lexical declaration initializes its
        // cell. Preserve Reference-before-key ordering in the compiler's local element fusions.
        c.tdz_slots.insert(slot);
        private_slots.push((name.clone(), slot));
    }
    // A non-source control context anchors external cleanup at handler depth zero. It cannot
    // capture unlabelled break/continue, and is never a runtime destination itself.
    c.loops.push(LoopCtx {
        is_label_block: true,
        ..LoopCtx::default()
    });
    let completion = c.fresh_slot("%fragment-completion%");
    // A private projection proves this exact loop belongs to the active FunctionBody.
    // Its ordinary/break/continue statement value is discarded by FunctionBody Evaluation;
    // explicit return/throw operands and finally completion routing remain independent.
    // Script/eval loops retain UpdateEmpty, including empty-value declarations and labels.
    let discard_completion = !private.is_empty();
    if !discard_completion {
        c.script_completion = Some(completion);
    }
    c.stmt(&source).ok()?;
    if c.borrowed_parameter_aliases
        && (c.eval_exprs.iter().any(|plan| {
            plan.locals
                .iter()
                .any(|local| private_slots.iter().any(|(_, slot)| *slot == local.slot))
        }) || c.assignment_targets.iter().any(|plan| {
            plan.locals
                .iter()
                .any(|local| private_slots.iter().any(|(_, slot)| *slot == local.slot))
        }))
    {
        // Retained evaluator projections copy bindings rather than sharing these slot Cells.
        // Keep the original Environment Records canonical for those uncommon operations.
        return None;
    }
    c.emit(if discard_completion {
        Op::Undef
    } else {
        Op::LoadLocal(completion)
    });
    c.emit(Op::FragmentExit(FragmentExitKind::Normal));
    for (jump, kind) in std::mem::take(&mut c.fragment_exits) {
        c.patch(jump);
        c.emit(if discard_completion {
            Op::Undef
        } else {
            Op::LoadLocal(completion)
        });
        c.emit(Op::FragmentExit(kind));
    }
    // Actual own suspension cannot cross a parked Rust AST activation. Nested functions are
    // opaque MakeClosure constants, so async/generator declarations do not disqualify a loop.
    if c.ops.iter().any(|op| {
        matches!(
            op,
            Op::Await
                | Op::Yield
                | Op::YieldStar
                | Op::GetAsyncIter
                | Op::AsyncIterStepL(..)
                | Op::AsyncIterCloseL(..)
                | Op::AddDisposable(true)
        )
    }) {
        return None;
    }
    let seeds = std::mem::take(&mut c.fragment_seed_slots);
    Some((
        finish_chunk(c, None, true, false, None)?,
        completion,
        seeds,
        private_slots,
    ))
}

impl Compiler {
    /// A `for (using …; …)` loop whose head bindings live in a record of the loop's own: a
    /// fragment's (the tree-walker made the record) or one whose binding a closure captures.
    pub(super) fn record_using_for(
        &mut self,
        labels: Vec<String>,
        kind: DeclKind,
        decls: &[(Pattern, Option<Expr>)],
        test: Option<&Expr>,
        update: Option<&Expr>,
        body: &Stmt,
    ) -> CResult {
        let mut bindings = Vec::new();
        for (pattern, _) in decls {
            let Pattern::Ident(name) = pattern else {
                return Err(Bail);
            };
            bindings.push((name.clone(), true));
        }
        let scope = self.push_runtime_lexical_scope(bindings);
        self.environment_scope(
            |compiler| {
                compiler.disposal_scope(|compiler| {
                    for (pattern, initializer) in decls {
                        let Pattern::Ident(name) = pattern else {
                            unreachable!()
                        };
                        compiler.named_expr(initializer.as_ref().ok_or(Bail)?, name)?;
                        compiler.emit(Op::AddDisposable(matches!(kind, DeclKind::AwaitUsing)));
                        let name = compiler.name_idx(name);
                        compiler.emit(Op::InitLex(name));
                    }
                    compiler.without_tail(|compiler| {
                        compiler.for_loop_core(labels, None, test, update, body, None)
                    })
                })
            },
            scope,
        )
    }

    pub(super) fn fragment_external_exit(&mut self, name: &str, is_continue: bool) -> CResult {
        if !self.fragment_entry {
            return Err(Bail);
        }
        let name = self.name_idx(name);
        // Local finally/disposal/iterator cleanup uses the same real-PC landing pads as any
        // ordinary jump. Only the final terminal returns a labelled Completion to the AST.
        let jump = self.emit_exit_jump(0, is_continue)?;
        self.fragment_exits.push((
            jump,
            if is_continue {
                FragmentExitKind::Continue(name)
            } else {
                FragmentExitKind::Break(name)
            },
        ));
        Ok(())
    }

    pub(super) fn fragment_for_remainder(
        &mut self,
        init: Option<&ForInit>,
        test: Option<&Expr>,
        update: Option<&Expr>,
        body: &Stmt,
    ) -> CResult {
        let labels = std::mem::take(&mut self.pending_labels);
        let per_iteration = if let Some(ForInit::VarDecl {
            kind: DeclKind::Let,
            decls,
        }) = init
        {
            let mut names = crate::fasthash::FastSet::default();
            for (pattern, _) in decls {
                pat_idents(pattern, &mut names);
            }
            let mut names: Vec<_> = names.into_iter().collect();
            names.sort();
            names.retain(|name| !matches!(self.home(name), Some(Home::Slot(..))));
            if names.is_empty() {
                return self.fragment_for_slot_remainder(labels, test, update, body, None);
            }
            // The AST already owns this exact per-iteration Environment Record. Register its
            // binding schema without PushLex or the initial CreatePerIterationEnvironment.
            let index = self.lexical_scopes.len() as u32;
            for name in &names {
                self.lexical_env_bind(name, false);
            }
            self.lexical_scopes.push(
                names
                    .into_iter()
                    .map(|name| LexicalBinding {
                        name: crate::atom::atomize(&name),
                        is_const: false,
                    })
                    .collect(),
            );
            Some(index)
        } else {
            None
        };
        self.fragment_for_slot_remainder(labels, test, update, body, per_iteration)
    }

    fn fragment_for_slot_remainder(
        &mut self,
        labels: Vec<String>,
        test: Option<&Expr>,
        update: Option<&Expr>,
        body: &Stmt,
        per_iteration: Option<u32>,
    ) -> CResult {
        let start = self.ops.len();
        let exit = if let Some(test) = test {
            self.expr(test)?;
            Some(self.emit(Op::JumpIfFalse(0)))
        } else {
            None
        };
        self.loops.push(LoopCtx {
            labels,
            entry_try_depth: self.try_depth,
            ..LoopCtx::default()
        });
        self.stmt(body)?;
        let context = self.loops.pop().expect("fragment for context");
        for jump in context.continues {
            self.patch(jump);
        }
        if let Some(scope) = per_iteration {
            self.emit(Op::CloneLex(scope));
        }
        if let Some(update) = update {
            self.expr_stmt(update)?;
        }
        self.emit(Op::Jump(start as u32));
        if let Some(exit) = exit {
            self.patch(exit);
        }
        for jump in context.breaks {
            self.patch(jump);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value::ValueView;

    #[test]
    fn fragment_implicit_async_generator_await_is_an_own_suspension() {
        for (body, eligible) in [
            ("return 17", false),
            ("return", true),
            ("async function nested(){await 1} break", true),
            ("yield 17", false),
            ("await 17", false),
        ] {
            let source = format!("async function* f(){{while(true){{{body};}}}}");
            let ast = crate::parser::parse_script(&source, false)
                .ok()
                .expect("generator parses");
            let Stmt::FuncDecl(function) = &ast[0] else {
                panic!("function")
            };
            let Stmt::While { test, body, .. } = &function.body[0] else {
                panic!("loop")
            };
            let compiled = compile(
                Source::While(test, body),
                &[],
                Context {
                    strict: true,
                    async_generator: true,
                    tail_calls: false,
                },
            );
            assert_eq!(compiled.is_some(), eligible, "{source}");
            if let Some((chunk, _, _)) = compiled {
                assert!(!chunk.resumable);
                for (pc, op) in chunk.ops.iter().enumerate() {
                    if matches!(op, Op::FragmentExit(_)) {
                        assert_eq!(chunk.jit_stack_effect(pc), None);
                        assert_eq!(chunk.jit_borrowed_stack_effect(pc), Some((1, 0)));
                    }
                }
            }
        }
    }

    #[test]
    fn fragment_precompile_cancellation_keeps_parked_state_uncommitted() {
        let mut engine = crate::Engine::new();
        engine.set_tier(Tier::Bytecode);
        let env = engine.interp.global_env;
        let source = crate::parser::parse_script("while(true){throw 17}", false)
            .ok()
            .expect("loop parses");
        let Stmt::While { test, body } = &source[0] else {
            panic!("loop")
        };
        let site = &body.site;
        TEST_FRAGMENT_ENTRIES.with(|counter| counter.set(0));
        engine
            .interp
            .runtime_interrupt
            .set_deadline(Some(std::time::Instant::now()));
        assert!(matches!(
            enter(
                &mut engine.interp,
                site,
                Source::While(test, body),
                &[],
                &env,
                &Value::Num(23.0),
                Seed::None
            ),
            Err(Abrupt::Interrupt(_))
        ));
        assert_eq!(TEST_FRAGMENT_ENTRIES.with(|counter| counter.get()), 0);
        engine.interp.runtime_interrupt.set_deadline(None);
        assert!(matches!(
            enter(
                &mut engine.interp,
                site,
                Source::While(test, body),
                &[],
                &env,
                &Value::Num(23.0),
                Seed::None
            ),
            Ok(Some(Err(Abrupt::Throw(value)))) if matches!(value.view(), ValueView::Num(17.0))
        ));
        assert_eq!(TEST_FRAGMENT_ENTRIES.with(|counter| counter.get()), 1);
    }
}
