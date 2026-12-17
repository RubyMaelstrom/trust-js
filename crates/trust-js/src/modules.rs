//! ES module loading, linking, and evaluation.
//!
//! TRust JS links modules in two passes, mirroring the spec's `Link` (Instantiate) and `Evaluate`
//! phases:
//!
//!   * **Instantiate** parses every reachable module, builds its export tables, creates its scope
//!     and (frozen) namespace object, hoists its top-level bindings, and wires each import to a
//!     *live* binding cell in the exporting module's scope. No user code runs.
//!   * **Evaluate** runs module bodies depth-first (dependencies before dependents, each once),
//!     so a live import observes the exporter's latest value even across circular dependencies.
//!
//! Specifier resolution + source fetching is delegated to a host loader (`Interp::module_loader`)
//! so the engine stays filesystem-agnostic.

use crate::ast::*;
use crate::builtins::make_bound_len;
use crate::interpreter::{new_scope, Abrupt, Binding, Env, Interp};
use crate::value::ValueView;
use crate::value::{Object, Property, Value};
use std::collections::HashMap;
use std::rc::Rc;

/// Source and provenance from one successful host module load.
#[derive(Clone)]
pub struct FetchedModule {
    /// The resolved request key, used for module identity.
    pub request_url: String,
    /// The decoded source (or the contents of an import with a type attribute).
    pub source: String,
    /// The effective source and referrer URL, when different from the request key.
    pub response_url: Option<String>,
}

impl From<(String, String)> for FetchedModule {
    fn from((request_url, source): (String, String)) -> Self {
        Self {
            request_url,
            source,
            response_url: None,
        }
    }
}

pub(crate) type ModuleLoader = dyn Fn(&str, &str, Option<&str>) -> Option<FetchedModule>;

#[cfg(feature = "embed")]
pub(crate) struct SyntheticFactories(
    pub std::collections::HashMap<&'static str, crate::embed::NativeFn>,
);

/// Native metadata captured when creating a Script or Module Record.
/// Only thread-safe native data can be retained here. No JavaScript handles.
#[cfg(feature = "embed")]
pub type ScriptMetadata = std::sync::Arc<dyn std::any::Any + Send + Sync>;

#[cfg(feature = "embed")]
pub(crate) struct ScriptMetadataHook(
    pub fn(&crate::host::OpState, u64, Option<&str>) -> Option<ScriptMetadata>,
);

/// The host-defined origin and request of one import() call.
pub struct DynamicImport<'a> {
    /// The identity to complete with Engine::finish_dynamic_fetched_module.
    pub id: u64,
    /// Host settings associated with the referencing Script or Module.
    pub context: u64,
    /// The requested module specifier.
    pub specifier: &'a str,
    /// The public base URL of the referring script.
    pub referrer: &'a str,
    /// The requested type attribute, if present.
    pub module_type: Option<&'a str>,
    /// The native metadata captured for that script, if present.
    #[cfg(feature = "embed")]
    pub metadata: Option<&'a ScriptMetadata>,
}

/// How the host handles a dynamic import request.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ImportAction {
    /// Complete the request from a fetch task.
    Pending,
    /// Use the installed synchronous loader instead.
    Fallback,
    /// Resolution or attribute validation failed before a fetch was possible.
    #[cfg(feature = "embed")]
    Reject,
}
pub(crate) type DynamicModuleLoader =
    dyn Fn(&mut crate::host::OpState, DynamicImport<'_>) -> ImportAction;

/// A host's synchronous, resolution-only operation bound to one module script.
/// It may retain native state such as a shared import map, never JavaScript values.
#[cfg(feature = "embed")]
pub type ImportMetaResolve = Box<dyn Fn(&str) -> Option<String>>;

#[cfg(feature = "embed")]
pub(crate) struct ImportMetaHook(pub fn(&mut crate::host::OpState, u64, &str) -> ImportMetaResolve);

// One Engine can host more than one HTML environment settings object. The
// embedder's opaque host-job context is therefore part of the module-map key,
// while loaders only see the public referrer. Context zero keeps the historical spelling so standalone
// and command-line embedders pay no allocation or compatibility cost.
const MODULE_CONTEXT_SEPARATOR: char = '\0';

pub(crate) fn module_map_key(context: u64, url: &str) -> String {
    if context == 0 || url.starts_with(MODULE_CONTEXT_SEPARATOR) {
        return url.to_string();
    }
    format!("{MODULE_CONTEXT_SEPARATOR}{context}{MODULE_CONTEXT_SEPARATOR}{url}")
}

pub(crate) fn module_map_context(key: &str) -> u64 {
    let Some(encoded) = key.strip_prefix(MODULE_CONTEXT_SEPARATOR) else {
        return 0;
    };
    encoded
        .split_once(MODULE_CONTEXT_SEPARATOR)
        .and_then(|(context, _)| context.split('@').next()?.parse().ok())
        .unwrap_or(0)
}

/// Qualify delegated graphs by originating interpreter as well as its host context. Own
/// context-zero/ordinary graphs retain the historical spelling; no internal prefix is public.
pub(crate) fn authority_module_key(
    target: crate::agent_access::RealmId,
    authority: crate::agent_control::LoadAuthority,
    url: &str,
) -> String {
    let url = module_map_url(url);
    if authority.owner == target {
        return module_map_key(authority.context, url);
    }
    format!(
        "{MODULE_CONTEXT_SEPARATOR}{}@{}{MODULE_CONTEXT_SEPARATOR}{url}",
        authority.context,
        authority.owner.number()
    )
}
pub(crate) fn module_key_has_authority(
    key: &str,
    target: crate::agent_access::RealmId,
    authority: crate::agent_control::LoadAuthority,
) -> bool {
    if module_map_context(key) != authority.context {
        return false;
    }
    let owner = key
        .strip_prefix(MODULE_CONTEXT_SEPARATOR)
        .and_then(|encoded| encoded.split_once(MODULE_CONTEXT_SEPARATOR))
        .and_then(|(header, _)| header.split_once('@'))
        .and_then(|(_, owner)| owner.parse::<u64>().ok())
        .unwrap_or(target.number());
    owner == authority.owner.number()
}

/// The URL a module's `import.meta.url` reports and its `import()` calls resolve against: its
/// public module-map URL, with a filesystem path as a `file:` URL.
fn module_meta_url(key: &str) -> String {
    let key = module_map_url(key);
    if key.starts_with('/') {
        format!("file://{key}")
    } else {
        key.to_string()
    }
}

pub(crate) fn module_map_url(key: &str) -> &str {
    let url = key
        .strip_prefix(MODULE_CONTEXT_SEPARATOR)
        .and_then(|encoded| encoded.split_once(MODULE_CONTEXT_SEPARATOR))
        .map_or(key, |(_, url)| url);
    url.split_once(MODULE_CONTEXT_SEPARATOR)
        .map_or(url, |(url, _)| url)
}

/// HTML #module-map uses the request URL *and* type. A fragment is
/// part of the URL. A NUL is never present in a serialized URL or
/// filesystem path. Append it after the context-qualified URL so
/// delegated loads retain their complete authority prefix.
fn typed_module_key(mut canon: String, attr_type: Option<&str>) -> String {
    if let Some(kind) = attr_type {
        canon.push(MODULE_CONTEXT_SEPARATOR);
        canon.push_str(kind);
    }
    canon
}

/// How a module-namespace property reads its current value.
#[derive(Clone)]
pub enum NsBinding {
    /// A live binding: read `local` from the exporting module's scope each time.
    Live(Env, String),
    /// A stable value (a star-as namespace re-export).
    Static(Value),
}

/// A parsed + linked module: its body, scope, namespace object, resolved export tables, and
/// evaluation status. Keyed by canonical specifier in `Interp::module_recs`.
pub(crate) struct ModuleRec {
    body: Rc<Vec<Stmt>>,
    /// The module's source record, for its top-level frame in stack traces.
    source: Rc<crate::stack_trace::ScriptSource>,
    origin: crate::agent_control::RuntimeOrigin,
    env: Env,
    pub ns: Value,
    meta: Value,
    /// Dependency keys in source order (drives depth-first evaluation).
    dep_keys: Vec<String>,
    /// Module request key → resolved canonical key, for this module's own imports and exports.
    resolved: HashMap<String, String>,
    /// `export name → local name` for names declared/defined in this module.
    local_exports: HashMap<String, String>,
    /// Local names that are themselves imports, so a re-export resolves through to the origin
    /// binding (spec: `import * as x; export {x}` resolves to the imported module's namespace).
    imports: HashMap<String, ImportOrigin>,
    /// `export name → (dependency key, imported name)` for `export { x } from 'dep'`.
    indirect: HashMap<String, (String, String)>,
    /// `export name → dependency key` for `export * as name from 'dep'`.
    star_as: HashMap<String, String>,
    /// Dependency keys of `export * from 'dep'` clauses.
    stars: Vec<String>,
    linked: bool,
    evaluated: bool,
    evaluating: bool,
    eval_error: Option<Value>,
    /// Dependency keys imported *only* via `import defer` — skipped during this module's
    /// evaluation phase (they evaluate on first namespace access instead).
    deferred_deps: Vec<String>,
    /// For a dynamically-imported module evaluating in a coroutine (top-level await): the promise
    /// that settles when the body finishes.
    top_promise: Option<Value>,
    /// This batch has visited the module (spec [[Status]] >= evaluating).
    started: bool,
    /// Count of not-yet-finished async-evaluating dependencies ([[PendingAsyncDependencies]]).
    pending_async: usize,
    /// Position in the async execution queue ([[AsyncEvaluationOrder]]).
    async_order: Option<u64>,
    /// Importers waiting on this module ([[AsyncParentModules]]).
    async_parents: Vec<String>,
    /// Tarjan bookkeeping for the evaluation DFS ([[DFSIndex]] / [[DFSAncestorIndex]]).
    dfs_index: Option<usize>,
    dfs_anc: usize,
    on_stack: bool,
    /// The root of this module's strongly-connected component ([[CycleRoot]]).
    cycle_root: Option<String>,
}

/// The parse result of an HTML modulepreload, before LoadRequestedModules runs.
#[cfg_attr(not(feature = "embed"), allow(dead_code))]
pub(crate) enum PreparedModule {
    Source(Rc<Vec<Stmt>>, Rc<crate::stack_trace::ScriptSource>),
    Error {
        text: String,
        response_url: String,
        error: Value,
    },
}

impl PreparedModule {
    fn text(&self) -> &str {
        match self {
            Self::Source(_, source) => source.text(),
            Self::Error { text, .. } => text,
        }
    }

    fn matches(&self, text: &str, response_url: Option<&str>) -> bool {
        self.text() == text
            && response_url.is_none_or(|url| match self {
                Self::Source(_, source) => {
                    source.referrer().is_some_and(|base| base.as_ref() == url)
                }
                Self::Error { response_url, .. } => response_url == url,
            })
    }

    pub(crate) fn scan_retained_memory(&self, visitor: &mut crate::memory::Visitor) -> usize {
        match self {
            Self::Source(body, source) => {
                visitor.stmt_body(body);
                visitor.script_source(source);
                0
            }
            Self::Error {
                text,
                response_url,
                error,
            } => {
                visitor.value(error);
                text.capacity() + response_url.capacity()
            }
        }
    }
}

impl crate::gc_trace::GcTrace for PreparedModule {
    fn trace_gc(&self, sink: &mut dyn crate::gc_trace::GcSink) {
        if let Self::Error { error, .. } = self {
            error.trace_gc(sink);
        }
    }
}

/// Heap-owned execution context for the AsyncBlock started by Source Text Module
/// ExecuteModule. The bytecode continuation owns every suspended stack/handler/resource frame;
/// this thin wrapper performs the module-record completion algorithms when that context ends.
pub(crate) struct ModuleCoro {
    body: crate::bytecode::VmCoro,
    key: String,
}

impl ModuleCoro {
    fn new(body: crate::bytecode::VmCoro, key: String) -> ModuleCoro {
        ModuleCoro { body, key }
    }

    pub(crate) fn resume(
        &mut self,
        i: &mut Interp,
        signal: crate::coroutine::Resume,
    ) -> crate::coroutine::Suspend {
        let result = self.body.resume(i, signal);
        match &result {
            crate::coroutine::Suspend::Done(_) => i.finish_dynamic_module(&self.key, None),
            crate::coroutine::Suspend::Throw(error) => {
                i.finish_dynamic_module(&self.key, Some(*error))
            }
            crate::coroutine::Suspend::Await(_) | crate::coroutine::Suspend::Yield(_) => {}
        }
        result
    }

    pub(crate) fn done(&self) -> bool {
        self.body.done
    }

    pub(crate) fn started(&self) -> bool {
        self.body.started
    }

    pub(crate) fn terminate(&mut self, i: &mut Interp) {
        let _ = self.body.resume(i, crate::coroutine::Resume::Terminate);
    }

    pub(crate) fn scan_retained_memory(&self, visitor: &mut crate::memory::Visitor) -> usize {
        std::mem::size_of::<ModuleCoro>()
            .saturating_add(self.key.capacity())
            .saturating_add(self.body.scan_retained_memory(visitor))
    }
}

/// The origin of a local name that is an import binding (so re-exports resolve to the source).
enum ImportOrigin {
    /// `import * as x from 'dep'` — resolves to `dep`'s namespace object.
    Namespace(String),
    /// `import defer * as x from 'dep'` — resolves to `dep`'s DEFERRED namespace object.
    DeferNamespace(String),
    /// `import { y as x } from 'dep'` / `import x from 'dep'` — resolves to `dep`'s export `y`.
    Named(String, String),
}

/// Promise capability and request metadata retained while an asynchronous host module fetch is in
/// flight. This is the engine-side payload passed conceptually from HostLoadImportedModule to
/// FinishLoadingImportedModule (ECMA-262 §16.2.1.10–11).
pub(crate) struct PendingDynamicImport {
    promise: Value,
    specifier: String,
    attr_type: Option<String>,
    defer: bool,
    pub(crate) authority: crate::agent_control::LoadAuthority,
    pub(crate) authority_route: Rc<crate::agent_control::Route>,
    pub(crate) origin: crate::agent_control::RuntimeOrigin,
}

impl ModuleRec {
    /// Scan allocations owned below one module-record table entry. The surrounding HashMap entry
    /// is accounted by Interp; shared AST, Values, and scope nodes retain canonical attribution.
    pub(crate) fn scan_retained_memory(&self, visitor: &mut crate::memory::Visitor) -> usize {
        fn strings(values: &Vec<String>) -> usize {
            values
                .capacity()
                .saturating_mul(std::mem::size_of::<String>())
                .saturating_add(
                    values
                        .iter()
                        .map(String::capacity)
                        .fold(0usize, usize::saturating_add),
                )
        }
        fn string_map<V>(values: &HashMap<String, V>) -> usize {
            values
                .len()
                .saturating_mul(std::mem::size_of::<(String, V)>())
                .saturating_add(
                    values
                        .keys()
                        .map(String::capacity)
                        .fold(0usize, usize::saturating_add),
                )
        }

        visitor.stmt_body(&self.body);
        visitor.value(&self.ns);
        visitor.value(&self.meta);
        if let Some(error) = &self.eval_error {
            visitor.value(error);
        }
        if let Some(promise) = &self.top_promise {
            visitor.value(promise);
        }
        let mut bytes = strings(&self.dep_keys)
            .saturating_add(strings(&self.stars))
            .saturating_add(strings(&self.deferred_deps))
            .saturating_add(strings(&self.async_parents))
            .saturating_add(string_map(&self.resolved))
            .saturating_add(string_map(&self.local_exports))
            .saturating_add(string_map(&self.imports))
            .saturating_add(string_map(&self.indirect))
            .saturating_add(string_map(&self.star_as));
        for value in self.resolved.values().chain(self.local_exports.values()) {
            bytes = bytes.saturating_add(value.capacity());
        }
        for origin in self.imports.values() {
            bytes = bytes.saturating_add(match origin {
                ImportOrigin::Namespace(module) | ImportOrigin::DeferNamespace(module) => {
                    module.capacity()
                }
                ImportOrigin::Named(module, name) => {
                    module.capacity().saturating_add(name.capacity())
                }
            });
        }
        for (module, name) in self.indirect.values() {
            bytes = bytes
                .saturating_add(module.capacity())
                .saturating_add(name.capacity());
        }
        for module in self.star_as.values() {
            bytes = bytes.saturating_add(module.capacity());
        }
        if let Some(root) = &self.cycle_root {
            bytes = bytes.saturating_add(root.capacity());
        }
        bytes
    }
}

impl NsBinding {
    pub(crate) fn scan_retained_memory(&self, visitor: &mut crate::memory::Visitor) -> usize {
        match self {
            NsBinding::Live(_, local) => local.capacity(),
            NsBinding::Static(value) => {
                visitor.value(value);
                0
            }
        }
    }
}

impl PendingDynamicImport {
    pub(crate) fn scan_retained_memory(&self, visitor: &mut crate::memory::Visitor) -> usize {
        visitor.value(&self.promise);
        self.specifier
            .capacity()
            .saturating_add(self.attr_type.as_ref().map_or(0, String::capacity))
    }
}

/// The result of resolving an export name (spec ResolveExport).
enum Resolution {
    /// A concrete binding: `local` in the given module scope.
    Local(Env, String),
    /// A re-exported `import defer * as ns` binding: the dep's DEFERRED namespace.
    DeferNs(String),
    /// A namespace object (a star-as re-export target).
    Ns(Value),
    /// Two star re-exports provide the name with different bindings.
    Ambiguous,
    /// The name is not exported.
    NotFound,
}

impl Interp {
    /// A new module evaluation promise: a [[TopLevelCapability]], or the promise this engine keeps
    /// for every module of an evaluating graph. Its rejection reaches authors only through the
    /// import() promise chained to it or the host's module script error report (HTML "run a
    /// module script" reacts to its rejection), so it is marked handled: HostPromiseRejectionTracker
    /// must not report the internal promise as an unhandled rejection.
    fn new_evaluation_promise(&mut self) -> Value {
        let promise = self.new_promise();
        if let ValueView::Obj(object) = &(promise).view() {
            if let Some(state) = self
                .promises
                .get_mut(&self.gc_heap, &(crate::value::Gc::as_ptr(object) as usize))
            {
                state.handled = true;
            }
        }
        promise
    }

    /// The evaluation promise for `key`, redirected to its cycle root once evaluation has begun.
    /// Browser embedders use this to delay a module script's completion steps through top-level
    /// await instead of treating the initial suspension as successful evaluation.
    pub(crate) fn module_evaluation_promise(&self, key: &str) -> Option<Value> {
        let key = authority_module_key(self.realm_id, self.load_authority(), key);
        let record = self.module_recs.get(&key)?;
        let evaluation_key = if (record.started || record.evaluated || record.evaluating)
            && record.cycle_root.is_some()
        {
            record.cycle_root.as_deref().unwrap_or(&key)
        } else {
            &key
        };
        self.module_recs.get(evaluation_key)?.top_promise
    }

    /// Enter through the module's load authority. Scoped and string-valued
    /// entry points share the same linking, evaluation and promise selection.
    pub(crate) fn module_entry(
        &mut self,
        src: &str,
        key: &str,
        response_url: Option<&str>,
    ) -> (Result<Value, Abrupt>, Option<Value>) {
        let authority = self.default_load_authority();
        self.with_author_entry(|interp| {
            let origin = interp.new_referrer_record(
                None,
                Some(std::rc::Rc::from(interp.import_base.as_str())),
                authority,
                crate::agent_control::ReferrerKind::Realm,
            );
            interp.with_runtime_origin(Some(origin), |interp| {
                let result = interp.load_module(key, src, response_url);
                (result, interp.module_evaluation_promise(key))
            })
        })
    }

    /// Load, link, and evaluate the module identified by canonical `key` (with initial `src`),
    /// returning its namespace object.
    pub(crate) fn load_module(
        &mut self,
        key: &str,
        src: &str,
        response_url: Option<&str>,
    ) -> Result<Value, Abrupt> {
        if !self.authority_is_live(self.load_authority()) {
            return Err(self.throw("TypeError", "module load authority has retired"));
        }
        let key = authority_module_key(self.realm_id, self.load_authority(), key);
        // Phase 1: parse the whole graph (so every module's export tables exist before any linking).
        self.load_requested_modules(
            &key,
            Some(ModuleSource::Source {
                text: src.to_string(),
                response_url: response_url.map(str::to_owned),
            }),
        )?;
        // Phase 2: link (hoist bindings, wire live imports, build namespaces) depth-first.
        self.link_module(&key)?;
        // Phase 3: evaluate module bodies depth-first. A graph containing top-level await
        // evaluates through the async machinery (awaits interleave with the job queue, an async
        // module doesn't block siblings, ancestors run in [[AsyncEvaluationOrder]]); a fully
        // synchronous graph runs directly.
        self.start_evaluation_batch(&key);
        let top = self.module_recs[&key].top_promise.unwrap();
        if let ValueView::Obj(o) = &(top).view() {
            if let Some(ps) = self.promises.get(&(crate::value::Gc::as_ptr(o) as usize)) {
                if ps.status == 2 {
                    let reason = ps.value;
                    return Err(Abrupt::Throw(reason));
                }
            }
        }
        Ok(self.module_recs[&key].ns)
    }

    fn start_evaluation_batch(&mut self, key: &str) {
        // Pre-create every graph member's evaluation promise, so a dynamic import of a
        // not-yet-executed batch member waits for the batch instead of executing it early.
        let mut graph = Vec::new();
        self.collect_eager_graph(key, &mut graph);
        for m in &graph {
            if !self.module_recs[m].evaluated && self.module_recs[m].top_promise.is_none() {
                let p = self.new_evaluation_promise();
                self.module_recs.get_mut(m).unwrap().top_promise = Some(p);
            }
        }
        self.inner_module_evaluation_async(key, &mut Vec::new(), &mut 0);
        if self.module_recs[key].eval_error.is_none() {
            return;
        }
        // An abrupt completion can leave later siblings unvisited. Their
        // speculative promises must not make subsequent import() wait for
        // an evaluation that never started. If there is already a waiter
        // from an independent import(), honor that request after the DFS.
        for member in graph {
            let rec = &self.module_recs[&member];
            if rec.started || rec.evaluated {
                continue;
            }
            let Some(ValueView::Obj(object)) = rec.top_promise.map(|value| value.view()) else {
                continue;
            };
            let requested = self
                .promises
                .get(&(crate::value::Gc::as_ptr(&object) as usize))
                .is_some_and(|promise| !promise.reactions.is_empty());
            if requested {
                self.inner_module_evaluation_async(&member, &mut Vec::new(), &mut 0);
            } else {
                self.module_recs.get_mut(&member).unwrap().top_promise = None;
            }
        }
    }

    /// Every module in `key`'s dependency graph (including itself), depth-first.
    fn collect_graph(&self, key: &str, out: &mut Vec<String>) {
        if out.iter().any(|k| k == key) {
            return;
        }
        out.push(key.to_string());
        if let Some(rec) = self.module_recs.get(key) {
            for d in rec.dep_keys.clone() {
                self.collect_graph(&d, out);
            }
        }
    }

    /// Like collect_graph, but follows only eager (non-deferred) requests — exactly the modules a
    /// batch Evaluate() will execute, and therefore the ones whose evaluation promises may be
    /// pre-created. A deferred-only member must NOT get an orphan pending promise, or a later
    /// dynamic import of it would wait forever instead of evaluating it.
    fn collect_eager_graph(&self, key: &str, out: &mut Vec<String>) {
        if out.iter().any(|k| k == key) {
            return;
        }
        out.push(key.to_string());
        if let Some(rec) = self.module_recs.get(key) {
            let deferred = rec.deferred_deps.clone();
            let eager_named = self.eager_named_deps(key);
            for d in rec.dep_keys.clone() {
                // A dep imported both eagerly and with defer still evaluates with the batch.
                if deferred.contains(&d) && !eager_named.contains(&d) {
                    continue;
                }
                self.collect_eager_graph(&d, out);
            }
        }
    }

    /// Dependencies named by at least one non-defer import/export-from clause.
    fn eager_named_deps(&self, key: &str) -> Vec<String> {
        let rec = match self.module_recs.get(key) {
            Some(r) => r,
            None => return Vec::new(),
        };
        let mut eager: Vec<String> = Vec::new();
        for stmt in rec.body.iter() {
            let Some((source, attributes, defers)) = static_request(stmt) else {
                continue;
            };
            let spec = dep_map_key(source, attributes.module_type());
            if defers {
                continue;
            }
            if let Some(k) = rec.resolved.get(&spec) {
                if !eager.iter().any(|x| x == k) {
                    eager.push(k.clone());
                }
            }
        }
        eager
    }

    // --- Parse phase --------------------------------------------------------------------------

    #[cfg(feature = "embed")]
    pub(crate) fn prepare_module_inspection(
        &mut self,
        key: &str,
        base: &str,
        src: &str,
        line: u32,
    ) -> crate::ModuleInspection {
        self.prepare_module_source_at(key, base, src, line);
        let key = authority_module_key(self.realm_id, self.default_load_authority(), key);
        match self.prepared_modules.get(&key) {
            Some(PreparedModule::Source(body, _)) => crate::ModuleInspection::from_body(body),
            Some(PreparedModule::Error { .. }) => Default::default(),
            None if self.module_recs.contains_key(&key) => Default::default(),
            // The eager AST budget is an optimization, never a limit on module graphs.
            None => crate::inspect_module(src).unwrap_or_default(),
        }
    }

    #[cfg(feature = "embed")]
    fn room_for_preparation(&self, len: usize) -> bool {
        self.prepared_modules.len() < 256
            && self
                .prepared_modules
                .values()
                .map(|m| m.text().len())
                .sum::<usize>()
                .saturating_add(len)
                <= 32 * 1024 * 1024
    }

    #[cfg(feature = "embed")]
    pub(crate) fn prepare_module_source(&mut self, key: &str, base: &str, src: &str) {
        self.prepare_module_source_at(key, base, src, 0);
    }

    #[cfg(feature = "embed")]
    fn prepare_module_source_at(&mut self, key: &str, base: &str, src: &str, line: u32) {
        let authority = self.default_load_authority();
        if !self.authority_is_live(authority) {
            return;
        }
        let key = authority_module_key(self.realm_id, authority, key);
        if self.module_recs.contains_key(&key) || self.prepared_modules.contains_key(&key) {
            return;
        }
        // Bound eagerly retained ASTs. Module creation can also parse on demand, as it does
        // for an ordinary import. Pending jobs and evaluated records own their own state.
        if !self.room_for_preparation(src.len()) {
            return;
        }
        let origin = crate::stack_trace::SourceOrigin {
            url: base,
            line,
            column: 0,
        };
        let text = crate::jstr::from_text(src);
        let prepared = match crate::parser::parse_module_from(&text, Some(&origin)) {
            Ok((body, source)) => {
                source.set_referrer(Rc::from(base));
                PreparedModule::Source(Rc::new(body), source)
            }
            Err(error) => PreparedModule::Error {
                text: text.into_owned(),
                response_url: base.to_owned(),
                error: self.make_error_at(
                    "SyntaxError",
                    error.message,
                    &crate::stack_trace::SourceOrigin {
                        line: line.saturating_add(error.line.saturating_sub(1)),
                        ..origin
                    },
                ),
            },
        };
        self.prepared_modules.insert(key, prepared);
    }

    /// Parse and register a complete requested-module graph as one loading operation.
    ///
    /// ECMA-262 `LoadRequestedModules` only makes a graph linkable after every requested module
    /// has loaded successfully. `parse_and_register` necessarily publishes records early to break
    /// cycles, so an abrupt completion must discard records created by this attempt. Otherwise a
    /// later load of the same entry mistakes that partial graph for a complete one and linking can
    /// encounter a dependency for which no module record exists.
    fn load_requested_modules(
        &mut self,
        key: &str,
        src: Option<ModuleSource>,
    ) -> Result<(), Abrupt> {
        // InnerModuleLoading owns the records it creates. A pre-existing
        // graph is already registered. Never clone all of the Realm's keys
        // just to discover which entries one failed load must roll back.
        let mut created = Vec::new();
        let result = self.parse_and_register(key, src, &mut created);
        if result.is_err() {
            for key in created {
                self.module_recs.remove(&key);
                self.modules.remove(&key);
            }
        } else if !self.prepared_modules.is_empty() {
            for key in created {
                self.prepared_modules.remove(&key);
            }
        }
        result
    }

    /// Parse `key` and, transitively, every dependency — registering each module's environment,
    /// namespace object, and export tables. No user code runs and no linking happens yet, so a later
    /// ResolveExport can see the whole graph. Idempotent per key.
    fn parse_and_register(
        &mut self,
        key: &str,
        src: Option<ModuleSource>,
        created: &mut Vec<String>,
    ) -> Result<(), Abrupt> {
        if self.module_recs.contains_key(key) {
            return Ok(());
        }
        // A synthetic module (CreateDefaultExportSyntheticModule) has no code: it is an empty
        // module whose `default` binding holds a value made here, once, from the loaded contents.
        // An invalid JSON module fails the load (ParseJSONModule) before any module evaluates.
        let (src, response_url, default_export) = match src {
            Some(ModuleSource::Source { text, response_url }) => (text, response_url, None),
            Some(ModuleSource::Synthetic(contents)) => (
                String::new(),
                None,
                Some(self.synthetic_default_export(key, contents)?),
            ),
            None => return Err(self.throw("TypeError", format!("module not found: {key}"))),
        };
        // Module source text comes from the host (its loaders and entry points): Rust text, in
        // which a character of the engine's lone-surrogate range is a real character.
        let text = crate::jstr::from_text(&src);
        let prepared = self.prepared_modules.get(key).filter(|prepared| {
            default_export.is_none() && prepared.matches(&text, response_url.as_deref())
        });
        let (body, source) = match prepared {
            Some(PreparedModule::Source(body, source)) => (body.clone(), source.clone()),
            Some(PreparedModule::Error { error, .. }) => return Err(Abrupt::Throw(*error)),
            None => {
                let origin = crate::stack_trace::SourceOrigin::new(
                    response_url
                        .as_deref()
                        .unwrap_or_else(|| module_map_url(key)),
                );
                let (body, source) = match crate::parser::parse_module_from(&text, Some(&origin)) {
                    Ok(parsed) => parsed,
                    Err(e) => {
                        let error = self.make_error_at(
                            "SyntaxError",
                            e.message,
                            &crate::stack_trace::SourceOrigin {
                                line: e.line.saturating_sub(1),
                                ..origin
                            },
                        );
                        // HTML #fetch-a-single-module-script stores a successful fetch
                        // even on parse failure. Another parent sees the same error
                        // object, independently of the graph-loading rollback.
                        #[cfg(feature = "embed")]
                        if self.host::<ImportMetaHook>().is_some()
                            && self.room_for_preparation(text.len())
                        {
                            self.prepared_modules.insert(
                                key.to_owned(),
                                PreparedModule::Error {
                                    text: text.into_owned(),
                                    response_url: response_url
                                        .clone()
                                        .unwrap_or_else(|| module_meta_url(key)),
                                    error,
                                },
                            );
                        }
                        return Err(Abrupt::Throw(error));
                    }
                };
                // The Module Record is the ScriptOrModule of its code; it refers by its URL.
                source.set_referrer(
                    response_url
                        .as_deref()
                        .map_or_else(|| Rc::from(module_meta_url(key)), Rc::from),
                );
                (Rc::new(body), source)
            }
        };
        let referrer = if prepared.is_some() || response_url.is_some() {
            source
                .referrer()
                .map_or(module_map_url(key), |url| url.as_ref())
        } else {
            module_map_url(key)
        };

        // Resolve every dependency specifier to a canonical key up front (fetching its source), so
        // the export tables can name dependencies by key. Duplicate specifiers resolve once.
        let mut resolved: HashMap<String, String> = HashMap::new();
        let mut dep_keys: Vec<String> = Vec::new();
        let mut dep_srcs: Vec<(String, ModuleSource)> = Vec::new();
        // A dependency evaluates lazily only if *every* clause naming it is an `import defer`.
        let mut defer_specs: HashMap<String, bool> = HashMap::new();
        for stmt in body.iter() {
            let Some((source, attributes, defers)) = static_request(stmt) else {
                continue;
            };
            if matches!(attributes, ImportAttributes::Unsupported) {
                return Err(self.throw("SyntaxError", "unsupported import attribute"));
            }
            let spec = dep_map_key(source, attributes.module_type());
            let e = defer_specs.entry(spec).or_insert(true);
            *e = *e && defers;
        }
        for (spec, attributes, _) in body.iter().filter_map(static_request) {
            let attr_type = attributes.module_type();
            // The map key carries the attribute: the same specifier imported plainly AND with
            // `with { type: ... }` is two different dependencies.
            let map_key = dep_map_key(spec, attr_type);
            if resolved.contains_key(&map_key) {
                continue;
            }
            // The host-defined '<module source>' specifier resolves only in the source phase: it
            // gets a ModuleSource object but no module record.
            if spec == "<module source>" {
                resolved.insert(map_key, spec.to_owned());
                continue;
            }
            let (canon, dsrc) = self.fetch_module(spec, referrer, attr_type)?;
            // A `with { type: ... }` dependency is a synthetic module (JSON/text/bytes) — keyed
            // separately from any ordinary module of the same file.
            let canon = typed_module_key(canon, attr_type);
            resolved.insert(map_key, canon.clone());
            if !dep_keys.contains(&canon) {
                dep_keys.push(canon.clone());
                if !self.module_recs.contains_key(&canon) {
                    dep_srcs.push((canon, dsrc));
                }
            }
        }

        // Create the scope + namespace object, then build the export tables. This record must exist
        // before we recurse into dependencies so an import cycle resolves back to it.
        let env = new_scope(Some(self.global_env));
        // Top-level `this` in a module is `undefined` (not the global object).
        env.borrow_mut().vars.insert(
            crate::atom::names::THIS.atom(),
            Binding::data(Value::Undefined, false, true),
        );
        let ns_obj = Object::new(None);
        let ns = Value::Obj(ns_obj);
        created.push(key.to_string());
        self.modules.insert(key.to_string(), ns);
        let meta = self.build_import_meta(key, referrer);
        // `import.meta` resolves lexically: a function exported from this module keeps seeing
        // this module's object no matter who calls it.
        crate::eval::bind(&env, "%importmeta%", meta);

        let mut tables = build_export_tables(&body, &resolved);
        if let Some(value) = default_export {
            env.borrow_mut()
                .vars
                .insert("*default*".to_string(), Binding::data(value, false, true));
            tables
                .local_exports
                .insert("default".to_string(), "*default*".to_string());
        }
        let deferred_deps: Vec<String> = resolved
            .iter()
            .filter(|(spec, _)| defer_specs.get(*spec).copied().unwrap_or(false))
            .map(|(_, canon)| canon.clone())
            .collect();
        let authority = self.load_authority();
        let origin = self.new_referrer_record(
            Some(source.clone()),
            source.referrer().cloned(),
            authority,
            crate::agent_control::ReferrerKind::Module(key.to_string()),
        );
        self.module_recs.insert(
            key.to_string(),
            ModuleRec {
                body: body.clone(),
                source,
                origin,
                env,
                ns,
                meta,
                dep_keys,
                resolved,
                local_exports: tables.local_exports,
                imports: tables.imports,
                indirect: tables.indirect,
                star_as: tables.star_as,
                stars: tables.stars,
                linked: false,
                evaluated: false,
                evaluating: false,
                eval_error: None,
                deferred_deps,
                top_promise: None,
                started: false,
                pending_async: 0,
                async_order: None,
                async_parents: Vec::new(),
                dfs_index: None,
                dfs_anc: 0,
                on_stack: false,
                cycle_root: None,
            },
        );

        // Recurse: parse each dependency (fetched during specifier resolution above).
        for (canon, dsrc) in dep_srcs {
            self.parse_and_register(&canon, Some(dsrc), created)?;
        }
        Ok(())
    }

    // --- Link phase ---------------------------------------------------------------------------

    /// Link `key` and its dependencies depth-first (once each): instantiate top-level bindings
    /// (functions initialized, lexicals in their temporal dead zone), wire imports to live cells,
    /// validate indirect exports, and build the namespace object.
    fn link_module(&mut self, key: &str) -> Result<(), Abrupt> {
        let mut stack = Vec::new();
        let result = self.inner_module_linking(key, &mut stack);
        if result.is_err() {
            // ECMA-262 Link step 4 resets every record which is still linking to unlinked. Records
            // that completed linking before a parent failed have already left this stack.
            for key in stack {
                if let Some(rec) = self.module_recs.get_mut(&key) {
                    rec.linked = false;
                }
            }
        }
        result
    }

    /// Recursive portion of `Link`. Entries remain in `stack` until their own initialization has
    /// succeeded, which lets the outer operation restore precisely the in-progress records after
    /// an abrupt completion.
    fn inner_module_linking(&mut self, key: &str, stack: &mut Vec<String>) -> Result<(), Abrupt> {
        let Some(origin) = self.module_runtime_origin(key) else {
            return Err(self.throw("TypeError", "incomplete module graph"));
        };
        self.with_runtime_origin(Some(origin), |this| {
            this.inner_module_linking_body(key, stack)
        })
    }

    fn inner_module_linking_body(
        &mut self,
        key: &str,
        stack: &mut Vec<String>,
    ) -> Result<(), Abrupt> {
        let Some(rec) = self.module_recs.get(key) else {
            // A host loading failure must have rejected LoadRequestedModules before Link. Keep the
            // engine boundary total even if a corrupt/incomplete host graph reaches this point.
            return Err(self.throw("TypeError", format!("module graph is incomplete: {key}")));
        };
        if rec.linked {
            return Ok(());
        }
        self.module_recs.get_mut(key).unwrap().linked = true;
        stack.push(key.to_string());

        let (body, env, ns) = {
            let rec = &self.module_recs[key];
            (rec.body.clone(), rec.env, rec.ns)
        };
        let dep_keys = self.module_recs[key].dep_keys.clone();
        for dep in &dep_keys {
            self.inner_module_linking(dep, stack)?;
        }

        self.hoist(&body, &env, &[]);
        self.declare_block_lexicals(&body, &env, false);
        self.declare_default_placeholder(&body, &env);
        self.validate_indirect_exports(key)?;
        self.link_imports(key, &body, &env)?;
        if let ValueView::Obj(ns_obj) = (ns).view() {
            self.build_namespace(key, &ns_obj)?;
        }
        let completed = stack.pop();
        debug_assert_eq!(completed.as_deref(), Some(key));
        Ok(())
    }

    /// Every `export { x } from 'dep'` entry must resolve to a single binding (spec: unresolvable or
    /// ambiguous indirect exports are a link-time SyntaxError).
    fn validate_indirect_exports(&mut self, key: &str) -> Result<(), Abrupt> {
        let names: Vec<String> = self.module_recs[key].indirect.keys().cloned().collect();
        for name in names {
            match self.resolve_export(key, &name, &mut Vec::new()) {
                Resolution::Local(..) | Resolution::Ns(..) | Resolution::DeferNs(..) => {}
                Resolution::Ambiguous => {
                    return Err(self.throw(
                        "SyntaxError",
                        format!(
                            "ambiguous export '{name}' re-exported by '{}'",
                            module_map_url(key)
                        ),
                    ));
                }
                Resolution::NotFound => {
                    return Err(self.throw(
                        "SyntaxError",
                        format!("the requested module does not provide an export named '{name}' re-exported by '{}'",module_map_url(key)),
                    ));
                }
            }
        }
        Ok(())
    }

    /// Fetch a dependency and qualify its request key with the load authority.
    fn fetch_module(
        &mut self,
        specifier: &str,
        referrer: &str,
        attr_type: Option<&str>,
    ) -> Result<(String, ModuleSource), Abrupt> {
        let loader = match &self.module_loader {
            Some(l) => l.clone(),
            None => return Err(self.throw("TypeError", "no module loader configured")),
        };
        let authority = self.load_authority();
        if !self.authority_is_live(authority) {
            return Err(self.throw("TypeError", "module load authority has retired"));
        }
        let public_referrer = module_map_url(referrer);
        let loaded = self.with_host_callback(|_| loader(specifier, public_referrer, attr_type));
        match loaded {
            Some(loaded) => Ok((
                authority_module_key(self.realm_id, authority, &loaded.request_url),
                self.typed_module_source(loaded, attr_type),
            )),
            None => Err(self.throw(
                "TypeError",
                format!("module not found: {specifier} (imported from {public_referrer})"),
            )),
        }
    }

    /// ECMA-262 #sec-meta-properties-runtime-semantics-evaluation and HTML
    /// #hostgetimportmetaproperties. The request key carries the script's settings
    /// context. Its response URL is the public base even across a redirect.
    fn build_import_meta(&mut self, _request_key: &str, referrer: &str) -> Value {
        let url = module_meta_url(referrer);
        #[cfg(feature = "embed")]
        let resolver = self
            .host::<ImportMetaHook>()
            .map(|hook| hook.0)
            .map(|prepare| {
                let context = module_map_context(_request_key);
                let resolve = self.with_host_callback(|i| prepare(i.op_state(), context, &url));
                self.new_native_fn(
                    "resolve",
                    1,
                    Rc::new(move |i, _, args| {
                        // ToString may run script or throw. Do it before entering host code.
                        let value = i
                            .to_string(args.first().unwrap_or(&Value::Undefined))
                            .map_err(crate::interpreter::abrupt_value)?;
                        let text = crate::jstr::to_text_cow(value.text());
                        let result = i.with_host_callback(|_| resolve(&text));
                        result
                            .map(|s| Value::lstr(crate::jstr::from_text(&s).as_ref()))
                            .ok_or_else(|| {
                                i.make_error("TypeError", "Cannot resolve module specifier")
                            })
                    }),
                    crate::value::NativeCaptures::None,
                )
            });
        let meta = Object::new(None);
        let key = module_map_url(referrer);
        let is_path = key.starts_with('/');
        {
            let mut b = meta.borrow_mut();
            b.props
                .insert("url", Property::data(Value::lstr(url), true, true, true));
            #[cfg(feature = "embed")]
            if let Some(resolve) = resolver {
                b.props
                    .insert("resolve", Property::data(resolve, true, true, true));
            }
            // File-backed standalone modules also expose the Node-style plain paths.
            if is_path {
                b.props.insert(
                    "filename",
                    Property::data(Value::lstr(key.to_string()), true, true, true),
                );
                let dir = std::path::Path::new(key)
                    .parent()
                    .map(|p| p.to_string_lossy().into_owned())
                    .unwrap_or_default();
                b.props.insert(
                    "dirname",
                    Property::data(Value::lstr(dir), true, true, true),
                );
            }
        }
        Value::Obj(meta)
    }

    /// Declare an uninitialized `*default*` binding for `export default <expression>` (and anonymous
    /// default function/class), so an importer can wire a live binding to it during linking.
    fn declare_default_placeholder(&mut self, body: &[Stmt], env: &Env) {
        for stmt in body {
            let Stmt::ExportDefault(inner) = stmt else {
                continue;
            };
            // `*default*` gets an uninitialized (TDZ) binding for an `export default <expression>` or
            // anonymous `class`. A named function/class binds its own name; an anonymous function is a
            // hoistable declaration already bound (initialized) by `hoist`.
            let needs_tdz = matches!(&**inner, Stmt::Expr(_))
                || matches!(&**inner, Stmt::ClassDecl(c) if c.name.is_none());
            if needs_tdz {
                env.borrow_mut()
                    .vars
                    .insert("*default*", Binding::data(Value::Undefined, false, false));
            }
        }
    }

    /// Wire every `import` binding in `body` to a live cell (or namespace object) of its dependency.
    fn link_imports(&mut self, key: &str, body: &[Stmt], env: &Env) -> Result<(), Abrupt> {
        for stmt in body {
            let Stmt::Import(decl) = stmt else { continue };
            let dep = self.resolved_key(
                key,
                &dep_map_key(&decl.source, decl.attributes.module_type()),
            );
            for spec in &decl.specs {
                match spec {
                    ImportSpec::Namespace(local) => {
                        let ns = self.module_recs[&dep].ns;
                        self.bind_local(env, local, ns);
                    }
                    ImportSpec::DeferNamespace(local) => {
                        let dns = self.make_deferred_ns(&dep);
                        self.bind_local(env, local, dns);
                    }
                    ImportSpec::Source(local) => {
                        // GetModuleSource of a Source Text Module Record throws a SyntaxError:
                        // only the host-defined '<module source>' module has a ModuleSource.
                        if dep != "<module source>" {
                            return Err(self.throw(
                                "SyntaxError",
                                "source-text modules have no module source",
                            ));
                        }
                        let src_obj = self.module_source_of(&dep);
                        self.bind_local(env, local, src_obj);
                    }
                    ImportSpec::Default(local) => {
                        self.link_named(env, local, &dep, "default")?;
                    }
                    ImportSpec::Named { imported, local } => {
                        self.link_named(env, local, &dep, imported)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Wire `local` to the binding that `dep` exports as `name` (a link-time SyntaxError if the
    /// export is missing or ambiguous).
    fn link_named(&mut self, env: &Env, local: &str, dep: &str, name: &str) -> Result<(), Abrupt> {
        match self.resolve_export(dep, name, &mut Vec::new()) {
            Resolution::Local(src_env, src_local) => {
                env.borrow_mut().vars.insert(
                    local,
                    Binding::live_import(src_env, crate::atom::atomize(&src_local)),
                );
                Ok(())
            }
            Resolution::Ns(ns) => {
                self.bind_local(env, local, ns);
                Ok(())
            }
            Resolution::DeferNs(dep) => {
                let dns = self.make_deferred_ns(&dep);
                self.bind_local(env, local, dns);
                Ok(())
            }
            Resolution::Ambiguous => Err(self.throw(
                "SyntaxError",
                format!("the requested module provides an ambiguous export named '{name}'"),
            )),
            Resolution::NotFound => Err(self.throw(
                "SyntaxError",
                format!("the requested module '{dep}' does not provide an export named '{name}'"),
            )),
        }
    }

    /// The (cached, per canonical key) ModuleSource object a source-phase import binds. Source
    /// Phase Imports §28.1 requires its initial prototype to be a host-defined prototype whose own
    /// initial prototype is `%AbstractModuleSource%.prototype`.
    pub(crate) fn module_source_of(&mut self, dep: &str) -> Value {
        if let Some(v) = self.module_source_objs.get(dep) {
            return *v;
        }
        let proto = self.extra_protos.get("%HostModuleSourceProto%").cloned();
        let obj = Object::new(proto);
        let v = Value::Obj(obj);
        self.module_source_objs.insert(dep.to_string(), v);
        v
    }

    fn bind_local(&self, env: &Env, local: &str, value: Value) {
        env.borrow_mut()
            .vars
            .insert(local.to_string(), Binding::data(value, false, true));
    }

    fn resolved_key(&self, referrer: &str, specifier: &str) -> String {
        self.module_recs[referrer]
            .resolved
            .get(specifier)
            .cloned()
            .unwrap_or_else(|| specifier.to_string())
    }

    // --- Export resolution (spec ResolveExport / GetExportedNames) -----------------------------

    /// Resolve `name` exported by module `key` to a concrete binding, following indirect and star
    /// re-exports. `seen` guards against cyclic re-export chains.
    fn resolve_export(
        &self,
        key: &str,
        name: &str,
        seen: &mut Vec<(String, String)>,
    ) -> Resolution {
        let pair = (key.to_string(), name.to_string());
        if seen.contains(&pair) {
            return Resolution::NotFound;
        }
        seen.push(pair);
        // A source-phase re-export resolves to the requested module's ModuleSource object.
        if name == "~source~" {
            return match self.module_source_objs.get(key) {
                Some(v) => Resolution::Ns(*v),
                None => Resolution::NotFound,
            };
        }
        let rec = match self.module_recs.get(key) {
            Some(r) => r,
            None => return Resolution::NotFound,
        };
        if let Some(local) = rec.local_exports.get(name) {
            // A re-exported import resolves to its origin binding (so a namespace re-exported by two
            // paths compares equal, and a named re-export follows through to the real module).
            if let Some(origin) = rec.imports.get(local) {
                return match origin {
                    ImportOrigin::Namespace(dep) => match self.module_recs.get(dep) {
                        Some(d) => Resolution::Ns(d.ns),
                        None => Resolution::NotFound,
                    },
                    ImportOrigin::DeferNamespace(dep) => {
                        if self.module_recs.contains_key(dep) {
                            Resolution::DeferNs(dep.clone())
                        } else {
                            Resolution::NotFound
                        }
                    }
                    ImportOrigin::Named(dep, imported) => {
                        let (dep, imported) = (dep.clone(), imported.clone());
                        self.resolve_export(&dep, &imported, seen)
                    }
                };
            }
            return Resolution::Local(rec.env, local.clone());
        }
        if let Some((dep, imported)) = rec.indirect.get(name) {
            let (dep, imported) = (dep.clone(), imported.clone());
            return self.resolve_export(&dep, &imported, seen);
        }
        if let Some(dep) = rec.star_as.get(name) {
            if let Some(drec) = self.module_recs.get(dep) {
                return Resolution::Ns(drec.ns);
            }
            return Resolution::NotFound;
        }
        if name == "default" {
            // `default` is never provided by a `export *` re-export.
            return Resolution::NotFound;
        }
        let stars = rec.stars.clone();
        let mut star_resolution = Resolution::NotFound;
        for dep in &stars {
            match self.resolve_export(dep, name, seen) {
                Resolution::Ambiguous => return Resolution::Ambiguous,
                Resolution::NotFound => {}
                r => match &star_resolution {
                    Resolution::NotFound => star_resolution = r,
                    existing => {
                        if !same_binding(existing, &r) {
                            return Resolution::Ambiguous;
                        }
                    }
                },
            }
        }
        star_resolution
    }

    /// All names module `key` exports (spec GetExportedNames), excluding `default` from stars.
    fn exported_names(&self, key: &str, seen: &mut Vec<String>) -> Vec<String> {
        if seen.contains(&key.to_string()) {
            return Vec::new();
        }
        seen.push(key.to_string());
        let rec = match self.module_recs.get(key) {
            Some(r) => r,
            None => return Vec::new(),
        };
        let mut names: Vec<String> = Vec::new();
        let push = |n: &str, names: &mut Vec<String>| {
            if !names.iter().any(|x| x == n) {
                names.push(n.to_string());
            }
        };
        for n in rec.local_exports.keys() {
            push(n, &mut names);
        }
        for n in rec.indirect.keys() {
            push(n, &mut names);
        }
        for n in rec.star_as.keys() {
            push(n, &mut names);
        }
        let stars = rec.stars.clone();
        for dep in &stars {
            for n in self.exported_names(dep, seen) {
                if n != "default" {
                    push(&n, &mut names);
                }
            }
        }
        names
    }

    /// Populate `ns` with one entry per unambiguously-resolvable export, sorted by name, and record
    /// how each reads its live value. Namespace objects are frozen and prototype-less.
    fn build_namespace(&mut self, key: &str, ns: &crate::value::Gc) -> Result<(), Abrupt> {
        let mut names = self.exported_names(key, &mut Vec::new());
        names.sort();
        let mut live: crate::fasthash::FastMap<String, NsBinding> = Default::default();
        for name in &names {
            match self.resolve_export(key, name, &mut Vec::new()) {
                Resolution::Local(env, local) => {
                    live.insert(
                        crate::value::encode_owned_string_key(name.clone()),
                        NsBinding::Live(env, local),
                    );
                    // A placeholder own property makes the name enumerable / own-key-visible; reads
                    // go through the live map (see `get_member`).
                    ns.borrow_mut().props.insert(
                        crate::value::encode_string_key(name).as_ref(),
                        Property::data(Value::Undefined, true, true, false),
                    );
                }
                Resolution::Ns(v) => {
                    live.insert(
                        crate::value::encode_owned_string_key(name.clone()),
                        NsBinding::Static(v),
                    );
                    ns.borrow_mut().props.insert(
                        crate::value::encode_string_key(name).as_ref(),
                        Property::data(v, true, true, false),
                    );
                }
                Resolution::DeferNs(dep) => {
                    let v = self.make_deferred_ns(&dep);
                    live.insert(
                        crate::value::encode_owned_string_key(name.clone()),
                        NsBinding::Static(v),
                    );
                    ns.borrow_mut().props.insert(
                        crate::value::encode_string_key(name).as_ref(),
                        Property::data(v, true, true, false),
                    );
                }
                // Ambiguous / unresolvable star names are omitted from the namespace.
                _ => {}
            }
        }
        // @@toStringTag = "Module": non-writable, non-enumerable, non-configurable.
        if let Some(tag) = crate::builtins::to_string_tag_key(self) {
            ns.borrow_mut().props.insert(
                tag,
                Property::data(Value::lstr("Module".to_string()), false, false, false),
            );
        }
        {
            let mut b = ns.borrow_mut();
            b.set_extensible(false);
            b.props.demote_shape();
        }
        ns.borrow().set_ic_plain(false);
        // `module_ns` is keyed only by object address. Pin the namespace until
        // the collector can evict the side-table entry atomically; a
        // released per-Document module map may otherwise drop the last strong
        // namespace handle and let an unrelated allocation reuse its address.
        self.gc_pin(ns);
        self.module_ns
            .insert(&self.gc_heap, crate::value::Gc::as_ptr(ns) as usize, live);
        Ok(())
    }

    /// Build the distinct deferred-namespace object for `import defer * as ns`: same exports and
    /// live bindings as the module's ordinary namespace, but a separate identity, a
    /// "Deferred Module" @@toStringTag, and evaluation-on-first-string-keyed-access.
    fn make_deferred_ns(&mut self, dep: &str) -> Value {
        // One deferred namespace per module: every `import defer` of the same module (and every
        // re-export of such a binding) observes the same object.
        if let Some(v) = self.deferred_ns_objs.get(dep) {
            return *v;
        }
        let base = self.module_recs[dep].ns;
        let ValueView::Obj(base_o) = &(base).view() else {
            return base;
        };
        let dns = Object::new(None);
        {
            let src = base_o.borrow();
            let mut dst = dns.borrow_mut();
            for (k, p) in src.props.iter() {
                let mut p = p.to_property();
                if k.is_symbol() {
                    if let ValueView::Str(tag) = (p.value()).view() {
                        if &*tag.text() == "Module" {
                            p.set_value(Value::lstr("Deferred Module".to_string()));
                        }
                    }
                }
                dst.props.insert(k, p);
            }
            dst.set_extensible(false);
            dst.props.demote_shape();
        }
        if let Some(live) = self
            .module_ns
            .get(&(crate::value::Gc::as_ptr(base_o) as usize))
            .cloned()
        {
            dns.borrow().set_ic_plain(false);
            self.gc_pin(&dns);
            self.module_ns
                .insert(&self.gc_heap, crate::value::Gc::as_ptr(&dns) as usize, live);
        }
        dns.borrow().set_ic_plain(false);
        self.deferred_ns
            .insert(crate::value::Gc::as_ptr(&dns) as usize, dep.to_string());
        self.deferred_ns_objs
            .insert(dep.to_string(), Value::Obj(dns));
        Value::Obj(dns)
    }

    // --- Evaluate phase -----------------------------------------------------------------------

    /// Evaluate module `key` and its dependencies depth-first (each body runs at most once). A body
    /// that throws poisons the module so later imports observe the same error.
    /// Deferred-namespace trigger: evaluate a module on first access of its namespace.
    pub(crate) fn evaluate_deferred(&mut self, key: &str) -> Result<(), Abrupt> {
        if self.module_recs.contains_key(key) {
            // ReadyForSyncExecution: touching a deferred namespace while its module — or any
            // module in its dependency graph — is still evaluating is a TypeError.
            if !self.ready_for_sync(key, &mut Vec::new()) {
                return Err(self.throw(
                    "TypeError",
                    "cannot access a deferred namespace while its module graph is evaluating",
                ));
            }
            self.evaluate_module(key)?;
            // A stub minted mid-link for a cyclic dependency copied an empty export table —
            // hydrate it from the real namespace now that the module is linked and evaluated.
            if let Some(ValueView::Obj(stub)) =
                (self.deferred_ns_objs.get(key).cloned()).map(|__value| (__value).view())
            {
                let hydrated = self
                    .module_ns
                    .contains_key(&(crate::value::Gc::as_ptr(&stub) as usize));
                if !hydrated {
                    let base = self.module_recs[key].ns;
                    if let ValueView::Obj(base_o) = &(base).view() {
                        {
                            let src = base_o.borrow();
                            let mut dst = stub.borrow_mut();
                            for (k, p) in src.props.iter() {
                                if dst.props.get_key(k).is_none() {
                                    let mut p = p.to_property();
                                    if k.is_symbol() {
                                        if let ValueView::Str(tag) = (p.value()).view() {
                                            if &*tag.text() == "Module" {
                                                p.set_value(Value::lstr(
                                                    "Deferred Module".to_string(),
                                                ));
                                            }
                                        }
                                    }
                                    dst.props.insert(k, p);
                                }
                            }
                        }
                        if let Some(live) = self
                            .module_ns
                            .get(&(crate::value::Gc::as_ptr(base_o) as usize))
                            .cloned()
                        {
                            stub.borrow().set_ic_plain(false);
                            self.gc_pin(&stub);
                            self.module_ns.insert(
                                &self.gc_heap,
                                crate::value::Gc::as_ptr(&stub) as usize,
                                live,
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Whether `key`'s whole (non-deferred) dependency graph is free of mid-evaluation modules.
    fn ready_for_sync(&self, key: &str, seen: &mut Vec<String>) -> bool {
        if seen.iter().any(|k| k == key) {
            return true;
        }
        seen.push(key.to_string());
        let rec = match self.module_recs.get(key) {
            Some(r) => r,
            None => return true,
        };
        if rec.evaluated && rec.eval_error.is_none() {
            return true;
        }
        // evaluating, evaluating-async (started and not finished), or parked at an await.
        if rec.evaluating || (rec.started && !rec.evaluated) {
            return false;
        }
        if !rec.evaluated && body_has_tla(&rec.body) {
            return false;
        }
        // Every requested module counts — deferred requests included (a deferred dep that is
        // itself mid-evaluation still blocks synchronous evaluation).
        let deps = rec.dep_keys.clone();
        deps.iter().all(|d| self.ready_for_sync(d, seen))
    }

    fn evaluate_module(&mut self, key: &str) -> Result<(), Abrupt> {
        let Some(origin) = self.module_runtime_origin(key) else {
            return Err(self.throw("TypeError", "incomplete module graph"));
        };
        self.with_runtime_origin(Some(origin), |this| this.evaluate_module_body(key))
    }

    fn evaluate_module_body(&mut self, key: &str) -> Result<(), Abrupt> {
        {
            let rec = &self.module_recs[key];
            if let Some(err) = &rec.eval_error {
                return Err(Abrupt::Throw(*err));
            }
            if rec.evaluated || rec.evaluating {
                return Ok(());
            }
        }
        self.module_recs.get_mut(key).unwrap().evaluating = true;

        let dep_keys = self.module_recs[key].dep_keys.clone();
        let deferred = self.module_recs[key].deferred_deps.clone();
        // Evaluate dependencies at the position of their first NON-defer clause (an
        // `import defer` earlier in the file must not pull the module's evaluation forward).
        let body_order = self.eager_dep_order(key);
        // Only deps in dep_keys evaluate here (source-phase pseudo-modules are excluded there).
        let order: Vec<String> = if body_order.is_empty() {
            dep_keys
                .iter()
                .filter(|d| !deferred.contains(*d))
                .cloned()
                .collect()
        } else {
            body_order
                .into_iter()
                .filter(|d| dep_keys.contains(d))
                .collect()
        };
        for dep in &order {
            if deferred.contains(dep) {
                // A dependency imported only via `import defer` evaluates lazily — but its
                // ASYNC (top-level-await) transitive dependencies still evaluate eagerly.
                self.evaluate_async_subgraph(dep, &mut Vec::new())?;
                continue;
            }
            self.evaluate_module(dep)?;
        }
        for dep in &dep_keys {
            if deferred.contains(dep) && !order.contains(dep) {
                self.evaluate_async_subgraph(dep, &mut Vec::new())?;
            }
        }

        let (body, env, meta, source) = {
            let rec = &self.module_recs[key];
            (rec.body.clone(), rec.env, rec.meta, rec.source.clone())
        };
        let saved_meta = self.import_meta.take();
        let saved_strict = self.strict;
        self.import_meta = Some(meta);
        self.strict = true;
        let result = self.in_code(Some(source), |this| {
            this.with_script_evaluation(|this| this.run_stmt_list(&body, &env))
        });
        self.import_meta = saved_meta;
        self.strict = saved_strict;

        let rec = self.module_recs.get_mut(key).unwrap();
        rec.evaluating = false;
        match result {
            Ok(_) => {
                rec.evaluated = true;
                Ok(())
            }
            Err(a) => {
                let v = crate::interpreter::abrupt_value(a);
                rec.eval_error = Some(v);
                rec.evaluated = true;
                Err(Abrupt::Throw(v))
            }
        }
    }

    /// This module's dependencies in evaluation order: each dep at the position of its first
    /// non-defer import/export-from clause; defer-only deps at their first (defer) position.
    fn eager_dep_order(&self, key: &str) -> Vec<String> {
        let rec = match self.module_recs.get(key) {
            Some(r) => r,
            None => return Vec::new(),
        };
        let body = rec.body.clone();
        let resolved = rec.resolved.clone();
        let mut eager: Vec<String> = Vec::new();
        let mut defer_seen: Vec<String> = Vec::new();
        let push = |list: &mut Vec<String>, k: &str| {
            if !list.iter().any(|x| x == k) {
                list.push(k.to_string());
            }
        };
        for stmt in body.iter() {
            let Some((source, attributes, defers)) = static_request(stmt) else {
                continue;
            };
            let spec = dep_map_key(source, attributes.module_type());
            let Some(k) = resolved.get(&spec) else {
                continue;
            };
            if defers {
                push(&mut defer_seen, k);
            } else {
                push(&mut eager, k);
            }
        }
        // A defer-only dep (never named eagerly) keeps its SOURCE position — its async
        // subgraph evaluates there. A dep imported both ways evaluates at its first EAGER
        // position (the defer clause never pulls it forward).
        let mut merged: Vec<String> = Vec::new();
        for stmt in body.iter() {
            let Some((source, attributes, defers)) = static_request(stmt) else {
                continue;
            };
            let spec = dep_map_key(source, attributes.module_type());
            if let Some(k) = resolved.get(&spec) {
                let is_defer_only = defer_seen.contains(k) && !eager.contains(k);
                let place = if is_defer_only { true } else { !defers };
                if place && !merged.iter().any(|x| x == k) {
                    merged.push(k.clone());
                }
            }
        }
        merged
    }

    /// InnerModuleEvaluation for a graph containing top-level await. Dependencies process in
    /// source order; a module executes once its [[PendingAsyncDependencies]] hits zero — in a
    /// coroutine for a TLA body (each await interleaves with the job queue), synchronously
    /// otherwise. Completion cascades through [[AsyncParentModules]] in [[AsyncEvaluationOrder]].
    fn inner_module_evaluation_async(
        &mut self,
        key: &str,
        stack: &mut Vec<String>,
        index: &mut usize,
    ) {
        if self.module_recs[key].started || self.module_recs[key].evaluated {
            return;
        }
        {
            let rec = self.module_recs.get_mut(key).unwrap();
            rec.started = true;
            rec.dfs_index = Some(*index);
            rec.dfs_anc = *index;
            rec.on_stack = true;
        }
        *index += 1;
        stack.push(key.to_string());

        let dep_keys = self.module_recs[key].dep_keys.clone();
        let deferred = self.module_recs[key].deferred_deps.clone();
        let body_order = self.eager_dep_order(key);
        let order: Vec<String> = if body_order.is_empty() {
            dep_keys
                .iter()
                .filter(|d| !deferred.contains(*d))
                .cloned()
                .collect()
        } else {
            body_order
                .into_iter()
                .filter(|d| dep_keys.contains(d))
                .collect()
        };
        for dep in &order {
            if deferred.contains(dep) {
                self.defer_async_deps(key, dep, stack, index);
                continue;
            }
            self.inner_module_evaluation_async(dep, stack, index);
            if self.module_recs[dep.as_str()].on_stack {
                // ECMA-262 InnerModuleEvaluation propagates an abrupt
                // completion before testing the child's DFS status. An
                // exception from a member of this still-open cycle must
                // skip remaining dependencies and the caller's own body.
                if let Some(error) = self.module_recs[dep.as_str()].eval_error {
                    self.finish_scc(key, stack);
                    self.async_module_rejected(key, error);
                    return;
                }
                // Still on the DFS stack: same strongly-connected component. An in-cycle
                // dependency that already parked at a top-level await still counts as pending.
                let danc = self.module_recs[dep.as_str()].dfs_anc;
                {
                    let rec = self.module_recs.get_mut(key).unwrap();
                    rec.dfs_anc = rec.dfs_anc.min(danc);
                }
                let dep_parked = {
                    let d = &self.module_recs[dep.as_str()];
                    d.async_order.is_some() && !d.evaluated
                };
                if dep_parked {
                    self.module_recs.get_mut(key).unwrap().pending_async += 1;
                    self.module_recs
                        .get_mut(dep.as_str())
                        .unwrap()
                        .async_parents
                        .push(key.to_string());
                }
                continue;
            }
            // Completed (or async-parked) dependency: waiting attaches to its CYCLE ROOT.
            let root = self.module_recs[dep.as_str()]
                .cycle_root
                .clone()
                .unwrap_or_else(|| dep.to_string());
            let (dep_err, dep_done, dep_async) = {
                let d = &self.module_recs[&root];
                (d.eval_error, d.evaluated, d.async_order.is_some())
            };
            if let Some(err) = dep_err {
                self.finish_scc(key, stack);
                self.async_module_rejected(key, err);
                return;
            }
            if !dep_done && dep_async {
                self.module_recs.get_mut(key).unwrap().pending_async += 1;
                self.module_recs
                    .get_mut(&root)
                    .unwrap()
                    .async_parents
                    .push(key.to_string());
            }
        }
        for dep in &dep_keys {
            if deferred.contains(dep) && !order.contains(dep) {
                self.defer_async_deps(key, dep, stack, index);
            }
        }
        let has_tla = body_has_tla(&self.module_recs[key].body);
        if self.module_recs[key].pending_async > 0 || has_tla {
            self.module_async_seq += 1;
            self.module_recs.get_mut(key).unwrap().async_order = Some(self.module_async_seq);
        }
        if self.module_recs[key].pending_async == 0 {
            self.module_execute_async(key);
        }
        self.finish_scc(key, stack);
    }

    /// `import defer`: the deferred module's own evaluation waits for a namespace access, but
    /// every module in its subgraph with top-level await evaluates NOW — and the deferring
    /// parent pends on each (so the later synchronous evaluation meets no pending async dep).
    fn defer_async_deps(
        &mut self,
        parent: &str,
        dep: &str,
        stack: &mut Vec<String>,
        index: &mut usize,
    ) {
        let mut graph = Vec::new();
        self.collect_graph(dep, &mut graph);
        for m in graph {
            if !body_has_tla(&self.module_recs[&m].body) {
                continue;
            }
            if !self.module_recs[&m].evaluated && self.module_recs[&m].top_promise.is_none() {
                let p = self.new_evaluation_promise();
                self.module_recs.get_mut(&m).unwrap().top_promise = Some(p);
            }
            self.inner_module_evaluation_async(&m, stack, index);
            if self.module_recs[&m].on_stack {
                continue;
            }
            let root = self.module_recs[&m]
                .cycle_root
                .clone()
                .unwrap_or_else(|| m.clone());
            let (dep_err, dep_done, dep_async) = {
                let d = &self.module_recs[&root];
                (d.eval_error, d.evaluated, d.async_order.is_some())
            };
            if dep_err.is_some() || dep_done || !dep_async {
                continue;
            }
            let already = self.module_recs[&root]
                .async_parents
                .iter()
                .any(|p| p == parent);
            if !already {
                self.module_recs.get_mut(parent).unwrap().pending_async += 1;
                self.module_recs
                    .get_mut(&root)
                    .unwrap()
                    .async_parents
                    .push(parent.to_string());
            }
        }
    }

    /// If `key` is its component's root, pop the SCC off the DFS stack and stamp each member's
    /// [[CycleRoot]].
    fn finish_scc(&mut self, key: &str, stack: &mut Vec<String>) {
        let (di, danc, on_stack) = {
            let r = &self.module_recs[key];
            (r.dfs_index, r.dfs_anc, r.on_stack)
        };
        if !on_stack {
            return;
        }
        let Some(di) = di else { return };
        if danc != di {
            return;
        }
        while let Some(m) = stack.pop() {
            let rec = self.module_recs.get_mut(&m).unwrap();
            rec.on_stack = false;
            rec.cycle_root = Some(key.to_string());
            if m == key {
                break;
            }
        }
    }

    /// Execute `key`'s own body (all dependencies done): a TLA body parks in a coroutine whose
    /// completion runs the ancestor cascade; a synchronous body runs now.
    fn module_execute_async(&mut self, key: &str) {
        let origin = self
            .module_runtime_origin(key)
            .expect("linked module runtime identity");
        self.with_runtime_origin(Some(origin), |this| this.module_execute_async_body(key));
    }
    fn module_execute_async_body(&mut self, key: &str) {
        let top = self.module_recs[key].top_promise;
        let (body, env, meta, source) = {
            let rec = &self.module_recs[key];
            (rec.body.clone(), rec.env, rec.meta, rec.source.clone())
        };
        if body_has_tla(&body) {
            self.module_recs.get_mut(key).unwrap().evaluating = true;
            let module_key = key.to_string();
            let top = match top {
                Some(t) => t,
                None => self.new_evaluation_promise(),
            };
            // ExecuteModule receives the environment created during linking. Imports remain free
            // name operations so their live redirects are followed; all other own bindings map
            // directly to the pre-instantiated cells (ECMA-262 §16.2.1.7.3.2).
            let bindings: Vec<(String, bool)> = env
                .borrow()
                .vars
                .iter()
                .filter(|(name, binding)| {
                    !binding.is_import() && !name.is("this") && !name.is("%importmeta%")
                })
                .map(|(name, binding)| (name.to_string(), !binding.mutable()))
                .collect();
            let coro = if let Some(chunk) = crate::bytecode::compile_module(&body, &bindings) {
                let mut vm =
                    crate::bytecode::VmCoro::new(self, chunk, env, Value::Undefined, &[], &[]);
                vm.frame = Some(Interp::resumed_module_frame(
                    source.clone(),
                    self.module_recs[key].origin.clone(),
                ));
                crate::coroutine::Coroutine::Module(Box::new(ModuleCoro::new(vm, module_key)))
            } else {
                // Compiler coverage is a prerequisite for AsyncBlock execution. Contain a future
                // regression as a rejected module capability; never recreate a native-stack
                // execution path for source text.
                if std::env::var_os("TRUST_JS_TIER_LOG").is_some() {
                    eprintln!("[tier] unavailable VM module coroutine: {key}");
                }
                let error = self.make_error("Error", crate::coroutine::VM_UNAVAILABLE_MSG);
                self.finish_dynamic_module(key, Some(error));
                self.reject_promise(&top, error);
                return;
            };
            if let ValueView::Obj(o) = &(top).view() {
                self.generators
                    .insert(&self.gc_heap, crate::value::Gc::as_ptr(o) as usize, coro);
            }
            let top_key = match &(top).view() {
                ValueView::Obj(o) => crate::value::Gc::as_ptr(o) as usize,
                _ => return,
            };
            self.drive_async(
                top_key,
                top,
                crate::coroutine::Resume::Next(Value::Undefined),
            );
            return;
        }
        let saved_meta = self.import_meta.take();
        let saved_strict = self.strict;
        self.import_meta = Some(meta);
        self.strict = true;
        self.module_recs.get_mut(key).unwrap().evaluating = true;
        let result = self.in_code(Some(source), |this| {
            this.with_script_evaluation(|this| this.run_stmt_list(&body, &env))
        });
        self.import_meta = saved_meta;
        self.strict = saved_strict;
        self.module_recs.get_mut(key).unwrap().evaluating = false;
        match result {
            Ok(_) => {
                self.module_recs.get_mut(key).unwrap().evaluated = true;
                if let Some(t) = self.module_recs[key].top_promise {
                    self.resolve_promise(&t, Value::Undefined);
                }
            }
            Err(a) => {
                let v = crate::interpreter::abrupt_value(a);
                self.async_module_rejected(key, v);
            }
        }
    }

    /// AsyncModuleExecutionFulfilled: run every ancestor whose pending count reaches zero, in
    /// [[AsyncEvaluationOrder]] (ascending).
    pub(crate) fn async_module_fulfilled(&mut self, key: &str) {
        // Spec step 7: the fulfilled module's own capability resolves before any ancestor
        // executes — leaf-to-root fulfilment order is observable through dynamic import.
        if let Some(t) = self.module_recs[key].top_promise {
            self.resolve_promise(&t, Value::Undefined);
        }
        let mut exec: Vec<(u64, String)> = Vec::new();
        self.gather_available_ancestors(key, &mut exec);
        exec.sort_by_key(|(o, _)| *o);
        for (_, m) in exec {
            if self.module_recs[&m].evaluated || self.module_recs[&m].eval_error.is_some() {
                continue;
            }
            self.module_execute_async(&m);
        }
    }

    fn gather_available_ancestors(&mut self, key: &str, out: &mut Vec<(u64, String)>) {
        let parents = self.module_recs[key].async_parents.clone();
        for parent in parents {
            let (done, err, pending) = {
                let p = &self.module_recs[&parent];
                (p.evaluated, p.eval_error.is_some(), p.pending_async)
            };
            if done || err || pending == 0 {
                continue;
            }
            let p = self.module_recs.get_mut(&parent).unwrap();
            p.pending_async -= 1;
            if p.pending_async == 0 {
                let order = p.async_order.unwrap_or(u64::MAX);
                out.push((order, parent.clone()));
                // A synchronous ancestor completes as part of this cascade, so its own parents
                // become available too (GatherAvailableAncestors' recursion).
                if !body_has_tla(&self.module_recs[&parent].body) {
                    self.gather_available_ancestors(&parent, out);
                }
            }
        }
    }

    /// AsyncModuleExecutionRejected: the error propagates to every waiting ancestor.
    pub(crate) fn async_module_rejected(&mut self, key: &str, err: Value) {
        {
            let rec = self.module_recs.get_mut(key).unwrap();
            if rec.evaluated || rec.eval_error.is_some() {
                return;
            }
            rec.eval_error = Some(err);
            rec.evaluated = true;
            rec.evaluating = false;
        }
        if let Some(t) = self.module_recs[key].top_promise {
            self.reject_promise(&t, err);
        }
        for parent in self.module_recs[key].async_parents.clone() {
            self.async_module_rejected(&parent, err);
        }
    }

    /// Evaluate every module with top-level await (plus its own dependencies) in `key`'s graph —
    /// the eager part of an `import defer`.
    fn evaluate_async_subgraph(&mut self, key: &str, seen: &mut Vec<String>) -> Result<(), Abrupt> {
        if seen.iter().any(|k| k == key) {
            return Ok(());
        }
        seen.push(key.to_string());
        let rec = match self.module_recs.get(key) {
            Some(r) => r,
            None => return Ok(()),
        };
        if rec.evaluated || rec.evaluating {
            return Ok(());
        }
        if body_has_tla(&rec.body) {
            // The async module (and its own graph) evaluates through the batch machinery — the
            // deferring parent does NOT wait on it.
            self.start_evaluation_batch(key);
            return Ok(());
        }
        let deps = rec.dep_keys.clone();
        let deferred = rec.deferred_deps.clone();
        for dep in deps {
            if deferred.contains(&dep) {
                continue;
            }
            self.evaluate_async_subgraph(&dep, seen)?;
        }
        Ok(())
    }

    // --- Namespace exotic-object behaviour ----------------------------------------------------

    /// Whether `ptr` (an object pointer) is a module namespace exotic object. Asked on [[Get]]
    /// slow paths for every object, so an empty table answers without a probe.
    /// Whether no module namespace can exist: none here, and no other interpreter. Every
    /// property path asks, so the answer avoids any table probe or index lookup.
    #[inline(always)]
    fn no_namespaces(&self) -> bool {
        self.module_ns.is_empty() && self.single_interpreter()
    }

    #[inline(always)]
    pub(crate) fn is_namespace(&self, ptr: usize) -> bool {
        !self.no_namespaces() && self.namespace_owner(ptr).is_some()
    }

    fn namespace_owner(&self, ptr: usize) -> Option<crate::agent_access::RealmId> {
        self.metadata_owner(ptr, |interp, ptr| {
            !interp.module_ns.is_empty() && interp.module_ns.contains_key(&ptr)
        })
    }

    #[inline(always)]
    pub(crate) fn namespace_binding(&self, ptr: usize, key: &str) -> Option<NsBinding> {
        if self.no_namespaces() {
            return None;
        }
        self.namespace_binding_slow(ptr, key)
    }

    fn namespace_binding_slow(&self, ptr: usize, key: &str) -> Option<NsBinding> {
        if let Some(bindings) = self.module_ns.get(&ptr) {
            return bindings.get(key).cloned();
        }
        let owner =
            self.foreign_metadata_owner(ptr, |interp, ptr| interp.module_ns.contains_key(&ptr))?;
        self.with_realm_view(owner, |interp| {
            interp.module_ns.get(&ptr)?.get(key).cloned()
        })
    }

    #[inline(always)]
    pub(crate) fn is_deferred_namespace(&self, ptr: usize) -> bool {
        if self.deferred_ns.is_empty() && self.single_interpreter() {
            return false;
        }
        self.metadata_owner(ptr, |interp, ptr| {
            !interp.deferred_ns.is_empty() && interp.deferred_ns.contains_key(&ptr)
        })
        .is_some()
    }

    /// A module namespace's `[[GetOwnProperty]]` for a string key: `Some(property)` with the export's
    /// *current* value (writable, enumerable, non-configurable) if `key` is an exported name, or
    /// `Some(Err(ReferenceError))` if the underlying binding is still uninitialized. `None` means the
    /// key is not an export (the caller falls back to ordinary lookup — e.g. `@@toStringTag`).
    #[inline(always)]
    pub(crate) fn namespace_own_property(
        &mut self,
        ptr: usize,
        key: &str,
    ) -> Option<Result<Property, Abrupt>> {
        if self.no_namespaces() {
            return None;
        }
        self.namespace_own_property_slow(ptr, key)
    }

    fn namespace_own_property_slow(
        &mut self,
        ptr: usize,
        key: &str,
    ) -> Option<Result<Property, Abrupt>> {
        let binding = self.namespace_binding(ptr, key)?;
        let value = match binding {
            NsBinding::Live(env, local) => match self.get_var(&local, &env) {
                Ok(v) => v,
                Err(e) => return Some(Err(e)),
            },
            NsBinding::Static(v) => v,
        };
        Some(Ok(Property::data(value, true, true, false)))
    }

    fn module_runtime_origin(&self, key: &str) -> Option<crate::agent_control::RuntimeOrigin> {
        self.module_recs
            .get(key)
            .map(|record| record.origin.clone())
    }

    pub(crate) fn delegated_import(
        &mut self,
        specifier: &str,
        referrer: &str,
        authority: crate::agent_control::LoadAuthority,
    ) -> Value {
        let origin = self.new_referrer_record(
            None,
            Some(Rc::from(referrer)),
            authority,
            crate::agent_control::ReferrerKind::Realm,
        );
        self.with_runtime_origin(Some(origin), |this| {
            let promise = this.new_promise();
            this.dynamic_import_from(promise, specifier, None, false, referrer)
        })
    }

    /// `import(specifier)`: ask an asynchronous embedder first, then retain the legacy synchronous
    /// loader as a fallback for filesystem/test hosts. In either case the language operation
    /// returns its promise immediately; a browser host finishes it from a later networking task.
    pub(crate) fn dynamic_import(
        &mut self,
        specifier: &str,
        attr_type: Option<&str>,
        defer: bool,
        referrer: Option<Value>,
    ) -> Value {
        let promise = crate::rooting::Rooted::new(self.new_promise());
        let origin = crate::rooting::Rooted::new(
            self.active_runtime_origin()
                .unwrap_or_else(|| self.default_runtime_origin(None)),
        );
        let referrer = match origin.referrer.as_ref() {
            Some(referrer) => referrer.to_string(),
            None => match referrer.or(self.import_meta) {
                Some(meta) => match self.get_member_key(&meta, "url").map(|value| value.view()) {
                    Ok(ValueView::Str(value)) => value.to_string(),
                    _ => self.import_base.clone(),
                },
                None => self.import_base.clone(),
            },
        };
        let Some(source) = origin.owner.as_ref() else {
            let error = self.make_error("TypeError", "module source record is unavailable");
            self.reject_promise(&promise, error);
            return *promise;
        };
        let same_realm = source.target == self.realm_id
            && origin
                .realm
                .is_some_and(|realm| crate::value::Gc::ptr_eq(&realm, &self.global));
        if same_realm {
            self.in_source_record((*origin).clone(), |this| {
                this.dynamic_import_from(*promise, specifier, attr_type, defer, &referrer)
            })
        } else {
            self.import_from_source_owner(
                *promise,
                (*origin).clone(),
                specifier,
                attr_type,
                defer,
                &referrer,
            )
        }
    }

    /// A source is loaded in its actual interpreter/Realm, independent of the invocation
    /// Realm which owns the result capability. No copied namespace or ShadowRealm wrapper.
    fn import_from_source_owner(
        &mut self,
        promise: Value,
        origin: crate::agent_control::RuntimeOrigin,
        specifier: &str,
        attr_type: Option<&str>,
        defer: bool,
        referrer: &str,
    ) -> Value {
        let promise = crate::rooting::Rooted::new(promise);
        let origin = crate::rooting::Rooted::new(origin);
        let requester = self.realm_route();
        let realm = self.global;
        let context = self.host_job_context;
        let source = origin
            .owner
            .as_ref()
            .expect("validated source owner")
            .clone();
        let request = self.with_route(source.target, |owner| {
            owner.in_source_record((*origin).clone(), |owner| {
                let inner = owner.new_promise();
                owner.dynamic_import_from(inner, specifier, attr_type, defer, referrer)
            })
        });
        let request = crate::rooting::Rooted::new(request);
        let identity = promise
            .as_obj()
            .map(|owner| crate::value::Gc::as_ptr(&owner) as usize)
            .expect("import capability");
        self.routed_imports.insert(
            &self.gc_heap,
            identity,
            crate::agent_control::RoutedImport {
                requester: requester.clone(),
                requester_realm: realm,
                context,
                authority: origin.authority,
                source: source.clone(),
                request: *request,
                mode: crate::agent_control::ImportMode::Namespace,
                origin: Some((*origin).clone()),
            },
        );
        let fulfilled = crate::interpreter::JobCallback {
            internal: crate::interpreter::InternalJob::RoutedImportFulfilled {
                requester: requester.target,
                realm: crate::value::Gc::as_ptr(&realm) as usize,
                context,
            },
            ..self.make_job_callback(*promise)
        };
        let rejected = crate::interpreter::JobCallback {
            internal: crate::interpreter::InternalJob::RoutedImportRejected {
                requester: requester.target,
                realm: crate::value::Gc::as_ptr(&realm) as usize,
                context,
            },
            ..self.make_job_callback(*promise)
        };
        let handlers = crate::rooting::Rooted::new((fulfilled, rejected));
        self.with_route(source.target, |owner| {
            owner.perform_promise_then(
                &request,
                handlers.0.clone(),
                handlers.1.clone(),
                Value::Undefined,
            );
        });
        *promise
    }

    pub(crate) fn in_source_record<R: crate::gc_trace::GcTrace + 'static>(
        &mut self,
        origin: crate::agent_control::RuntimeOrigin,
        operation: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let origin = crate::rooting::Rooted::new(origin);
        assert_eq!(
            origin.owner.as_ref().expect("source owner").target,
            self.realm_id
        );
        let global = origin.realm.expect("source Realm");
        let key = crate::value::Gc::as_ptr(&global) as usize;
        let run = |this: &mut Self| {
            this.with_settings_context(origin.host_context, |this| {
                this.with_runtime_origin(Some((*origin).clone()), operation)
            })
        };
        if crate::value::Gc::ptr_eq(&self.global, &global) {
            run(self)
        } else {
            let state = self
                .realms
                .get(&key)
                .expect("retained source Realm")
                .snapshot_clone();
            self.with_realm_snapshot(key, state, run)
        }
    }

    fn cached_source_request(
        &self,
        origin: &crate::agent_control::RuntimeOrigin,
        request: &crate::agent_control::LoadedRequest,
    ) -> Option<String> {
        if let Some(key) = origin.loaded.borrow().get(request) {
            return Some(key.clone());
        }
        if let crate::agent_control::ReferrerKind::Module(key) = &origin.kind {
            // Static import and ordinary import() from this very same Module Record must
            // resolve the same request, regardless of the caller's Realm or loader changes.
            return self
                .module_recs
                .get(key)?
                .resolved
                .get(&dep_map_key(
                    &request.specifier,
                    request.attr_type.as_deref(),
                ))
                .cloned();
        }
        None
    }

    /// HostLoadImportedModule for `import()` from `referrer` (a module URL or a script's base),
    /// settling `promise`.
    fn dynamic_import_from(
        &mut self,
        promise: Value,
        specifier: &str,
        attr_type: Option<&str>,
        defer: bool,
        referrer: &str,
    ) -> Value {
        let origin = self
            .active_runtime_origin()
            .unwrap_or_else(|| self.default_runtime_origin(None));
        let request = crate::agent_control::LoadedRequest {
            specifier: specifier.to_string(),
            attr_type: attr_type.map(str::to_string),
            defer,
        };
        let authority = origin.authority;
        let Some(authority_route) = self.authority_route(authority) else {
            let reason = self.make_error("TypeError", "module load authority has retired");
            self.reject_promise(&promise, reason);
            return promise;
        };
        let authority_route = crate::rooting::Rooted::new(authority_route);
        if let Some(key) = self.cached_source_request(&origin, &request) {
            self.finish_dynamic_import(promise, attr_type, defer, Ok(key));
            return promise;
        }
        if let Some(loader) = self.dynamic_module_loader.clone() {
            let route = self.realm_route();
            let request_id = {
                let mut work = self.gc_heap.agent.work.borrow_mut();
                let id = work.next_import;
                work.next_import = id
                    .checked_add(1)
                    .expect("Agent import request identities exhausted");
                // Publish before the host callback: a host may reenter/collect or complete a
                // request synchronously. Accepted external work explicitly owns this path.
                work.imports.insert(
                    id,
                    crate::agent_control::Routed {
                        route,
                        payload: PendingDynamicImport {
                            promise,
                            specifier: specifier.to_string(),
                            attr_type: attr_type.map(str::to_string),
                            defer,
                            authority,
                            authority_route: (*authority_route).clone(),
                            origin: origin.clone(),
                        },
                    },
                );
                id
            };
            let accepted = self.with_host_callback(|i| {
                loader(
                    i.op_state(),
                    DynamicImport {
                        id: request_id,
                        context: authority.context,
                        specifier,
                        referrer,
                        module_type: attr_type,
                        #[cfg(feature = "embed")]
                        metadata: origin.metadata.as_ref(),
                    },
                )
            });
            if accepted == ImportAction::Pending {
                return promise;
            }
            if self
                .gc_heap
                .agent
                .work
                .borrow_mut()
                .imports
                .remove(&request_id)
                .is_none()
            {
                // A synchronous completion already consumed the request. Never fetch twice.
                return promise;
            }
            #[cfg(feature = "embed")]
            if accepted == ImportAction::Reject {
                // HTML HostLoadImportedModule and ECMA-262 ContinueDynamicImport:
                // resolution errors reject the capability in this job. Promise
                // reactions remain microtasks.
                let error = self.make_error("TypeError", "Invalid module request");
                self.reject_promise(&promise, error);
                return promise;
            }
        }
        let result = (|| {
            let scoped_referrer = authority_module_key(self.realm_id, authority, referrer);
            let (canon, src) = self.fetch_module(specifier, &scoped_referrer, attr_type)?;
            let canon = typed_module_key(canon, attr_type);
            self.load_requested_modules(&canon, Some(src))?;
            self.link_module(&canon)?;
            Ok(canon)
        })();
        if let Ok(key) = &result {
            origin.loaded.borrow_mut().insert(request, key.clone());
        }
        self.finish_dynamic_import(promise, attr_type, defer, result);
        promise
    }

    /// Finish one asynchronous HostLoadImportedModule operation. Returning false means the id was
    /// unknown or already completed; otherwise the associated import promise is resolved/rejected
    /// using the same link/evaluate path as the synchronous loader.
    pub(crate) fn finish_dynamic_module_load(
        &mut self,
        request_id: u64,
        result: Option<std::borrow::Cow<'_, FetchedModule>>,
    ) -> bool {
        self.with_pending_module_load(request_id, |target, pending| {
            target.finish_routed_dynamic_import(pending, result);
        })
    }

    /// A failure of the static request list belongs to that graph, unlike
    /// an individual fetch failure or an unsuccessful Link operation.
    pub(crate) fn reject_dynamic_module_graph(
        &mut self,
        requests: &[u64],
        kind: &str,
        message: &str,
    ) {
        let mut failure = None;
        for &id in requests {
            self.with_pending_module_load(id, |target, pending| {
                let owner = (pending.authority, target.realm_id);
                if !matches!(&failure, Some((previous, _)) if *previous == owner) {
                    let error = target.make_error(kind, message);
                    failure = Some((owner, crate::rooting::Rooted::new(error)));
                }
                let (_, error) = failure.as_ref().unwrap();
                target.reject_promise(&pending.promise, **error);
            });
        }
    }

    fn with_pending_module_load(
        &mut self,
        request_id: u64,
        finish: impl FnOnce(&mut Self, &PendingDynamicImport),
    ) -> bool {
        let pending = self
            .gc_heap
            .agent
            .work
            .borrow_mut()
            .imports
            .remove(&request_id);
        let Some(pending) = pending else {
            return false;
        };
        let pending = crate::rooting::Rooted::new(pending);
        if !self.authority_is_live(pending.payload.authority) {
            return false;
        }
        self.with_route(pending.route.target, |target| {
            target.with_author_entry(|target| {
                target.in_source_record(pending.payload.origin.clone(), |target| {
                    finish(target, &pending.payload)
                });
            })
        });
        true
    }

    fn finish_routed_dynamic_import(
        &mut self,
        pending: &PendingDynamicImport,
        result: Option<std::borrow::Cow<'_, FetchedModule>>,
    ) {
        let request = crate::agent_control::LoadedRequest {
            specifier: pending.specifier.clone(),
            attr_type: pending.attr_type.clone(),
            defer: pending.defer,
        };
        // Multiple accepted loads may finish in either order. The first successful normal
        // load fixes this exact referrer/request's ModuleRecord, not just its public URL.
        let result = if let Some(key) = self.cached_source_request(&pending.origin, &request) {
            Ok(key)
        } else {
            match result {
                Some(loaded) => {
                    let canon =
                        authority_module_key(self.realm_id, pending.authority, &loaded.request_url);
                    let canon = typed_module_key(canon, pending.attr_type.as_deref());
                    // A concurrent import can share this response. Only
                    // the first registration needs the actual source bytes.
                    let registered = if self.module_recs.contains_key(&canon) {
                        Ok(())
                    } else {
                        let source = self
                            .typed_module_source(loaded.into_owned(), pending.attr_type.as_deref());
                        self.load_requested_modules(&canon, Some(source))
                    };
                    registered
                        .and_then(|()| self.link_module(&canon))
                        .map(|()| canon)
                }
                None => Err(self.throw(
                    "TypeError",
                    format!("module not found: {}", pending.specifier),
                )),
            }
        };
        if let Ok(key) = &result {
            pending
                .origin
                .loaded
                .borrow_mut()
                .insert(request, key.clone());
        }
        self.finish_dynamic_import(
            pending.promise,
            pending.attr_type.as_deref(),
            pending.defer,
            result,
        );
    }

    fn finish_dynamic_import(
        &mut self,
        promise: Value,
        _attr_type: Option<&str>,
        defer: bool,
        result: Result<String, Abrupt>,
    ) {
        match result {
            Ok(canon) if defer => {
                // import.defer: link only; resolve with the (shared) deferred namespace. The
                // async subgraph still evaluates eagerly.
                let r = self.evaluate_async_subgraph(&canon, &mut Vec::new());
                match r {
                    Ok(()) => {
                        let dns = self.make_deferred_ns(&canon);
                        self.resolve_promise(&promise, dns);
                    }
                    Err(e) => {
                        let reason = crate::interpreter::abrupt_value(e);
                        self.reject_promise(&promise, reason);
                    }
                }
            }
            Ok(canon) => {
                // Evaluation may suspend at a top-level await: chain the import promise onto the
                // module's evaluation promise, resolving with the namespace.
                let top = self.evaluate_module_dynamic(&canon);
                let ns = self.module_recs[&canon].ns;
                let on_f = make_bound_len(self, dynamic_import_fulfil, vec![promise, ns], 1.0);
                let on_r = make_bound_len(self, dynamic_import_reject, vec![promise], 1.0);
                self.promise_then(&top, on_f, on_r);
            }
            Err(e) => {
                let reason = crate::interpreter::abrupt_value(e);
                self.reject_promise(&promise, reason);
            }
        }
    }

    /// Evaluate a dynamically-imported module, returning a promise that settles when its body
    /// (which may use top-level await) completes. Dependencies evaluate synchronously first; the
    /// module's own body runs in a coroutine so a top-level await parks it.
    fn evaluate_module_dynamic(&mut self, key: &str) -> Value {
        // ECMA-262 §16.2.1.6.1.3 Evaluate: once a cyclic module is evaluating-async or
        // evaluated, evaluation is redirected to its [[CycleRoot]] before consulting
        // [[TopLevelCapability]] or [[EvaluationError]]. A fulfilled member of a subsequently
        // errored async cycle must therefore observe the root's recorded error, not its own
        // already-fulfilled per-module promise.
        let evaluation_key = {
            let rec = &self.module_recs[key];
            if (rec.started || rec.evaluated || rec.evaluating) && rec.cycle_root.is_some() {
                rec.cycle_root.clone().unwrap()
            } else {
                key.to_string()
            }
        };
        let key = evaluation_key.as_str();
        let (top, err, settled) = {
            let rec = &self.module_recs[key];
            (
                rec.top_promise,
                rec.eval_error,
                rec.evaluated || rec.evaluating,
            )
        };
        // An existing top promise means the module belongs to an in-flight batch (or already
        // finished): the batch's DFS will execute it in order, so wait rather than preempt.
        if let Some(top) = top {
            return top;
        }
        if let Some(err) = err {
            let p = self.new_evaluation_promise();
            self.reject_promise(&p, err);
            return p;
        }
        if settled {
            let p = self.new_evaluation_promise();
            self.resolve_promise(&p, Value::Undefined);
            return p;
        }
        // Same batch machinery as a top-level Evaluate(): pre-create the graph's promises and
        // run InnerModuleEvaluation (awaits park; siblings continue; ancestors cascade).
        self.start_evaluation_batch(key);
        self.module_recs[key].top_promise.unwrap_or_else(|| {
            let p = self.new_evaluation_promise();
            match self.module_recs[key].eval_error {
                Some(e) => self.reject_promise(&p, e),
                None => self.resolve_promise(&p, Value::Undefined),
            }
            p
        })
    }

    /// Record a dynamically-evaluated module's completion (run from inside its coroutine).
    fn finish_dynamic_module(&mut self, key: &str, error: Option<Value>) {
        match error {
            None => {
                if let Some(rec) = self.module_recs.get_mut(key) {
                    rec.evaluated = true;
                    rec.evaluating = false;
                }
                // The module's own promise settles first (the coroutine driver resolves it when
                // this returns), then ancestors execute in [[AsyncEvaluationOrder]].
                self.async_module_fulfilled(key);
            }
            Some(err) => {
                if let Some(rec) = self.module_recs.get_mut(key) {
                    rec.evaluated = false; // async_module_rejected records the error
                }
                self.async_module_rejected(key, err);
            }
        }
    }
}

/// Whether two export resolutions denote the same binding (so a name re-exported by two star paths
/// is not ambiguous).
fn same_binding(a: &Resolution, b: &Resolution) -> bool {
    match (a, b) {
        (Resolution::Local(e1, l1), Resolution::Local(e2, l2)) => Env::ptr_eq(e1, e2) && l1 == l2,
        (Resolution::Ns(v1), Resolution::Ns(v2)) => match (v1.view(), v2.view()) {
            (ValueView::Obj(o1), ValueView::Obj(o2)) => crate::value::Gc::ptr_eq(&o1, &o2),
            _ => false,
        },
        (Resolution::DeferNs(d1), Resolution::DeferNs(d2)) => d1 == d2,
        _ => false,
    }
}

/// The `resolved`-map key for a dependency: the plain specifier, or — for an attribute import
/// (`with { type: ... }`) — the specifier qualified by the type, so the same file imported both
/// ways in one module resolves to two distinct records. NUL never appears in real specifiers.
pub(crate) fn dep_map_key(spec: &str, attr: Option<&str>) -> String {
    match attr {
        Some(t) => format!("{spec}\u{0000}{t}"),
        _ => spec.to_string(),
    }
}

/// ECMA-262 ModuleRequests. A re-export carries its own WithClause,
/// including for namespace exports. Only import defer can defer a request.
pub(crate) fn static_request(stmt: &Stmt) -> Option<(&str, &ImportAttributes, bool)> {
    match stmt {
        Stmt::Import(decl) => Some((
            &decl.source,
            &decl.attributes,
            !decl.specs.is_empty()
                && decl
                    .specs
                    .iter()
                    .all(|s| matches!(s, ImportSpec::DeferNamespace(_))),
        )),
        Stmt::ExportNamed {
            source: Some(source),
            attributes,
            ..
        }
        | Stmt::ExportAll {
            source, attributes, ..
        } => Some((source, attributes, false)),
        _ => None,
    }
}

/// Reaction for a dynamic import: the module evaluated — resolve the import promise (`args[0]`)
/// with the namespace (`args[1]`).
fn dynamic_import_fulfil(i: &mut Interp, _t: Value, args: &[Value]) -> Result<Value, Value> {
    let p = args.first().cloned().unwrap_or(Value::Undefined);
    let ns = args.get(1).cloned().unwrap_or(Value::Undefined);
    i.resolve_promise(&p, ns);
    Ok(Value::Undefined)
}

/// Reaction for a dynamic import: evaluation failed — reject the import promise (`args[0]`) with
/// the reason (`args[1]`).
fn dynamic_import_reject(i: &mut Interp, _t: Value, args: &[Value]) -> Result<Value, Value> {
    let p = args.first().cloned().unwrap_or(Value::Undefined);
    let reason = args.get(1).cloned().unwrap_or(Value::Undefined);
    i.reject_promise(&p, reason);
    Ok(Value::Undefined)
}

/// What a host loaded for one module request.
pub(crate) enum ModuleSource {
    /// ECMAScript source text: a Source Text Module Record.
    Source {
        text: String,
        // HTML #fetch-a-single-module-script uses the response URL as the base.
        response_url: Option<String>,
    },
    /// The contents of a `with { type: ... }` import, which becomes a Synthetic Module Record.
    Synthetic(SyntheticContents),
}

/// The loaded contents of a synthetic module, by its `type` attribute.
pub(crate) enum SyntheticContents {
    #[cfg(feature = "embed")]
    Host(crate::embed::NativeFn, String),
    /// `json`: JSON text, parsed by ParseJSONModule.
    Json {
        text: String,
        response_url: Option<String>,
    },
    /// `text`: exported as a String.
    Text(String),
    /// `bytes`: the file decoded latin-1 style (one char per byte) by the host.
    Bytes(String),
}

impl Interp {
    /// The module a `with { type: ... }` import loads from `text`: a synthetic
    /// module, or ordinary source text for an unknown type.
    fn typed_module_source(&self, loaded: FetchedModule, attr_type: Option<&str>) -> ModuleSource {
        let FetchedModule {
            source: text,
            response_url,
            ..
        } = loaded;
        ModuleSource::Synthetic(match attr_type {
            Some("json") => SyntheticContents::Json { text, response_url },
            Some("text") => SyntheticContents::Text(text),
            Some("bytes") => SyntheticContents::Bytes(text),
            #[cfg(feature = "embed")]
            Some(kind) => {
                let Some(factory) = self
                    .host::<SyntheticFactories>()
                    .and_then(|factories| factories.0.get(kind))
                    .copied()
                else {
                    return ModuleSource::Source { text, response_url };
                };
                SyntheticContents::Host(factory, text)
            }

            _ => return ModuleSource::Source { text, response_url },
        })
    }
    /// The default export of a synthetic module, made from the current Realm's intrinsics
    /// without running author code (ECMA-262 CreateDefaultExportSyntheticModule): a page that
    /// replaces `JSON.parse` or `Uint8Array` cannot change what a JSON or bytes import produces.
    fn synthetic_default_export(
        &mut self,
        key: &str,
        contents: SyntheticContents,
    ) -> Result<Value, Abrupt> {
        match contents {
            #[cfg(feature = "embed")]
            SyntheticContents::Host(factory, text) => {
                let source = Value::from_string(text);
                self.with_host_callback(|interp| {
                    crate::scope::invoke_native(factory, interp, Value::Undefined, &[source])
                })
                .map_err(Abrupt::Throw)
            }
            // ParseJSONModule: ParseJSON of the source text, which is host text.
            SyntheticContents::Json { text, response_url } => {
                // HTML #creating-a-json-module-script and #extract-error.
                // Report the fetched file, including the final redirect, and
                // share its parse error with other importers of this record.
                let url = response_url
                    .as_deref()
                    .unwrap_or_else(|| module_map_url(key));
                if let Some(prepared @ PreparedModule::Error { error, .. }) =
                    self.prepared_modules.get(key)
                {
                    if prepared.matches(&text, Some(url)) {
                        return Err(Abrupt::Throw(*error));
                    }
                }
                let input = crate::jstr::from_text(&text);
                match crate::builtins::parse_json(self, &input) {
                    Ok(value) => Ok(value),
                    Err((error, offset)) => {
                        let origin =
                            crate::stack_trace::SourceOrigin::at_character(url, &input, offset);
                        self.place_parse_error(error, &origin);
                        #[cfg(feature = "embed")]
                        if self.host::<ImportMetaHook>().is_some()
                            && self.room_for_preparation(text.len())
                        {
                            self.prepared_modules.insert(
                                key.to_owned(),
                                PreparedModule::Error {
                                    text,
                                    response_url: url.to_owned(),
                                    error,
                                },
                            );
                        }
                        Err(Abrupt::Throw(error))
                    }
                }
            }
            SyntheticContents::Text(text) => Ok(Value::from_string(text)),
            SyntheticContents::Bytes(text) => {
                // The host decodes a binary file latin-1 style (char == byte); text holding a
                // wider character came from a UTF-8 decoding, which re-encodes to its bytes.
                let bytes = if text.chars().all(|c| (c as u32) < 0x100) {
                    text.chars().map(|c| c as u8).collect()
                } else {
                    text.into_bytes()
                };
                Ok(crate::builtins::immutable_uint8_array(self, bytes))
            }
        }
    }
}

/// ECMA-262 ParseModule's [[HasTLA]]: whether the body Contains `await` (an Await expression, a
/// for-await head or an `await using` declaration), including class heritage, computed names and
/// binding-pattern defaults but no function or arrow body. Such a module runs as a VM coroutine;
/// a module without one runs to completion synchronously (also the `import defer` test).
pub(crate) fn body_has_tla(body: &[Stmt]) -> bool {
    use crate::ast::{ArrayPatElem, DeclKind, ForInit, Pattern, PropKey};
    use crate::eval::expr_has_own_suspension as expr;
    fn pattern(p: &Pattern) -> bool {
        match p {
            Pattern::Ident(_) => false,
            Pattern::Array(elements) => elements.iter().any(|element| match element {
                ArrayPatElem::Hole => false,
                ArrayPatElem::Elem {
                    pattern: p,
                    default,
                } => pattern(p) || default.as_ref().is_some_and(expr),
                ArrayPatElem::Rest(p) => pattern(p),
            }),
            Pattern::Object(object) => object.props.iter().any(|prop| {
                matches!(&prop.key, PropKey::Computed(key) if expr(key))
                    || pattern(&prop.value)
                    || prop.default.as_ref().is_some_and(expr)
            }),
            Pattern::Member(target) => expr(target),
        }
    }
    fn declarations(kind: &DeclKind, decls: &[(Pattern, Option<Expr>)]) -> bool {
        matches!(kind, DeclKind::AwaitUsing)
            || decls
                .iter()
                .any(|(p, init)| pattern(p) || init.as_ref().is_some_and(expr))
    }
    fn stmt(s: &Stmt) -> bool {
        if crate::interpreter::ast_stack_low() {
            return crate::interpreter::with_ast_stack(|| stmt(s));
        }
        match s {
            Stmt::Expr(e) | Stmt::Throw(e) => expr(e),
            Stmt::Return(v) => v.as_ref().is_some_and(expr),
            Stmt::VarDecl { kind, decls } => declarations(kind, decls),
            Stmt::ClassDecl(class) => expr(&Expr::Class(class.clone())),
            Stmt::If { test, cons, alt } => {
                expr(test) || stmt(cons) || alt.as_ref().is_some_and(|a| stmt(a))
            }
            Stmt::Block(b) => b.iter().any(stmt),
            Stmt::While { test, body } | Stmt::DoWhile { body, test } => expr(test) || stmt(body),
            Stmt::For {
                init,
                test,
                update,
                body,
            } => {
                init.as_ref().is_some_and(|i| match i.as_ref() {
                    ForInit::VarDecl { kind, decls } => declarations(kind, decls),
                    ForInit::Expr(e) => expr(e),
                }) || test.as_ref().is_some_and(expr)
                    || update.as_ref().is_some_and(expr)
                    || stmt(body)
            }
            Stmt::ForInOf {
                decl,
                left,
                right,
                is_await,
                body,
                ..
            } => {
                *is_await
                    || matches!(decl, Some(DeclKind::AwaitUsing))
                    || pattern(left)
                    || expr(right)
                    || stmt(body)
            }
            Stmt::Try {
                block,
                handler,
                finalizer,
            } => {
                block.iter().any(stmt)
                    || handler.as_ref().is_some_and(|(parameter, h)| {
                        parameter.as_ref().is_some_and(pattern) || h.iter().any(stmt)
                    })
                    || finalizer.as_ref().is_some_and(|f| f.iter().any(stmt))
            }
            Stmt::Switch { disc, cases } => {
                expr(disc)
                    || cases
                        .iter()
                        .any(|c| c.test.as_ref().is_some_and(expr) || c.body.iter().any(stmt))
            }
            Stmt::Labeled { body, .. } => stmt(body),
            Stmt::With { obj, body } => expr(obj) || stmt(body),
            Stmt::ExportDefault(inner) | Stmt::ExportDecl(inner) => stmt(inner),
            Stmt::FuncDecl(_)
            | Stmt::Break(_)
            | Stmt::Continue(_)
            | Stmt::Empty
            | Stmt::Debugger
            | Stmt::Import(_)
            | Stmt::ExportNamed { .. }
            | Stmt::ExportAll { .. } => false,
        }
    }
    body.iter().any(stmt)
}

/// A module's parsed export/import tables.
struct ExportTables {
    local_exports: HashMap<String, String>,
    imports: HashMap<String, ImportOrigin>,
    indirect: HashMap<String, (String, String)>,
    star_as: HashMap<String, String>,
    stars: Vec<String>,
}

/// Build a module's export/import tables from its parsed body and resolved module requests.
fn build_export_tables(body: &[Stmt], resolved: &HashMap<String, String>) -> ExportTables {
    let mut local_exports: HashMap<String, String> = HashMap::new();
    let mut imports: HashMap<String, ImportOrigin> = HashMap::new();
    let mut indirect: HashMap<String, (String, String)> = HashMap::new();
    let mut star_as: HashMap<String, String> = HashMap::new();
    let mut stars: Vec<String> = Vec::new();
    let key_of = |src: &str| {
        resolved
            .get(src)
            .cloned()
            .unwrap_or_else(|| src.to_string())
    };

    for stmt in body {
        match stmt {
            Stmt::Import(decl) => {
                // ECMA-262 ParseModule preserves the full ModuleRequest when re-exporting
                // an imported local. GetImportedModule matches the specifier and attributes.
                let dep = key_of(&dep_map_key(&decl.source, decl.attributes.module_type()));
                for spec in &decl.specs {
                    match spec {
                        ImportSpec::Namespace(local) => {
                            imports.insert(local.clone(), ImportOrigin::Namespace(dep.clone()));
                        }
                        ImportSpec::DeferNamespace(local) => {
                            imports
                                .insert(local.clone(), ImportOrigin::DeferNamespace(dep.clone()));
                        }
                        ImportSpec::Source(local) => {
                            imports.insert(
                                local.clone(),
                                ImportOrigin::Named(dep.clone(), "~source~".to_string()),
                            );
                        }
                        ImportSpec::Default(local) => {
                            imports.insert(
                                local.clone(),
                                ImportOrigin::Named(dep.clone(), "default".to_string()),
                            );
                        }
                        ImportSpec::Named { imported, local } => {
                            imports.insert(
                                local.clone(),
                                ImportOrigin::Named(dep.clone(), imported.clone()),
                            );
                        }
                    }
                }
            }
            Stmt::ExportDecl(inner) => {
                for name in exported_decl_names(inner) {
                    local_exports.insert(name.clone(), name);
                }
            }
            Stmt::ExportDefault(inner) => {
                let local = match &**inner {
                    Stmt::FuncDecl(f) if f.name.is_some() => f.name.clone().unwrap(),
                    Stmt::ClassDecl(c) if c.name.is_some() => c.name.clone().unwrap(),
                    _ => "*default*".to_string(),
                };
                local_exports.insert("default".to_string(), local);
            }
            Stmt::ExportNamed {
                specs,
                source,
                attributes,
            } => {
                for spec in specs {
                    match source {
                        Some(src) => {
                            indirect.insert(
                                spec.exported.clone(),
                                (
                                    key_of(&dep_map_key(src, attributes.module_type())),
                                    spec.local.clone(),
                                ),
                            );
                        }
                        None => {
                            local_exports.insert(spec.exported.clone(), spec.local.clone());
                        }
                    }
                }
            }
            Stmt::ExportAll {
                source,
                exported,
                attributes,
            } => match exported {
                Some(name) => {
                    star_as.insert(
                        name.clone(),
                        key_of(&dep_map_key(source, attributes.module_type())),
                    );
                }
                None => stars.push(key_of(&dep_map_key(source, attributes.module_type()))),
            },
            _ => {}
        }
    }
    ExportTables {
        local_exports,
        imports,
        indirect,
        star_as,
        stars,
    }
}

/// Names introduced by an `export <decl>` statement's inner declaration.
fn exported_decl_names(inner: &Stmt) -> Vec<String> {
    match inner {
        Stmt::VarDecl { decls, .. } => {
            let mut out = Vec::new();
            for (pat, _) in decls {
                crate::interpreter::pattern_idents(pat, &mut out);
            }
            out
        }
        Stmt::FuncDecl(f) => f.name.clone().into_iter().collect(),
        Stmt::ClassDecl(c) => c.name.clone().into_iter().collect(),
        _ => Vec::new(),
    }
}

impl crate::gc_trace::GcTrace for ModuleCoro {
    fn trace_gc(&self, sink: &mut dyn crate::gc_trace::GcSink) {
        let Self { body, key: _ } = self;
        crate::gc_trace::GcTrace::trace_gc(body, sink);
    }
}

impl crate::gc_trace::GcTrace for ModuleRec {
    fn trace_gc(&self, sink: &mut dyn crate::gc_trace::GcSink) {
        let Self {
            body: _,
            source: _,
            origin,
            env,
            ns,
            meta,
            dep_keys: _,
            resolved: _,
            local_exports: _,
            imports: _,
            indirect: _,
            star_as: _,
            stars: _,
            linked: _,
            evaluated: _,
            evaluating: _,
            eval_error,
            deferred_deps: _,
            top_promise,
            started: _,
            pending_async: _,
            async_order: _,
            async_parents: _,
            dfs_index: _,
            dfs_anc: _,
            on_stack: _,
            cycle_root: _,
        } = self;
        origin.trace_gc(sink);
        env.trace_gc(sink);
        ns.trace_gc(sink);
        meta.trace_gc(sink);
        eval_error.trace_gc(sink);
        top_promise.trace_gc(sink);
    }
}

impl crate::gc_trace::GcTrace for PendingDynamicImport {
    fn trace_gc(&self, sink: &mut dyn crate::gc_trace::GcSink) {
        let Self {
            promise,
            specifier: _,
            attr_type: _,
            defer: _,
            authority: _,
            authority_route,
            origin,
        } = self;
        crate::gc_trace::GcTrace::trace_gc(promise, sink);
        crate::gc_trace::GcTrace::trace_gc(authority_route, sink);
        crate::gc_trace::GcTrace::trace_gc(origin, sink);
    }
}
