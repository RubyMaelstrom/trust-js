//! The tier's summary of a chunk's feedback (the plan's Design point 3 and the Stage 1 record's
//! front end): one view of the read API (`crate::feedback::read`) per pc, so that the builder
//! reads only this snapshot and the chunk's immutable operations, as V8's ProcessedFeedback,
//! JSC's status objects and SpiderMonkey's WarpSnapshot serve their builders. The views hold
//! process shape ids and cell addresses; nothing is interned.
//!
//! In two parts (P3 stage 2, step 16), as SpiderMonkey's main-thread oracle copies a Baseline
//! IC's stub data, sparsely, "to protect against the stub being unlinked or mutated"
//! (jit/WarpOracle.cpp:310-336, 1333-1352) and WarpBuilder interprets it off thread: when a
//! compile starts, the main thread takes the raw copy ([`Raw`]: each feedback-bearing site's
//! words, `bytecode::feedback_read::FeedbackCopy`, the property caches' ways in the frozen view's
//! one read, which its templates read too; the free names' views, which read the realm; the exit
//! profile), and the compile's thread decodes the per-pc views from it ([`Snapshot::decode`]) by
//! the decode the live chunk's views come from (`bytecode::feedback_read::site_view`, generic
//! over its source), so that the two cannot differ (debug builds compare them at every compile:
//! [`check_decode`]).
//!
//! A transformed chunk (a second stage, its hot callees spliced in) keeps its own property and
//! call caches, which the second stage seeded from the first stage and goes on filling, but its
//! value and element records are its baseline sites' (W4 step 7: its own record words only
//! filter what it forwards): the snapshot reads those through the chunk's record map.
//!
//! The evidence that code ran comes from named and call sites only: their first execution fills a
//! way or sets the generic or megamorphic mark, and a second stage's seeded caches count. Value
//! and element records are no evidence, since in-line hits record nothing (rule U), but for
//! template code's element hits with the tier on (P3 stage 3, rule U's record filling: the
//! last-seen receivers merged at the copy and at each fingerprint), which leaves an element site
//! that ran in a form that does not record (a loop chain's) with an empty record still.
//!
//! A free name's site (stage 2, step 4) has a view of its own ([`NameView`]): its static address,
//! or its name cache's class, a global property resolved again in the realm's global object as
//! V8's broker reads a property cell and Warp's oracle a stub. An empty cache is evidence that the
//! site never ran, and the refused-fill mark (`bytecode::REFUSED_NAME_IC`) that it ran; a static
//! address is none, since the templates' static reads fill no cache.
//!
//! The exit profile (stage 2; `opt::profile`) joins the feedback as each pc's declined reasons:
//! the chunk's own sites at the pc and those of the baseline site its record map names, a value
//! or coverage site from any inline kind and a named or call site only from a site of the pc's
//! own kind (spliced or not), as JSC's parser takes its decisions' exit sites at any inline kind
//! and its IC statuses' at the matching one (bytecode/DFGExitProfile.h:195-232,
//! GetByStatus.cpp:462-475, CallLinkStatus.cpp:116-119).

use super::ir::{ExitReason, GENERIC_INELIGIBLE};
use super::profile::ChunkProfile;
use super::view::FrozenChunk;
#[cfg(any(test, debug_assertions))]
use crate::bytecode::feedback_read::LiveAt;
use crate::bytecode::feedback_read::{self, CopiedWords, FeedbackCopy, FeedbackWords};
use crate::bytecode::{Chunk, NameIc, Op, StaticName};
use crate::feedback::{CallState, NamedView, RecordMap, SiteView, ValuesView};
use crate::interpreter::{Env, Interp};

/// Whether a pc's feedback shows that its operation ran.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ran {
    /// The feedback says nothing either way: an operation without a property or call cache, or a
    /// `length` read without a way (a String's length is read by its tag and fills none).
    Unknown,
    /// A named site with a filled way or its generic mark, or a call site that is not empty.
    Yes,
    /// A named or call site holding neither: it never ran.
    No,
}

/// The per-pc feedback one compile reads (see the module's doc).
#[derive(Debug, PartialEq)]
pub(crate) struct Snapshot {
    views: Box<[SiteView]>,
    ran: Box<[Ran]>,
    /// Each pc's declined reasons (bits by discriminant) and, for WrongShape, the most shapes a
    /// discarded check there expected, for WrongName the proof byte a discarded check there
    /// expected, for NotNumber at a bitwise operation whether its oddball truncation exited
    /// (TRUNCATION_EXIT); empty where no chunk the compile reads has exit sites.
    declined: Box<[(u32, u8)]>,
    /// Some pc of `declined` holds Generic (P3 stage 3 step L5), so that the builder's test of
    /// each operation for it is one load where none does (nearly every compile).
    generic: bool,
    /// Some pc of `declined` holds a reason whose held exit makes its site Generic (not
    /// GENERIC_INELIGIBLE's), so that the builder keeps flags by frame state only then.
    may_hold: bool,
    /// Each free-name site's view (see [`NameView`]); empty for a chunk without one.
    names: Box<[NameView]>,
    /// The creation ways' chains (see [`CreationChain`]), by pc, ascending; empty where no
    /// creation way's prototype is alive or the snapshot read no realm.
    chains: Box<[(u32, Box<[CreationChain]>)]>,
    /// The InstanceOf sites' cells (see [`InstanceOfView`]), by pc, ascending.
    instance_ofs: Box<[(u32, InstanceOfView)]>,
    /// The intrinsic typed-array getter each named read of `length`, `byteLength` or
    /// `byteOffset` reaches through its typed-array accessor ways, by pc, ascending (see
    /// [`Snapshot::typed_getter`]); empty where the snapshot read no realm.
    typed_getters: Box<[(u32, crate::builtins::TaAccessor)]>,
    /// An embedder had observed some buffer of the realm's Agent (the protector, see
    /// [`Snapshot::buffers_observed`]).
    buffers_observed: bool,
}

/// An InstanceOf site's cell as the first stage filled it (P3 stage 3, graph piece 3): the
/// right-hand side's shape (a plain constructor of a cacheable shape whose [[Prototype]] was the
/// realm's Function.prototype and which held no own @@hasInstance), its `prototype` data slot
/// (location and slot, a named way's encoding), and the cell's generic mark (IC_MID_GENERIC: some
/// execution's right-hand side failed a filled cell's guards). Eval.rs `Interp::instanceof_ic`
/// fills it; SpiderMonkey's InstanceOf stub holds the same facts (jit/CacheIR.cpp:5753-5842).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InstanceOfView {
    pub(crate) shape: u32,
    pub(crate) location: u16,
    pub(crate) slot: u32,
    pub(crate) generic: bool,
}

/// The filled InstanceOf cells of `chunk`'s operations (main thread).
fn instance_ofs(chunk: &Chunk, ops: &[Op], out: &mut Vec<(u32, InstanceOfView)>) {
    out.clear();
    for (pc, op) in ops.iter().enumerate() {
        let Op::InstanceOf(cache) = *op else {
            continue;
        };
        // A transformed (spliced) chunk's site reads its baseline's cell through the record map,
        // as its value and element sites read their baselines' records (copy_feedback_into).
        let mapped = chunk
            .feedback_vector()
            .record_map()
            .and_then(|map| map.target(pc))
            .map(|(baseline, at)| match baseline.jit_ops().get(at) {
                Some(&Op::InstanceOf(cache)) => baseline.cache_state(cache),
                _ => None,
            });
        let Some(state) = mapped.unwrap_or_else(|| chunk.cache_state(cache)) else {
            continue;
        };
        if state.depth == 0 {
            out.push((
                pc as u32,
                InstanceOfView {
                    shape: state.recv_shape,
                    location: state.loc,
                    slot: state.slot,
                    generic: state.mid_ok & crate::bytecode::IC_MID_GENERIC != 0,
                },
            ));
        }
    }
}

/// The prototype chain of a creation way's receiver as the main thread walked it at the
/// snapshot (P3 stage 3 step L3): from the way's prototype (its cell's address, 0 for none; a
/// prototype the creation's fill pinned, alive), each level an ordinary IC_PLAIN object of a
/// cacheable shape, its shape, to the first level holding the name, which it holds as a writable
/// data property (`holder`), or to the end of the chain (a null [[Prototype]] after the last).
/// The compile checks the live chain against it level by level, as SpiderMonkey's add-slot stub
/// guards every prototype's shape (jit/CacheIR.cpp ShapeGuardProtoChain 851-881): the shapes key
/// every level's own names and attributes (value.rs:8600-8609), so they prove that no setter and
/// no read-only property of the name is skipped, where the creation way's own proof (the
/// prototype's identity and the process-wide creation epoch, Interp::try_ic_create) is one that
/// another engine of the process moves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CreationChain {
    pub(crate) proto: usize,
    pub(crate) levels: Box<[u32]>,
    pub(crate) holder: bool,
}

/// The most levels a creation's chain may have: the creation fill's walk bound
/// (interpreter.rs try_ic_create).
const MAX_CREATION_LEVELS: usize = 8;

// Every reason has its bit in a declined mask: the discriminants run from 0 to the last reason's
// (ExitReason's last variant), which the mask's width bounds.
const _: () = assert!((ExitReason::Generic as u32) < u32::BITS);

/// Where a free-name read's search starts (stage 2, step 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Search {
    /// The record this many parent links from the running environment: the realm's global
    /// environment for a static global (`Chunk::jit_name_global`), else the running one (0).
    Running(u16),
    /// A spliced callee's [[Environment]] (`Op::LoadNameIn`), a compile-time constant while the
    /// splice's guard holds, which proved the realm too.
    Pinned,
}

/// The record a static address counts its hops from (stage 2, step 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Base {
    /// The running environment.
    Running,
    /// For a splice's read (`Op::LoadNameIn`): the record its hops reach from the pinned
    /// [[Environment]], folded at the compile (JSC's SkipScope on a constant base): parent links
    /// do not change once code can read through them (the plan's Q3).
    Holder(usize),
    /// A splice whose pinned function is dead or whose chain is shorter than its hops: its guard
    /// never passes, and the read stays the effect.
    Unknown,
}

/// A free-name operation's site as one compile reads it (stage 2, step 4; the plan's "Step 4"):
/// LoadName, LoadNameForCall and their splices' forms, StoreNameCached, UpdateNameCached, and a
/// fixed activation's captured bindings (LoadCap, StoreCap, StoreCapInit, UpdateCap).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum NameView {
    /// No free-name site: another operation, or a captured binding outside a fixed activation.
    None,
    /// Decision 21's static address (a captured binding's at hops 0): no guard, as V8's context
    /// slots, SpiderMonkey's GetAliasedVar and JSC's GetClosureVar read theirs.
    Static { address: StaticName, base: Base },
    /// A data property of the realm's global object (the cache in global-object mode on the
    /// realm's global environment), found again now: its slot and location word
    /// (`value::location_word`) and the global property epoch (`Props::slot_epoch`); the search's
    /// environment and the global object the code checks are the realm's (`genv`, and `global`,
    /// the object's cell). SpiderMonkey's GetGName (jit/CacheIR.cpp:3467-3482).
    Global {
        search: Search,
        genv: usize,
        global: usize,
        slot: u32,
        location: u16,
        epoch: u16,
        /// The site's cache as the snapshot read it (F4 part 1, `NameFill`).
        fill: NameFill,
        /// The property's value, folded under a dependency (F4 part 2, layer 2:
        /// `global_fold::prepare`), or None: the read loads it.
        folded: Option<Folded>,
    },
    /// A binding of the realm's global declarative record, a script-level `let`, `const` or
    /// `class` (the cache in scope mode on the realm's global environment), under the cache's
    /// own proof: the record's generation and the binding's address. Not unguarded, as
    /// SpiderMonkey reads its global lexical slots: the record does not only append (each
    /// script's GlobalDeclarationInstantiation adds its var names and removes them again, which
    /// moves the last binding into the gap, `Interp::run_program_body`; a sloppy eval's
    /// deletable bindings go too, `Interp::delete_ident`) and its slots move when it outgrows
    /// its cell (the plan's Q4). No TDZ test: the cache filled only an initialized binding, and
    /// a global lexical never returns to its TDZ (SpiderMonkey's rule, CacheIR.cpp:3450-3466).
    GlobalLexical {
        search: Search,
        genv: usize,
        generation: u32,
        binding: usize,
        /// The site's cache as the snapshot read it (F4 part 1, `NameFill`).
        fill: NameFill,
    },
    /// A cache in a mode the tier keeps the effect for (scope, depth-1, layout, deep, another
    /// realm's), or a store's or update's that has no static address.
    Dynamic,
    /// An empty cache: the site never ran.
    Empty,
    /// The refused-fill mark: the site ran, and no fill could cache it.
    Refused,
}

/// A global property's value a compile folds (F4 part 2, layer 2): its bits, and the fuse's
/// generation the property was made Constant under (`ObjectFuse::try_optimize_constant`), which
/// the install checks again (`driver::dropped`). For a typed array (layer 4a) its element kind:
/// a typed array's being one and its view's kind are fixed for the object's life
/// (`NativeTypedArray`, written once at construction); its data is not (a detach, a resize), so
/// it stays a load, tested each effect epoch (TypedData). `length` (layer 4b): the element count
/// of its view's record where the view is fixed-length over a buffer that is neither resizable
/// nor shared, the bounds limit of its element accesses and nothing else (`ir::FoldedLength`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Folded {
    pub(crate) word: u64,
    pub(crate) generation: u32,
    pub(crate) typed: Option<super::ir::TypedKind>,
    /// The typed array's bounds limit (see the type's doc), below 2^31.
    pub(crate) length: Option<i32>,
    /// A function (F4 part 2, functions): its identity fixes its [[Environment]], its Realm and
    /// its code for its life, what a callee guard tests of it; not its own properties
    /// (`prototype` among them), which stay reads.
    pub(crate) function: bool,
}

impl Folded {
    /// Whether the folded value is an object's (a typed array's or a function's): an ordinary
    /// value with a home (R-2), no constant of the code.
    pub(crate) fn object(&self) -> bool {
        self.typed.is_some() || self.function
    }
}

/// A free-name site's cache words (F4 part 1): its environment word, whose tag bits are its mode
/// (0 empty, `REFUSED_NAME_IC` refused), and the words a fill writes (`NameIc`'s binding and
/// generation). A loop's global read moved to the loop's entry keeps the snapshot's; a discard
/// reads the cache again to learn whether the read ran since (`NameFill::refilled_by`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NameFill {
    pub(crate) env: usize,
    pub(crate) binding: u64,
    pub(crate) gen: u32,
}

impl NameFill {
    fn of(ic: &crate::bytecode::NameIc) -> Self {
        NameFill {
            env: ic.env,
            binding: ic.binding,
            gen: ic.gen,
        }
    }

    /// Whether `now`, the site's cache read after this one, holds a fill made since: in the same
    /// mode on the same environment (a cleared or refused cache, or one in another mode, is none:
    /// its environment word differs), with other words. Only the site's own execution fills its
    /// cache, so a fill since means the read ran since (Ion's baseline-fallback note,
    /// jit/BaselineIC.cpp:450-458).
    #[cfg_attr(
        not(all(
            target_arch = "aarch64",
            any(target_os = "macos", target_os = "linux", target_os = "windows")
        )),
        allow(dead_code)
    )]
    pub(crate) fn refilled_by(self, now: NameFill) -> bool {
        now.env == self.env && (now.binding, now.gen) != (self.binding, self.gen)
    }
}

/// The cache of the free-name site at `pc` of `chunk` now (a discard's read, on the main
/// thread), None where `pc` holds no free-name site with a cache.
#[cfg_attr(
    not(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_os = "linux", target_os = "windows")
    )),
    allow(dead_code)
)]
pub(crate) fn name_fill(chunk: &Chunk, pc: usize) -> Option<NameFill> {
    let (_, cache, _) = name_site(chunk.jit_ops().get(pc)?)?;
    Some(NameFill::of(&chunk.jit_name_ic(cache)))
}

impl NameView {
    /// The snapshot's cache words of a global read's site (see [`NameFill`]).
    pub(crate) fn fill(&self) -> Option<NameFill> {
        match *self {
            NameView::Global { fill, .. } | NameView::GlobalLexical { fill, .. } => Some(fill),
            _ => None,
        }
    }

    /// The byte of the proof a site's checks expect, which a WrongName exit keeps in the exit
    /// profile as WrongShape's keeps its shapes: a recompile whose proof's byte differs (the
    /// epoch moved, another realm's cache) checks again (stage 2, step 4).
    pub(crate) fn proof(&self) -> u8 {
        match *self {
            NameView::Global { genv, epoch, .. } => (genv >> 4) as u8 ^ epoch as u8,
            NameView::GlobalLexical {
                genv, generation, ..
            } => (genv >> 4) as u8 ^ generation as u8,
            _ => 0,
        }
    }
}

/// The main thread's part of a snapshot (P3 stage 2, step 16; see the module's doc): the raw copy
/// of a chunk's feedback words, the views of its free names' sites, which read the realm, and its
/// exit profile's declines, which read the profiles of the chunks it names. `Send`: words only.
/// Empty by default, a husk whose vectors a copy fills ([`Raw::take_into`]), so that a job reuses
/// a finished one's memory (point 5).
#[derive(Debug, Default)]
pub(crate) struct Raw {
    feedback: FeedbackCopy,
    /// The free-name sites' views, by pc, ascending (see [`NameView`]).
    names: Vec<(u32, NameView)>,
    /// The exit profile's declines (see [`Snapshot`]'s `declined`; rare: made afresh).
    declined: Box<[(u32, u8)]>,
    /// The creation ways' chains (see [`CreationChain`]; made afresh where there are any).
    chains: Vec<(u32, Box<[CreationChain]>)>,
    /// The InstanceOf sites' cells (see [`InstanceOfView`]).
    instance_ofs: Vec<(u32, InstanceOfView)>,
    /// The reads' intrinsic typed-array getters (see [`Snapshot::typed_getter`]).
    typed_getters: Vec<(u32, crate::builtins::TaAccessor)>,
    /// An embedder had observed some buffer of the realm's Agent (`BufferLedger::any_observed`,
    /// P3 stage 3 step L4): the protector read on the main thread.
    buffers_observed: bool,
}

impl Raw {
    /// [`Raw::take_into`] a raw copy of its own (tests).
    #[cfg(test)]
    pub(crate) fn take_in(chunk: &Chunk, realm: Option<&Interp>) -> Raw {
        let mut raw = Raw::default();
        raw.take_into(chunk, realm);
        raw
    }

    /// The raw copy of `chunk`'s feedback as it stands now (main thread), made in this one, whose
    /// vectors it fills again, its global names resolved in `realm`'s running realm, the one the
    /// compile runs in, whose global environment and object its code checks (in none, they stay
    /// effects). Template code's last-seen element receivers are merged into the records first (P3
    /// stage 3, rule U; `profile::merge_element_hits`), as JSC's DFG merges an ArrayProfile when
    /// it reads it (dfg/DFGByteCodeParser.cpp:1354-1359).
    pub(crate) fn take_into(&mut self, chunk: &Chunk, realm: Option<&Interp>) {
        self.take(chunk, realm, false);
    }

    /// The raw copy, its declines read as an inlined callee's where `inlined` (`declined`), the
    /// chunk's last-seen element receivers merged first (rule U), an inlined callee's as the
    /// compiled chunk's (P3 stage 3, step 2).
    fn take(&mut self, chunk: &Chunk, realm: Option<&Interp>, inlined: bool) {
        super::profile::merge_element_hits(chunk);
        let ops = chunk.jit_ops();
        self.names.clear();
        for (pc, op) in ops.iter().enumerate() {
            let name = name_view(chunk, op, realm);
            if name != NameView::None {
                self.names.push((pc as u32, name));
            }
        }
        chunk.copy_feedback_into(&mut self.feedback);
        self.buffers_observed =
            realm.is_some_and(|realm| realm.gc_heap.agent.buffer_ledger.any_observed());
        instance_ofs(chunk, ops, &mut self.instance_ofs);
        self.chains.clear();
        self.typed_getters.clear();
        if let Some(realm) = realm {
            for (pc, op) in ops.iter().enumerate() {
                if let Some(chains) = creation_chains(chunk, pc, op, realm) {
                    self.chains.push((pc as u32, chains));
                }
                if let Some(which) = typed_getter(chunk, pc, op, realm) {
                    self.typed_getters.push((pc as u32, which));
                }
            }
        }
        self.declined = declined(
            chunk,
            chunk.feedback_vector().record_map(),
            ops.len(),
            inlined,
        );
    }

    /// The global-object reads' views, which the fold rewrites (F4 part 2, layer 2:
    /// `global_fold::prepare`, on the main thread after the snapshot).
    #[cfg_attr(
        not(all(
            target_arch = "aarch64",
            any(target_os = "macos", target_os = "linux", target_os = "windows")
        )),
        allow(dead_code)
    )]
    pub(crate) fn global_reads_mut(&mut self) -> impl Iterator<Item = &mut NameView> + '_ {
        self.names
            .iter_mut()
            .map(|(_, view)| view)
            .filter(|view| matches!(view, NameView::Global { .. }))
    }

    /// [`Raw::take_into`] of an inlined callee's first stage (P3 stage 3, step 2): its exit
    /// profile read as an inlined frame's, kind-bound reasons from its inlined sites alone and the
    /// others from any, as JSC's parser reads an inlined code block's exit sites
    /// (bytecode/DFGExitProfile.h:195-232), where a chunk compiled itself reads its kind-bound
    /// sites from its own context only.
    #[cfg_attr(
        not(all(
            target_arch = "aarch64",
            any(target_os = "macos", target_os = "linux", target_os = "windows")
        )),
        allow(dead_code)
    )]
    pub(crate) fn take_inlined_into(&mut self, chunk: &Chunk, realm: Option<&Interp>) {
        self.take(chunk, realm, true);
    }

    /// The parent links each free-name site's view counts from the running environment: a static
    /// address's hops from it, a global read's search's (P3 stage 3, step 2: an inlined callee's
    /// running environment is its closure's, whose records the oracle folds).
    #[cfg_attr(
        not(all(
            target_arch = "aarch64",
            any(target_os = "macos", target_os = "linux", target_os = "windows")
        )),
        allow(dead_code)
    )]
    pub(crate) fn running_hops(&self) -> impl Iterator<Item = u16> + '_ {
        self.names.iter().filter_map(|(_, name)| match *name {
            NameView::Static {
                address,
                base: Base::Running,
            } => Some(address.hops),
            NameView::Global {
                search: Search::Running(hops),
                ..
            }
            | NameView::GlobalLexical {
                search: Search::Running(hops),
                ..
            } => Some(hops),
            _ => None,
        })
    }

    /// Whether a free-name site's view reads the realm whose global environment is `genv` (a
    /// global property's or a global lexical's), which the code may then check by identity: the
    /// compile pins it (`driver::prepare`).
    #[cfg_attr(
        not(all(
            target_arch = "aarch64",
            any(target_os = "macos", target_os = "linux", target_os = "windows")
        )),
        allow(dead_code)
    )]
    pub(crate) fn reads_global_names_of(&self, genv: usize) -> bool {
        self.names.iter().any(|(_, name)| {
            matches!(*name, NameView::Global { genv: g, .. } | NameView::GlobalLexical { genv: g, .. } if g == genv)
        })
    }
}

impl Snapshot {
    /// The feedback of every operation of `chunk` (its `jit_ops`), as it stands now, its global
    /// names resolved in no realm (they stay effects): the tests' view, decoded from the live
    /// chunk.
    #[cfg(test)]
    pub(crate) fn take(chunk: &Chunk) -> Snapshot {
        Snapshot::take_in(chunk, None)
    }

    /// [`Snapshot::take`] with the global names resolved in `realm`'s running realm (tests).
    #[cfg(test)]
    pub(crate) fn take_in(chunk: &Chunk, realm: Option<&Interp>) -> Snapshot {
        Snapshot::live(chunk, &Raw::take_in(chunk, realm))
    }

    /// The snapshot a compile reads, decoded from `raw` with `view`'s operations, names and named
    /// sites' ways (`view` the chunk's frozen view made with it): on any thread.
    #[cfg_attr(
        not(all(
            target_arch = "aarch64",
            any(target_os = "macos", target_os = "linux", target_os = "windows")
        )),
        allow(dead_code)
    )]
    pub(crate) fn decode(raw: &Raw, view: &FrozenChunk) -> Snapshot {
        let words = CopiedWords {
            copy: &raw.feedback,
            ops: view.jit_ops(),
            ways: &view.sites,
        };
        Snapshot::decode_from(&words, view.jit_ops().len(), raw, |n| view.jit_name(n))
    }

    /// The same decode of `raw`'s chunk, `chunk`, from its live words (main thread), at the call
    /// caches' epoch `raw` read: the tests' snapshot, and the other side of [`check_decode`].
    #[cfg(any(test, debug_assertions))]
    pub(crate) fn live(chunk: &Chunk, raw: &Raw) -> Snapshot {
        let words = LiveAt {
            chunk,
            epoch: raw.feedback.epoch(),
        };
        Snapshot::decode_from(&words, chunk.jit_ops().len(), raw, |n| chunk.jit_name(n))
    }

    /// The views of a chunk of `len` operations whose feedback words `words` holds, with `raw`'s
    /// free names and declines, `name` giving a name's text.
    fn decode_from<'n>(
        words: &impl FeedbackWords,
        len: usize,
        raw: &Raw,
        name: impl Fn(u32) -> &'n str,
    ) -> Snapshot {
        let mut names = Vec::new();
        if !raw.names.is_empty() {
            names = vec![NameView::None; len];
            for &(pc, free) in raw.names.iter() {
                names[pc as usize] = free;
            }
        }
        let mut views = Vec::with_capacity(len);
        let mut ran = Vec::with_capacity(len);
        for pc in 0..len {
            let site = view(words, pc);
            match names.get(pc) {
                Some(free) if *free != NameView::None => ran.push(name_evidence(free)),
                _ => ran.push(match words.site_op(pc) {
                    Some(op) => evidence(op, &site, &name),
                    None => Ran::Unknown,
                }),
            }
            views.push(site);
        }
        let any = |mask: u32| raw.declined.iter().any(|&(reasons, _)| reasons & mask != 0);
        Snapshot {
            views: views.into_boxed_slice(),
            ran: ran.into_boxed_slice(),
            declined: raw.declined.clone(),
            generic: any(bit(ExitReason::Generic)),
            may_hold: any(!GENERIC_INELIGIBLE),
            names: names.into_boxed_slice(),
            chains: raw.chains.clone().into_boxed_slice(),
            instance_ofs: raw.instance_ofs.clone().into_boxed_slice(),
            typed_getters: raw.typed_getters.clone().into_boxed_slice(),
            buffers_observed: raw.buffers_observed,
        }
    }

    /// The intrinsic %TypedArray.prototype% getter (`length`, `byteLength` or `byteOffset`, of
    /// the read's own name) that the named read at `pc` reached through its typed-array accessor
    /// ways when the snapshot was taken, read from the live holder (see `typed_getter` below):
    /// the input of the typed-array length node (the getter line, (c); `Builder::typed_getter_load`),
    /// whose live getter check a replaced getter fails, which the next compile reads here, as
    /// TurboFan reads the holder's accessor constant (compiler/access-info.cc) and Warp the
    /// baseline stub's GuardSpecificFunction. None for any other site.
    pub(crate) fn typed_getter(&self, pc: usize) -> Option<crate::builtins::TaAccessor> {
        self.typed_getters
            .binary_search_by_key(&(pc as u32), |&(at, _)| at)
            .ok()
            .map(|at| self.typed_getters[at].1)
    }

    /// Whether an embedder had observed some buffer of the Agent when the snapshot was taken (P3
    /// stage 3 step L4): the builder then books every typed store, speculating on nothing.
    pub(crate) fn buffers_observed(&self) -> bool {
        self.buffers_observed
    }

    /// The InstanceOf cell at `pc` where the first stage filled it (see [`InstanceOfView`]).
    pub(crate) fn instance_of(&self, pc: usize) -> Option<InstanceOfView> {
        self.instance_ofs
            .binary_search_by_key(&(pc as u32), |&(at, _)| at)
            .ok()
            .map(|at| self.instance_ofs[at].1)
    }

    /// The chains of the creation ways of the named store at `pc` whose prototypes the snapshot
    /// walked (see [`CreationChain`]); empty for any other site.
    pub(crate) fn creation_chains(&self, pc: usize) -> &[CreationChain] {
        match self
            .chains
            .binary_search_by_key(&(pc as u32), |&(at, _)| at)
        {
            Ok(at) => &self.chains[at].1,
            Err(_) => &[],
        }
    }

    /// Whether the exit profile flagged `reason` at `pc`: the builder declines what it names.
    pub(crate) fn declines(&self, pc: usize, reason: ExitReason) -> bool {
        self.declined
            .get(pc)
            .is_some_and(|&(reasons, _)| reasons & bit(reason) != 0)
    }

    /// Whether some pc holds Generic (P3 stage 3 step L5).
    pub(crate) fn any_generic(&self) -> bool {
        self.generic
    }

    /// Whether some pc holds a reason whose held exit would make its site Generic (P3 stage 3
    /// step L5): where none does, no exit of the compile can be held.
    pub(crate) fn may_hold(&self) -> bool {
        self.may_hold
    }

    /// The flags at `pc` (reasons, data byte), where it has any (P3 stage 3 step L5).
    pub(crate) fn declined_entry(&self, pc: usize) -> Option<(u32, u8)> {
        self.declined
            .get(pc)
            .copied()
            .filter(|&(reasons, _)| reasons != 0)
    }

    /// The most shapes a discarded check at `pc` expected, where WrongShape is flagged there.
    pub(crate) fn discarded_ways(&self, pc: usize) -> usize {
        self.declined
            .get(pc)
            .map_or(0, |&(_, ways)| usize::from(ways))
    }

    /// Whether an oddball truncation's NotNumber exit at `pc` is flagged (TRUNCATION_EXIT): a
    /// bitwise operation whose record holds oddballs is then declined to the generic one.
    pub(crate) fn truncation_exited(&self, pc: usize) -> bool {
        self.declines(pc, ExitReason::NotNumber)
            && self
                .declined
                .get(pc)
                .is_some_and(|&(_, byte)| byte & super::ir::TRUNCATION_EXIT != 0)
    }

    /// The proof byte a discarded check at `pc` expected, where WrongName is flagged there
    /// ([`NameView::proof`]).
    pub(crate) fn discarded_proof(&self, pc: usize) -> u8 {
        self.declined.get(pc).map_or(0, |&(_, proof)| proof)
    }

    /// The view of the free-name site at `pc` ([`NameView::None`] for any other operation).
    pub(crate) fn name(&self, pc: usize) -> NameView {
        self.names.get(pc).copied().unwrap_or(NameView::None)
    }

    /// The operation count the snapshot covers.
    pub(crate) fn len(&self) -> usize {
        self.views.len()
    }

    /// The view of the operation at `pc` (None past the end).
    pub(crate) fn site(&self, pc: usize) -> SiteView {
        self.views.get(pc).copied().unwrap_or(SiteView::None)
    }

    /// Whether the operation at `pc` ran, by its feedback.
    pub(crate) fn ran(&self, pc: usize) -> Ran {
        self.ran.get(pc).copied().unwrap_or(Ran::Unknown)
    }

    /// The value classes of an arithmetic, unary, update or relational operation (an update of a
    /// named property's too).
    pub(crate) fn values(&self, pc: usize) -> Option<ValuesView> {
        match self.site(pc) {
            SiteView::Values(values) | SiteView::NamedUpdate(_, values) => Some(values),
            _ => None,
        }
    }

    /// The pairs of operand kinds an equality's template code met (P3 stage 3, step L1; a
    /// transformed chunk's are its baseline site's, as values() reads them).
    pub(crate) fn equality(&self, pc: usize) -> Option<crate::feedback::EqualityView> {
        match self.site(pc) {
            SiteView::Equality(equality) => Some(equality),
            _ => None,
        }
    }

    /// The ways of a named load, store or update.
    pub(crate) fn named(&self, pc: usize) -> Option<NamedView> {
        match self.site(pc) {
            SiteView::Named(named) | SiteView::NamedUpdate(named, _) => Some(named),
            _ => None,
        }
    }

    /// The element record of an element load or store (P3 stage 2 step 2): a transformed chunk's
    /// is its baseline site's, as values() reads it. An update of an element (UpdateElem) has a
    /// value record instead (feedback-schema.txt 5.2).
    pub(crate) fn element(&self, pc: usize) -> Option<crate::feedback::ElementView> {
        match self.site(pc) {
            SiteView::Element(element) => Some(element),
            _ => None,
        }
    }
}

/// A reason's bit in a declined mask.
fn bit(reason: ExitReason) -> u32 {
    1 << reason as u8
}

/// Whether a reason's sites apply only where the inline kind matches: a named access's shapes,
/// a call's callees and a free name's proof are a site's in its context, as an IC status is,
/// where a value's type, a binding's TDZ or a block's coverage is the operation's anywhere. The
/// Generic flag too (P3 stage 3 step L5): what the operation met in the context whose code kept
/// exiting there, as a megamorphic IC's state is the site's, so that a callee inlined where its
/// site went generic keeps its own speculation when it is compiled for itself.
fn kind_bound(reason: u8) -> bool {
    reason == ExitReason::WrongShape as u8
        || reason == ExitReason::WrongCallee as u8
        || reason == ExitReason::WrongName as u8
        || reason == ExitReason::Generic as u8
}

/// The exit profile's declined reasons per pc of `chunk` (see the module's doc): empty unless the
/// chunk or a baseline chunk its map names holds exit sites. `inlined`: the chunk is read as an
/// inlined callee's (P3 stage 3, step 2), its kind-bound sites from its inlined keys.
fn declined(chunk: &Chunk, map: Option<&RecordMap>, len: usize, inlined: bool) -> Box<[(u32, u8)]> {
    let has_sites = |chunk: &Chunk| ChunkProfile::get(chunk).is_some_and(ChunkProfile::has_sites);
    let own = ChunkProfile::get(chunk).filter(|profile| profile.has_sites());
    let baselines = map.is_some_and(|map| map.targets().iter().any(|target| has_sites(target)));
    if own.is_none() && !baselines {
        return Box::new([]);
    }
    let mut declined = vec![(0u32, 0u8); len];
    for (pc, (reasons, ways)) in declined.iter_mut().enumerate() {
        let mut add = |reason: u8, shapes: u8| {
            *reasons |= 1u32 << reason;
            if reason == ExitReason::WrongShape as u8
                || reason == ExitReason::NotNumber as u8
                || reason == ExitReason::WrongCallee as u8
            {
                // The most shapes a discarded check expected; whether an oddball truncation
                // exited (TRUNCATION_EXIT) at a bitwise operation, the one NotNumber with a byte;
                // the furthest guard of a graph-inlined call site's chain that exited (its place
                // + 1, P3 stage 3 step 2; a splice's guards keep 0, each at a pc of its own).
                *ways = (*ways).max(shapes);
            } else if reason == ExitReason::WrongName as u8 {
                // A name site's byte is the proof its discarded check expected, as it is.
                *ways = shapes;
            }
        };
        // The chunk's own sites, keyed at its pcs: a recompile's where its map names nothing,
        // or a baseline chunk's own (its spliced sites are its callers' context).
        if let Some(profile) = own {
            profile.sites_at(pc as u32, |reason, key_inlined, shapes| {
                if !kind_bound(reason) || key_inlined == inlined {
                    add(reason, shapes);
                }
            });
        }
        let Some((baseline, baseline_pc, spliced)) = map.and_then(|map| map.site(pc)) else {
            continue;
        };
        if let Some(profile) = ChunkProfile::get(baseline) {
            profile.sites_at(baseline_pc as u32, |reason, inlined, shapes| {
                if !kind_bound(reason) || inlined == spliced {
                    add(reason, shapes);
                }
            });
        }
    }
    declined.into_boxed_slice()
}

/// The view of `pc` the tier reads, of the chunk whose words `words` holds: its own
/// (`feedback_read::site_view`), with a transformed chunk's value and element records its
/// baseline site's through its record map. Only a value, element or named-update site takes
/// anything of its baseline site (`with_baseline_records`), and only its records
/// (`feedback_read::baseline_records_view`), so the baseline's caches are not read.
fn view(words: &impl FeedbackWords, pc: usize) -> SiteView {
    let own = feedback_read::site_view(words, pc);
    if !matches!(
        own,
        SiteView::Values(_)
            | SiteView::Element(_)
            | SiteView::Equality(_)
            | SiteView::NamedUpdate(..)
    ) {
        return own;
    }
    match words.baseline_record(pc) {
        Some((op, word)) => {
            with_baseline_records(own, feedback_read::baseline_records_view(op, word))
        }
        None => own,
    }
}

/// The snapshot `raw` and `view` give decoded both ways, from the copy and from the live chunk,
/// which must agree in snapshot tests and at every compile's preparation in debug builds
/// (P3 stage 2, step 16): the copy holds every word the decode reads (`bytecode::feedback_read`'s doc).
#[cfg(any(test, debug_assertions))]
#[cfg_attr(
    not(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_os = "linux", target_os = "windows")
    )),
    allow(dead_code)
)]
pub(crate) fn check_decode(chunk: &Chunk, raw: &Raw, view: &FrozenChunk) {
    let copied = Snapshot::decode(raw, view);
    let live = Snapshot::live(chunk, raw);
    for pc in 0..live.len().max(copied.len()) {
        assert_eq!(
            (copied.site(pc), copied.ran(pc)),
            (live.site(pc), live.ran(pc)),
            "the raw copy's view of pc {pc} ({:?}) is the live chunk's",
            chunk.jit_ops().get(pc)
        );
    }
    assert!(
        copied == live,
        "the raw copy's snapshot is the live chunk's"
    );
}

/// A transformed chunk's view of a site with its baseline site's value or element record in place
/// of its own (which holds only the in-line set: a transformed chunk reads no record of its own).
fn with_baseline_records(own: SiteView, baseline: SiteView) -> SiteView {
    match (own, baseline) {
        (SiteView::Values(_), SiteView::Values(values)) => SiteView::Values(values),
        (SiteView::Element(_), SiteView::Element(element)) => SiteView::Element(element),
        (SiteView::Equality(_), SiteView::Equality(equality)) => SiteView::Equality(equality),
        (SiteView::NamedUpdate(named, _), SiteView::NamedUpdate(_, values)) => {
            SiteView::NamedUpdate(named, values)
        }
        (own, _) => own,
    }
}

/// The intrinsic getter a named read `op` at `pc` of `length`, `byteLength` or `byteOffset`
/// reaches through its typed-array accessor ways (piece a1's ways of receiver kind 4; main
/// thread): %TypedArray.prototype%, the [[Prototype]] of the realm's intrinsic
/// Uint8Array.prototype, with the way's holder shape, whose slot holds an accessor whose live
/// getter is that name's intrinsic (`builtins::ta_accessor_of`, of any Realm). A word read for
/// the compile alone: the code checks the live getter itself (CheckGetter).
fn typed_getter(
    chunk: &Chunk,
    pc: usize,
    op: &Op,
    realm: &Interp,
) -> Option<crate::builtins::TaAccessor> {
    use crate::builtins::TaAccessor;
    let (Op::GetProp(name, _) | Op::GetPropThis(name, _) | Op::GetPropLocal(_, name, _)) = *op
    else {
        return None;
    };
    let which = match chunk.jit_name(name) {
        "length" => TaAccessor::Length,
        "byteLength" => TaAccessor::ByteLength,
        "byteOffset" => TaAccessor::ByteOffset,
        _ => return None,
    };
    let SiteView::Named(named) = chunk.feedback_view(pc) else {
        return None;
    };
    let way = named.filled().find(|way| {
        way.kind == crate::feedback::NamedWayKind::Accessor
            && way.primitive == crate::bytecode::IC_RECEIVER_TYPED_ARRAY
    })?;
    let concrete = realm.extra_protos.get("Uint8Array")?;
    let holder = concrete.try_borrow().ok()?.proto?;
    let holder = holder.try_borrow().ok()?;
    if holder.props.shape() != way.holder_shape {
        return None;
    }
    let property = holder.props.property_at(way.slot as usize)?;
    if !property.accessor() {
        return None;
    }
    (crate::builtins::ta_accessor_of(property.getter()?) == Some(which)).then_some(which)
}

/// The chains of the creation ways of `chunk`'s named store `op` at `pc` (main thread; see
/// [`CreationChain`]), each way's prototype found alive by its pin in `realm`
/// (`Interp::creation_pins`, which keeps the prototype's allocation for its ways' identity
/// compares); None where the site has none. A way whose prototype died, or whose chain has a level
/// that is no ordinary IC_PLAIN object, an uncacheable shape, a setter or a read-only property of
/// the name, or more levels than the fill walks, has no chain.
fn creation_chains(
    chunk: &Chunk,
    pc: usize,
    op: &Op,
    realm: &Interp,
) -> Option<Box<[CreationChain]>> {
    let (Op::SetProp(name, _)
    | Op::SetPropDrop(name, _)
    | Op::SetPropThisDrop(name, _)
    | Op::SetPropLocalDrop(_, name, _)) = *op
    else {
        return None;
    };
    let named = match chunk.feedback_view(pc) {
        SiteView::Named(named) => named,
        _ => return None,
    };
    let creations = || {
        named
            .filled()
            .filter(|way| way.kind == crate::feedback::NamedWayKind::Creation)
    };
    creations().next()?;
    let key = crate::atom::PropKey::from_text(chunk.jit_name(name));
    let mut chains: Vec<CreationChain> = Vec::new();
    for way in creations() {
        if chains.iter().any(|chain| chain.proto == way.proto) {
            continue;
        }
        let mut level = if way.proto == 0 {
            None
        } else {
            match realm
                .creation_pins
                .get(&way.proto)
                .and_then(crate::value::WeakGc::upgrade)
            {
                Some(proto) => Some(proto),
                None => continue,
            }
        };
        let mut levels = Vec::new();
        let mut holder = false;
        let mut walked = true;
        while let Some(object) = level {
            let Ok(object) = object.try_borrow() else {
                walked = false;
                break;
            };
            let shape = object.props.shape();
            if levels.len() == MAX_CREATION_LEVELS
                || !(object.kind.is_ordinary() && object.ic_plain())
                || !crate::value::is_cacheable_shape(shape)
            {
                walked = false;
                break;
            }
            levels.push(shape);
            if let Some(slot) = object.props.slot_of_key(key) {
                match object.props.property_at(slot) {
                    Some(property) if !property.accessor() && property.writable() => {
                        holder = true;
                    }
                    _ => walked = false,
                }
                break;
            }
            level = object.proto;
        }
        if walked {
            chains.push(CreationChain {
                proto: way.proto,
                levels: levels.into_boxed_slice(),
                holder,
            });
        }
    }
    (!chains.is_empty()).then(|| chains.into_boxed_slice())
}

/// The evidence the view of `op` gives (see [`Ran`]), `name` giving a name's text.
fn evidence<'n>(op: &Op, view: &SiteView, name: &impl Fn(u32) -> &'n str) -> Ran {
    match view {
        SiteView::Named(named) | SiteView::NamedUpdate(named, _) => {
            if named.generic || named.filled().next().is_some() {
                Ran::Yes
            } else if is_length_read(op, name) {
                Ran::Unknown
            } else {
                Ran::No
            }
        }
        SiteView::Call(call) if call.state == CallState::Empty => Ran::No,
        SiteView::Call(_) => Ran::Yes,
        _ => Ran::Unknown,
    }
}

/// The evidence a free-name site's view gives (see [`Ran`]): none from a static address, which
/// the templates read without their cache; an empty cache says the site never ran, any other
/// cache (the refused-fill mark among them) that it ran.
fn name_evidence(name: &NameView) -> Ran {
    match name {
        NameView::None | NameView::Static { .. } => Ran::Unknown,
        NameView::Empty => Ran::No,
        NameView::Global { .. }
        | NameView::GlobalLexical { .. }
        | NameView::Dynamic
        | NameView::Refused => Ran::Yes,
    }
}

/// The free-name operation `op`'s name and cache, and its splice's inline target.
fn name_site(op: &Op) -> Option<(u32, u32, Option<u32>)> {
    Some(match *op {
        Op::LoadName(name, cache)
        | Op::LoadNameForCall(name, cache)
        | Op::StoreNameCached(name, cache)
        | Op::UpdateNameCached(name, cache, _) => (name, cache, None),
        Op::LoadNameIn(name, cache, target) | Op::LoadNameForCallIn(name, cache, target) => {
            (name, cache, Some(target))
        }
        _ => return None,
    })
}

/// The view of the free-name operation `op` of `chunk` (see [`NameView`]), its global names
/// resolved in `realm`'s running realm.
fn name_view(chunk: &Chunk, op: &Op, realm: Option<&Interp>) -> NameView {
    if let Op::LoadCap(name)
    | Op::StoreCap(name)
    | Op::StoreCapInit(name)
    | Op::UpdateCap(name, _) = *op
    {
        // A captured binding of a fixed activation, at its slot of the running record.
        return match chunk.jit_cap_binding(name) {
            Some((slot, attrs)) => match u16::try_from(slot) {
                Ok(slot) => NameView::Static {
                    address: StaticName {
                        hops: 0,
                        slot,
                        lexical: attrs.lexical(),
                        mutable: attrs.mutable(),
                    },
                    base: Base::Running,
                },
                Err(_) => NameView::None,
            },
            None => NameView::None,
        };
    }
    let Some((name, cache, target)) = name_site(op) else {
        return NameView::None;
    };
    if let Some(address) = chunk.jit_name_static(cache) {
        let base = match target {
            None => Base::Running,
            Some(target) => holder(chunk, target, address.hops),
        };
        return NameView::Static { address, base };
    }
    let ic = chunk.jit_name_ic(cache);
    let read = !matches!(op, Op::StoreNameCached(..) | Op::UpdateNameCached(..));
    match realm {
        Some(realm) if read && !ic.unfilled() => {
            global_view(chunk, realm, name, cache, target, &ic).unwrap_or(NameView::Dynamic)
        }
        _ => cache_view(&ic),
    }
}

/// A global read's view (see [`NameView::Global`]): its cache in global-object mode on `realm`'s
/// global environment, the name found again now as a data property of the realm's global object,
/// ordinary and IC_PLAIN, which no global lexical shadows, at a slot a location word reaches; or
/// its cache in scope mode there, a global lexical's (see [`NameView::GlobalLexical`]), whose
/// proof still holds. A splice's only where its pinned [[Environment]] is that environment and
/// its guard proves the realm. None otherwise.
fn global_view(
    chunk: &Chunk,
    realm: &Interp,
    name: u32,
    cache: u32,
    target: Option<u32>,
    ic: &NameIc,
) -> Option<NameView> {
    let genv = Env::as_ptr(&realm.global_env) as usize;
    let search = match target {
        Some(target) => {
            let pinned = chunk.inline_target_env(target)?;
            if Env::as_ptr(&pinned) as usize != genv
                || chunk.jit_inline_target(target).expected_genv != genv
            {
                return None;
            }
            Search::Pinned
        }
        None => Search::Running(chunk.jit_name_global(cache).unwrap_or(0)),
    };
    if ic.env == genv {
        // Scope mode on the global environment: a global lexical, under its cache's proof.
        let record = realm.global_env.try_borrow().ok()?;
        return (ic.gen != u32::MAX && record.vars.matches_generation(ic.gen)).then_some(
            NameView::GlobalLexical {
                search,
                genv,
                generation: ic.gen,
                binding: ic.binding as usize,
                fill: NameFill::of(ic),
            },
        );
    }
    if ic.env != genv | 1 {
        return None;
    }
    let name = chunk.jit_name(name);
    let global = realm.global.try_borrow().ok()?;
    if !global.kind.exotic_is_none() || !global.ic_plain() {
        return None;
    }
    if realm.global_env.try_borrow().ok()?.vars.contains_key(name) {
        return None;
    }
    let slot = global.props.slot_of(name)?;
    if global.props.property_at(slot)?.accessor() {
        return None;
    }
    let location = global.props.slot_location(slot)?;
    let epoch = global.props.slot_epoch();
    (epoch != u16::MAX).then(|| NameView::Global {
        search,
        genv,
        global: crate::value::Gc::as_ptr(&realm.global) as usize,
        slot: slot as u32,
        location,
        epoch,
        fill: NameFill::of(ic),
        folded: None,
    })
}

/// A name cache's class, for a site the tier keeps the effect at.
fn cache_view(ic: &NameIc) -> NameView {
    match ic.env {
        0 => NameView::Empty,
        crate::bytecode::REFUSED_NAME_IC => NameView::Refused,
        _ => NameView::Dynamic,
    }
}

/// The record `hops` parent links from inline target `target`'s pinned [[Environment]], the
/// holder a splice's static read folds (see [`Base::Holder`]).
fn holder(chunk: &Chunk, target: u32, hops: u16) -> Base {
    match chunk
        .inline_target_env(target)
        .and_then(|env| parent_record(env, hops))
    {
        Some(record) => Base::Holder(record),
        None => Base::Unknown,
    }
}

/// The address of the record `hops` parent links from `record`, None where its chain is
/// shorter: parent links do not change once code can read through them (the plan's Q3), so that
/// a compile folds them, a splice's holder (`holder`) and an inlined callee's (P3 stage 3, step 2:
/// `opt::oracle`).
pub(crate) fn parent_record(mut record: Env, hops: u16) -> Option<usize> {
    for _ in 0..hops {
        record = record.try_borrow().ok().and_then(|scope| scope.parent)?;
    }
    Some(Env::as_ptr(&record) as usize)
}

/// A free-name cache's class for the fingerprint: its mode, which a fill or a refusal moves, and
/// not its proof, which a global object's every addition moves (a shape).
fn cache_class(ic: &NameIc) -> u8 {
    match ic.env {
        0 => 0,
        crate::bytecode::REFUSED_NAME_IC => 1,
        crate::bytecode::FIXED_NAME_IC => 2,
        crate::bytecode::lexical_cache::DEEP_NAME_IC => 3,
        env if env & 1 != 0 => 4,
        env if env & 2 != 0 => 5,
        _ => 6,
    }
}

/// Whether `op` reads a property named `length` (which a String receiver reads without a way),
/// `name` giving a name's text.
fn is_length_read<'n>(op: &Op, name: &impl Fn(u32) -> &'n str) -> bool {
    match *op {
        Op::GetProp(n, _)
        | Op::GetPropThis(n, _)
        | Op::GetPropLocal(_, n, _)
        | Op::GetMethod(n, _) => name(n) == "length",
        _ => false,
    }
}

/// The feedback fingerprint the settled-feedback rule compares between a chunk's checkpoints (the
/// Stage 1 record's "When", V8's wait for a quiet IC): its named sites' ways and generic marks, its
/// call sites' ways and megamorphic states, its value and element records, read as the snapshot
/// reads them (a transformed chunk's records are its baseline sites', which its misses go on
/// filling; its own never change), and its free-name caches' classes (stage 2, step 4). A call
/// way's epoch (`CallTarget::current`) is left out: an epoch moved by another function's code
/// changes no feedback of this one. So are a generic named site's ways and a megamorphic call
/// site's (stage 2, step 11): past their capacity their refills are churn, which the snapshot
/// reads as the generic access and the megamorphic call, as V8's megamorphic IC updates only its
/// stub cache and notifies no IC change (ic/ic.cc:1061-1072), where the transition to the state
/// does (:377-390). Template code's last-seen element receivers are merged into the records first (P3
/// stage 3, rule U; `profile::merge_element_hits`), as JSC merges its array profiles at every
/// tier-up check, optimizing or not (jit/JITOperations.cpp:2826-2829, 2881, 2940): a site still
/// finding kinds changes the fingerprint. The equality record (P3 stage 3 step L1) is merged too
/// but left out: V8 ORs a compare's feedback in at every execution and tells the tiering manager
/// nothing of it (codegen/code-stub-assembler.cc:13847-13866), which only an IC's change delays
/// (execution/tiering-manager.cc:497, called from ic/ic.cc:362), so that a function whose
/// equalities go on meeting new pairs tiers up when its other feedback settles, a pair it meets
/// later being a speculation's exit and flag. Main thread.
pub(crate) fn fingerprint(chunk: &Chunk) -> u64 {
    fingerprint_of(chunk, true)
}

/// The fingerprint a discard's warm-up compares between its checkpoints (P3 stage 3, step 4p):
/// [`fingerprint`]'s without call sites' ways, a call site's state alone, as V8's tiering
/// manager hears of no call feedback (the call ICs' updates never notify it:
/// builtins/ic-callable.tq:22-50; NotifyICChanged comes from property ICs' transitions,
/// execution/tiering-manager.cc:497-576, ic/ic.cc:346-430), and JSC and SpiderMonkey wait for no
/// settling after a jettison or an invalidation at all (a count: bytecode/CodeBlock.cpp:
/// 2641-2657; jit/Ion.cpp:2637-2652). A call site whose ways change while its state stays (refills
/// after an epoch move, the ways churning between callees) holds no recompile back; its
/// transitions (to polymorphic, to megamorphic) still do. A function's first compiles keep
/// [`fingerprint`] (stage 2, step 11's departure 3, measured on them).
#[cfg_attr(
    not(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_os = "linux", target_os = "windows")
    )),
    allow(dead_code)
)]
pub(crate) fn warm_up_fingerprint(chunk: &Chunk) -> u64 {
    fingerprint_of(chunk, false)
}

/// The view of `chunk`'s call site at `pc`, its live feedback as the fingerprint reads it; None
/// for any other operation (P3 stage 3, step 4p: a reoptimization's re-read of its call ways,
/// `opt::reread_call_ways`). Main thread.
#[cfg_attr(
    not(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_os = "linux", target_os = "windows")
    )),
    allow(dead_code)
)]
pub(crate) fn call_site(chunk: &Chunk, pc: usize) -> Option<crate::feedback::CallView> {
    match view(chunk, pc) {
        SiteView::Call(call) => Some(call),
        _ => None,
    }
}

/// [`fingerprint`], with call sites' ways where `call_ways`.
fn fingerprint_of(chunk: &Chunk, call_ways: bool) -> u64 {
    use std::hash::Hasher;
    super::profile::merge_element_hits(chunk);
    let mut hash = crate::fasthash::FxHasher::default();
    for (pc, op) in chunk.jit_ops().iter().enumerate() {
        hash.write_usize(pc);
        if let Some((_, cache, _)) = name_site(op) {
            // A static address is the compiler's: its cache is the template's business.
            if chunk.jit_name_static(cache).is_none() {
                hash.write_u8(cache_class(&chunk.jit_name_ic(cache)));
            }
        }
        match view(chunk, pc) {
            SiteView::Named(named) => hash_named(&mut hash, &named),
            SiteView::NamedUpdate(named, values) => {
                hash_named(&mut hash, &named);
                hash_values(&mut hash, &values);
            }
            SiteView::Values(values) => hash_values(&mut hash, &values),
            SiteView::Element(element) => {
                hash.write_u32(element.recorded_receivers);
                hash.write_u32(element.recorded_keys);
                hash.write_u32(element.facts);
                hash.write_u8(u8::from(element.generic));
                hash.write_u32(element.typed_kinds);
            }
            SiteView::Call(call) => {
                hash.write_u8(call.state as u8);
                if call_ways && call.state != CallState::Megamorphic {
                    for target in call.ways.iter().flatten() {
                        hash.write_usize(target.callee);
                        hash.write_usize(target.function);
                        hash.write_u32(u32::from(target.builtin));
                    }
                }
            }
            SiteView::Construct(construct) => {
                if let Some(target) = construct.target {
                    hash.write_usize(target.callee);
                }
                hash.write_u32(construct.prototype_shape);
            }
            SiteView::Equality(_) | SiteView::Allocation(_) | SiteView::None => {}
        }
    }
    hash.finish()
}

/// A named site's part of the fingerprint: its generic mark, and while it is not generic its
/// filled ways.
fn hash_named(hash: &mut impl std::hash::Hasher, named: &NamedView) {
    hash.write_u8(u8::from(named.generic));
    if named.generic {
        return;
    }
    for way in named.filled() {
        hash.write_u32(way.receiver_shape);
        hash.write_u32(way.holder_shape);
        hash.write_u8(way.primitive);
        hash.write_u32(way.slot);
        hash.write_u8(way.depth);
        hash.write_u8(way.kind as u8);
    }
}

fn hash_values(hash: &mut impl std::hash::Hasher, values: &ValuesView) {
    for role in values.recorded {
        hash.write_u32(role);
    }
}
