//! Source positions in `Error.prototype.stack`, formatted like V8's frames:
//! `    at name (url:line:column)`, `    at url:line:column` for anonymous functions and top-level
//! code, `    at eval (<anonymous>:line:column)` for eval code and `    at name (<anonymous>)` for
//! built-ins.
//!
//! Positions are byte offsets into the text of a [`ScriptSource`]. The parser records them on
//! call, `new`, property-access, tagged-template and assignment nodes, and each compiled chunk
//! keeps compact operation-to-position runs (see `bytecode::SourcePositions`). Positions are
//! published only for these events:
//!
//! - An explicit call (`f()`, `new C()`, `super()`, a tagged template) stores its position in
//!   [`Interp::call_site`] for the duration of the call. Pushing a function frame moves it into
//!   [`crate::interpreter::FnFrame::call_site`] (the native template JIT's direct calls write the
//!   compile-time position there instead), and popping restores it, so every frame records where
//!   its caller was. Outside an explicit call or a checked operation in a spliced body, the field
//!   holds [`NO_POSITION`].
//! - A checked operation in a spliced body publishes an implicit inline marker through O(1)
//!   inline-only PC metadata. The marker preserves the logical callee chain through getters,
//!   setters, coercions and other callbacks; a scoped guard restores the previous position on
//!   return, throw or continuation. Native fast paths that cannot enter author code do not publish
//!   it.
//! - An error the engine creates while an operation runs (a TypeError for `null.f`, a
//!   ReferenceError, …) uses a published inline position when present; otherwise its top position
//!   starts unknown. The innermost positioned operation the error propagates through places any
//!   pending frame ([`Interp::place_thrown`]):
//!   the tree-walker at the AST node, the bytecode VM and the JIT helpers at the operation that
//!   failed. Every tier attributes an operation to the same node, so they agree.
//!
//! Line and column are computed only when a stack is formatted: columns count UTF-16 code units
//! like V8, from a line table built on first use. Frames that were entered through an implicit
//! call (a getter, `valueOf`, an iterator step, a Proxy trap) record no explicit call offset within
//! the logical function that triggered them; that function reports its start instead.
//!
//! Captured frames hold names, positions and shared [`ScriptSource`]s, never JavaScript objects,
//! and nothing here is Realm-specific: compiled code and its position tables serve every Realm.

use crate::interpreter::{Abrupt, Interp};
use crate::lstr::LStr;
use crate::value::ValueView;
use crate::value::{ObjectKind, Value};
use std::rc::Rc;

/// The position of an operation that has none (see the module documentation).
pub(crate) const NO_POSITION: u32 = u32::MAX;

/// Marks a position that names an [`InlineSite`] instead of a byte offset: the operation runs
/// in a callee the bytecode compiler spliced into its caller, which has no frame of its own.
/// Capturing a stack, placing a thrown error and the legacy `caller` reflection expand it into
/// the callee's frame (or frames, for nested splices). Byte offsets stay below this bit: a
/// script's text is far smaller than 2 GiB.
const INLINE_POSITION: u32 = 1 << 31;

/// An implicit callback from a splice still needs its logical callee chain, but has no
/// explicit call offset within its innermost callee (getters and coercions report its start).
const IMPLICIT_INLINE_POSITION: u32 = 1 << 30;
const INLINE_INDEX_MASK: u32 = IMPLICIT_INLINE_POSITION - 1;

/// Whether `position` names an inline site rather than a byte offset.
#[inline]
pub(crate) fn is_inline_position(position: u32) -> bool {
    position != NO_POSITION && position & INLINE_POSITION != 0
}

/// An operation of a spliced callee: the function, the operation's byte offset in the
/// callee's own source, and the position of the splice in its caller (itself an inline position
/// when the caller is spliced too).
#[derive(Clone)]
pub(crate) struct InlineSite {
    pub(crate) callee: InlineCallee,
    pub(crate) inner: u32,
    pub(crate) outer: u32,
}

/// How an inline site names its callee.
#[derive(Clone)]
#[cfg_attr(
    not(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_os = "linux", target_os = "windows")
    )),
    allow(dead_code)
)]
pub(crate) enum InlineCallee {
    /// A splice's or a guarded way's callee, whose identity the code checks.
    Static(crate::value::WeakGc),
    /// A by-literal frame's (P3 stage 3, piece B): a closure the compiled code made, a fresh
    /// object at each creation, which the activation running the frame stores in its entry of
    /// its interpreter's frame-callee table ([`frame_callee_word`]) at the frame's entry and
    /// clears at its end, as JSC recovers a closure call's callee from its machine frame
    /// (InlineCallFrame::calleeForCallFrame, bytecode/InlineCallFrame.cpp:44-46).
    Frame,
}

impl InlineCallee {
    /// The callee: a static one while it lives, a by-literal frame's `frame`'s. A by-literal
    /// site whose frame stored no word is a bug: a reader meets a by-literal position only while
    /// its frame runs (the code publishes an inlined frame's position in `Interp::call_site` for
    /// one node's helpers and writes NO_POSITION again after them, `jit::
    /// emit_inlined_call_restore` and the node's restore in `opt::a64`, and a frame above holds it
    /// as its call position only while that call runs), when its entry holds the closure; in
    /// release it is left out, as a dead static callee is (P3 stage 3, piece B's condition 4).
    pub(crate) fn resolve(
        &self,
        frame: &mut dyn FnMut() -> Option<crate::value::Gc>,
    ) -> Option<crate::value::Gc> {
        match self {
            InlineCallee::Static(callee) => callee.upgrade(),
            InlineCallee::Frame => {
                let callee = frame();
                debug_assert!(
                    callee.is_some(),
                    "a by-literal frame's site with no callee word"
                );
                callee
            }
        }
    }

    /// A static callee's site name.
    #[cfg_attr(
        not(all(
            target_arch = "aarch64",
            any(target_os = "macos", target_os = "linux", target_os = "windows")
        )),
        allow(dead_code)
    )]
    pub(crate) fn of(callee: &crate::value::Gc) -> Self {
        InlineCallee::Static(crate::value::Gc::downgrade(callee))
    }
}

/// The depth of a frame-callee table: the FnFrame indices an activation with a by-literal frame
/// can store its callee at; an activation deeper than this takes each by-literal frame's call
/// generically (P3 stage 3, piece B; fewer in test builds, whose tests reach past it).
#[cfg_attr(
    not(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_os = "linux", target_os = "windows")
    )),
    allow(dead_code)
)]
pub(crate) const FRAME_CALLEE_WORDS: usize = if cfg!(test) { 256 } else { 4096 };

thread_local! {
    /// The frame-callee tables of this thread's interpreters, by the interpreter's address (P3
    /// stage 3, piece B): each [`FRAME_CALLEE_WORDS`] words, one per FnFrame index, made on the
    /// main thread by the first compile that has a by-literal frame, zeroed at its interpreter's
    /// drop and kept for the thread's life, so that the address a compiled code embeds never
    /// dangles while the thread can run that code (an interpreter later made at the same address
    /// takes the same table; compiled chunks are thread-bound). An interpreter is no field's
    /// owner of it: its code compares `JitCtx::interp` with the address it was compiled for.
    static FRAME_CALLEES: std::cell::RefCell<Vec<(usize, Box<[std::cell::Cell<u64>]>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The frame-callee table of the interpreter at `interp`, made if `make` and none exists: its
/// first word's address.
#[cfg_attr(
    not(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_os = "linux", target_os = "windows")
    )),
    allow(dead_code)
)]
pub(crate) fn frame_callee_table(interp: usize, make: bool) -> Option<usize> {
    FRAME_CALLEES.with(|tables| {
        let mut tables = tables.borrow_mut();
        if let Some((_, table)) = tables.iter().find(|(at, _)| *at == interp) {
            return Some(table.as_ptr() as usize);
        }
        if !make {
            return None;
        }
        let table: Box<[std::cell::Cell<u64>]> = (0..FRAME_CALLEE_WORDS)
            .map(|_| std::cell::Cell::new(0))
            .collect();
        let address = table.as_ptr() as usize;
        tables.push((interp, table));
        Some(address)
    })
}

/// The word FnFrame index `index`'s activation of the interpreter at `interp` stored, 0 for none.
pub(crate) fn frame_callee_word(interp: usize, index: usize) -> u64 {
    FRAME_CALLEES.with(|tables| {
        tables
            .borrow()
            .iter()
            .find(|(at, _)| *at == interp)
            .and_then(|(_, table)| table.get(index))
            .map_or(0, std::cell::Cell::get)
    })
}

/// Clear entry `index` of the interpreter at `interp`'s table, where one exists: an exit from a
/// code that has a by-literal frame (P3 stage 3, piece B).
#[cfg_attr(
    not(all(
        target_arch = "aarch64",
        any(target_os = "macos", target_os = "linux", target_os = "windows")
    )),
    allow(dead_code)
)]
pub(crate) fn clear_frame_callee(interp: usize, index: usize) {
    FRAME_CALLEES.with(|tables| {
        if let Some(word) = tables
            .borrow()
            .iter()
            .find(|(at, _)| *at == interp)
            .and_then(|(_, table)| table.get(index))
        {
            word.set(0);
        }
    });
}

/// Zero the interpreter at `interp`'s table, at its drop (see [`FRAME_CALLEES`]).
pub(crate) fn clear_frame_callees(interp: usize) {
    // The thread's locals may be gone already where an interpreter drops at the thread's end.
    let _ = FRAME_CALLEES.try_with(|tables| {
        if let Some((_, table)) = tables.borrow().iter().find(|(at, _)| *at == interp) {
            table.iter().for_each(|word| word.set(0));
        }
    });
}

/// The collector's reads of the frame-callee table of the interpreter at `interp`, whose
/// function frames are `frames` (P3 stage 3, piece B's condition 3): entry d only where frame
/// d + 1 was called from inside a by-literal frame of the activation at d (its call position's
/// chain names one), which stored the entry at the frame's entry and runs it until the call
/// returns; never the top frame's entry, whose current position the walk cannot tell from an
/// older publication, nor any above it, so that a word left from an ended frame keeps nothing.
pub(crate) fn trace_frame_callees(
    interp: usize,
    frames: &[crate::interpreter::FnFrame],
    sink: &mut dyn crate::gc_trace::GcSink,
) {
    // Debug builds: the invariant the clears keep, that an entry is nonzero exactly while the
    // by-literal frame that stored it runs (P3 stage 3, piece B, the coordinator's point C):
    // none at or above the frames' count (an ended activation's), and below the top only one
    // whose frame above was called from inside a by-literal frame. A way out of a frame that no
    // clear covers fails here at the next collection.
    #[cfg(debug_assertions)]
    FRAME_CALLEES.with(|tables| {
        let tables = tables.borrow();
        let Some((_, table)) = tables.iter().find(|(at, _)| *at == interp) else {
            return;
        };
        for (d, word) in table.iter().enumerate() {
            let word = word.get();
            if word == 0 || d + 1 == frames.len() {
                continue;
            }
            assert!(
                d < frames.len(),
                "frame-callee entry {d} nonzero at or above the {} frames: {word:#x}",
                frames.len()
            );
            assert!(
                names_frame_callee(frames[d + 1].call_site),
                "frame-callee entry {d} nonzero under a frame not called from a by-literal frame"
            );
        }
    });
    if frames.len() < 2 {
        return;
    }
    let words: Vec<u64> = FRAME_CALLEES.with(|tables| {
        let tables = tables.borrow();
        let Some((_, table)) = tables.iter().find(|(at, _)| *at == interp) else {
            return Vec::new();
        };
        (0..frames.len() - 1)
            .take_while(|&d| d < table.len())
            .filter(|&d| names_frame_callee(frames[d + 1].call_site))
            .map(|d| table[d].get())
            .filter(|&word| word != 0)
            .collect()
    });
    for word in words {
        // SAFETY: as `Interp::frame_callee`'s: the running frame's closure.
        crate::gc_trace::GcTrace::trace_gc(&unsafe { Value::from_bits(word) }, sink);
    }
}

/// Whether the chain of inline `position` names a by-literal frame's callee
/// ([`InlineCallee::Frame`]).
pub(crate) fn names_frame_callee(mut position: u32) -> bool {
    while let Some(site) = inline_site(position) {
        if matches!(site.callee, InlineCallee::Frame) {
            return true;
        }
        position = site.outer;
    }
    false
}

/// The thread's registered inline sites. Compiled chunks are thread-bound (an Agent runs on
/// one thread), and each owns the sites it registered through [`InlineSites`].
#[derive(Default)]
struct InlineSiteTable {
    sites: Vec<Option<InlineSite>>,
    free: Vec<u32>,
}

thread_local! {
    static INLINE_SITES: std::cell::RefCell<InlineSiteTable> = Default::default();
}

/// The inline sites a lowering registered, released when its final chunk is dropped. A chunk's inline
/// positions are only read while it runs (as the call position of a frame above it or of an
/// error it raises), and captured frames keep resolved byte offsets, so none outlives it.
/// Only inlined chunks allocate metadata; ordinary chunks retain one nullable pointer.
#[derive(Clone, Default)]
pub(crate) struct InlineSites(Option<Rc<InlineMetadata>>);

/// Registered identities and the checked-operation lookup are distinct: only identities are
/// unregistered on drop. Positions contain no JavaScript owners and serve every running Realm.
struct InlineMetadata {
    ids: Box<[u32]>,
    implicit_positions: Box<[u32]>,
}

impl InlineSites {
    /// Register `sites` in order and return the inline position of each. An `outer` that is an
    /// inline position must name an earlier site of the same list (by its index, tagged).
    pub(crate) fn register(sites: Vec<InlineSite>) -> (InlineSites, Vec<u32>) {
        if sites.is_empty() {
            return (InlineSites::default(), Vec::new());
        }
        INLINE_SITES.with(|table| {
            let mut table = table.borrow_mut();
            let mut positions: Vec<u32> = Vec::with_capacity(sites.len());
            for mut site in sites {
                if is_inline_position(site.outer) {
                    site.outer = positions[inline_index(site.outer)];
                }
                let index = match table.free.pop() {
                    Some(index) => {
                        table.sites[index as usize] = Some(site);
                        index
                    }
                    None => {
                        let index = table.sites.len() as u32;
                        assert!(
                            index < INLINE_INDEX_MASK,
                            "inline site table exhausted its position space"
                        );
                        table.sites.push(Some(site));
                        index
                    }
                };
                positions.push(index | INLINE_POSITION);
            }
            let ids = positions.iter().map(|&p| p & INLINE_INDEX_MASK).collect();
            (
                InlineSites(Some(Rc::new(InlineMetadata {
                    ids,
                    implicit_positions: Box::default(),
                }))),
                positions,
            )
        })
    }

    /// The positions registered (the tier's log: P3 stage 3 step 3d's site count).
    #[cfg_attr(
        not(all(
            target_arch = "aarch64",
            any(target_os = "macos", target_os = "linux", target_os = "windows")
        )),
        allow(dead_code)
    )]
    pub(crate) fn registered(&self) -> usize {
        self.0.as_ref().map_or(0, |metadata| metadata.ids.len())
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        self.0.as_ref().map_or(0, |metadata| {
            std::mem::size_of::<InlineMetadata>()
                + (metadata.ids.len() + metadata.implicit_positions.len())
                    * std::mem::size_of::<u32>()
        })
    }

    pub(crate) fn scan_retained_memory(&self, visitor: &mut crate::memory::Visitor) -> usize {
        self.0.as_ref().map_or(0, |metadata| {
            visitor.inline_sites_bytes(Rc::as_ptr(metadata) as usize, self.retained_bytes())
        })
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.0.is_none()
    }

    /// Install the dense lookup after the compiler has remapped every final inline identity.
    pub(crate) fn set_implicit_positions(&mut self, positions: Box<[u32]>) {
        let metadata = Rc::get_mut(self.0.as_mut().expect("only inlined chunks own positions"))
            .expect("inline metadata is finalized before sharing");
        debug_assert!(metadata.implicit_positions.is_empty());
        metadata.implicit_positions = positions;
    }

    /// O(1) checked-operation lookup. Ordinary operations and out-of-range PCs need no marker.
    /// The compact run table remains the source of error and explicit-call positions.
    #[inline(always)]
    pub(crate) fn implicit_position(&self, pc: usize) -> u32 {
        self.0
            .as_ref()
            .and_then(|metadata| metadata.implicit_positions.get(pc))
            .copied()
            .unwrap_or(NO_POSITION)
    }
}

impl Drop for InlineMetadata {
    fn drop(&mut self) {
        // During thread teardown the table may already be gone; nothing can read it then.
        let _ = INLINE_SITES.try_with(|table| {
            let mut table = table.borrow_mut();
            for &index in self.ids.iter() {
                table.sites[index as usize] = None;
                table.free.push(index);
            }
        });
    }
}

/// The inline position of a compiler's local site list entry `index` (see
/// [`InlineSites::register`]).
#[inline]
pub(crate) fn inline_position(index: u32) -> u32 {
    debug_assert!(index < INLINE_INDEX_MASK);
    index | INLINE_POSITION
}

/// Carry a splice's identity across an implicit author-code call without attributing that
/// call to the property's or conversion's source offset.
#[inline]
pub(crate) fn implicit_inline_position(position: u32) -> u32 {
    debug_assert!(is_inline_position(position));
    position | IMPLICIT_INLINE_POSITION
}

/// The list index an inline position carries.
#[inline]
pub(crate) fn inline_index(position: u32) -> usize {
    (position & INLINE_INDEX_MASK) as usize
}

/// The site an inline position names (None for a byte offset, or a site already released).
pub(crate) fn inline_site(position: u32) -> Option<InlineSite> {
    if !is_inline_position(position) {
        return None;
    }
    INLINE_SITES.with(|table| {
        table
            .borrow()
            .sites
            .get(inline_index(position))
            .cloned()
            .flatten()
    })
}

/// The innermost-first chain of spliced activations an inline `position` runs in, as
/// (callee, its byte offset), and the byte offset in the context that holds the splices. A
/// by-literal frame's callee is `frame`'s: the closure the physical frame the position belongs to
/// stored ([`Interp::frame_callee`]), the one function every reader resolves it through.
pub(crate) fn inline_chain(
    mut position: u32,
    mut frame: impl FnMut() -> Option<crate::value::Gc>,
) -> (Vec<(crate::value::Gc, u32)>, u32) {
    let mut chain = Vec::new();
    while let Some(site) = inline_site(position) {
        if let Some(callee) = site.callee.resolve(&mut frame) {
            let inner = if position & IMPLICIT_INLINE_POSITION != 0 {
                NO_POSITION
            } else {
                site.inner
            };
            chain.push((callee, inner));
        }
        position = site.outer;
    }
    // A released site (never expected while its chunk runs) reports no position.
    if is_inline_position(position) {
        position = NO_POSITION;
    }
    (chain, position)
}

/// The depth of a frame no operation places any more (see [`Frame::depth`]).
const PLACED_DEPTH: u32 = u32::MAX;

/// A logical inline frame captured before an implicit callback's error propagates. Its
/// innermost operation can still place it, without inserting the same splice chain again.
const INLINE_FRAME_DEPTH: u32 = 1 << 31;

/// The location V8 prints for code without a URL and for built-in frames.
const ANONYMOUS: &str = "<anonymous>";

/// Where an embedder's script text came from, for the locations its stack frames report.
///
/// `line` and `column` are the zero-based position at which the text starts within the resource
/// named by `url` (V8's `ScriptOrigin` offsets): an inline `<script>` element whose text starts
/// on line 12 of its document passes `line: 11`. `column` applies to the first line only.
#[derive(Clone, Copy, Debug, Default)]
pub struct SourceOrigin<'a> {
    pub url: &'a str,
    pub line: u32,
    pub column: u32,
}

impl<'a> SourceOrigin<'a> {
    /// Position of a parser cursor in engine text. Line terminators
    /// follow line_starts, and column numbers count UTF-16 code units.
    pub(crate) fn at_character(url: &'a str, text: &str, offset: usize) -> Self {
        let mut origin = Self::new(url);
        let mut after_cr = false;
        let mut start = 0;
        let mut end = 0;
        for (at, ch) in text.char_indices().take(offset) {
            end = at + ch.len_utf8();
            if matches!(ch, '\r' | '\n' | '\u{2028}' | '\u{2029}') {
                if !(ch == '\n' && after_cr) {
                    origin.line = origin.line.saturating_add(1);
                }
                start = end;
            }
            after_cr = ch == '\r';
        }
        origin.column = crate::jstr::unit_len(&text[start..end])
            .try_into()
            .unwrap_or(u32::MAX);
        origin
    }

    /// Text that starts at the beginning of the resource named by `url`.
    pub fn new(url: &'a str) -> Self {
        SourceOrigin {
            url,
            line: 0,
            column: 0,
        }
    }
}

/// What a [`ScriptSource`] holds, which decides how its top-level frame is named.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SourceKind {
    Script,
    Module,
    /// Direct or indirect eval code (and ShadowRealm evaluation).
    Eval,
    /// The source text CreateDynamicFunction assembles for `new Function(…)`.
    Function,
}

/// One parsed source text: the URL its frames report and the text their positions index. Every
/// function parsed from it shares it. Holds no JavaScript values.
pub(crate) struct ScriptSource {
    /// Engine text (see `crate::jstr`), like the frame names it is printed beside.
    url: Box<str>,
    text: Rc<str>,
    line_offset: u32,
    column_offset: u32,
    kind: SourceKind,
    /// Byte offsets of the line starts, built when a position is first formatted.
    line_starts: std::cell::OnceCell<Box<[u32]>>,
    /// UTF-16 unit counts at sampled byte offsets, built when a column far from its line start
    /// is first formatted (minified bundles are a few very long lines).
    unit_samples: std::cell::OnceCell<Box<[(u32, u32)]>>,
    /// The ScriptOrModule of code from this source, as the host-defined base its `import()`
    /// calls resolve against (see [`Interp::active_runtime_origin`]): set when a Script or
    /// Module starts to evaluate, and for eval code and dynamic functions to the active
    /// ScriptOrModule where they are created (ECMA-262 PerformEval, OrdinaryFunctionCreate).
    /// Unset is null, as for host snapshot code.
    referrer: std::cell::OnceCell<Rc<str>>,
}

impl std::fmt::Debug for ScriptSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ScriptSource")
            .field("url", &self.url)
            .field("kind", &self.kind)
            .finish_non_exhaustive()
    }
}

impl ScriptSource {
    pub(crate) fn new(
        text: Rc<str>,
        kind: SourceKind,
        origin: Option<&SourceOrigin<'_>>,
    ) -> Rc<ScriptSource> {
        let origin = origin.copied().unwrap_or(SourceOrigin::new(ANONYMOUS));
        let url = if origin.url.is_empty() {
            ANONYMOUS
        } else {
            origin.url
        };
        Rc::new(ScriptSource {
            url: crate::jstr::from_text(url).into(),
            text,
            line_offset: origin.line,
            column_offset: origin.column,
            kind,
            line_starts: std::cell::OnceCell::new(),
            unit_samples: std::cell::OnceCell::new(),
            referrer: std::cell::OnceCell::new(),
        })
    }

    pub(crate) fn kind(&self) -> SourceKind {
        self.kind
    }

    /// The URL its frames report (engine text).
    pub(crate) fn url(&self) -> &str {
        &self.url
    }

    /// The referrer of this source's ScriptOrModule, None when that is null.
    pub(crate) fn referrer(&self) -> Option<&Rc<str>> {
        self.referrer.get()
    }

    /// Record the referrer of this source's ScriptOrModule. A source evaluates as one
    /// ScriptOrModule, so only the first record counts.
    pub(crate) fn set_referrer(&self, referrer: Rc<str>) {
        let _ = self.referrer.set(referrer);
    }

    pub(crate) fn text(&self) -> &Rc<str> {
        &self.text
    }

    /// The one-based line and UTF-16 column of byte `offset`, counting ECMAScript line
    /// terminators (LF, CR, CRLF, U+2028, U+2029) and the origin's offsets.
    pub(crate) fn line_column(&self, offset: u32) -> (u32, u32) {
        let starts = self.line_starts.get_or_init(|| line_starts(&self.text));
        let offset = (offset as usize).min(self.text.len());
        let line = starts.partition_point(|&start| start as usize <= offset) - 1;
        let start = starts[line] as usize;
        // Positions are token starts, so always character boundaries; stay total regardless.
        let units = self
            .text
            .get(start..offset)
            .map_or(offset - start, |slice| self.units_in(start, offset, slice))
            as u32;
        let column = if line == 0 {
            units.saturating_add(self.column_offset)
        } else {
            units
        };
        (
            (line as u32)
                .saturating_add(self.line_offset)
                .saturating_add(1),
            column.saturating_add(1),
        )
    }

    /// The UTF-16 length of `text[start..offset]` (`slice`), both ends character boundaries.
    /// A short span is counted directly; a long one, such as a column deep into a minified
    /// bundle's single line, is the difference of two prefix counts that each scan at most
    /// one sample block, so formatting a stack frame no longer reads the whole line.
    fn units_in(&self, start: usize, offset: usize, slice: &str) -> usize {
        if slice.len() <= 2 * UNIT_BLOCK {
            return crate::jstr::unit_len(slice);
        }
        let samples = self.unit_samples.get_or_init(|| unit_samples(&self.text));
        let units_before = |at: usize| {
            let k = samples.partition_point(|&(byte, _)| byte as usize <= at) - 1;
            let (byte, units) = samples[k];
            units as usize + crate::jstr::unit_len(&self.text[byte as usize..at])
        };
        units_before(offset) - units_before(start)
    }

    fn write_location(&self, out: &mut String, offset: u32) {
        use std::fmt::Write as _;
        let (line, column) = self.line_column(offset);
        let _ = write!(out, "{}:{line}:{column}", self.url);
    }

    /// Heap bytes this record owns beside the shared text.
    pub(crate) fn owned_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.url.len()
            + self
                .line_starts
                .get()
                .map_or(0, |starts| starts.len() * std::mem::size_of::<u32>())
            + self.unit_samples.get().map_or(0, |samples| {
                samples.len() * std::mem::size_of::<(u32, u32)>()
            })
    }
}

/// Bytes between the sampled UTF-16 prefix counts of [`ScriptSource::units_in`].
const UNIT_BLOCK: usize = 4096;

/// (byte offset, UTF-16 units before it) at every `UNIT_BLOCK` bytes, rounded up to a character
/// boundary; the first entry is (0, 0).
fn unit_samples(text: &str) -> Box<[(u32, u32)]> {
    let mut samples = vec![(0u32, 0u32)];
    let mut at = 0usize;
    let mut units = 0usize;
    while at < text.len() {
        let mut next = (at + UNIT_BLOCK).min(text.len());
        while !text.is_char_boundary(next) {
            next += 1;
        }
        units += crate::jstr::unit_len(&text[at..next]);
        at = next;
        if at < text.len() {
            samples.push((at as u32, units as u32));
        }
    }
    samples.into_boxed_slice()
}

fn line_starts(text: &str) -> Box<[u32]> {
    let mut starts = vec![0u32];
    let mut chars = text.char_indices().peekable();
    while let Some((at, c)) = chars.next() {
        let next = match c {
            '\r' if matches!(chars.peek(), Some((_, '\n'))) => continue,
            '\n' | '\r' | '\u{2028}' | '\u{2029}' => at + c.len_utf8(),
            _ => continue,
        };
        starts.push(next as u32);
    }
    starts.into_boxed_slice()
}

/// How a captured frame prints.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrameKind {
    /// An ordinary function call: `at name (location)`, or `at location` when anonymous.
    Function,
    /// A `[[Construct]]` call: `at new name (location)`.
    Constructor,
    /// Script or module code: `at location`.
    TopLevel,
    /// Eval code: `at eval (location)`.
    Eval,
    /// A built-in implemented in JavaScript: `at name (<anonymous>)`.
    Native,
}

/// One captured stack frame.
#[derive(Clone)]
pub(crate) struct Frame {
    kind: FrameKind,
    name: Option<LStr>,
    source: Option<Rc<ScriptSource>>,
    /// The byte offset of the operation the frame was running, or [`NO_POSITION`] until
    /// [`Interp::place_thrown`] supplies it.
    position: u32,
    /// What an unknown position reports: the start of the function (or of the source).
    start: u32,
    /// The frame's execution-context depth ([`Interp::context_depth`] while it runs): only an
    /// operation of that context can place its position. [`INLINE_FRAME_DEPTH`] marks an
    /// already-expanded logical splice whose innermost position still needs placement.
    depth: u32,
}

impl Frame {
    fn write(&self, out: &mut String) {
        out.push_str("\n    at ");
        let name_text = self.name.as_ref().map(LStr::text);
        let name = name_text.as_deref().filter(|name| !name.is_empty());
        let Some(source) = self.source.as_deref() else {
            out.push_str(name.unwrap_or(ANONYMOUS));
            if name.is_some() {
                out.push_str(" (");
                out.push_str(ANONYMOUS);
                out.push(')');
            }
            return;
        };
        let offset = if self.position == NO_POSITION {
            self.start
        } else {
            self.position
        };
        let label = match (self.kind, name) {
            (FrameKind::Eval, _) => Some("eval"),
            (FrameKind::Constructor, name) => {
                out.push_str("new ");
                Some(name.unwrap_or(ANONYMOUS))
            }
            (FrameKind::Function | FrameKind::Native, name) => name,
            (FrameKind::TopLevel, _) => None,
        };
        match label {
            Some(label) => {
                out.push_str(label);
                out.push_str(" (");
                source.write_location(out, offset);
                out.push(')');
            }
            None => source.write_location(out, offset),
        }
    }
}

/// The frames captured for an Error object (or by `Error.captureStackTrace`).
#[derive(Clone)]
pub(crate) struct StackTrace {
    frames: Vec<Frame>,
    /// The formatted frame lines, built on first use.
    lines: Option<Rc<str>>,
    /// [`StackTrace::retained_bytes`] as charged to the heap's external ledger: only the
    /// collection of the error that owns the trace frees it (see `value::ExternalCharge`).
    charge: crate::value::ExternalCharge,
}

impl StackTrace {
    /// Restore a trace across an embedding boundary. Only formatted
    /// frame lines survive. Deserialization cannot retain source objects
    /// or introduce GC edges back to the originating Realm.
    #[cfg(feature = "embed")]
    pub(crate) fn from_lines(lines: Rc<str>) -> Box<Self> {
        let mut trace = Box::new(Self {
            frames: Vec::new(),
            lines: Some(lines),
            charge: Default::default(),
        });
        trace.settle_charge();
        trace
    }

    /// Each frame's name (engine strings: GC edges).
    pub(crate) fn for_each_name(&self, mut f: impl FnMut(&LStr)) {
        for frame in &self.frames {
            if let Some(name) = &frame.name {
                f(name);
            }
        }
    }

    /// The `\n    at …` lines.
    pub(crate) fn lines(&mut self) -> Rc<str> {
        if let Some(lines) = &self.lines {
            return lines.clone();
        }
        let mut out = String::new();
        for frame in &self.frames {
            frame.write(&mut out);
        }
        let lines: Rc<str> = out.into();
        self.lines = Some(lines.clone());
        self.settle_charge();
        lines
    }

    fn settle_charge(&mut self) {
        // The struct itself is in its payload cell, which the heap counts as a cell.
        let bytes = self.retained_bytes() - std::mem::size_of::<Self>();
        self.charge.settle(bytes);
    }

    /// The formatted lines when they are already known, for side-effect-free diagnostics.
    pub(crate) fn formatted(&self) -> String {
        match &self.lines {
            Some(lines) => lines.to_string(),
            None => {
                let mut out = String::new();
                for frame in &self.frames {
                    frame.write(&mut out);
                }
                out
            }
        }
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        std::mem::size_of::<Self>()
            + self.frames.capacity() * std::mem::size_of::<Frame>()
            + self.lines.as_ref().map_or(0, |lines| lines.len())
    }
}

/// A script, module or eval context, or a resumed generator or async function body: an
/// execution context without a function frame. Function frames live on `Interp::fn_frames`;
/// these interleave with them by `depth`.
pub(crate) struct CodeFrame {
    kind: FrameKind,
    name: Option<LStr>,
    source: Option<Rc<ScriptSource>>,
    origin: Option<crate::agent_control::RuntimeOrigin>,
    /// See [`Frame::start`].
    start: u32,
    /// `fn_frames.len()` on entry: the context runs above those function frames.
    depth: u32,
    /// The caller's [`Interp::call_site`] on entry, restored on exit.
    call_site: u32,
}

/// The frame a generator, async function or module body reports while it runs after resuming:
/// by then the call that created it has returned, so no function frame stands for it.
#[derive(Clone)]
pub(crate) struct ResumedFrame {
    kind: FrameKind,
    name: Option<LStr>,
    source: Option<Rc<ScriptSource>>,
    origin: Option<crate::agent_control::RuntimeOrigin>,
    start: u32,
    /// `Gc::as_ptr` identity of the function object whose call created the body, if any: its
    /// first step runs inside that call's frame (see [`Interp::in_resumed`]).
    function: usize,
}

/// The `Error.stackTraceLimit` that applies when none is installed (V8's default).
pub(crate) const DEFAULT_STACK_TRACE_LIMIT: f64 = 10.0;

/// Which frames a capture leaves out.
#[derive(Clone, Copy)]
pub(crate) enum Skip {
    None,
    /// Every frame up to and including the innermost call of the function with this
    /// `Gc::as_ptr` identity (V8's SKIP_UNTIL_SEEN); everything when it is not on the stack.
    UntilSeen(usize),
}

impl Interp {
    /// Pop the innermost function frame, restoring the caller's explicit-call position.
    #[inline]
    pub(crate) fn pop_fn_frame(&mut self) {
        if let Some(frame) = self.fn_frames.pop() {
            self.call_site = frame.call_site;
        }
    }

    /// The number of execution contexts above the host: function frames plus code frames.
    pub(crate) fn context_depth(&self) -> u32 {
        (self.fn_frames.len() + self.code_frames.len()) as u32
    }

    /// Enter script, module or eval code from `source` (None for code without positions, such
    /// as a decoded snapshot). Pair with [`Interp::leave_code`].
    pub(crate) fn enter_code(&mut self, source: Option<Rc<ScriptSource>>) {
        let kind = match source.as_deref().map(ScriptSource::kind) {
            Some(SourceKind::Eval) => FrameKind::Eval,
            _ => FrameKind::TopLevel,
        };
        let origin = match source.as_deref().map(ScriptSource::kind) {
            Some(SourceKind::Eval | SourceKind::Function) => self.active_runtime_origin(),
            Some(SourceKind::Module) => self
                .active_runtime_origin()
                .or_else(|| Some(self.default_runtime_origin(source.clone()))),
            _ => Some(self.default_runtime_origin(source.clone())),
        };
        self.code_frames.push(CodeFrame {
            kind,
            name: None,
            source,
            origin,
            start: 0,
            depth: self.fn_frames.len() as u32,
            call_site: std::mem::replace(&mut self.call_site, NO_POSITION),
        });
    }

    /// The frame of a generator or async function body that the innermost call (of `func`)
    /// creates now, for when it resumes later. None for functions without a source.
    pub(crate) fn resumed_frame(&self, func: &crate::ast::Function) -> Option<Box<ResumedFrame>> {
        if func.self_hosted {
            return None;
        }
        let source = func.script.clone();
        let origin = self.active_runtime_origin();
        let callee = self
            .fn_frames
            .last()
            .map(|frame| (frame.fn_ptr, frame.callee()));
        let name = callee.as_ref().and_then(|(_, callee)| {
            match (callee
                .borrow()
                .props
                .get("name")
                .map(|property| property.value()))
            .map(|__value| (__value).view())
            {
                Some(ValueView::Str(name)) if !name.is_empty() => Some(name),
                _ => None,
            }
        });
        Some(Box::new(ResumedFrame {
            kind: FrameKind::Function,
            name,
            source,
            origin,
            start: func.start,
            function: callee.map_or(0, |(identity, _)| identity),
        }))
    }

    /// The frame of a module body that runs as a coroutine (top-level await).
    pub(crate) fn resumed_module_frame(
        source: Rc<ScriptSource>,
        origin: crate::agent_control::RuntimeOrigin,
    ) -> Box<ResumedFrame> {
        Box::new(ResumedFrame {
            kind: FrameKind::TopLevel,
            name: None,
            source: Some(source.clone()),
            origin: Some(origin),
            start: 0,
            function: 0,
        })
    }

    /// Run a step of a coroutine body in its own code frame, unless the step runs inside the
    /// function frame of the call that created the body (an async function's first step).
    pub(crate) fn in_resumed<T>(
        &mut self,
        frame: Option<&ResumedFrame>,
        run: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let framed = frame.is_some_and(|frame| {
            frame.function != 0
                && self.fn_frames.last().map(|top| top.fn_ptr) == Some(frame.function)
                && self
                    .code_frames
                    .last()
                    .is_none_or(|code| (code.depth as usize) < self.fn_frames.len())
        });
        let Some(frame) = frame.filter(|_| !framed) else {
            return run(self);
        };
        if frame.source.is_none() {
            // Source-less snapshots still carry an actual runtime origin; avoid inventing a
            // display stack frame merely to preserve its authorization after await/yield.
            return self.with_runtime_origin(frame.origin.clone(), run);
        }
        self.code_frames.push(CodeFrame {
            kind: frame.kind,
            name: frame.name,
            source: frame.source.clone(),
            origin: frame.origin.clone(),
            start: frame.start,
            depth: self.fn_frames.len() as u32,
            call_site: std::mem::replace(&mut self.call_site, NO_POSITION),
        });
        let result = run(self);
        self.leave_code();
        result
    }

    pub(crate) fn leave_code(&mut self) {
        if let Some(frame) = self.code_frames.pop() {
            self.call_site = frame.call_site;
        }
    }

    /// The FnFrame index of the frame a walk over `function` function frames and `code` code
    /// frames meets next, whose position it holds: None where that is a code frame (a code
    /// frame entered at depth d runs above function frames [0, d)), or no frame is left.
    pub(crate) fn physical_frame(&self, function: usize, code: usize) -> Option<usize> {
        if code > 0 && self.code_frames[code - 1].depth as usize >= function {
            return None;
        }
        function.checked_sub(1)
    }

    /// The closure the activation at FnFrame index `index` stored for its running by-literal
    /// frame (P3 stage 3, piece B: `InlineCallee::Frame`), the one function the readers of a
    /// by-literal site resolve it through; None where it stored none (0: no by-literal frame of
    /// it runs, each way out of one clearing the entry) or `index` is None (the position is a
    /// code frame's).
    pub(crate) fn frame_callee(&self, index: Option<usize>) -> Option<crate::value::Gc> {
        let word = frame_callee_word(self as *const Interp as usize, index?);
        if word == 0 {
            return None;
        }
        // SAFETY: an entry is nonzero exactly while the by-literal frame that stored it runs (its
        // returns, a throw out of its code and an exit clear it), and holds that frame's closure,
        // which the frame's callee node keeps for the frame's whole extent: the allocator gives
        // it a home across every node of the frame (`regalloc`'s by-literal extents), a
        // callee-saved register or a spill slot across each node that calls and a saved word on
        // the native stack at each slow path's call, which the collector scans; while a frame
        // above runs, the collector also reads the entry (`trace_frame_callees`).
        unsafe { crate::value::Value::from_bits(word) }.as_obj()
    }

    /// ECMA-262 GetActiveScriptOrModule: the source of the innermost execution context whose
    /// ScriptOrModule is not null. Function contexts take their function's (built-in, self-
    /// hosted and host snapshot functions have none); below them lie the script execution
    /// contexts a host pushed for job callbacks (HTML HostCallJobCallback).
    /// Runtime identity above a real transfer floor, then the actual suspended caller across
    /// the Agent. This never searches the target's older contexts before that caller.
    pub(crate) fn active_runtime_origin(&self) -> Option<crate::agent_control::RuntimeOrigin> {
        let mut function = self.fn_frames.len();
        let mut code = self.code_frames.len();
        let mut pushed = self.job_script_contexts.len();
        let mut position = self.call_site;
        loop {
            let depth = function + code;
            if let Some(caller) = &self.caller_origin {
                if depth <= caller.floor as usize {
                    // A newly prepared HostCallJobCallback context can sit at the SAME
                    // function/code depth. It still precedes the inherited caller; older
                    // target job contexts below the separate floor cannot win.
                    if pushed > caller.job_floor
                        && self.job_script_contexts[pushed - 1].0 as usize >= depth
                    {
                        return Some(self.job_script_contexts[pushed - 1].1.clone());
                    }
                    return caller.origin.clone();
                }
            }
            if pushed > 0 && self.job_script_contexts[pushed - 1].0 as usize >= depth {
                pushed -= 1;
                return Some(self.job_script_contexts[pushed].1.clone());
            }
            if depth == 0 {
                return None;
            }
            // An observable splice runs above its containing physical frame. Existing
            // position markers preserve the identity-proven callee for explicit AND implicit
            // callbacks; the splice's hidden slot roots that callee throughout execution.
            // Read one site at a time instead of allocating inline_chain's diagnostic Vec.
            let physical = self.physical_frame(function, code);
            while is_inline_position(position) {
                let Some(site) = inline_site(position) else {
                    return Some(self.closed_runtime_origin());
                };
                let Some(callee) = site.callee.resolve(&mut || self.frame_callee(physical)) else {
                    return Some(self.closed_runtime_origin());
                };
                if let ObjectKind::User(user) = &callee.borrow().kind {
                    if let Some(origin) =
                        user.runtime_origin(self.realm_id, crate::value::heap_id(&self.gc_heap))
                    {
                        return Some(origin);
                    }
                }
                position = site.outer;
            }
            let origin = if code > 0 && self.code_frames[code - 1].depth as usize >= function {
                code -= 1;
                position = self.code_frames[code].call_site;
                self.code_frames[code].origin.clone()
            } else {
                function -= 1;
                position = self.fn_frames[function].call_site;
                match &self.fn_frames[function].callee().borrow().kind {
                    ObjectKind::User(user) => {
                        user.runtime_origin(self.realm_id, crate::value::heap_id(&self.gc_heap))
                    }
                    _ => None,
                }
            };
            if origin.is_some() {
                return origin;
            }
        }
    }

    /// The identity of the record [`Interp::active_runtime_origin`] returns when its walk's first
    /// step decides it, else null: no caller floor at the innermost depth, no job context pushed
    /// at or above it and no splice position, and the innermost context, a code frame or a
    /// function frame, has a record of its own. No count is taken: a closure's creation compares
    /// it with its function's shared record, and walks only when they differ (W2e step 7).
    #[inline]
    pub(crate) fn innermost_runtime_origin_identity(
        &self,
    ) -> *const crate::agent_control::ReferrerRecord {
        let function = self.fn_frames.len();
        let code = self.code_frames.len();
        let depth = function + code;
        let first_step_decides = self
            .caller_origin
            .as_ref()
            .is_none_or(|caller| depth > caller.floor as usize)
            && self
                .job_script_contexts
                .last()
                .is_none_or(|(pushed_at, _)| (*pushed_at as usize) < depth)
            && !is_inline_position(self.call_site);
        if !first_step_decides {
            return std::ptr::null();
        }
        if let Some(frame) = self
            .code_frames
            .last()
            .filter(|frame| frame.depth as usize >= function)
        {
            return frame.origin.as_ref().map_or(std::ptr::null(), Rc::as_ptr);
        }
        let Some(frame) = self.fn_frames.last() else {
            return std::ptr::null();
        };
        match &frame.callee().borrow().kind {
            ObjectKind::User(user) => user.runtime_origin_identity(),
            _ => std::ptr::null(),
        }
    }

    fn closed_runtime_origin(&self) -> crate::agent_control::RuntimeOrigin {
        // Missing active inline metadata violates the compiled-frame contract. It must never
        // turn an originating authorization into the ambient caller/default context.
        Rc::new(crate::agent_control::ReferrerRecord {
            source: None,
            referrer: None,
            authority: crate::agent_control::LoadAuthority {
                agent: crate::value::heap_id(&self.gc_heap),
                owner: crate::agent_access::RealmId::UNPUBLISHED,
                context: 0,
            },
            owner: None,
            realm: None,
            host_context: self.host_job_context,
            kind: crate::agent_control::ReferrerKind::Closed,
            #[cfg(feature = "embed")]
            metadata: None,
            loaded: Default::default(),
        })
    }

    /// The referrer of the active ScriptOrModule (see [`Self::active_runtime_origin`]).
    pub(crate) fn active_script_referrer(&self) -> Option<Rc<str>> {
        self.active_runtime_origin()
            .and_then(|origin| origin.referrer.clone())
    }

    /// HTML HostCallJobCallback steps 4-6: run `operation` with the script execution context
    /// HostMakeJobCallback saved (`script`) pushed below it, when there is one.
    pub(crate) fn with_job_script_context<R>(
        &mut self,
        script: Option<&crate::agent_control::RuntimeOrigin>,
        operation: impl FnOnce(&mut Self) -> R,
    ) -> R {
        let Some(script) = script else {
            return operation(self);
        };
        self.job_script_contexts
            .push((self.context_depth(), script.clone()));
        let result = operation(self);
        self.job_script_contexts.pop();
        result
    }

    /// Run script, module or eval code from `source` in its own code frame.
    pub(crate) fn in_code<T>(
        &mut self,
        source: Option<Rc<ScriptSource>>,
        run: impl FnOnce(&mut Self) -> T,
    ) -> T {
        self.enter_code(source);
        let result = run(self);
        self.leave_code();
        result
    }

    /// `Error.stackTraceLimit` of the current Realm's %Error%, read without side effects like
    /// V8 (an own data property; an accessor counts as absent). None when it is not a Number:
    /// no stack is captured then.
    fn stack_trace_limit(&self) -> Option<usize> {
        let ctor = self.extra_protos.get("%ErrorCtor%")?;
        let ctor = ctor.borrow();
        let property = ctor.props.get("stackTraceLimit")?;
        if property.accessor() {
            return None;
        }
        match (property.value()).view() {
            ValueView::Num(limit) if limit.is_nan() || limit <= 0.0 => Some(0),
            // Infinity (and anything that large) keeps every frame.
            ValueView::Num(limit) => Some(if limit >= usize::MAX as f64 {
                usize::MAX
            } else {
                limit as usize
            }),
            _ => None,
        }
    }

    /// A resource can fail to parse before it has an execution context.
    /// Keep its position ahead of the caller without retaining its text.
    pub(crate) fn make_error_at(
        &self,
        kind: &str,
        message: String,
        origin: &SourceOrigin<'_>,
    ) -> Value {
        let error = self.make_error(kind, message);
        self.place_parse_error(error, origin);
        error
    }

    pub(crate) fn place_parse_error(&self, error: Value, origin: &SourceOrigin<'_>) {
        if let Some(limit) = self.stack_trace_limit().filter(|limit| *limit > 0) {
            let Some(object) = error.as_obj() else {
                return;
            };
            if let ObjectKind::Error(Some(trace)) = &mut object.borrow_mut().kind {
                trace.frames.truncate(limit - 1);
                trace.frames.insert(
                    0,
                    Frame {
                        kind: FrameKind::TopLevel,
                        name: None,
                        source: Some(ScriptSource::new(
                            Rc::from(""),
                            SourceKind::Script,
                            Some(origin),
                        )),
                        position: 0,
                        start: 0,
                        depth: PLACED_DEPTH,
                    },
                );
                trace.lines = None;
                trace.settle_charge();
            };
        }
    }

    /// Capture the current execution contexts, innermost first, for a new error. None when
    /// `Error.stackTraceLimit` is not a Number.
    pub(crate) fn capture_stack_trace(&self, skip: Skip) -> Option<Box<StackTrace>> {
        let limit = self.stack_trace_limit()?;
        let frames = self.capture_frames(skip, limit);
        let mut trace = Box::new(StackTrace {
            frames,
            lines: None,
            charge: Default::default(),
        });
        trace.settle_charge();
        Some(trace)
    }

    #[cfg(feature = "embed")]
    pub(crate) fn script_location(&self) -> Option<(String, u32, u32)> {
        // This is a host diagnostic, independent of Error.stackTraceLimit.
        for frame in self.capture_frames(Skip::None, 8) {
            let Some(source) = frame.source else { continue };
            let offset = if frame.position == NO_POSITION {
                frame.start
            } else {
                frame.position
            };
            let (line, column) = source.line_column(offset);
            return Some((crate::jstr::to_text(&source.url).into_owned(), line, column));
        }
        None
    }

    fn capture_frames(&self, skip: Skip, limit: usize) -> Vec<Frame> {
        let mut frames = Vec::new();
        let mut skipping = matches!(skip, Skip::UntilSeen(_));
        // The position of the context being visited: the innermost runs at `call_site`, each
        // outer one where it called the context above it.
        // Here the checked operation is still running: an error it creates directly belongs
        // at its source offset. The implicit marker suppresses that offset only after a
        // callback has consumed it into its own FnFrame and we visit that frame's caller.
        let mut position = if is_inline_position(self.call_site) {
            self.call_site & !IMPLICIT_INLINE_POSITION
        } else {
            self.call_site
        };
        let mut function = self.fn_frames.len();
        let mut code = self.code_frames.len();
        while frames.len() < limit && (function > 0 || code > 0) {
            let depth = (function + code) as u32;
            // Callees spliced into this context run above it without frames of their own.
            if is_inline_position(position) {
                let physical = self.physical_frame(function, code);
                let (chain, outer) = inline_chain(position, || self.frame_callee(physical));
                for (callee, inner) in chain {
                    if let Skip::UntilSeen(target) = skip {
                        if skipping {
                            skipping = crate::value::Gc::as_ptr(&callee) as usize != target;
                            continue;
                        }
                    }
                    if frames.len() < limit {
                        let inline_depth = if inner == NO_POSITION {
                            depth | INLINE_FRAME_DEPTH
                        } else {
                            PLACED_DEPTH
                        };
                        frames.extend(function_frame(&callee, false, inner, inline_depth));
                    }
                }
                position = outer;
                if frames.len() >= limit {
                    break;
                }
            }
            // A code frame entered at depth d runs above function frames [0, d).
            let frame = if code > 0 && self.code_frames[code - 1].depth as usize >= function {
                code -= 1;
                let entry = &self.code_frames[code];
                let frame = entry.source.as_ref().map(|source| Frame {
                    kind: entry.kind,
                    name: entry.name,
                    source: Some(source.clone()),
                    position,
                    start: entry.start,
                    depth,
                });
                position = entry.call_site;
                frame
            } else {
                function -= 1;
                let entry = &self.fn_frames[function];
                if let Skip::UntilSeen(target) = skip {
                    if skipping {
                        skipping = entry.fn_ptr != target;
                        position = entry.call_site;
                        continue;
                    }
                }
                let frame = function_frame(&entry.callee(), entry.construct, position, depth);
                position = entry.call_site;
                frame
            };
            // Code frames above a skipped function are left out with it.
            if let Some(frame) = frame.filter(|_| !skipping) {
                frames.push(frame);
            }
        }
        if skipping {
            frames.clear();
        }
        frames
    }

    /// The operation at byte `position` of the current context failed with `thrown`: give the
    /// error's frame for this context that position if it has none yet. That frame is the top
    /// one for an error the engine created while the operation ran, or the frame that called
    /// the function that threw through an implicit call (a getter, `valueOf`, …) the operation
    /// made. Errors without such a frame, or not Errors at all, are left alone.
    #[cold]
    #[inline(never)]
    pub(crate) fn place_thrown(&self, thrown: &Abrupt, position: u32) {
        if position == NO_POSITION {
            return;
        }
        let Abrupt::Throw(thrown) = thrown else {
            return;
        };
        let Some(object) = thrown.as_obj() else {
            return;
        };
        if let Some((mut trace, index)) = self.pending_frame(&object) {
            if is_inline_position(position) {
                // The operation belongs to spliced callees: their frames come first.
                let physical = self.physical_frame(self.fn_frames.len(), self.code_frames.len());
                let (chain, outer) = inline_chain(position, || self.frame_callee(physical));
                if trace.frames[index].depth == (self.context_depth() | INLINE_FRAME_DEPTH) {
                    // The callback's capture already expanded the logical splice chain.
                    // Place just its pending innermost frame instead of expanding it twice.
                    trace.frames[index].position = chain.first().map_or(NO_POSITION, |(_, p)| *p);
                    trace.frames[index].depth = PLACED_DEPTH;
                    trace.lines = None;
                    return;
                }
                trace.frames[index].position = outer;
                let inline = chain.iter().filter_map(|(callee, inner)| {
                    function_frame(callee, false, *inner, PLACED_DEPTH)
                });
                trace.frames.splice(index..index, inline);
                if let Some(limit) = self.stack_trace_limit() {
                    trace.frames.truncate(limit);
                }
            } else {
                trace.frames[index].position = position;
            }
            trace.lines = None;
            trace.settle_charge();
        };
    }

    /// A `catch` (or `finally`) of the current context took `caught`: whatever position the
    /// error's frame for this context still lacks stays unknown, and no explicit call is in
    /// progress any more.
    #[cold]
    #[inline(never)]
    pub(crate) fn settle_caught(&mut self, caught: &Value) {
        self.call_site = NO_POSITION;
        let Some(object) = caught.as_obj() else {
            return;
        };
        if let Some((mut trace, index)) = self.pending_frame(&object) {
            trace.frames[index].depth = PLACED_DEPTH;
        };
    }

    /// The thrown Error's unplaced frame for the current context, as (trace, frame index).
    fn pending_frame<'a>(
        &self,
        object: &'a crate::value::Gc,
    ) -> Option<(std::cell::RefMut<'a, StackTrace>, usize)> {
        let object = object.try_borrow_mut().ok()?;
        let depth = self.context_depth();
        let trace = std::cell::RefMut::filter_map(object, |object| match &mut object.kind {
            ObjectKind::Error(Some(trace)) => Some(&mut **trace),
            _ => None,
        })
        .ok()?;
        let index = trace.frames.iter().position(|frame| {
            (frame.depth == depth || frame.depth == (depth | INLINE_FRAME_DEPTH))
                && frame.position == NO_POSITION
        })?;
        Some((trace, index))
    }
}

/// The frame of a call to `callee`, or None for a function that stays out of stack traces:
/// platform code from a host snapshot, which has neither source text nor a position.
fn function_frame(
    callee: &crate::value::Gc,
    construct: bool,
    position: u32,
    depth: u32,
) -> Option<Frame> {
    let object = callee.borrow();
    let name = match (object.props.get("name").map(|property| property.value()))
        .map(|__value| (__value).view())
    {
        Some(ValueView::Str(name)) if !name.is_empty() => Some(name),
        _ => None,
    };
    let kind = if construct {
        FrameKind::Constructor
    } else {
        FrameKind::Function
    };
    let ObjectKind::User(user) = &object.kind else {
        return Some(Frame {
            kind: FrameKind::Native,
            name,
            source: None,
            position,
            start: 0,
            depth,
        });
    };
    let func = &user.func;
    match &func.script {
        Some(source) if !func.self_hosted => Some(Frame {
            kind,
            name,
            source: Some(source.clone()),
            position,
            start: func.start,
            depth,
        }),
        // Self-hosted built-ins, and snapshot code that kept its source text, print as built-ins.
        _ if func.self_hosted || func.source.is_some() => Some(Frame {
            kind: FrameKind::Native,
            name,
            source: None,
            position,
            start: 0,
            depth,
        }),
        _ => None,
    }
}

// P1 S2: frame names are engine strings, so frames are traced wherever they are held.

impl crate::gc_trace::GcTrace for Frame {
    fn trace_gc(&self, sink: &mut dyn crate::gc_trace::GcSink) {
        let Frame {
            kind: _,
            name,
            source: _, // Rust-heap source text
            position: _,
            start: _,
            depth: _,
        } = self;
        crate::gc_trace::GcTrace::trace_gc(name, sink);
    }
}

impl crate::gc_trace::GcTrace for StackTrace {
    fn trace_gc(&self, sink: &mut dyn crate::gc_trace::GcSink) {
        let StackTrace {
            frames,
            lines: _,
            charge: _,
        } = self;
        crate::gc_trace::GcTrace::trace_gc(frames, sink);
    }
}

impl crate::gc_trace::GcTrace for CodeFrame {
    fn trace_gc(&self, sink: &mut dyn crate::gc_trace::GcSink) {
        let CodeFrame {
            kind: _,
            name,
            source: _,
            origin, // actual immutable source-owner and Realm edges
            start: _,
            depth: _,
            call_site: _,
        } = self;
        crate::gc_trace::GcTrace::trace_gc(name, sink);
        crate::gc_trace::GcTrace::trace_gc(origin, sink);
    }
}

impl crate::gc_trace::GcTrace for ResumedFrame {
    fn trace_gc(&self, sink: &mut dyn crate::gc_trace::GcSink) {
        let ResumedFrame {
            kind: _,
            name,
            source: _,
            origin, // actual immutable source-owner and Realm edges
            start: _,
            function: _, // an identity, kept alive by its call while it runs
        } = self;
        crate::gc_trace::GcTrace::trace_gc(name, sink);
        crate::gc_trace::GcTrace::trace_gc(origin, sink);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_inline_sites_keep_positions_live_until_the_last_chunk() {
        let mut engine = crate::Engine::new();
        // The callee lives until the collection below finds it unreachable; no handle
        // in this frame may retain it (the stack is scanned).
        let pin =
            crate::gc_test::in_frame(|| crate::value::Gc::downgrade(&engine.interp.new_object()));
        let (mut sites, positions) = InlineSites::register(vec![
            InlineSite {
                callee: InlineCallee::Static(pin.clone()),
                inner: 11,
                outer: 37,
            },
            InlineSite {
                callee: InlineCallee::Static(pin.clone()),
                inner: 19,
                outer: inline_position(0),
            },
        ]);
        sites.set_implicit_positions(vec![NO_POSITION, positions[1]].into_boxed_slice());
        let clone = sites.clone();
        let mut visitor = crate::memory::Visitor::default();
        assert!(sites.scan_retained_memory(&mut visitor) > 0);
        assert_eq!(
            clone.scan_retained_memory(&mut visitor),
            0,
            "charge shared metadata once"
        );
        drop(sites);
        assert_eq!(clone.implicit_position(1), positions[1]);
        let inner = inline_site(positions[1]).expect("the clone owns both registered identities");
        assert_eq!(inner.outer, positions[0]);
        assert_eq!(inline_site(inner.outer).unwrap().outer, 37);
        engine.interp.gc_collect();
        assert!(
            !crate::gc_test::alive(&pin),
            "inline metadata must retain no JavaScript owner"
        );
        assert!(
            inline_site(positions[1]).is_some(),
            "a dead weak callee does not release IDs"
        );
        drop(clone);
        assert!(inline_site(positions[0]).is_none());
        assert!(inline_site(positions[1]).is_none());
    }

    #[test]
    fn line_and_utf16_column() {
        let text: Rc<str> = "ab\ncαβ😀x\r\ny\u{2028}z".into();
        let source = ScriptSource::new(text.clone(), SourceKind::Script, None);
        let at = |needle: &str| text.find(needle).unwrap() as u32;
        assert_eq!(source.line_column(0), (1, 1));
        assert_eq!(source.line_column(at("b")), (1, 2));
        assert_eq!(source.line_column(at("c")), (2, 1));
        // Greek letters are one unit each, the emoji two.
        assert_eq!(source.line_column(at("x")), (2, 6));
        assert_eq!(source.line_column(at("y")), (3, 1));
        assert_eq!(source.line_column(at("z")), (4, 1));
        let origin = SourceOrigin {
            url: "https://example.com/",
            line: 9,
            column: 4,
        };
        let shifted = ScriptSource::new(text.clone(), SourceKind::Script, Some(&origin));
        assert_eq!(shifted.line_column(at("b")), (10, 6));
        assert_eq!(shifted.line_column(at("y")), (12, 1));
    }

    /// A column far from its line start is the difference of sampled prefix counts: it must
    /// equal the direct UTF-16 count at every character boundary, across sample blocks, for
    /// text mixing ASCII, two- and three-byte characters, astral characters and the scalars
    /// that stand for lone surrogates (ECMA-262 §6.1.4 string code units).
    #[test]
    fn long_line_columns_match_a_direct_utf16_count() {
        let pieces = ["a", "bc", "é", "€", "😀", "\u{10F800}", "\u{10FFFF}", "xyz"];
        let mut text = String::new();
        let mut seed = 0x2545f491u32;
        while text.len() < 5 * UNIT_BLOCK + 300 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            text.push_str(pieces[(seed >> 24) as usize % pieces.len()]);
            if seed.is_multiple_of(2503) {
                text.push('\n');
            }
        }
        let text: Rc<str> = text.into();
        let source = ScriptSource::new(text.clone(), SourceKind::Script, None);
        let starts = line_starts(&text);
        for (offset, _) in text.char_indices().step_by(7) {
            let line = starts.partition_point(|&start| start as usize <= offset) - 1;
            let start = starts[line] as usize;
            let expected = crate::jstr::unit_len(&text[start..offset]) as u32 + 1;
            assert_eq!(
                source.line_column(offset as u32).1,
                expected,
                "offset {offset}"
            );
        }
    }
}
