//! Live legacy platform objects (Web IDL 8f182624, internal methods and
//! #dfn-named-property-visibility). Native membership queries have no JS
//! effects; indexed/named value getters remain ordinary traced callables.

use crate::interpreter::HostIndexMode;
use crate::interpreter::{Abrupt, Interp};
use crate::value::ValueView;
use crate::value::{Gc, Value};

impl Interp {
    /// GetOwnProperty for a static Web IDL indexed view may reuse its
    /// materialized values. Only the embedding can attest that the getter
    /// always returns these identities and has no observable effects. Check
    /// the engine facts here: no live query, no holes or accessors, and no
    /// later writes or deletes. The same traced side-table edge now holds
    /// the array. Its barrier also covers promotion after a minor collection.
    #[cfg(feature = "embed")]
    pub(crate) fn publish_frozen_host_indices(&mut self, target: &Value, values: &Value) -> bool {
        use crate::value::{word_block::KIND_FROZEN, ObjectKind, PACK_EMPTY};
        let (Some(object), Some(array)) = (target.as_obj(), values.as_obj()) else {
            return false;
        };
        let key = Gc::as_ptr(&object) as usize;
        let Some(properties) = self.host_indexed.get(&key) else {
            return false;
        };
        if properties.live.is_some() || properties.mode != HostIndexMode::ReadOnly {
            return false;
        }
        let body = array.borrow();
        if !matches!(body.kind, ObjectKind::Array)
            || !body.ic_plain()
            || body.extensible()
            || body.props.word_integrity() & KIND_FROZEN == 0
            || !body.props.element_words().is_some_and(|words| {
                words.len() == properties.length as usize && !words.contains(&PACK_EMPTY)
            })
        {
            return false;
        }
        drop(body);
        let properties = self
            .host_indexed
            .get_mut(&self.gc_heap, &key)
            .expect("checked indexed view");
        properties.source = *values;
        properties.mode = HostIndexMode::Frozen;
        true
    }

    #[inline]
    pub(crate) fn frozen_host_indices(&self, object: &Gc) -> Option<(Gc, u32)> {
        if self.host_indexed.is_empty() {
            return None;
        }
        let view = self.host_indexed.get(&(Gc::as_ptr(object) as usize))?;
        if view.mode != HostIndexMode::Frozen {
            return None;
        }
        Some((view.source.as_obj()?, view.length))
    }

    #[cfg(feature = "embed")]
    pub(crate) fn enable_live_property_setter(&mut self, target: &Value) -> Result<(), Value> {
        if let Some(object) = target.as_obj() {
            let key = Gc::as_ptr(&object) as usize;
            if let Some(view) = self.host_indexed.get_mut(&self.gc_heap, &key) {
                if view.mode == HostIndexMode::ReadOnly && view.live.is_some() {
                    view.mode = HostIndexMode::Writable;
                    return Ok(());
                }
            }
        }
        Err(self.make_error("TypeError", "expected a live read-only property view"))
    }

    /// Web IDL #invoke-named-setter / #invoke-indexed-setter. A named-only
    /// platform object also treats canonical array indices as string names.
    /// An indexed collection's non-index named properties stay read-only.
    pub(crate) fn host_setter_for(&self, object: &Gc, key: &str) -> Option<(Value, Option<u32>)> {
        if self.host_indexed.is_empty() || Self::is_sym_key(key) {
            return None;
        }
        let view = self.host_indexed.get(&(Gc::as_ptr(object) as usize))?;
        if view.mode != HostIndexMode::Writable {
            return None;
        }
        if view.live.as_ref()?.overriding.is_some() {
            Some((view.source, None))
        } else {
            Some((view.source, Some(crate::value::canonical_index(key)?)))
        }
    }

    pub(crate) fn invoke_host_setter(
        &mut self,
        object: &Gc,
        key: &str,
        value: Value,
    ) -> Result<(), Abrupt> {
        let (callback, index) = self
            .host_setter_for(object, key)
            .expect("checked host setter");
        let key = match index {
            Some(index) => Value::Num(index as f64),
            None => crate::value::string_key_value(key),
        };
        self.call_callback(callback, Value::Obj(*object), &[key, value])
            .map(|_| ())
    }

    /// Web IDL #legacy-platform-object-delete. Only a visible named
    /// property has a deleter. Unsupported names fall through to ordinary
    /// deletion, and a getter without a deleter returns false.
    pub(crate) fn host_named_delete(
        &mut self,
        object: &Gc,
        key: &str,
    ) -> Result<Option<bool>, Abrupt> {
        if !self.host_named_visible(object, key)? {
            return Ok(None);
        }
        let Some((callback, None)) = self.host_setter_for(object, key) else {
            return Ok(Some(false));
        };
        self.call_callback(
            callback,
            Value::Obj(*object),
            &[
                crate::value::string_key_value(key),
                Value::Undefined,
                Value::Bool(true),
            ],
        )?;
        Ok(Some(true))
    }

    pub(crate) fn host_named_supported(&self, object: &Gc, key: &str) -> bool {
        if object.borrow().ic_plain() || Self::is_sym_key(key) {
            return false;
        }
        self.host_indexed
            .get(&(Gc::as_ptr(object) as usize))
            .and_then(|properties| properties.live.as_ref())
            .is_some_and(|live| {
                if let Some(lookup) = live.overriding {
                    return self.with_host_query(|interp| {
                        lookup(interp, &live.state, crate::value::decode_string_key(key))
                    });
                }
                live.names.is_some_and(|names| {
                    let supported = self.with_host_query(|interp| names(interp, &live.state));
                    supported
                        .iter()
                        .any(|name| name == crate::value::decode_string_key(key))
                })
            })
    }

    pub(crate) fn host_named_visible(&mut self, object: &Gc, key: &str) -> Result<bool, Abrupt> {
        if self.host_indexed.is_empty() || object.borrow().ic_plain() || Self::is_sym_key(key) {
            return Ok(false);
        }
        let Some(live) = self
            .host_indexed
            .get(&(Gc::as_ptr(object) as usize))
            .and_then(|p| p.live.as_ref())
            .filter(|live| live.names.is_some())
        else {
            return Ok(false);
        };
        // Web IDL #dfn-named-property-visibility. A real own property,
        // including an unforgeable, wins even with [LegacyOverrideBuiltIns].
        if let Some(lookup) = live.overriding {
            return Ok(!object.borrow().props.contains(key)
                && self.with_host_query(|interp| {
                    lookup(interp, &live.state, crate::value::decode_string_key(key))
                }));
        }
        // Native supported-name queries are pure. Ordinary own/prototype
        // properties can disprove visibility without constructing all names.
        // Stop this proof at an exotic object; its traps retain spec ordering.
        if object.borrow().props.contains(key)
            || crate::value::canonical_index(key)
                .is_some_and(|index| index < self.host_indexed_len(object).unwrap_or(0))
        {
            return Ok(false);
        }
        let mut prototype = object.borrow().proto;
        while let Some(current) = prototype {
            let current = current.borrow();
            if !current.ic_plain() {
                break;
            }
            if current.props.contains(key) {
                return Ok(false);
            }
            prototype = current.proto;
        }
        if !self.host_named_supported(object, key) {
            return Ok(false);
        }
        let mut prototype = crate::builtins::js_get_prototype_of(self, &Value::Obj(*object))
            .map_err(Abrupt::Throw)?;
        while matches!((prototype).view(), ValueView::Obj(_)) {
            if crate::builtins::has_own_property_trapped(self, &prototype, key)
                .map_err(Abrupt::Throw)?
            {
                return Ok(false);
            }
            prototype =
                crate::builtins::js_get_prototype_of(self, &prototype).map_err(Abrupt::Throw)?;
        }
        Ok(true)
    }

    pub(crate) fn host_named_own_value(
        &mut self,
        object: &Gc,
        key: &str,
    ) -> Result<Option<Value>, Abrupt> {
        if !self.host_named_visible(object, key)? {
            return Ok(None);
        }
        let getter = self
            .host_indexed
            .get(&(Gc::as_ptr(object) as usize))
            .and_then(|properties| properties.live.as_ref())
            .and_then(|live| live.named_getter)
            .expect("named membership requires a getter");
        self.call_callback(
            getter,
            Value::Obj(*object),
            &[crate::value::string_key_value(key)],
        )
        .map(Some)
    }

    pub(crate) fn host_platform_enumerable(
        &mut self,
        object: &Gc,
        key: &str,
    ) -> Result<Option<bool>, Abrupt> {
        self.host_indexed_own_value(object, key)
            .map(|value| value.map(|_| self.host_property_enumerable(object, key)))
    }

    pub(crate) fn host_overrides_builtins(&self, object: &Gc) -> bool {
        self.host_indexed
            .get(&(Gc::as_ptr(object) as usize))
            .and_then(|p| p.live.as_ref())
            .is_some_and(|live| live.overriding.is_some())
    }

    pub(crate) fn host_property_enumerable(&self, object: &Gc, key: &str) -> bool {
        crate::value::canonical_index(key).is_some() || self.host_overrides_builtins(object)
    }

    pub(crate) fn host_named_keys(&mut self, object: &Gc) -> Result<Vec<String>, Abrupt> {
        let Some(live) = self
            .host_indexed
            .get(&(Gc::as_ptr(object) as usize))
            .and_then(|properties| properties.live.clone())
        else {
            return Ok(Vec::new());
        };
        let Some(names) = live.names else {
            return Ok(Vec::new());
        };
        let mut result = Vec::new();
        let supported = self.with_host_query(|interp| names(interp, &live.state));
        for name in supported {
            let name = crate::value::encode_owned_string_key(name);
            let visible = if live.overriding.is_some() {
                !object.borrow().props.contains(&name)
            } else {
                self.host_named_visible(object, &name)?
            };
            if visible {
                result.push(name);
            }
        }
        Ok(result)
    }

    /// [[DefineOwnProperty]] tests supported names even when a prototype
    /// property makes them invisible; existing ordinary expandos can be redefined.
    pub(crate) fn host_named_reject_define(&self, object: &Gc, key: &str) -> bool {
        (!object.borrow().props.contains(key) || self.host_overrides_builtins(object))
            && self.host_named_supported(object, key)
    }
}

#[cfg(all(test, feature = "embed"))]
mod tests {
    use crate::embed::{Ctx, Value};
    use crate::{bytecode::Tier, Completion, Engine};

    /// The state's `length`, read natively (the test reads the engine's object directly).
    fn length<'s>(_: &Ctx<'s>, state: &Value<'s>) -> u32 {
        state
            .as_internal()
            .as_obj()
            .unwrap()
            .borrow()
            .props
            .get("length")
            .unwrap()
            .value()
            .as_num_opt()
            .unwrap() as u32
    }
    fn names<'s>(ctx: &Ctx<'s>, state: &Value<'s>) -> Vec<String> {
        if length(ctx, state) == 0 {
            Vec::new()
        } else {
            ["named", "hidden", "99"]
                .into_iter()
                .map(str::to_owned)
                .collect()
        }
    }
    fn run(engine: &mut Engine, source: &str) -> String {
        match engine.eval(source, false).expect("fixture parses") {
            Completion::Value(value) => value,
            Completion::Throw { name, message } => panic!("{name}: {message}"),
        }
    }
    fn value<'s>(cx: &mut Ctx<'s>, source: &str) -> Value<'s> {
        cx.eval_value(source)
            .expect("fixture parses")
            .unwrap_or_else(|_| panic!("fixture evaluates"))
    }
    fn setup(tier: Tier) -> Engine {
        let mut engine = Engine::new();
        engine.set_tier(tier);
        engine.set_tier_threshold(0);
        engine.scope(|cx| {
            let state = value(cx, "globalThis.collectionState={length:3};collectionState");
            let target = value(
                cx,
                "globalThis.liveCollection=Object.create({hidden:42});liveCollection",
            );
            let getter = value(cx, "(key)=>typeof key==='number' ? key+10 : key+' value'");
            cx.install_live_readonly_indexed_properties(
                &target,
                state,
                length,
                getter,
                Some((names, getter)),
            )
            .unwrap_or_else(|_| panic!("live collection installs"));
        });
        engine
    }

    #[test]
    fn writable_live_properties_dispatch_only_the_relevant_web_idl_methods() {
        for tier in [Tier::Interp, Tier::Bytecode, Tier::Jit] {
            let mut engine = setup(tier);
            engine.scope(|cx| {
                let state = value(cx, "globalThis.namedState={length:3};namedState");
                let named = value(
                    cx,
                    r#"
                    globalThis.log=[];
                    globalThis.namedView=Object.create({
                        set hidden(v){throw Error('prototype setter')},
                        set fresh(v){throw Error('creation setter')}
                    }); namedView"#,
                );
                let callback = value(
                    cx,
                    r#"(function(key,v,del) {
                    if(this!==namedView || typeof key!=='string')throw Error('named receiver');
                    if(arguments.length===1)return namedState[key];
                    if(del){log.push('delete '+key);namedState.length=0;return;}
                    if(v==='throw')throw Error('aborted');
                    log.push('set '+key);
                    namedState[key]=v;
                })"#,
                );
                cx.install_overriding_named_properties(
                    &named,
                    state,
                    names,
                    |cx, s, k| length(cx, s) != 0 && matches!(k, "named" | "hidden" | "99"),
                    callback,
                )
                .unwrap_or_else(|_| panic!("install names"));
                cx.enable_live_property_setter(&named)
                    .unwrap_or_else(|_| panic!("named setter"));
                assert!(cx.enable_live_property_setter(&named).is_err());
                let indexed = value(
                    cx,
                    "globalThis.indexedView=Object.create({set 0(v){throw 1}});indexedView",
                );
                let state = value(cx, "globalThis.indexedState={length:0};indexedState");
                let callback = value(
                    cx,
                    r#"(function(key,v) {
                    if(this!==indexedView || typeof key!=='number')throw Error('index receiver');
                    if(arguments.length===1)return indexedState[key];
                    indexedState.length=Math.max(indexedState.length,key+1);
                    indexedState[key]=v;
                })"#,
                );
                let named_getter = value(cx, "()=>42");
                cx.install_live_readonly_indexed_properties(
                    &indexed,
                    state,
                    length,
                    callback,
                    Some((names, named_getter)),
                )
                .unwrap_or_else(|_| panic!("install indices"));
                cx.enable_live_property_setter(&indexed)
                    .unwrap_or_else(|_| panic!("index setter"));
                cx.collect_garbage_for_host();
            });
            let result = run(
                &mut engine,
                r#"(() => {
                "use strict";
                const n=namedView, c=indexedView;
                const check=(v,msg)=>{if(!v)throw Error(msg)};
                const desc=(o,k,v)=>{
                    const d=Object.getOwnPropertyDescriptor(o,k);
                    check(d && d.writable && d.enumerable && d.configurable && d.value===v,'descriptor '+k);
                };
                for(const [o,k] of [[n,"named"],[c,"0"]]){
                    check(!Reflect.defineProperty(o,k,{get(){}}),'getter');
                    check(!Reflect.defineProperty(o,k,{set(v){}}),'setter');
                    check(!Reflect.defineProperty(o,k,{configurable:true}),'generic');
                    check(Reflect.defineProperty(o,k,{value:7,writable:false,enumerable:false,configurable:false}),'define');
                    desc(o,k,7);
                    check(Reflect.set(o,k,8),'reflect');
                    desc(o,k,8);
                    const own={};check(Reflect.set(o,k,12,own),'foreign receiver');
                    check(o[k]===8 && own[k]===12,'foreign set');
                    const child=Object.create(o);child[k]=13;
                    check(o[k]===8 && child[k]===13,'inherited set');
                    check(Reflect.set({},k,14,o),'receiver define');
                    desc(o,k,14);
                    const s=Symbol();o[s]=19;check(o[s]===19 && delete o[s],'symbol');
                    check(!Reflect.preventExtensions(o),'prevent extensions');
                }
                check(!Reflect.deleteProperty(c,'0') && Reflect.deleteProperty(c,'4'),'delete indices');
                c[2]=21;desc(c,2,21);
                check(!Reflect.defineProperty(c,'named',{value:55}) && c.named===42,'readonly named');
                n.hidden=30;n[99]=40;n.fresh=22;
                check(namedState.fresh===22 && n.hidden===30 && n[99]===40,'named setter');
                try { n.hidden='throw';throw Error('expected exception') } catch(e){check(e.message==='aborted','abrupt')}
                check(delete n.hidden && !Object.hasOwn(n,'named'),'delete named');
                check(delete n.hidden,'absent');
                namedState.length=3;
                check(Reflect.deleteProperty(n,'99') && !Object.hasOwn(n,'99'),'reflect delete');
                return log.join('|');
            })()"#,
            );
            assert_eq!(
                result,
                "set named|set named|set named|set hidden|set 99|set fresh|delete hidden|delete 99",
                "{tier:?}"
            );
        }
    }

    #[test]
    fn frozen_indexed_view_preserves_lookup_order_and_ordinary_properties() {
        for tier in [Tier::Interp, Tier::Bytecode, Tier::Jit] {
            let mut engine = setup(tier);
            engine.scope(|cx| {
                let target=value(cx,"globalThis.fixedList={length:4}; fixedList");
                let live=value(cx,"liveCollection");
                let getter=value(cx,"globalThis.called=0; (index)=>{ called++; return [node,NaN,-0,undefined][index]; }");
                cx.install_readonly_indexed_properties(&target,4,getter).unwrap_or_else(|_|panic!("install"));
                let initial=value(cx,"globalThis.node={}; fixedList[0]===node && called===1");
                assert!(cx.to_boolean(&initial));
                for invalid in ["[1,2,3,4]","Object.seal([1,2,3,4])","Object.freeze([1,2,3])",
                    "Object.freeze([1,,3,4])","Object.freeze([1,2,3,4,5])",
                    "Object.freeze(Object.defineProperty([1,2,3,4],'2',{get(){throw 1}}))"] {
                    let bad=value(cx,invalid);
                    assert!(!cx.publish_frozen_indexed_values(&target,&bad),"{invalid}");
                }
                let bad=value(cx,"Object.freeze([1,2,3])");
                assert!(!cx.publish_frozen_indexed_values(&live,&bad));
                // Publish from an older object to fresh values.
                cx.collect_garbage_for_host();
                let values=value(cx,"Object.freeze([node,NaN,-0,undefined])");
                assert!(cx.publish_frozen_indexed_values(&target,&values));
                assert!(!cx.publish_frozen_indexed_values(&target,&values));
            });
            engine.scope(|cx| cx.collect_garbage_for_host());
            let outcome = run(
                &mut engine,
                r#"
                const a=Array.prototype, o=fixedList, log=[];
                Object.defineProperty(o,'length',{configurable:true,get(){log.push('L');return 4}});
                const d=Object.getOwnPropertyDescriptor(o,0);
                const result=[o[0]===node,d.value===node,d.writable,d.enumerable,d.configurable,
                  a.indexOf.call(o,node),a.includes.call(o,NaN),a.indexOf.call(o,NaN),
                  a.lastIndexOf.call(o,0),a.indexOf.call(o,undefined,-1),
                  a.indexOf.call(o,0,{valueOf(){log.push('F'); return 1}})];
                Object.defineProperty(o,'length',{value:1,configurable:true});
                result.push(a.indexOf.call(o,0));
                // Longer lengths must check real inherited properties.
                Object.setPrototypeOf(o,{get 4(){log.push('P');return 42}});
                Object.defineProperty(o,'length',{value:5});
                result.push(a.indexOf.call(o,42),a.lastIndexOf.call(o,42),a.includes.call(o,42));
                let traps=0;
                const proxy=new Proxy(o,{get(t,k,r){traps++;return Reflect.get(t,k,r)}});
                result.push(a.indexOf.call(proxy,node),traps,called,log.join(''));
                result.join('|')
            "#,
            );
            assert_eq!(
                outcome, "true|true|false|true|true|0|true|-1|2|3|2|-1|4|4|true|0|2|1|LLLLLLFPPP",
                "{tier:?}"
            );
        }
    }

    #[test]
    fn overriding_named_getter_is_enumerable_and_has_no_indexed_properties() {
        for tier in [Tier::Interp, Tier::Bytecode, Tier::Jit] {
            let mut engine = Engine::new();
            engine.set_tier(tier);
            engine.set_tier_threshold(0);
            engine.scope(|cx| {
                let state = value(cx, "globalThis.collectionState={length:3};collectionState");
                let target = value(
                    cx,
                    "globalThis.liveCollection=Object.create({hidden:42});liveCollection",
                );
                let getter = value(cx, "(key)=>key+' value'");
                cx.install_overriding_named_properties(
                    &target,
                    state,
                    names,
                    |cx, state, key| {
                        length(cx, state) != 0 && matches!(key, "hidden" | "named" | "99")
                    },
                    getter,
                )
                .unwrap_or_else(|_| panic!("named getter installs"));
            });
            assert_eq!(
                run(
                    &mut engine,
                    r#"(()=>{
                const c=liveCollection, check=(ok,m)=>{if(!ok)throw Error(m)};
                for(let n=0;n<6;n++) {
                    const active=n%2===0;
                    collectionState.length=active?3:0;
                    check(c.hidden===(active?'hidden value':42),'prototype precedence');
                    check(c[99]===(active?'99 value':undefined),'numeric name');
                    check(('named' in c)===active,'membership');
                }
                c.named='own'; c[1]='ordinary'; collectionState.length=3;
                check(c.named==='own'&&c[1]==='ordinary','expandos');
                check(!Reflect.defineProperty(c,'named',{value:1}),'reject supported expando definition');
                check(Reflect.deleteProperty(c,'named')&&c.named==='named value','reveal');
                const desc=Object.getOwnPropertyDescriptor(c,'hidden');
                check(desc.enumerable&&!desc.writable&&desc.configurable,'descriptor');
                check(Reflect.ownKeys(c).join()==='named,hidden,99,1','keys '+Reflect.ownKeys(c));
                check(Object.keys(c).join()==='named,hidden,99,1','enumerable keys');
                check(Object.values(c).join()==='named value,hidden value,99 value,ordinary','values');
                check(Object.hasOwn(c,'99')&&c.propertyIsEnumerable('named'),'enumerability');
                check(!Reflect.deleteProperty(c,'99')&&!Reflect.set(c,'hidden',0),'read-only');
                check(!Reflect.preventExtensions(c),'extensible');
                return 'ok';
            })()"#
                ),
                "ok",
                "{tier:?}"
            );
        }
    }

    #[test]
    fn live_collections53_internal_methods_and_named_visibility() {
        for tier in [Tier::Interp, Tier::Bytecode, Tier::Jit] {
            let mut engine = setup(tier);
            assert_eq!(
                run(
                    &mut engine,
                    r#"(() => {
                const c=liveCollection, check=(x,s)=>{if(!x)throw Error(s)};
                check(c[0]===10 && c.named==='named value' && c.hidden===42,'read');
                check(c[99]===undefined && c['01']===undefined,'array index boundary');
                const d=Object.getOwnPropertyDescriptor(c,'named');
                check(d.value==='named value' && !d.writable && !d.enumerable && d.configurable,'named descriptor');
                check(Object.keys(c).join()==='0,1,2','enumerability');
                check(Reflect.ownKeys(c).join()==='0,1,2,named,99','own key order');
                check(!Reflect.defineProperty(c,'hidden',{value:1}),'hidden supported name definition');
                check(!Reflect.set(c,'named',1) && !Reflect.deleteProperty(c,'named'),'named write/delete');
                check(!Reflect.set(c,'9',1) && !Reflect.defineProperty(c,'9',{value:1}),'unsupported index writes');
                check(Reflect.deleteProperty(c,'9') && !Reflect.deleteProperty(c,'1'),'indexed delete');
                c.extra=5;check(c.extra===5 && Object.assign({},c).extra===5,'expando');
                check(!Reflect.preventExtensions(c),'extensibility');
                const p=new Proxy(c,{});
                check(p.named==='named value' && !Object.getOwnPropertyDescriptor(p,'named').enumerable,'proxy forwarding');
                collectionState.length=1;
                check(c[1]===undefined && Reflect.ownKeys(c).join()==='0,named,99,extra','live shrink');
                collectionState.length=0;
                check(!('named' in c) && Reflect.deleteProperty(c,'named'),'empty names');
                check(Reflect.defineProperty(c,'named',{value:7,configurable:true}),'expando before supported name');
                collectionState.length=3;
                check(c.named===7 && Reflect.deleteProperty(c,'named') && c.named==='named value','expando precedence');
                return 'ok';
            })()"#
                ),
                "ok",
                "{tier:?}"
            );
        }
    }

    #[test]
    fn live_collections53_exotic_prototype_order_and_shrinking_enumeration() {
        let mut engine = setup(Tier::Jit);
        assert_eq!(
            run(
                &mut engine,
                r#"(() => {
            const c=liveCollection;let calls=0;
            Object.setPrototypeOf(c,new Proxy({},{
                getOwnPropertyDescriptor(t,p){calls++;if(p==='named')throw Error('visible query');},
                getPrototypeOf(){calls++;return null}
            }));
            if(c.absent!==undefined || calls!==0)throw Error('unsupported name inspected prototype');
            let error=false;try{Object.getOwnPropertyDescriptor(c,'named')}catch(e){error=e.message==='visible query'}
            if(!error)throw Error('visibility did not propagate abrupt completion');
            Object.setPrototypeOf(c,null);
            return 'ok';
        })()"#
            ),
            "ok"
        );
        engine.scope(|cx| {
            let state = value(cx, "collectionState");
            let target = value(cx, "globalThis.shrinking=Object.create(null);shrinking");
            let getter = value(
                cx,
                "index=>{if(index===0)collectionState.length=1;return index+20}",
            );
            cx.install_live_readonly_indexed_properties(&target, state, length, getter, None)
                .unwrap_or_else(|_| panic!("install"));
        });
        assert_eq!(
            run(
                &mut engine,
                "collectionState.length=3;Object.keys({...shrinking}).join()"
            ),
            "0"
        );
    }

    #[test]
    fn live_collections53_state_and_getters_are_traced_without_pinning_cycles() {
        let mut engine = setup(Tier::Jit);
        // The target lives only in this helper frame (the collector scans the stack).
        let pointer = crate::gc_test::in_frame(|| {
            engine.scope(|cx| {
                let target = value(cx, "liveCollection");
                crate::gc_test::HiddenAddress::of(target.as_internal())
            })
        });
        run(
            &mut engine,
            "collectionState.owner=liveCollection;collectionState=null;liveCollection=null",
        );
        engine.collect_garbage_at_idle();
        assert!(!pointer.in_map(&engine.interp.host_indexed));
    }
}
