//! ECMA-262 #sec-set-immutable-prototype and WHATWG HTML
//! #windowproxy-{setprototypeof,isextensible,preventextensions}: the essential internal methods
//! a host selects with `Ctx::set_host_object_invariants`.

use crate::embed::Value;
use crate::realm_inline_guard_tests::TIERS;
use crate::{Completion, Engine};

fn eval(engine: &mut Engine, source: &str) -> String {
    match engine
        .eval(source, false)
        .expect("host object fixture parses")
    {
        Completion::Value(value) => value,
        Completion::Throw { name, message } => panic!("{name}: {message}"),
    }
}

#[test]
fn host_object_semantics_window_style_invariants_and_proxy_checks() {
    for tier in TIERS {
        let mut engine = Engine::new();
        engine.set_tier(tier);
        engine.set_tier_threshold(0);
        assert!(engine.scope(|cx| {
            let window = cx.global_this();
            cx.set_host_object_invariants(&window, true, true)
        }));
        assert_eq!(
            eval(
                &mut engine,
                r#"(() => {
            const check=(ok,label)=>{if(!ok)throw Error(label)};
            const object=globalThis, prototype=Object.getPrototypeOf(object);
            check(Reflect.setPrototypeOf(object,prototype)&&!Reflect.setPrototypeOf(object,{}),'immutable');
            let error='';try{Object.setPrototypeOf(object,{})}catch(e){error=e.name}
            check(error==='TypeError'&&Object.getPrototypeOf(object)===prototype,'setPrototypeOf');
            error='';try{object.__proto__={}}catch(e){error=e.name}
            check(error==='TypeError'&&Object.getPrototypeOf(object)===prototype,'__proto__');
            check(Reflect.isExtensible(object)&&!Reflect.preventExtensions(object),'extensible');
            for(const operation of [Object.preventExtensions,Object.seal,Object.freeze]) {
                error='';try{operation(object)}catch(e){error=e.name}
                check(error==='TypeError'&&Reflect.isExtensible(object),'integrity level');
            }
            object.expando=42;check(object.expando===42,'expando');
            const wrapped=new Proxy(object,{preventExtensions(){return true}});
            error='';try{Reflect.preventExtensions(wrapped)}catch(e){error=e.name}
            check(error==='TypeError','Proxy invariant');
            const forwarded=new Proxy(object,{});
            check(!Reflect.preventExtensions(forwarded)&&!Reflect.setPrototypeOf(forwarded,{}),'Proxy forwarding');
            const copy=Object.assign({},object);
            check(Reflect.setPrototypeOf(copy,{})&&Reflect.preventExtensions(copy),'copy has no host rules');
            object['#\0hostAlwaysExtensible']=false;delete object['#\0hostImmutablePrototype'];
            check(!Reflect.preventExtensions(object)&&!Reflect.setPrototypeOf(object,{}),'author properties cannot replace internal slots');
            return 'host-object-ok';
        })()"#
            ),
            "host-object-ok",
            "{tier:?}"
        );
    }
}

#[test]
fn host_object_semantics_configuration_refuses_proxies_and_existing_integrity_levels() {
    let mut engine = Engine::new();
    engine.scope(|cx| {
        let object = cx.new_object_with_proto(&Value::Null);
        assert!(cx.set_host_object_invariants(&object, true, false));
        let global = cx.global_this();
        cx.member_set(&global, "hostObject", object)
            .unwrap_or_else(|_| panic!("publish test object"));
    });
    // Only the prototype rule was selected: the object can still become non-extensible.
    assert_eq!(
        eval(&mut engine, "Reflect.preventExtensions(hostObject)"),
        "true"
    );
    engine.scope(|cx| {
        let global = cx.global_this();
        let object = cx
            .member_get(&global, "hostObject")
            .unwrap_or_else(|_| panic!("read test object"));
        assert!(!cx.set_host_object_invariants(&object, false, true));
        let proxy = cx
            .eval_value("new Proxy({},{})")
            .expect("parse")
            .unwrap_or_else(|_| panic!("proxy"));
        assert!(!cx.set_host_object_invariants(&proxy, true, true));
        assert!(!cx.set_host_object_invariants(&Value::Num(1.0), true, true));
    });
}

#[test]
fn host_global_receiver_is_distinct_stable_and_realm_local() {
    for tier in TIERS {
        let mut engine = Engine::new();
        engine.set_tier(tier);
        engine.set_tier_threshold(0);
        engine.scope(|cx| {
            let root = cx.global_this();
            let child = cx.create_embed_realm();
            for (global, n) in [(root, 1.), (child, 2.)] {
                cx.with_embed_realm(&global, |ctx| {
                    assert!(!ctx.initialize_global_receiver(&Value::Null));
                    let receiver = ctx.new_object_with_proto(&Value::Null);
                    assert!(ctx.member_set(&receiver, "id", Value::Num(n)).is_ok());
                    assert!(ctx.initialize_global_receiver(&receiver));
                    assert!(!ctx.initialize_global_receiver(&global));
                    assert_eq!(
                        ctx.object_addr(&global),
                        ctx.object_addr(&ctx.global_this())
                    );
                })
                .unwrap_or_else(|_| panic!("realm bootstrap"));
            }
            assert!(cx.member_set(&root, "child", child).is_ok());
        });
        assert_eq!(
            eval(
                &mut engine,
                r#"
            var value = 17;
            const receiver = this, foreign = child.eval("this");
            const indirect = eval;
            function read(){return this}
            function strict(){"use strict";return this}
            const arrow = () => this;
            const pass = [globalThis === this, value, this.value, receiver.id, foreign.id,
                receiver !== foreign, child.globalThis === foreign, child !== foreign];
            globalThis = {}; delete child.globalThis;
            for (let i=0;i<100;i++) {
                if (read() !== receiver || read.call(null) !== receiver ||
                    strict() !== undefined || strict.call(null) !== null || arrow() !== receiver)
                    throw Error("wrong receiver");
            }
            pass.push(this === receiver, indirect("this") === receiver,
                child.eval("this") === foreign, child.Function("return this")() === foreign);
            pass.join("|")
        "#
            ),
            "true|17||1|2|true|true|true|true|true|true|true",
            "{tier:?}"
        );
    }
}

#[test]
fn host_global_receiver_forwards_to_the_active_realm_and_preserves_receiver() {
    for tier in TIERS {
        let mut engine = Engine::new();
        engine.set_tier(tier);
        engine.set_tier_threshold(0);
        // Model the active Window's ordinary view, a view for indexed
        // access and an observer-specific projection. Keep the selector
        // and raw globals out of the public property set.
        let navigate = |engine: &mut Engine, generation: i32| {
            engine.scope(|cx| {
                let root = cx.global_this();
                let old = if generation == 1 {
                    Value::Null
                } else {
                    cx.member_get(&root, "child").ok().unwrap()
                };
                let child = cx.create_embed_realm();
                let receiver = cx.with_embed_realm(&child, |ctx| {
                    let platform = crate::compile_host_snapshot(r#"
                        Object.defineProperty(this, 'associated', {
                            get() { return this.generation },
                            set(v) { this.setting = v }
                        });
                    "#).unwrap();
                    ctx.eval_snapshot_value_interruptible(&platform).unwrap().ok().unwrap();
                    let select = ctx.eval_value(r#"
                        (target => {
                            const foreign = Object.create(null);
                            foreign.only = "limited";
                            const indexed = new Proxy(target, {
                                get(o,k,r) { return k==="0" ? "first" : Reflect.get(o,k,r); },
                                set() { return false; },
                                deleteProperty() { return false; },
                                has(o,k) { return k==="0" || Reflect.has(o,k); },
                                defineProperty() { return false; },
                                getOwnPropertyDescriptor(o,k) {
                                    return k==="0" ? {value:"first",enumerable:true,configurable:true} : Reflect.getOwnPropertyDescriptor(o,k);
                                },
                                ownKeys(o) { return ["0", ...Reflect.ownKeys(o)]; }
                            });
                            return (observer, indices) => observer.limited ? foreign : indices ? indexed : target;
                        })(this)
                    "#).unwrap().ok().unwrap();
                    assert!(ctx.bind_global_forwarder(child,select).is_none());
                    assert!(ctx.bind_global_forwarder(old,Value::Null).is_none());
                    let receiver = ctx.bind_global_forwarder(old, select).unwrap();
                    assert!(ctx.bind_global_forwarder(old,select).is_none());
                    assert!(ctx.set_host_object_invariants(&child,true,true));
                    assert!(ctx.member_set(&child, "generation",Value::Num(generation as f64)).is_ok());
                    receiver
                }).ok().unwrap();
                assert!(cx.member_set(&root, "child", receiver).is_ok());
            });
        };
        navigate(&mut engine, 1);
        assert_eq!(
            eval(
                &mut engine,
                r#"
            const check=(ok,label)=>{if (!ok) throw Error(label)};
            const keep=child, wrapper=new Proxy(child, {});
            function read(o) { return o.generation }
            check(child.eval("this")===child && child.Function("return this")()===child, "this");
            check(child.eval("globalThis===this && this[0]==='first' && !Reflect.set(this,1,0)"),"local");
            // One optimized property site before/after accessor
            // redefinition, mixed with an author Proxy and retargeted
            // while its defining function remains in the first Realm.
            const access = child.eval(`
                (w => {
                    function access(o, v) { "use strict"; o.hot=v; return o.hot }
                    const wrapped = new Proxy(w, {get(t,p,r) {
                        return p==="hot" ? Reflect.get(t,p,r)+1 : Reflect.get(t,p,r)
                    }});
                    for(let i=0;i<64;i++) {
                        if(access(w,i)!==i || access(wrapped,i)!==i+1)
                            throw Error("cached data");
                    }
                    let seen;
                    Object.defineProperty(w,"hot", {
                        get() { return this===w ? seen : -1 },
                        set(v) { if(this===w) seen=v+2 },
                        configurable:true
                    });
                    for(let i=0;i<64;i++) if(access(w,i)!==i+2) throw Error("cached accessor");
                    Object.defineProperty(w,"hot",{value:99,writable:false,configurable:true});
                    try { access(w,0); throw Error("read only") }
                    catch(e) { if(!(e instanceof TypeError)) throw e }
                    if(!delete w.hot || access(w,42)!==42) throw Error("delete");
                    return access;
                })(this)
            `);
            const changeOld = child.eval(`
                var perDocument = 1;
                var setter;
                Object.defineProperty(this,"expose",{
                    get() { "use strict"; return this },
                    set(input) { "use strict"; setter = this }
                });
                function bare(ok) {
                    expose = 7;
                    if(expose!==ok) throw Error("wrong getter");
                    if(setter!==ok) throw Error("wrong setter");
                    expose += 1;
                    return setter===ok;
                }
                // Global data bindings still refer to this document,
                // including a new (sloppy) implicit binding.
                () => {
                    newImplicit = 3;
                    associated = 7;
                    return [++perDocument, expose===this, typeof newImplicit, associated, setting]
                }
            `);
            check(child.bare(child),"bare getter or setter");
            check(Reflect.get(child,"expose",keep)===child,"explicit receiver");
            const alternate={};
            check(Reflect.set(child,"expose",0,alternate) && child.setter===alternate,"explicit setter");
            check(child.eval("expose===this && expose===globalThis"),"eval");
            for(let i=0;i<64;i++) check(child.bare(child),"repeated global resolution");
            Object.defineProperty(keep,"fixed",{value:1});
            check(!Reflect.getOwnPropertyDescriptor(keep,"fixed").configurable, "fixed");
            check(!Reflect.deleteProperty(keep,"fixed"), "delete");
            check(keep[0]==="first" && "0" in keep && keep[1]===undefined && !(1 in keep), "index");
            check(!Reflect.set(keep, 0, 2) && !Reflect.defineProperty(keep,1,{value:3}) && !Reflect.deleteProperty(keep,0),"index write");
            check(Object.keys(keep)[0]==="0" && Object.hasOwn(keep,"0"), "keys");
            Object.defineProperty(keep,"receiver",{get(){return this},set(v){this.saved=v},configurable:true});
            const other={};
            check(keep.receiver===keep && wrapper.receiver===wrapper && Reflect.get(keep,"receiver",other)===other,"receiver");
            check(Reflect.set(keep,"receiver",16,other) && other.saved===16 && !("saved" in keep),"setter");
            check(Reflect.set(keep,"value",17) && keep.value===17 && delete keep.value,"data");
            check(Reflect.isExtensible(keep) && !Reflect.preventExtensions(keep),"extensible");
            check(Reflect.setPrototypeOf(keep,Reflect.getPrototypeOf(keep)) && !Reflect.setPrototypeOf(keep,null),"prototype");
            globalThis.limited=true;
            check(keep.only==="limited" && !("fixed" in keep) && Reflect.ownKeys(keep).join()==="only", "projection");
            check(Reflect.getPrototypeOf(keep)===null && Object.getOwnPropertyDescriptor(keep,"generation")===undefined,"foreign");
            check(Reflect.defineProperty(keep,"temp",{value:2,configurable:true}) && keep.temp===2 && delete keep.temp,"forward");
            check(Reflect.preventExtensions(keep) && !Reflect.isExtensible(keep), "foreign extensibility");
            globalThis.limited=false;
            let error;
            try { new Proxy(keep,{get:()=>2}).fixed } catch(e) { error=e.name }
            check(error==="TypeError","author invariants");
            for(let i=0;i<64;i++) check(read(keep)===1,"initial");
            "ok"
        "#
            ),
            "ok",
            "{tier:?}"
        );
        navigate(&mut engine, 2);
        assert_eq!(
            eval(
                &mut engine,
                r#"
            check(child===keep && child.eval("this")===keep && child.globalThis===keep, "retarget");
            check(changeOld().join()==="2,true,number,1,7" && keep.perDocument===undefined,"old bindings");
            check(!("newImplicit" in keep) && !("setting" in keep),"implicit binding");
            check(access(keep,123)===123 && keep.hot===123, "retargeted site");
            check(keep.associated===2, "current global");
            check(!Object.hasOwn(keep,"fixed") && keep.fixed===undefined, "retired");
            for(let i=0;i<64;i++) check(read(keep)===2 && read(wrapper)===2,"replacement");
            "ok"
        "#
            ),
            "ok",
            "{tier:?}"
        );
    }
}

#[test]
fn host_global_receiver_never_retargets_a_realm_bound_object() {
    for tier in TIERS {
        let mut engine = Engine::new();
        engine.set_tier(tier);
        engine.set_tier_threshold(0);
        engine.scope(|cx| {
            let root = cx.global_this();
            let target = cx.new_object_with_proto(&Value::Null);
            let select = cx
                .eval_value(
                    r#"
                (function(){
                    const other=Object.create(null);
                    other.restricted=true;
                    return function(observer){return observer.limited ? other : this};
                })()
            "#,
                )
                .unwrap()
                .ok()
                .unwrap();
            assert!(cx.bind_object_forwarder(root, select).is_none());
            assert!(cx.bind_object_forwarder(target, Value::Undefined).is_none());
            let location = cx.bind_object_forwarder(target, select).unwrap();
            assert!(cx.bind_object_forwarder(target, select).is_none());
            assert!(cx.bind_object_forwarder(location, select).is_none());
            assert!(cx.bind_global_forwarder(location, select).is_none());
            assert!(cx.member_set(&root, "location", location).is_ok());
            let child = cx.create_embed_realm();
            assert!(cx.member_set(&root, "child", child).is_ok());
            assert!(cx.member_set(&child, "cached", location).is_ok());
        });
        assert_eq!(
            eval(
                &mut engine,
                r#"
            Object.defineProperty(location,"fixed",{value:1});
            const before = child.eval("cached.fixed");
            child.limited = true;
            const hidden = child.eval("cached.fixed===undefined && cached.restricted && !('fixed' in cached) && Object.keys(cached).join()==='restricted'");
            child.limited = false;
            [this===globalThis, before, hidden, child.cached===location, child.eval("cached.fixed")].join()
        "#
            ),
            "true,1,true,true,1",
            "{tier:?}"
        );
    }
}

#[test]
fn host_object_brand_ignores_user_hooks_and_observes_live_view_slots() {
    use crate::embed::ObjectBrand::*;
    for tier in TIERS {
        let mut engine = Engine::new();
        engine.set_tier(tier);
        engine.set_tier_threshold(0);
        engine.scope(|cx| {
            let mut check = |src: &str, expected| {
                let v = cx.eval_value(src).unwrap().expect("fixture");
                assert_eq!(cx.object_brand(&v), expected, "{tier:?}: {src}");
            };
            check("42", None);
            for (src, brand) in [
                ("(class { #field=0 })", Other),
                ("new (class { #field=0 })", Ordinary),
                ("Object.create(Number.prototype)", Ordinary),
                ("Object.setPrototypeOf(new Number(-0),null)", Number),
                ("Object(false)", Boolean),
                ("Object(32n)", BigInt),
                ("Object('x')", String),
                ("Object(Symbol())", Other),
                ("new Map", Map),
                ("new Set", Set),
                ("new WeakMap", Other),
                ("(function(){return arguments})(1)", Other),
                ("Object.setPrototypeOf(/x/,null)", RegExp),
                ("new Date(NaN)", Date),
                ("new TypeError", Error),
                ("Promise.resolve(42)", Other),
                ("(function*(){})()", Other),
                ("new WeakRef({})", Other),
                ("new FinalizationRegistry(()=>{})", Other),
                (
                    "new Proxy([],{get(){throw 1},getPrototypeOf(){throw 2}})",
                    Other,
                ),
                ("Object.setPrototypeOf([],null)", Array),
                (
                    "new SharedArrayBuffer(8,{maxByteLength:16})",
                    SharedArrayBuffer,
                ),
                (
                    "const buf=new ArrayBuffer(8,{maxByteLength:20});buf",
                    ArrayBuffer,
                ),
                (
                    "const auto=new Uint16Array(buf,4);auto",
                    TypedArray {
                        length_tracking: true,
                    },
                ),
                (
                    "const fixed=new Uint16Array(buf,4,2);fixed",
                    TypedArray {
                        length_tracking: false,
                    },
                ),
                (
                    "const dv=new DataView(buf,4);dv",
                    DataView {
                        length_tracking: true,
                    },
                ),
                (
                    "const dv0=new DataView(buf,4,0);dv0",
                    DataView {
                        length_tracking: false,
                    },
                ),
                (
                    "buf.resize(4);auto",
                    TypedArray {
                        length_tracking: true,
                    },
                ),
                ("fixed", InvalidBufferSource),
                (
                    "dv0",
                    DataView {
                        length_tracking: false,
                    },
                ),
                ("buf.resize(3);dv0", InvalidBufferSource),
                ("dv", InvalidBufferSource),
                ("auto", InvalidBufferSource),
                (
                    "buf.resize(8);fixed",
                    TypedArray {
                        length_tracking: false,
                    },
                ),
                ("buf.transfer();buf", InvalidBufferSource),
                ("fixed", InvalidBufferSource),
            ] {
                check(src, Some(brand));
            }
        });
    }
}

#[test]
fn host_copies_error_stack_frames_without_invoking_js() {
    for tier in TIERS {
        let mut engine = Engine::new();
        engine.set_tier(tier);
        engine.set_tier_threshold(0);
        engine.scope(|cx| {
            let source = cx
                .eval_value(
                    r#"
                function capture() {return new Error("old")}
                const err=capture();
                for (const prop of ["name","message","stack"])
                    Object.defineProperty(err,prop,{get(){throw "trap"}});
                err
            "#,
                )
                .unwrap()
                .expect("fixture");
            let lines = cx.error_stack_frames(&source).expect("internal frames");
            assert!(lines.contains("capture"));
            let target = cx
                .eval_value("const copy = new TypeError('new'); copy")
                .unwrap()
                .expect("fixture");
            assert!(cx.set_error_stack_frames(&target, Some(lines.clone())));
            assert_eq!(
                cx.eval_value("Object.hasOwn(copy,'stack') ? 'own' : copy.stack")
                    .unwrap()
                    .expect("accessor")
                    .as_text()
                    .as_deref(),
                Some(format!("TypeError: new{lines}").as_str())
            );
            assert!(cx.set_error_stack_frames(&target, None));
            assert!(cx.error_stack_frames(&target).is_none());
            assert!(!cx.set_error_stack_frames(&Value::Null, None));
            let plain = cx.eval_value("({})").unwrap().expect("fixture");
            assert!(!cx.set_error_stack_frames(&plain, Some(lines)));
        });
    }
}

#[test]
fn host_shared_buffer_records_preserve_growth_and_own_the_block() {
    for tier in TIERS {
        let mut sender = Engine::new();
        sender.set_tier(tier);
        sender.set_tier_threshold(0);
        let (fixed, growing) = sender.scope(|cx| {
            let fixed = cx
                .eval_value("new SharedArrayBuffer(4)")
                .unwrap()
                .expect("fixed buffer");
            let growing = cx
                .eval_value(
                    r#"
                const source = new SharedArrayBuffer(2,{maxByteLength:12});
                new Uint8Array(source)[1] = 7;
                for (const key of ["growable","maxByteLength","byteLength"])
                    Object.defineProperty(source,key,{get(){throw "hook"}});
                Object.setPrototypeOf(source,null)
            "#,
                )
                .unwrap()
                .expect("growable buffer");
            let proxy = cx
                .eval_value("new Proxy(source,{})")
                .unwrap()
                .expect("proxy");
            assert!(cx.shared_buffer(&proxy).is_none());
            (
                cx.shared_buffer(&fixed).unwrap(),
                cx.shared_buffer(&growing).unwrap(),
            )
        });
        assert_eq!(fixed.max_byte_length(), 4);
        assert_eq!(growing.max_byte_length(), 12);
        std::thread::spawn(move || {
            let mut receiver = Engine::new();
            receiver.scope(|cx| {
                let root = cx.global_this();
                for (key, data) in [("fixed", &fixed), ("a", &growing), ("b", &growing)] {
                    let value = cx.make_shared_buffer(data);
                    cx.member_set(&root, key, value).expect("fixture");
                }
            });
            assert_eq!(
                eval(
                    &mut receiver,
                    r#"
                const view = new Uint8Array(a);
                b.grow(8);
                view[3]=11;
                [fixed.growable,fixed.byteLength,a!==b,b instanceof SharedArrayBuffer,
                 a.maxByteLength,view.length,view[1],new Uint8Array(b)[3]].join()
            "#
                ),
                "false,4,true,true,12,8,7,11"
            );
        })
        .join()
        .unwrap();
        assert_eq!(
            eval(&mut sender, "new Uint8Array(source).join()"),
            "0,7,0,11,0,0,0,0"
        );
    }
}
