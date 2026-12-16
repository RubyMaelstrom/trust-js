//! ECMAScript functions keep their creation [[Realm]] independently of [[Environment]]
//! and mutable [[Prototype]]. ECMA-262 e28783d5 GetFunctionRealm and
//! PrepareForOrdinaryCall; host settings can replace the active global environment.

use crate::realm_inline_guard_tests::{set_global, TIERS};
use crate::value::Value;
use crate::{Completion, Engine};

fn eval(engine: &mut Engine, source: &str) -> String {
    match engine.eval(source, false).expect("Realm fixture parses") {
        Completion::Value(value) => value,
        Completion::Throw { name, message } => panic!("{name}: {message}\n{source}"),
    }
}

#[test]
fn function_realm_identity_survives_host_environment_and_prototype_changes() {
    for tier in TIERS {
        let mut engine = Engine::new();
        engine.set_tier(tier);
        engine.set_tier_threshold(0);
        engine.interp.switch_host_job_context(41);
        eval(
            &mut engine,
            r#"
                globalThis.OwnerCtor = function OwnerCtor() { return {owner: true}; };
                globalThis.ownerObjectPrototype = Object.prototype;
                globalThis.ownerArrayPrototype = Array.prototype;
            "#,
        );
        let foreign = engine.interp.create_realm();
        set_global(&mut engine.interp, "foreign", foreign);
        let previous_environment = engine.interp.global_env;
        engine.interp.switch_host_job_context(42);
        assert!(!crate::interpreter::Env::ptr_eq(
            &previous_environment,
            &engine.interp.global_env
        ));
        drop(previous_environment);
        engine.interp.def_method(
            &engine.interp.global,
            "functionRealmForTest",
            1,
            |i, _, args| i.callable_realm_global(args.first().unwrap_or(&Value::Undefined)),
        );
        eval(
            &mut engine,
            r#"
                Object.setPrototypeOf(OwnerCtor, foreign.Function.prototype);
                OwnerCtor.prototype = null;
                globalThis.boundOwner = OwnerCtor.bind(null);
                globalThis.proxyOwner = new Proxy(boundOwner, {});
                Object.setPrototypeOf(boundOwner, null);
                $262.gc();
            "#,
        );
        let env = engine.interp.global_env;
        let owner = engine
            .interp
            .get_var("OwnerCtor", &env)
            .ok()
            .expect("retained owner constructor");
        assert_eq!(
            engine.interp.callee_realm_global(&owner.as_obj().unwrap()),
            None,
            "the changed environment/prototype cannot move [[Realm]]: {tier:?}"
        );
        assert_eq!(
            eval(
                &mut engine,
                r#"
                (function () {
                    function check(target) {
                        return functionRealmForTest(target) === globalThis &&
                            Object.getPrototypeOf(Reflect.construct(Object, [], target)) === ownerObjectPrototype &&
                            Object.getPrototypeOf(Reflect.construct(Array, [1, 2], target)) === ownerArrayPrototype;
                    }
                    for (let n=0; n<160; n++) {
                        if (!check(OwnerCtor) || !check(boundOwner) || !check(proxyOwner)) return 'wrong';
                    }
                    const revoked = Proxy.revocable(OwnerCtor, {});
                    revoked.revoke();
                    try { functionRealmForTest(revoked.proxy); return 'missing revocation'; }
                    catch (error) { if (!(error instanceof TypeError)) return 'wrong error Realm'; }
                    return 'ok';
                })()
            "#,
            ),
            "ok",
            "{tier:?}"
        );
        assert_eq!(engine.interp.host_job_context, 42);
        engine.interp.gc_collect();
    }
}

#[cfg(feature = "embed")]
#[test]
fn callback_object_global_preserves_the_proxy_creation_global_without_traps() {
    for tier in TIERS {
        let mut engine = Engine::new();
        engine.set_tier(tier);
        engine.set_tier_threshold(0);
        let foreign = engine.interp.create_realm();
        set_global(&mut engine.interp, "foreign", foreign);
        engine
            .interp
            .def_method(&engine.interp.global, "callbackGlobal", 1, |i, _, args| {
                Ok(i.callback_object_global(&args[0]))
            });
        eval(
            &mut engine,
            r#"
            globalThis.callbackHits = 0;
            const traps = {
                getPrototypeOf() { callbackHits++; throw Error("getPrototypeOf"); },
                get() { callbackHits++; throw Error("get"); }
            };
            const plain = new foreign.Object();
            const fn = foreign.Function("return true");
            Object.setPrototypeOf(fn, null);
            const a = foreign.Proxy.revocable(() => 1, traps);
            const b = foreign.Proxy.revocable({}, traps);
            const c = new Proxy(plain, traps);
            const globals = () => callbackGlobal(plain) === foreign &&
                callbackGlobal(fn) === foreign && callbackGlobal(a.proxy) === foreign &&
                callbackGlobal(b.proxy) === foreign && callbackGlobal(c) === globalThis &&
                callbackGlobal(Object.create(null)) === globalThis && callbackHits === 0;
            if (!globals()) throw Error("association");
            a.revoke(); b.revoke();
        "#,
        );
        engine.collect_garbage_at_idle();
        assert_eq!(eval(&mut engine, "globals()"), "true", "{tier:?}");
    }
}
