//! ECMA-262 ScriptEvaluation / PrepareForOrdinaryCall / BuiltinCallOrConstruct.
use crate::embed::Value;
use crate::scope::ValueKind;
use crate::Engine;

#[test]
fn interruptible_callback_uses_its_entry_realm_even_with_another_incumbent() {
    for tier in [
        crate::bytecode::Tier::Interp,
        crate::bytecode::Tier::Bytecode,
        crate::bytecode::Tier::Jit,
    ] {
        let mut engine = Engine::new();
        engine.set_tier(tier);
        engine.set_tier_threshold(0);
        engine.define_global("entry", 0, |ctx, _, _| Ok(ctx.script_entry_global()));
        engine.scope(|cx| {
            let root = cx.global_this();
            let child = cx.create_embed_realm();
            assert!(cx.member_set(&root, "child", child).is_ok());
            assert!(cx.member_set(&child, "parent", root).is_ok());
        });
        assert!(matches!(
            engine.eval(
                r#"
            child.eval("globalThis.check = () => parent.entry() === globalThis");
            globalThis.bound = child.check.bind(null);
            globalThis.proxy = new Proxy(bound, {});
            globalThis.revoked = Proxy.revocable(bound, {});
            globalThis.invalid = revoked.proxy; revoked.revoke();
        "#,
                false
            ),
            Ok(crate::Completion::Value(_))
        ));
        engine.scope(|cx| {
            let root = cx.global_this();
            for name in ["bound", "invalid", "proxy"] {
                let callback = cx.member_get(&root, name).ok().unwrap();
                let result = cx.call_callback_interruptible(&callback, root, &[], &root);
                if name == "invalid" {
                    assert!(matches!(result, Err(crate::embed::EvalError::Throw(_))));
                } else {
                    assert!(
                        matches!(result, Ok(value) if matches!(value.kind(),ValueKind::Bool(true))),
                        "{tier:?} {name}"
                    );
                }
                assert_eq!(
                    cx.script_entry_global().as_obj().unwrap().addr(),
                    root.as_obj().unwrap().addr()
                );
            }
        });
    }
}

#[test]
fn host_entry_survives_foreign_calls_and_eval_but_changes_for_callbacks() {
    for tier in [
        crate::bytecode::Tier::Interp,
        crate::bytecode::Tier::Bytecode,
        crate::bytecode::Tier::Jit,
    ] {
        let mut engine = Engine::new();
        engine.set_tier(tier);
        engine.set_tier_threshold(0);
        engine.define_global("entry", 0, |ctx, _, _| Ok(ctx.script_entry_global()));
        engine.define_global("callback", 1, |ctx, _, args| {
            ctx.invoke_callback_entry(args[0], Value::Undefined, &[])
        });
        engine.scope(|cx| {
            let root = cx.global_this();
            let child = cx.create_embed_realm();
            assert!(cx.member_set(&root, "child", child).is_ok());
            assert!(cx.member_set(&child, "parent", root).is_ok());
        });
        let result=engine.eval(r#"
            let step=0; function check(v) { step++; if (!v) throw Error('entry realm '+step); }
            child.eval('globalThis.f=()=>parent.entry(); globalThis.fail=()=>{throw 42}; parent.check(parent.entry()===parent)');
            check(child.f()===globalThis);
            check(child.f.bind(null)()===globalThis);
            check(callback(child.f)===child);
            check(callback(child.f.bind(null))===child);
            check(callback(new Proxy(child.f,{}))===child);
            try { callback(child.fail); } catch(e) { check(e===42); }
            check(entry()===globalThis);
            const revoked=Proxy.revocable(child.f,{}); revoked.revoke();
            try { callback(revoked.proxy); throw Error('accepted revoked callback'); }
            catch(e) { check(e instanceof TypeError); }
            check(entry()===globalThis);
            'entry-ok'
        "#,false).unwrap();
        match result {
            crate::Completion::Value(value) => assert_eq!(value, "entry-ok", "{tier:?}"),
            crate::Completion::Throw { name, message } => panic!("{tier:?}: {name}: {message}"),
        }
    }
}

#[test]
fn native_operation_observes_script_caller_across_realms_and_eval() {
    for tier in [
        crate::bytecode::Tier::Interp,
        crate::bytecode::Tier::Bytecode,
        crate::bytecode::Tier::Jit,
    ] {
        let mut engine = Engine::new();
        engine.set_tier(tier);
        engine.set_tier_threshold(0);
        engine.define_global("caller", 0, |ctx, _, _| Ok(ctx.script_caller_global()));
        engine.scope(|cx| {
            let root = cx.global_this();
            let child = cx.create_embed_realm();
            assert!(cx.member_set(&root, "child", child).is_ok());
            assert!(cx.member_set(&child, "parent", root).is_ok());
            assert!(cx
                .with_embed_realm(&child, |ctx| {
                    ctx.define_embed_global(
                        "caller",
                        0,
                        |ctx, _, _| Ok(ctx.script_caller_global()),
                    );
                })
                .is_ok());
        });
        let outcome = engine.eval(r#"
            function assert(x) { if (!x) throw Error('script caller'); }
            assert(child.caller() === globalThis);
            assert(child.caller.call(null) === globalThis);
            assert(Reflect.apply(child.caller, null, []) === globalThis);
            assert(child.caller.bind(null)() === globalThis);
            child.eval('parent.assert(parent.caller() === globalThis); globalThis.f = () => parent.caller()');
            assert(child.f() === child);
            (function () { child.eval('parent.assert(parent.caller() === globalThis)'); })();
            assert(child.caller() === globalThis);
            'ok'
        "#, false).unwrap();
        assert!(
            matches!(outcome, crate::Completion::Value(ref value) if value == "ok"),
            "{tier:?}"
        );
        let module = engine
            .eval(
                "if (child.caller() !== globalThis) throw Error('module caller');",
                true,
            )
            .unwrap();
        assert!(
            matches!(module, crate::Completion::Value(_)),
            "module {tier:?}"
        );
        assert!(engine.scope(|cx| matches!((cx.script_caller_global()).kind(), ValueKind::Obj(_))));
    }
}

/// A loader recording each `(specifier, referrer)` it is asked for.
fn recording_loader(engine: &mut Engine) -> std::rc::Rc<std::cell::RefCell<Vec<String>>> {
    let seen = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let log = seen.clone();
    engine.set_module_loader(move |specifier, referrer| {
        log.borrow_mut().push(format!("{specifier} <- {referrer}"));
        Some((
            format!("{referrer}#{specifier}"),
            "export default 1;".into(),
        ))
    });
    seen
}

#[test]
fn import_resolves_against_the_active_script_or_module() {
    // ECMA-262 EvaluateImportCall uses GetActiveScriptOrModule(): a function keeps the Script
    // it was created in (OrdinaryFunctionCreate), eval code and dynamic functions take the
    // active ScriptOrModule where they are created, and HTML HostMakeJobCallback saves the
    // active script for a built-in job callback, which HostCallJobCallback pushes again.
    for tier in [
        crate::bytecode::Tier::Interp,
        crate::bytecode::Tier::Bytecode,
        crate::bytecode::Tier::Jit,
    ] {
        let mut engine = Engine::new();
        engine.set_tier(tier);
        engine.set_tier_threshold(0);
        engine.set_job_callback_script_caller_capture(true);
        let seen = recording_loader(&mut engine);
        engine.set_import_base("https://a.test/a.js");
        let script_a = engine.scope(|cx| {
            matches!(
                cx.eval_value(
                    "globalThis.fromA = () => import('./fn.js');
             globalThis.dynamicA = new Function(\"return import('./dynamic.js')\");
             (0, eval)(\"globalThis.evalA = () => import('./eval.js')\");
             Promise.resolve(\"import('./job.js')\").then(eval);
             Promise.resolve().then(() => import('./arrow-job.js'));
             Promise.resolve({then(resolve) { resolve(\"import('./thenable.js')\"); }}).then(eval);",
                ),
                Ok(Ok(_))
            )
        });
        assert!(script_a, "{tier:?}");
        // The host restores the document's base after the script, before the checkpoint.
        engine.set_import_base("https://doc.test/page.html");
        engine.run_microtasks();
        engine.set_import_base("https://b.test/b.js");
        let script_b = engine.scope(|cx| {
            matches!(
                cx.eval_value(
                    "fromA(); dynamicA(); evalA();
             (0, eval)(\"import('./indirect.js')\");
             new Function(\"return import('./function-b.js')\")();",
                ),
                Ok(Ok(_))
            )
        });
        assert!(script_b, "{tier:?}");
        engine.set_import_base("https://doc.test/page.html");
        engine.run_microtasks();
        // With no active script, the current Realm's base applies.
        engine.scope(|cx| {
            cx.define_embed_global("hostImport", 1, |ctx, _, args| {
                let import = ctx.member_get(&ctx.global_this(), "eval")?;
                ctx.invoke(import, Value::Undefined, &[args[0]])
            });
            let host = cx.global_this();
            let host_import = cx
                .member_get(&host, "hostImport")
                .unwrap_or_else(|_| panic!("hostImport"));
            let source = cx.str("import('./host.js')");
            let _ = cx.invoke(host_import, Value::Undefined, &[source]);
        });
        engine.run_microtasks();
        assert_eq!(
            *seen.borrow(),
            [
                "./job.js <- https://a.test/a.js",
                "./arrow-job.js <- https://a.test/a.js",
                "./thenable.js <- https://a.test/a.js",
                "./fn.js <- https://a.test/a.js",
                "./dynamic.js <- https://a.test/a.js",
                "./eval.js <- https://a.test/a.js",
                "./indirect.js <- https://b.test/b.js",
                "./function-b.js <- https://b.test/b.js",
                "./host.js <- https://doc.test/page.html",
            ],
            "{tier:?}"
        );
    }
}

#[test]
fn job_callbacks_keep_the_module_that_registered_them() {
    let mut engine = Engine::new();
    engine.set_job_callback_script_caller_capture(true);
    engine.set_import_base("https://doc.test/page.html");
    let seen = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
    let log = seen.clone();
    let result = engine.eval_module(
        "await null; Promise.resolve(\"import('./job.js')\").then(eval);",
        "https://m.test/dir/m.js",
        move |specifier, referrer| {
            log.borrow_mut().push(format!("{specifier} <- {referrer}"));
            Some((
                format!("{referrer}#{specifier}"),
                "export default 1;".into(),
            ))
        },
    );
    assert!(result.is_ok());
    engine.run_microtasks();
    assert_eq!(*seen.borrow(), ["./job.js <- https://m.test/dir/m.js"]);
}

#[test]
fn non_browser_hosts_keep_the_default_job_callbacks() {
    // ECMA-262 §9.5.2: without the HTML hooks a built-in job callback has no saved script, so
    // its import() refers to the current Realm.
    let mut engine = Engine::new();
    let seen = recording_loader(&mut engine);
    engine.set_import_base("https://a.test/a.js");
    assert!(engine.scope(|cx| matches!(
        cx.eval_value("Promise.resolve(\"import('./job.js')\").then(eval);"),
        Ok(Ok(_))
    )));
    engine.set_import_base("https://doc.test/page.html");
    engine.run_microtasks();
    assert_eq!(*seen.borrow(), ["./job.js <- https://doc.test/page.html"]);
}

#[test]
fn host_snapshot_frames_do_not_replace_the_author_script_caller() {
    // HTML #incumbent-settings-object. Forwarding a native operation
    // through host-written proxy traps must preserve the original Realm.
    // The same code in a normal snapshot IS author code.
    let implementation = r#"
        function inner() { return caller(); }
        function outer(func) { return func ? func() : inner(); }
        globalThis.forward = new Proxy({}, {
            get() { return outer(); },
            set(_, key, got) { globalThis.observed = inner() === got; return true; }
        });
    "#;
    for host in [false, true] {
        let snapshot = if host {
            crate::compile_host_snapshot(implementation).unwrap()
        } else {
            crate::compile_snapshot(implementation).unwrap()
        };
        for tier in [
            crate::bytecode::Tier::Interp,
            crate::bytecode::Tier::Bytecode,
            crate::bytecode::Tier::Jit,
        ] {
            let mut engine = Engine::new();
            engine.set_tier(tier);
            engine.set_tier_threshold(0);
            engine.define_global("caller", 0, |ctx, _, _| Ok(ctx.script_caller_global()));
            engine.scope(|cx| {
                let root = cx.global_this();
                let child = cx.create_embed_realm();
                assert!(cx.member_set(&root, "child", child).is_ok());
                assert!(cx.member_set(&child, "parent", root).is_ok());
                assert!(cx.member_set(&child, "host", Value::Bool(host)).is_ok());
            });
            assert!(matches!(
                engine.eval_snapshot(&snapshot, false).unwrap(),
                crate::Completion::Value(_)
            ));
            let result = engine
                .eval(
                    r#"
                child.eval(`
                    function test() {
                        const expected = host ? globalThis : parent;
                        parent.forward.location = expected;
                        return parent.observed && parent.forward.key === expected &&
                            parent.outer(() => parent.caller()) === globalThis;
                    }
                    globalThis.viaEval = test();
                `);
                child.eval("viaEval") && child.test() && forward.x === globalThis
            "#,
                    false,
                )
                .unwrap();
            assert!(
                matches!(result, crate::Completion::Value(ref v) if v=="true"),
                "{tier:?} host={host}"
            );
        }
    }
}

#[test]
fn nested_classic_script_has_its_own_entry_until_return_or_throw() {
    // HTML #prepare-to-run-script pushes a Realm execution context.
    // PerformEval and ordinary calls do not push this host context.
    for tier in [
        crate::bytecode::Tier::Interp,
        crate::bytecode::Tier::Bytecode,
        crate::bytecode::Tier::Jit,
    ] {
        let mut engine = Engine::new();
        engine.set_tier(tier);
        engine.set_tier_threshold(0);
        engine.define_global("entry", 0, |ctx, _, _| Ok(ctx.script_entry_global()));
        engine.define_global("runClassic", 2, |ctx, _, args| {
            let text = args[1].as_text().unwrap();
            ctx.with_embed_realm(&args[0], |cx| {
                match cx.eval_classic_script_interruptible(&text).unwrap() {
                    Ok(value) => Ok(value),
                    Err(crate::embed::EvalError::Throw(error)) => Err(error),
                    Err(_) => panic!("unexpected interruption"),
                }
            })?
        });
        engine.scope(|cx| {
            let root = cx.global_this();
            let child = cx.create_embed_realm();
            assert!(cx.member_set(&root, "child", child).is_ok());
            assert!(cx.member_set(&child, "parent", root).is_ok());
        });
        let result = engine
            .eval(
                r#"
            function throughParent() { return entry(); }
            if (child.eval("parent.throughParent()") !== globalThis) throw "eval";
            if (runClassic(child, "parent.throughParent()") !== child) throw "nested entry";
            if (entry() !== globalThis) throw "normal restoration";
            try { runClassic(child, "throw parent.throughParent()"); }
            catch (e) { if (e !== child) throw "abrupt entry"; }
            if (entry() !== globalThis) throw "abrupt restoration";
            "ok"
        "#,
                false,
            )
            .unwrap();
        match result {
            crate::Completion::Value(value) => assert_eq!(value, "ok", "{tier:?}"),
            crate::Completion::Throw { name, message } => panic!("{tier:?}: {name}: {message}"),
        }
    }
}
