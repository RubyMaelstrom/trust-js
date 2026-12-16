//! Split out of builtins/mod.rs (behavior-preserving move).

use super::*;
use crate::value::ValueView;

/// Opt-in reflection metadata only: no source bodies, argument values, getters or
/// Proxy traps. Useful for identifying the actual platform functions a page inspects.
fn trace_function_to_string(value: &Value) {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    if !*ENABLED.get_or_init(|| std::env::var_os("TRUST_JS_TRACE_FUNCTION_TOSTRING").is_some())
        || COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 512
    {
        return;
    }
    let ValueView::Obj(object) = &(value).view() else {
        return;
    };
    let object = object.borrow();
    let name = match (object.props.get("name").map(|property| property.value()))
        .map(|__value| (__value).view())
    {
        Some(ValueView::Str(name)) => name.text().chars().take(80).collect::<String>(),
        _ => String::new(),
    };
    let source = match &object.kind {
        ObjectKind::User(user) => user.func.source.as_deref(),
        _ => None,
    };
    let source_bytes = source.map_or(0, str::len);
    let host_ops = source.is_some_and(|source| {
        source.contains("__dom_") || source.contains("__host_") || source.contains("__trust")
    });
    eprintln!(
        "trust-js-function-source: name={name:?} source_bytes={source_bytes} host_ops={host_ops}"
    );
}

pub(super) fn install_function_proto(it: &mut Interp) {
    let fp = it.function_proto;
    // %Function.prototype% is itself a callable function object that accepts any arguments and
    // returns undefined, with length 0 and the empty name.
    {
        let mut b = fp.borrow_mut();
        b.kind = crate::value::ObjectKind::Native(|_i, _this, _args| Ok(Value::Undefined));
        b.props.insert(
            "length",
            Property::data(Value::Num(0.0), false, false, true),
        );
        b.props
            .insert("name", Property::data(Value::lstr(""), false, false, true));
    }
    it.register_native_realm(&fp);
    it.def_method(&fp, "call", 1, nf_function_call);
    it.def_method(&fp, "apply", 2, nf_function_apply);
    it.def_method(&fp, "bind", 1, |i, this, args| {
        // Any callable (including a callable proxy) can be bound.
        let target = match &(this).view() {
            ValueView::Obj(o) if this.is_callable() => *o,
            _ => return Err(i.make_error("TypeError", "bind must be called on a function")),
        };
        let bound_this = arg(args, 0);
        let bound_args = if args.is_empty() {
            Vec::new()
        } else {
            args[1..].to_vec()
        };
        // length: 0 unless the target has an OWN `length` (HasOwnProperty — proxy-trapped) whose
        // Get is a Number; +Infinity stays, -Infinity is 0, and a finite value becomes
        // max(0, ToIntegerOrInfinity(len) - boundArgs). name = "bound " + Get(target, "name").
        let has_own_len = has_own_property_trapped(i, &this, "length")?;
        let l: f64 = if has_own_len {
            match (ab(i.get_member_key(&this, "length"))?).view() {
                ValueView::Num(n) if n == f64::INFINITY => f64::INFINITY,
                ValueView::Num(n) if n.is_finite() => {
                    (n.trunc() - bound_args.len() as f64).max(0.0)
                }
                _ => 0.0,
            }
        } else {
            0.0
        };
        let target_name = ab(i.get_member_key(&this, "name"))?;
        let name = match &(target_name).view() {
            ValueView::Str(s) => format!("bound {s}"),
            _ => "bound ".to_string(),
        };
        // BoundFunctionCreate: the bound function's [[Prototype]] is the target's (via
        // [[GetPrototypeOf]], so a proxy trap participates) — possibly null.
        let bound_proto = match (js_get_prototype_of(i, &this)?).view() {
            ValueView::Obj(p) => Some(p),
            _ => None,
        };
        let obj = Object::new(bound_proto);
        let target_is_ctor = i.value_is_constructor(&this);
        obj.borrow_mut().kind = ObjectKind::bound(target, bound_this, bound_args);
        // A bound function is a constructor exactly when its target is.
        obj.borrow_mut().set_constructor(target_is_ctor);
        obj.borrow_mut()
            .props
            .insert("length", Property::data(Value::Num(l), false, false, true));
        obj.borrow_mut().props.insert(
            "name",
            Property::data(Value::lstr(name), false, false, true),
        );
        Ok(Value::Obj(obj))
    });
    it.def_method(&fp, "toString", 0, |i, this, _args| {
        // Function.prototype.toString requires a callable `this` (a function or a callable proxy).
        if !this.is_callable() {
            return Err(i.make_error(
                "TypeError",
                "Function.prototype.toString requires that 'this' be a function",
            ));
        }
        trace_function_to_string(&this);
        // A user function returns the source text it was parsed from; everything else
        // (natives, bound functions, proxies) renders as a native function carrying its name.
        if let ValueView::Obj(o) = &(this).view() {
            if let ObjectKind::User(user) = &o.borrow().kind {
                if let Some(src) = &user.func.source {
                    // SourceText is already immutable; copy it directly into the engine string
                    // instead of materializing an intermediate Rust String first.
                    return Ok(Value::Str(crate::lstr::LStr::from(src.as_ref())));
                }
            }
            let name = match (o.borrow().props.get("name").map(|p| p.value()))
                .map(|__value| (__value).view())
            {
                Some(ValueView::Str(n)) => n,
                _ => crate::lstr::LStr::from(""),
            };
            // Render the name only when it's a well-formed PropertyName (optionally get/set
            // prefixed, or a computed [Symbol.x] form) — a bound function's "bound f" is not.
            let is_ident = |t: &str| {
                !t.is_empty()
                    && t.chars()
                        .next()
                        .is_some_and(|c| c.is_alphabetic() || c == '_' || c == '$')
                    && t.chars()
                        .all(|c| c.is_alphanumeric() || c == '_' || c == '$')
            };
            let name_text = name.text();
            let renderable = is_ident(&name_text)
                || (name_text.starts_with('[') && name_text.ends_with(']'))
                || name_text
                    .strip_prefix("get ")
                    .or_else(|| name_text.strip_prefix("set "))
                    .is_some_and(is_ident);
            let name = if renderable { &*name_text } else { "" };
            return Ok(Value::Str(crate::lstr::LStr::concat3(
                "function ",
                name,
                "() { [native code] }",
            )));
        }
        Ok(Value::lstr("function () { [native code] }"))
    });

    // The %ThrowTypeError% poison pill: a single frozen function (length 0, name "") reused as the
    // `caller`/`arguments` accessors on Function.prototype and `callee` on strict arguments objects.
    let throw_type_error = it.make_native("", 0, |i, _t, _a| {
        Err(i.make_error(
            "TypeError",
            "'caller', 'callee', and 'arguments' may not be accessed on strict mode functions",
        ))
    });
    {
        let mut b = throw_type_error.borrow_mut();
        // length/name are non-configurable, and the function is frozen + non-extensible.
        b.props.insert(
            "length",
            Property::data(Value::Num(0.0), false, false, false),
        );
        b.props
            .insert("name", Property::data(Value::lstr(""), false, false, false));
        b.set_extensible(false);
    }
    Rc::make_mut(&mut it.extra_protos).insert("%ThrowTypeError%", throw_type_error);
    // Function.prototype.caller / .arguments: accessor properties whose getter AND setter are
    // the single %ThrowTypeError% intrinsic (the spec requires the same function object).
    for name in ["caller", "arguments"] {
        fp.borrow_mut().props.insert(
            name,
            Property::accessor_prop(
                Some(Value::Obj(throw_type_error)),
                Some(Value::Obj(throw_type_error)),
                false,
                true,
            ),
        );
    }

    // The `Function` constructor: `Function(p1, p2, ..., body)` compiles a new function in the
    // global scope. We synthesize source and reuse the in-crate parser (no eval engine needed).
    let ctor = it.make_native("Function", 1, |i, _this, args| {
        create_dynamic_function(i, args, "function")
    });
    // `Function.prototype` is the shared function prototype, so `f instanceof Function` holds for
    // every function (their [[Prototype]] is `function_proto`).
    ctor.borrow_mut().proto = Some(fp);
    ctor.borrow_mut().props.insert(
        "prototype",
        Property::data(Value::Obj(fp), false, false, false),
    );
    fp.borrow_mut()
        .props
        .insert("constructor", Property::builtin(Value::Obj(ctor)));
    set_builtin(&it.global, "Function", Value::Obj(ctor));
}

pub(crate) fn nf_function_call(
    i: &mut Interp,
    this: Value,
    args: &[Value],
) -> Result<Value, Value> {
    let this_arg = arg(args, 0);
    let rest = if args.is_empty() { &[][..] } else { &args[1..] };
    ab(i.call(this, this_arg, rest))
}

/// The %GeneratorFunction% / %AsyncFunction% / %AsyncGeneratorFunction% intrinsics. Each is a
/// constructor (reachable only as `theFn.constructor`, not a global) whose [[Prototype]] is
/// %Function%, with a `.prototype` object stored in extra_protos so `make_function` installs it as
/// the [[Prototype]] of the corresponding kind of function. Runs after Symbol so @@toStringTag works.
pub(super) fn install_generator_function_ctors(it: &mut Interp) {
    let fp = it.function_proto;
    let function_ctor = match (it.global.borrow().props.get("Function").map(|p| p.value()))
        .map(|__value| (__value).view())
    {
        Some(ValueView::Obj(o)) => o,
        _ => return,
    };
    for (tag, make_fn) in [
        (
            "GeneratorFunction",
            (|i: &mut Interp, _t: Value, a: &[Value]| create_dynamic_function(i, a, "function*"))
                as NativeFn,
        ),
        (
            "AsyncFunction",
            (|i: &mut Interp, _t: Value, a: &[Value]| {
                create_dynamic_function(i, a, "async function")
            }) as NativeFn,
        ),
        (
            "AsyncGeneratorFunction",
            (|i: &mut Interp, _t: Value, a: &[Value]| {
                create_dynamic_function(i, a, "async function*")
            }) as NativeFn,
        ),
    ] {
        // The constructor's `.prototype` object; its [[Prototype]] is %Function.prototype%.
        let kind_proto = Object::new(Some(fp));
        set_to_string_tag(it, &kind_proto, tag);
        let key = super::static_name(&format!("%{tag}.prototype%"));
        Rc::make_mut(&mut it.extra_protos).insert(key, kind_proto);
        let kind_ctor = it.make_native(tag, 1, make_fn);
        kind_ctor.borrow_mut().proto = Some(function_ctor); // [[Prototype]] is %Function%
        kind_ctor.borrow_mut().props.insert(
            "prototype",
            Property::data(Value::Obj(kind_proto), false, false, false),
        );
        kind_proto.borrow_mut().props.insert(
            "constructor",
            Property::data(Value::Obj(kind_ctor), false, false, true),
        );
    }
}

/// Shared CreateDynamicFunction for the Function/Generator/Async/AsyncGenerator constructors:
/// synthesize `<prefix> anonymous(<params>) { <body> }`, parse it, and build the function object.
fn create_dynamic_function(i: &mut Interp, args: &[Value], prefix: &str) -> Result<Value, Value> {
    // ECMA-262 CreateDynamicFunction. HostGetCodeForEval precedes
    // ToString independently for each parameter and then the body.
    let mut trusted = !args.is_empty();
    let mut parts = Vec::with_capacity(args.len());
    for &arg in args {
        let text = match ab(i.host_eval_text(arg))? {
            Some(text) => text,
            None => {
                trusted = false;
                ab(i.to_string(&arg))?
            }
        };
        parts.push(text.to_string());
    }
    let body = parts.pop().unwrap_or_default();
    let params = parts.join(",");
    let source = format!("{prefix} anonymous({params}\n) {{\n{body}\n}}");
    ab(i.check_compilation(&source, true, trusted))?;
    compile_function(i, prefix, &params, &source)
}

/// HTML event handlers already passed the host's inline-script policy.
/// Compile their FunctionBody without consulting the public Function
/// binding or inheriting the script which first reads the handler.
#[cfg(feature = "embed")]
pub(crate) fn handler_function(i: &mut Interp, params: &str, body: &str) -> Result<Value, Value> {
    let source = format!("function anonymous({params}\n) {{\n{body}\n}}");
    let origin = i.default_runtime_origin(None);
    i.with_runtime_origin(Some(origin), |i| {
        compile_function(i, "function", params, &source)
    })
}

fn compile_function(i: &mut Interp, prefix: &str, params: &str, src: &str) -> Result<Value, Value> {
    // The parameter text must parse as FormalParameters ON ITS OWN — a "/*" or "//" in it must
    // not be able to swallow the synthesized ") {" (spec: ParseText(P, FormalParameters)).
    if !params.is_empty() {
        let probe = format!("{prefix} __check({params}\n) {{}}");
        crate::parser::parse_script(&probe, false)
            .map_err(|e| i.make_error("SyntaxError", e.message))?;
    }
    let (program, source) = crate::parser::parse_script_from(
        src,
        false,
        crate::stack_trace::SourceKind::Function,
        None,
    )
    .map_err(|e| i.make_error("SyntaxError", e.message))?;
    // CreateDynamicFunction -> OrdinaryFunctionCreate: F.[[ScriptOrModule]] is
    // GetActiveScriptOrModule().
    if let Some(referrer) = i.active_script_referrer() {
        source.set_referrer(referrer);
    }
    match program.into_iter().next() {
        Some(crate::ast::Stmt::FuncDecl(f)) => {
            let env = i.global_env;
            let func = i.make_function(f, env);
            // GetPrototypeFromConstructor(new.target, ...): a cross-realm `new other.Function()`
            // gets the other realm's prototype as its [[Prototype]] — including the *fallback*
            // when newTarget.prototype isn't an object (resolved in newTarget's realm).
            let nt = i.constructor_new_target();
            if matches!((nt).view(), ValueView::Obj(_)) {
                let kind_key = match prefix {
                    "function*" => "%GeneratorFunction.prototype%",
                    "async function" => "%AsyncFunction.prototype%",
                    "async function*" => "%AsyncGeneratorFunction.prototype%",
                    _ => "Function",
                };
                match (ab(i.get_member_key(&nt, "prototype"))?).view() {
                    ValueView::Obj(p) => {
                        if let ValueView::Obj(fo) = &(func).view() {
                            fo.borrow_mut().proto = Some(p);
                        }
                    }
                    _ => {
                        if let Some(p) = ctor_realm_proto(i, &nt, kind_key)? {
                            if let ValueView::Obj(fo) = &(func).view() {
                                fo.borrow_mut().proto = Some(p);
                            }
                        }
                    }
                }
            }
            Ok(func)
        }
        _ => Err(i.make_error("SyntaxError", "Function constructor: invalid body")),
    }
}

// ---------------------------------------------------------------------------------------------
// Object
// ---------------------------------------------------------------------------------------------
