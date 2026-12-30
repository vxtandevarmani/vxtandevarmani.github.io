+++
title = "engimura: a json schema validator that compiles itself"
date = 2026-12-30
description = "the first futamura projection, applied to json schema: specialise an interpreter on one schema, emit native code, run 4-7x faster than the jsonschema crate."
[taxonomies]
tags = ["rust", "compilers", "jit"]
[extra]
toc = true
+++

a json schema validator is an interpreter. the schema is the program, the document is the input, and the answer is one bit. every validator i have read walks the schema at runtime: look up the keyword, branch on it, recurse. that walk happens again for every document, even though the schema never changes.

engimura stops doing that. it takes the schema once, writes the validator that schema *would* have been if a person wrote it by hand, and compiles it to machine code with cranelift (or llvm, if you ask). then it validates documents straight from bytes.

the code is at [github.com/vxtandevarmani/engimura](https://github.com/vxtandevarmani/engimura). it passes all 1300 required tests of the official 2020-12 suite.

## the idea: futamura's first projection

in 1971 yoshihiko futamura noticed something simple. if you have an interpreter `int(program, input)` and you fix the program, you can *partially evaluate* the interpreter: run every part that only depends on the program now, and leave behind only the parts that depend on the input. what is left is a compiled program.

```
int(schema, doc)          the usual validator: walks the schema every time
mix(int, schema) = f      specialise once
f(doc)                    same answer, no schema left to walk
```

that is the first projection. the second and third (compiling the compiler, then the compiler generator) are the famous ones, but the first one is the one that pays rent. a json schema is the perfect victim: it is fixed for the lifetime of a service, and it is checked millions of times.

engimura does the specialisation by hand rather than with a generic partial evaluator. the interpreter and the compiler are written side by side, and the compiler emits exactly the code the interpreter would have run for that schema node, with every schema lookup already done.

{% diagram(caption="the whole pipeline. the schema side runs once; the document side runs per request.") %}
<span class="g">  schema.json</span>                         <span class="g">document bytes</span>
       │                                       │
       ▼                                       ▼
  ┌──────────┐   ┌────────────┐          ┌──────────┐
  │ builder  │──▶│ compiler   │          │ tape     │
  │ $ref,$id │   │ 1 fn/node  │          │ parser   │
  └──────────┘   └─────┬──────┘          └────┬─────┘
                       │ <span class="k">cranelift / llvm</span>     │ <span class="q">Vec&lt;u64&gt;</span>
                       ▼                      ▼
                 ┌────────────┐   reads  ┌──────────┐
                 │ native fn  │◀─────────│ words    │
                 └─────┬──────┘          └──────────┘
                       ▼
                  <span class="k">true / false</span>
{% end %}

## making the interpreter complete

before compiling anything, the interpreter had to be right, because the compiler is checked against it. 2020-12 has a few keywords that make a naive design fall over:

- **`$ref` and `$id`.** every subschema can declare its own base uri, and refs resolve against it. the builder indexes every resource and anchor up front, so a ref is a lookup into a table, never a search at validation time.
- **`$dynamicRef`.** this one looks at the *dynamic* scope: which schemas you passed through to get here. the interpreter keeps a stack of resources it has entered, and a dynamic ref walks it outward to find the first matching `$dynamicAnchor`.
- **`unevaluatedProperties` / `unevaluatedItems`.** these depend on what every *other* keyword touched, including through `allOf`, `if`/`then` and refs. the interpreter keeps "marks", one bool per property or item, and only keeps the marks from branches that passed.

{% note(kind="info") %}
anything the compiled code can't handle cheaply (dynamic refs, unevaluated marks) falls back to the interpreter for just that node. most real schemas never hit the fallback, but the suite does, which is why it passes.
{% end %}

## the compiler

the compiler emits one native function per schema node. most of the speed comes from three small tricks:

### key matching without a hash map

`properties` becomes a `switch` on the key's length, then a direct byte comparison against each known key of that length. the comparison uses overlapping loads: a 12-byte key is one 8-byte load from the start and one from the end, two compares, done. no hashing, no string table.

### required as a bitmask

each `required` key gets a bit. matching a key sets its bit, and at the end of the object one compare against the full mask tells you whether anything is missing.

### an inliner

function calls between nodes were the next cost. the compiler now inlines a child node when it is cheap (a cost budget of 40 and a depth of 8, with a stack to stop recursive refs from inlining forever). this was a smaller win than i expected: once the checks are this tight, the time goes to reading the document, not to the checks.

## the tape

that leads to the real bottleneck. other validators take a `serde_json::Value`: a tree of heap allocations, a `BTreeMap` or `IndexMap` per object, a `String` per key. building it costs far more than validating it.

engimura parses bytes into a *tape* instead: one flat `Vec<u64>`, one pass, no allocation per value. strings point back into the input. arrays and objects store how many words they span, so skipping a whole subtree you don't care about is a single add.

{% diagram(caption="a 21-byte document becomes 13 words. the generated code walks this with plain loads.") %}
<span class="g">  {"id":7,"name":"ana"}</span>  →  13 words
&#160;
   0 <span class="k">OBJ</span> count=2        <span class="d">│ header: tag | count&lt;&lt;8</span>
   1 total=12           <span class="d">│ words to skip the object</span>
   2 <span class="k">STR</span> bytes=2        <span class="d">│ key</span>
   3 ptr → "id"         
   4 chars=2            
   5 <span class="k">INT</span>                <span class="d">│ value</span>
   6 7                  
   7 <span class="k">STR</span> bytes=4        <span class="d">│ key</span>
   8 ptr → "name"       
   9 chars=4            
  10 <span class="k">STR</span> bytes=3        <span class="d">│ value</span>
  11 ptr → "ana"        
  12 chars=3            
{% end %}

the generated code reads the tape directly. a type check is one load and a compare on the low byte.

## numbers

all of these are criterion runs against the [jsonschema](https://crates.io/crates/jsonschema) crate, in its normal runtime mode and in its `macro` mode, which also generates code at build time. "order" is the mid-sized schema (nested objects, arrays, patterns).

{% diagram(caption="end to end, bytes in, true/false out, order schema. shorter is better. linux vm.") %}
tape crane  <span class="c1">▇▇▇▇▇▇▇</span> 3.3 µs
tape llvm   <span class="c2">▇▇▇▇▇▇</span> 3.1 µs
macro       <span class="c3">▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇</span> 19 µs
runtime     <span class="c4">▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇</span> 22.1 µs
{% end %}

end to end that is about **5.8x faster than macro** and **6.7x faster than runtime** for the cranelift build. most of that is the tape: the competitors pay for building a `Value` first.

to be fair, here is validation only, with the document already parsed for everyone:

{% diagram(caption="validation only, order schema, document pre-parsed. still shorter is better.") %}
tape crane  <span class="c1">▇▇▇▇▇▇▇▇</span> 0.958 µs
tape llvm   <span class="c2">▇▇▇▇▇▇</span> 0.737 µs
macro       <span class="c3">▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇</span> 2.98 µs
runtime     <span class="c4">▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇</span> 5.71 µs
{% end %}

| schema | tape crane | tape llvm | macro | runtime |
|---|---|---|---|---|
| user | 164 ns | 59 ns | 156 ns | 449 ns |
| order | 958 ns | 737 ns | 2.98 µs | 5.71 µs |
| batch | 5.18 µs | 2.43 µs | 6.10 µs | 28.8 µs |

on the smallest schema, cranelift only ties the macro build. on everything bigger it wins, and llvm wins everywhere.

## cranelift or llvm

| schema | crane compile | llvm compile | runtime build |
|---|---|---|---|
| user | 1.9 ms | 54 ms | 0.05 ms |
| order | 5.3 ms | 157 ms | 0.22 ms |
| batch | 0.8 ms | 24 ms | 0.01 ms |

llvm at `-O2` makes faster code, up to 2x on pure validation. it also takes about 30x longer to compile, and it drags a whole llvm install into your build. on apple silicon the gap was bigger (78 ns vs 334 ns on the user schema), because cranelift's aarch64 backend is younger than its x86 one.

end to end, the gap mostly disappears, because the tape parse is the same for both. so cranelift is the default, and llvm sits behind a cargo feature for people who compile one schema at startup and then run it forever.

{% note(kind="warn") %}
one aarch64 surprise: cranelift doesn't implement `FloatCC::OrderedNotEqual` there, and it panics at compile time instead of failing politely. checking `|x| < inf` does the same job and works on both.
{% end %}

## what it isn't

- the only comparison is against the jsonschema crate. i haven't benchmarked it against simd-json-based setups or other languages.
- the parser is a plain scalar loop. there is no simd here yet, so a simd tape parser is the obvious next step.
- it hasn't been fuzzed. the suite and a differential random test against the interpreter are all the evidence there is.
- 2020-12 only, and `format` is not checked (it's an annotation by default in 2020-12 anyway).

---

the part i like most is how little cleverness it took. no new algorithm, just an old idea from 1971 pointed at a problem where the program really is fixed and the input really is hot. if your service checks the same schema all day, you are running an interpreter you could have compiled.
