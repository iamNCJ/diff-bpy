# diff-bpy Architecture

## Goal

Given a Blender shader node graph, build a differentiable PyTorch forward that
matches the **EEVEE** renderer, so node parameters can be optimized with
autograd and written back into the original shader.

## Layering and the bpy boundary

The single most important invariant:

> The core layers — `ir`, `nodes`, `engine`, `render`, `params`, `values`,
> `closure`, `scene` — are pure torch and never import `bpy`. Only three edge
> modules touch bpy: `schema.probe` (dev-time schema generation), `trace`
> (front-ends that build the IR), and `oracle` (EEVEE — and, for anisotropy,
> Cycles — ground truth for tests).

Dependencies flow one way:

```
schema  <-  ir  <-  trace        (trace reads bpy, consults schema, emits IR)
   ^         ^
 nodes ------+                    (each node forward: depends on schema + ir, pure torch)
   ^
 engine  ->  render               (executor evaluates the graph; render shades closures)
   ^
 oracle / tests
```

## Data flow

1. **Front-end → node_tree.** Either an existing bpy `node_tree`/`.blend`, or
   shader Python code exec'd against the real `bpy` module to build one.
2. **Trace → Graph IR.** `trace.from_node_tree` walks the node tree (following
   reroutes), and for each input socket emits one of three bindings:
   *link* (from another node), *const* (a baked non-differentiable default), or
   *param* (a differentiable default lifted into the `ParamStore`). The choice is
   driven by the schema's per-socket policy. Node properties (enums/bools) are
   baked into `props`.
3. **Execute.** `engine.executor` walks the IR in topological order, resolves
   each input (applying Blender's implicit socket type conversions), dispatches
   to the registered node forward, and caches outputs. The value at the Material
   Output's surface source is returned.
4. **Render.** `render` turns that value into a linear-RGB image. *value-preview*
   shows a node's value directly (for non-shading node alignment); *full-shading*
   (planned) folds a closure tree under the canonical lighting.
5. **Optimize / write back.** Loss against an EEVEE oracle render backpropagates
   into the `ParamStore`; optimized values are written back to the node_tree (and,
   for code input, to the source via captured spans).

## Key data types

- **Graph IR** (`ir/graph.py`): frozen, serializable. `GraphIR` holds
  `{name: NodeInstance}` plus the output `SocketRef`. `InputBinding` is a tagged
  union of link / const / param.
- **ParamStore** (`params.py`): the single home for differentiable parameters,
  kept separate from the frozen IR. Each `Parameter` stores a normalized `raw`
  leaf tensor, a `ParamAddress` (provenance for write-back), and a
  `ParamTransform` (normalized ↔ Blender value space). `to_value()` is the
  differentiable value fed into forwards; `to_blender()` clamps and detaches for
  write-back. An optional `SourceSpan` supports code round-trip.
- **Value model** (`values.py`): every tensor carries a trailing channel dim —
  scalar = `(..., 1)`, vector/color = `(..., 3)` — which removes ambiguity and
  makes float↔vector↔color conversions well defined.
- **Closures** (`closure.py`): shader sockets carry a `Closure` (Emission / BSDF /
  Mix / Add) instead of a tensor; `render` folds the closure tree.

## Schema

`schema.probe` introspects every `ShaderNode*` type in bpy and writes
`schema/generated.py` (checked in): per-node input/output sockets with types,
defaults, and soft/hard limits, plus configurable properties and the Blender
version stamp. `schema/overrides.py` hand-tunes only the exceptions
(differentiability, ranges, EEVEE exclusions). `schema.load_specs()` merges them,
applying the default rule:

- float / vector / color input sockets → differentiable (range from soft limits),
- int / bool / shader sockets → not differentiable,
- node properties → always baked as constants.

## Nodes

Each node is a pure function registered by `bl_idname`:

```python
@register("ShaderNodeMath")
def math_node(inputs, props, ctx):
    ...
    return {"Value": out}
```

Node modules live in `diff_bpy/nodes/` and are auto-discovered (a broken module
is skipped, not fatal), so adding a node is a single new file with no other
edits — which is what makes parallel node implementation conflict-free.

**Gradient policy:** plain torch ops, no smooth surrogates (following diffmat).
The only rule is to keep the autograd graph connected for differentiable inputs.
Naturally-smooth filter nodes (Math, Mix, MapRange, ...) get correct, useful
gradients; piecewise-constant ops simply have zero gradient in flat regions.

## Rendering and alignment

The canonical scene (`scene.py`) — a flat plane, an orthographic camera framing
it, and a point light — is built in EEVEE by the `oracle` and replicated
analytically by `render`. The oracle renders with the **Standard** view
transform (plain linear→sRGB, no AGX), and reads back a linear OpenEXR image, so
the forward can be compared in linear space. Alignment tests crop a small border
to ignore plane-edge antialiasing.

EEVEE is the default alignment target, with one engine split: EEVEE does not
shade the Anisotropy / Rotation / Tangent inputs at all (verified
bit-identical), so **anisotropic specular is aligned to Cycles instead** —
`oracle.render_material(..., engine="CYCLES")` renders the same scene with
Cycles (noise-free under the delta point light) and
`render_full_shading(..., engine="CYCLES")` swaps in the exact anisotropic-GGX
lobe of `render/cycles_ggx.py`. Everything else about the pipeline (IR, params,
write-back) is engine-agnostic.

## Testing

- `tests/test_core.py`, `tests/test_engine.py` — pure torch (IR, params,
  executor, node forwards, gradcheck); no bpy.
- `tests/test_alignment.py`, `tests/nodes/` — `@pytest.mark.bpy` alignment tests
  comparing the forward to EEVEE; skipped automatically when bpy is absent.
