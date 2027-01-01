<h1 align="center">
  <img src="assets/diff-bpy.svg" width="100%" alt="diff-bpy — Differentiable Blender shaders in PyTorch. A shader graph produces a blue stone material, and gradients flow back to the node parameters.">
</h1>

**Fit Blender shader parameters with PyTorch and write the results back to the original material.** diff-bpy traces a Blender shader graph into a fixed computational graph, evaluates it on a plane, and exposes continuous controls to PyTorch autograd. You choose the loss and optimizer. The result can be an updated Blender node tree or an edited Python shader.

[Supported nodes](docs/coverage.md) · [Visual comparisons](docs/node_gallery.md) · [Architecture](docs/architecture.md) · [Parameter coverage](docs/param_coverage.md) · [MatDuet on arXiv](https://arxiv.org/abs/2612.49288) · [BibTeX](#citation)

## 📦 Installation

The core runs on Python 3.11+ with PyTorch and NumPy. To trace Blender materials, run the example below, or use diff-bpy with MatDuet, use Python 3.13 and the Blender 5.2.0 Python wheel.

```bash
git clone https://github.com/iamNCJ/diff-bpy.git
cd diff-bpy
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install '.[bpy]'
```

On Ubuntu, the Blender wheel may also need `libsm6 libxext6 libxrender1 libxi6 libxkbcommon0 libgl1 libegl1 libgomp1`. For a particular CUDA version, install the matching PyTorch build first. The example also works on CPU.

If your environment already includes Blender, install the package with `python -m pip install .`. For MatDuet, use the path to this checkout wherever its instructions specify `/path/to/diff-bpy`.

## 🎨 Fit a shader and export Python

This example fits the color of an emission shader to a linear RGB target. It traces the shader once, optimizes only its color, and prints the updated Python code. **Run `trace_code` only on trusted input.** It executes the supplied Python in the current process.

```python
import torch
from diff_bpy.engine import execute
from diff_bpy.nodes._context import make_plane_context
from diff_bpy.render import render_value_preview
from diff_bpy.trace import trace_code, write_back_to_code

source = """
def shader_material(material):
    tree = material.node_tree
    emit = tree.nodes.new("ShaderNodeEmission")
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    emit.inputs["Color"].default_value = (0.2, 0.5, 0.8, 1.0)
    tree.links.new(emit.outputs["Emission"], output.inputs["Surface"])
"""

ir, params, source, material = trace_code(source)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
params.to(device)
ctx = make_plane_context(res=32, device=device)
target = torch.tensor([0.8, 0.3, 0.1], device=device)
color = next(key for key in params.params if key.endswith("/Color"))
optimizer = torch.optim.Adam([params[color].raw], lr=0.02)

for _ in range(250):
    optimizer.zero_grad()
    image = render_value_preview(execute(ir, params, ctx), ctx)
    loss = (image - target).square().mean()
    loss.backward()
    optimizer.step()
    params.clamp_()

updated, skipped = write_back_to_code(params, source)
print(updated)
print("Skipped parameters", skipped)
```

The RGB values in the printed assignment should be close to `(0.8, 0.3, 0.1)`. Alpha stays at `1.0`. For an image target, provide a linear RGB tensor of shape `(H, W, 3)` on the same device. Row zero corresponds to the plane's negative Y edge.

## 🧩 Work with existing materials

| Goal | API |
| --- | --- |
| Trace a live Blender material | `ir, params = trace_material(material)` from `diff_bpy.trace` |
| Evaluate the graph | `closure = execute(ir, params, ctx)` |
| Inspect color without lighting | `render_value_preview(closure, ctx)` |
| Shade under a light | `render_full_shading(closure, ctx)` from `diff_bpy.render` |
| Update Blender sockets | `write_back(params, material.node_tree)` from `diff_bpy.trace` |
| Update Python literals | `updated, skipped = write_back_to_code(params, source)` |

Move the parameter store to the target device before creating an optimizer. To fit all exposed controls, pass `list(params.tensors())` to Adam. If you change the node graph, trace it again. Inspect `skipped` after write-back. Computed expressions and assignments shared by multiple parameters may lack a unique literal to update.

## 🔬 Rendering scope

diff-bpy evaluates a planar surface with differentiable approximations of Blender shading. The [node reference](docs/coverage.md) documents 76 supported node types and lists exclusions. The [gallery](docs/node_gallery.md) compares Blender and PyTorch output. Check the final result in Blender, especially for complex lighting, geometry, and view-dependent effects.

- The default shading model targets EEVEE. Use `engine="CYCLES"` in `render_full_shading` for Cycles-style anisotropic reflections. Both modes run in PyTorch.
- [Planar transmission](docs/planar-transmission.md) approximates refraction through a single interface with a known background.
- [Subsurface diffusion](docs/subsurface-diffusion.md) approximates scattering with an RGB Gaussian filter on the diffuse component.

Both experimental features are opt-in. Their documentation covers the required scene inputs, differentiable parameters, and limitations.

## 🧪 Tests

From the checkout, install the test dependencies and run the CPU-friendly core suite.

```bash
python -m pip install -e '.[dev]'
python -m pytest -q -m "not bpy"
```

With the Blender extra installed, run `python -m pytest -q` for the full suite. EEVEE image comparisons require a working graphics backend. The [write-back tests](tests/test_code_roundtrip.py) exercise Python round trips without requiring EEVEE rendering.

## 📄 License

diff-bpy is distributed under the [GNU Affero General Public License v3.0](LICENSE). The [third-party notices](THIRD_PARTY_NOTICES.md) list upstream Blender and Cycles sources, copyright holders and license texts.

<a id="citation"></a>

## 📚 Citation

If you use diff-bpy in your research, please cite the [MatDuet paper](https://arxiv.org/abs/2612.49288) ([ICLR 2027](https://openreview.net/forum?id=eLvp9bvgj8)).

```bibtex
@inproceedings{zeng2027matduet,
  title     = {{MatDuet}: Agentic Procedural Material Extraction from Generative Video Models},
  author    = {Zeng, Chong and Yang, Xuanda and Zhang, Lvmin and Ha{\v{s}}an, Milo{\v{s}} and Agrawala, Maneesh},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  eprint    = {2612.49288},
  archivePrefix = {arXiv},
  url       = {https://openreview.net/forum?id=eLvp9bvgj8}
}
```
