# Third-party notices

diff-bpy uses the [GNU Affero General Public License v3.0](LICENSE).
Parts of the shader implementations are adapted from Blender and Cycles.
The upstream licenses and copyright notices below continue to apply to
those parts. Keep this file and the license texts with redistributions.

## Blender and Cycles

The source links refer to [Blender 5.0.0](https://github.com/blender/blender/tree/v5.0.0).
The diff-bpy authors translated shader operations into batched PyTorch
tensor operations, adapted input conventions and added support for automatic
differentiation. Some files serve as behavioral references. Source paths
are listed to identify the upstream work, including the following adaptations.

- `diff_bpy/nodes/radial_tiling.py` implements the shared rounded-polygon functions.
- `diff_bpy/nodes/tex_wave.py` implements the wave profiles, Perlin noise and fractal noise.
- `diff_bpy/nodes/tex_noise.py`, `tex_white_noise.py`, `tex_gabor.py` and
  `tex_voronoi.py` implement noise and hashing routines.
- `diff_bpy/nodes/tex_brick.py`, `tex_checker.py` and `tex_magic.py` implement procedural textures.
- `diff_bpy/nodes/fresnel.py` and `normal_map.py` implement Blender shading operations.
- `diff_bpy/nodes/wavelength.py` includes the CIE color matching table from
  `source/blender/imbuf/intern/colormanagement.cc`.

The Perlin noise implementation includes work adapted from Open Shading Language.
Copyright (c) 2009-2010 Sony Pictures Imageworks Inc., et al. All Rights Reserved.
See the [BSD three-clause terms and disclaimer](LICENSES/BSD-3-Clause.txt).

The Voronoi implementation includes work by Inigo Quilez, identified in
`voronoi.h` and `noise.cc`. Copyright (c) 2013 Inigo Quilez.
See the [MIT license](LICENSES/MIT.txt).

## Upstream file notices

The links below group files by their upstream license identifiers.
For GPL-2.0-or-later material see the [GPL v2](LICENSES/GPL-2.0-or-later.txt)
and [GPL v3](LICENSES/GPL-3.0-or-later.txt) texts.

### [Apache-2.0](LICENSES/Apache-2.0.txt)

| Blender source | Copyright |
| --- | --- |
| [`intern/cycles/kernel/osl/shaders/node_mapping.osl`](https://github.com/blender/blender/blob/v5.0.0/intern/cycles/kernel/osl/shaders/node_mapping.osl) | 2011-2022 Blender Foundation |
| [`intern/cycles/kernel/osl/shaders/node_noise_texture.osl`](https://github.com/blender/blender/blob/v5.0.0/intern/cycles/kernel/osl/shaders/node_noise_texture.osl) | 2011-2022 Blender Foundation |
| [`intern/cycles/kernel/osl/shaders/node_radial_tiling.osl`](https://github.com/blender/blender/blob/v5.0.0/intern/cycles/kernel/osl/shaders/node_radial_tiling.osl) | 2024-2025 Blender Authors |
| [`intern/cycles/kernel/osl/shaders/node_vector_displacement.osl`](https://github.com/blender/blender/blob/v5.0.0/intern/cycles/kernel/osl/shaders/node_vector_displacement.osl) | 2011-2022 Blender Foundation |
| [`intern/cycles/kernel/osl/shaders/node_vector_rotate.osl`](https://github.com/blender/blender/blob/v5.0.0/intern/cycles/kernel/osl/shaders/node_vector_rotate.osl) | 2011-2022 Blender Foundation |
| [`intern/cycles/kernel/svm/brick.h`](https://github.com/blender/blender/blob/v5.0.0/intern/cycles/kernel/svm/brick.h) | 2011-2022 Blender Foundation |
| [`intern/cycles/kernel/svm/checker.h`](https://github.com/blender/blender/blob/v5.0.0/intern/cycles/kernel/svm/checker.h) | 2011-2022 Blender Foundation |
| [`intern/cycles/kernel/svm/fractal_noise.h`](https://github.com/blender/blender/blob/v5.0.0/intern/cycles/kernel/svm/fractal_noise.h) | 2011-2022 Blender Foundation |
| [`intern/cycles/kernel/svm/gabor.h`](https://github.com/blender/blender/blob/v5.0.0/intern/cycles/kernel/svm/gabor.h) | 2024 Blender Foundation |
| [`intern/cycles/kernel/svm/hsv.h`](https://github.com/blender/blender/blob/v5.0.0/intern/cycles/kernel/svm/hsv.h) | 2011-2022 Blender Foundation |
| [`intern/cycles/kernel/svm/magic.h`](https://github.com/blender/blender/blob/v5.0.0/intern/cycles/kernel/svm/magic.h) | 2011-2022 Blender Foundation |
| [`intern/cycles/kernel/svm/radial_tiling_shared.h`](https://github.com/blender/blender/blob/v5.0.0/intern/cycles/kernel/svm/radial_tiling_shared.h) | 2024-2025 Blender Authors |
| [`intern/cycles/kernel/svm/voronoi.h`](https://github.com/blender/blender/blob/v5.0.0/intern/cycles/kernel/svm/voronoi.h) | 2011-2022 Blender Foundation |
| [`intern/cycles/kernel/svm/wave.h`](https://github.com/blender/blender/blob/v5.0.0/intern/cycles/kernel/svm/wave.h) | 2011-2022 Blender Foundation |
| [`intern/cycles/kernel/svm/white_noise.h`](https://github.com/blender/blender/blob/v5.0.0/intern/cycles/kernel/svm/white_noise.h) | 2011-2022 Blender Foundation |
| [`intern/cycles/util/hash.h`](https://github.com/blender/blender/blob/v5.0.0/intern/cycles/util/hash.h) | 2011-2022 Blender Foundation |

### [BSD-3-Clause](LICENSES/BSD-3-Clause.txt)

| Blender source | Copyright |
| --- | --- |
| [`intern/cycles/kernel/svm/noise.h`](https://github.com/blender/blender/blob/v5.0.0/intern/cycles/kernel/svm/noise.h) | 2009-2010 Sony Pictures Imageworks Inc., et al. All Rights Reserved.<br>2011-2022 Blender Foundation |

### [GPL-2.0-or-later](LICENSES/GPL-2.0-or-later.txt)

| Blender source | Copyright |
| --- | --- |
| [`source/blender/blenkernel/intern/colorband.cc`](https://github.com/blender/blender/blob/v5.0.0/source/blender/blenkernel/intern/colorband.cc) | 2001-2002 NaN Holding BV. All rights reserved. |
| [`source/blender/blenkernel/intern/colortools.cc`](https://github.com/blender/blender/blob/v5.0.0/source/blender/blenkernel/intern/colortools.cc) | 2005 Blender Authors |
| [`source/blender/blenkernel/intern/curve.cc`](https://github.com/blender/blender/blob/v5.0.0/source/blender/blenkernel/intern/curve.cc) | 2001-2002 NaN Holding BV. All rights reserved. |
| [`source/blender/blenlib/BLI_hash.h`](https://github.com/blender/blender/blob/v5.0.0/source/blender/blenlib/BLI_hash.h) | 2023 Blender Authors |
| [`source/blender/blenlib/BLI_noise.hh`](https://github.com/blender/blender/blob/v5.0.0/source/blender/blenlib/BLI_noise.hh) | 2023 Blender Authors |
| [`source/blender/draw/engines/eevee/eevee_film.cc`](https://github.com/blender/blender/blob/v5.0.0/source/blender/draw/engines/eevee/eevee_film.cc) | 2021 Blender Authors |
| [`source/blender/draw/engines/eevee/eevee_film_shared.hh`](https://github.com/blender/blender/blob/v5.0.0/source/blender/draw/engines/eevee/eevee_film_shared.hh) | 2023 Blender Authors |
| [`source/blender/draw/engines/eevee/shaders/eevee_closure_lib.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/draw/engines/eevee/shaders/eevee_closure_lib.glsl) | 2023 Blender Authors |
| [`source/blender/draw/engines/eevee/shaders/eevee_nodetree_lib.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/draw/engines/eevee/shaders/eevee_nodetree_lib.glsl) | 2022-2023 Blender Authors |
| [`source/blender/draw/intern/draw_handle.hh`](https://github.com/blender/blender/blob/v5.0.0/source/blender/draw/intern/draw_handle.hh) | 2022 Blender Authors |
| [`source/blender/gpu/shaders/common/gpu_shader_common_color_utils.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/gpu/shaders/common/gpu_shader_common_color_utils.glsl) | 2019-2023 Blender Authors |
| [`source/blender/gpu/shaders/common/gpu_shader_common_hash.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/gpu/shaders/common/gpu_shader_common_hash.glsl) | 2019-2022 Blender Authors |
| [`source/blender/gpu/shaders/common/gpu_shader_common_math_utils.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/gpu/shaders/common/gpu_shader_common_math_utils.glsl) | 2019-2023 Blender Authors |
| [`source/blender/gpu/shaders/gpu_shader_codegen_lib.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/gpu/shaders/gpu_shader_codegen_lib.glsl) | 2020-2023 Blender Authors |
| [`source/blender/gpu/shaders/material/gpu_shader_material_bump.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/gpu/shaders/material/gpu_shader_material_bump.glsl) | 2019-2023 Blender Authors |
| [`source/blender/gpu/shaders/material/gpu_shader_material_fresnel.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/gpu/shaders/material/gpu_shader_material_fresnel.glsl) | 2019-2022 Blender Authors |
| [`source/blender/gpu/shaders/material/gpu_shader_material_hue_sat_val.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/gpu/shaders/material/gpu_shader_material_hue_sat_val.glsl) | 2019-2022 Blender Authors |
| [`source/blender/gpu/shaders/material/gpu_shader_material_layer_weight.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/gpu/shaders/material/gpu_shader_material_layer_weight.glsl) | 2019-2022 Blender Authors |
| [`source/blender/gpu/shaders/material/gpu_shader_material_mapping.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/gpu/shaders/material/gpu_shader_material_mapping.glsl) | 2019-2022 Blender Authors |
| [`source/blender/gpu/shaders/material/gpu_shader_material_mix_color.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/gpu/shaders/material/gpu_shader_material_mix_color.glsl) | 2022 Blender Authors |
| [`source/blender/gpu/shaders/material/gpu_shader_material_normal_map.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/gpu/shaders/material/gpu_shader_material_normal_map.glsl) | 2019-2023 Blender Authors |
| [`source/blender/gpu/shaders/material/gpu_shader_material_squeeze.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/gpu/shaders/material/gpu_shader_material_squeeze.glsl) | 2019 Blender Authors |
| [`source/blender/gpu/shaders/material/gpu_shader_material_tex_brick.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/gpu/shaders/material/gpu_shader_material_tex_brick.glsl) | 2019-2022 Blender Authors |
| [`source/blender/gpu/shaders/material/gpu_shader_material_tex_gabor.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/gpu/shaders/material/gpu_shader_material_tex_gabor.glsl) | 2024 Blender Authors |
| [`source/blender/gpu/shaders/material/gpu_shader_material_tex_gradient.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/gpu/shaders/material/gpu_shader_material_tex_gradient.glsl) | 2019 Blender Authors |
| [`source/blender/gpu/shaders/material/gpu_shader_material_tex_magic.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/gpu/shaders/material/gpu_shader_material_tex_magic.glsl) | 2019-2021 Blender Authors |
| [`source/blender/gpu/shaders/material/gpu_shader_material_tex_wave.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/gpu/shaders/material/gpu_shader_material_tex_wave.glsl) | 2019-2023 Blender Authors |
| [`source/blender/gpu/shaders/material/gpu_shader_material_tex_white_noise.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/gpu/shaders/material/gpu_shader_material_tex_white_noise.glsl) | 2019-2022 Blender Authors |
| [`source/blender/gpu/shaders/material/gpu_shader_material_vector_displacement.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/gpu/shaders/material/gpu_shader_material_vector_displacement.glsl) | 2019-2022 Blender Authors |
| [`source/blender/gpu/shaders/material/gpu_shader_material_vector_rotate.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/gpu/shaders/material/gpu_shader_material_vector_rotate.glsl) | 2020-2022 Blender Authors |
| [`source/blender/gpu/shaders/material/gpu_shader_material_wavelength.glsl`](https://github.com/blender/blender/blob/v5.0.0/source/blender/gpu/shaders/material/gpu_shader_material_wavelength.glsl) | 2021-2022 Blender Authors |
| [`source/blender/imbuf/intern/colormanagement.cc`](https://github.com/blender/blender/blob/v5.0.0/source/blender/imbuf/intern/colormanagement.cc) | 2024 Blender Authors |
| [`source/blender/imbuf/opencolorio/OCIO_matrix.hh`](https://github.com/blender/blender/blob/v5.0.0/source/blender/imbuf/opencolorio/OCIO_matrix.hh) | 2025 Blender Authors |
| [`source/blender/makesdna/DNA_color_types.h`](https://github.com/blender/blender/blob/v5.0.0/source/blender/makesdna/DNA_color_types.h) | 2006 Blender Authors |
| [`source/blender/nodes/shader/nodes/node_shader_bevel.cc`](https://github.com/blender/blender/blob/v5.0.0/source/blender/nodes/shader/nodes/node_shader_bevel.cc) | 2005 Blender Authors |
| [`source/blender/nodes/shader/nodes/node_shader_normal_map.cc`](https://github.com/blender/blender/blob/v5.0.0/source/blender/nodes/shader/nodes/node_shader_normal_map.cc) | 2005 Blender Authors |
| [`source/blender/nodes/shader/nodes/node_shader_squeeze.cc`](https://github.com/blender/blender/blob/v5.0.0/source/blender/nodes/shader/nodes/node_shader_squeeze.cc) | 2005 Blender Authors |

### [GPL-2.0-or-later](LICENSES/GPL-2.0-or-later.txt) and [BSD-3-Clause](LICENSES/BSD-3-Clause.txt)

| Blender source | Copyright |
| --- | --- |
| [`source/blender/blenlib/intern/noise.cc`](https://github.com/blender/blender/blob/v5.0.0/source/blender/blenlib/intern/noise.cc) | 2009-2010 Sony Pictures Imageworks Inc., et al. All Rights Reserved. (BSD-3-Clause).<br>2011 Blender Authors (GPL-2.0-or-later). |
