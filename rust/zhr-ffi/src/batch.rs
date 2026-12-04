use glam::{Mat4, Vec3};
use zhr_vulkan::VulkanRenderer;
use zhr_vulkan::shader::ShaderKey;
use zhr_vulkan::types::{BufferId, FogState, GpuLight, TextureId, VertexWw3d, Viewport};

use crate::{stencil_state, vk_state};

// Wire values and layouts are part of the C ABI in zhr_ffi.h.
const SET_SHADER: u32 = 1;
const SET_STENCIL: u32 = 2;
const SET_TEXTURE: u32 = 3;
const SET_TEXTURE_STAGE1: u32 = 4;
const SET_ALPHA_TEST: u32 = 5;
const SET_MATERIAL_HINT: u32 = 6;
const SET_WORLD_TRANSFORM: u32 = 7;
const SET_VIEW_TRANSFORM: u32 = 8;
const SET_PROJ_TRANSFORM: u32 = 9;
const SET_FOG: u32 = 10;
const SET_LIGHTING: u32 = 11;
const SET_DIRECTIONAL_LIGHT: u32 = 12;
const SET_POINT_LIGHT: u32 = 13;
const SET_AMBIENT: u32 = 14;
const CLEAR_LIGHT: u32 = 15;
const SET_TEXTURE_FACTOR: u32 = 16;
const SET_TEX_COMBINE: u32 = 17;
const SET_STAGE_TRANSFORM: u32 = 18;
const DRAW_INDEXED: u32 = 19;
const DRAW_INDEXED_WORLD: u32 = 20;
const DRAW_WW3D: u32 = 21;
const DRAW_WW3D_WORLD: u32 = 22;
const SET_VIEWPORT: u32 = 23;

const VERTEX_WORDS: usize = 14;
const _: () = assert!(size_of::<VertexWw3d>() == VERTEX_WORDS * size_of::<u32>());
const _: () = assert!(align_of::<VertexWw3d>() <= align_of::<u32>());

/// Executes the command stream documented in `zhr_ffi.h` under one renderer lock.
/// Returns 1 on success, or 0 at the first malformed record or renderer error.
/// Successfully executed commands preceding an error remain applied.
///
/// # Safety
/// For a nonempty batch, `data` must point to `byte_len` initialized, readable bytes
/// in a single allocation, kept immutable for the duration of the call. The address
/// and length must be multiples of four. Draws must reference valid geometry ranges
/// as with the individual draw entry points.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn zhr_vk_execute_batch(data: *const u8, byte_len: u32) -> i32 {
    let byte_len = byte_len as usize;
    if byte_len == 0 {
        return 1;
    }
    if cfg!(target_endian = "big")
        || data.is_null()
        || !data.cast::<u32>().is_aligned()
        || byte_len % size_of::<u32>() != 0
        || byte_len > isize::MAX as usize
    {
        return 0;
    }
    // SAFETY: The caller supplies readable immutable bytes. Alignment and length were checked,
    // and any fully initialized word is a valid u32.
    let words =
        unsafe { std::slice::from_raw_parts(data.cast::<u32>(), byte_len / size_of::<u32>()) };
    let Ok(mut guard) = vk_state().lock() else {
        return 0;
    };
    let Some(renderer) = guard.renderer.as_mut() else {
        return 0;
    };
    i32::from(execute(renderer, words).is_some())
}

fn take_words<'a>(words: &mut &'a [u32], count: usize) -> Option<&'a [u32]> {
    let (record, remaining) = words.split_at_checked(count)?;
    *words = remaining;
    Some(record)
}

fn take<const N: usize>(words: &mut &[u32]) -> Option<[u32; N]> {
    let (record, remaining) = words.split_first_chunk::<N>()?;
    *words = remaining;
    Some(*record)
}

fn matrix(words: &mut &[u32]) -> Option<Mat4> {
    Some(Mat4::from_cols_array(
        &take::<16>(words)?.map(f32::from_bits),
    ))
}

fn execute(renderer: &mut VulkanRenderer, mut words: &[u32]) -> Option<()> {
    while let Some((&opcode, remaining)) = words.split_first() {
        words = remaining;
        match opcode {
            SET_SHADER => {
                let [bits] = take(&mut words)?;
                renderer.set_shader(ShaderKey::from_raw(bits));
            }
            SET_STENCIL => {
                let [
                    enabled,
                    func,
                    fail,
                    depth_fail,
                    pass,
                    mask,
                    write_mask,
                    reference,
                ] = take(&mut words)?;
                renderer.set_stencil(stencil_state(
                    enabled != 0,
                    func,
                    [fail, depth_fail, pass],
                    [mask, write_mask, reference],
                ));
            }
            SET_TEXTURE | SET_TEXTURE_STAGE1 => {
                let [id] = take(&mut words)?;
                renderer.set_texture_stage(
                    u32::from(opcode == SET_TEXTURE_STAGE1),
                    (id != 0).then_some(TextureId(id)),
                );
            }
            SET_ALPHA_TEST => {
                let [alpha_ref] = take(&mut words)?.map(f32::from_bits);
                renderer.set_alpha_test_ref(alpha_ref);
            }
            SET_MATERIAL_HINT => {
                let [hint] = take(&mut words)?;
                renderer.set_material_hint(hint);
            }
            SET_WORLD_TRANSFORM => renderer.set_world(matrix(&mut words)?),
            SET_VIEW_TRANSFORM => renderer.set_view(matrix(&mut words)?),
            SET_PROJ_TRANSFORM => renderer.set_projection(matrix(&mut words)?),
            SET_FOG => {
                let [enabled, r, g, b, start, end] = take(&mut words)?;
                let [r, g, b, start, end] = [r, g, b, start, end].map(f32::from_bits);
                renderer.set_fog(FogState {
                    enabled: enabled != 0,
                    color: [r, g, b],
                    start,
                    end,
                });
            }
            SET_LIGHTING => {
                let [enabled] = take(&mut words)?;
                renderer.set_lighting_enabled(enabled != 0);
            }
            SET_DIRECTIONAL_LIGHT => {
                let [index, dx, dy, dz, r, g, b] = take(&mut words)?;
                renderer.set_lighting_enabled(true);
                renderer.set_light(
                    index as usize,
                    GpuLight::directional(
                        Vec3::from_array([dx, dy, dz].map(f32::from_bits)),
                        Vec3::from_array([r, g, b].map(f32::from_bits)),
                    ),
                );
            }
            SET_POINT_LIGHT => {
                let [index, px, py, pz, r, g, b, range] = take(&mut words)?;
                renderer.set_lighting_enabled(true);
                renderer.set_light(
                    index as usize,
                    GpuLight::point(
                        Vec3::from_array([px, py, pz].map(f32::from_bits)),
                        Vec3::from_array([r, g, b].map(f32::from_bits)),
                        f32::from_bits(range),
                    ),
                );
            }
            SET_AMBIENT => {
                renderer.set_ambient(Vec3::from_array(take(&mut words)?.map(f32::from_bits)))
            }
            CLEAR_LIGHT => {
                let [index] = take(&mut words)?;
                renderer.clear_light(index as usize);
            }
            SET_TEXTURE_FACTOR => {
                renderer.set_texture_factor(take(&mut words)?.map(f32::from_bits))
            }
            SET_TEX_COMBINE => {
                let [stage, color_op, color_args, alpha_op, alpha_args] = take(&mut words)?;
                renderer.set_stage_state(stage, color_op, color_args, alpha_op, alpha_args);
            }
            SET_STAGE_TRANSFORM => {
                let [stage, mode, src_idx, has_matrix] = take(&mut words)?;
                let transform = if has_matrix != 0 {
                    Some(matrix(&mut words)?)
                } else {
                    None
                };
                renderer.set_tex_gen(stage, mode, src_idx, transform);
            }
            DRAW_INDEXED | DRAW_INDEXED_WORLD => {
                let [vb, ib, index_count, first_index, vertex_offset] = take(&mut words)?;
                if vb == 0 || ib == 0 || index_count == 0 {
                    return None;
                }
                if opcode == DRAW_INDEXED_WORLD {
                    renderer.set_world(matrix(&mut words)?);
                }
                renderer
                    .draw_indexed(
                        BufferId(vb),
                        BufferId(ib),
                        index_count,
                        first_index,
                        vertex_offset as i32,
                    )
                    .ok()?;
            }
            DRAW_WW3D | DRAW_WW3D_WORLD => {
                let [vertex_count, index_count] = take(&mut words)?;
                let world = if opcode == DRAW_WW3D_WORLD {
                    Some(matrix(&mut words)?)
                } else {
                    None
                };
                let vertex_count = vertex_count as usize;
                let index_count = index_count as usize;
                let vertex_words = take_words(&mut words, vertex_count.checked_mul(VERTEX_WORDS)?)?;
                let index_words = take_words(&mut words, index_count.div_ceil(2))?;
                // SAFETY: Counts were checked against the aligned word slices. VertexWw3d is POD,
                // with its exact size/alignment asserted above. The index slice excludes padding.
                let vertices = unsafe {
                    std::slice::from_raw_parts(
                        vertex_words.as_ptr().cast::<VertexWw3d>(),
                        vertex_count,
                    )
                };
                let indices = unsafe {
                    std::slice::from_raw_parts(index_words.as_ptr().cast::<u16>(), index_count)
                };
                if let Some(world) = world {
                    renderer.set_world(world);
                }
                renderer.draw_dynamic(vertices, indices).ok()?;
            }
            SET_VIEWPORT => {
                let [x, y, width, height, min_z, max_z] = take(&mut words)?;
                renderer.set_viewport(Viewport {
                    x,
                    y,
                    width,
                    height,
                    min_z: f32::from_bits(min_z),
                    max_z: f32::from_bits(max_z),
                });
            }
            _ => return None,
        }
    }
    Some(())
}
