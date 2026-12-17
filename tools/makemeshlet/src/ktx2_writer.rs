//! 纯 Rust 3D KTX2 (`VK_FORMAT_E5B9G9R9_UFLOAT_PACK32` / `Rgb9e5Ufloat`) 写出模块
//! 严格遵循 Bevy `irradiance_volume.wesl` 的 3D Ambient Cube 纹理规格 `(Rx, 2*Ry, 3*Rz)`。

use bytemuck::cast_slice;

#[inline]
pub fn pack_rgb9e5(r: f32, g: f32, b: f32) -> u32 {
    let r = r.clamp(0.0, 65408.0);
    let g = g.clamp(0.0, 65408.0);
    let b = b.clamp(0.0, 65408.0);
    let max_val = r.max(g).max(b);
    if max_val < 1e-15 {
        return 0;
    }
    let exp_shared = (max_val.log2().floor() as i32 + 1 + 15).clamp(0, 31);
    let denom = 2.0f32.powi(exp_shared - 15 - 9);
    let max_c = 511.0;
    let rm = (r / denom).round().min(max_c) as u32;
    let gm = (g / denom).round().min(max_c) as u32;
    let bm = (b / denom).round().min(max_c) as u32;
    (rm & 0x1FF) | ((gm & 0x1FF) << 9) | ((bm & 0x1FF) << 18) | (((exp_shared as u32) & 0x1F) << 27)
}

#[inline]
#[allow(dead_code)]
pub fn unpack_rgb9e5(val: u32) -> [f32; 3] {
    let rm = val & 0x1FF;
    let gm = (val >> 9) & 0x1FF;
    let bm = (val >> 18) & 0x1FF;
    let exp = (val >> 27) & 0x1F;
    let scale = 2.0f32.powi(exp as i32 - 15 - 9);
    [rm as f32 * scale, gm as f32 * scale, bm as f32 * scale]
}

/// 标准 DFD 数据块：VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 (124 bytes)
const DFD_RGB9E5: [u8; 124] = [
    0x7C, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x78, 0x00,
    0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x00, 0x00, 0x1B, 0x00, 0x04, 0x20,
    0x00, 0x00, 0x00, 0x00, 0x0F, 0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00,
    0x09, 0x00, 0x08, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x21, 0x00, 0x00, 0x1B, 0x00, 0x04, 0x21, 0x00, 0x00, 0x00, 0x00,
    0x0F, 0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00, 0x12, 0x00, 0x08, 0x02,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x21, 0x00, 0x00,
    0x1B, 0x00, 0x04, 0x22, 0x00, 0x00, 0x00, 0x00, 0x0F, 0x00, 0x00, 0x00,
    0x1F, 0x00, 0x00, 0x00,
];

/// 将 `(width, height, depth)` 的 `RGB9E5` 像素打包为未压缩 3D KTX2 字节流
pub fn create_ktx2_3d_rgb9e5(width: u32, height: u32, depth: u32, pixels: &[u32]) -> Vec<u8> {
    assert_eq!(
        pixels.len(),
        (width as usize) * (height as usize) * (depth as usize),
        "RGB9E5 像素数量与 3D 尺寸不匹配"
    );

    let data_bytes: &[u8] = cast_slice(pixels);
    let data_len = data_bytes.len() as u64;

    let header_len = 80u32;
    let level_index_len = 24u32;
    let dfd_offset = header_len + level_index_len; // 104
    let dfd_len = DFD_RGB9E5.len() as u32; // 124
    let pixel_data_offset = (dfd_offset + dfd_len) as u64; // 228

    let mut out = Vec::with_capacity((pixel_data_offset + data_len) as usize);

    // KTX2 Magic
    out.extend_from_slice(&[
        0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
    ]);

    out.extend_from_slice(&123u32.to_le_bytes()); // VK_FORMAT_E5B9G9R9_UFLOAT_PACK32
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&depth.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // layerCount
    out.extend_from_slice(&1u32.to_le_bytes()); // faceCount
    out.extend_from_slice(&1u32.to_le_bytes()); // levelCount
    out.extend_from_slice(&0u32.to_le_bytes()); // supercompressionScheme = None

    out.extend_from_slice(&dfd_offset.to_le_bytes());
    out.extend_from_slice(&dfd_len.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());

    out.extend_from_slice(&pixel_data_offset.to_le_bytes());
    out.extend_from_slice(&data_len.to_le_bytes());
    out.extend_from_slice(&data_len.to_le_bytes());

    out.extend_from_slice(&DFD_RGB9E5);
    out.extend_from_slice(data_bytes);
    out
}

/// 标准 DFD 数据块：VK_FORMAT_BC1_RGB_SRGB_BLOCK (44 bytes, BC1 4x4 8B/block, sRGB)
const DFD_BC1_SRGB: [u8; 44] = [
    0x2C, 0x00, 0x00, 0x00, // totalSize = 44
    0x00, 0x00, 0x00, 0x00, // vendorId=0, descriptorType=0
    0x02, 0x00, 0x28, 0x00, // versionNumber=2, descriptorBlockSize=40
    0x80, 0x01, 0x02, 0x00, // colorModel=BC1A(128), primaries=BT709(1), transfer=sRGB(2), flags=0
    0x03, 0x03, 0x00, 0x00, // texelBlockDimensions = 4x4x1x1 (dim-1)
    0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // bytesPlane[0] = 8
    // Sample 0: color (bitOffset=0, bitLength=63, channelType=0)
    0x00, 0x00, 0x3F, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,
];

/// 标准 DFD 数据块：VK_FORMAT_BC5_UNORM_BLOCK (60 bytes, BC5 4x4 16B/block, Linear RG)
const DFD_BC5_UNORM: [u8; 60] = [
    0x3C, 0x00, 0x00, 0x00, // totalSize = 60
    0x00, 0x00, 0x00, 0x00, // vendorId=0, descriptorType=0
    0x02, 0x00, 0x38, 0x00, // versionNumber=2, descriptorBlockSize=56
    0x84, 0x01, 0x01, 0x00, // colorModel=BC5(132), primaries=BT709(1), transfer=Linear(1), flags=0
    0x03, 0x03, 0x00, 0x00, // texelBlockDimensions = 4x4x1x1 (dim-1)
    0x10, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, // bytesPlane[0] = 16
    // Sample 0: Red (bitOffset=0, bitLength=63, channelType=0)
    0x00, 0x00, 0x3F, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,
    // Sample 1: Green (bitOffset=64, bitLength=63, channelType=1)
    0x40, 0x00, 0x3F, 0x01, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF,
];

#[inline]
fn srgb_u8_to_linear_f32(v: u8) -> f32 {
    let x = v as f32 / 255.0;
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_f32_to_srgb_u8(v: f32) -> u8 {
    let x = v.clamp(0.0, 1.0);
    let s = if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0).round().clamp(0.0, 255.0) as u8
}

fn downsample_rgba_srgb_2x2(src: &[u8], w: u32, h: u32) -> (Vec<u8>, u32, u32) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut dst = vec![0u8; (nw * nh * 4) as usize];
    for ny in 0..nh {
        let sy0 = (ny * 2).min(h - 1);
        let sy1 = (sy0 + 1).min(h - 1);
        for nx in 0..nw {
            let sx0 = (nx * 2).min(w - 1);
            let sx1 = (sx0 + 1).min(w - 1);
            let coords = [(sx0, sy0), (sx1, sy0), (sx0, sy1), (sx1, sy1)];
            let mut lin = [0.0f32; 3];
            let mut a_sum = 0u32;
            for &(sx, sy) in &coords {
                let i = ((sy * w + sx) * 4) as usize;
                lin[0] += srgb_u8_to_linear_f32(src[i]);
                lin[1] += srgb_u8_to_linear_f32(src[i + 1]);
                lin[2] += srgb_u8_to_linear_f32(src[i + 2]);
                a_sum += src[i + 3] as u32;
            }
            let oi = ((ny * nw + nx) * 4) as usize;
            dst[oi] = linear_f32_to_srgb_u8(lin[0] * 0.25);
            dst[oi + 1] = linear_f32_to_srgb_u8(lin[1] * 0.25);
            dst[oi + 2] = linear_f32_to_srgb_u8(lin[2] * 0.25);
            dst[oi + 3] = ((a_sum + 2) / 4) as u8;
        }
    }
    (dst, nw, nh)
}

fn downsample_rgba_normal_2x2(src: &[u8], w: u32, h: u32) -> (Vec<u8>, u32, u32) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut dst = vec![0u8; (nw * nh * 4) as usize];
    for ny in 0..nh {
        let sy0 = (ny * 2).min(h - 1);
        let sy1 = (sy0 + 1).min(h - 1);
        for nx in 0..nw {
            let sx0 = (nx * 2).min(w - 1);
            let sx1 = (sx0 + 1).min(w - 1);
            let coords = [(sx0, sy0), (sx1, sy0), (sx0, sy1), (sx1, sy1)];
            let mut acc = [0.0f32; 3];
            for &(sx, sy) in &coords {
                let i = ((sy * w + sx) * 4) as usize;
                acc[0] += src[i] as f32 * (2.0 / 255.0) - 1.0;
                acc[1] += src[i + 1] as f32 * (2.0 / 255.0) - 1.0;
                acc[2] += src[i + 2] as f32 * (2.0 / 255.0) - 1.0;
            }
            let len = (acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]).sqrt();
            let (nx_f, ny_f, nz_f) = if len > 1e-6 {
                (acc[0] / len, acc[1] / len, acc[2] / len)
            } else {
                (0.0, 0.0, 1.0)
            };
            let oi = ((ny * nw + nx) * 4) as usize;
            dst[oi] = ((nx_f * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            dst[oi + 1] = ((ny_f * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            dst[oi + 2] = ((nz_f * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
            dst[oi + 3] = 255;
        }
    }
    (dst, nw, nh)
}

#[inline]
fn rgb8_to_565(c: [u8; 3]) -> u16 {
    let r5 = (c[0] as u16 * 31 + 127) / 255;
    let g6 = (c[1] as u16 * 63 + 127) / 255;
    let b5 = (c[2] as u16 * 31 + 127) / 255;
    (r5 << 11) | (g6 << 5) | b5
}

#[inline]
fn rgb565_to_888(c: u16) -> [i32; 3] {
    let r5 = ((c >> 11) & 31) as i32;
    let g6 = ((c >> 5) & 63) as i32;
    let b5 = (c & 31) as i32;
    [(r5 << 3) | (r5 >> 2), (g6 << 2) | (g6 >> 4), (b5 << 3) | (b5 >> 2)]
}

fn encode_bc1_block(texels: &[[u8; 3]; 16]) -> [u8; 8] {
    // 选择块内主色差方向两个端点（先求距离块内最远对，避免 RGB AABB 对角偏移色调）
    let mut best_d2 = -1i32;
    let mut end_a = texels[0];
    let mut end_b = texels[0];
    for i in 0..16 {
        for j in (i + 1)..16 {
            let dr = texels[i][0] as i32 - texels[j][0] as i32;
            let dg = texels[i][1] as i32 - texels[j][1] as i32;
            let db = texels[i][2] as i32 - texels[j][2] as i32;
            let d2 = dr * dr + dg * dg + db * db;
            if d2 > best_d2 {
                best_d2 = d2;
                end_a = texels[i];
                end_b = texels[j];
            }
        }
    }
    let mut c0 = rgb8_to_565(end_a);
    let mut c1 = rgb8_to_565(end_b);
    if c0 == c1 {
        let mut out = [0u8; 8];
        out[0..2].copy_from_slice(&c0.to_le_bytes());
        out[2..4].copy_from_slice(&c1.to_le_bytes());
        return out;
    }
    if c0 < c1 {
        std::mem::swap(&mut c0, &mut c1);
    }
    let p0 = rgb565_to_888(c0);
    let p1 = rgb565_to_888(c1);
    let p2 = [(2 * p0[0] + p1[0] + 1) / 3, (2 * p0[1] + p1[1] + 1) / 3, (2 * p0[2] + p1[2] + 1) / 3];
    let p3 = [(p0[0] + 2 * p1[0] + 1) / 3, (p0[1] + 2 * p1[1] + 1) / 3, (p0[2] + 2 * p1[2] + 1) / 3];
    let pal = [p0, p1, p2, p3];

    let mut mask = 0u32;
    for (ti, t) in texels.iter().enumerate() {
        let mut best_idx = 0u32;
        let mut best_err = i32::MAX;
        for (pi, p) in pal.iter().enumerate() {
            let dr = t[0] as i32 - p[0];
            let dg = t[1] as i32 - p[1];
            let db = t[2] as i32 - p[2];
            let err = dr * dr + dg * dg + db * db;
            if err < best_err {
                best_err = err;
                best_idx = pi as u32;
            }
        }
        mask |= best_idx << (ti * 2);
    }

    let mut out = [0u8; 8];
    out[0..2].copy_from_slice(&c0.to_le_bytes());
    out[2..4].copy_from_slice(&c1.to_le_bytes());
    out[4..8].copy_from_slice(&mask.to_le_bytes());
    out
}

fn encode_bc4_block(vals: &[u8; 16]) -> [u8; 8] {
    let mut min_v = 255u8;
    let mut max_v = 0u8;
    for &v in vals {
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    if min_v == max_v {
        return [max_v, min_v, 0, 0, 0, 0, 0, 0];
    }
    let e0 = max_v as i32;
    let e1 = min_v as i32;
    // e0 > e1 -> 8 级插值斜坡：0=e0, 1=e1, 2=(6e0+e1)/7 .. 7=(e0+6e1)/7
    let mut pal = [0i32; 8];
    pal[0] = e0;
    pal[1] = e1;
    for k in 1..=6 {
        pal[k + 1] = ((7 - k as i32) * e0 + (k as i32) * e1 + 3) / 7;
    }
    let mut bits = 0u64;
    for (i, &v) in vals.iter().enumerate() {
        let vi = v as i32;
        let mut best_c = 0u64;
        let mut best_err = i32::MAX;
        for (ci, &p) in pal.iter().enumerate() {
            let err = (vi - p).abs();
            if err < best_err {
                best_err = err;
                best_c = ci as u64;
            }
        }
        bits |= best_c << (i * 3);
    }
    let le = bits.to_le_bytes();
    [max_v, min_v, le[0], le[1], le[2], le[3], le[4], le[5]]
}

fn pack_ktx2_2d_levels(
    vk_format: u32,
    width: u32,
    height: u32,
    dfd: &[u8],
    level_payloads: Vec<Vec<u8>>,
) -> Vec<u8> {
    let level_count = level_payloads.len() as u32;
    let header_len = 80usize;
    let level_index_len = (level_count as usize) * 24;
    let dfd_offset = (header_len + level_index_len) as u32;
    let dfd_len = dfd.len() as u32;
    let after_dfd = dfd_offset as usize + dfd.len();
    // 16 字节对齐，满足 BC1 (8B) 与 BC5 (16B) KTX2 规范偏移要求
    let mut cursor = (after_dfd + 15) & !15usize;

    let mut level_offsets = vec![0u64; level_payloads.len()];
    for lvl in (0..level_payloads.len()).rev() {
        cursor = (cursor + 15) & !15usize;
        level_offsets[lvl] = cursor as u64;
        cursor += level_payloads[lvl].len();
    }

    let mut out = vec![0u8; cursor];
    out[0..12].copy_from_slice(&[
        0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
    ]);
    out[12..16].copy_from_slice(&vk_format.to_le_bytes());
    out[16..20].copy_from_slice(&1u32.to_le_bytes()); // typeSize = 1 for block-compressed
    out[20..24].copy_from_slice(&width.to_le_bytes());
    out[24..28].copy_from_slice(&height.to_le_bytes());
    // pixelDepth=0, layerCount=0 already zeroed
    out[36..40].copy_from_slice(&1u32.to_le_bytes()); // faceCount
    out[40..44].copy_from_slice(&level_count.to_le_bytes());
    // supercompressionScheme=0 already zeroed
    out[48..52].copy_from_slice(&dfd_offset.to_le_bytes());
    out[52..56].copy_from_slice(&dfd_len.to_le_bytes());

    for lvl in 0..level_payloads.len() {
        let idx_off = header_len + lvl * 24;
        let len = level_payloads[lvl].len() as u64;
        out[idx_off..idx_off + 8].copy_from_slice(&level_offsets[lvl].to_le_bytes());
        out[idx_off + 8..idx_off + 16].copy_from_slice(&len.to_le_bytes());
        out[idx_off + 16..idx_off + 24].copy_from_slice(&len.to_le_bytes());
        let data_off = level_offsets[lvl] as usize;
        out[data_off..data_off + level_payloads[lvl].len()].copy_from_slice(&level_payloads[lvl]);
    }
    out[dfd_offset as usize..dfd_offset as usize + dfd.len()].copy_from_slice(dfd);
    out
}

/// 将 RGBA8 sRGB 2D 图像压缩并生成完整 Mip 链的 `BC1_RGB_SRGB_BLOCK` `.ktx2` 字节流（零运行时 CPU 内存与 Mip 卡顿，显存 1/8）。
pub fn create_ktx2_2d_bc1_srgb(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    assert_eq!(
        rgba.len(),
        (width as usize) * (height as usize) * 4,
        "BC1 KTX2 输入 RGBA8 字节数与宽高不匹配"
    );
    let mut mips: Vec<(Vec<u8>, u32, u32)> = Vec::new();
    mips.push((rgba.to_vec(), width, height));
    while mips.last().is_some_and(|(_, w, h)| *w > 1 || *h > 1) {
        let (prev, pw, ph) = mips.last().unwrap();
        mips.push(downsample_rgba_srgb_2x2(prev, *pw, *ph));
    }

    let payloads: Vec<Vec<u8>> = mips
        .iter()
        .map(|(buf, w, h)| {
            let bx = w.div_ceil(4);
            let by = h.div_ceil(4);
            let mut blocks = Vec::with_capacity((bx * by * 8) as usize);
            for block_y in 0..by {
                for block_x in 0..bx {
                    let mut texels = [[0u8; 3]; 16];
                    for ly in 0..4u32 {
                        let sy = (block_y * 4 + ly).min(h - 1);
                        for lx in 0..4u32 {
                            let sx = (block_x * 4 + lx).min(w - 1);
                            let pi = ((sy * w + sx) * 4) as usize;
                            texels[(ly * 4 + lx) as usize] = [buf[pi], buf[pi + 1], buf[pi + 2]];
                        }
                    }
                    blocks.extend_from_slice(&encode_bc1_block(&texels));
                }
            }
            blocks
        })
        .collect();

    pack_ktx2_2d_levels(132, width, height, &DFD_BC1_SRGB, payloads)
}

/// 将 RGBA8 切线空间法线贴图压缩并生成完整 Mip 链的 `BC5_UNORM_BLOCK` `.ktx2` 字节流（Bevy 自动识别为双通道法线）。
pub fn create_ktx2_2d_bc5_unorm(width: u32, height: u32, rgba: &[u8]) -> Vec<u8> {
    assert_eq!(
        rgba.len(),
        (width as usize) * (height as usize) * 4,
        "BC5 KTX2 输入 RGBA8 字节数与宽高不匹配"
    );
    let mut mips: Vec<(Vec<u8>, u32, u32)> = Vec::new();
    mips.push((rgba.to_vec(), width, height));
    while mips.last().is_some_and(|(_, w, h)| *w > 1 || *h > 1) {
        let (prev, pw, ph) = mips.last().unwrap();
        mips.push(downsample_rgba_normal_2x2(prev, *pw, *ph));
    }

    let payloads: Vec<Vec<u8>> = mips
        .iter()
        .map(|(buf, w, h)| {
            let bx = w.div_ceil(4);
            let by = h.div_ceil(4);
            let mut blocks = Vec::with_capacity((bx * by * 16) as usize);
            for block_y in 0..by {
                for block_x in 0..bx {
                    let mut ch_x = [128u8; 16];
                    let mut ch_y = [128u8; 16];
                    for ly in 0..4u32 {
                        let sy = (block_y * 4 + ly).min(h - 1);
                        for lx in 0..4u32 {
                            let sx = (block_x * 4 + lx).min(w - 1);
                            let pi = ((sy * w + sx) * 4) as usize;
                            let idx = (ly * 4 + lx) as usize;
                            ch_x[idx] = buf[pi];
                            ch_y[idx] = buf[pi + 1];
                        }
                    }
                    blocks.extend_from_slice(&encode_bc4_block(&ch_x));
                    blocks.extend_from_slice(&encode_bc4_block(&ch_y));
                }
            }
            blocks
        })
        .collect();

    pack_ktx2_2d_levels(141, width, height, &DFD_BC5_UNORM, payloads)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb9e5_roundtrip_and_ktx2_parse() {
        let colors = [
            [0.0, 0.0, 0.0],
            [1.0, 0.5, 0.25],
            [120.0, 340.0, 45.0],
            [2500.0, 1800.0, 900.0],
        ];
        for c in colors {
            let p = pack_rgb9e5(c[0], c[1], c[2]);
            let u = unpack_rgb9e5(p);
            for i in 0..3 {
                assert!(
                    (c[i] - u[i]).abs() <= c[i] * 0.02 + 1e-4,
                    "c={c:?} u={u:?}"
                );
            }
        }

        // 2x2x2 Ambient Cube -> texture (2, 4, 6)
        let pixels = vec![pack_rgb9e5(1.0, 2.0, 3.0); 2 * 4 * 6];
        let bytes = create_ktx2_3d_rgb9e5(2, 4, 6, &pixels);
        let reader = ktx2::Reader::new(&bytes).unwrap();
        let h = reader.header();
        assert_eq!(h.format, Some(ktx2::Format::E5B9G9R9_UFLOAT_PACK32));
        assert_eq!((h.pixel_width, h.pixel_height, h.pixel_depth), (2, 4, 6));
        assert_eq!(reader.levels().len(), 1);
    }

    #[test]
    fn bc1_and_bc5_ktx2_roundtrip_via_bevy_image() {
        let mut albedo = vec![0u8; 16 * 16 * 4];
        let mut normal = vec![0u8; 16 * 16 * 4];
        for y in 0..16u32 {
            for x in 0..16u32 {
                let i = ((y * 16 + x) * 4) as usize;
                albedo[i] = (x * 16).min(255) as u8;
                albedo[i + 1] = (y * 16).min(255) as u8;
                albedo[i + 2] = 96;
                albedo[i + 3] = 255;

                normal[i] = (96 + x * 4).min(255) as u8;
                normal[i + 1] = (96 + y * 4).min(255) as u8;
                normal[i + 2] = 240;
                normal[i + 3] = 255;
            }
        }

        let bc1_bytes = create_ktx2_2d_bc1_srgb(16, 16, &albedo);
        let bc1_reader = ktx2::Reader::new(&bc1_bytes).expect("valid BC1 KTX2");
        assert_eq!(bc1_reader.header().format, Some(ktx2::Format::BC1_RGB_SRGB_BLOCK));
        assert_eq!(bc1_reader.levels().len(), 5);
        let img_bc1 = bevy_image::ktx2_buffer_to_image(
            &bc1_bytes,
            bevy_image::CompressedImageFormats::BC,
            true,
        )
        .expect("bevy_image should parse BC1 KTX2");
        assert_eq!((img_bc1.width(), img_bc1.height()), (16, 16));
        assert_eq!(img_bc1.texture_descriptor.mip_level_count, 5);
        assert_eq!(
            format!("{:?}", img_bc1.texture_descriptor.format),
            "Bc1RgbaUnormSrgb"
        );

        let bc5_bytes = create_ktx2_2d_bc5_unorm(16, 16, &normal);
        let bc5_reader = ktx2::Reader::new(&bc5_bytes).expect("valid BC5 KTX2");
        assert_eq!(bc5_reader.header().format, Some(ktx2::Format::BC5_UNORM_BLOCK));
        assert_eq!(bc5_reader.levels().len(), 5);
        let img_bc5 = bevy_image::ktx2_buffer_to_image(
            &bc5_bytes,
            bevy_image::CompressedImageFormats::BC,
            false,
        )
        .expect("bevy_image should parse BC5 KTX2");
        assert_eq!((img_bc5.width(), img_bc5.height()), (16, 16));
        assert_eq!(img_bc5.texture_descriptor.mip_level_count, 5);
        assert_eq!(
            format!("{:?}", img_bc5.texture_descriptor.format),
            "Bc5RgUnorm"
        );
    }
}
