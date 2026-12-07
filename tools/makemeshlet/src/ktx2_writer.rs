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
}
