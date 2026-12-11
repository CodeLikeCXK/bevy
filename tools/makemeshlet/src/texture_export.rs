//! 语义感知 PBR 贴图导出与 ORM 通道打包模块
//!
//! 解决直接盲目缩放导出 PNG 带来的画质与通道错位问题：
//! 1. **Albedo / Emissive (sRGB)**：先解码至线性空间做面积加权滤波降采样，再回写 sRGB，避免色彩发暗与色偏；
//! 2. **Normal Map**：支持 2 通道 (`R8G8`/`R16G16`) 自动重构 Z 分量；降采样时在 `[-1, 1]` 向量空间滤波后逐像素重归一化，保持法线单位长度与微表面锐度；
//! 3. **ORM (Occlusion + Roughness + Metallic)**：
//!    - 自动遵循 glTF 标准布局（`R = Occlusion`, `G = Roughness`, `B = Metallic`）；
//!    - 兼容已合并 ORM 贴图、分离的 AO + MR 贴图（自动重采样合并为单张 ORM，使运行时仅加载 1 张贴图）、以及 2 通道 `R8G8`/`R16G16` 粗糙度/金属度贴图（映射至 G/B 避免金属度清零）。

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;

use gltf::image::Format;
use ktx2::{Header, Index, LevelIndex, SupercompressionScheme};

use crate::gltf_stream::{ImageSourceRef, StreamingGltf};

enum ImageProvider<'a> {
    Preloaded(&'a [gltf::image::Data]),
    Streaming {
        gltf: &'a StreamingGltf,
        decoded_cache: RefCell<HashMap<usize, Option<gltf::image::Data>>>,
    },
}

/// 贴图导出器：按语义角色去重缓存，避免同源贴图重复编码落盘；
/// 支持外部 `.ktx2` / `.dds` 零重压缩直通与 KTX2 高分辨率 Mip 裁顶。
pub struct SemanticTextureExporter<'a> {
    provider: ImageProvider<'a>,
    out_dir: &'a Path,
    stem: &'a str,
    max_texture_size: u32,
    max_normal_size: u32,
    max_orm_size: u32,
    pack_orm: bool,
    enabled: bool,
    resume: bool,
    dir_created: bool,
    srgb_cache: HashMap<usize, Option<String>>,
    normal_cache: HashMap<usize, Option<String>>,
    orm_cache: HashMap<(Option<usize>, Option<usize>), (Option<String>, Option<String>)>,
    pub exported_count: usize,
    pub resized_count: usize,
    pub orm_packed_count: usize,
    pub passthrough_count: usize,
    pub mip_stripped_count: usize,
}

impl<'a> SemanticTextureExporter<'a> {
    pub fn new(
        images: &'a [gltf::image::Data],
        out_dir: &'a Path,
        stem: &'a str,
        max_texture_size: u32,
        pack_orm: bool,
        enabled: bool,
    ) -> Self {
        Self {
            provider: ImageProvider::Preloaded(images),
            out_dir,
            stem,
            max_texture_size,
            max_normal_size: max_texture_size,
            max_orm_size: max_texture_size,
            pack_orm,
            enabled,
            resume: false,
            dir_created: false,
            srgb_cache: HashMap::new(),
            normal_cache: HashMap::new(),
            orm_cache: HashMap::new(),
            exported_count: 0,
            resized_count: 0,
            orm_packed_count: 0,
            passthrough_count: 0,
            mip_stripped_count: 0,
        }
    }

    pub fn with_streaming(
        gltf: &'a StreamingGltf,
        out_dir: &'a Path,
        stem: &'a str,
        max_texture_size: u32,
        pack_orm: bool,
        enabled: bool,
        resume: bool,
    ) -> Self {
        Self {
            provider: ImageProvider::Streaming {
                gltf,
                decoded_cache: RefCell::new(HashMap::new()),
            },
            out_dir,
            stem,
            max_texture_size,
            max_normal_size: max_texture_size,
            max_orm_size: max_texture_size,
            pack_orm,
            enabled,
            resume,
            dir_created: false,
            srgb_cache: HashMap::new(),
            normal_cache: HashMap::new(),
            orm_cache: HashMap::new(),
            exported_count: 0,
            resized_count: 0,
            orm_packed_count: 0,
            passthrough_count: 0,
            mip_stripped_count: 0,
        }
    }

    /// 独立配置法线与 ORM 通道的最大贴图边长（像素，0 表示不限制）。
    pub fn with_role_limits(mut self, max_normal_size: u32, max_orm_size: u32) -> Self {
        self.max_normal_size = max_normal_size;
        self.max_orm_size = max_orm_size;
        self
    }

    fn classify(&self, idx: usize) -> Option<ImageSourceRef> {
        match &self.provider {
            ImageProvider::Preloaded(images) => {
                (idx < images.len()).then_some(ImageSourceRef::Legacy { image_index: idx })
            }
            ImageProvider::Streaming { gltf, .. } => gltf.classify_image(idx),
        }
    }

    fn with_legacy_image<R>(
        &self,
        idx: usize,
        f: impl FnOnce(&gltf::image::Data) -> R,
    ) -> Option<R> {
        match &self.provider {
            ImageProvider::Preloaded(images) => images.get(idx).map(f),
            ImageProvider::Streaming {
                gltf,
                decoded_cache,
            } => {
                let mut cache = decoded_cache.borrow_mut();
                if !cache.contains_key(&idx) {
                    let loaded = match gltf.decode_legacy_image(idx) {
                        Ok(d) => Some(d),
                        Err(e) => {
                            eprintln!("  [警告] 解码贴图 #{idx} 失败: {e}");
                            None
                        }
                    };
                    cache.insert(idx, loaded);
                }
                cache.get(&idx).and_then(|opt| opt.as_ref()).map(f)
            }
        }
    }

    fn with_two_legacy_images<R>(
        &self,
        a: usize,
        b: usize,
        f: impl FnOnce(&gltf::image::Data, &gltf::image::Data) -> R,
    ) -> Option<R> {
        match &self.provider {
            ImageProvider::Preloaded(images) => Some(f(images.get(a)?, images.get(b)?)),
            ImageProvider::Streaming {
                gltf,
                decoded_cache,
            } => {
                let mut cache = decoded_cache.borrow_mut();
                for idx in [a, b] {
                    if !cache.contains_key(&idx) {
                        let loaded = gltf.decode_legacy_image(idx).ok();
                        cache.insert(idx, loaded);
                    }
                }
                let img_a = cache.get(&a)?.as_ref()?;
                let img_b = cache.get(&b)?.as_ref()?;
                Some(f(img_a, img_b))
            }
        }
    }

    fn export_compressed_passthrough(
        &mut self,
        src_path: &Path,
        ext: &str,
        role_tag: &str,
        idx: usize,
        max_size: u32,
    ) -> Option<String> {
        if let Err(err) = self.ensure_textures_dir() {
            eprintln!("  [警告] 创建 textures 目录失败: {err}");
            return None;
        }
        let rel_path = format!("textures/{}_{}_{}.{}", self.stem, role_tag, idx, ext);
        let abs_path = self.out_dir.join(&rel_path);
        if self.resume
            && let Ok(meta) = std::fs::metadata(&abs_path)
            && meta.len() > 0
        {
            return Some(rel_path);
        }

        if ext.eq_ignore_ascii_case("ktx2") {
            match export_compressed_ktx2(src_path, &abs_path, max_size, self.resume) {
                Ok(stripped) => {
                    self.exported_count += 1;
                    self.passthrough_count += 1;
                    if stripped {
                        self.resized_count += 1;
                        self.mip_stripped_count += 1;
                    }
                    Some(rel_path)
                }
                Err(err) => {
                    eprintln!(
                        "  [警告] KTX2 贴图 {} 裁顶直通失败，已跳过: {err}",
                        src_path.display()
                    );
                    None
                }
            }
        } else {
            match std::fs::copy(src_path, &abs_path) {
                Ok(_) => {
                    self.exported_count += 1;
                    self.passthrough_count += 1;
                    Some(rel_path)
                }
                Err(err) => {
                    eprintln!(
                        "  [警告] DDS 贴图 {} 直通拷贝失败，已跳过: {err}",
                        src_path.display()
                    );
                    None
                }
            }
        }
    }

    fn ensure_textures_dir(&mut self) -> Result<(), std::io::Error> {
        if !self.dir_created {
            std::fs::create_dir_all(self.out_dir.join("textures"))?;
            self.dir_created = true;
        }
        Ok(())
    }

    /// 导出 sRGB 颜色贴图（BaseColor / Emissive），降采样时自动在 Linear 空间滤波；
    /// 若源为 `.ktx2`/`.dds` 则零重压缩 Mip 裁顶直通。
    pub fn export_srgb(&mut self, img_idx: Option<usize>) -> Option<String> {
        if !self.enabled {
            return None;
        }
        let idx = img_idx?;
        if let Some(cached) = self.srgb_cache.get(&idx) {
            return cached.clone();
        }
        let Some(src_ref) = self.classify(idx) else {
            self.srgb_cache.insert(idx, None);
            return None;
        };

        let result = match src_ref {
            ImageSourceRef::ExternalCompressed { abs_path, ext } => {
                self.export_compressed_passthrough(&abs_path, &ext, "tex", idx, self.max_texture_size)
            }
            ImageSourceRef::Legacy { image_index } => {
                if let Err(err) = self.ensure_textures_dir() {
                    eprintln!("  [警告] 创建 textures 目录失败: {err}");
                    return None;
                }
                let rel_path = format!("textures/{}_tex_{}.png", self.stem, idx);
                let abs_path = self.out_dir.join(&rel_path);
                if self.resume
                    && let Ok(meta) = std::fs::metadata(&abs_path)
                    && meta.len() > 0
                {
                    Some(rel_path)
                } else {
                    let max_sz = self.max_texture_size;
                    let res = self.with_legacy_image(image_index, |img_data| {
                        save_srgb_color_png(img_data, &abs_path, max_sz)
                    });
                    match res {
                        Some(Ok(was_resized)) => {
                            self.exported_count += 1;
                            if was_resized {
                                self.resized_count += 1;
                            }
                            Some(rel_path)
                        }
                        Some(Err(err)) => {
                            eprintln!("  [警告] sRGB 贴图 #{idx} 导出失败，已跳过: {err}");
                            None
                        }
                        None => None,
                    }
                }
            }
        };
        self.srgb_cache.insert(idx, result.clone());
        result
    }

    /// 导出切线空间法线贴图（支持 2 通道 Z 重构 + 降采样后逐像素重归一化，或外部 KTX2/DDS 直通）。
    pub fn export_normal(&mut self, img_idx: Option<usize>) -> Option<String> {
        if !self.enabled {
            return None;
        }
        let idx = img_idx?;
        if let Some(cached) = self.normal_cache.get(&idx) {
            return cached.clone();
        }
        let Some(src_ref) = self.classify(idx) else {
            self.normal_cache.insert(idx, None);
            return None;
        };

        let result = match src_ref {
            ImageSourceRef::ExternalCompressed { abs_path, ext } => {
                self.export_compressed_passthrough(&abs_path, &ext, "normal", idx, self.max_normal_size)
            }
            ImageSourceRef::Legacy { image_index } => {
                if let Err(err) = self.ensure_textures_dir() {
                    eprintln!("  [警告] 创建 textures 目录失败: {err}");
                    return None;
                }
                let rel_path = format!("textures/{}_normal_{}.png", self.stem, idx);
                let abs_path = self.out_dir.join(&rel_path);
                if self.resume
                    && let Ok(meta) = std::fs::metadata(&abs_path)
                    && meta.len() > 0
                {
                    Some(rel_path)
                } else {
                    let max_sz = self.max_normal_size;
                    let res = self.with_legacy_image(image_index, |img_data| {
                        save_normal_png(img_data, &abs_path, max_sz)
                    });
                    match res {
                        Some(Ok(was_resized)) => {
                            self.exported_count += 1;
                            if was_resized {
                                self.resized_count += 1;
                            }
                            Some(rel_path)
                        }
                        Some(Err(err)) => {
                            eprintln!("  [警告] 法线贴图 #{idx} 导出失败，已跳过: {err}");
                            None
                        }
                        None => None,
                    }
                }
            }
        };
        self.normal_cache.insert(idx, result.clone());
        result
    }

    /// 导出 Occlusion 与 MetallicRoughness 贴图：
    /// - 外部 `.ktx2`/`.dds` 贴图（如 Zorah BC5 RG-MR）直接零重压缩 Mip 裁顶直通；
    /// - 传统图像走原高质量 ORM 打包/归一化 PNG 导出。
    pub fn export_orm_pair(
        &mut self,
        occ_idx: Option<usize>,
        mr_idx: Option<usize>,
    ) -> (Option<String>, Option<String>) {
        if !self.enabled || (occ_idx.is_none() && mr_idx.is_none()) {
            return (None, None);
        }

        let cache_key = (occ_idx, mr_idx);
        if let Some(cached) = self.orm_cache.get(&cache_key) {
            return cached.clone();
        }

        let occ_src = occ_idx.and_then(|i| self.classify(i));
        let mr_src = mr_idx.and_then(|i| self.classify(i));
        let has_compressed = matches!(occ_src, Some(ImageSourceRef::ExternalCompressed { .. }))
            || matches!(mr_src, Some(ImageSourceRef::ExternalCompressed { .. }));

        if has_compressed {
            if let (Some(o), Some(m)) = (occ_idx, mr_idx)
                && o == m
                && let Some(ImageSourceRef::ExternalCompressed { abs_path, ext }) = occ_src
            {
                let path = self.export_compressed_passthrough(&abs_path, &ext, "orm", o, self.max_orm_size);
                let result = (path.clone(), path);
                self.orm_cache.insert(cache_key, result.clone());
                return result;
            }
            let occ_path = match (occ_idx, occ_src) {
                (Some(o), Some(ImageSourceRef::ExternalCompressed { abs_path, ext })) => {
                    self.export_compressed_passthrough(&abs_path, &ext, "ao", o, self.max_orm_size)
                }
                (Some(o), Some(ImageSourceRef::Legacy { image_index })) => {
                    self.export_legacy_occlusion_only(o, image_index)
                }
                _ => None,
            };
            let mr_path = match (mr_idx, mr_src) {
                (Some(m), Some(ImageSourceRef::ExternalCompressed { abs_path, ext })) => {
                    self.export_compressed_passthrough(&abs_path, &ext, "mr", m, self.max_orm_size)
                }
                (Some(m), Some(ImageSourceRef::Legacy { image_index })) => {
                    self.export_legacy_mr_only(m, image_index)
                }
                _ => None,
            };
            let result = (occ_path, mr_path);
            self.orm_cache.insert(cache_key, result.clone());
            return result;
        }

        if let Err(err) = self.ensure_textures_dir() {
            eprintln!("  [警告] 创建 textures 目录失败: {err}");
            return (None, None);
        }

        let max_sz = self.max_orm_size;
        let result = match (occ_idx, mr_idx) {
            // 1. glTF 中本就是同一张 ORM 贴图
            (Some(o), Some(m)) if o == m => {
                let rel_path = format!("textures/{}_orm_{}.png", self.stem, o);
                let abs_path = self.out_dir.join(&rel_path);
                if self.resume && abs_path.metadata().is_ok_and(|mt| mt.len() > 0) {
                    (Some(rel_path.clone()), Some(rel_path))
                } else {
                    match self.with_legacy_image(o, |img| {
                        save_orm_png(Some(img), Some(img), &abs_path, max_sz)
                    }) {
                        Some(Ok(was_resized)) => {
                            self.exported_count += 1;
                            if was_resized {
                                self.resized_count += 1;
                            }
                            (Some(rel_path.clone()), Some(rel_path))
                        }
                        Some(Err(err)) => {
                            eprintln!("  [警告] ORM 贴图 #{o} 导出失败，已跳过: {err}");
                            (None, None)
                        }
                        None => (None, None),
                    }
                }
            }
            // 2. 分离的 Occlusion 与 MetallicRoughness：启用 pack_orm 时离线合成为单张 ORM
            (Some(o), Some(m)) if self.pack_orm => {
                let rel_path = format!("textures/{}_orm_o{}_mr{}.png", self.stem, o, m);
                let abs_path = self.out_dir.join(&rel_path);
                if self.resume && abs_path.metadata().is_ok_and(|mt| mt.len() > 0) {
                    (Some(rel_path.clone()), Some(rel_path))
                } else {
                    match self.with_two_legacy_images(o, m, |occ_img, mr_img| {
                        save_orm_png(Some(occ_img), Some(mr_img), &abs_path, max_sz)
                    }) {
                        Some(Ok(was_resized)) => {
                            self.exported_count += 1;
                            self.orm_packed_count += 1;
                            if was_resized {
                                self.resized_count += 1;
                            }
                            (Some(rel_path.clone()), Some(rel_path))
                        }
                        Some(Err(err)) => {
                            eprintln!("  [警告] ORM 打包 (AO #{o} + MR #{m}) 失败，已跳过: {err}");
                            (None, None)
                        }
                        None => (None, None),
                    }
                }
            }
            // 3. 分离导出（--no-pack-orm）或仅存在单侧贴图
            (occ_opt, mr_opt) => {
                let occ_path = occ_opt.and_then(|o| self.export_legacy_occlusion_only(o, o));
                let mr_path = mr_opt.and_then(|m| self.export_legacy_mr_only(m, m));
                (occ_path, mr_path)
            }
        };

        self.orm_cache.insert(cache_key, result.clone());
        result
    }

    fn export_legacy_occlusion_only(&mut self, o: usize, image_index: usize) -> Option<String> {
        self.ensure_textures_dir().ok()?;
        let rel = format!("textures/{}_ao_{}.png", self.stem, o);
        let abs = self.out_dir.join(&rel);
        if self.resume && abs.metadata().is_ok_and(|m| m.len() > 0) {
            return Some(rel);
        }
        let max_sz = self.max_orm_size;
        match self.with_legacy_image(image_index, |img| save_occlusion_png(img, &abs, max_sz)) {
            Some(Ok(was_resized)) => {
                self.exported_count += 1;
                if was_resized {
                    self.resized_count += 1;
                }
                Some(rel)
            }
            Some(Err(err)) => {
                eprintln!("  [警告] Occlusion 贴图 #{o} 导出失败，已跳过: {err}");
                None
            }
            None => None,
        }
    }

    fn export_legacy_mr_only(&mut self, m: usize, image_index: usize) -> Option<String> {
        self.ensure_textures_dir().ok()?;
        let rel = format!("textures/{}_mr_{}.png", self.stem, m);
        let abs = self.out_dir.join(&rel);
        if self.resume && abs.metadata().is_ok_and(|mt| mt.len() > 0) {
            return Some(rel);
        }
        let max_sz = self.max_orm_size;
        match self.with_legacy_image(image_index, |img| {
            save_orm_png(None, Some(img), &abs, max_sz)
        }) {
            Some(Ok(was_resized)) => {
                self.exported_count += 1;
                if was_resized {
                    self.resized_count += 1;
                }
                Some(rel)
            }
            Some(Err(err)) => {
                eprintln!("  [警告] MetallicRoughness 贴图 #{m} 导出失败，已跳过: {err}");
                None
            }
            None => None,
        }
    }
}

/// 根据 KTX2 `VkFormat` 返回块压缩像素块尺寸 `(bw, bh)`；非块压缩格式返回 `(1, 1)`。
/// wgpu / DX12 / Vulkan 要求块压缩纹理的 base mip（`mip 0`）宽高必须为块尺寸整数倍。
fn ktx2_block_dimensions(format: Option<ktx2::Format>) -> (u32, u32) {
    match format.map(|f| f.value()) {
        Some(131..=146) => (4, 4), // BC1..=BC7
        Some(147..=156) => (4, 4), // ETC2 / EAC
        Some(157 | 158) => (4, 4), // ASTC 4x4
        Some(159 | 160) => (5, 4),
        Some(161 | 162) => (5, 5),
        Some(163 | 164) => (6, 5),
        Some(165 | 166) => (6, 6),
        Some(167 | 168) => (8, 5),
        Some(169 | 170) => (8, 6),
        Some(171 | 172) => (8, 8),
        Some(173 | 174) => (10, 5),
        Some(175 | 176) => (10, 6),
        Some(177 | 178) => (10, 8),
        Some(179 | 180) => (10, 10),
        Some(181 | 182) => (12, 10),
        Some(183 | 184) => (12, 12),
        _ => (1, 1),
    }
}

/// 零重压缩 KTX2 Mip 裁顶直通：
/// - 若 `max_size == 0`、分辨率已达标或使用全局字典的 BasisLZ 超压缩，直接拷贝原文件；
/// - 若候选 `base_mip` 对块压缩格式不满足 `bw × bh` 块对齐，自动回退到最近的合法对齐层级；
/// - 否则丢弃高于 `base_mip` 的顶层 Mip，仅保留 `levels[base_mip..]` 的原始压缩字节块与原始 DFD/KVD/SGD，重写 KTX2 头与 Level Index。
pub fn strip_ktx2_high_mips_bytes(bytes: &[u8], max_size: u32) -> Result<(Vec<u8>, bool), String> {
    if max_size == 0 {
        return Ok((bytes.to_vec(), false));
    }
    let reader = ktx2::Reader::new(bytes).map_err(|e| format!("解析 KTX2 失败: {e:?}"))?;
    let hdr = reader.header();
    let levels: Vec<_> = reader.levels().collect();
    if levels.is_empty() || hdr.supercompression_scheme == Some(SupercompressionScheme::BasisLZ) {
        return Ok((bytes.to_vec(), false));
    }

    let orig_w = hdr.pixel_width.max(1);
    let orig_h = hdr.pixel_height.max(1);
    let mut base_mip = 0usize;
    while base_mip + 1 < levels.len() {
        let mw = (orig_w >> base_mip).max(1);
        let mh = (orig_h >> base_mip).max(1);
        if mw <= max_size && mh <= max_size {
            break;
        }
        base_mip += 1;
    }

    let (bw, bh) = ktx2_block_dimensions(hdr.format);
    if bw > 1 || bh > 1 {
        while base_mip > 0 {
            let mw = (orig_w >> base_mip).max(1);
            let mh = if hdr.pixel_height > 0 {
                (orig_h >> base_mip).max(1)
            } else {
                0
            };
            let w_ok = mw % bw == 0;
            let h_ok = mh == 0 || mh % bh == 0;
            if w_ok && h_ok {
                break;
            }
            base_mip -= 1;
        }
    }

    if base_mip == 0 {
        return Ok((bytes.to_vec(), false));
    }

    let new_w = (hdr.pixel_width >> base_mip).max(1);
    let new_h = if hdr.pixel_height > 0 {
        (hdr.pixel_height >> base_mip).max(1)
    } else {
        0
    };
    let new_d = if hdr.pixel_depth > 0 {
        (hdr.pixel_depth >> base_mip).max(1)
    } else {
        0
    };
    let kept = &levels[base_mip..];
    let new_level_count = kept.len() as u32;

    let dfd_start = hdr.index.dfd_byte_offset as usize;
    let dfd_end = dfd_start + hdr.index.dfd_byte_length as usize;
    let dfd_bytes = &bytes[dfd_start..dfd_end];

    let kvd_start = hdr.index.kvd_byte_offset as usize;
    let kvd_end = kvd_start + hdr.index.kvd_byte_length as usize;
    let kvd_bytes = if hdr.index.kvd_byte_length > 0 {
        &bytes[kvd_start..kvd_end]
    } else {
        &[]
    };

    let sgd_start = hdr.index.sgd_byte_offset as usize;
    let sgd_end = sgd_start + hdr.index.sgd_byte_length as usize;
    let sgd_bytes = if hdr.index.sgd_byte_length > 0 {
        &bytes[sgd_start..sgd_end]
    } else {
        &[]
    };

    let level_index_offset = Header::LENGTH;
    let dfd_byte_offset = (level_index_offset + kept.len() * LevelIndex::LENGTH) as u32;
    let mut cursor = dfd_byte_offset as usize + dfd_bytes.len();

    let kvd_byte_offset = if kvd_bytes.is_empty() {
        0
    } else {
        cursor = (cursor + 3) & !3;
        let off = cursor as u32;
        cursor += kvd_bytes.len();
        off
    };

    let sgd_byte_offset = if sgd_bytes.is_empty() {
        0
    } else {
        cursor = (cursor + 7) & !7;
        let off = cursor as u64;
        cursor += sgd_bytes.len();
        off
    };

    // KTX2 规范推荐从最小 mip 到最大 mip 顺序存放，且保持 16 字节对齐
    let mut level_indices = vec![
        LevelIndex {
            byte_offset: 0,
            byte_length: 0,
            uncompressed_byte_length: 0,
        };
        kept.len()
    ];
    let mut level_offsets_order = Vec::with_capacity(kept.len());
    for idx in (0..kept.len()).rev() {
        cursor = (cursor + 15) & !15;
        let off = cursor as u64;
        let len = kept[idx].data.len() as u64;
        level_indices[idx] = LevelIndex {
            byte_offset: off,
            byte_length: len,
            uncompressed_byte_length: kept[idx].uncompressed_byte_length,
        };
        level_offsets_order.push((idx, off as usize));
        cursor += kept[idx].data.len();
    }

    let new_header = Header {
        format: hdr.format,
        type_size: hdr.type_size,
        pixel_width: new_w,
        pixel_height: new_h,
        pixel_depth: new_d,
        layer_count: hdr.layer_count,
        face_count: hdr.face_count,
        level_count: new_level_count,
        supercompression_scheme: hdr.supercompression_scheme,
        index: Index {
            dfd_byte_offset,
            dfd_byte_length: dfd_bytes.len() as u32,
            kvd_byte_offset,
            kvd_byte_length: kvd_bytes.len() as u32,
            sgd_byte_offset,
            sgd_byte_length: sgd_bytes.len() as u64,
        },
    };

    let mut out = vec![0u8; cursor];
    out[0..Header::LENGTH].copy_from_slice(&new_header.as_bytes());
    for (i, li) in level_indices.iter().enumerate() {
        let start = level_index_offset + i * LevelIndex::LENGTH;
        out[start..start + LevelIndex::LENGTH].copy_from_slice(&li.as_bytes());
    }
    out[dfd_byte_offset as usize..dfd_byte_offset as usize + dfd_bytes.len()]
        .copy_from_slice(dfd_bytes);
    if !kvd_bytes.is_empty() {
        out[kvd_byte_offset as usize..kvd_byte_offset as usize + kvd_bytes.len()]
            .copy_from_slice(kvd_bytes);
    }
    if !sgd_bytes.is_empty() {
        out[sgd_byte_offset as usize..sgd_byte_offset as usize + sgd_bytes.len()]
            .copy_from_slice(sgd_bytes);
    }
    for (idx, off) in level_offsets_order {
        let payload = kept[idx].data;
        out[off..off + payload.len()].copy_from_slice(payload);
    }

    Ok((out, true))
}

pub fn export_compressed_ktx2(
    src_path: &Path,
    dst_path: &Path,
    max_texture_size: u32,
    resume: bool,
) -> Result<bool, String> {
    if resume && dst_path.metadata().is_ok_and(|m| m.len() > 0) {
        return Ok(false);
    }
    if max_texture_size == 0 {
        std::fs::copy(src_path, dst_path).map_err(|e| format!("拷贝 KTX2 失败: {e}"))?;
        return Ok(false);
    }
    let src_bytes =
        std::fs::read(src_path).map_err(|e| format!("读取 {} 失败: {e}", src_path.display()))?;
    let (out_bytes, stripped) = strip_ktx2_high_mips_bytes(&src_bytes, max_texture_size)?;
    if !stripped {
        std::fs::copy(src_path, dst_path).map_err(|e| format!("拷贝 KTX2 失败: {e}"))?;
        return Ok(false);
    }
    std::fs::write(dst_path, &out_bytes)
        .map_err(|e| format!("写入 {} 失败: {e}", dst_path.display()))?;
    Ok(true)
}

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(c: f32) -> f32 {
    let c = c.clamp(0.0, 1.0);
    if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn f32_to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// 计算保持宽高比且不超过 `max_size` 的目标尺寸。
fn compute_target_dims(w: u32, h: u32, max_size: u32) -> (u32, u32, bool) {
    if max_size == 0 || (w <= max_size && h <= max_size) {
        return (w.max(1), h.max(1), false);
    }
    if w >= h {
        let new_h = ((h as u64 * max_size as u64 + (w as u64) / 2) / w.max(1) as u64).max(1) as u32;
        (max_size, new_h, true)
    } else {
        let new_w = ((w as u64 * max_size as u64 + (h as u64) / 2) / h.max(1) as u64).max(1) as u32;
        (new_w, max_size, true)
    }
}

/// 将 glTF 像素数据解包为标准化 `[0, 1]` 浮点通道（RGBA 四通道，缺失通道按默认填充），
/// 返回 `(pixels_rgba, source_channels, is_hdr_float)`。
fn decode_gltf_rgba_f32(
    data: &gltf::image::Data,
) -> Result<(Vec<[f32; 4]>, usize, bool), Box<dyn std::error::Error>> {
    let pixel_count = (data.width as usize) * (data.height as usize);
    let mut out = Vec::with_capacity(pixel_count);

    match data.format {
        Format::R8 => {
            if data.pixels.len() < pixel_count {
                return Err("R8 像素缓冲长度不足".into());
            }
            for &r in &data.pixels[..pixel_count] {
                let v = r as f32 / 255.0;
                out.push([v, v, v, 1.0]);
            }
            Ok((out, 1, false))
        }
        Format::R8G8 => {
            if data.pixels.len() < pixel_count * 2 {
                return Err("R8G8 像素缓冲长度不足".into());
            }
            for p in data.pixels[..pixel_count * 2].chunks_exact(2) {
                out.push([p[0] as f32 / 255.0, p[1] as f32 / 255.0, 0.0, 1.0]);
            }
            Ok((out, 2, false))
        }
        Format::R8G8B8 => {
            if data.pixels.len() < pixel_count * 3 {
                return Err("R8G8B8 像素缓冲长度不足".into());
            }
            for p in data.pixels[..pixel_count * 3].chunks_exact(3) {
                out.push([
                    p[0] as f32 / 255.0,
                    p[1] as f32 / 255.0,
                    p[2] as f32 / 255.0,
                    1.0,
                ]);
            }
            Ok((out, 3, false))
        }
        Format::R8G8B8A8 => {
            if data.pixels.len() < pixel_count * 4 {
                return Err("R8G8B8A8 像素缓冲长度不足".into());
            }
            for p in data.pixels[..pixel_count * 4].chunks_exact(4) {
                out.push([
                    p[0] as f32 / 255.0,
                    p[1] as f32 / 255.0,
                    p[2] as f32 / 255.0,
                    p[3] as f32 / 255.0,
                ]);
            }
            Ok((out, 4, false))
        }
        Format::R16 | Format::R16G16 | Format::R16G16B16 | Format::R16G16B16A16 => {
            let ch = match data.format {
                Format::R16 => 1,
                Format::R16G16 => 2,
                Format::R16G16B16 => 3,
                Format::R16G16B16A16 => 4,
                _ => unreachable!(),
            };
            if data.pixels.len() < pixel_count * ch * 2 {
                return Err("R16* 像素缓冲长度不足".into());
            }
            let inv = 1.0 / 65535.0;
            for p in data.pixels[..pixel_count * ch * 2].chunks_exact(ch * 2) {
                let r = u16::from_le_bytes([p[0], p[1]]) as f32 * inv;
                let g = if ch >= 2 {
                    u16::from_le_bytes([p[2], p[3]]) as f32 * inv
                } else {
                    r
                };
                let b = if ch >= 3 {
                    u16::from_le_bytes([p[4], p[5]]) as f32 * inv
                } else if ch == 1 {
                    r
                } else {
                    0.0
                };
                let a = if ch >= 4 {
                    u16::from_le_bytes([p[6], p[7]]) as f32 * inv
                } else {
                    1.0
                };
                out.push([r, g, b, a]);
            }
            Ok((out, ch, false))
        }
        Format::R32G32B32FLOAT | Format::R32G32B32A32FLOAT => {
            let ch = if matches!(data.format, Format::R32G32B32FLOAT) {
                3
            } else {
                4
            };
            if data.pixels.len() < pixel_count * ch * 4 {
                return Err("R32F 像素缓冲长度不足".into());
            }
            for p in data.pixels[..pixel_count * ch * 4].chunks_exact(ch * 4) {
                let r = f32::from_le_bytes([p[0], p[1], p[2], p[3]]);
                let g = f32::from_le_bytes([p[4], p[5], p[6], p[7]]);
                let b = f32::from_le_bytes([p[8], p[9], p[10], p[11]]);
                let a = if ch == 4 {
                    f32::from_le_bytes([p[12], p[13], p[14], p[15]])
                } else {
                    1.0
                };
                out.push([r, g, b, a]);
            }
            Ok((out, ch, true))
        }
    }
}

/// 可分离 2D 重采样（降采样采用精确像素覆盖面积加权平均，升采样采用双线性插值），
/// 在给定浮点向量空间（Linear RGB / 切线空间 Normal / 线性 ORM）中执行，避免高频走样。
fn resample_f32_grid<const C: usize>(
    src: &[[f32; C]],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<[f32; C]> {
    let (sw, sh, dw, dh) = (src_w as usize, src_h as usize, dst_w as usize, dst_h as usize);
    if sw == dw && sh == dh {
        return src.to_vec();
    }

    // 1. 水平重采样: sw x sh -> dw x sh
    let mut temp = vec![[0.0f32; C]; dw * sh];
    if dw == sw {
        temp.copy_from_slice(src);
    } else if dw < sw {
        let scale = sw as f32 / dw as f32;
        for dx in 0..dw {
            let x0 = dx as f32 * scale;
            let x1 = (dx + 1) as f32 * scale;
            let ix0 = (x0.floor() as usize).min(sw - 1);
            let ix1 = ((x1.ceil() as usize).saturating_sub(1)).min(sw - 1);
            for y in 0..sh {
                let mut acc = [0.0f32; C];
                let mut w_sum = 0.0f32;
                let row = y * sw;
                for sx in ix0..=ix1 {
                    let left = (sx as f32).max(x0);
                    let right = ((sx + 1) as f32).min(x1);
                    let w = (right - left).max(0.0);
                    if w > 0.0 {
                        let p = src[row + sx];
                        for c in 0..C {
                            acc[c] += p[c] * w;
                        }
                        w_sum += w;
                    }
                }
                let inv = if w_sum > 0.0 { 1.0 / w_sum } else { 0.0 };
                for c in 0..C {
                    acc[c] *= inv;
                }
                temp[y * dw + dx] = acc;
            }
        }
    } else {
        let scale = sw as f32 / dw as f32;
        for dx in 0..dw {
            let fx = (dx as f32 + 0.5) * scale - 0.5;
            let x0 = fx.floor().clamp(0.0, (sw - 1) as f32) as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let t = (fx - x0 as f32).clamp(0.0, 1.0);
            for y in 0..sh {
                let p0 = src[y * sw + x0];
                let p1 = src[y * sw + x1];
                let mut out_p = [0.0f32; C];
                for c in 0..C {
                    out_p[c] = p0[c] * (1.0 - t) + p1[c] * t;
                }
                temp[y * dw + dx] = out_p;
            }
        }
    }

    // 2. 垂直重采样: dw x sh -> dw x dh
    if dh == sh {
        return temp;
    }
    let mut dst = vec![[0.0f32; C]; dw * dh];
    if dh < sh {
        let scale = sh as f32 / dh as f32;
        for dy in 0..dh {
            let y0 = dy as f32 * scale;
            let y1 = (dy + 1) as f32 * scale;
            let iy0 = (y0.floor() as usize).min(sh - 1);
            let iy1 = ((y1.ceil() as usize).saturating_sub(1)).min(sh - 1);
            for x in 0..dw {
                let mut acc = [0.0f32; C];
                let mut w_sum = 0.0f32;
                for sy in iy0..=iy1 {
                    let top = (sy as f32).max(y0);
                    let bot = ((sy + 1) as f32).min(y1);
                    let w = (bot - top).max(0.0);
                    if w > 0.0 {
                        let p = temp[sy * dw + x];
                        for c in 0..C {
                            acc[c] += p[c] * w;
                        }
                        w_sum += w;
                    }
                }
                let inv = if w_sum > 0.0 { 1.0 / w_sum } else { 0.0 };
                for c in 0..C {
                    acc[c] *= inv;
                }
                dst[dy * dw + x] = acc;
            }
        }
    } else {
        let scale = sh as f32 / dh as f32;
        for dy in 0..dh {
            let fy = (dy as f32 + 0.5) * scale - 0.5;
            let y0 = fy.floor().clamp(0.0, (sh - 1) as f32) as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let t = (fy - y0 as f32).clamp(0.0, 1.0);
            for x in 0..dw {
                let p0 = temp[y0 * dw + x];
                let p1 = temp[y1 * dw + x];
                let mut out_p = [0.0f32; C];
                for c in 0..C {
                    out_p[c] = p0[c] * (1.0 - t) + p1[c] * t;
                }
                dst[dy * dw + x] = out_p;
            }
        }
    }

    dst
}

/// 导出 sRGB 颜色贴图（BaseColor / Emissive）：在线性空间完成高质量重采样后回写 sRGB。
fn save_srgb_color_png(
    data: &gltf::image::Data,
    out_path: &Path,
    max_texture_size: u32,
) -> Result<bool, Box<dyn std::error::Error>> {
    let (dst_w, dst_h, resized) = compute_target_dims(data.width, data.height, max_texture_size);
    let (mut pixels, src_channels, is_hdr_float) = decode_gltf_rgba_f32(data)?;

    // 仅在需要重采样时才执行 sRGB <-> Linear 往返，保持未缩放原图的逐字节保真
    if resized {
        if !is_hdr_float {
            for p in &mut pixels {
                p[0] = srgb_to_linear(p[0]);
                p[1] = srgb_to_linear(p[1]);
                p[2] = srgb_to_linear(p[2]);
            }
        }
        pixels = resample_f32_grid(&pixels, data.width, data.height, dst_w, dst_h);
        for p in &mut pixels {
            p[0] = linear_to_srgb(p[0]);
            p[1] = linear_to_srgb(p[1]);
            p[2] = linear_to_srgb(p[2]);
        }
    } else if is_hdr_float {
        for p in &mut pixels {
            p[0] = linear_to_srgb(p[0]);
            p[1] = linear_to_srgb(p[1]);
            p[2] = linear_to_srgb(p[2]);
        }
    }

    let has_non_opaque_alpha = src_channels == 4 && pixels.iter().any(|p| f32_to_u8(p[3]) < 255);
    if has_non_opaque_alpha {
        let mut raw = Vec::with_capacity((dst_w * dst_h * 4) as usize);
        for p in &pixels {
            raw.extend_from_slice(&[
                f32_to_u8(p[0]),
                f32_to_u8(p[1]),
                f32_to_u8(p[2]),
                f32_to_u8(p[3]),
            ]);
        }
        let buf = image::ImageBuffer::<image::Rgba<u8>, Vec<u8>>::from_raw(dst_w, dst_h, raw)
            .ok_or("sRGB RGBA8 缓冲构造失败")?;
        buf.save_with_format(out_path, image::ImageFormat::Png)?;
    } else {
        let mut raw = Vec::with_capacity((dst_w * dst_h * 3) as usize);
        for p in &pixels {
            raw.extend_from_slice(&[f32_to_u8(p[0]), f32_to_u8(p[1]), f32_to_u8(p[2])]);
        }
        let buf = image::ImageBuffer::<image::Rgb<u8>, Vec<u8>>::from_raw(dst_w, dst_h, raw)
            .ok_or("sRGB RGB8 缓冲构造失败")?;
        buf.save_with_format(out_path, image::ImageFormat::Png)?;
    }

    Ok(resized)
}

/// 导出切线空间法线贴图：
/// - 2 通道 (`R8G8`/`R16G16`) 自动推导 `z = sqrt(1 - x^2 - y^2)`；
/// - 缩放后逐像素重归一化，保证法线方向与高光响应不失真。
fn save_normal_png(
    data: &gltf::image::Data,
    out_path: &Path,
    max_texture_size: u32,
) -> Result<bool, Box<dyn std::error::Error>> {
    let (dst_w, dst_h, resized) = compute_target_dims(data.width, data.height, max_texture_size);
    let (rgba, src_channels, _) = decode_gltf_rgba_f32(data)?;

    let mut normals: Vec<[f32; 3]> = Vec::with_capacity(rgba.len());
    for p in &rgba {
        let n = if src_channels == 2 {
            let nx = p[0] * 2.0 - 1.0;
            let ny = p[1] * 2.0 - 1.0;
            let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
            [nx, ny, nz]
        } else if src_channels == 1 {
            [0.0, 0.0, 1.0]
        } else {
            [p[0] * 2.0 - 1.0, p[1] * 2.0 - 1.0, p[2] * 2.0 - 1.0]
        };
        normals.push(n);
    }

    if resized {
        normals = resample_f32_grid(&normals, data.width, data.height, dst_w, dst_h);
    }

    let mut raw = Vec::with_capacity((dst_w * dst_h * 3) as usize);
    for n in &normals {
        let len_sq = n[0] * n[0] + n[1] * n[1] + n[2] * n[2];
        let unit = if len_sq > 1e-8 {
            let inv = len_sq.sqrt().recip();
            [n[0] * inv, n[1] * inv, n[2] * inv]
        } else {
            [0.0, 0.0, 1.0]
        };
        raw.extend_from_slice(&[
            f32_to_u8(unit[0] * 0.5 + 0.5),
            f32_to_u8(unit[1] * 0.5 + 0.5),
            f32_to_u8(unit[2] * 0.5 + 0.5),
        ]);
    }

    let buf = image::ImageBuffer::<image::Rgb<u8>, Vec<u8>>::from_raw(dst_w, dst_h, raw)
        .ok_or("Normal RGB8 缓冲构造失败")?;
    buf.save_with_format(out_path, image::ImageFormat::Png)?;
    Ok(resized)
}

/// 导出独立的单通道 Occlusion 贴图（线性空间滤波，Luma8 PNG）。
fn save_occlusion_png(
    data: &gltf::image::Data,
    out_path: &Path,
    max_texture_size: u32,
) -> Result<bool, Box<dyn std::error::Error>> {
    let (dst_w, dst_h, resized) = compute_target_dims(data.width, data.height, max_texture_size);
    let (rgba, _, _) = decode_gltf_rgba_f32(data)?;
    let mut occ: Vec<[f32; 1]> = rgba.iter().map(|p| [p[0]]).collect();
    if resized {
        occ = resample_f32_grid(&occ, data.width, data.height, dst_w, dst_h);
    }
    let raw: Vec<u8> = occ.iter().map(|p| f32_to_u8(p[0])).collect();
    let buf = image::ImageBuffer::<image::Luma<u8>, Vec<u8>>::from_raw(dst_w, dst_h, raw)
        .ok_or("Occlusion Luma8 缓冲构造失败")?;
    buf.save_with_format(out_path, image::ImageFormat::Png)?;
    Ok(resized)
}

/// 导出标准 glTF 3 通道 ORM 贴图（R=Occlusion, G=Roughness, B=Metallic），线性空间滤波。
/// 支持：
/// - `occ` 与 `mr` 指向同一张图（原生 ORM 透传与线性缩放）；
/// - `occ` 与 `mr` 指向两张不同尺寸的图（自动对齐到两者最大分辨率并受 `max_texture_size` 限制后打包）；
/// - 仅传入 `mr`（`occ = None` 时 R 通道填 1.0；若 `mr` 为 2 通道 `R8G8`/`R16G16`，自动将 R/G 映射至标准 G=Roughness, B=Metallic）。
fn save_orm_png(
    occ_data: Option<&gltf::image::Data>,
    mr_data: Option<&gltf::image::Data>,
    out_path: &Path,
    max_texture_size: u32,
) -> Result<bool, Box<dyn std::error::Error>> {
    let (base_w, base_h) = match (occ_data, mr_data) {
        (Some(o), Some(m)) => (o.width.max(m.width), o.height.max(m.height)),
        (Some(o), None) => (o.width, o.height),
        (None, Some(m)) => (m.width, m.height),
        (None, None) => return Err("ORM 导出缺少输入图像".into()),
    };
    let (dst_w, dst_h, resized) = compute_target_dims(base_w, base_h, max_texture_size);
    let dst_len = (dst_w as usize) * (dst_h as usize);

    // 同源 ORM 快捷路径
    if let (Some(o), Some(m)) = (occ_data, mr_data)
        && std::ptr::eq(o, m)
    {
        let (rgba, ch, _) = decode_gltf_rgba_f32(o)?;
        let mut orm: Vec<[f32; 3]> = rgba
            .iter()
            .map(|p| {
                if ch == 2 {
                    [1.0, p[0], p[1]]
                } else if ch == 1 {
                    [p[0], p[0], 0.0]
                } else {
                    [p[0], p[1], p[2]]
                }
            })
            .collect();
        if dst_w != o.width || dst_h != o.height {
            orm = resample_f32_grid(&orm, o.width, o.height, dst_w, dst_h);
        }
        let mut raw = Vec::with_capacity(dst_len * 3);
        for p in &orm {
            raw.extend_from_slice(&[f32_to_u8(p[0]), f32_to_u8(p[1]), f32_to_u8(p[2])]);
        }
        let buf = image::ImageBuffer::<image::Rgb<u8>, Vec<u8>>::from_raw(dst_w, dst_h, raw)
            .ok_or("ORM RGB8 缓冲构造失败")?;
        buf.save_with_format(out_path, image::ImageFormat::Png)?;
        return Ok(resized);
    }

    // 分别提取 O（R 通道）与 MR（G=Roughness, B=Metallic）并重采样到统一目标尺寸
    let occ_channel: Vec<[f32; 1]> = if let Some(o) = occ_data {
        let (rgba, _, _) = decode_gltf_rgba_f32(o)?;
        let src: Vec<[f32; 1]> = rgba.iter().map(|p| [p[0]]).collect();
        resample_f32_grid(&src, o.width, o.height, dst_w, dst_h)
    } else {
        vec![[1.0]; dst_len]
    };

    let mr_channels: Vec<[f32; 2]> = if let Some(m) = mr_data {
        let (rgba, ch, _) = decode_gltf_rgba_f32(m)?;
        let src: Vec<[f32; 2]> = rgba
            .iter()
            .map(|p| {
                if ch == 2 {
                    // 2 通道 MR（R=Roughness, G=Metallic）规范化到标准 G/B 槽位
                    [p[0], p[1]]
                } else if ch == 1 {
                    [p[0], 0.0]
                } else {
                    // glTF 标准：G=Roughness, B=Metallic
                    [p[1], p[2]]
                }
            })
            .collect();
        resample_f32_grid(&src, m.width, m.height, dst_w, dst_h)
    } else {
        vec![[1.0, 1.0]; dst_len]
    };

    let mut raw = Vec::with_capacity(dst_len * 3);
    for i in 0..dst_len {
        raw.extend_from_slice(&[
            f32_to_u8(occ_channel[i][0]),
            f32_to_u8(mr_channels[i][0]),
            f32_to_u8(mr_channels[i][1]),
        ]);
    }
    let buf = image::ImageBuffer::<image::Rgb<u8>, Vec<u8>>::from_raw(dst_w, dst_h, raw)
        .ok_or("打包 ORM RGB8 缓冲构造失败")?;
    buf.save_with_format(out_path, image::ImageFormat::Png)?;
    Ok(resized)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_test_dir(tag: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "makemeshlet_tex_test_{}_{}",
            tag,
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn test_srgb_linear_downsample() {
        // 2x2 黑白棋盘格 (0 与 255)，在线性空间均值 0.5 -> sRGB 约 188（而非错误 gamma 均值 128）
        let img = gltf::image::Data {
            pixels: vec![
                0, 0, 0, 255, 255, 255, // row 0
                255, 255, 255, 0, 0, 0, // row 1
            ],
            format: Format::R8G8B8,
            width: 2,
            height: 2,
        };
        let dir = temp_test_dir("srgb");
        let out = dir.join("srgb.png");
        let resized = save_srgb_color_png(&img, &out, 1).unwrap();
        assert!(resized);

        let loaded = image::open(&out).unwrap().to_rgb8();
        assert_eq!(loaded.dimensions(), (1, 1));
        let px = loaded.get_pixel(0, 0).0;
        assert!((px[0] as i32 - 188).abs() <= 2, "got {:?}", px);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_two_channel_normal_reconstruct_and_renormalize() {
        // 2x1 2-channel 法线：(nx=+0.6, ny=0 -> nz=+0.8) 与 (nx=-0.6, ny=0 -> nz=+0.8)
        // 降采样到 1x1 后平均向量为 (0, 0, 0.8)，重归一化应得 (0, 0, 1) -> RGB (128, 128, 255)
        let c_pos = f32_to_u8(0.6 * 0.5 + 0.5);
        let c_neg = f32_to_u8(-0.6 * 0.5 + 0.5);
        let c_zero = f32_to_u8(0.5);
        let img = gltf::image::Data {
            pixels: vec![c_pos, c_zero, c_neg, c_zero],
            format: Format::R8G8,
            width: 2,
            height: 1,
        };
        let dir = temp_test_dir("normal");
        let out = dir.join("normal.png");
        let resized = save_normal_png(&img, &out, 1).unwrap();
        assert!(resized);

        let loaded = image::open(&out).unwrap().to_rgb8();
        assert_eq!(loaded.dimensions(), (1, 1));
        let px = loaded.get_pixel(0, 0).0;
        assert!((px[0] as i32 - 128).abs() <= 1, "got {:?}", px);
        assert!((px[1] as i32 - 128).abs() <= 1, "got {:?}", px);
        assert_eq!(px[2], 255, "Z 应重归一化至 1.0，实际 {:?}", px);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_pack_separate_ao_and_rg_mr_into_orm() {
        // AO (R8, 1x1) = 100, MR (R8G8, 2x2) = (Roughness=200, Metallic=50)
        // 合并为 2x2 ORM 后每像素应为 R=100, G=200, B=50，且两个槽位返回同一相对路径
        let ao_img = gltf::image::Data {
            pixels: vec![100],
            format: Format::R8,
            width: 1,
            height: 1,
        };
        let mr_img = gltf::image::Data {
            pixels: vec![200, 50, 200, 50, 200, 50, 200, 50],
            format: Format::R8G8,
            width: 2,
            height: 2,
        };
        let images = vec![ao_img, mr_img];
        let dir = temp_test_dir("orm");
        let mut exporter = SemanticTextureExporter::new(&images, &dir, "scene", 1024, true, true);
        let (occ_path, mr_path) = exporter.export_orm_pair(Some(0), Some(1));
        assert!(occ_path.is_some());
        assert_eq!(occ_path, mr_path);
        assert_eq!(exporter.orm_packed_count, 1);

        let loaded = image::open(dir.join(occ_path.unwrap())).unwrap().to_rgb8();
        assert_eq!(loaded.dimensions(), (2, 2));
        for p in loaded.pixels() {
            assert_eq!(p.0, [100, 200, 50]);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_strip_ktx2_high_mips_preserves_format_and_tail_payloads() {
        // 构造一个 1024x1024 BC7(格式 145) 带 3 个 mip (1024, 512, 256) + Zstandard 超压缩标识的 KTX2
        let dfd: [u8; 44] = {
            let mut b = [0u8; 44];
            b[0..4].copy_from_slice(&44u32.to_le_bytes());
            b[4..8].copy_from_slice(&2u32.to_le_bytes());
            b[8..12].copy_from_slice(&((40u32) << 16).to_le_bytes());
            b
        };
        let mip0 = vec![0xAAu8; 64];
        let mip1 = vec![0xBBu8; 32];
        let mip2 = vec![0xCCu8; 16];

        let level_idx_off = Header::LENGTH;
        let dfd_off = (level_idx_off + 3 * LevelIndex::LENGTH) as u32;
        let m2_off = (dfd_off as usize + dfd.len() + 15) & !15;
        let m1_off = (m2_off + mip2.len() + 15) & !15;
        let m0_off = (m1_off + mip1.len() + 15) & !15;
        let total = m0_off + mip0.len();

        let hdr = Header {
            format: ktx2::Format::new(145),
            type_size: 1,
            pixel_width: 1024,
            pixel_height: 1024,
            pixel_depth: 0,
            layer_count: 0,
            face_count: 1,
            level_count: 3,
            supercompression_scheme: Some(SupercompressionScheme::Zstandard),
            index: Index {
                dfd_byte_offset: dfd_off,
                dfd_byte_length: dfd.len() as u32,
                kvd_byte_offset: 0,
                kvd_byte_length: 0,
                sgd_byte_offset: 0,
                sgd_byte_length: 0,
            },
        };
        let lis = [
            LevelIndex {
                byte_offset: m0_off as u64,
                byte_length: mip0.len() as u64,
                uncompressed_byte_length: 1024 * 1024,
            },
            LevelIndex {
                byte_offset: m1_off as u64,
                byte_length: mip1.len() as u64,
                uncompressed_byte_length: 262_144,
            },
            LevelIndex {
                byte_offset: m2_off as u64,
                byte_length: mip2.len() as u64,
                uncompressed_byte_length: 65_536,
            },
        ];

        let mut src = vec![0u8; total];
        src[0..Header::LENGTH].copy_from_slice(&hdr.as_bytes());
        for (i, li) in lis.iter().enumerate() {
            let s = level_idx_off + i * LevelIndex::LENGTH;
            src[s..s + LevelIndex::LENGTH].copy_from_slice(&li.as_bytes());
        }
        src[dfd_off as usize..dfd_off as usize + dfd.len()].copy_from_slice(&dfd);
        src[m2_off..m2_off + mip2.len()].copy_from_slice(&mip2);
        src[m1_off..m1_off + mip1.len()].copy_from_slice(&mip1);
        src[m0_off..m0_off + mip0.len()].copy_from_slice(&mip0);

        let (out, stripped) = strip_ktx2_high_mips_bytes(&src, 512).unwrap();
        assert!(stripped);
        let parsed = ktx2::Reader::new(&out).unwrap();
        let nh = parsed.header();
        assert_eq!(nh.pixel_width, 512);
        assert_eq!(nh.pixel_height, 512);
        assert_eq!(nh.level_count, 2);
        assert_eq!(nh.format, ktx2::Format::new(145));
        assert_eq!(nh.supercompression_scheme, Some(SupercompressionScheme::Zstandard));
        let out_levels: Vec<_> = parsed.levels().collect();
        assert_eq!(out_levels.len(), 2);
        assert_eq!(out_levels[0].data, mip1.as_slice());
        assert_eq!(out_levels[0].uncompressed_byte_length, 262_144);
        assert_eq!(out_levels[1].data, mip2.as_slice());
        assert_eq!(out_levels[1].uncompressed_byte_length, 65_536);
    }

    #[test]
    fn test_role_limits_resize_normal_and_orm_independently() {
        let srgb = gltf::image::Data {
            pixels: vec![200u8; 4 * 4 * 3],
            format: Format::R8G8B8,
            width: 4,
            height: 4,
        };
        let normal = gltf::image::Data {
            pixels: [128u8, 128, 255].repeat(4 * 4),
            format: Format::R8G8B8,
            width: 4,
            height: 4,
        };
        let orm = gltf::image::Data {
            pixels: [255u8, 180, 0].repeat(4 * 4),
            format: Format::R8G8B8,
            width: 4,
            height: 4,
        };
        let images = vec![srgb, normal, orm];
        let dir = temp_test_dir("role_limits");
        let mut exporter =
            SemanticTextureExporter::new(&images, &dir, "role", 4, true, true).with_role_limits(2, 1);

        let srgb_path = exporter.export_srgb(Some(0)).unwrap();
        let norm_path = exporter.export_normal(Some(1)).unwrap();
        let (occ_path, mr_path) = exporter.export_orm_pair(Some(2), Some(2));
        let orm_path = occ_path.unwrap();
        assert_eq!(orm_path, mr_path.unwrap());

        assert_eq!(image::open(dir.join(srgb_path)).unwrap().to_rgb8().dimensions(), (4, 4));
        assert_eq!(image::open(dir.join(norm_path)).unwrap().to_rgb8().dimensions(), (2, 2));
        assert_eq!(image::open(dir.join(orm_path)).unwrap().to_rgb8().dimensions(), (1, 1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_strip_ktx2_high_mips_respects_bcn_block_alignment() {
        // 1024x1048 BC5 (141) 含 3 层 Mip: 1024x1048 -> 512x524 -> 256x262。
        // max_size=512 时若盲目取 <=512 会选中 256x262（262 % 4 == 2），必须回退到 512x524。
        let dfd: [u8; 44] = {
            let mut b = [0u8; 44];
            b[0..4].copy_from_slice(&44u32.to_le_bytes());
            b[4..8].copy_from_slice(&2u32.to_le_bytes());
            b[8..12].copy_from_slice(&((40u32) << 16).to_le_bytes());
            b
        };
        let mip0 = vec![0x11u8; 64];
        let mip1 = vec![0x22u8; 32];
        let mip2 = vec![0x33u8; 16];

        let level_idx_off = Header::LENGTH;
        let dfd_off = (level_idx_off + 3 * LevelIndex::LENGTH) as u32;
        let m2_off = (dfd_off as usize + dfd.len() + 15) & !15;
        let m1_off = (m2_off + mip2.len() + 15) & !15;
        let m0_off = (m1_off + mip1.len() + 15) & !15;
        let total = m0_off + mip0.len();

        let hdr = Header {
            format: ktx2::Format::new(141),
            type_size: 1,
            pixel_width: 1024,
            pixel_height: 1048,
            pixel_depth: 0,
            layer_count: 0,
            face_count: 1,
            level_count: 3,
            supercompression_scheme: None,
            index: Index {
                dfd_byte_offset: dfd_off,
                dfd_byte_length: dfd.len() as u32,
                kvd_byte_offset: 0,
                kvd_byte_length: 0,
                sgd_byte_offset: 0,
                sgd_byte_length: 0,
            },
        };
        let lis = [
            LevelIndex {
                byte_offset: m0_off as u64,
                byte_length: mip0.len() as u64,
                uncompressed_byte_length: 1024 * 1048,
            },
            LevelIndex {
                byte_offset: m1_off as u64,
                byte_length: mip1.len() as u64,
                uncompressed_byte_length: 512 * 524,
            },
            LevelIndex {
                byte_offset: m2_off as u64,
                byte_length: mip2.len() as u64,
                uncompressed_byte_length: 256 * 262,
            },
        ];

        let mut src = vec![0u8; total];
        src[0..Header::LENGTH].copy_from_slice(&hdr.as_bytes());
        for (i, li) in lis.iter().enumerate() {
            let s = level_idx_off + i * LevelIndex::LENGTH;
            src[s..s + LevelIndex::LENGTH].copy_from_slice(&li.as_bytes());
        }
        src[dfd_off as usize..dfd_off as usize + dfd.len()].copy_from_slice(&dfd);
        src[m2_off..m2_off + mip2.len()].copy_from_slice(&mip2);
        src[m1_off..m1_off + mip1.len()].copy_from_slice(&mip1);
        src[m0_off..m0_off + mip0.len()].copy_from_slice(&mip0);

        let (out, stripped) = strip_ktx2_high_mips_bytes(&src, 512).unwrap();
        assert!(stripped);
        let parsed = ktx2::Reader::new(&out).unwrap();
        let nh = parsed.header();
        assert_eq!(nh.pixel_width, 512);
        assert_eq!(nh.pixel_height, 524);
        assert_eq!(nh.level_count, 2);
        assert_eq!(nh.pixel_width % 4, 0);
        assert_eq!(nh.pixel_height % 4, 0);
    }
}
