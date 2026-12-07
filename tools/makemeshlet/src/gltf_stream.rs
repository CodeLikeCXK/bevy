//! 流式 glTF 2.0 读取器：
//! 1. 仅解析 glTF JSON（`gltf::Gltf::open`），严禁整包 `gltf::import`，避免百亿面/千图场景启动 OOM；
//! 2. 按需读取外部 `.bin` / `.mesh.bin` 的精确字节切片，并支持 `EXT_meshopt_compression` 即时解压、用完即弃；
//! 3. 支持 `EXT_mesh_gpu_instancing`（`TRANSLATION` / `ROTATION` / `SCALE`）；
//! 4. 对外部 `.ktx2` / `.dds` 贴图仅记录文件路径直通，不触发 CPU 像素解码；对内嵌或 PNG/JPEG 等传统贴图按需延迟解码。

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

use bevy_math::{Mat4, Quat, Vec3};
use gltf::accessor::{DataType, Dimensions};
use meshopt::ffi;

/// 单次图元读取得到的原始几何数据
pub struct RawPrimitiveGeometry {
    pub positions: Vec<[f32; 3]>,
    pub normals: Option<Vec<[f32; 3]>>,
    pub uvs: Vec<[f32; 2]>,
    pub indices: Vec<u32>,
}

/// glTF 贴图数据源分类
#[derive(Debug, Clone)]
pub enum ImageSourceRef {
    /// 外部硬件压缩纹理（`.ktx2` / `.dds`），直接走零重压缩直通，严禁 CPU 解码
    ExternalCompressed { abs_path: PathBuf, ext: String },
    /// 传统图像（外部 PNG/JPEG/HDR 或内嵌 BufferView / Data URI），可按需在用到时解码
    Legacy { image_index: usize },
}

/// 单次 Mesh 处理期间共享的已解码 BufferView 临时缓存（处理完单个 Mesh 后立即释放）
#[derive(Default)]
pub struct MeshViewCache {
    views: HashMap<usize, Vec<u8>>,
}

impl MeshViewCache {
    pub fn clear(&mut self) {
        self.views.clear();
    }
}

/// 线程安全的流式 glTF 读取器
pub struct StreamingGltf {
    pub document: gltf::Document,
    base_dir: PathBuf,
    glb_blob: Option<Vec<u8>>,
    /// 仅缓存小型非 fallback 缓冲（如 300KB 的 nodes.bin 或内嵌 data URI），避免高频重复读盘
    small_buffer_cache: RwLock<HashMap<usize, Arc<Vec<u8>>>>,
    buffer_uris: Vec<Option<String>>,
    buffer_is_fallback: Vec<bool>,
}

const SMALL_BUFFER_CACHE_LIMIT: usize = 16 * 1024 * 1024;

impl StreamingGltf {
    pub fn open(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let file = File::open(path)?;
        let gltf = gltf::Gltf::from_reader_without_validation(BufReader::new(file))?;
        let base_dir = path.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();

        let mut buffer_uris = Vec::new();
        let mut buffer_is_fallback = Vec::new();
        for buf in gltf.document.buffers() {
            let uri = match buf.source() {
                gltf::buffer::Source::Uri(u) => Some(u.to_string()),
                gltf::buffer::Source::Bin => None,
            };
            let is_fallback = buf
                .extensions()
                .and_then(|exts| exts.get("EXT_meshopt_compression"))
                .and_then(|v| v.get("fallback"))
                .and_then(|v| v.as_bool())
                .unwrap_or(false);
            buffer_uris.push(uri);
            buffer_is_fallback.push(is_fallback);
        }

        Ok(Self {
            document: gltf.document,
            base_dir,
            glb_blob: gltf.blob,
            small_buffer_cache: RwLock::new(HashMap::new()),
            buffer_uris,
            buffer_is_fallback,
        })
    }

    pub fn base_dir(&self) -> &Path {
        &self.base_dir
    }

    /// 零 IO 读取 `POSITION` accessor 的 JSON `min` / `max` 局部包围盒
    pub fn primitive_accessor_aabb(prim: &gltf::Primitive) -> Option<([f32; 3], [f32; 3])> {
        let pos_acc = prim.get(&gltf::Semantic::Positions)?;
        let min_val = pos_acc.min()?;
        let max_val = pos_acc.max()?;
        let min_arr = min_val.as_array()?;
        let max_arr = max_val.as_array()?;
        if min_arr.len() < 3 || max_arr.len() < 3 {
            return None;
        }
        let lo = [
            min_arr[0].as_f64()? as f32,
            min_arr[1].as_f64()? as f32,
            min_arr[2].as_f64()? as f32,
        ];
        let hi = [
            max_arr[0].as_f64()? as f32,
            max_arr[1].as_f64()? as f32,
            max_arr[2].as_f64()? as f32,
        ];
        Some((lo, hi))
    }

    /// 解析 `KHR_materials_transmission` 透射率因子
    pub fn material_transmission_factor(mat: &gltf::Material) -> f32 {
        mat.extensions()
            .and_then(|exts| exts.get("KHR_materials_transmission"))
            .and_then(|v| v.get("transmissionFactor"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32
    }

    /// 解析节点 `EXT_mesh_gpu_instancing` 实例局部变换矩阵列表
    pub fn read_node_gpu_instances(
        &self,
        node: &gltf::Node,
    ) -> Result<Option<Vec<Mat4>>, String> {
        let Some(ext) = node
            .extensions()
            .and_then(|exts| exts.get("EXT_mesh_gpu_instancing"))
        else {
            return Ok(None);
        };
        let Some(attrs) = ext.get("attributes").and_then(|v| v.as_object()) else {
            return Ok(None);
        };

        let get_accessor = |key: &str| -> Option<gltf::Accessor<'_>> {
            let idx = attrs.get(key)?.as_u64()? as usize;
            self.document.accessors().nth(idx)
        };

        let t_acc = get_accessor("TRANSLATION");
        let r_acc = get_accessor("ROTATION");
        let s_acc = get_accessor("SCALE");

        let count = t_acc
            .as_ref()
            .or(r_acc.as_ref())
            .or(s_acc.as_ref())
            .map(|a| a.count())
            .unwrap_or(0);
        if count == 0 {
            return Ok(Some(Vec::new()));
        }

        let mut cache = MeshViewCache::default();
        let translations = if let Some(ref acc) = t_acc {
            Some(self.read_accessor_vec3(acc, &mut cache)?)
        } else {
            None
        };
        let rotations = if let Some(ref acc) = r_acc {
            Some(self.read_accessor_vec4(acc, &mut cache)?)
        } else {
            None
        };
        let scales = if let Some(ref acc) = s_acc {
            Some(self.read_accessor_vec3(acc, &mut cache)?)
        } else {
            None
        };

        let mut mats = Vec::with_capacity(count);
        for i in 0..count {
            let t = translations
                .as_ref()
                .map(|v| Vec3::from_array(v[i]))
                .unwrap_or(Vec3::ZERO);
            let r = rotations
                .as_ref()
                .map(|v| Quat::from_xyzw(v[i][0], v[i][1], v[i][2], v[i][3]).normalize())
                .unwrap_or(Quat::IDENTITY);
            let s = scales
                .as_ref()
                .map(|v| Vec3::from_array(v[i]))
                .unwrap_or(Vec3::ONE);
            mats.push(Mat4::from_scale_rotation_translation(s, r, t));
        }
        Ok(Some(mats))
    }

    /// 读取单个图元的全部几何数据（内部按需读取/解压，可使用同一个 `MeshViewCache` 在同 Mesh 多图元间复用）
    pub fn read_primitive_geometry(
        &self,
        prim: &gltf::Primitive,
        cache: &mut MeshViewCache,
    ) -> Result<Option<RawPrimitiveGeometry>, String> {
        let Some(pos_acc) = prim.get(&gltf::Semantic::Positions) else {
            return Ok(None);
        };
        let positions = self.read_accessor_vec3(&pos_acc, cache)?;
        let vert_count = positions.len();
        if vert_count == 0 {
            return Ok(None);
        }

        let normals = if let Some(n_acc) = prim.get(&gltf::Semantic::Normals) {
            Some(self.read_accessor_vec3(&n_acc, cache)?)
        } else {
            None
        };

        let uvs = if let Some(uv_acc) = prim.get(&gltf::Semantic::TexCoords(0)) {
            self.read_accessor_vec2(&uv_acc, cache)?
        } else {
            vec![[0.0, 0.0]; vert_count]
        };

        let indices = if let Some(idx_acc) = prim.indices() {
            self.read_accessor_indices(&idx_acc, cache)?
        } else {
            (0..vert_count as u32).collect()
        };

        Ok(Some(RawPrimitiveGeometry {
            positions,
            normals,
            uvs,
            indices,
        }))
    }

    /// 识别 glTF Image 属于外部硬件压缩贴图还是需要传统解码的图像
    pub fn classify_image(&self, image_index: usize) -> Option<ImageSourceRef> {
        let img = self.document.images().nth(image_index)?;
        if let gltf::image::Source::Uri { uri, .. } = img.source()
            && !uri.starts_with("data:")
        {
            let rel = percent_decode(uri);
            let abs = self.base_dir.join(&rel);
            if let Some(ext) = Path::new(&rel).extension().and_then(|e| e.to_str()) {
                let lower = ext.to_ascii_lowercase();
                if lower == "ktx2" || lower == "dds" {
                    return Some(ImageSourceRef::ExternalCompressed {
                        abs_path: abs,
                        ext: lower,
                    });
                }
            }
        }
        Some(ImageSourceRef::Legacy { image_index })
    }

    /// 仅针对传统图像（PNG/JPEG/内嵌）按需解码为 `gltf::image::Data`
    pub fn decode_legacy_image(&self, image_index: usize) -> Result<gltf::image::Data, String> {
        let img = self
            .document
            .images()
            .nth(image_index)
            .ok_or_else(|| format!("Image index {image_index} 越界"))?;

        let raw_bytes: Vec<u8> = match img.source() {
            gltf::image::Source::View { view, .. } => {
                let mut cache = MeshViewCache::default();
                self.load_buffer_view_bytes(&view, &mut cache)?.to_vec()
            }
            gltf::image::Source::Uri { uri, .. } => {
                if let Some(rest) = uri.strip_prefix("data:") {
                    decode_data_uri(rest)?
                } else {
                    let abs = self.base_dir.join(percent_decode(uri));
                    std::fs::read(&abs)
                        .map_err(|e| format!("读取贴图文件 {} 失败: {e}", abs.display()))?
                }
            }
        };

        let dyn_img = image::load_from_memory(&raw_bytes)
            .map_err(|e| format!("解码传统贴图 #{image_index} 失败: {e}"))?;
        let (width, height) = (dyn_img.width(), dyn_img.height());
        let (format, pixels) = match dyn_img {
            image::DynamicImage::ImageLuma8(buf) => (gltf::image::Format::R8, buf.into_raw()),
            image::DynamicImage::ImageLumaA8(buf) => (gltf::image::Format::R8G8, buf.into_raw()),
            image::DynamicImage::ImageRgb8(buf) => (gltf::image::Format::R8G8B8, buf.into_raw()),
            image::DynamicImage::ImageRgba8(buf) => (gltf::image::Format::R8G8B8A8, buf.into_raw()),
            other => (gltf::image::Format::R8G8B8A8, other.to_rgba8().into_raw()),
        };

        Ok(gltf::image::Data {
            pixels,
            format,
            width,
            height,
        })
    }

    fn read_buffer_slice(
        &self,
        buffer_index: usize,
        offset: usize,
        length: usize,
    ) -> Result<Vec<u8>, String> {
        if *self.buffer_is_fallback.get(buffer_index).unwrap_or(&false) {
            return Err(format!(
                "尝试直接读取 EXT_meshopt_compression fallback 空缓冲 #{buffer_index}"
            ));
        }

        // 1. 优先查小缓冲缓存
        if let Ok(guard) = self.small_buffer_cache.read()
            && let Some(buf) = guard.get(&buffer_index)
        {
            let end = offset
                .checked_add(length)
                .ok_or_else(|| "Buffer offset overflow".to_string())?;
            if end > buf.len() {
                return Err(format!(
                    "Buffer #{buffer_index} 切片越界 ({end} > {})",
                    buf.len()
                ));
            }
            return Ok(buf[offset..end].to_vec());
        }

        let uri_opt = self
            .buffer_uris
            .get(buffer_index)
            .ok_or_else(|| format!("Buffer #{buffer_index} 不存在"))?;

        match uri_opt {
            None => {
                // GLB 内嵌 BIN
                let blob = self
                    .glb_blob
                    .as_ref()
                    .ok_or_else(|| "GLB 缺少 BIN chunk".to_string())?;
                let end = offset
                    .checked_add(length)
                    .ok_or_else(|| "GLB blob overflow".to_string())?;
                if end > blob.len() {
                    return Err(format!("GLB BIN 越界 ({end} > {})", blob.len()));
                }
                Ok(blob[offset..end].to_vec())
            }
            Some(uri) if uri.starts_with("data:") => {
                let decoded = Arc::new(decode_data_uri(uri.strip_prefix("data:").unwrap())?);
                let end = offset
                    .checked_add(length)
                    .ok_or_else(|| "Data URI buffer overflow".to_string())?;
                if end > decoded.len() {
                    return Err(format!("Data URI buffer 越界 ({end} > {})", decoded.len()));
                }
                let slice = decoded[offset..end].to_vec();
                if decoded.len() <= SMALL_BUFFER_CACHE_LIMIT
                    && let Ok(mut guard) = self.small_buffer_cache.write()
                {
                    guard.insert(buffer_index, decoded);
                }
                Ok(slice)
            }
            Some(uri) => {
                let abs_path = self.base_dir.join(percent_decode(uri));
                let meta = std::fs::metadata(&abs_path)
                    .map_err(|e| format!("读取缓冲文件元数据 {} 失败: {e}", abs_path.display()))?;
                let file_len = meta.len() as usize;

                if file_len <= SMALL_BUFFER_CACHE_LIMIT {
                    let bytes = Arc::new(
                        std::fs::read(&abs_path)
                            .map_err(|e| format!("读取 {} 失败: {e}", abs_path.display()))?,
                    );
                    let end = offset
                        .checked_add(length)
                        .ok_or_else(|| "Buffer slice overflow".to_string())?;
                    if end > bytes.len() {
                        return Err(format!(
                            "缓冲 {} 越界 ({end} > {})",
                            abs_path.display(),
                            bytes.len()
                        ));
                    }
                    let slice = bytes[offset..end].to_vec();
                    if let Ok(mut guard) = self.small_buffer_cache.write() {
                        guard.insert(buffer_index, bytes);
                    }
                    Ok(slice)
                } else {
                    let end = offset
                        .checked_add(length)
                        .ok_or_else(|| "Large buffer slice overflow".to_string())?;
                    if end > file_len {
                        return Err(format!(
                            "大缓冲 {} 越界 ({end} > {file_len})",
                            abs_path.display()
                        ));
                    }
                    let mut file = File::open(&abs_path)
                        .map_err(|e| format!("打开 {} 失败: {e}", abs_path.display()))?;
                    file.seek(SeekFrom::Start(offset as u64))
                        .map_err(|e| format!("Seek {} 失败: {e}", abs_path.display()))?;
                    let mut buf = vec![0u8; length];
                    file.read_exact(&mut buf)
                        .map_err(|e| format!("读取切片 {} 失败: {e}", abs_path.display()))?;
                    Ok(buf)
                }
            }
        }
    }

    fn load_buffer_view_bytes<'a>(
        &self,
        view: &gltf::buffer::View<'_>,
        cache: &'a mut MeshViewCache,
    ) -> Result<&'a [u8], String> {
        let bv_idx = view.index();
        if !cache.views.contains_key(&bv_idx) {
            let decoded = if let Some(mc) = view
                .extensions()
                .and_then(|exts| exts.get("EXT_meshopt_compression"))
            {
                let comp_buf_idx = mc
                    .get("buffer")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| "EXT_meshopt_compression 缺少 buffer".to_string())?
                    as usize;
                let comp_offset = mc.get("byteOffset").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let comp_length = mc
                    .get("byteLength")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| "EXT_meshopt_compression 缺少 byteLength".to_string())?
                    as usize;
                let byte_stride = mc
                    .get("byteStride")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| "EXT_meshopt_compression 缺少 byteStride".to_string())?
                    as usize;
                let count = mc
                    .get("count")
                    .and_then(|v| v.as_u64())
                    .ok_or_else(|| "EXT_meshopt_compression 缺少 count".to_string())?
                    as usize;
                let mode = mc
                    .get("mode")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| "EXT_meshopt_compression 缺少 mode".to_string())?;
                let filter = mc.get("filter").and_then(|v| v.as_str()).unwrap_or("NONE");

                let compressed = self.read_buffer_slice(comp_buf_idx, comp_offset, comp_length)?;
                decode_meshopt_buffer_view(&compressed, count, byte_stride, mode, filter)?
            } else {
                self.read_buffer_slice(view.buffer().index(), view.offset(), view.length())?
            };
            cache.views.insert(bv_idx, decoded);
        }
        Ok(cache.views.get(&bv_idx).unwrap().as_slice())
    }

    fn read_accessor_vec3(
        &self,
        acc: &gltf::Accessor<'_>,
        cache: &mut MeshViewCache,
    ) -> Result<Vec<[f32; 3]>, String> {
        if acc.dimensions() != Dimensions::Vec3 {
            return Err(format!(
                "Accessor #{} 期望 Vec3，实际 {:?}",
                acc.index(),
                acc.dimensions()
            ));
        }
        let view = acc
            .view()
            .ok_or_else(|| format!("Accessor #{} 缺少 bufferView", acc.index()))?;
        let data = self.load_buffer_view_bytes(&view, cache)?;
        let count = acc.count();
        let data_type = acc.data_type();
        let normalized = acc.normalized();
        let elem_size = data_type.size() * 3;
        let stride = view.stride().unwrap_or(elem_size).max(elem_size);
        let base_off = acc.offset();

        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let off = base_off + i * stride;
            if off + elem_size > data.len() {
                return Err(format!("Accessor #{} 读取越界", acc.index()));
            }
            let s = &data[off..off + elem_size];
            out.push([
                read_component_f32(s, 0, data_type, normalized)?,
                read_component_f32(s, 1, data_type, normalized)?,
                read_component_f32(s, 2, data_type, normalized)?,
            ]);
        }
        Ok(out)
    }

    fn read_accessor_vec4(
        &self,
        acc: &gltf::Accessor<'_>,
        cache: &mut MeshViewCache,
    ) -> Result<Vec<[f32; 4]>, String> {
        if acc.dimensions() != Dimensions::Vec4 {
            return Err(format!(
                "Accessor #{} 期望 Vec4，实际 {:?}",
                acc.index(),
                acc.dimensions()
            ));
        }
        let view = acc
            .view()
            .ok_or_else(|| format!("Accessor #{} 缺少 bufferView", acc.index()))?;
        let data = self.load_buffer_view_bytes(&view, cache)?;
        let count = acc.count();
        let data_type = acc.data_type();
        let normalized = acc.normalized();
        let elem_size = data_type.size() * 4;
        let stride = view.stride().unwrap_or(elem_size).max(elem_size);
        let base_off = acc.offset();

        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let off = base_off + i * stride;
            if off + elem_size > data.len() {
                return Err(format!("Accessor #{} 读取越界", acc.index()));
            }
            let s = &data[off..off + elem_size];
            out.push([
                read_component_f32(s, 0, data_type, normalized)?,
                read_component_f32(s, 1, data_type, normalized)?,
                read_component_f32(s, 2, data_type, normalized)?,
                read_component_f32(s, 3, data_type, normalized)?,
            ]);
        }
        Ok(out)
    }

    fn read_accessor_vec2(
        &self,
        acc: &gltf::Accessor<'_>,
        cache: &mut MeshViewCache,
    ) -> Result<Vec<[f32; 2]>, String> {
        if acc.dimensions() != Dimensions::Vec2 {
            return Err(format!(
                "Accessor #{} 期望 Vec2，实际 {:?}",
                acc.index(),
                acc.dimensions()
            ));
        }
        let view = acc
            .view()
            .ok_or_else(|| format!("Accessor #{} 缺少 bufferView", acc.index()))?;
        let data = self.load_buffer_view_bytes(&view, cache)?;
        let count = acc.count();
        let data_type = acc.data_type();
        let normalized = acc.normalized();
        let elem_size = data_type.size() * 2;
        let stride = view.stride().unwrap_or(elem_size).max(elem_size);
        let base_off = acc.offset();

        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let off = base_off + i * stride;
            if off + elem_size > data.len() {
                return Err(format!("Accessor #{} 读取越界", acc.index()));
            }
            let s = &data[off..off + elem_size];
            out.push([
                read_component_f32(s, 0, data_type, normalized)?,
                read_component_f32(s, 1, data_type, normalized)?,
            ]);
        }
        Ok(out)
    }

    fn read_accessor_indices(
        &self,
        acc: &gltf::Accessor<'_>,
        cache: &mut MeshViewCache,
    ) -> Result<Vec<u32>, String> {
        let view = acc
            .view()
            .ok_or_else(|| format!("Index accessor #{} 缺少 bufferView", acc.index()))?;
        let data = self.load_buffer_view_bytes(&view, cache)?;
        let count = acc.count();
        let data_type = acc.data_type();
        let elem_size = data_type.size();
        let stride = view.stride().unwrap_or(elem_size).max(elem_size);
        let base_off = acc.offset();

        let mut out = Vec::with_capacity(count);
        match data_type {
            DataType::U32 if stride == 4 => {
                let end = base_off + count * 4;
                if end > data.len() {
                    return Err("U32 index accessor 越界".to_string());
                }
                for chunk in data[base_off..end].chunks_exact(4) {
                    out.push(u32::from_le_bytes(chunk.try_into().unwrap()));
                }
            }
            DataType::U16 if stride == 2 => {
                let end = base_off + count * 2;
                if end > data.len() {
                    return Err("U16 index accessor 越界".to_string());
                }
                for chunk in data[base_off..end].chunks_exact(2) {
                    out.push(u16::from_le_bytes(chunk.try_into().unwrap()) as u32);
                }
            }
            _ => {
                for i in 0..count {
                    let off = base_off + i * stride;
                    if off + elem_size > data.len() {
                        return Err("Index accessor 越界".to_string());
                    }
                    let idx = match data_type {
                        DataType::U8 => data[off] as u32,
                        DataType::U16 => u16::from_le_bytes([data[off], data[off + 1]]) as u32,
                        DataType::U32 => {
                            u32::from_le_bytes(data[off..off + 4].try_into().unwrap())
                        }
                        other => {
                            return Err(format!("不支持的索引类型: {other:?}"));
                        }
                    };
                    out.push(idx);
                }
            }
        }
        Ok(out)
    }
}

pub fn decode_meshopt_buffer_view(
    compressed: &[u8],
    count: usize,
    byte_stride: usize,
    mode: &str,
    filter: &str,
) -> Result<Vec<u8>, String> {
    let total_bytes = count
        .checked_mul(byte_stride)
        .ok_or_else(|| "EXT_meshopt_compression size overflow".to_string())?;
    let mut result = vec![0u8; total_bytes];
    if total_bytes == 0 {
        return Ok(result);
    }

    let rc = unsafe {
        match mode {
            "ATTRIBUTES" => ffi::meshopt_decodeVertexBuffer(
                result.as_mut_ptr().cast(),
                count,
                byte_stride,
                compressed.as_ptr(),
                compressed.len(),
            ),
            "TRIANGLES" => ffi::meshopt_decodeIndexBuffer(
                result.as_mut_ptr().cast(),
                count,
                byte_stride,
                compressed.as_ptr(),
                compressed.len(),
            ),
            "INDICES" => ffi::meshopt_decodeIndexSequence(
                result.as_mut_ptr().cast(),
                count,
                byte_stride,
                compressed.as_ptr(),
                compressed.len(),
            ),
            other => {
                return Err(format!("未知 EXT_meshopt_compression mode: {other}"));
            }
        }
    };
    if rc != 0 {
        return Err(format!(
            "meshopt 解压失败 (mode={mode}, count={count}, stride={byte_stride}, rc={rc})"
        ));
    }

    unsafe {
        match filter {
            "OCTAHEDRAL" => {
                ffi::meshopt_decodeFilterOct(result.as_mut_ptr().cast(), count, byte_stride);
            }
            "QUATERNION" => {
                ffi::meshopt_decodeFilterQuat(result.as_mut_ptr().cast(), count, byte_stride);
            }
            "EXPONENTIAL" => {
                ffi::meshopt_decodeFilterExp(result.as_mut_ptr().cast(), count, byte_stride);
            }
            "NONE" | "" => {}
            other => {
                return Err(format!("未知 EXT_meshopt_compression filter: {other}"));
            }
        }
    }

    Ok(result)
}

#[inline]
fn read_component_f32(
    bytes: &[u8],
    comp_idx: usize,
    data_type: DataType,
    normalized: bool,
) -> Result<f32, String> {
    let size = data_type.size();
    let off = comp_idx * size;
    let slice = &bytes[off..off + size];
    Ok(match data_type {
        DataType::F32 => f32::from_le_bytes(slice.try_into().unwrap()),
        DataType::U8 => {
            let v = slice[0] as f32;
            if normalized { v / 255.0 } else { v }
        }
        DataType::I8 => {
            let v = (slice[0] as i8) as f32;
            if normalized {
                (v / 127.0).max(-1.0)
            } else {
                v
            }
        }
        DataType::U16 => {
            let v = u16::from_le_bytes(slice.try_into().unwrap()) as f32;
            if normalized { v / 65535.0 } else { v }
        }
        DataType::I16 => {
            let v = i16::from_le_bytes(slice.try_into().unwrap()) as f32;
            if normalized {
                (v / 32767.0).max(-1.0)
            } else {
                v
            }
        }
        DataType::U32 => u32::from_le_bytes(slice.try_into().unwrap()) as f32,
    })
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hi = (bytes[i + 1] as char).to_digit(16);
            let lo = (bytes[i + 2] as char).to_digit(16);
            if let (Some(h), Some(l)) = (hi, lo) {
                out.push(((h << 4) | l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn decode_data_uri(rest: &str) -> Result<Vec<u8>, String> {
    let Some((header, payload)) = rest.split_once(',') else {
        return Err("无效的 data URI".to_string());
    };
    if !header.ends_with(";base64") {
        return Err("仅支持 base64 编码的 data URI".to_string());
    }
    decode_base64(payload)
}

fn decode_base64(input: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity((input.len() * 3) / 4);
    let mut buf: u32 = 0;
    let mut bits: u32 = 0;
    for b in input.bytes() {
        if b.is_ascii_whitespace() {
            continue;
        }
        if b == b'=' {
            break;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return Err(format!("非法 base64 字符: {}", b as char)),
        } as u32;
        buf = (buf << 6) | val;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meshopt_vertex_and_index_roundtrip() {
        let verts: Vec<[f32; 3]> = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let indices: Vec<u32> = vec![0, 1, 2];

        let encoded_v = meshopt::encode_vertex_buffer(&verts).unwrap();
        let decoded_v =
            decode_meshopt_buffer_view(&encoded_v, verts.len(), 12, "ATTRIBUTES", "NONE").unwrap();
        let decoded_verts: &[[f32; 3]] = bytemuck::cast_slice(&decoded_v);
        assert_eq!(decoded_verts, verts.as_slice());

        let encoded_i = meshopt::encode_index_buffer(&indices, verts.len()).unwrap();
        let decoded_i =
            decode_meshopt_buffer_view(&encoded_i, indices.len(), 4, "TRIANGLES", "NONE").unwrap();
        let decoded_indices: &[u32] = bytemuck::cast_slice(&decoded_i);
        assert_eq!(decoded_indices, indices.as_slice());
    }

    #[test]
    fn gpu_instancing_trs_glTF_parse_and_matrix() {
        let dir = std::env::temp_dir().join("makemeshlet_gpu_inst_test");
        let _ = std::fs::create_dir_all(&dir);
        let bin_path = dir.join("inst.bin");
        let gltf_path = dir.join("inst.gltf");

        let mut bin = Vec::new();
        // 2 instances: T(vec3), R(vec4 xyzw), S(vec3)
        let t_data: [[f32; 3]; 2] = [[1.0, 2.0, 3.0], [-4.0, 0.5, 2.0]];
        let r_data: [[f32; 4]; 2] = [[0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]];
        let s_data: [[f32; 3]; 2] = [[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]];
        bin.extend_from_slice(bytemuck::cast_slice(&t_data));
        bin.extend_from_slice(bytemuck::cast_slice(&r_data));
        bin.extend_from_slice(bytemuck::cast_slice(&s_data));
        std::fs::write(&bin_path, &bin).unwrap();

        let gltf_json = format!(
            r#"{{
              "asset": {{ "version": "2.0" }},
              "extensionsUsed": ["EXT_mesh_gpu_instancing"],
              "buffers": [{{ "uri": "inst.bin", "byteLength": {} }}],
              "bufferViews": [
                {{ "buffer": 0, "byteOffset": 0, "byteLength": 24 }},
                {{ "buffer": 0, "byteOffset": 24, "byteLength": 32 }},
                {{ "buffer": 0, "byteOffset": 56, "byteLength": 24 }}
              ],
              "accessors": [
                {{ "bufferView": 0, "componentType": 5126, "count": 2, "type": "VEC3" }},
                {{ "bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC4" }},
                {{ "bufferView": 2, "componentType": 5126, "count": 2, "type": "VEC3" }}
              ],
              "nodes": [{{
                "name": "instanced_node",
                "extensions": {{
                  "EXT_mesh_gpu_instancing": {{
                    "attributes": {{ "TRANSLATION": 0, "ROTATION": 1, "SCALE": 2 }}
                  }}
                }}
              }}],
              "scenes": [{{ "nodes": [0] }}],
              "scene": 0
            }}"#,
            bin.len()
        );
        std::fs::write(&gltf_path, gltf_json).unwrap();

        let stream = StreamingGltf::open(&gltf_path).unwrap();
        let node = stream.document.nodes().next().unwrap();
        let mats = stream.read_node_gpu_instances(&node).unwrap().unwrap();
        assert_eq!(mats.len(), 2);
        assert!((mats[0].w_axis.truncate() - Vec3::new(1.0, 2.0, 3.0)).length() < 1e-5);
        assert!((mats[1].w_axis.truncate() - Vec3::new(-4.0, 0.5, 2.0)).length() < 1e-5);
        assert!((mats[1].x_axis.length() - 2.0).abs() < 1e-5);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
