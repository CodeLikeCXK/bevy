use bevy::{
    asset::{io::Reader, AssetLoader, LoadContext},
    light::{IrradianceVolume, LightProbe},
    prelude::*,
};
use serde::Deserialize;
use thiserror::Error;

/// `mutbaker-gui` 输出的 `.meta.json` 元数据。
#[derive(Asset, TypePath, Debug, Clone, Deserialize)]
pub struct IrradianceVolumeMeta {
    #[serde(default)]
    pub bounds_min: Option<[f32; 3]>,
    #[serde(default)]
    pub bounds_max: Option<[f32; 3]>,
    #[serde(default)]
    pub bevy_transform: Option<IrradianceVolumeMetaTransform>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct IrradianceVolumeMetaTransform {
    pub translation: [f32; 3],
    pub scale: [f32; 3],
}

impl IrradianceVolumeMeta {
    pub fn transform(&self) -> Option<Transform> {
        if let (Some(bounds_min), Some(bounds_max)) = (self.bounds_min, self.bounds_max) {
            let min = Vec3::from_array(bounds_min);
            let max = Vec3::from_array(bounds_max);
            return Some(
                Transform::from_translation((min + max) * 0.5).with_scale(max - min),
            );
        }

        self.bevy_transform.as_ref().map(|t| {
            Transform::from_translation(Vec3::from_array(t.translation))
                .with_scale(Vec3::from_array(t.scale))
        })
    }
}

#[derive(Default, TypePath)]
pub struct IrradianceVolumeMetaLoader;

#[derive(Debug, Error)]
pub enum IrradianceVolumeMetaLoaderError {
    #[error("Failed to read irradiance volume metadata: {0}")]
    Io(#[from] std::io::Error),
    #[error("Failed to parse irradiance volume metadata: {0}")]
    Json(#[from] serde_json::Error),
}

impl AssetLoader for IrradianceVolumeMetaLoader {
    type Asset = IrradianceVolumeMeta;
    type Settings = ();
    type Error = IrradianceVolumeMetaLoaderError;

    async fn load(
        &self,
        reader: &mut dyn Reader,
        _settings: &(),
        _load_context: &mut LoadContext<'_>,
    ) -> Result<Self::Asset, Self::Error> {
        let mut bytes = Vec::new();
        reader.read_to_end(&mut bytes).await?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    fn extensions(&self) -> &[&str] {
        &["meta.json"]
    }
}

#[derive(Resource, Clone)]
pub struct IrradianceConfig {
    pub ktx2_asset_path: Option<String>,
    pub meta_asset_path: Option<String>,
    pub explicit_bounds: Option<([f32; 3], [f32; 3])>,
    pub managed_by_zones: bool,
    pub enabled: bool,
    pub intensity: f32,
}

#[derive(Resource, Default)]
struct IrradianceHandles {
    voxels: Option<Handle<Image>>,
    meta: Option<Handle<IrradianceVolumeMeta>>,
    spawned: bool,
    cached_transform: Option<Transform>,
}

pub struct IrradianceScenePlugin;

impl Plugin for IrradianceScenePlugin {
    fn build(&self, app: &mut App) {
        app.init_asset::<IrradianceVolumeMeta>()
            .init_asset_loader::<IrradianceVolumeMetaLoader>()
            .init_resource::<IrradianceHandles>()
            .add_systems(Startup, load_irradiance_assets)
            .add_systems(
                Update,
                (
                    spawn_irradiance_when_ready,
                    toggle_irradiance_volume,
                    adjust_irradiance_intensity,
                ),
            );
    }
}

fn load_irradiance_assets(
    mut commands: Commands,
    asset_server: Res<AssetServer>,
    config: Res<IrradianceConfig>,
) {
    if config.managed_by_zones {
        commands.insert_resource(IrradianceHandles::default());
        return;
    }
    let voxels = config
        .ktx2_asset_path
        .as_deref()
        .map(|p| asset_server.load(p.to_string()));
    let meta = config
        .meta_asset_path
        .as_deref()
        .map(|p| asset_server.load(p.to_string()));
    commands.insert_resource(IrradianceHandles {
        voxels,
        meta,
        spawned: false,
        cached_transform: None,
    });
}

fn spawn_irradiance_when_ready(
    mut commands: Commands,
    mut handles: ResMut<IrradianceHandles>,
    metas: Res<Assets<IrradianceVolumeMeta>>,
    config: Res<IrradianceConfig>,
) {
    if config.managed_by_zones || handles.spawned {
        return;
    }
    let Some(ref voxels) = handles.voxels else {
        handles.spawned = true;
        return;
    };

    let transform = if let Some((bmin, bmax)) = config.explicit_bounds {
        let min = Vec3::from_array(bmin);
        let max = Vec3::from_array(bmax);
        Transform::from_translation((min + max) * 0.5).with_scale((max - min).max(Vec3::splat(0.1)))
    } else if let Some(ref meta_handle) = handles.meta {
        let Some(meta) = metas.get(meta_handle) else {
            return;
        };
        let Some(tf) = meta.transform() else {
            warn!("IrradianceVolume meta 缺少 bounds_min/bounds_max 或 bevy_transform，跳过生成");
            handles.spawned = true;
            return;
        };
        tf
    } else {
        handles.spawned = true;
        return;
    };

    info!(
        "生成单区 IrradianceVolume: translation={:?}, scale={:?}, intensity={}",
        transform.translation, transform.scale, config.intensity
    );

    if config.enabled {
        commands.spawn((
            transform,
            LightProbe::default(),
            IrradianceVolume {
                voxels: voxels.clone(),
                intensity: config.intensity,
                affects_lightmapped_meshes: false,
            },
        ));
    }
    handles.cached_transform = Some(transform);
    handles.spawned = true;
}

fn toggle_irradiance_volume(
    mut commands: Commands,
    keys: Res<ButtonInput<KeyCode>>,
    handles: Res<IrradianceHandles>,
    mut volumes: Query<(Entity, &mut IrradianceVolume)>,
    mut config: ResMut<IrradianceConfig>,
) {
    if !keys.just_pressed(KeyCode::Space) {
        return;
    }

    config.enabled = !config.enabled;
    if config.managed_by_zones {
        let target = if config.enabled { config.intensity } else { 0.0 };
        for (_, mut vol) in &mut volumes {
            vol.intensity = target;
        }
        info!("Zone IrradianceVolume: {}", if config.enabled { "ON" } else { "OFF" });
        return;
    }

    let (Some(transform), Some(voxels)) = (handles.cached_transform, handles.voxels.as_ref()) else {
        return;
    };

    if config.enabled {
        if volumes.is_empty() {
            commands.spawn((
                transform,
                LightProbe::default(),
                IrradianceVolume {
                    voxels: voxels.clone(),
                    intensity: config.intensity,
                    affects_lightmapped_meshes: false,
                },
            ));
            info!("IrradianceVolume: ON");
        }
    } else {
        for (entity, _) in &volumes {
            commands.entity(entity).despawn();
        }
        info!("IrradianceVolume: OFF");
    }
}

/// 运行时按 `[` / `]` 实时微调 IrradianceVolume 强度，支持单区一体化探针 (~1.0) 与旧版 Mutbaker (~1200.0) 尺度。
fn adjust_irradiance_intensity(
    keys: Res<ButtonInput<KeyCode>>,
    mut config: ResMut<IrradianceConfig>,
    mut volumes: Query<&mut IrradianceVolume>,
) {
    let down = keys.just_pressed(KeyCode::BracketLeft);
    let up = keys.just_pressed(KeyCode::BracketRight);
    if down == up {
        return;
    }

    let is_legacy_mutbaker = config.meta_asset_path.is_some();
    let next = if is_legacy_mutbaker {
        if up {
            if config.intensity < 10.0 {
                (config.intensity + 0.2).max(config.intensity * 1.2)
            } else {
                (config.intensity / 0.85).max(config.intensity + 50.0)
            }
        } else if config.intensity <= 10.0 {
            (config.intensity - 0.2).max(0.05)
        } else {
            (config.intensity * 0.85).min(config.intensity - 50.0)
        }
    } else if up {
        if config.intensity >= 2.0 {
            config.intensity + 0.5
        } else {
            config.intensity + 0.2
        }
    } else if config.intensity > 2.0 {
        (config.intensity - 0.5).max(0.05)
    } else {
        (config.intensity - 0.2).max(0.05)
    };
    config.intensity = if is_legacy_mutbaker {
        if next >= 100.0 {
            (next / 50.0).round() * 50.0
        } else if next >= 10.0 {
            (next / 5.0).round() * 5.0
        } else {
            (next * 20.0).round() / 20.0
        }
        .clamp(0.05, 20000.0)
    } else {
        ((next * 20.0).round() / 20.0).clamp(0.05, 8.0)
    };

    if config.enabled {
        for mut volume in &mut volumes {
            volume.intensity = config.intensity;
        }
    }
    info!("IrradianceVolume 强度调整为: {:.2}", config.intensity);
}
