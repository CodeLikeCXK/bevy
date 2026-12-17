//! 右上角实时性能与场景诊断 HUD 面板
//!
//! 显示内容：
//! 1. 实时与平均帧率（FPS / ms）
//! 2. 当前实时阴影状态（开关、贴图尺寸、级联距离、植物投影开关）
//! 3. 当前画面与场景灯光数量（平行光 / 激活与总局部光 / IrradianceVolume 状态）
//! 4. 当前已流送区块、Meshlet 实例与 Cluster 簇/多边形数量、Mesh3d LOD 可见多边形数量
//!
//! 快捷键：按 `F3` 切换显示/隐藏 HUD 面板。

use std::collections::HashMap;

use bevy::{
    camera::visibility::VisibilityRange,
    camera_controller::free_camera::{FreeCamera, FreeCameraState},
    diagnostic::{DiagnosticsStore, FrameTimeDiagnosticsPlugin},
    ecs::system::SystemParam,
    light::{DirectionalLightShadowMap, IrradianceVolume},
    pbr::{
        experimental::meshlet::{MeshletLodSettings, MeshletMesh, MeshletMesh3d},
        AoDebugView, VirtualLightmap,
    },
    prelude::*,
};

use crate::{
    irradiance::IrradianceConfig,
    scalability::{BottleneckKind, ResolvedScalability, ScalabilityGovernor},
    scene_loader::{ChunkMaterialPool, MeshletSceneConfig},
    skybox::{SkyboxConfig, SkyboxStatus},
    streaming::{
        CameraMotionState, DetailBudgetTracker, HlodMeshTag, HlodStatus, Mesh3dLodTris,
        MeshletBudgetTracker, RoomOcclusionConfig, SceneChunk, StreamProgressStatus, StreamTier,
        StreamingConfig,
    },
    vlm::{classify_vlm_quality_label, VlmStatus},
    apply_render_scale, AutoMeshletLod, CameraSpeedConfig, DynamicRenderScale,
    RenderResolutionConfig, ScaledRenderTarget,
};

#[derive(Component)]
struct HudRoot;

#[derive(Component)]
struct HudText;

#[derive(Component)]
struct HudBaseBarFill;

#[derive(Component)]
struct HudBaseBarLabel;

#[derive(Component)]
struct HudDetailBarFill;

#[derive(Component)]
struct HudDetailBarLabel;

#[derive(Resource)]
struct HudRefreshTimer(Timer);

#[derive(Resource)]
struct AutoLodTimer(Timer);

/// 在 MeshletMesh 被 `MeshletMeshManager::queue_upload_if_needed` 从 `Assets<MeshletMesh>` 移走前，
/// 提前缓存每份资产的 `(meshlet_count, total_triangle_count)`，供 HUD 准确统计。
#[derive(Resource, Default)]
struct MeshletAssetStatsCache(HashMap<AssetId<MeshletMesh>, (usize, usize)>);

pub struct HudPlugin;

impl Plugin for HudPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<MeshletAssetStatsCache>()
            .insert_resource(HudRefreshTimer(Timer::from_seconds(
                0.2,
                TimerMode::Repeating,
            )))
            .insert_resource(AutoLodTimer(Timer::from_seconds(
                0.35,
                TimerMode::Repeating,
            )))
            .add_systems(Startup, spawn_hud)
            .add_systems(
                Update,
                (
                    cache_meshlet_asset_stats,
                    toggle_hud_visibility,
                    cycle_ao_debug_view,
                    toggle_auto_meshlet_lod,
                    toggle_dynamic_render_scale,
                    toggle_camera_speed_preset,
                    toggle_detail_sla_limit,
                    adjust_meshlet_lod_error,
                    update_auto_meshlet_lod,
                    update_dynamic_render_scale,
                    update_hud_text,
                )
                    .chain(),
            );
    }
}

fn cache_meshlet_asset_stats(
    mut events: MessageReader<AssetEvent<MeshletMesh>>,
    meshlet_assets: Res<Assets<MeshletMesh>>,
    meshlet_entities: Query<&MeshletMesh3d>,
    mut cache: ResMut<MeshletAssetStatsCache>,
) {
    for event in events.read() {
        match event {
            AssetEvent::Added { id } | AssetEvent::Modified { id } => {
                if let Some(asset) = meshlet_assets.get(*id) {
                    cache
                        .0
                        .insert(*id, (asset.meshlet_count(), asset.total_triangle_count()));
                }
            }
            AssetEvent::Removed { id } => {
                // 注意：MeshletMeshManager 会调用 remove_untracked（不触发 AssetEvent::Removed）；
                // 仅当资源被真正销毁卸载时才清除缓存
                cache.0.remove(id);
            }
            _ => {}
        }
    }

    // 兜底：若部分资源在首帧事件之外仍停留在 Assets 中，顺带补齐缓存
    for m3d in &meshlet_entities {
        let id = m3d.0.id();
        if !cache.0.contains_key(&id)
            && let Some(asset) = meshlet_assets.get(&m3d.0)
        {
            cache
                .0
                .insert(id, (asset.meshlet_count(), asset.total_triangle_count()));
        }
    }
}

fn spawn_hud(mut commands: Commands) {
    commands
        .spawn((
            HudRoot,
            Node {
                position_type: PositionType::Absolute,
                top: Val::Px(8.0),
                left: Val::Px(8.0),
                max_width: Val::Percent(97.0),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(4.0),
                padding: UiRect::axes(Val::Px(12.0), Val::Px(8.0)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.05, 0.06, 0.09, 0.78)),
            Visibility::Inherited,
        ))
        .with_children(|parent| {
            parent.spawn((
                HudText,
                Text::new("Initializing stats..."),
                TextFont::from_font_size(14.0),
                TextColor(Color::srgb(0.92, 0.96, 1.0)),
            ));
            parent
                .spawn(Node {
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(8.0),
                    ..default()
                })
                .with_children(|row| {
                    row.spawn((
                        Node {
                            width: Val::Px(220.0),
                            height: Val::Px(10.0),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(0.15, 0.19, 0.26, 0.95)),
                    ))
                    .with_children(|track| {
                        track.spawn((
                            HudBaseBarFill,
                            Node {
                                width: Val::Percent(0.0),
                                height: Val::Percent(100.0),
                                ..default()
                            },
                            BackgroundColor(Color::srgb(0.29, 0.87, 0.50)),
                        ));
                    });
                    row.spawn((
                        HudBaseBarLabel,
                        Text::new("Base: --"),
                        TextFont::from_font_size(12.0),
                        TextColor(Color::srgb(0.84, 0.90, 0.96)),
                    ));
                });
            parent
                .spawn(Node {
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(8.0),
                    ..default()
                })
                .with_children(|row| {
                    row.spawn((
                        Node {
                            width: Val::Px(220.0),
                            height: Val::Px(10.0),
                            ..default()
                        },
                        BackgroundColor(Color::srgba(0.15, 0.19, 0.26, 0.95)),
                    ))
                    .with_children(|track| {
                        track.spawn((
                            HudDetailBarFill,
                            Node {
                                width: Val::Percent(0.0),
                                height: Val::Percent(100.0),
                                ..default()
                            },
                            BackgroundColor(Color::srgb(0.29, 0.87, 0.50)),
                        ));
                    });
                    row.spawn((
                        HudDetailBarLabel,
                        Text::new("Detail: --"),
                        TextFont::from_font_size(12.0),
                        TextColor(Color::srgb(0.84, 0.90, 0.96)),
                    ));
                });
        });
}

fn toggle_camera_speed_preset(
    keys: Res<ButtonInput<KeyCode>>,
    mut speed_cfg: ResMut<CameraSpeedConfig>,
    mut cam_query: Query<(&mut FreeCamera, &mut FreeCameraState), With<Camera3d>>,
) {
    if !keys.just_pressed(KeyCode::KeyC) {
        return;
    }
    speed_cfg.cycle_next();
    let (walk, run, scroll) = speed_cfg.active_speeds();
    for (mut cam, mut state) in &mut cam_query {
        cam.walk_speed = walk;
        cam.run_speed = run;
        cam.scroll_factor = scroll;
        state.speed_multiplier = 1.0;
    }
    info!(
        "相机速度预设切换 -> {} (walk={:.1}m/s, run={:.1}m/s)",
        speed_cfg.label(),
        walk,
        run
    );
}

fn toggle_detail_sla_limit(
    keys: Res<ButtonInput<KeyCode>>,
    mut streaming_cfg: ResMut<StreamingConfig>,
    mut hud_timer: ResMut<HudRefreshTimer>,
) {
    if !keys.just_pressed(KeyCode::KeyU) {
        return;
    }
    streaming_cfg.detail_sla_burst = !streaming_cfg.detail_sla_burst;
    info!(
        "细节 4s 收敛限制: {}",
        if streaming_cfg.detail_sla_burst {
            "ON (停下突刺 12..=24/帧)"
        } else {
            "OFF (匀速无限时持续读取)"
        }
    );
    let d = hud_timer.0.duration();
    hud_timer.0.set_elapsed(d);
}

fn toggle_hud_visibility(
    keys: Res<ButtonInput<KeyCode>>,
    mut root_query: Query<&mut Visibility, With<HudRoot>>,
) {
    if !keys.just_pressed(KeyCode::F3) {
        return;
    }
    for mut vis in &mut root_query {
        *vis = if *vis == Visibility::Hidden {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        };
    }
}

fn cycle_ao_debug_view(
    keys: Res<ButtonInput<KeyCode>>,
    mut timer: ResMut<HudRefreshTimer>,
    mut cameras: Query<&mut AoDebugView, With<Camera3d>>,
) {
    if !keys.just_pressed(KeyCode::F4) {
        return;
    }
    for mut mode in &mut cameras {
        *mode = mode.next();
        info!("调试视图切换为: {}", mode.label());
    }
    let duration = timer.0.duration();
    timer.0.set_elapsed(duration);
}

fn toggle_auto_meshlet_lod(
    keys: Res<ButtonInput<KeyCode>>,
    mut auto_lod: ResMut<AutoMeshletLod>,
    mut lod_settings: ResMut<MeshletLodSettings>,
    mut hud_timer: ResMut<HudRefreshTimer>,
) {
    if !keys.just_pressed(KeyCode::KeyL) {
        return;
    }
    auto_lod.enabled = !auto_lod.enabled;
    if !auto_lod.enabled {
        auto_lod.current_scale = 1.0;
        lod_settings.error_threshold = auto_lod.base_near_error;
        lod_settings.far_error_threshold = if auto_lod.base_far_error > auto_lod.base_near_error + 0.001 {
            Some(auto_lod.base_far_error)
        } else {
            None
        };
    }
    info!(
        "自动 Meshlet LOD 精度调节: {}",
        if auto_lod.enabled { "ON" } else { "OFF" }
    );
    let d = hud_timer.0.duration();
    hud_timer.0.set_elapsed(d);
}

fn toggle_dynamic_render_scale(
    keys: Res<ButtonInput<KeyCode>>,
    mut drs: ResMut<DynamicRenderScale>,
    mut resolution_cfg: ResMut<RenderResolutionConfig>,
    scaled_target: Option<Res<ScaledRenderTarget>>,
    mut images: ResMut<Assets<Image>>,
    mut hud_timer: ResMut<HudRefreshTimer>,
) {
    if !keys.just_pressed(KeyCode::KeyR) {
        return;
    }
    drs.enabled = !drs.enabled;
    drs.down_pressure_secs = 0.0;
    drs.up_headroom_secs = 0.0;
    drs.cooldown_secs = 0.0;
    if !drs.enabled {
        let base_s = drs.base_scale;
        drs.current_step = drs
            .steps
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| ((*a) - base_s).abs().total_cmp(&((*b) - base_s).abs()))
            .map(|(idx, _)| idx)
            .unwrap_or(0);
        apply_render_scale(
            base_s,
            &mut resolution_cfg,
            scaled_target.as_deref(),
            &mut images,
        );
    }
    info!(
        "动态内部分辨率缩放 (DRS): {} (scale={:.2}x, {}x{})",
        if drs.enabled { "ON" } else { "OFF" },
        resolution_cfg.scale,
        resolution_cfg.internal_size.x,
        resolution_cfg.internal_size.y,
    );
    let d = hud_timer.0.duration();
    hud_timer.0.set_elapsed(d);
}

fn adjust_meshlet_lod_error(
    keys: Res<ButtonInput<KeyCode>>,
    mut timer: ResMut<HudRefreshTimer>,
    mut auto_lod: ResMut<AutoMeshletLod>,
    mut lod_settings: ResMut<MeshletLodSettings>,
) {
    let down = keys.just_pressed(KeyCode::Comma);
    let up = keys.just_pressed(KeyCode::Period);
    if !down && !up {
        return;
    }
    if auto_lod.enabled {
        auto_lod.enabled = false;
        info!("已切换为手动调节 Meshlet LOD 阈值，AutoLOD 已关闭（按 [L] 可重新开启）");
    }

    let shift_held = keys.pressed(KeyCode::ShiftLeft) || keys.pressed(KeyCode::ShiftRight);
    if shift_held {
        let delta = if up { 0.25 } else { -0.25 };
        let base_far = lod_settings
            .far_error_threshold
            .unwrap_or(lod_settings.error_threshold);
        let next_far = ((base_far + delta).clamp(lod_settings.error_threshold, 6.0) * 100.0).round() / 100.0;
        lod_settings.far_error_threshold = if next_far <= lod_settings.error_threshold + 0.001 {
            None
        } else {
            Some(next_far)
        };
    } else {
        let fine_step = (down && lod_settings.error_threshold <= 0.501)
            || (up && lod_settings.error_threshold < 0.499);
        let step = if fine_step { 0.1 } else { 0.25 };
        let delta = if up { step } else { -step };
        let next_near = ((lod_settings.error_threshold + delta).clamp(0.10, 4.0) * 100.0).round() / 100.0;
        lod_settings.error_threshold = next_near;
        if let Some(far) = lod_settings.far_error_threshold {
            lod_settings.far_error_threshold = if far <= next_near + 0.001 {
                None
            } else {
                Some(far.max(next_near))
            };
        }
    }

    match lod_settings.far_error_threshold {
        Some(far) => info!(
            "Meshlet LOD 阈值调整为: {:.2} -> {:.2} px ({:.0}-{:.0}m)",
            lod_settings.error_threshold,
            far,
            lod_settings.near_distance,
            lod_settings.far_distance,
        ),
        None => info!(
            "Meshlet LOD 阈值调整为: {:.2} px",
            lod_settings.error_threshold
        ),
    }
    let duration = timer.0.duration();
    timer.0.set_elapsed(duration);
}

#[allow(clippy::too_many_arguments)]
fn update_auto_meshlet_lod(
    time: Res<Time>,
    mut timer: ResMut<AutoLodTimer>,
    diagnostics: Res<DiagnosticsStore>,
    mut vlm_status: ResMut<VlmStatus>,
    motion: Res<CameraMotionState>,
    mut auto_lod: ResMut<AutoMeshletLod>,
    mut lod_settings: ResMut<MeshletLodSettings>,
    mut governor: ResMut<ScalabilityGovernor>,
    mut vlm: Option<ResMut<VirtualLightmap>>,
) {
    if !auto_lod.enabled || vlm_status.uploading {
        return;
    }

    // 视角甩头/高速移动瞬时动态放宽，停稳 ~0.25s 内迅速收紧回近景高精阈值
    let target_boost = 1.0
        + ((motion.angular_vel_dps - 70.0) / 140.0).clamp(0.0, 1.0)
        + ((motion.speed_mps - 7.0) / 14.0).clamp(0.0, 0.6);
    let boost_rate = if target_boost > auto_lod.motion_boost {
        12.0
    } else {
        4.0
    };
    let alpha = (time.delta_secs() * boost_rate).clamp(0.02, 1.0);
    auto_lod.motion_boost += (target_boost - auto_lod.motion_boost) * alpha;

    if timer.0.tick(time.delta()).just_finished()
        && let Some(frame_ms_f64) = diagnostics
            .get(&FrameTimeDiagnosticsPlugin::FRAME_TIME)
            .and_then(|d| d.smoothed().or_else(|| d.value()))
    {
        let frame_ms = frame_ms_f64 as f32;
        if (0.5..=250.0).contains(&frame_ms) {
            let target_ms = 1000.0 / auto_lod.target_fps.max(24.0);
            let gov_changed = governor.update_probe(
                timer.0.duration().as_secs_f32(),
                frame_ms,
                target_ms,
                auto_lod.current_scale,
            );
            if gov_changed && let Some(ref mut vlm_res) = vlm {
                let (next_dir, next_dual) = governor.effective_vlm_distances();
                let applied_dir = if vlm_res.has_directional_gradient {
                    next_dir
                } else {
                    0.0
                };
                vlm_res.dir_gi_max_distance = applied_dir;
                vlm_res.dual_axis_max_distance = next_dual;
                vlm_status.dir_gi_max_distance = applied_dir;
                vlm_status.dual_axis_max_distance = next_dual;
                vlm_status.vlm_quality_label = classify_vlm_quality_label(applied_dir, next_dual);
                info!(
                    "ScalabilityGovernor [{}]: VLM 档位={} (DirGI<={:.0}m, DualAxis<={:.0}m)",
                    governor.bottleneck.short_label(),
                    governor.vlm_tier,
                    applied_dir,
                    next_dual
                );
            }

            if frame_ms > target_ms * 1.06 {
                if governor.bottleneck == BottleneckKind::PixelBound {
                    // 像素瓶颈时不再继续糊化几何，把 LOD 温和拉回清晰区间，转交 VLM 降载与 DRS 处理
                    auto_lod.current_scale = (auto_lod.current_scale * 0.88).max(1.15);
                } else {
                    auto_lod.current_scale = (auto_lod.current_scale * 1.15).min(4.5);
                }
            } else if frame_ms < target_ms * 0.86 {
                auto_lod.current_scale = (auto_lod.current_scale * 0.92).max(1.0);
            }
        }
    }

    let effective_scale = (auto_lod.current_scale * auto_lod.motion_boost).clamp(1.0, 4.5);
    let t = ((effective_scale - 1.0) / 3.5).clamp(0.0, 1.0);
    let min_near = auto_lod.base_near_error.clamp(0.10, auto_lod.max_near_error);
    let near_err = (min_near + (auto_lod.max_near_error - min_near) * t.powf(1.15))
        .clamp(min_near, auto_lod.max_near_error);
    let base_far = auto_lod.base_far_error.max(min_near + 0.4);
    let max_far = auto_lod.max_far_error.max(near_err + 0.4).max(base_far);
    let far_err = (base_far + (max_far - base_far) * t).clamp(near_err + 0.4, max_far);
    lod_settings.error_threshold = (near_err * 100.0).round() / 100.0;
    lod_settings.far_error_threshold = Some((far_err * 100.0).round() / 100.0);
}

#[allow(clippy::too_many_arguments)]
fn update_dynamic_render_scale(
    time: Res<Time>,
    diagnostics: Res<DiagnosticsStore>,
    vlm_status: Res<VlmStatus>,
    auto_lod: Res<AutoMeshletLod>,
    governor: Res<ScalabilityGovernor>,
    mut drs: ResMut<DynamicRenderScale>,
    mut resolution_cfg: ResMut<RenderResolutionConfig>,
    scaled_target: Option<Res<ScaledRenderTarget>>,
    mut images: ResMut<Assets<Image>>,
    mut hud_timer: ResMut<HudRefreshTimer>,
) {
    if !drs.enabled || drs.steps.len() <= 1 || vlm_status.uploading || scaled_target.is_none() {
        return;
    }

    let dt = time.delta_secs().clamp(0.0, 0.25);
    drs.cooldown_secs = (drs.cooldown_secs - dt).max(0.0);

    let Some(frame_ms_f64) = diagnostics
        .get(&FrameTimeDiagnosticsPlugin::FRAME_TIME)
        .and_then(|d| d.smoothed().or_else(|| d.value()))
    else {
        return;
    };
    let frame_ms = frame_ms_f64 as f32;
    if !(0.5..=250.0).contains(&frame_ms) {
        return;
    }

    if drs.ema_frame_ms <= 0.0 {
        drs.ema_frame_ms = frame_ms;
    } else {
        let alpha = (dt * 2.2).clamp(0.02, 0.35);
        drs.ema_frame_ms += (frame_ms - drs.ema_frame_ms) * alpha;
    }

    if drs.cooldown_secs > 0.0 {
        return;
    }

    let target_ms = 1000.0 / auto_lod.target_fps.max(24.0);

    // 第一级 AutoLOD 已充分放宽（或帧耗时跌破应急保护线）时再降分辨率阶梯
    let emergency_ms = (target_ms * 1.35).max(29.5);
    if drs.current_step > 0 {
        if drs.ema_frame_ms > emergency_ms {
            drs.down_pressure_secs += dt * 2.0;
            drs.up_headroom_secs = 0.0;
        } else if (governor.bottleneck == BottleneckKind::PixelBound
            || !auto_lod.enabled
            || auto_lod.current_scale >= 1.9)
            && drs.ema_frame_ms > target_ms * 1.12
        {
            drs.down_pressure_secs += dt;
            drs.up_headroom_secs = 0.0;
        } else {
            drs.down_pressure_secs = (drs.down_pressure_secs - dt * 1.5).max(0.0);
        }

        if drs.down_pressure_secs >= 1.2 {
            drs.current_step -= 1;
            let next_scale = drs.steps[drs.current_step];
            apply_render_scale(
                next_scale,
                &mut resolution_cfg,
                scaled_target.as_deref(),
                &mut images,
            );
            drs.down_pressure_secs = 0.0;
            drs.up_headroom_secs = 0.0;
            drs.cooldown_secs = 1.6;
            info!(
                "DRS 下调 3D 内部分辨率: {:.2}x ({}x{}) [ema={:.1}ms, step {}/{}]",
                resolution_cfg.scale,
                resolution_cfg.internal_size.x,
                resolution_cfg.internal_size.y,
                drs.ema_frame_ms,
                drs.current_step + 1,
                drs.steps.len(),
            );
            let d = hud_timer.0.duration();
            hud_timer.0.set_elapsed(d);
            return;
        }
    }

    if drs.current_step + 1 < drs.steps.len() {
        if drs.ema_frame_ms < target_ms * 0.85
            && (!auto_lod.enabled || auto_lod.current_scale <= 1.35)
        {
            drs.up_headroom_secs += dt;
        } else {
            drs.up_headroom_secs = (drs.up_headroom_secs - dt * 2.0).max(0.0);
        }

        if drs.up_headroom_secs >= 2.6 {
            drs.current_step += 1;
            let next_scale = drs.steps[drs.current_step];
            apply_render_scale(
                next_scale,
                &mut resolution_cfg,
                scaled_target.as_deref(),
                &mut images,
            );
            drs.down_pressure_secs = 0.0;
            drs.up_headroom_secs = 0.0;
            drs.cooldown_secs = 2.0;
            info!(
                "DRS 上调 3D 内部分辨率: {:.2}x ({}x{}) [ema={:.1}ms, step {}/{}]",
                resolution_cfg.scale,
                resolution_cfg.internal_size.x,
                resolution_cfg.internal_size.y,
                drs.ema_frame_ms,
                drs.current_step + 1,
                drs.steps.len(),
            );
            let d = hud_timer.0.duration();
            hud_timer.0.set_elapsed(d);
        }
    }
}

fn format_compact_count(count: usize) -> String {
    if count >= 1_000_000 {
        format!("{:.2}M", count as f64 / 1_000_000.0)
    } else if count >= 1_000 {
        format!("{:.1}K", count as f64 / 1_000.0)
    } else {
        count.to_string()
    }
}

#[derive(SystemParam)]
struct HudLightQueries<'w, 's> {
    dir_lights: Query<'w, 's, &'static DirectionalLight>,
    point_lights: Query<'w, 's, &'static PointLight>,
    spot_lights: Query<'w, 's, &'static SpotLight>,
    gi_volumes: Query<'w, 's, (), With<IrradianceVolume>>,
}

#[derive(SystemParam)]
struct HudGeometryQueries<'w, 's> {
    camera_query: Query<'w, 's, (&'static GlobalTransform, Option<&'static AoDebugView>), With<Camera3d>>,
    chunks: Query<'w, 's, &'static SceneChunk>,
    meshlet_entities: Query<'w, 's, &'static MeshletMesh3d>,
    mesh3d_entities: Query<
        'w,
        's,
        (
            &'static GlobalTransform,
            Option<&'static Mesh3dLodTris>,
            Option<&'static VisibilityRange>,
            Option<&'static InheritedVisibility>,
        ),
        (With<Mesh3d>, Without<HlodMeshTag>),
    >,
}

#[derive(SystemParam)]
struct HudStatusParams<'w> {
    resolution_cfg: Res<'w, RenderResolutionConfig>,
    drs: Res<'w, DynamicRenderScale>,
    scene_config: Res<'w, MeshletSceneConfig>,
    lod_settings: Res<'w, MeshletLodSettings>,
    auto_lod: Res<'w, AutoMeshletLod>,
    shadow_map: Res<'w, DirectionalLightShadowMap>,
    irradiance_config: Res<'w, IrradianceConfig>,
    material_pool: Res<'w, ChunkMaterialPool>,
    budget: Res<'w, MeshletBudgetTracker>,
    detail_budget: Res<'w, DetailBudgetTracker>,
    room_occlusion: Res<'w, RoomOcclusionConfig>,
    vlm_status: Res<'w, VlmStatus>,
    skybox_config: Res<'w, SkyboxConfig>,
    skybox_status: Res<'w, SkyboxStatus>,
    scalability: Res<'w, ResolvedScalability>,
    governor: Res<'w, ScalabilityGovernor>,
    hlod_status: Res<'w, HlodStatus>,
    progress: Res<'w, StreamProgressStatus>,
    motion: Res<'w, CameraMotionState>,
    speed_cfg: Res<'w, CameraSpeedConfig>,
    streaming_config: Res<'w, StreamingConfig>,
}

#[derive(SystemParam)]
struct HudProgressQueries<'w, 's> {
    base_fill: Query<
        'w,
        's,
        (&'static mut Node, &'static mut BackgroundColor),
        (With<HudBaseBarFill>, Without<HudDetailBarFill>),
    >,
    detail_fill: Query<
        'w,
        's,
        (&'static mut Node, &'static mut BackgroundColor),
        (With<HudDetailBarFill>, Without<HudBaseBarFill>),
    >,
    base_label: Query<
        'w,
        's,
        &'static mut Text,
        (
            With<HudBaseBarLabel>,
            Without<HudText>,
            Without<HudDetailBarLabel>,
        ),
    >,
    detail_label: Query<
        'w,
        's,
        &'static mut Text,
        (
            With<HudDetailBarLabel>,
            Without<HudText>,
            Without<HudBaseBarLabel>,
        ),
    >,
}

fn update_hud_text(
    time: Res<Time>,
    mut timer: ResMut<HudRefreshTimer>,
    diagnostics: Res<DiagnosticsStore>,
    status: HudStatusParams,
    stats_cache: Res<MeshletAssetStatsCache>,
    lights: HudLightQueries,
    geom: HudGeometryQueries,
    root_query: Query<&Visibility, With<HudRoot>>,
    mut hud_text: Query<
        &mut Text,
        (
            With<HudText>,
            Without<HudBaseBarLabel>,
            Without<HudDetailBarLabel>,
        ),
    >,
    mut progress_ui: HudProgressQueries,
) {
    let resolution_cfg = &status.resolution_cfg;
    let drs = &status.drs;
    let scene_config = &status.scene_config;
    let lod_settings = &status.lod_settings;
    let auto_lod = &status.auto_lod;
    let shadow_map = &status.shadow_map;
    let irradiance_config = &status.irradiance_config;
    let material_pool = &status.material_pool;
    let budget = &status.budget;
    let detail_budget = &status.detail_budget;
    let room_occlusion = &status.room_occlusion;
    let vlm_status = &status.vlm_status;
    let skybox_config = &status.skybox_config;
    let skybox_status = &status.skybox_status;
    let scalability = &status.scalability;
    let governor = &status.governor;
    let motion = &status.motion;
    let speed_cfg = &status.speed_cfg;
    // 面板隐藏时跳过统计计算，零额外开销
    if root_query
        .iter()
        .next()
        .is_some_and(|v| *v == Visibility::Hidden)
    {
        return;
    }

    if !timer.0.tick(time.delta()).just_finished() {
        return;
    }

    let Some(mut text) = hud_text.iter_mut().next() else {
        return;
    };

    // 1. FPS 与帧耗时
    let fps_diag = diagnostics.get(&FrameTimeDiagnosticsPlugin::FPS);
    let fps_cur = fps_diag.and_then(|d| d.value()).unwrap_or(0.0);
    let fps_avg = fps_diag.and_then(|d| d.smoothed()).unwrap_or(fps_cur);
    let frame_ms = diagnostics
        .get(&FrameTimeDiagnosticsPlugin::FRAME_TIME)
        .and_then(|d| d.smoothed().or_else(|| d.value()))
        .unwrap_or(0.0);

    // 2. 阴影状态统计
    let dir_total = lights.dir_lights.iter().count();
    let dir_shadow_count = lights
        .dir_lights
        .iter()
        .filter(|d| d.shadow_maps_enabled)
        .count();
    let shadow_line = if scene_config.shadows_enabled && dir_shadow_count > 0 {
        format!(
            "Shadow: ON {}px {} @ {:.0}m ({} casc) | Foliage: {}",
            shadow_map.size,
            scene_config.shadow_filter_label,
            scene_config.shadow_distance,
            scene_config.effective_shadow_cascades,
            if scene_config.foliage_shadows {
                "ON"
            } else {
                "OFF"
            }
        )
    } else {
        "Shadow: OFF (Irradiance GI only)".to_string()
    };

    // 3. 光源状态统计（实时局部光激活数 vs 场景总数）
    let mut local_total = 0usize;
    let mut local_active = 0usize;
    for pt in &lights.point_lights {
        local_total += 1;
        if pt.intensity > 0.01 {
            local_active += 1;
        }
    }
    for sp in &lights.spot_lights {
        local_total += 1;
        if sp.intensity > 0.01 {
            local_active += 1;
        }
    }
    let gi_state = if lights.gi_volumes.is_empty() {
        format!("OFF ({:.2})", irradiance_config.intensity)
    } else {
        format!("ON ({:.2}, {}v)", irradiance_config.intensity, lights.gi_volumes.iter().count())
    };

    // 4. Chunk 流送与 Meshlet 统计
    let mut chunk_total = 0usize;
    let mut chunk_loaded = 0usize;
    let mut tier_l = 0usize;
    let mut tier_a = 0usize;
    let mut tier_p = 0usize;
    let mut tier_s = 0usize;
    let mut tier_f = 0usize;
    for ch in &geom.chunks {
        chunk_total += 1;
        if ch.loaded {
            chunk_loaded += 1;
            match ch.tier {
                StreamTier::Landmark => tier_l += 1,
                StreamTier::Architecture => tier_a += 1,
                StreamTier::Prop => tier_p += 1,
                StreamTier::Small => tier_s += 1,
                StreamTier::FoliageFar | StreamTier::FoliageNear => tier_f += 1,
            }
        }
    }

    let mut meshlet_inst_count = 0usize;
    let mut total_clusters = 0usize;
    let mut total_meshlet_pool_tris = 0usize;
    for m3d in &geom.meshlet_entities {
        meshlet_inst_count += 1;
        if let Some(&(clusters, tris)) = stats_cache.0.get(&m3d.0.id()) {
            total_clusters += clusters;
            total_meshlet_pool_tris += tris;
        }
    }

    // 5. Mesh3d LOD 可见多边形统计（结合相机与 VisibilityRange 估算当前激活 LOD 面数）
    let mut cam_pos = None;
    let mut debug_view = AoDebugView::Lit;
    if let Some((tf, dbg_opt)) = geom.camera_query.iter().next() {
        cam_pos = Some(tf.translation());
        if let Some(dbg) = dbg_opt {
            debug_view = *dbg;
        }
    }
    let debug_view_label = debug_view.label();
    let mut mesh3d_total_entities = 0usize;
    let mut mesh3d_visible_entities = 0usize;
    let mut mesh3d_visible_tris = 0usize;
    for (tf, lod_tris_opt, vis_range_opt, inherited_vis_opt) in &geom.mesh3d_entities {
        mesh3d_total_entities += 1;
        if inherited_vis_opt.is_some_and(|v| !v.get()) {
            continue;
        }
        let in_range = match (cam_pos, vis_range_opt) {
            (Some(cp), Some(vr)) => {
                let d = cp.distance(tf.translation());
                d >= vr.start_margin.start && d <= vr.end_margin.end
            }
            _ => true,
        };
        if !in_range {
            continue;
        }
        mesh3d_visible_entities += 1;
        if let Some(lod_tris) = lod_tris_opt {
            mesh3d_visible_tris += lod_tris.0;
        }
    }

    let total_poly_estimate = total_meshlet_pool_tris + mesh3d_visible_tris + status.hlod_status.active_hlod_tris;

    let sky_state = if skybox_status.visible {
        format!(
            "ON (env {:.0} | {})",
            skybox_config.env_intensity, skybox_status.mode_label
        )
    } else {
        format!(
            "OFF (env {:.0} | {})",
            skybox_config.env_intensity, skybox_status.mode_label
        )
    };

    let zone_tag = match (&vlm_status.active_zone_id, vlm_status.zone_count) {
        (Some(id), n) if n > 0 => format!(" | Zone {id} ({n})"),
        _ => String::new(),
    };
    let dir_tag = if vlm_status.has_directional_gradient {
        format!(
            " [DirGI<={:.0}m {}]",
            vlm_status.dir_gi_max_distance, vlm_status.vlm_quality_label
        )
    } else if vlm_status.dual_axis_max_distance > 0.01 {
        format!(
            " [Dual<={:.0}m {}]",
            vlm_status.dual_axis_max_distance, vlm_status.vlm_quality_label
        )
    } else {
        " [Fast]".to_string()
    };
    let vlm_state = if vlm_status.loaded {
        if vlm_status.shadow_used_tiles > 0 {
            format!(
                "{} (GI {} {:.0}cm | Shd {} {:.1}cm {}L, {:.2}x){dir_tag}{zone_tag}",
                if vlm_status.enabled { "ON" } else { "OFF" },
                format_compact_count(vlm_status.used_tiles as usize),
                vlm_status.texel_size_cm,
                format_compact_count(vlm_status.shadow_used_tiles as usize),
                vlm_status.shadow_texel_size_cm,
                vlm_status.shadow_atlas_layers,
                vlm_status.intensity,
            )
        } else {
            format!(
                "{} ({} tiles, {}x{}, {:.0}cm, {:.2}x){dir_tag}{zone_tag}",
                if vlm_status.enabled { "ON" } else { "OFF" },
                format_compact_count(vlm_status.used_tiles as usize),
                vlm_status.atlas_size.x,
                vlm_status.atlas_size.y,
                vlm_status.texel_size_cm,
                vlm_status.intensity,
            )
        }
    } else if scene_config.vlm_active {
        "Loading...".to_string()
    } else {
        "None".to_string()
    };

    let view_legend = match debug_view {
        AoDebugView::MeshletClusters => {
            "\nCluster View: Random color per Meshlet cluster (Mesh3d = dark gray)"
        }
        AoDebugView::MeshletTriangleDensity => {
            "\nTri Area: <=0.25px2 Magenta | 1px2 Red | 4px2 Yellow | 16px2 Green | 64+px2 Blue"
        }
        AoDebugView::VlmIrradiance => {
            "\nVLM GI View: Baked static diffuse irradiance (Magenta = uncovered hole)"
        }
        AoDebugView::VlmSunShadowMask => {
            "\nVLM Sun Shadow: Warm/Cool Gray = sparse fine shadow / coarse GI fallback | Cyan = char shadow"
        }
        AoDebugView::VlmTiles => {
            "\nVLM Tiles: Colored 8x8 SpatialHash tiles + texel checker (Magenta = hole)"
        }
        AoDebugView::VlmDirectionalGi => {
            "\nVLM Dir GI: v3 Rgb10a2 gradient normal-mapped GI (Blue = v1/v2 fallback | Magenta = hole)"
        }
        _ => "",
    };

    let drs_tag = if drs.enabled && drs.steps.len() > 1 {
        format!(" DRS {}/{}", drs.current_step + 1, drs.steps.len())
    } else {
        String::new()
    };
    let res_label = if resolution_cfg.fixed_internal_size.is_some() && resolution_cfg.scale >= 0.999
    {
        format!(
            "{}x{} -> {}x{} (fixed{})",
            resolution_cfg.internal_size.x,
            resolution_cfg.internal_size.y,
            resolution_cfg.output_size.x,
            resolution_cfg.output_size.y,
            drs_tag,
        )
    } else if resolution_cfg.internal_size != resolution_cfg.output_size
        || resolution_cfg.scale < 0.999
    {
        format!(
            "{}x{} -> {}x{} ({:.2}x{})",
            resolution_cfg.internal_size.x,
            resolution_cfg.internal_size.y,
            resolution_cfg.output_size.x,
            resolution_cfg.output_size.y,
            resolution_cfg.scale,
            drs_tag,
        )
    } else {
        format!(
            "{}x{} (1.00x{})",
            resolution_cfg.output_size.x, resolution_cfg.output_size.y, drs_tag
        )
    };

    let lod_params = lod_settings.perspective_gpu_params();
    let meshlet_lod_label = if lod_params[1] > lod_params[0] + 0.001 {
        format!(
            "LOD: {:.2}->{:.2}px ({:.0}-{:.0}m)",
            lod_params[0], lod_params[1], lod_params[2], lod_params[3]
        )
    } else if resolution_cfg.scale < 0.999 {
        format!(
            "LOD: {:.2}px (~{:.1}px disp)",
            lod_params[0],
            lod_params[0] / resolution_cfg.scale
        )
    } else {
        format!("LOD: {:.2}px", lod_params[0])
    };

    let budget_tag = if detail_budget.total_tier_entities > 0 {
        format!(
            " | Base: {:.0}/{:.0}MB | Detail: {}/{} ({:.0}/{:.0}MB)",
            budget.resident_bytes as f64 / (1024.0 * 1024.0),
            budget.budget_bytes as f64 / (1024.0 * 1024.0),
            detail_budget.active_detail_entities,
            detail_budget.total_tier_entities,
            detail_budget.resident_bytes as f64 / (1024.0 * 1024.0),
            detail_budget.budget_bytes as f64 / (1024.0 * 1024.0),
        )
    } else if budget.budget_bytes > 0 {
        format!(
            " | Budget: {:.0}/{:.0} MB",
            budget.resident_bytes as f64 / (1024.0 * 1024.0),
            budget.budget_bytes as f64 / (1024.0 * 1024.0),
        )
    } else {
        String::new()
    };

    let room_tag = match &room_occlusion.active_room {
        Some(room_name) => format!(" | Room: {} (occ {}ch)", room_name, room_occlusion.occluded_chunk_count),
        None if room_occlusion.occluded_chunk_count > 0 => {
            format!(" | Occ: {}c", room_occlusion.occluded_chunk_count)
        }
        None => String::new(),
    };

    let auto_lod_tag = if auto_lod.enabled {
        format!("AutoLOD: ON ({:.0}fps)", auto_lod.target_fps)
    } else {
        "AutoLOD: OFF".to_string()
    };

    let hlod_tag = if status.hlod_status.total_clusters > 0 {
        format!(
            " | HLOD: {}/{} ({} tris)",
            status.hlod_status.active_hlod_clusters,
            status.hlod_status.total_clusters,
            format_compact_count(status.hlod_status.active_hlod_tris),
        )
    } else {
        String::new()
    };

    let (m3d_l, m3d_u, m3d_e, m3d_d) = budget.m3d_telemetry.counts(time.elapsed_secs_f64());
    let m3d_cap_flag = if status.progress.m3d_blocked {
        " [CAP]"
    } else {
        ""
    };
    let m3d_budget_tag = if budget.max_mesh3d_tris > 0 {
        format!(
            " | M3D act: {}/{} (res {}) | M3D/m: L{} U{} E{} D{}{}",
            format_compact_count(budget.active_mesh3d_tris),
            format_compact_count(budget.max_mesh3d_tris),
            format_compact_count(budget.resident_mesh3d_tris),
            m3d_l,
            m3d_u,
            m3d_e,
            m3d_d,
            m3d_cap_flag,
        )
    } else {
        format!(" | M3D/m: L{} U{} E{} D{}", m3d_l, m3d_u, m3d_e, m3d_d)
    };

    let prog = &status.progress;
    let base_pct = if prog.base_total_chunks > 0 {
        (prog.base_ready_chunks as f32 / prog.base_total_chunks as f32 * 100.0).clamp(0.0, 100.0)
    } else if prog.base_total_meshlets > 0 {
        (prog.base_spawned_meshlets as f32 / prog.base_total_meshlets as f32 * 100.0)
            .clamp(0.0, 100.0)
    } else {
        100.0
    };
    let base_color = if prog.base_blocked_chunks > 0 && base_pct < 99.9 {
        Color::srgb(0.97, 0.44, 0.44)
    } else if base_pct < 99.9 {
        Color::srgb(0.98, 0.80, 0.08)
    } else {
        Color::srgb(0.29, 0.87, 0.50)
    };
    for (mut node, mut bg) in &mut progress_ui.base_fill {
        node.width = Val::Percent(base_pct);
        *bg = BackgroundColor(base_color);
    }
    let area_disp = if prog.area_label.is_empty() {
        "nearby"
    } else {
        prog.area_label.as_str()
    };
    let blk_tag = if prog.base_blocked_chunks > 0 {
        format!(" [BLK {}]", prog.base_blocked_chunks)
    } else {
        String::new()
    };
    let m3d_bar_tag = if prog.m3d_blocked { " [M3D CAP]" } else { "" };
    for mut lbl in &mut progress_ui.base_label {
        lbl.0 = format!(
            "Area {} [Base]: {}/{} ch | ml {}/{} ({:.0}%){}{}",
            area_disp,
            prog.base_ready_chunks,
            prog.base_total_chunks,
            prog.base_spawned_meshlets,
            prog.base_total_meshlets,
            base_pct,
            blk_tag,
            m3d_bar_tag,
        );
    }

    let detail_pct = if prog.detail_near_eligible > 0 {
        (prog.detail_near_active as f32 / prog.detail_near_eligible as f32 * 100.0)
            .clamp(0.0, 100.0)
    } else {
        100.0
    };
    let detail_color = if detail_pct >= 95.0 {
        Color::srgb(0.29, 0.87, 0.50)
    } else if detail_pct >= 40.0 {
        Color::srgb(0.98, 0.80, 0.08)
    } else {
        Color::srgb(0.98, 0.57, 0.24)
    };
    for (mut node, mut bg) in &mut progress_ui.detail_fill {
        node.width = Val::Percent(detail_pct);
        *bg = BackgroundColor(detail_color);
    }
    let detail_pool_full = detail_budget.budget_enabled
        && detail_budget.budget_bytes > 0
        && detail_budget.resident_bytes.saturating_mul(100)
            >= detail_budget.budget_bytes.saturating_mul(99);
    let pool_tag = if detail_pool_full { " [POOL FULL]" } else { "" };
    let stop_tag = if status.streaming_config.detail_sla_burst {
        format!("{:.1}s/4.0s", motion.stationary_secs.min(4.0))
    } else {
        format!("{:.1}s [No 4s]", motion.stationary_secs)
    };
    for mut lbl in &mut progress_ui.detail_label {
        lbl.0 = format!(
            "Detail (near): {}/{} ({:.0}%) | stop: {}{}",
            prog.detail_near_active,
            prog.detail_near_eligible,
            detail_pct,
            stop_tag,
            pool_tag,
        );
    }

    let profile_tag = format!(
        " | Profile: {}/{} | Gov: {}",
        scalability.effective_quality.label(),
        scalability.scene_scale.label(),
        governor.bottleneck.short_label(),
    );

    let speed_tag = format!(" | Speed: {:.1}m/s [{}]", motion.speed_mps, speed_cfg.label());

    text.0 = format!(
        "FPS: {:.1} (avg {:.1}) | Frame: {:.1} ms | Res: {} | View: {}{}\n\
         {} | VLM: {}\n\
         Lights: Dir {} (Shadow {}) | Local {}/{} | GI: {} | Sky: {}\n\
         Chunks: {}/{} (L{}/A{}/P{}/S{}/F{}){} | Mats: {}+{}/{} ({} tex) | Meshlet: {} inst, {} clusters ({} pool tris){} | {} | {}\n\
         Mesh3d LOD: {}/{} visible ({} tris){}{} | Total Pool Tris: {}{}\n\
         [F3] HUD  [F4] View  [V] VLM  [G] VLMQ  [; / '] VLM±  [Space] GI  [[ / ]] GI±  [B] Sky  [- / =] Env±  [L] AutoLOD  [, / .] LOD-/+ (Shift=Far)  [R] DRS  [C] Speed  [U] 4sLimit{}",
        fps_cur,
        fps_avg,
        frame_ms,
        res_label,
        debug_view_label,
        profile_tag,
        shadow_line,
        vlm_state,
        dir_total,
        dir_shadow_count,
        local_active,
        local_total,
        gi_state,
        sky_state,
        chunk_loaded,
        chunk_total,
        tier_l,
        tier_a,
        tier_p,
        tier_s,
        tier_f,
        room_tag,
        material_pool.active_material_count(),
        material_pool.active_far_material_count(),
        material_pool.total_material_specs(),
        material_pool.active_texture_count(),
        meshlet_inst_count,
        format_compact_count(total_clusters),
        format_compact_count(total_meshlet_pool_tris),
        budget_tag,
        meshlet_lod_label,
        auto_lod_tag,
        mesh3d_visible_entities,
        mesh3d_total_entities,
        format_compact_count(mesh3d_visible_tris),
        m3d_budget_tag,
        hlod_tag,
        format_compact_count(total_poly_estimate),
        speed_tag,
        view_legend,
    );
}
