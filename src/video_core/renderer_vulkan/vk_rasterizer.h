// SPDX-FileCopyrightText: Copyright 2024 shadPS4 Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <array>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "common/recursive_lock.h"
#include "common/shared_first_mutex.h"
#include "video_core/buffer_cache/buffer_cache.h"
#include "video_core/page_manager.h"
#include "video_core/renderer_vulkan/vk_pipeline_cache.h"
#include "video_core/texture_cache/texture_cache.h"

namespace AmdGpu {
struct Liverpool;
}

namespace Core {
class MemoryManager;
}

namespace Vulkan {

class Scheduler;
class RenderState;
class GraphicsPipeline;

class Rasterizer {
public:
    explicit Rasterizer(const Instance& instance, Scheduler& scheduler,
                        AmdGpu::Liverpool* liverpool);
    ~Rasterizer();

    [[nodiscard]] Scheduler& GetScheduler() noexcept {
        return scheduler;
    }

    [[nodiscard]] VideoCore::BufferCache& GetBufferCache() noexcept {
        return buffer_cache;
    }

    [[nodiscard]] VideoCore::TextureCache& GetTextureCache() noexcept {
        return texture_cache;
    }

    // TEMPORARY DIAGNOSTIC: sample the scene targets once the frame is complete. Reading them
    // when they are bound as textures happens before they are rendered, so it can only see the
    // previous frame or nothing at all.
    void DumpSceneTargets();

    void Draw(bool is_indexed, u32 index_offset = 0);
    void DrawIndirect(bool is_indexed, VAddr arg_address, u32 offset, u32 size, u32 max_count,
                      VAddr count_address);

    void DispatchDirect();
    void DispatchIndirect(VAddr address, u32 offset, u32 size);

    void ScopeMarkerBegin(const std::string_view& str, bool from_guest = false);
    void ScopeMarkerEnd(bool from_guest = false);
    void ScopedMarkerInsert(const std::string_view& str, bool from_guest = false);
    void ScopedMarkerInsertColor(const std::string_view& str, const u32 color,
                                 bool from_guest = false);

    void FillBuffer(VAddr address, u32 num_bytes, u32 value, bool is_gds);
    void CopyBuffer(VAddr dst, VAddr src, u32 num_bytes, bool dst_gds, bool src_gds);
    u32 ReadDataFromGds(u32 gsd_offset);
    bool InvalidateMemory(VAddr addr, u64 size);
    bool ReadMemory(VAddr addr, u64 size);
    void ProcessDownloadImages();
    bool IsMapped(VAddr addr, u64 size);
    void MapMemory(VAddr addr, u64 size);
    void UnmapMemory(VAddr addr, u64 size);

    void CpSync();
    u64 Flush();
    void Finish();
    void OnSubmit();

    PipelineCache& GetPipelineCache() {
        return pipeline_cache;
    }

    template <typename Func>
    void ForEachMappedRangeInRange(VAddr addr, u64 size, Func&& func) {
        const auto range = decltype(mapped_ranges)::interval_type::right_open(addr, addr + size);
        Common::RecursiveSharedLock lock{mapped_ranges_mutex};
        for (const auto& mapped_range : (mapped_ranges & range)) {
            func(mapped_range);
        }
    }

private:
    void LogTargetMap(VideoCore::Image& image, u32 which, u32 sample);
    // Read a few points of the scene target back after a single draw and report the draw when any
    // of them changed. The layer that stops at the game's window is drawn late in the frame, and
    // every shader that could plausibly carry it has been ruled out by scaling it and looking, so
    // the only reliable way left to name it is to see which draw actually puts its colour there.
    void WatchScenePixels(u64 seq, u64 vs_hash, u64 fs_hash);
    void RecordGuestWindow(u32 scissor_width, u32 scissor_height);
    float PresentationScale() const;
    void ApplyPresentationScale(VideoCore::TextureCache::ImageDesc& desc,
                                bool samples_upscaled = false) const;
    void PrepareRenderState(const GraphicsPipeline* pipeline);
    RenderState BeginRendering(const GraphicsPipeline* pipeline);
    void Resolve();
    void DepthStencilCopy(bool is_depth, bool is_stencil);
    void EliminateFastClear();

    void UpdateDynamicState(const GraphicsPipeline* pipeline, bool is_indexed) const;
    void UpdateViewportScissorState(const GraphicsPipeline* pipeline) const;
    void UpdateDepthStencilState() const;
    void UpdatePrimitiveState(bool is_indexed) const;
    void UpdateRasterizationState() const;
    void UpdateColorBlendingState(const GraphicsPipeline* pipeline) const;

    bool FilterDraw();

    void BindBuffers(const Shader::Info& stage, Shader::Backend::Bindings& binding,
                     Shader::PushData& push_data);
    void BindTextures(const Shader::Info& stage, Shader::Backend::Bindings& binding);
    bool BindResources(const Pipeline* pipeline);

    void ResetBindings() {
        for (auto& image_id : bound_images) {
            texture_cache.GetImage(image_id).binding = {};
        }
        bound_images.clear();
    }

    bool IsComputeMetaClear(const Pipeline* pipeline);
    bool IsComputeImageCopy(const Pipeline* pipeline);
    bool IsComputeImageClear(const Pipeline* pipeline);

private:
    friend class VideoCore::BufferCache;

    const Instance& instance;
    Scheduler& scheduler;
    VideoCore::PageManager page_manager;
    VideoCore::BufferCache buffer_cache;
    VideoCore::TextureCache texture_cache;
    AmdGpu::Liverpool* liverpool;
    Core::MemoryManager* memory;
    boost::icl::interval_set<VAddr> mapped_ranges;
    Common::SharedFirstMutex mapped_ranges_mutex;
    PipelineCache pipeline_cache;

    using RenderTargetInfo = std::pair<VideoCore::ImageId, VideoCore::TextureCache::ImageDesc>;
    std::array<RenderTargetInfo, AmdGpu::NUM_COLOR_BUFFERS> cb_descs;
    std::pair<VideoCore::ImageId, VideoCore::TextureCache::ImageDesc> db_desc;
    // State of the per-draw pixel watch: how many draws are still watched in this frame and, per
    // target, the last reading, so the scene and the composition targets can be compared
    // independently.
    u32 pixel_watch_left{};
    std::unordered_map<u64, std::array<float, 12>> pixel_watch_prev;
    // Draw indices used to tie the shadow-screen layer to the live stage light drawn just before
    // it: the same shader also renders the character's shadow in the avatar room, and that one
    // must keep the layout the game wrote.
    u64 draw_counter{};
    u64 stage_light_seq{};
    boost::container::static_vector<vk::DescriptorImageInfo, Shader::NUM_IMAGES> image_infos;
    boost::container::static_vector<vk::DescriptorBufferInfo, Shader::NUM_BUFFERS> buffer_infos;
    boost::container::static_vector<VideoCore::ImageId, Shader::NUM_IMAGES> bound_images;

    u32 set_write_index{};
    Pipeline::DescriptorWrites set_writes;
    Pipeline::BufferBarriers buffer_barriers;
    Shader::PushData push_data;

    using BufferBindingInfo = std::tuple<VideoCore::BufferId, AmdGpu::Buffer, u64>;
    boost::container::static_vector<BufferBindingInfo, Shader::NUM_BUFFERS> buffer_bindings;
    using ImageBindingInfo = std::pair<VideoCore::ImageId, VideoCore::TextureCache::ImageDesc>;
    boost::container::static_vector<ImageBindingInfo, Shader::NUM_IMAGES> image_bindings;
    // Extent of every image the current draw bound, as text, so a pass can be reported together
    // with what it reads. The descriptor the sampling path resolves is the only place the size a
    // layer was authored at is still visible once the target it renders into was enlarged.
    std::string draw_reads;
    bool fault_process_pending{};
    bool attachment_feedback_loop{};

    // VideoOut output auto-fit: the render area and the scissor of every pass drawing
    // into a registered VideoOut surface are kept at the surface extent, so a stale
    // attachment or scissor register cannot crop the frame to the top-left corner.
    // Without a resolution patch the surface matches the game's window and this has no
    // effect. The remaining fields are observations used by the diagnostics.
    mutable u16 vo_surface_width{};
    mutable u16 vo_surface_height{};
    // True when the pass still clips to a window smaller than the surface, with the
    // ratio between the two.
    mutable bool output_upscaled{};
    mutable float vo_fit_x{1.0f};
    mutable float vo_fit_y{1.0f};
    // Ratio last observed on a pass that still clips to the game's original window.
    // It reveals the window the geometry of every output pass is built for, including
    // the passes whose own scissor registers were already updated to the full surface.
    float vo_known_fit_x{1.0f};
    float vo_known_fit_y{1.0f};
    // The window the game's own passes clip to, which is what its geometry is laid out
    // for. The ratio between it and the output surface is the scale a resolution patch
    // left the offscreen targets missing, and it is one when no patch is active.
    u32 guest_window_width{};
    u32 guest_window_height{};
    // Ratio applied to the current pass because it renders into an offscreen target that
    // was enlarged to the presentation scale.
    mutable float rt_fit_x{1.0f};
    mutable float rt_fit_y{1.0f};
    // Extent that target was enlarged to, used to tell whether the pass viewport already
    // covers it and must not be stretched again.
    mutable u32 rt_fit_width{};
    mutable u32 rt_fit_height{};
    // Offscreen targets that are rendered at the presentation scale, keyed by guest
    // address and holding the extent they were enlarged to. Shaders sampling them
    // describe the original size, so the sampling path has to look the image up at the
    // enlarged extent instead, or it would resolve a second image over the same memory.
    std::unordered_map<VAddr, std::pair<u32, u32>> upscaled_targets;
    // Every address a pass samples while it renders into it, i.e. an in-place blit. Enlarging
    // one turns the identity copy into a scaling copy that reads the pixels it just wrote, so
    // once an address is seen used this way it is never enlarged. Learned from the passes seen,
    // so a target is protected from the frame after the in-place pass is first observed.
    std::unordered_set<VAddr> in_place_targets;
    // Set while the current draw renders into a registered VideoOut surface, used to
    // scope the output-composition diagnostics.
    mutable bool vo_pass{};
    // Set while the current draw presents an offscreen target that was rendered at the
    // presentation scale. Its contents are already at the full size, so it must not
    // receive the window-to-surface ratio the other output passes need.
    mutable bool presents_upscaled{};
    // Set for the layers whose vertex program builds its clip position from the window
    // size it reads back from a constant buffer instead of from the vertex positions.
    // That buffer already holds the enlarged surface while the glyph coordinates stay
    // laid out for the original window, so the pass viewport claims to cover the surface
    // even though the geometry only reaches its top-left quarter. The coverage test
    // cannot tell it apart from a pass a resolution patch converted, so these layers take
    // the window-to-surface ratio unconditionally.
    mutable bool text_layer_upscale{};
};

} // namespace Vulkan
