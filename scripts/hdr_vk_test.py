"""HDR10 proof of concept for Linux: a Vulkan HDR10 (PQ, BT.2020) swapchain on Wayland showing brightness patches.

Patches (left to right): 100, 203 (SDR white), 400, 600, 1000, 4000 nits, on a 2-nit background. On a working HDR
path the 400/600 patches look clearly brighter than 203, and 1000/4000 match 600 (your OLED's ~600-nit peak).
On an SDR path (no HDR) everything from 203 up looks the same white.
Esc or q closes. Run: .venv/bin/python scripts/hdr_vk_test.py
"""
from __future__ import annotations

import ctypes
import os
import sys

os.environ.setdefault("PYGLFW_LIBRARY_VARIANT", "wayland")
import glfw  # noqa: E402
import numpy as np  # noqa: E402
import vulkan as vk  # noqa: E402

W, H = 1600, 900
NITS = [100, 203, 400, 600, 1000, 4000]
BG_NITS = 2.0

M1, M2 = 2610 / 16384, 2523 / 4096 * 128
C1, C2, C3 = 3424 / 4096, 2413 / 4096 * 32, 2392 / 4096 * 32


def pq(nits: float) -> float:
    y = (nits / 10000.0) ** M1
    return ((C1 + C2 * y) / (1 + C3 * y)) ** M2


def pattern(w: int, h: int) -> np.ndarray:
    """uint32 HxW of A2B10G10R10 (R low bits), grey patches in PQ with clear labels."""
    import cv2
    code = np.full((h, w), round(pq(BG_NITS) * 1023), np.uint32)
    label_mask = np.zeros((h, w), np.uint8)
    n = len(NITS)
    pw = int(w * 0.12)
    gap = (w - n * pw) // (n + 1)
    x = gap
    for i, nits in enumerate(NITS):
        code[h // 4: 3 * h // 4, x: x + pw] = round(pq(nits) * 1023)
        tag = f"#{i+1}: {nits}" + (" (SDR)" if nits == 203 else " nits")
        cv2.putText(label_mask, tag, (x + 6, 3 * h // 4 + 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, 255, 2, cv2.LINE_AA)
        x += pw + gap
    cv2.putText(label_mask, "Vulkan HDR10 Test - Compare #3 (400) & #4 (600) vs #2 (203 SDR White) - Press ESC to close",
                (gap, h // 4 - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.78, 255, 2, cv2.LINE_AA)
    code[label_mask > 128] = round(pq(180) * 1023)
    return code | (code << 10) | (code << 20) | np.uint32(3 << 30)


def main() -> int:
    if not glfw.init():
        print("glfw init failed")
        return 1
    glfw.window_hint(glfw.CLIENT_API, glfw.NO_API)
    win = glfw.create_window(W, H, "SmoovPlay HDR10 test", None, None)
    exts = list(glfw.get_required_instance_extensions()) + ["VK_EXT_swapchain_colorspace"]
    app = vk.VkApplicationInfo(pApplicationName="hdrtest", apiVersion=vk.VK_MAKE_VERSION(1, 3, 0))
    inst = vk.vkCreateInstance(vk.VkInstanceCreateInfo(pApplicationInfo=app, ppEnabledExtensionNames=exts), None)
    surf_ptr = ctypes.c_void_p(0)
    err = glfw.create_window_surface(int(vk.ffi.cast("uintptr_t", inst)), win, None, ctypes.byref(surf_ptr))
    if err:
        print("surface failed", err)
        return 1
    surface = vk.ffi.cast("VkSurfaceKHR", surf_ptr.value)

    get_formats = vk.vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceSurfaceFormatsKHR")
    get_caps = vk.vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR")
    get_support = vk.vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceSurfaceSupportKHR")
    phys = None
    for p in vk.vkEnumeratePhysicalDevices(inst):
        if "NVIDIA" in vk.vkGetPhysicalDeviceProperties(p).deviceName:
            phys = p
    qf = next(i for i, q in enumerate(vk.vkGetPhysicalDeviceQueueFamilyProperties(phys))
              if q.queueFlags & vk.VK_QUEUE_GRAPHICS_BIT and get_support(phys, i, surface))
    formats = get_formats(phys, surface)
    print("surface formats:", sorted({(f.format, f.colorSpace) for f in formats}))
    want = [f for f in formats if f.colorSpace == vk.VK_COLOR_SPACE_HDR10_ST2084_EXT
            and f.format in (vk.VK_FORMAT_A2B10G10R10_UNORM_PACK32, vk.VK_FORMAT_A2R10G10B10_UNORM_PACK32)]
    if not want:
        print("NO HDR10 surface format offered: HDR output won't work this way")
        return 2
    fmt = min(want, key=lambda f: f.format != vk.VK_FORMAT_A2B10G10R10_UNORM_PACK32)
    print("using format", fmt.format, "colour space HDR10_ST2084")

    dev_exts = ["VK_KHR_swapchain"]
    has_meta = any(e.extensionName == "VK_EXT_hdr_metadata" for e in vk.vkEnumerateDeviceExtensionProperties(phys, None))
    if has_meta:
        dev_exts.append("VK_EXT_hdr_metadata")
    qci = vk.VkDeviceQueueCreateInfo(queueFamilyIndex=qf, queueCount=1, pQueuePriorities=[1.0])
    dev = vk.vkCreateDevice(phys, vk.VkDeviceCreateInfo(pQueueCreateInfos=[qci], ppEnabledExtensionNames=dev_exts), None)
    queue = vk.vkGetDeviceQueue(dev, qf, 0)
    create_sc = vk.vkGetDeviceProcAddr(dev, "vkCreateSwapchainKHR")
    get_imgs = vk.vkGetDeviceProcAddr(dev, "vkGetSwapchainImagesKHR")
    acquire = vk.vkGetDeviceProcAddr(dev, "vkAcquireNextImageKHR")
    present = vk.vkGetDeviceProcAddr(dev, "vkQueuePresentKHR")

    caps = get_caps(phys, surface)
    ext = caps.currentExtent
    w, h = (ext.width, ext.height) if ext.width != 0xFFFFFFFF else glfw.get_framebuffer_size(win)
    sc = create_sc(dev, vk.VkSwapchainCreateInfoKHR(
        surface=surface, minImageCount=max(2, caps.minImageCount), imageFormat=fmt.format,
        imageColorSpace=fmt.colorSpace, imageExtent=vk.VkExtent2D(w, h), imageArrayLayers=1,
        imageUsage=vk.VK_IMAGE_USAGE_TRANSFER_DST_BIT, imageSharingMode=vk.VK_SHARING_MODE_EXCLUSIVE,
        preTransform=caps.currentTransform, compositeAlpha=vk.VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        presentMode=vk.VK_PRESENT_MODE_FIFO_KHR, clipped=True), None)
    images = get_imgs(dev, sc)
    if has_meta:
        set_meta = vk.vkGetDeviceProcAddr(dev, "vkSetHdrMetadataEXT")
        xy = vk.VkXYColorEXT
        md = vk.VkHdrMetadataEXT(displayPrimaryRed=xy(0.708, 0.292), displayPrimaryGreen=xy(0.170, 0.797),
                                 displayPrimaryBlue=xy(0.131, 0.046), whitePoint=xy(0.3127, 0.3290),
                                 maxLuminance=1000.0, minLuminance=0.0001, maxContentLightLevel=1000.0,
                                 maxFrameAverageLightLevel=400.0)
        set_meta(dev, 1, [sc], [md])

    data = pattern(w, h)
    if fmt.format == vk.VK_FORMAT_A2R10G10B10_UNORM_PACK32:
        pass  # grey: R = G = B, so the channel order doesn't matter
    size = data.nbytes
    buf = vk.vkCreateBuffer(dev, vk.VkBufferCreateInfo(size=size, usage=vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                                       sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE), None)
    req = vk.vkGetBufferMemoryRequirements(dev, buf)
    mp = vk.vkGetPhysicalDeviceMemoryProperties(phys)
    want_flags = vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
    mt = next(i for i in range(mp.memoryTypeCount)
              if req.memoryTypeBits & (1 << i) and (mp.memoryTypes[i].propertyFlags & want_flags) == want_flags)
    mem = vk.vkAllocateMemory(dev, vk.VkMemoryAllocateInfo(allocationSize=req.size, memoryTypeIndex=mt), None)
    vk.vkBindBufferMemory(dev, buf, mem, 0)
    ptr = vk.vkMapMemory(dev, mem, 0, size, 0)
    vk.ffi.memmove(ptr, data.tobytes(), size)
    vk.vkUnmapMemory(dev, mem)

    pool = vk.vkCreateCommandPool(dev, vk.VkCommandPoolCreateInfo(queueFamilyIndex=qf), None)
    cmds = vk.vkAllocateCommandBuffers(dev, vk.VkCommandBufferAllocateInfo(
        commandPool=pool, level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY, commandBufferCount=len(images)))
    rng = vk.VkImageSubresourceRange(aspectMask=vk.VK_IMAGE_ASPECT_COLOR_BIT, levelCount=1, layerCount=1)
    for cb, img in zip(cmds, images):
        vk.vkBeginCommandBuffer(cb, vk.VkCommandBufferBeginInfo())
        to_dst = vk.VkImageMemoryBarrier(srcAccessMask=0, dstAccessMask=vk.VK_ACCESS_TRANSFER_WRITE_BIT,
                                         oldLayout=vk.VK_IMAGE_LAYOUT_UNDEFINED,
                                         newLayout=vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                         srcQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
                                         dstQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED, image=img,
                                         subresourceRange=rng)
        vk.vkCmdPipelineBarrier(cb, vk.VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, vk.VK_PIPELINE_STAGE_TRANSFER_BIT,
                                0, 0, None, 0, None, 1, [to_dst])
        region = vk.VkBufferImageCopy(imageSubresource=vk.VkImageSubresourceLayers(
            aspectMask=vk.VK_IMAGE_ASPECT_COLOR_BIT, layerCount=1), imageExtent=vk.VkExtent3D(w, h, 1))
        vk.vkCmdCopyBufferToImage(cb, buf, img, vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, [region])
        to_present = vk.VkImageMemoryBarrier(srcAccessMask=vk.VK_ACCESS_TRANSFER_WRITE_BIT, dstAccessMask=0,
                                             oldLayout=vk.VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                             newLayout=vk.VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                                             srcQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED,
                                             dstQueueFamilyIndex=vk.VK_QUEUE_FAMILY_IGNORED, image=img,
                                             subresourceRange=rng)
        vk.vkCmdPipelineBarrier(cb, vk.VK_PIPELINE_STAGE_TRANSFER_BIT, vk.VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                0, 0, None, 0, None, 1, [to_present])
        vk.vkEndCommandBuffer(cb)

    acq = vk.vkCreateSemaphore(dev, vk.VkSemaphoreCreateInfo(), None)
    done = vk.vkCreateSemaphore(dev, vk.VkSemaphoreCreateInfo(), None)
    fence = vk.vkCreateFence(dev, vk.VkFenceCreateInfo(), None)
    print(f"showing {w}x{h}: patches {NITS} nits. Esc closes.")
    frames = 0
    while not glfw.window_should_close(win):
        glfw.poll_events()
        if glfw.get_key(win, glfw.KEY_ESCAPE) == glfw.PRESS or glfw.get_key(win, glfw.KEY_Q) == glfw.PRESS:
            break
        try:
            idx = acquire(dev, sc, 2_000_000_000, acq, None)
        except vk.VkErrorOutOfDateKhr:
            print("window resized: restart the test at this size")
            break
        vk.vkQueueSubmit(queue, 1, [vk.VkSubmitInfo(
            pWaitSemaphores=[acq], pWaitDstStageMask=[vk.VK_PIPELINE_STAGE_TRANSFER_BIT],
            pCommandBuffers=[cmds[idx]], pSignalSemaphores=[done])], fence)
        present(queue, vk.VkPresentInfoKHR(pWaitSemaphores=[done], pSwapchains=[sc], pImageIndices=[idx]))
        vk.vkWaitForFences(dev, 1, [fence], True, 2_000_000_000)
        vk.vkResetFences(dev, 1, [fence])
        frames += 1
    print(f"presented {frames} frames OK")
    vk.vkDeviceWaitIdle(dev)
    glfw.terminate()
    return 0


if __name__ == "__main__":
    sys.exit(main())
