"""Native ComfyUI Kandinsky ImageSR 2.0, following the INT8 ConvRot template."""

MODEL = "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors"
VAE = "ae.safetensors"


def graph(name, width, height, scale, detail):
    """The upload is edge-padded for the VAE; width/height are the unpadded input."""
    api = {}

    def node(kind, **inputs):
        key = str(len(api) + 1)
        api[key] = {"class_type": kind, "inputs": inputs}
        return [key, 0]

    model = node("UNETLoader", unet_name=MODEL, weight_dtype="default")
    vae = node("VAELoader", vae_name=VAE)
    source = node("LoadImage", image=name)
    enlarged = node("ImageScaleBy", image=source, upscale_method="bicubic", scale_by=scale)
    size = node("GetImageSize", image=enlarged)
    tiles = node("SplitImageToTileList", image=enlarged, tile_width=1024, tile_height=1024, overlap=256)
    latent = node("VAEEncode", pixels=tiles, vae=vae)
    sigmas = node("KandinskyImageSRScheduler", scale=scale, creativity=4.0)
    guider = node("BasicGuider", model=model, conditioning=node("ConditioningEmpty"))
    sampled = node("SamplerCustomAdvanced", noise=node("DisableNoise"), guider=guider,
                   sampler=node("KSamplerSelect", sampler_name="euler"), sigmas=sigmas, latent_image=latent)
    decoded = node("VAEDecode", samples=sampled, vae=vae)
    merged = node("ImageMergeTileList", image_list=decoded, final_width=size, final_height=[size[0], 1], overlap=256)
    image = node("ColorTransfer", image_target=merged, image_ref=source, method="wavelet",
                 source_stats="per_frame", strength=1.0)
    if detail:
        image = node("MickmumpitzDetailSplit", upscaled=image, source=source, sigma=0.0, detail=1.0,
                     brightness_only=1.0, mid_band=0.0, smooth=0.0, frames_per_step=1)
    image = node("ImageCrop", image=image, width=width * scale, height=height * scale, x=0, y=0)
    node("PreviewImage", images=image)  # true PNG, downloaded into finished/stills by Studio
    return api
