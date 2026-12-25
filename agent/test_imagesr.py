"""Offline checks for the native still upscaler. No live jobs or external commands."""
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import h3r_location360 as hl

import mumpitz_studio_mcp as studio


class ImageSR(unittest.TestCase):
    def test_image_budget_not_video_or_generic(self):
        api = {"1": {"class_type": "KandinskyImageSRScheduler", "inputs": {}}}
        self.assertEqual(studio._job_kind(api), "image_upscale")
        self.assertEqual(studio._job_kind({"1": {"class_type": "H3RKandinsky6AnyLength"}}), "upscale")

    def test_still_graph(self):
        import h3r_imagesr as sr
        for scale, detail in [(2, True), (4, False)]:
            with self.subTest(scale=scale):
                graph = sr.graph("wall.png", 604, 453, scale, detail)
                nodes = {n["class_type"]: n["inputs"] for n in graph.values()}
                self.assertEqual(nodes["KandinskyImageSRScheduler"]["scale"], scale)
                self.assertEqual(nodes["ImageScaleBy"]["scale_by"], scale)
                self.assertEqual(nodes["VAELoader"]["vae_name"], "ae.safetensors")
                self.assertEqual(nodes["UNETLoader"]["unet_name"], "Kandinsky-ImageSR-2.0-INT8-ConvRot.safetensors")
                self.assertEqual("MickmumpitzDetailSplit" in nodes, detail)
                self.assertEqual(nodes["ImageCrop"]["width"], 604 * scale)
                self.assertEqual(nodes["ImageCrop"]["height"], 453 * scale)
                self.assertEqual(studio._job_kind(graph), "image_upscale")
                self.assertIn("SplitImageToTileList", nodes)
                self.assertIn("ImageMergeTileList", nodes)

class NativePath(unittest.TestCase):
    def setUp(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.multiple(studio, HOME=home, LIVE=False, SHARED_CAST=False, IMAGE_UPSCALE_CMD=None))
        movie = studio.new_movie("SRCheck", "A tiled wall")
        self.src = Path(movie["folder"]) / "wall.png"
        Image.new("RGB", (301, 205), "blue").save(self.src)
        self.enterContext(patch.multiple(studio, LIVE=True, _gpu_free=lambda: [], _free=lambda base: True,
                                         _server_up=lambda *a: True, _book=lambda *a: None))
        self.upload = self.enterContext(patch.object(hl, "_upload_png", return_value="wall.png"))
        self.queue = self.enterContext(patch.object(studio, "_queue_and_wait", return_value=([{"filename": "preview.png"}], 1)))
        self.fetch = self.enterContext(patch.object(hl, "_fetch_img", return_value=np.zeros((410, 602, 3), dtype=np.uint8)))

    def test_native_path_and_non_overwrite(self):
        first = studio.upscale_image("SRCheck", str(self.src), scale=2)
        self.assertTrue(first["ok"], first)
        second = studio.upscale_image("SRCheck", str(self.src), scale=2)
        self.assertNotEqual(first["image"], second["image"])
        self.assertEqual(first["size"], [602, 410])
        with Image.open(first["image"]) as im:
            self.assertEqual(im.size, (602, 410))
        with Image.open(self.src) as im:
            self.assertEqual(im.size, (301, 205))
        self.assertEqual(self.upload.call_args.args[1].shape, (208, 304, 3))

    def test_wrong_size_fails(self):
        result = studio.upscale_image("SRCheck", str(self.src), scale=4, detail=False)
        self.assertFalse(result["ok"])
        self.assertIn("1204x820", result["error"])

    def test_busy_gpu_blocks_upload(self):
        with patch.object(studio, "_gpu_free", return_value=["busy"]):
            result = studio.upscale_image("SRCheck", str(self.src))
        self.assertFalse(result["ok"])
        self.assertIn("GPU not free", result["error"])
        self.upload.assert_not_called()
        self.queue.assert_not_called()
