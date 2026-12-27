"""Offline checks for edit_picture. The GPU and ComfyUI transport are isolated."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import mumpitz_studio_mcp as studio
import h3r_location360 as h3


class EditTargetMP(unittest.TestCase):
    def test_optional_target_in_tool_schema(self):
        for compact in (False, True):
            with patch.object(studio, "COMPACT", compact):
                schema = next(t["inputSchema"] for t in studio._tool_list() if t["name"] == "edit_picture")
                self.assertIn("target_mp", schema["properties"])
                self.assertEqual(schema["properties"]["target_mp"]["type"], "number")
                self.assertNotIn("target_mp", schema["required"])

    def test_reference_size_at_16mp(self):
        self.assertEqual(studio._edit_size(604, 453, target_mp=16), (4736, 3552))


class EditOutput(unittest.TestCase):
    def setUp(self):
        home = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.multiple(studio, HOME=home, SHARED_CAST=False, LIVE=False))
        movie = studio.new_movie("MPTest", "A blue wall", look="stylized")
        self.source = Path(movie["folder"]) / "wall.png"
        Image.new("RGB", (604, 453), "blue").save(self.source)
        self.args = dict(movie="MPTest", picture=str(self.source), change="A blue wall with fine texture")

    def render_fixture(self, size, *, decoded_size=None, rendered=None, **kwargs):
        # Run the real graph builder and PNG writer, with only GPU/service boundaries replaced.
        self.enterContext(patch.multiple(studio, LIVE=True, CREATOR_PORT=studio.RENDER_PORT,
                                         EDIT_KEEP_REST=True, _gpu_or_error=lambda: None,
                                         _maybe_unload_llm=lambda: None, _book=lambda *a: None))
        self.enterContext(patch.object(h3, "_upload_png", return_value="wall.png"))
        queue = self.enterContext(patch.object(h3, "_queue_and_wait", return_value=([{}], 0)))
        pixels = rendered if rendered is not None else np.asarray(Image.new("RGB", decoded_size or size, "blue"))
        self.enterContext(patch.object(h3, "_fetch_img", return_value=pixels))
        result = studio.edit_picture(**self.args, **kwargs)
        graph = queue.call_args.args[1]
        node = next(n["inputs"] for n in graph.values() if n["class_type"] == "MiniMaxH3ImageConditioning")
        self.assertEqual((node["width"], node["height"]), size)
        self.assertIn("images.image_1", node)
        self.assertEqual(node["prompt"], result["prompt_sent"])
        self.assertIn("The target image", node["prompt"])
        if self.args["picture"].startswith("IN"):
            self.assertIn("restoration", node["prompt"])
            self.assertIn("exposure", node["prompt"])
        return result

    def drift_case(self, shift, restoration=True, **kwargs):
        texture = np.random.default_rng(42).integers(0, 256, (192, 256, 3), dtype=np.uint8)
        original = Image.fromarray(texture).resize((604, 453), Image.Resampling.LANCZOS)
        original.save(self.source)
        if restoration:
            external = Path(self.enterContext(tempfile.TemporaryDirectory())) / "sample.png"
            original.save(external)
            with patch.object(studio, "_check_module", side_effect=RuntimeError("offline")):
                record = studio.import_file("MPTest", str(external), kind="restoration", real_person=False)
            self.assertTrue(record["ok"], record)
            self.args["picture"] = record["input_id"]
        size = studio._edit_size(604, 453, target_mp=1)
        ref = np.asarray(original.resize(size, Image.Resampling.LANCZOS))
        shifted = np.roll(ref, shift, axis=1)
        result = self.render_fixture(size, rendered=shifted, target_mp=1, **kwargs)
        with Image.open(result["picture"]) as saved:
            self.assertEqual(saved.size, size)
            return result, ref, shifted, np.array(saved)

    def test_drift_restoration_default(self):
        result, ref, shifted, saved = self.drift_case(8)
        info = result.get("pixel_drift_fix", {})
        self.assertTrue(info.get("applied"), info)
        self.assertEqual(studio._load("MPTest")["edits"][-1]["pixel_drift_fix"], info)
        def error(data):
            return np.abs(data[:, 16:-16].astype(np.int16) - ref[:, 16:-16]).mean()
        self.assertLess(error(saved), error(shifted) / 5)

    def test_drift_off(self):
        for restoration, options in [(False, {}), (True, {"pixel_drift_fix": False})]:
            result, _, shifted, saved = self.drift_case(8, restoration, **options)
            self.assertNotIn("pixel_drift_fix", result)
            np.testing.assert_array_equal(shifted, saved)

    def test_drift_excessive(self):
        result, _, shifted, saved = self.drift_case(96, False, pixel_drift_fix=True)
        self.assertFalse(result["pixel_drift_fix"]["applied"])
        self.assertIn("excessive", result["pixel_drift_fix"]["reason"])
        np.testing.assert_array_equal(shifted, saved)

    def test_drift_featureless(self):
        result = self.render_fixture((592, 448), pixel_drift_fix=True)
        self.assertFalse(result["pixel_drift_fix"]["applied"])
        self.assertTrue(result["pixel_drift_fix"]["reason"])

    def test_drift_schema(self):
        for compact in (True, False):
            with patch.object(studio, "COMPACT", compact):
                schema = next(t["inputSchema"] for t in studio._tool_list() if t["name"] == "edit_picture")
                self.assertEqual(schema["properties"]["pixel_drift_fix"]["type"], "boolean")
                self.assertNotIn("pixel_drift_fix", schema["required"])
        for value in (1, "false"):
            result = studio.edit_picture(**self.args, pixel_drift_fix=value)
            self.assertIn("pixel_drift_fix", result["error"])

    def test_native_output_survives_save_and_keep_rest(self):
        result = self.render_fixture((4736, 3552), target_mp=16)
        self.assertTrue(result["ok"], result)
        with Image.open(result["picture"]) as im:
            self.assertEqual(im.size, (4736, 3552))
        with Image.open(self.source) as im:
            self.assertEqual(im.size, (604, 453))
        self.assertFalse(result["rest_kept_exactly"])
        self.assertEqual(result["target_mp"], 16)
        self.assertEqual(result["render_size"], [4736, 3552])

    def test_default_saves_original_dimensions(self):
        result = self.render_fixture((592, 448))
        self.assertTrue(result["ok"], result)
        with Image.open(result["picture"]) as im:
            self.assertEqual(im.size, (604, 453))
        self.assertTrue(result["rest_kept_exactly"])
        self.assertNotIn("target_mp", result)

    def test_reject_invalid_mp_before_render(self):
        for value in (0, -1, 16.1, True, "large", float("nan"), float("inf")):
            with self.subTest(value=value):
                result = studio.edit_picture(**self.args, target_mp=value)
                self.assertFalse(result["ok"])
                self.assertIn("target_mp", result["error"])
        self.assertEqual(list(self.source.parent.glob("wall_edit*.png")), [])

    def test_reject_extreme_aspect(self):
        Image.new("RGB", (3000, 60), "blue").save(self.source)
        result = studio.edit_picture(**self.args, target_mp=16)
        self.assertFalse(result["ok"])
        self.assertIn("target_mp", result["error"])

    def test_wrong_decoder_size_is_not_upscaled_or_saved(self):
        with self.assertRaisesRegex(RuntimeError, "4736x3552"):
            self.render_fixture((4736, 3552), decoded_size=(604, 453), target_mp=16)
        self.assertEqual(list(self.source.parent.glob("wall_edit*.png")), [])
