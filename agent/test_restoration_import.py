"""Offline regression tests for opt-in low-resolution photo edits."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from PIL import Image
import h3r_files as files
import mumpitz_studio_mcp as studio


class RestorationImport(unittest.TestCase):
    def setUp(self):
        tmp = Path(self.enterContext(TemporaryDirectory()))
        self.path = tmp / 'source.jpg'
        Image.new('RGB', (604, 453), 'salmon').save(self.path)
        self.enterContext(patch.multiple(studio, HOME=str(tmp / 'studio'), LIVE=False, SHARED_CAST=False))
        self.enterContext(patch.object(studio, '_check_module', side_effect=RuntimeError('offline')))
        studio.new_movie('Restore', 'Photo test', look='realistic')

    def test_restore(self):
        for compact in (True, False):
            with patch.object(studio, 'COMPACT', compact):
                schema = next(t['inputSchema'] for t in studio._tool_list() if t['name'] == 'import_file')
                self.assertIn('restoration', schema['properties']['kind']['enum'])
        args = dict(movie='Restore', path=str(self.path), real_person=True, consent=True)
        self.assertFalse(studio.import_file(kind='photo', **args)['ok'])
        result = studio.import_file(kind='restoration', **args)
        self.assertTrue(result['ok'], result)
        self.assertEqual(Path(result['file']).read_bytes(), self.path.read_bytes())
        self.assertTrue(result['warnings'])
        movie = studio._load('Restore')
        self.assertEqual(studio._edit_target(movie, result['input_id'], None)[0], 'picture')
        with self.assertRaises(ValueError):
            studio._input(movie, result['input_id'], 'photo')

    def test_consent_without_detector(self):
        args = dict(movie='Restore', path=str(self.path), kind='restoration', real_person=True)
        self.assertEqual(studio.import_file(consent=False, **args).get('refused'), 'consent')
        self.assertTrue(studio.import_file(movie='Restore', path=str(self.path), kind='restoration').get('needs_answer'))

    def test_limits(self):
        for height in (255, 256, 511, 512):
            Image.new('RGB', (604, height)).save(self.path)
            self.assertEqual(files.check(str(self.path), 'restoration')['ok'], height >= 256)
            self.assertEqual(files.check(str(self.path), 'photo')['ok'], height >= 512)
        self.assertFalse(files.check(str(self.path), 'restoration', faces_fn=lambda img: [])['ok'])
        result = files.check(str(self.path), 'restoration', faces_fn=lambda img: [{'box': [0,0,50,50]}, {'box': [70,70,120,120]}])
        self.assertTrue(any('2 faces' in q for q in result['needs']))
