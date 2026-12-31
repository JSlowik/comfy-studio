"""Offline: real catalog validation and Studio graphs, no server, GPU or production project."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import h3r_loras as catalog
import mumpitz_studio_mcp as studio
import h3r_location360 as h3


class CatalogTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.path = self.root / 'lora-catalog.json'
        self.enterContext(patch.object(catalog, 'CATALOG', self.path))
        self.enterContext(patch.multiple(studio, LIVE=False, HOME=str(self.root / 'studio'), SHARED_CAST=False))
        self.enterContext(patch('socket.socket.connect', side_effect=AssertionError('offline test')))
        self.items = [self.entry('light'), self.entry('grain'), self.entry('rain', catalog.VIDEO)]
        self.write()
        self.request = [{'id': 'LIGHT', 'preset': 'soft'}, {'id': 'local:grain@1', 'strength': 0.6}]

    def entry(self, alias, base=catalog.IMAGE):
        selector = 'lighting/' + alias + '.safetensors'
        relative = 'Minimax/ComfyUI/models/loras/' + selector
        p = self.root / relative
        p.parent.mkdir(parents=True, exist_ok=True)
        data = ('not model weights: ' + alias).encode()
        p.write_bytes(data)
        return dict(id='local:' + alias + '@1', aliases=[alias], type='LoRA', base_model=base,
                    source={'nsfw': False}, local_validation={'mm_studio_enabled': True},
                    publisher_settings={'model_strength': {'start': 0.7, 'min': 0.2, 'max': 1},
                                        'sampler': 'lcm', 'scheduler': 'normal', 'steps': 7,
                                        'optional_prompt_cues': ['NEVER_INSERT_ME']},
                    local_presets={'soft': {'strength': 0.3}},
                    file=dict(sandbox='Minimax', format='safetensors', comfyui_selector=selector,
                              relative_path=relative, size_bytes=len(data), sha256=hashlib.sha256(data).hexdigest()))

    def write(self):
        self.path.write_text(json.dumps({'schema_version': 1, 'entries': self.items}), encoding='utf-8')

    def test_mcp_schema_and_normalization(self):
        for compact in [True, False]:
            with patch.object(studio, 'COMPACT', compact):
                schemas = {x['name']: x['inputSchema'] for x in studio._tool_list()}
                self.assertIn('lora_catalog', schemas)
                self.assertIn('check_loras', schemas)
                for name in catalog.WORKFLOWS:
                    self.assertNotIn('loras', schemas[name]['required'])
                    self.assertEqual(schemas[name]['properties']['loras']['items']['required'], ['id'])
                    args, _ = studio._norm_args(name, {'loras': json.dumps(self.request)})
                    self.assertEqual(args['loras'], self.request)
        self.assertNotIn('check_loras', studio._gpu_tools())
        for name, field in [('render_shot', 'lora_sampling'), ('render_scene', 'loras'), ('make_still', 'lora')]:
            result, bad = studio.call(name, {field: self.request})
            self.assertTrue(bad)
            self.assertIn('does not support', result['error'])

    def test_job_identity_keeps_ab_tests_distinct(self):
        args = dict(movie='Test', characters=['Ada'], loras=self.request)
        key = studio._lj_key('make_still', args)
        self.assertEqual(key, studio._lj_key('make_still', dict(args)))
        self.assertNotEqual(key, studio._lj_key('make_still', dict(args, loras=[])))
        self.assertNotEqual(key, studio._lj_key('make_still', dict(args, loras=self.request[::-1])))
        self.assertNotEqual(key, studio._lj_key('make_still', dict(args, lora_sampling={'steps': 9})))
        other = dict(args, loras=[self.request[0], dict(self.request[1], strength=0.8)])
        with patch.object(studio, '_LJ_QUEUE', []), patch.dict(studio._LJ, key=key, name='make_still', t0=0, est=0):
            self.assertTrue(studio._lj_busy('make_still', other).get('queued'))
            self.assertEqual(studio._LJ_QUEUE[0]['args'], other)
            self.assertIn('still_running', studio._lj_busy('make_still', args))
            self.assertEqual(len(studio._LJ_QUEUE), 1)

    def test_live_catalog_and_blocked_call_leave_gpu_alone(self):
        self.items[0]['local_validation']['mm_studio_enabled'] = False
        self.write()
        with patch.object(studio, 'LIVE', True), patch.object(studio, '_partial_check_soon') as partial, \
                patch.object(studio, '_llm_gpu_resume') as resume, patch.object(studio, '_BG_POKE') as poke, \
                patch.object(studio, '_maybe_unload_llm') as pause, patch.object(studio, '_http') as http:
            row, bad = studio.call('lora_catalog', {'key': 'light'})
            self.assertFalse(bad, row)
            r, _ = studio.call('check_loras', {'workflow': 'make_still', 'loras': self.request})
            self.assertIn('disabled', r['error'])
            partial.assert_not_called()
            poke.set.assert_not_called()
            r, _ = studio.call('make_still', dict(movie='Catalog', characters=['Ada'], action='Ada waves.', loras=self.request))
            self.assertIn('disabled', r['error'])
            resume.assert_not_called()
            pause.assert_not_called()
            http.assert_not_called()

    def test_disabled_is_inspectable_but_never_activated(self):
        self.items[0]['local_validation']['mm_studio_enabled'] = False
        self.write()
        before = self.path.read_bytes()
        with patch.object(studio, 'LIVE', True), patch.object(studio, '_load') as load, \
                patch.object(studio, '_http') as http, patch.object(studio, '_gpu_or_error') as gpu:
            row = studio.TOOLS['lora_catalog'][0](key='light')['entries'][0]
            self.assertIn('disabled', row['blocked'])
            self.assertEqual(row['verified_file']['sha256'], self.items[0]['file']['sha256'])
            for r in [studio.make_still('M', ['Ada'], 'Ada waves.', loras=self.request),
                      studio.edit_picture('M', 'Blue walls.', loras=self.request),
                      studio.render_shot('M', 'S01', quality='final', loras=self.request)]:
                self.assertFalse(r['ok'])
                self.assertIn('disabled', r['error'])
            load.assert_not_called()
            http.assert_not_called()
            gpu.assert_not_called()
        self.assertEqual(self.path.read_bytes(), before)

    def test_relocated_flat_file_is_diagnostic_only(self):
        for item, folder, workflow in [(self.items[0], 'image', 'make_still'),
                                       (self.items[2], 'video', 'render_shot')]:
            info = item['file']
            old = self.root / info['relative_path']
            flat = old.parent.parent / old.name
            moved = flat.parent / folder / flat.name
            moved.parent.mkdir()
            old.rename(moved)
            info.update(relative_path=catalog.LORA_DIR + flat.name, comfyui_selector=flat.name)
            self.write()
            before = self.path.read_bytes()
            row = catalog.lora_catalog(item['id'])['entries'][0]
            self.assertIn('stale', row['blocked'])
            self.assertEqual(row['verified_file']['selector'], folder + '/' + flat.name)
            self.assertEqual(row['verified_file']['sha256'], info['sha256'])
            self.assertIn('path_warning', row)
            self.assertFalse(studio.check_loras(workflow, [{'id': item['id']}])['ok'])
            self.assertFalse(flat.exists())
            self.assertEqual(before, self.path.read_bytes())
            moved.write_bytes(b'X' * info['size_bytes'])
            self.assertIn('SHA-256 mismatch', catalog.lora_catalog(item['id'])['error'])

    def test_integrity_scope_and_bad_metadata(self):
        original = self.items[0]['file']
        for change in [{'sha256': '0' * 64}, {'size_bytes': 2}, {'format': 'pickle'}, {'sandbox': 'other'},
                       {'relative_path': '../light.safetensors'}, {'comfyui_selector': 'grain.safetensors'},
                       {'comfyui_selector': '../bad.safetensors', 'relative_path': catalog.LORA_DIR + '../bad.safetensors'},
                       {'comfyui_selector': 'C:/bad.safetensors', 'relative_path': catalog.LORA_DIR + 'C:/bad.safetensors'}]:
            with self.subTest(change=change):
                self.items[0]['file'] = dict(original, **change)
                self.write()
                self.assertFalse(catalog.lora_catalog('light')['ok'])
                self.assertFalse(studio.check_loras('make_still', self.request)['ok'])
        self.items[0]['file'] = original
        self.write()
        (self.root / original['relative_path']).unlink()
        self.assertFalse(catalog.lora_catalog('light')['ok'])
        for text in ['{', '{"schema_version":2,"entries":[]}', '{"schema_version":1,"entries":[null]}']:
            self.path.write_text(text, encoding='utf-8')
            self.assertFalse(catalog.lora_catalog()['ok'])
        self.path.unlink()
        self.assertFalse(catalog.lora_catalog()['ok'])
        self.assertIsNone(catalog.resolve('edit_picture', []))
        self.assertIsNone(catalog.resolve('make_still', None))

    def test_stack_rejections(self):
        for stack in [[{'id': 'unknown'}], [{'id': 'rain'}], self.request * 2, [{'id': 'light', 'path': 'x'}],
                      [{'id': 'light', 'preset': 'unknown'}], 'light', False, [{}], [None],
                      *[[{'id': 'light', 'strength': x}] for x in [True, '0.8', float('nan'), float('inf'), 3]]]:
            with self.subTest(stack=stack):
                self.assertFalse(studio.check_loras('make_still', stack)['ok'])
        for change in [{'local_validation': {}}, {'type': 'Checkpoint'},
                       {'compatibility': {'workflows': ['edit_picture']}}, {'compatibility': {'conflicts': ['grain']}},
                       {'aliases': ['light', 'GRAIN']}, {'base_model': 'OTHER'}, {'file': self.items[1]['file']}]:
            with self.subTest(change=change):
                self.items[0] = dict(self.entry('light'), **change)
                self.write()
                self.assertFalse(studio.check_loras('make_still', self.request)['ok'])

    def test_precedence_conflicts_and_isolation(self):
        self.items[1]['publisher_settings']['sampler'] = 'euler'
        self.write()
        before = self.path.read_bytes()
        self.assertFalse(studio.check_loras('make_still', self.request, {'recommended': True})['ok'])
        custom = {'recommended': True, 'sampler': 'euler', 'cfg': 1.1}
        plan = catalog.resolve('make_still', self.request, custom)
        self.assertEqual([x['strength'] for x in plan['stack']], [0.3, 0.6])
        self.assertEqual(plan['sampling'], dict(sampler='euler', scheduler='normal', steps=7, cfg=1.1))
        plan = catalog.resolve('make_still', [{'id': 'light', 'preset': 'soft', 'strength': 1.3}])
        self.assertEqual(plan['stack'][0]['strength'], 1.3)
        self.assertTrue(plan['warnings'])
        self.assertEqual(catalog.resolve('make_still', [{'id': 'light'}])['stack'][0]['strength'], 0.7)
        for options in [{'steps': 0}, {'steps': 5.1}, {'sampler': 'bad'}, {'cfg': True}, {'resolution_mp': 12}]:
            self.assertFalse(studio.check_loras('make_still', self.request, options)['ok'])
        self.assertFalse(studio.check_loras('make_still', [], custom)['ok'])
        self.assertFalse(studio.check_loras('render_shot', [{'id': 'rain'}], custom)['ok'])
        self.assertEqual(self.path.read_bytes(), before)

    def test_loader_readiness(self):
        with patch.object(studio, 'LIVE', True), patch.object(studio, '_http') as http:
            http.side_effect = OSError('no connection')
            self.assertFalse(studio.check_loras('make_still', self.request)['ok'])
            http.side_effect = None
            for field in [[['light.safetensors']], ['COMBO', {'options': ['lighting\\light.safetensors']}]]:
                http.return_value = json.dumps({catalog.LOADER: {'input': {'required': {'lora_name': field}}}})
                result = studio.check_loras('make_still', [{'id': 'light'}])
                self.assertEqual(result['ok'], field[0] == 'COMBO')
            self.assertEqual(result['lora_plan']['stack'][0]['selector'], 'lighting\\light.safetensors')
            self.assertTrue(result['server_checked'])
            self.assertEqual(http.call_args.args[0], studio.CBASE + '/object_info/LoraLoaderModelOnly')

    def image_setup(self):
        movie = studio.new_movie('Catalog', 'A blue wall', look='stylized')
        self.picture = Path(movie['folder']) / 'wall.png'
        image = Image.new('RGB', (604, 453), 'blue')
        image.save(self.picture)
        m = studio._load('Catalog')
        m['characters']['Ada'] = dict(name='Ada', description='a woman in linen', picked=1,
                                      versions=[dict(sheet=str(self.picture), portraits=str(self.picture))])
        studio._save(m)
        self.enterContext(patch.multiple(studio, LIVE=True, CREATOR_PORT=studio.RENDER_PORT,
                                        _gpu_or_error=lambda: None, _maybe_unload_llm=lambda: None, _book=lambda *a: None))
        self.choices = self.enterContext(patch.object(studio, '_lora_choices', return_value=[
            i['file']['comfyui_selector'] for i in self.items]))
        self.enterContext(patch.object(h3, '_upload_png', return_value='wall.png'))
        self.enterContext(patch.object(h3, '_fetch_img', return_value=np.asarray(image)))
        self.probe = self.enterContext(patch.object(h3, 'check_server', return_value=([], [])))
        self.queue = self.enterContext(patch.object(h3, '_queue_and_wait', return_value=([{}], 0)))

    def assert_image_stack(self, api):
        self.assertEqual(api['7']['inputs']['model'], api['9']['inputs']['model'])
        link = api['7']['inputs']['model']
        for alias, weight in [('grain', 0.6), ('light', 0.3)]:
            node = api[link[0]]
            self.assertEqual(node['class_type'], 'LoraLoaderModelOnly')
            self.assertEqual(node['inputs']['lora_name'], f'lighting/{alias}.safetensors')
            self.assertEqual(node['inputs']['strength_model'], weight)
            link = node['inputs']['model']
        self.assertEqual(link, ['1', 0])
        self.assertNotIn('NEVER_INSERT_ME', json.dumps(api))
        self.assertEqual(api['8'], {'class_type': 'KSamplerSelect', 'inputs': {'sampler_name': 'lcm'}})
        self.assertEqual(api['9']['inputs']['steps'], 7)
        self.assertEqual(api['9']['inputs']['scheduler'], 'normal')

    def test_edit_graph_and_no_carryover(self):
        self.image_setup()
        args = dict(movie='Catalog', picture=str(self.picture), change='Blue wall with fine texture')
        result = studio.edit_picture(**args, loras=self.request, lora_sampling={'recommended': True})
        self.assertTrue(result.get('ok'), result)
        self.assert_image_stack(self.queue.call_args.args[1])
        record = studio._load('Catalog')['edits'][-1]
        self.assertEqual(record['lora_plan'], result['lora_plan'])
        self.assertEqual(record['lora_plan']['stack'][0]['id'], 'local:light@1')
        self.path.unlink()
        plain = studio.edit_picture(**args)
        self.assertTrue(plain.get('ok'), plain)
        self.assertNotIn('lora_plan', plain)
        self.assertNotIn('lora_plan', studio._load('Catalog')['edits'][-1])
        api = self.queue.call_args.args[1]
        self.assertEqual(api['7']['inputs']['model'], ['1', 0])
        self.assertEqual(api['8']['class_type'], 'SamplerEulerAncestral')
        self.assertEqual(api['9']['inputs']['scheduler'], 'simple')
        self.choices.assert_called_once()

    def test_still_probe_and_graph_agree(self):
        self.image_setup()
        r = studio.make_still('Catalog', ['Ada'], 'Ada waves to the camera.', background='A blue wall.',
                              loras=self.request, lora_sampling={'recommended': True})
        self.assertTrue(r.get('ok'), r)
        self.assert_image_stack(self.probe.call_args.args[1][0])
        self.assert_image_stack(self.queue.call_args.args[1])
        self.assertEqual(studio._load('Catalog')['stills'][-1]['lora_plan'], r['lora_plan'])

    def test_video_templates_keep_stock_loaders(self):
        plan = catalog.resolve('render_shot', [{'id': 'rain'}])
        for count in [1, 2]:
            for look in ['realistic', 'stylized']:
                graph, _, stop = studio._fit_graph(studio._video_template(count), {'look': look}, 'draft', None)
                self.assertIsNone(stop)
                old = set(graph)
                consumers = [(n['inputs'], k) for n in graph.values() for k, v in n['inputs'].items() if v == ['8', 0]]
                self.assertTrue(consumers)
                catalog.apply(graph, plan)
                self.assertTrue(old < set(graph))
                new, = set(graph) - old
                self.assertEqual(graph[new]['inputs']['model'], ['8', 0])
                self.assertTrue(all(i[k] == [new, 0] for i, k in consumers))
                self.assertEqual(graph[new]['inputs']['lora_name'], 'lighting/rain.safetensors')
                with self.assertRaises(catalog.CatalogError):
                    catalog.apply(graph, plan)

    def test_video_real_graph_to_queue(self):
        class StopBeforeQueue(Exception):
            pass
        shot = dict(id='S01', scene='Docks', characters=['Ada'], size='MS', coverage='single',
                    summary='Ada at the pier.', action='Ada lifts a hand.', camera='Locked shot.',
                    world='A pier.', sound='Water laps.', seconds=5, quality='draft')
        pair = dict(sheet='Ada.png', portraits='Ada-pair.png')
        ada = dict(name='Ada', description='a woman in linen', picked=1, versions=[dict(uploaded=pair, **pair)])
        m = dict(title='Test', style=studio.STYLE_PRESETS['live-action film'], aspect='16:9', shots=[shot],
                 characters={'Ada': ada}, inputs={}, voice_lines={})
        plan = catalog.resolve('render_shot', [{'id': 'rain'}])
        with patch.multiple(studio, LIVE=True, BACKVIEW='', START_PIN=False, PIN_FILL='silence', PLACE_REF=True,
                            _LAST_PLACE={}, _LAST_POSE={}, LAST_RENDER_NOTES=[], LAST_PROP_NOTE=[],
                            CREATOR_PORT=studio.RENDER_PORT, _profile=lambda: {}, _maybe_unload_llm=lambda: None,
                            _upload=lambda path: path, _on_server=lambda *a: True, _load=lambda *a: m,
                            _sheet_ref=lambda m, k, v: (v['sheet'], None), _available_models=lambda base: None,
                            _pin_track=lambda *a, **kw: 'pin.flac'), \
                patch.object(studio, '_queue_and_wait', side_effect=StopBeforeQueue) as queue:
            with self.assertRaises(StopBeforeQueue):
                studio._render_once(m, shot, 101, str(self.root), lora_plan=plan)
            api = queue.call_args.args[0]
            self.assertEqual(sum(n['inputs'].get('lora_name') == 'lighting/rain.safetensors' for n in api.values()), 1)


if __name__ == '__main__':
    unittest.main()
