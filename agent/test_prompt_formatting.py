"""Exercise Studio's real prompt builders and API templates, stopping before queue submission."""
import re
import unittest
from unittest.mock import patch

import mumpitz_studio_mcp as studio


FIELDS = ['subject_definitions', 'summary', 'retention_analysis', 'detailed_description',
          'overall_soundscape', 'non_diegetic_music']


class ShotPrompts(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.multiple(studio, BACKVIEW='', START_PIN=False, PIN_FILL='silence', PLACE_REF=True))
        self.enterContext(patch.multiple(studio, _LAST_PLACE={}, _LAST_POSE={}, LAST_RENDER_NOTES=[], LAST_PROP_NOTE=[]))
        self.shot = dict(id='S01', scene='Docks', characters=['Ada'], size='MS', coverage='single',
                         summary='Ada at the pier.', action='Ada lifts a hand.', camera='Locked shot.',
                         world='A pier.', sound='Water laps.', seconds=5, quality='draft')
        self.movie = dict(title='Test', style=studio.STYLE_PRESETS['live-action film'], aspect='16:9',
                          shots=[self.shot], characters={}, inputs={}, voice_lines={})
        for name in ('Ada', 'Bea'):
            pair = dict(sheet=name + '.png', portraits=name + '-pair.png')
            self.movie['characters'][name] = dict(name=name, description='a woman in linen', picked=1,
                                                  versions=[dict(uploaded=pair, **pair)])
        self.enterContext(patch.object(studio, '_load', return_value=self.movie))

    def preview(self):
        result = studio.show_prompt('Test', 'S01')
        self.assertTrue(result['ok'], result)
        self.assertEqual(result['characters'], len(result['prompt']))
        return result

    def sections(self, text):
        parts = re.split(r'(?m)^([a-z_]+):\n', text)
        self.assertEqual(parts[1::2], FIELDS)
        self.assertFalse(parts[0])
        self.assertTrue(all(v.strip() for v in parts[2::2]))
        return dict(zip(parts[1::2], parts[2::2]))

    def test_cast_retention_preserves_identity_not_pose(self):
        self.shot.update(characters=['Ada', 'Bea'], coverage='two_shot', action='Ada smiles at Bea.')
        self.movie['characters']['Ada']['description'] += ', a firm unsmiling mouth'
        sections = self.check_graph()
        self.assertNotIn('unsmiling', sections['subject_definitions'])
        self.assertIn('<Picture 3> and <Picture 4>', sections['subject_definitions'])
        rows = sections['retention_analysis'].strip().splitlines()
        self.assertEqual(len(rows), 2)
        for i, row in enumerate(rows, 1):
            self.assertRegex(row, rf'^<Subject {i}> .*\[Shot 1\].*fully_preserved - .*identity')
        self.assertIn('<Subject 1> smiles at <Subject 2>', sections['detailed_description'])
        self.assertEqual(sections['non_diegetic_music'], 'N/A')

    def test_video_reference_vs_layout_and_pinned_audio(self):
        self.movie['inputs']['IN01'] = dict(info={'has_audio': True})
        self.shot.update(action='', video_ref={'mode': 'acting', 'input': 'IN01'})
        for mode in ('acting', 'both', 'layout'):
            with self.subTest(mode=mode):
                self.shot['video_ref']['mode'] = mode
                text = self.preview()['prompt']
                sections = self.sections(text)
                self.assertTrue(sections['summary'].startswith('[reference generation]'))
                self.assertNotIn('<Audio ', text)
                if mode == 'layout':  # ControlNet only, not a numbered H3 video input
                    self.assertNotIn('<Video ', text)
                else:
                    self.assertIn('performs the acting of <Video 1>', text)
                    self.assertEqual(sections['retention_analysis'].count('<Video 1>'), 1)
                if mode != 'acting':
                    self.assertIn('layout', sections['detailed_description'])
        self.shot['video_ref']['mode'] = 'acting'
        with patch.object(studio, 'PIN_FILL', 'off'):
            sections = self.sections(self.preview()['prompt'])
            self.assertIn('audio reference', sections['summary'])
            self.assertIn('<Audio 1>', sections['retention_analysis'])
            self.movie['voice_lines']['VL01'] = dict(character='Ada', text='Wait here.')
            self.shot['voice_line'] = 'VL01'
            text = self.preview()['prompt']
            self.assertNotIn('<Audio ', text)
            self.assertEqual(text.count('<d>[English] Wait here.</d>'), 1)

    def graph(self):
        # Use the shipped API graph, never a server, model, or uploaded file.
        class StopBeforeQueue(Exception):
            pass

        with patch.multiple(studio, LIVE=True, CREATOR_PORT=studio.RENDER_PORT, _profile=lambda: {},
                            _maybe_unload_llm=lambda: None, _upload=lambda path: path, _on_server=lambda *a: True,
                            _sheet_ref=lambda m, k, v: (v['sheet'], None), _available_models=lambda base: {},
                            _fit_graph=lambda api, *a: (api, [], None), _pin_track=lambda *a, **kw: 'pin.flac'), \
                patch.object(studio, '_queue_and_wait', side_effect=StopBeforeQueue) as queue:
            self.log = {}
            with self.assertRaises(StopBeforeQueue):
                studio._render_once(self.movie, self.shot, 101, '.', prompt_log=self.log)
        return queue.call_args.args[0]

    def check_graph(self):
        preview = self.preview()
        api = self.graph()
        inputs = api['225:102']['inputs']
        slots = sorted(int(k.rsplit('_', 1)[1]) for k in inputs if k.startswith('ref_images.ref_image_'))
        labels = [int(n) for n in re.findall(r'<Picture (\d+)>', ' '.join(preview['pictures']))]
        self.assertEqual(labels, slots)
        prompt = api['45']['inputs']['value'].replace('{STYLE}', api['41']['inputs']['value'])
        prompt = prompt.replace('{WORLD}', api['43']['inputs']['value'])
        if api['225:86']['inputs'].get('image') and api['225:92']['inputs']['on_true'] == ['225:83', 0]:
            prompt = prompt.replace(api['225:81']['inputs']['value'], api['225:82']['inputs']['value'])
        self.assertEqual(prompt, preview['prompt'])
        self.assertEqual(self.log[101]['prompt_sent'], prompt)
        self.assertEqual(sorted(set(map(int, re.findall(r'<Picture (\d+)>', prompt)))), slots)
        return self.sections(prompt)

    def test_opening_plate_place_props_and_dropped_portrait(self):
        self.shot.update(start_frame={'file': __file__}, props=['compass'], action='Ada walks away from the camera.')
        self.movie['place_pictures'] = {studio._slug('Docks'): [dict(file=__file__)]}
        self.movie['props'] = {'compass': dict(name='compass', picture=__file__)}
        for pinned in (False, True):
            with self.subTest(pinned=pinned), patch.multiple(studio, BACKVIEW='c', START_PIN=pinned):
                sections = self.check_graph()
                rows = sections['retention_analysis']
                self.assertIn('<Picture 2>', rows)
                self.assertIn('<Picture 3>', rows)
                self.assertIn('<Picture 4>', rows)
                self.assertIn('compass', rows)
                self.assertEqual(sections['subject_definitions'].count('<Picture 3>'), 1)
                self.assertEqual('keyframe completion' in sections['summary'], pinned)
                self.assertEqual('first frame' in rows, pinned)
                self.assertNotIn('<Audio ', rows)

    def test_empty_cast_skips_missing_props(self):
        self.shot.update(characters=[], summary='A compass.', action='The compass rocks.', props=['compass', 'map'],
                         coverage='wide', size='WS')
        self.movie['props'] = {'map': dict(picture=''), 'compass': dict(picture=__file__)}
        sections = self.check_graph()
        self.assertNotIn('<Subject ', sections['subject_definitions'])
        self.assertIn('<Picture 1>', sections['retention_analysis'])
        self.assertNotIn('map', sections['retention_analysis'])

    def test_castless_shot_stays_empty_with_picture_references(self):
        self.shot.update(characters=[], summary='A view of the pier.', action='Water laps below the pier.',
                         coverage='wide', size='WS')
        for asset in ('prop', 'opening', 'place'):
            with self.subTest(asset=asset), patch.dict(self.shot), patch.dict(self.movie):
                if asset == 'prop':
                    self.shot['props'] = ['compass']
                    self.movie['props'] = {'compass': dict(picture=__file__)}
                elif asset == 'opening':
                    self.shot['start_frame'] = dict(file=__file__)
                else:
                    self.movie['place_pictures'] = {studio._slug('Docks'): [dict(file=__file__)]}
                sections = self.check_graph()
                self.assertIn('<Picture 1>', sections['retention_analysis'])
                self.assertNotIn('<Subject ', ' '.join(sections.values()))
                description = sections['summary'] + sections['detailed_description']
                self.assertIn('shows the place and the things in it, an empty scene without people', description)

    def test_pano_preview_is_text_only(self):
        self.movie['locations'] = {studio._slug('Docks'): dict(location_json='location.json')}
        self.shot.update(location_picture='pano', camera='65 mm lens')
        with patch('h3r_location360.location_view', side_effect=AssertionError('preview must not render')):
            text = self.preview()['prompt']
        self.assertIn('panorama', text)
        self.assertIn('<Picture 3>', self.sections(text)['retention_analysis'])

    def test_missing_projection_reallocates_actual_refs_in_take_log(self):
        self.movie['locations'] = {studio._slug('Docks'): dict(location_json='location.json')}
        self.movie['props'] = {'compass': dict(name='compass', picture=__file__)}
        self.shot.update(location_picture='pano', props=['compass'])
        self.assertIn('<Picture 4>', self.preview()['prompt'])
        with patch.object(studio, '_location_ref', side_effect=OSError('projection failed')) as projection:
            graph = self.graph()
        projection.assert_called_once()
        sent = self.log[101]['prompt_sent']
        self.assertNotIn('panorama', sent)
        self.assertNotIn('<Picture 4>', sent)
        self.assertIn('<Picture 3> supplies the appearance of the compass', sent)
        self.assertIn('ref_images.ref_image_3', graph['225:102']['inputs'])
        self.assertNotIn('ref_images.ref_image_4', graph['225:102']['inputs'])

    def test_shot_lens_and_scene_light_override_only_presets(self):
        self.shot.update(camera='Locked 85 mm lens', world='At midnight, a single candle lights the pier.')
        self.movie['style'] = original = studio.STYLE_PRESETS['live-action film (old)']
        details = self.check_graph()['detailed_description']
        self.assertIn('85 mm', details)
        for conflict in ('35 mm', 'soft key light', 'gentle fill', 'natural daylight'):
            self.assertNotIn(conflict, details)
        self.assertIn('skin texture', details)
        self.assertEqual(self.movie['style'], original)
        self.movie['style'] = custom = 'Hand-inked illustration with a 35 mm film border.'
        self.assertIn(custom, self.check_graph()['detailed_description'])

    def test_locked_camera_suppresses_default_wobble(self):
        for name in ('phone video', 'handheld documentary'):
            with self.subTest(preset=name):
                self.movie['style'] = studio.STYLE_PRESETS[name]
                details = self.check_graph()['detailed_description']
                self.assertNotRegex(details, 'handheld|wobble|reframes|sway')
                self.assertIn('Locked shot', details)

    def test_uncontested_defaults_and_scene_look(self):
        default = self.movie['style']
        self.assertIn(default, self.check_graph()['detailed_description'])
        self.movie['blocking'] = {studio._slug('Docks'): [dict(people={}, look='Moonlight only', **{'from': 1})]}
        details = self.check_graph()['detailed_description']
        self.assertNotIn('gentle fill', details)
        self.assertIn('Moonlight only', details)
        self.assertIn('35 mm', details)

    def test_flight_is_not_a_lighting_direction(self):
        self.shot.update(world='A flight of steps leads to the pier.')
        self.assertIn(self.movie['style'], self.check_graph()['detailed_description'])

    def test_exposure_lock_does_not_lock_camera_motion(self):
        self.movie['style'] = studio.STYLE_PRESETS['phone video']
        for mode in ('locked', 'fixed', 'manual'):
            for control in (f'{mode} exposure', f'exposure {mode}', f'exposure is {mode}'):
                with self.subTest(control=control):
                    camera = f'Tracking shot with {control}'
                    self.shot['camera'] = camera
                    details = self.check_graph()['detailed_description']
                    self.assertIn(camera, details)
                    self.assertNotIn('camera keeps its position', details)
                    self.assertIn('handheld', details)
                    self.assertNotIn('auto exposure', details)

    def test_phone_white_balance_lock_does_not_lock_camera_motion(self):
        self.movie['style'] = studio.STYLE_PRESETS['phone video']
        for mode in ('locked', 'fixed', 'manual'):
            for control in (f'{mode} white balance', f'white balance {mode}', f'white balance is {mode}'):
                with self.subTest(control=control):
                    camera = f'Tracking shot with {control}'
                    self.shot['camera'] = camera
                    details = self.check_graph()['detailed_description']
                    self.assertIn(camera, details)
                    self.assertNotIn('camera keeps its position', details)
                    self.assertIn('handheld', details)
                    self.assertIn('auto exposure that adjusts', details)
                    self.assertNotIn('white balance that adjust', details)

    def test_white_balance_lock_preserves_an_actual_locked_shot(self):
        self.movie['style'] = studio.STYLE_PRESETS['phone video']
        camera = 'Locked shot with white balance locked'
        self.shot['camera'] = camera
        details = self.check_graph()['detailed_description']
        self.assertIn(camera, details)
        self.assertIn('camera keeps its position', details)
        self.assertNotRegex(details, 'handheld|wobble|reframes')
        self.assertIn('auto exposure that adjusts', details)
        self.assertNotIn('white balance that adjust', details)

    def test_plain_night_does_not_cancel_the_night_preset(self):
        self.movie['style'] = studio.STYLE_PRESETS['night cinema']
        self.shot.update(world='A pier at night.')
        self.assertIn(self.movie['style'], self.check_graph()['detailed_description'])

    def test_night_preset_yields_to_day_interior_and_lens(self):
        self.movie['style'] = studio.STYLE_PRESETS['night cinema']
        self.shot.update(camera='Static shot on a 28mm lens.', world='Interior at noon. Hard window light.')
        text = self.check_graph()['detailed_description']
        self.assertNotRegex(text, 'night exterior|streetlights|neon signs|50 mm')
        self.assertIn('28mm', text)

    def test_phone_lens_and_automatic_exposure_yield_to_locked_plate(self):
        self.movie['style'] = studio.STYLE_PRESETS['phone video']
        self.shot.update(camera='Static shot on an 80 mm lens.', start_frame={'file': __file__})
        text = self.check_graph()['detailed_description']
        self.assertNotRegex(text, '26 mm|auto exposure|handheld|wobble')
        self.assertIn('80 mm', text)


class EditPrompts(unittest.TestCase):
    def test_local_caption_is_one_paragraph_with_literal_text(self):
        text = studio._edit_prompt('The sign reads "A  B!".\nThe board is blue.', 'picture', False)
        self.assertNotIn('\n', text)
        self.assertRegex(text, r'<Picture 1>.*<Subject 1>.*The target image.*<Subject 1> is partially preserved')
        self.assertIn('"A  B!"', text)
        self.assertNotIn('<Picture 2>', text)
        self.assertNotIn('A photo.', text)

    def test_sheet_and_face_have_distinct_roles(self):
        text = studio._edit_prompt('The jacket is green', 'sheet', True)
        self.assertIn('every view', text)
        self.assertRegex(text, r'<Picture 2>.*<Subject 2>.*The target image')
        self.assertIn('facial identity', text)
        self.assertNotIn('same clothes', text)

    def test_pose_and_camera_use_only_the_connected_donors(self):
        refs = [('Ada', 2), ('Bea', 1)]
        pose = studio._edit_prompt('Ada stands beside Bea', 'still', False, refs, True)
        self.assertRegex(pose, r'Ada.*<Picture 2> and <Picture 3>.*Bea.*<Picture 4>.*The target image')
        self.assertNotIn('<Picture 5>', pose)
        self.assertIn('partially preserved', pose)
        camera = studio._edit_prompt('Close-up of Ada', 'still', False, refs, True)
        self.assertIn('weak reference', camera)
        self.assertNotIn('same framing', camera)
        self.assertIn('Close-up of Ada', camera)

    def test_removal_describes_the_remaining_surface(self):
        text = studio._edit_prompt('remove the bench; the boards continue there', 'place', False)
        self.assertNotIn('remove the bench', text)
        self.assertIn('the boards continue there', text)
        self.assertIn('bench', text)

    def test_removals_without_a_clear_object_and_surface_are_preserved(self):
        for change in ('Remove the red color cast', 'Remove noise', 'Remove the scratches',
                       'Remove the scratches; the boards continue there', 'Remove the bench',
                       'Remove the bench; keep the same framing',
                       'Remove the color cast from the lamp; the floor continues there',
                       'Remove the red bench; the boards continue there'):
            with self.subTest(change=change):
                text = studio._edit_prompt(change, 'picture', False)
                self.assertTrue(text.endswith(change + '.'), text)
                self.assertNotIn('former position', text)
