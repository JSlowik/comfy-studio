import unittest
from unittest.mock import patch, Mock
import os
import h3r_llm as h
import mumpitz_studio_mcp as studio


class Handoff(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch('h3r_router._pending', None))

    def test_roots(self):
        home = os.path.abspath('Profiles' if os.name == 'nt' else 'profiles')
        with patch.object(h, 'hermes_home', return_value=os.path.join(home, 'local')):
            self.assertEqual(list(h.managed_homes()), [os.path.join(home, 'local'), os.path.dirname(home)])

    def test_pause(self):
        from h3r_router import pause, HandoffError
        request = Mock(return_value={'data': [{'id': 'a', 'status': {'value': 'loaded'}}]})
        with self.assertRaises(HandoffError):
            pause(request, lambda: 3, timeout=0)
        for after in (3, 25):
            request = Mock(side_effect=[{'data': [{'id': 'a', 'status': {'value':'loaded'}}]},
                                        [{'is_processing':False}], {}, {'data':[{'id':'a','status':'unloaded'}]}])
            free = Mock(side_effect=[3, after])
            if after == 3:
                with self.assertRaises(HandoffError):
                    pause(request, free, timeout=0)
            else:
                self.assertTrue(pause(request, free, timeout=0))
                request.assert_any_call('/models/unload', {'model':'a'})

    def test_busy_or_ambiguous(self):
        from h3r_router import pause, HandoffError
        for count in [1, 2]:
            request = Mock(side_effect=[{'data':[{'id':i,'status':'loaded'} for i in ('a','b')[:count]]}, [{'is_processing':True}]])
            with self.assertRaises(HandoffError):
                pause(request, lambda: 4)
            self.assertTrue(all(c.args[0] != '/models/unload' for c in request.call_args_list))

    def test_wrong_process_cannot_receive_headers(self):
        from h3r_router import Router, HandoffError
        path = Mock()
        path.read_text.return_value = '{}'
        with patch('http.client.HTTPConnection') as conn, patch('psutil.Process') as proc:
            proc.return_value.create_time.return_value = 99
            with self.assertRaises(HandoffError):
                Router(path, 1234, 1, 10)('/models')
            conn.return_value.request.assert_not_called()

    def test_block_submission_on_failed_verification(self):
        import h3r_router
        with patch.object(studio, 'LIVE', True), patch.object(studio, 'UNLOAD_LLM', 'always'), \
                patch.object(studio, '_llama_port', return_value=1234), \
                patch.object(h3r_router, 'managed', side_effect=h3r_router.HandoffError('not verified')), \
                patch.object(studio, '_http') as http:
            with self.assertRaises(studio.MemoryFloorError):
                studio._maybe_unload_llm()
            http.assert_not_called()

    def test_retry_cannot_submit_until_vram_recovers(self):
        import h3r_router as r
        import h3r_location360 as hl
        unloaded = {'data': [{'id': 'a', 'status': 'unloaded'}]}
        router = Mock(side_effect=[{'data': [{'id': 'a', 'status': 'loaded'}]},
                                   [{'is_processing': False}], None, unloaded, unloaded, unloaded])
        with patch.object(studio, 'LIVE', True), patch.object(studio, 'UNLOAD_LLM', 'always'), \
                patch.object(studio, '_llama_port', return_value=1234), patch.object(r, 'managed', return_value=router), \
                patch.object(studio, '_mem_now', return_value={'gpu_free': 3}), patch.object(studio, '_wait_for_queue'), \
                patch.object(studio, '_profile', return_value={}), patch.object(hl, 'fit_text_encoder'), patch.object(hl, 'fit_dit'), \
                patch.object(studio, '_http', side_effect=AssertionError('submitted too early')) as http:
            with self.assertRaises(r.HandoffError):
                r.pause(router, lambda: 3, timeout=0)
            with self.assertRaises(studio.MemoryFloorError):
                studio._queue_and_wait_inner({}, _retrying=True)
            http.assert_not_called()
            self.assertTrue(r.pause(router, lambda: 25, timeout=0))

    def test_disabled(self):
        with patch.object(studio, 'UNLOAD_LLM', 'never'), patch.object(studio, '_unload_llm') as unload:
            self.assertFalse(studio._maybe_unload_llm())
            unload.assert_not_called()
