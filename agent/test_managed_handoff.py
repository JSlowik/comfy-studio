import unittest
from unittest.mock import patch, Mock
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import psutil
import h3r_llm as h
import mumpitz_studio_mcp as studio


class Handoff(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch('h3r_router._pending', None))

    def test_roots(self):
        home = os.path.abspath('Profiles' if os.name == 'nt' else 'profiles')
        with patch.object(h, 'hermes_home', return_value=os.path.join(home, 'local')):
            self.assertEqual(list(h.managed_homes()), [os.path.join(home, 'local'), os.path.dirname(home)])

    def stopped_runtime(self):
        home = self.enterContext(TemporaryDirectory())
        path = Path(home) / 'runtimes' / 'llamacpp' / 'server.json'
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({'base_url': 'http://127.0.0.1:1234/v1', 'pid': 42,
                                    'create_time': 10, 'api_key': 'test-only'}), encoding='utf-8')
        self.enterContext(patch.dict(os.environ, HERMES_HOME=home, H3R_LLAMACPP_PORT='1234'))
        self.enterContext(patch.object(studio, 'LIVE', True))
        self.process = self.enterContext(patch('psutil.Process', side_effect=psutil.NoSuchProcess(42)))
        self.processes = self.enterContext(patch('psutil.process_iter', return_value=[]))
        self.connections = self.enterContext(patch('psutil.net_connections', return_value=[]))
        self.conn = self.enterContext(patch('http.client.HTTPConnection')).return_value
        self.conn.connect.side_effect = ConnectionRefusedError()
        self.http = self.enterContext(patch.object(studio, '_http', side_effect=ConnectionRefusedError()))

    def test_stopped_router_is_not_a_loaded_model(self):
        self.stopped_runtime()
        self.assertIsNone(studio._llama_state())
        self.assertIs(studio._unload_llamacpp(), False)
        self.assertIs(studio._managed_pause(1234), False)  # pre-submit recheck
        self.conn.connect.assert_not_called()
        self.http.assert_not_called()

    def test_reused_pid_without_a_listener(self):
        self.stopped_runtime()
        self.process.side_effect = None
        self.process.return_value.create_time.return_value = 20
        self.assertIs(studio._unload_llamacpp(), False)
        self.conn.connect.assert_not_called()

    def test_stale_record_does_not_mask_listener_or_worker(self):
        self.stopped_runtime()
        self.connections.return_value = [Mock(status=psutil.CONN_LISTEN, laddr=Mock(port=1234))]
        with self.assertRaises(studio.MemoryFloorError):
            studio._unload_llamacpp()
        self.connections.return_value = []
        self.processes.return_value = [Mock(info={'name': 'llama-server.exe', 'ppid': 42})]
        with self.assertRaises(studio.MemoryFloorError):
            studio._unload_llamacpp()
        self.conn.request.assert_not_called()
        self.http.assert_not_called()

    def test_unreachable_live_router_is_unknown_not_a_key_challenge(self):
        self.stopped_runtime()
        self.process.side_effect = None
        self.process.return_value.create_time.return_value = 10
        state = studio._llama_state()
        self.assertIsNone(state['loaded'])
        self.assertFalse(state.get('keyed'))
        with self.assertRaises(studio.MemoryFloorError):
            studio._unload_llamacpp()
        self.process.side_effect = psutil.AccessDenied(42)
        with self.assertRaises(studio.MemoryFloorError):
            studio._managed_pause(1234)

    def test_stopped_router_cannot_clear_pending_release(self):
        import h3r_router as r
        self.stopped_runtime()
        with patch.object(r, '_pending', ('qwen', 3)):
            with self.assertRaisesRegex(studio.MemoryFloorError, 'Lost router during VRAM verification'):
                studio._managed_pause(1234)

    def test_no_loaded_model_never_requests_slots_or_unload(self):
        import h3r_router as r
        for response in [{'data': []}, {'models': []}, {'data': [{'id': 'qwen', 'status': 'unloaded'}]}]:
            router = Mock(return_value=response)
            self.assertIs(r.pause(router, lambda: 3), False)
            router.assert_called_once_with('/models')
        for response in [{}, {'data': None}, {'data': [{}]}, {'data': [{'id': 'qwen', 'status': 'loading'}]}]:
            router = Mock(return_value=response)
            with self.assertRaises(r.HandoffError):
                r.pause(router, lambda: 3)
            router.assert_called_once_with('/models')

    def test_unmanaged_router_never_unloads_a_transitioning_model(self):
        home = self.enterContext(TemporaryDirectory())
        with patch.dict(os.environ, HERMES_HOME=home, H3R_LLAMACPP_PORT='1234'), \
                patch.object(studio, 'LIVE', True), patch.object(studio, '_http') as http:
            for status in ('loading', 'unloading'):
                with self.subTest(status=status):
                    http.reset_mock()
                    http.return_value = json.dumps({'data': [{'id': 'qwen', 'status': {'value': status}}]})
                    with self.assertRaisesRegex(studio.MemoryFloorError, 'busy'):
                        studio._unload_llamacpp()
                    http.assert_called_once_with('http://127.0.0.1:1234/models', timeout=10)
                    self.assertIsNone(studio._llama_state()['loaded'])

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
