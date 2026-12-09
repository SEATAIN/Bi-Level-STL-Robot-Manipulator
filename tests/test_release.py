"""Meaningful public-interface checks; no paper success claims or GPU use."""
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from franka_sim.backend import ROOT, REGISTRY, load_weights, new_cases, validate_config
from franka_sim.cli import public_record


class ReleaseTests(unittest.TestCase):
    def preset(self,name):return json.loads((ROOT/REGISTRY[name]['config']).read_text())

    def test_partial_run_has_no_success_claim(self):
        value=public_record(dict(trial=0,success=False,rho=-1,full_original_horizon=False))
        self.assertIsNone(value['success']);self.assertIsNone(value['rho'])

    def test_low_only_does_not_open_a_model(self):
        self.assertIsNone(load_weights('maze','01','/definitely/not/a/model.msgpack'))

    def test_custom_initial_states_use_custom_home(self):
        c=self.preset('reach_avoid');c['home'][0]+=.05;c['evaluation']['initial_jitter_rad']=0
        self.assertEqual(new_cases('reach_avoid',c,1)[0]['q'],c['home'])

    def test_invalid_stl_window_is_rejected(self):
        c=self.preset('reach_avoid');c['task_spec']['clauses'][0]['interval'][1]+=1
        with self.assertRaises(ValueError):validate_config('reach_avoid',c)

    def test_incompatible_target_width_is_rejected(self):
        c=self.preset('reach_avoid');c['target_names'].pop()
        with self.assertRaises(ValueError):validate_config('reach_avoid',c)

    def test_maze_fixed_hold_feature_contract(self):
        c=self.preset('maze');c['task_spec']['clauses'][-1]['interval'][0]-=.05
        with self.assertRaises(ValueError):validate_config('maze',c)

    def test_inference_exports_have_no_optimizer(self):
        from flax.serialization import msgpack_restore
        for scene,entry in REGISTRY.items():
            state=msgpack_restore((ROOT/entry['model']).read_bytes())
            self.assertEqual(set(state),{'actor','critic','elite_times','elite_scores','iteration'})
            self.assertEqual(set(state['actor']),{'params'})
            self.assertEqual(set(state['critic']),{'params'})

    def test_evaluation_viewer_closes_when_an_episode_fails(self):
        import tempfile
        from types import SimpleNamespace
        from unittest.mock import patch, Mock
        from franka_sim.cli import evaluate
        viewer=Mock()
        args=SimpleNamespace(scene='reach_avoid',device='cuda',config=None,model=None,
            trials=1,methods=['11'],viewer=True,save_traces=False)
        with tempfile.TemporaryDirectory() as output:
            args.output=output
            with patch('franka_sim.cli.prepare'), patch('franka_sim.cli.load_weights'), \
                 patch('franka_sim.cli.Viewer',return_value=viewer), \
                 patch('franka_sim.cli.runner',return_value=Mock(side_effect=RuntimeError('episode stopped'))):
                with self.assertRaisesRegex(RuntimeError,'episode stopped'):
                    evaluate(args)
        viewer.close.assert_called_once()


if __name__=='__main__':unittest.main()
