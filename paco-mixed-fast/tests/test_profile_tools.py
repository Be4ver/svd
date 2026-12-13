"""Offline checks for utilization, endpoint coverage and whole-program profiles."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from profile_fast import counters, gather, pipes
from profile_pipeline import extract


def write_csv(path, records):
    with path.open('w', newline='') as fp:
        writer = csv.DictWriter(fp, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


class TestProfiles(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def kernel(self, cycles, *, count=40):
        target = self.root/'msprof'/'fp32'/'00'
        target.mkdir(parents=True)
        info = target/'OpBasicInfo_001.csv'
        write_csv(info, [{'Op Name': 'sample', 'Op Type': 'mix', 'Task Duration(us)': '1200.5',
                          'Block Dim': 20, 'Mix Block Dim': 40, 'Device Id': 1}])
        write_csv(target/'PipeUtilization_001.csv', [
            {'aic_total_cycles': cycles if i<20 else 'NA', 'aiv_total_cycles': cycles,
             'aic_cube_ratio': 0.75 if i<20 else 'NA', 'aiv_vec_ratio': 0.5,
             'aic_time(us)': 1200 if i<20 else 'NA', 'aiv_time(us)': 1200}
            for i in range(count)])
        return info

    def test_short_task_aggregates_only_applicable_lanes(self):
        self.kernel(2**32-1)
        profile = gather(self.root)['msprof/fp32/00']
        self.assertTrue(profile['use_pipe_ratios'])
        self.assertEqual(profile['aic_cube_ratio'], 0.75)
        self.assertEqual(profile['aiv_vec_ratio'], 0.5)
        self.assertEqual(profile['duration_us'], 1200.5)

    def test_long_task_excludes_ratios_and_preserves_duration(self):
        profile = pipes(self.kernel(2**32))
        self.assertFalse(profile['use_pipe_ratios'])
        self.assertIsNone(profile['aic_cube_ratio'])
        self.assertIsNone(profile['aiv_vec_ratio'])
        self.assertEqual(profile['aic_time(us)'], 1200)
        self.assertEqual(profile['duration_us'], 1200.5)

    def test_missing_vector_endpoint_is_an_error(self):
        with self.assertRaisesRegex(ValueError, 'missing'):
            pipes(self.kernel(314000, count=39))

    def test_pipeline_export_preserves_the_original_csv(self):
        info = self.kernel(50000)
        dest = self.root/'export'
        facts = extract(self.root/'msprof',dest)
        self.assertEqual(len(facts),1)
        self.assertEqual(facts[0]['op'],'sample')
        self.assertEqual((dest/'raw'/'001'/'OpBasicInfo.csv').read_bytes(),info.read_bytes())
        self.assertTrue((dest/'raw'/'001'/'PipeUtilization.csv').is_file())

    def test_rejects_repeated_counter_rows(self):
        path = self.root/'stage3_profile.csv'
        records = [dict(actor=actor,rep=0,sweep=0,index=i,
                        aic_total_cycles=75 if actor=='aic' else '',
                        aiv_total_cycles=100 if actor=='aiv' else '')
                   for actor,n in [('aic',20),('aiv',40)] for i in range(n)]
        write_csv(path,records)
        self.assertEqual(counters(path)['aic_total_cycles'],1500)
        self.assertEqual(counters(path)['aiv_total_cycles'],4000)
        records[-1]=records[-2]
        write_csv(path,records)
        with self.assertRaisesRegex(ValueError,'incomplete stage counters'):
            counters(path)


if __name__=='__main__':
    unittest.main()
