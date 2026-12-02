"""Execute the actual AIV scheduler with deliberately delayed B consumers.

Row versions from other workers may be ready while this worker's previous
Apply still reads its rotation. This host model checks storage lifetime only;
real device tests cover Q arithmetic, cache visibility and pipeline events.
"""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class QPipelineLifetimeTests(unittest.TestCase):
    def test_round_transition_waits_before_reusing_pending_rotation(self):
        project = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shutil.copyfile(project / 'core_local_pipeline.hpp', root / 'core_local_pipeline.hpp')
            shutil.copyfile(project / 'core_local_schedule.hpp', root / 'core_local_schedule.hpp')
            (root / 'core_local_sync.hpp').write_text('')
            (root / 'q_accumulation_pipeline.hpp').write_text('')
            source = root / 'lifetime.cpp'
            source.write_text(r'''
#include <cassert>
#include <cstdint>
#include <map>
#define __aicore__
#define __DAV_C220_VEC__
#include "core_local_schedule.hpp"
int groups = 4;
int GetBlockIdx() { return 2; }
int GetBlockNum() { return groups; }
namespace blocked_jacobi {
int pendingJob = -1, parameters = 0;
class FusedVector {
public:
    bool ParametersJob(int job, int, float, bool, int, bool) {
        assert(job != pendingJob && "overwrote R before its B Apply");
        ++parameters;
        return true;
    }
};
class CoreSignals {
    std::map<int64_t, int> tokenJob;
    int epoch = 0, ownedJobs = 0;
public:
    explicit CoreSignals(int jobs) {
        while (WorkerJob(GetBlockIdx(), ownedJobs, groups) < jobs) ++ownedJobs;
        assert(ownedJobs > 0);
    }
    int QReleased() { return 5; }
    bool WaitAtLeast(int, int64_t) { return true; }
    int Version(int block) { return 100 + block; }
    int GramRequest(int) { return 1; }
    int GramAck(int) { return 2; }
    int ApplyRequest(int) { return 3; }
    int ApplyAck(int) { return 4; }
    bool Wait(int line, int64_t value) {
        if (line >= 100) epoch = value; // Other workers release these rows.
        if (line == 4) pendingJob = -1; // Delayed Cube consumes R.
        return true;
    }
    int64_t Read(int) { return epoch; }
    void Publish(int line, int64_t token) {
        if (line == 1) {
            const int ordinal = (token - 1) % ownedJobs;
            tokenJob[token] = WorkerJob(GetBlockIdx(), ordinal, groups);
            assert(tokenJob[token] >= 0);
        }
        if (line == 3) {
            assert(pendingJob == -1 && "overwrote a live Apply mailbox");
            pendingJob = tokenJob[token < 0 ? -token : token];
        }
    }
};
}
#include "core_local_pipeline.hpp"
int main() {
    for (int jobs : {4, 12}) { // One job and two jobs on this AIV.
        blocked_jacobi::FusedVector vec;
        blocked_jacobi::CoreSignals signals(jobs);
        blocked_jacobi::parameters = 0;
        int64_t sequence = 0;
        for (int sweep = 0; sweep < 3; ++sweep)
            blocked_jacobi::VectorSweep(vec, signals, 8, jobs, sweep, 1, 1e-6f, sequence, false);
        assert(blocked_jacobi::pendingJob == -1);
        int owned = 0;
        while (blocked_jacobi::WorkerJob(GetBlockIdx(), owned, groups) < jobs) ++owned;
        assert(blocked_jacobi::parameters == 3 * 7 * owned);
    }
}
''')
            executable = root / 'lifetime'
            subprocess.run(['g++', '-std=c++17', '-O2', str(source), '-o', str(executable)], check=True)
            subprocess.run([str(executable)], check=True)


if __name__ == '__main__':
    unittest.main()
