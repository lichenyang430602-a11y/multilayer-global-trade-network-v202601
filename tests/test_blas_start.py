import os
import unittest
from unittest.mock import patch
from run import configure_runtime


class TestStartup(unittest.TestCase):
    def test_community_cap(self):
        with patch.dict(os.environ,{'SLURM_CPUS_PER_TASK':'32','OPENBLAS_NUM_THREADS':'1'},clear=True):
            for stage in ['prepare','temporal','figures','fitness','influence-product']:
                configure_runtime(stage)
                self.assertEqual(os.environ['OPENBLAS_NUM_THREADS'],'1')
            configure_runtime('communities')
            self.assertEqual(os.environ['OPENBLAS_NUM_THREADS'],'8')
            os.environ['GTN_N_JOBS']='3'
            configure_runtime('communities')
            self.assertEqual(os.environ['OPENBLAS_NUM_THREADS'],'3')
