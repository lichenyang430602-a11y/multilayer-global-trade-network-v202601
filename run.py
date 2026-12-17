#!/usr/bin/env python3
"""Set the community BLAS startup count before importing numerical libraries."""
import os
import sys


def configure_runtime(stage):
    if stage != 'communities':
        return
    workers = max(1, int(os.environ.get('GTN_N_JOBS') or
                         os.environ.get('SLURM_CPUS_PER_TASK') or '1'))
    os.environ['OPENBLAS_NUM_THREADS'] = str(min(8, workers))
    print(f"Communities workers={workers}, OPENBLAS_NUM_THREADS={min(8, workers)} before numerical imports", flush=True)


if __name__ == '__main__':
    configure_runtime('communities' if 'communities' in sys.argv[1:] else None)
    from gtn.cli import main
    main()
