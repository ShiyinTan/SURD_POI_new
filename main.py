"""Public entry point for the fifteen-city experiment."""

import os

if __name__ == "__main__":
    for key in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[key] = "1"
    from surdpoi.cli import main

    main()
