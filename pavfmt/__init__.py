import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # numpy sets 34 MB aside for each of its threads and is no faster with them here
