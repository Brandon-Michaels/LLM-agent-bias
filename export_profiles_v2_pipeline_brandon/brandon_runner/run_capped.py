"""Run a repo module with onnxruntime capped to N threads and no spin-waiting.

The job has 8 cores, but onnxruntime otherwise starts one thread per NODE core (~190) and thrashes.
Thread settings only; the module's computation is unchanged.
usage: python run_capped.py <module> [args...]
"""
import os, runpy, sys
import onnxruntime as ort

N = int(os.environ.get('ORT_THREADS', '8'))
_Orig = ort.InferenceSession


class Capped(_Orig):
    def __init__(self, path_or_bytes, sess_options=None, *a, **k):
        so = sess_options or ort.SessionOptions()
        so.intra_op_num_threads = N
        so.inter_op_num_threads = 1
        so.add_session_config_entry('session.intra_op.allow_spinning', '0')
        super().__init__(path_or_bytes, so, *a, **k)


ort.InferenceSession = Capped
mod = sys.argv[1]
sys.argv = [mod] + sys.argv[2:]
runpy.run_module(mod, run_name='__main__', alter_sys=True)
