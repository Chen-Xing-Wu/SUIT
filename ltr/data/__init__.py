import os

_LTR_ROOT = os.path.dirname(os.path.dirname(__file__))
__path__ = [os.path.join(_LTR_ROOT, "train", "data")]

from ltr.train.data import LTRLoader, hsi_loader, jpeg4py_loader
