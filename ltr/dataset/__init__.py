import os

_LTR_ROOT = os.path.dirname(os.path.dirname(__file__))
__path__ = [os.path.join(_LTR_ROOT, "train", "dataset")]

from ltr.train.dataset import HOT20, HOT23, IMEC25
