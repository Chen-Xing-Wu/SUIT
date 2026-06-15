import os

_LTR_ROOT = os.path.dirname(os.path.dirname(__file__))
__path__ = [os.path.join(_LTR_ROOT, "train", "admin")]

from ltr.train.admin.environment import env_settings
