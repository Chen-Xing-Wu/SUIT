import os

class EnvironmentSettings:
    def __init__(self):
        self.workspace_dir = os.getcwd()    # Base directory for saving network checkpoints.
        self.tensorboard_dir = self.workspace_dir + '/tensorboard/'    # Directory for tensorboard files.
        self.imec25_dir = '/mnt/data_3/wuzhenxing/Datasets/IMEC25Dataset/'
        self.hot20_dir = '/mnt/data_2/datasets/Hyperspectral_tracking/dataset/'
        self.hot23_dir = '/mnt/data_3/yuqianli/datasets/Hyperspectral_tracking/Whispers2023/training/'

