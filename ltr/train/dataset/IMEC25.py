import os
import torch
import numpy as np
from glob import glob
import random
from collections import OrderedDict
from .base_video_dataset import BaseVideoDataset
from ltr.data import jpeg4py_loader, hsi_loader
from ltr.admin import env_settings

class IMEC25(BaseVideoDataset):
    """ IMEC25 dataset.
    """
    def __init__(self, root=None, image_loader=hsi_loader, split='train', use_falsecolor=False, data_fraction=None):
        """
        args:
            root - path to the lasot dataset.
            image_loader (jpeg4py_loader) -  The function to read the images. jpeg4py (https://github.com/ajkxyz/jpeg4py)
                                            is used by default.
            split - The dataset split. Options are 'train', 'val', 'test'
            use_falsecolor - whether to use false color image
            data_fraction - Fraction of dataset to be used. The complete dataset is used by default
        """
        super().__init__('IMEC25', root, image_loader)
        self.split = split
        self.HsiDataRootDir = os.path.join(root, split)
        self.use_falsecolor = use_falsecolor
        self.sequence_list = sorted(os.listdir(self.HsiDataRootDir))
        self.all_img_info_dic = self.getAllImageInfo()
        if data_fraction is not None:
            self.sequence_list = random.sample(self.sequence_list, int(len(self.sequence_list)*data_fraction))

    def getAllImageInfo(self):
        all_img_info_dic = {}
        for videoname in self.sequence_list:
            hsi_imgs = self.getImgs(os.path.join(self.HsiDataRootDir, videoname, 'imgs'), '.tif')
            gt_arr_hsi = self.getGTBox(os.path.join(self.HsiDataRootDir, videoname, 'groundtruth_rect.txt'))
            min_length = min(len(hsi_imgs), len(gt_arr_hsi))
            hsi_imgs = hsi_imgs[:min_length]      #处理IMEC25训练部分gt缺失问题
            all_img_info_dic[videoname] = {
                "anno-hsi": gt_arr_hsi,
                "hsi_images": hsi_imgs
            }
            if self.use_falsecolor: 
                hsi_fc_imgs = self.getImgs(os.path.join(self.HsiDataRootDir.replace('train', 'train-FalseColor'), videoname, 'img'), '.jpg')
                assert len(hsi_imgs) == len(gt_arr_hsi) and len(hsi_imgs) == len(hsi_fc_imgs), "Mismatch in HSI and false color images"
                all_img_info_dic[videoname]["hsi_fc"] = hsi_fc_imgs
        return all_img_info_dic
    
    def getImgs(self, videoname, suffix='.png'):
        imgTmpLis = os.listdir(videoname)
        imgLis = []
        for imgTmp in imgTmpLis:
            if imgTmp.find(suffix) != -1:
                imgLis.append(imgTmp)
        imgLis.sort()
        return imgLis

    def getGTBox(self, gt_filename):
        gt_arr = []
        with open(gt_filename, 'r') as f:
            for line in f:
                line = line.strip()
                if '\t' in line:
                    parts = line.split('\t')
                elif ',' in line:
                    parts = line.split(',')
                else:
                    continue  
                try:
                    coords = list(map(int, parts))
                    coords = [x / 5 for x in coords] 
                    gt_arr.append(coords)
                except ValueError:
                    continue  
        return np.array(gt_arr)

    def get_name(self):
        return 'imec25'

    def get_num_sequences(self):
        return len(self.sequence_list)

    def _get_anno(self, seq_id):
        bbox = self.all_img_info_dic[self.sequence_list[seq_id]]['anno-hsi']
        return bbox

    def get_sequence_info(self, seq_id):
        bbox = self._get_anno(seq_id)
        bbox = torch.Tensor(np.array(bbox))
        valid = (bbox[:, 2] > 0) & (bbox[:, 3] > 0)
        visible = valid.clone().byte()
        return {'bbox': bbox, 'valid': valid, 'visible': visible}

    def _get_frames(self, seq_id, frame_ids):
        frame_list = []
        for frame_id in frame_ids:
            frame_base = f'{frame_id+1:04d}'
            hsi_image_path = os.path.join(self.HsiDataRootDir, self.sequence_list[seq_id], 'imgs', f'{frame_base}.tif')
            hsi_image = self.image_loader(hsi_image_path, cellSize=5)
            if self.use_falsecolor:    
                image_path = os.path.join(self.HsiDataRootDir.replace('train', 'train-FalseColor'), self.sequence_list[seq_id], 'img', f'{frame_base}.jpg')
                hsi_fc_image = self.get_image_loader(image_path, cellSize=-1)
                frame = np.concatenate((hsi_fc_image, hsi_image), axis=2)
            else:
                frame = hsi_image

            frame_list.append(frame)
        return frame_list 


    def get_frames(self, seq_id, frame_ids, anno=None):
        frame_list = self._get_frames(seq_id, frame_ids)

        if anno is None:
            anno = self.get_sequence_info(seq_id)

        anno_frames = {}
        for key, value in anno.items():
            anno_frames[key] = [value[f_id, ...].clone() for f_id in frame_ids]

        object_meta = OrderedDict({'object_class_name': None,
                                   'motion_class': None,
                                   'major_class': None,
                                   'root_class': None,
                                   'motion_adverb': None})

        return frame_list, anno_frames, object_meta

