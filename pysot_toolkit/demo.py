from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals
import os
import sys
env_path = os.path.join(os.path.dirname(__file__), '..')
print(env_path)
if env_path not in sys.path:
    sys.path.append(env_path)
import argparse
import os

import cv2
import torch
import re
import numpy as np
from tqdm import tqdm
from PIL import Image  
import time

from pysot_toolkit.bbox import get_axis_aligned_bbox
from pysot_toolkit.trackers.tracker import Tracker
from pysot_toolkit.trackers.net_wrappers import NetWithBackbone
from glob import glob

torch.set_num_threads(1)

parser = argparse.ArgumentParser(description='tracking demo')
parser.add_argument('--config', type=str, default='experiments/siamban_r50_l234/config.yaml', help='config file')
parser.add_argument('--snapshot', type=str,default="checkpoints/ltr/transt/transt/TransTspec_fusion_gate_ep0035.pth.tar", help='model name')
parser.add_argument('--video_name', default='', type=str,  help='videos or image files')
parser.add_argument('--video_path', default='/mnt/data_4/mozhenrong/dataset/IMEC25Dataset', type=str,help='videos or image path')
parser.add_argument('--save', action='store_true',help='whether visualzie result')
args = parser.parse_args()

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
seed = 12345
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
np.random.seed(seed)

suffix_foldName = 'img'
imageFilter = '*.jpg*'
result_path = 'result_fusion_spec.txt'

def X2Cube(img, cellNum=4):

    B = [cellNum, cellNum]
    skip = [cellNum, cellNum]
    # Parameters
    M, N = img.shape
    col_extent = N - B[1] + 1
    row_extent = M - B[0] + 1

    # Get Starting block indices
    start_idx = np.arange(B[0])[:, None] * N + np.arange(B[1])

    # Generate Depth indeces
    didx = M * N * np.arange(1)
    start_idx = (didx[:, None] + start_idx.ravel()).reshape((-1, B[0], B[1]))

    # Get offsetted indices across the height and width of input array
    offset_idx = np.arange(row_extent)[:, None] * N + np.arange(col_extent)

    # Get all actual indices & index into input array for final output
    out = np.take(img, start_idx.ravel()[:, None] + offset_idx[::skip[0], ::skip[1]].ravel())
    out = np.transpose(out)
    img = out.reshape(M//cellNum, N//cellNum, cellNum*cellNum)
    img = img / img.max() * 255
    return img

def get_gt_txt(gt_filename):
    with open(gt_filename, 'r') as f:
            gt_arr = []
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = re.split(r'[, \t]+', line)
                coords = list(map(int, parts))
                coords_hsi = [x / 5 for x in coords]
                gt_arr.append(coords_hsi)
    return gt_arr

def get_frames(video_name, cellNum=5):
    images = glob(os.path.join(video_name, '*.tif*'))
    images = sorted(images, key=lambda x: int(x.split('/')[-1].split('.')[0]))
    frameNameArr = []
    for img in images:
        frameNameArr.append(img)
    return frameNameArr


def get_frames_Color(video_name):
    images = glob(os.path.join(video_name, '*.jp*'))
    images = sorted(images,
                    key=lambda x: int(x.split('/')[-1].split('.')[0]))
    frameNameArr = []
    for img in images:
        # frame = cv2.imread(img)
        frameNameArr.append(img)
    return frameNameArr

def cal_iou(box1, box2):
    r"""

    :param box1: x1,y1,w,h
    :param box2: x1,y1,w,h
    :return: iou
    """
    x11 = box1[0]
    y11 = box1[1]
    x21 = box1[0] + box1[2] - 1
    y21 = box1[1] + box1[3] - 1
    area_1 = (x21 - x11 + 1) * (y21 - y11 + 1)

    x12 = box2[0]
    y12 = box2[1]
    x22 = box2[0] + box2[2] - 1
    y22 = box2[1] + box2[3] - 1
    area_2 = (x22 - x12 + 1) * (y22 - y12 + 1)

    x_left = max(x11, x12)
    x_right = min(x21, x22)
    y_top = max(y11, y12)
    y_down = min(y21, y22)

    inter_area = max(x_right - x_left + 1, 0) * max(y_down - y_top + 1, 0)
    iou = inter_area / (area_1 + area_2 - inter_area)
    return iou

def cal_success(iou):
    success_all = []
    overlap_thresholds = np.arange(0, 1.05, 0.05)
    for overlap_threshold in overlap_thresholds:
        success = sum(np.array(iou) > overlap_threshold) / len(iou)
        success_all.append(success)
    return np.array(success_all)

def save_results(auc_values, video_dir_arr):
    with open(result_path, 'a') as f:
        for idx, auc in enumerate(auc_values):
            if idx == len(auc_values) -1:
                line = "{} sequence mean = {}\n".format(idx +1, auc)
            else:
                line = "video = {}, auc = {}\n".format(video_dir_arr[idx], auc)
            f.write(line)
    f.close()   

def calAUC(gtArr,resArr,video_dir_arr,lent, FPS):
    # ------------ starting evaluation  -----------
    success_all_video = []
    auc_all = []
    for idx in range(lent):
        result_boxes = resArr[idx]
        result_boxes_gt = gtArr[idx]
        result_boxes_gt = [np.array(box) for box in result_boxes_gt]
        iou = list(map(cal_iou, result_boxes, result_boxes_gt))
        success = cal_success(iou)
        auc = np.mean(success)
        success_all_video.append(success)
        auc_all.append(auc)
        with open('result_transt_false_35.log', 'a') as f:
            print('video = ', video_dir_arr[idx], ' , auc = ', auc, 'FPS=', FPS[idx],file=f)
        print ('video = ',video_dir_arr[idx],' , auc = ',auc, 'FPS=', FPS[idx])

    with open('result_transt_false_35.log', 'a') as f:
        print('np.mean(success_all_video) = ', np.mean(success_all_video), 'fps_mean=', np.mean(FPS),file=f)
    print('np.mean(success_all_video) = ', np.mean(success_all_video), 'fps_mean=', np.mean(FPS))
    auc_all.append(np.mean(success_all_video))
    save_results(auc_all, video_dir_arr)

def track_once(video_Arr, gtArr):
    print ('net_path = ', args.snapshot)
    net = NetWithBackbone(net_path=args.snapshot , use_gpu=True)
    tracker = Tracker(name='TransT', net=net, window_penalty=0.49, exemplar_size=128, instance_size=256)

    video_name = video_Arr.split('/')[-1]

    model_name = 'result_transt_false_35'
    save_det_path = './demo/' + model_name + '/' + video_name + '.txt'
    if not os.path.exists('./demo/' + model_name):
        os.makedirs('./demo/' + model_name)
    # raise Exception
    det_arr = []
    f = open(save_det_path,'w')

    first_frame = True
    cnt = -1
    frameNameArr_hsi = get_frames(os.path.join(video_Arr, 'imgs'), cellNum=5)
    print ('frameNameArr_hsi = ', len(frameNameArr_hsi))
    
    total_time = 0.0
    total_frames = 0
    for frame in tqdm(range(len(frameNameArr_hsi))):
        with Image.open(frameNameArr_hsi[frame]) as img:
            frame = np.array(img)
        img_nir = X2Cube(frame, cellNum=5)

        cnt += 1
        if first_frame:
            gt_bbox = gtArr[0]
            cx, cy, w, h = get_axis_aligned_bbox(np.array(gt_bbox))
            gt_bbox_ = [cx-w/2, cy-h/2, w, h]
            init_info = {'init_bbox':gt_bbox_}
            start_time = time.time()
            tracker.initialize(img_nir, init_info)
            if cnt > 0: 
                total_time += time.time() - start_time
                total_frames += 1
            print ('init_info = ', init_info)

            first_gt = gtArr[0]
            det_arr.append(first_gt)
            for tmp in first_gt:
                f.write(str(tmp)+'\t')
            f.write('\n')
            first_frame = False
        else:
            start_time = time.time()
            outputs = tracker.track(img_nir)
            total_time += time.time() - start_time
            total_frames += 1
            bbox = outputs['target_bbox'] 
            det_arr.append(bbox)
            for tmp in bbox:
                f.write(str(tmp)+'\t')
            f.write('\n')
    f.close()
    if total_frames > 0:
        fps = total_frames / total_time
    return det_arr, fps



def overlap_ratio(rect1, rect2):
    '''
    Compute overlap ratio between two rects
    - rect: 1d array of [x,y,w,h] or
            2d array of N x [x,y,w,h]
    '''

    if rect1.ndim == 1:
        rect1 = rect1[None, :]
    if rect2.ndim == 1:
        rect2 = rect2[None, :]

    left = np.maximum(rect1[:, 0], rect2[:, 0])
    right = np.minimum(rect1[:, 0] + rect1[:, 2], rect2[:, 0] + rect2[:, 2])
    top = np.maximum(rect1[:, 1], rect2[:, 1])
    bottom = np.minimum(rect1[:, 1] + rect1[:, 3], rect2[:, 1] + rect2[:, 3])

    intersect = np.maximum(0, right - left) * np.maximum(0, bottom - top)
    union = rect1[:, 2] * rect1[:, 3] + rect2[:, 2] * rect2[:, 3] - intersect
    iou = np.clip(intersect / union, 0, 1)
    return iou

def getVdsArr_GtArr(video_root_path):
    root = video_root_path 
    video_dir_arr = []
    gtArr = []
    dir_arr = os.listdir(root)
    dir_arr.sort()
    for d in dir_arr:
        path = os.path.join(root, d)
        if os.path.isdir(path):
            video_dir_arr.append(path)

    for video_name in video_dir_arr:
        gt_path = video_name + '/groundtruth_rect.txt'
        gt = get_gt_txt(gt_path)
        gtArr.append(gt)
    return video_dir_arr, gtArr

def main():
    video_modal_path = os.path.join(args.video_path, 'test')
    video_dir_arr_hsi, gtArr_hsi = getVdsArr_GtArr(video_modal_path)
    detArr = []
    FPS = []
    for i in range(len(video_dir_arr_hsi)): 
        print ('dealing with','--', video_dir_arr_hsi[i].split('/')[-1])
        detRes,fps = track_once(video_dir_arr_hsi[i], gtArr_hsi[i])
        overlap_arr = []
        for cnt in range(len(detRes)):
            overlap_arr.append(overlap_ratio(np.array(gtArr_hsi[i][cnt]), np.array(detRes[cnt]))[0])
        detArr.append(detRes)
        FPS.append(fps)
        # with open('result_transt.log', 'a') as f:
        #     print('video_dir_arr_nir = ', video_dir_arr_hsi[i], ' , overlap_arr = ', np.array(overlap_arr).mean(),file=f)
        # print ('video_dir_arr_nir = ',video_dir_arr_hsi[i],' , overlap_arr = ',np.array(overlap_arr).mean())
    calAUC(gtArr_hsi, detArr,video_dir_arr_hsi,len(video_dir_arr_hsi), FPS)

# CUDA_VISIBLE_DEVICES=1 nohup python -u tools/demo.py --config experiments/siamban_r50_l234/config.yaml --snapshot experiments/siamban_r50_l234/model.pth --video_path ../../hsi_data_whisper/test/test50/test_HSI/ > nohup.test.0_35.log 2>&1 &
# python -u pysot_toolkit/demo.py --video_path /data/lizf/HOT/dataset/test/testColor/
if __name__ == '__main__':
    main()
