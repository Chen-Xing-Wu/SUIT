from . import BaseActor
import torch
import numpy as np


class TranstActor(BaseActor):
    """Actor for training TransT/SUIT style trackers."""

    def __call__(self, data):
        """
        args:
            data - The input data, should contain the fields 'search_images', 'template_images', 'search_anno'.

        returns:
            loss    - the training loss
            states  -  dict containing detailed losses
        """
        outputs = self.net(data['search_images'], data['template_images'])

        # generate labels
        targets = []
        targets_origin = data['search_anno']
        for i in range(len(targets_origin)):
            h, w = data['search_images'][i][0].shape
            target_origin = targets_origin[i].clone().reshape([1, -1])
            target = {}
            target_origin[0][0] += target_origin[0][2] / 2
            target_origin[0][0] /= w
            target_origin[0][1] += target_origin[0][3] / 2
            target_origin[0][1] /= h
            target_origin[0][2] /= w
            target_origin[0][3] /= h
            target['boxes'] = target_origin
            label = torch.tensor(np.array([0]), device=data['search_anno'].device)
            target['labels'] = label
            targets.append(target)

        # Compute loss
        # outputs:(center_x, center_y, width, height)
        spectral_data = {
            'search_images': data['search_images'],
            'template_images': data['template_images'],
            'template_boxes': data['template_anno'],
        }
        loss_dict = self.objective(outputs, targets, spectral_data=spectral_data)
        weight_dict = self.objective.weight_dict
        losses = sum(loss_dict[k] * weight_dict[k] for k in loss_dict.keys() if k in weight_dict)

        # Return training stats
        stats = {'Loss/total': losses.item(),
                 'Loss/ce': loss_dict['loss_ce'].item(),
                 'Loss/bbox': loss_dict['loss_bbox'].item(),
                 'Loss/giou': loss_dict['loss_giou'].item(),
                 'iou': loss_dict['iou'].item()
                 }
        if 'loss_spectral' in loss_dict:
            stats['Loss/spectral'] = loss_dict['loss_spectral'].item()

        return losses, stats
