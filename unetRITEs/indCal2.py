import numpy as np
import sklearn
import csv
from sklearn.metrics import roc_curve, auc, roc_auc_score
from skimage.morphology import skeletonize, erosion, dilation
from sklearn.metrics import f1_score, accuracy_score
from skimage.morphology import square
import skimage
import scipy
import scipy.ndimage
from scipy.ndimage import binary_erosion, distance_transform_edt
import cv2


# Order of the metrics written to the csv files.
METRIC_NAMES = ['Acc', 'Sens', 'Spec', 'AUC', 'boundary F1', 'HD95', 'ASSD']


def _binary_surface(mask):
    '''
    Return the boundary (surface) pixels of a 2D binary mask.
    A pixel is a boundary pixel when it belongs to the mask and at least one
    of its 8 neighbours does not.
    '''
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return np.zeros(mask.shape, dtype=bool)
    eroded = binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)
    return mask & ~eroded


def _surface_distances(gt_mask, pred_mask):
    '''
    Distances in pixels from every predicted surface pixel to the closest
    ground-truth surface pixel and from every ground-truth surface pixel to
    the closest predicted surface pixel.
    Returns (None, None) when either surface is empty.
    '''
    gt_surface = _binary_surface(gt_mask)
    pred_surface = _binary_surface(pred_mask)
    if not gt_surface.any() or not pred_surface.any():
        return None, None
    # distance_transform_edt(~surface)[p] = distance from p to the closest surface pixel
    dist_to_gt = distance_transform_edt(~gt_surface)
    dist_to_pred = distance_transform_edt(~pred_surface)
    return dist_to_gt[pred_surface], dist_to_pred[gt_surface]


def _boundary_metrics(gt_mask, pred_mask, tolerance=2.0):
    '''
    Boundary F1 (tolerance based), HD95 and ASSD between two binary masks.
    - gt_mask / pred_mask: boolean arrays of the same shape
    - tolerance: distance in pixels within which a boundary pixel counts as matched
    Returns (boundary F1, HD95, ASSD); HD95 and ASSD are NaN when one mask is
    empty while the other is not.
    '''
    gt_mask = np.asarray(gt_mask, dtype=bool)
    pred_mask = np.asarray(pred_mask, dtype=bool)

    if not gt_mask.any() and not pred_mask.any():
        # both empty: perfect agreement
        return 1.0, 0.0, 0.0

    dist_pred_to_gt, dist_gt_to_pred = _surface_distances(gt_mask, pred_mask)
    if dist_pred_to_gt is None:
        # one mask is empty
        return 0.0, np.nan, np.nan

    precision = float(np.mean(dist_pred_to_gt <= tolerance))
    recall = float(np.mean(dist_gt_to_pred <= tolerance))
    if precision + recall == 0:
        boundary_f1 = 0.0
    else:
        boundary_f1 = 2.0 * precision * recall / (precision + recall)

    all_distances = np.concatenate([dist_pred_to_gt, dist_gt_to_pred])
    hd95 = float(np.percentile(all_distances, 95))
    assd = float((np.mean(dist_pred_to_gt) + np.mean(dist_gt_to_pred)) / 2.0)
    return boundary_f1, hd95, assd


def _mean_two(value_a, value_b):
    '''
    Mean of an artery value and a vein value. A value that is undefined (NaN)
    for one class is skipped; the result is NaN only when both are NaN.
    '''
    if np.isnan(value_a) and np.isnan(value_b):
        return np.nan
    return float(np.nanmean([value_a, value_b]))


def _roc_auc(gt_mask, score):
    '''
    Pixel-wise ROC-AUC of one class over the whole image. NaN when the ground
    truth contains only one class (AUC is undefined).
    '''
    gt_mask = np.asarray(gt_mask, dtype=bool)
    if gt_mask.any() and not gt_mask.all():
        return float(roc_auc_score(gt_mask.ravel(), np.asarray(score, dtype=np.float64).ravel()))
    return np.nan


def evaluation_code(prediction, groundtruth):
    '''
    Function to evaluate the performance of AV predictions with a given ground truth
    - prediction: should be an image array of [dim1, dim2, img_channels = 3] with arteries in red and veins in blue
    - groundtruth: same as above

    Only the three metrics computed by metrics1 are returned, in the order
    [Acc, Sens, Spec]. Their computation is kept exactly as the original metrics1.
    '''

    encoded_pred = np.zeros(prediction.shape[:2], dtype=int)
    encoded_gt = np.zeros(groundtruth.shape[:2], dtype=int)

    # convert white pixels to green pixels (which are ignored)
    white_ind = np.where(
        np.logical_and(groundtruth[:, :, 0] > 0, groundtruth[:, :, 1] > 0, groundtruth[:, :, 2] > 0))
    groundtruth[white_ind] = [0, 0, 255]

    # translate the images to arrays suited for sklearn metrics
    arteriole = np.where(np.logical_and(groundtruth[:, :, 0] > 0, groundtruth[:, :, 1] == 0))
    encoded_gt[arteriole] = 1
    venule = np.where(np.logical_and(groundtruth[:, :, 1] > 0, groundtruth[:, :, 0] == 0))
    encoded_gt[venule] = 2

    arteriole = np.where(prediction[:, :, 0] > 0.5)
    encoded_pred[arteriole] = 1
    venule = np.where(prediction[:, :, 1] > 0.5)
    encoded_pred[venule] = 2

    # metrics over full image (the original metrics1 block, unchanged)
    iny = np.logical_and(encoded_gt > 0, encoded_pred > 0)
    MCM = sklearn.metrics.confusion_matrix(encoded_gt[np.where(iny)].flatten(), encoded_pred[np.where(iny)].flatten())
    tn_sum = MCM[0, 0]
    fp_sum = MCM[0, 1]

    tp_sum = MCM[1, 1]
    fn_sum = MCM[1, 0]
    qu = 1  # (tp_sum+fn_sum)/(tp_sum+fn_sum+tn_sum+fp_sum)
    rec = np.sum(tp_sum / (tp_sum + fn_sum) * qu)
    pre = np.sum(tp_sum / (tp_sum + fp_sum) * qu)
    metrics1 = [np.sum((tp_sum + tn_sum) / (tn_sum + fp_sum + tp_sum + fn_sum) * qu), 2 * rec * pre / (rec + pre),
                np.sum(tn_sum / (tn_sum + fp_sum) * qu), np.sum(tp_sum / (tp_sum + fn_sum) * qu)]

    # metrics1 = [Acc, F1, Spec, Sens]
    return [float(metrics1[0]), float(metrics1[3]), float(metrics1[2])]


def av_metrics(prediction, groundtruth, tolerance=2.0):
    '''
    Compute AUC, boundary F1, HD95 and ASSD for the artery and the vein, directly
    from the raw prediction and ground truth of one image.

    - prediction: y_p_2[ii][0], [dim1, dim2, 3] network output. Channels 0 and 1
      are the artery and vein probability maps, background pixels included.
    - groundtruth: y_t_2[ii][0], [dim1, dim2, 3] label.
    - tolerance: distance in pixels within which a boundary pixel counts as matched.

    Unlike Acc/Sens/Spec (which only look at pixels where both ground truth and
    prediction are vessel), all pixels of the image are taken into account here,
    so the background is part of the negatives used by AUC.

    Returns [AUC, boundary F1, HD95, ASSD], averaged over artery and vein.
    '''
    prediction = np.asarray(prediction)
    groundtruth = np.asarray(groundtruth)

    prob_artery = prediction[:, :, 0].astype(np.float64)
    prob_vein = prediction[:, :, 1].astype(np.float64)

    gt_artery = np.logical_and(groundtruth[:, :, 0] > 0, groundtruth[:, :, 1] == 0)
    gt_vein = np.logical_and(groundtruth[:, :, 1] > 0, groundtruth[:, :, 0] == 0)

    pred_artery = prob_artery > 0.5
    pred_vein = prob_vein > 0.5

    auc_artery = _roc_auc(gt_artery, prob_artery)
    auc_vein = _roc_auc(gt_vein, prob_vein)

    bf1_artery, hd95_artery, assd_artery = _boundary_metrics(gt_artery, pred_artery, tolerance)
    bf1_vein, hd95_vein, assd_vein = _boundary_metrics(gt_vein, pred_vein, tolerance)

    return [_mean_two(auc_artery, auc_vein),
            _mean_two(bf1_artery, bf1_vein),
            _mean_two(hd95_artery, hd95_vein),
            _mean_two(assd_artery, assd_vein)]


def evaluation_code2(prediction, groundtruth):
    prediction = np.reshape(prediction, [-1, 3])
    groundtruth = np.reshape(groundtruth, [-1, 3])
    MCM = sklearn.metrics.multilabel_confusion_matrix(groundtruth, prediction)
    tn_sum = MCM[:2, 0, 0]
    fp_sum = MCM[:2, 0, 1]

    tp_sum = MCM[:2, 1, 1]
    fn_sum = MCM[:2, 1, 0]
    rec = np.average(tp_sum / (tp_sum + fn_sum))
    pre = np.average(tp_sum / (tp_sum + fp_sum))
    metrics1 = [np.average((tp_sum + tn_sum) / (tn_sum + fp_sum + tp_sum + fn_sum)), 2 * rec * pre / (rec + pre),
                np.average(tn_sum / (tn_sum + fp_sum)), np.average(tp_sum / (tp_sum + fn_sum))]
    return [metrics1]

def binaryPostProcessing3(BinaryImage, removeArea, fillArea):
    """
    Post process the binary image
    :param BinaryImage:
    :param removeArea:
    :param fillArea:
    :return: Img_BW
    """

    BinaryImage[BinaryImage>0]=1

    ####takes 0.9s, result is good
    Img_BW = BinaryImage.copy()
    BinaryImage_Label = skimage.measure.label(Img_BW)
    for i, region in enumerate(skimage.measure.regionprops(BinaryImage_Label)):
        if region.area < removeArea:
            Img_BW[BinaryImage_Label == i + 1] = 0
        else:
            pass

    # ####takes 0.01s, result is bad
    # temptime = time.time()
    # Img_BW = morphology.remove_small_objects(BinaryImage, removeArea)
    # print "binaryPostProcessing3, ITK_LabelImage time:", time.time() - temptime


    Img_BW = skimage.morphology.closing(Img_BW, skimage.morphology.footprint_rectangle([3,3]))
    # Img_BW = remove_small_holes(Img_BW, fillArea)

    Img_BW_filled = scipy.ndimage.binary_fill_holes(Img_BW)
    Img_BW_dif = np.uint8(Img_BW_filled) - np.uint8(Img_BW)
    Img_BW_difLabel = skimage.measure.label(Img_BW_dif)
    FilledImg = np.zeros(Img_BW.shape)
    for i, region in enumerate(skimage.measure.regionprops(Img_BW_difLabel)):
        if region.area < fillArea:
            FilledImg[Img_BW_difLabel == i + 1] = 1
        else:
            pass
        Img_BW[FilledImg > 0] = 1

    Img_BW = np.array(Img_BW, dtype=np.float32)
    return Img_BW

def softmax(inputs):
    x= np.exp(inputs)
    x= x/np.sum(x,axis=-1,keepdims=True)
    return x

def evaluatecal(if_result=False, filename=''):
    mask_2 = np.load('mask2.npy')
    y_p_2 = np.load('y_p2.npy')
    y_p_2 = y_p_2 * mask_2
    y_p_2 = np.concatenate([y_p_2[:, :, :, :, ::2], y_p_2[:, :, :, :, 1:2]], axis=-1)
    y_t_2 = np.load('y_t2.npy')
    y_t_2 = y_t_2 * mask_2
    y_t_2 = np.concatenate([y_t_2[:, :, :, :, ::2], y_t_2[:, :, :, :, 1:2]], axis=-1)

    # ---------------------------------------------------------------
    # flow 1: metrics of every single image, then averaged
    # ---------------------------------------------------------------
    y_ps = []
    y_ts = []
    y_p_raws = []
    y_t_raws = []
    metr_list = []
    for ii in range(len(y_p_2)):
        # raw prediction of this image, used by av_metrics (before any processing)
        y_p_raw = np.array(y_p_2[ii][0], dtype=np.float64)
        y_t_raw = np.array(y_t_2[ii][0], dtype=np.float64)

        y_p = y_p_2[ii][0]
        ypmask = np.expand_dims(binaryPostProcessing3(y_p[:,:,2]>0.5, removeArea=100, fillArea=20),axis=-1)
        y_p[:,:,:2] = softmax(y_p[:,:,:2])*ypmask
        y_p = y_p >=0.5
        y_p0 = binaryPostProcessing3(y_p[:,:,0], removeArea=100, fillArea=20)
        y_p1 = binaryPostProcessing3(y_p[:,:,1], removeArea=100, fillArea=20)
        y_p2 = binaryPostProcessing3(y_p[:,:,2], removeArea=100, fillArea=20)
        y_p = np.stack([y_p0,y_p1,y_p2],axis=-1)
        y_ps.append(1*y_p)
        y_t = y_t_2[ii][0]
        y_ts.append(1*y_t)
        y_p_raws.append(y_p_raw)
        y_t_raws.append(y_t_raw)

        metric1 = evaluation_code(y_p, np.array(y_t, dtype='int32') * 255)
        metric2 = av_metrics(y_p_raw, y_t_raw)
        metr_list.append(np.array(list(metric1) + list(metric2), dtype=np.float64))

    metr_list = np.array(metr_list)
    metrs0 = np.nanmean(metr_list, axis=0)

    print('per-image mean metrics:')
    print(metrs0)
    if if_result:
        np.save('ind'+filename+'.npy', metr_list)
        with open('ind'+filename+'.csv', mode='w+', newline='') as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow(METRIC_NAMES)
            csv_writer.writerow(metrs0)

    # ---------------------------------------------------------------
    # flow 2: metrics of the whole (concatenated) image
    # ---------------------------------------------------------------
    y_ts = np.concatenate(y_ts, axis=0)
    y_ps = np.concatenate(y_ps, axis=0)
    y_p_raws = np.concatenate(y_p_raws, axis=0)
    y_t_raws = np.concatenate(y_t_raws, axis=0)

    metric1 = evaluation_code(y_ps, np.array(y_ts, dtype='int32') * 255)
    metric2 = av_metrics(y_p_raws, y_t_raws)
    metr = np.array(list(metric1) + list(metric2), dtype=np.float64)

    print('whole-image metrics:')
    print(metr)
    with open('ind2'+filename+'.csv', mode='w', newline='') as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(METRIC_NAMES)
        csv_writer.writerow(metr)
    return metrs0, metr


if __name__ == '__main__':
    evaluatecal()
