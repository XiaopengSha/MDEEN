# from __future__ import absolute_import
# from __future__ import division
# from __future__ import print_function

import argparse
import numpy as np
import math
import cv2
import onnxruntime
import time

classNames = ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches']

colorList = [[216, 82, 24], [236, 176, 31], [125, 46, 141], [118, 171, 47], [76, 189, 237], [238, 19, 46]]

def normalize(img, mean, std):
    mean = np.array(mean, dtype=np.float32).reshape(1, 1, len(mean))
    std = np.array(std, dtype=np.float32).reshape(1, 1, len(std))
    img = (img - mean) / std
    return img


def activationFunctionSoftmax(src, length):
    alpha = max(src)
    denominator = 0

    dst = []

    for i in range(length):
        exp_res = math.exp(src[i] - alpha)
        dst.append(exp_res)
        denominator += exp_res

    for i in range(length):
        dst[i] /= denominator

    return dst


def disPred2Box(dfl_det, label, score, x, y, stride, reg_max, input_size, fScale):
    ct_x = x * stride
    ct_y = y * stride
    disPred = []

    for i in range(4):
        dis = 0
        dis_after_sm = activationFunctionSoftmax(dfl_det[i * (reg_max + 1):(i + 1) * (reg_max + 1)], reg_max + 1)
        for j in range(reg_max + 1):
            dis += j * dis_after_sm[j]
        dis *= stride

        disPred.append(dis)

    xmin = max(ct_x - disPred[0], 0.) * fScale
    ymin = max(ct_y - disPred[1], 0.) * fScale
    xmax = min(ct_x + disPred[2], input_size[1]) * fScale
    ymax = min(ct_y + disPred[3], 312.) * fScale

    return [xmin, ymin, xmax, ymax, score, label]


def sigmoid(x):
    return 1/(1 + np.exp(-x))


def decodeInfer(feats, center_priors, threshold, num_class, reg_max, input_size, results, fScale):
    for idx in range(len(center_priors)):
        ct_x = center_priors[idx][0]
        ct_y = center_priors[idx][1]
        stride = center_priors[idx][2]

        scores = sigmoid(feats[:, idx][:num_class])

        score = 0
        cur_label = 0
        for label in range(num_class):
            if (scores[label] > score):
                score = scores[label]
                cur_label = label
                
        if (score > threshold):
                bbox_pred = feats[:, idx][num_class:]
                results[cur_label].append(disPred2Box(bbox_pred, cur_label, score, ct_x, ct_y, stride, reg_max, input_size, fScale))


def geneGridCenterPriors(input_height, input_width, stride):
    cp_list = []
    feat_w = math.ceil(input_width / stride)
    feat_h = math.ceil(input_height / stride)

    for y in range(feat_h):
        for x in range(feat_w):
            cp_list_tmp = [x, y, stride]
            cp_list.append(cp_list_tmp)

    return cp_list


def nms(input_boxes, NMS_THRESH):
    input_boxes = sorted(input_boxes, key=lambda x: x[4], reverse=True)
    vArea = []
    for i in range(len(input_boxes)):
        vArea.append((input_boxes[i][2] - input_boxes[i][0] + 1) * (input_boxes[i][3] - input_boxes[i][1] + 1))

    for i in range(len(input_boxes)):
        j = i + 1
        while j < len(input_boxes):
            xx1 = max(input_boxes[i][0], input_boxes[j][0])
            yy1 = max(input_boxes[i][1], input_boxes[j][1])
            xx2 = min(input_boxes[i][2], input_boxes[j][2])
            yy2 = min(input_boxes[i][3], input_boxes[j][3])
            w = max(0., xx2 - xx1 + 1)
            h = max(0., yy2 - yy1 + 1)

            inter = w * h
            ovr = inter / (vArea[i] + vArea[j] - inter)
            if (ovr >= NMS_THRESH):
                del input_boxes[j]
                del vArea[j]
            else:
                j += 1
    return input_boxes


# 后处理
def detect(output, fScale, numClass):
    input_size, strides = [192, 192], [8, 16, 32, 64]
    reg_max = 7

    score_threshold, nms_threshold = 0.4, 0.4
    
  
    results = {i: [] for i in range(numClass)}
    for i in range(0, len(output)):
        out = np.squeeze(np.array(output[i])).reshape((reg_max+1)*4+numClass, -1)

        cp_list = geneGridCenterPriors(input_size[0], input_size[1], strides[i])

        decodeInfer(out, cp_list, score_threshold, numClass, reg_max, input_size, results, fScale)

    dets = []
    for i in range(len(results)):
        nms_boxes = nms(results[i], nms_threshold)

        for box in nms_boxes:
            dets.append(box)
    return dets


def drawBboxes(image, bboxes):
    for i in range(len(bboxes)):
        bbox = bboxes[i]
        # if(bbox[5] != 0):
        #    continue
        color = (colorList[bbox[5]][0], colorList[bbox[5]][1], colorList[bbox[5]][2])
        cv2.rectangle(image, (int(bbox[0]), int(bbox[1])), (int(bbox[2]), int(bbox[3])), color)

        label_text = "%s %.1f" % (classNames[bbox[5]], bbox[4] * 100)
        label_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)

        cv2.rectangle(image, (int(bbox[0]), int(bbox[1])),
                        (int(bbox[0]) + label_size[0][0], int(bbox[1]) + label_size[0][1]), color, -1)

        cv2.putText(image, label_text, (int(bbox[0]), int(bbox[1]) + label_size[0][1]), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (255, 255, 255))



def onnx_infer(imgPath, numClass, onnxModelPath):
    img = cv2.imread(imgPath)
    iSrcHeight = img.shape[0]
    iSrcWidth = img.shape[1]

    if (iSrcHeight > iSrcWidth):
        iResizeH = 192
        iResizeW = int(192.0 / iSrcHeight * iSrcWidth)
        fScale = iSrcHeight / 192.0
    else:
        iResizeH = int(192.0 / iSrcWidth * iSrcHeight)
        iResizeW = 192
        fScale = iSrcWidth / 192.0

    img_resize = cv2.resize(img, (iResizeW, iResizeH))
    img_resize = cv2.copyMakeBorder(img_resize, 0, 192 - iResizeH, 0, 192 - iResizeW, cv2.BORDER_CONSTANT, 0, 0)
    img_norm = normalize(img_resize, [103.53, 116.28, 123.675], [57.375, 57.12, 58.395])

    input_onnx = np.expand_dims(img_norm.transpose(2,0,1), 0).astype(np.float32)    

    session = onnxruntime.InferenceSession(onnxModelPath, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    output = session.run([], {input_name: input_onnx})

    dets = detect(output, fScale, numClass)
    drawBboxes(img, dets)
    
    # cv2.namedWindow('video', cv2.WINDOW_AUTOSIZE)     # 窗口设置为自动调节大小
    # cv2.imshow('video', img)
    # cv2.waitKey(0)

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--imgPath", default="demo/onnx_demo/test.jpg", help="image json")
    parser.add_argument("--numClass", default=6, help="image json")
    parser.add_argument("--onnxModelPath", default="nanodet.onnx", help="model config file path")
    args = parser.parse_args()
    return args


def main():
    args = parse_args()
    imgPath = args.imgPath
    numClass = args.numClass
    onnxModelPath = args.onnxModelPath
    start = time.time()
    onnx_infer(imgPath, numClass, onnxModelPath)
    end = time.time()
    print('infer_time:', end-start)

if __name__ == "__main__":
    main()






