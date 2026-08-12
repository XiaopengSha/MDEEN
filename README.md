<h1 align="center">MDEEN</h1>

<p align="center">
<strong>Multi-Scale Dynamic Edge Enhancement Network for Defects in Highly Concealed Industrial Products</strong>
</p>


# MDEEN
**Multi-Scale Dynamic Edge Enhancement Network for Defects in Highly Concealed Industrial Products.**
MDEEN is a lightweight industrial defect detection framework designed for highly concealed defects with weak boundaries,homogeneous textures, and large scale variations.

The framework contains three principal feature enhancement modules:

- **Edge Feature Enhancement Module (EFEM)** for local frequency-domain filtering and weak-boundary enhancement.
- **Dual-axis Spatial Calibration Module (DSCM)** for suppressing repeated background textures and calibrating irregular defect regions.
- **Multi-Receptive-Field Module (MRFM)** for extracting defect features at different spatial scales.

MDEEN is evaluated on the NEU-DET steel defect dataset, a tire surface defect dataset, and an aluminum surface defect dataset.


## Install

### Requirements

* Linux or MacOS
* CUDA >= 10.2
* Python >= 3.7
* Pytorch >= 1.10.0, <2.0.0

### Step

1. Create a conda virtual environment and then activate it.

```shell script
 conda create -n mdeen python=3.8 -y
 conda activate mdeen
```

2. Install pytorch

```shell script
conda install pytorch torchvision cudatoolkit=11.1 -c pytorch -c conda-forge
```

3. Clone this repository

```shell script
git clone https://github.com/XiaopengSha/MDEEN.git
cd MDEEN
```

4. Install the dependencies and MDEEN:

```bash
pip install -r requirements.txt
pip install -e .
```

## Dataset Preparation

Please organize the datasets as follows:

```text
datasets/
├── NEU-DET/
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── annotations/
│       ├── train.json
│       ├── val.json
│       └── test.json
├── Tire/
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/
│   └── annotations/
│       ├── train.json
│       ├── val.json
│       └── test.json
└── Aluminum/
    ├── images/
    │   ├── train/
    │   ├── val/
    │   └── test/
    └── annotations/
        ├── train.json
        ├── val.json
        └── test.json
```

## Training

### NEU-DET

```bash
python tools/train.py config/mdeen_neu_det_192.yml 
```

### Tire Dataset

```bash
python tools/train.py config/mdeen_tire_480.yml 
```

### Aluminum Dataset

```bash
python tools/train.py config/mdeen_aluminum_384.yml 
```

## Evaluation

```bash
python tools/test.py \
    --task val \
    --config config/mdeen_neu_det_192.yml \
    --model checkpoints/mdeen_neu_det.ckpt
```

## ONNX Export

```bash
python tools/export_onnx.py \
    --cfg_path config/mdeen_neu_det_192.yml \
    --model_path checkpoints/mdeen_neu_det.ckpt \
    --out_path checkpoints/mdeen_neu_det.onnx \
    --input_shape 192,192
```

## License

This project is released under the [MIT License](LICENSE).

## Acknowledgement
This project is built upon the excellent open-source model [NanoDet](https://github.com/RangiLyu/nanodet). We sincerely thank the authors for their great work!

****

