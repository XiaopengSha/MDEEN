<div align="center">

<img src="docs/imgs/Title.jpg" />

# MDEEN
**Multi-Scale Dynamic Edge Enhancement Network for Defects in Highly Concealed Industrial Products.**



## Install

### Requirements

* Linux or MacOS
* CUDA >= 10.2
* Python >= 3.7
* Pytorch >= 1.10.0, <2.0.0

### Step

1. Create a conda virtual environment and then activate it.

```shell script
 conda create -n nanodet python=3.8 -y
 conda activate nanodet
```

2. Install pytorch

```shell script
conda install pytorch torchvision cudatoolkit=11.1 -c pytorch -c conda-forge
```

3. Clone this repository

```shell script
git clone https://github.com/XiaopengSha/MDEEN.git
cd nanodet
```

4. Install requirements

```shell script
pip install -r requirements.txt
```

5. Setup NanoDet
```shell script
python setup.py develop
```
## Acknowledgement
This project is built upon the excellent open-source model [NanoDet](https://github.com/RangiLyu/nanodet). We sincerely thank the authors for their great work!

****

