# Learning to Detect Ships with Limited Labels: A Transfer Learning Study

## Overview

This repository contains the dataset, code, and notebooks accompanying *Learning to Detect Ships with Limited Labels: A Transfer Learning Study*.


## Quick start 

1) Prerequisites
- Install Miniconda/Anaconda and ensure `conda` is on your PATH.

2) Unzip the dataset

```bash
# creates seaships.coco/ in the repo root
unzip seaships.coco.zip -d seaships.coco
```

3) Create the environment

```bash
# Create (or update) the environment defined in environment.yml
conda env create -f environment.yml
```

4) Activate the environment

```bash
conda activate seaships-transfer-learning
```

5) Launch JupyterLab

```bash
jupyter lab
```

6) Run notebooks (see note below on `TRAIN_SIZE`)
- Open and run cells in order:
  - `01_Data_Pipeline_and_Explore.ipynb` (builds `seaships_sample/` splits)
  - `02_Model_Training.ipynb` (training loop; produces `saved_models/`)
  - `03_Model_Evaluate.ipynb` (evaluation and report generation)



## Notes
- The variable `TRAIN_SIZE` in [01_Data_Pipeline_and_Explore.ipynb](01_Data_Pipeline_and_Explore.ipynb) can be modified to adjust the size of the reduced training set (200 and 2,000 images were used in the paper).  The subsequent notebooks will detect how many images are placed in the resulting dataset and update model names and other artifacts accordingly.
- Training and inference are written to use PyTorch and (on macOS) attempts to use MPS if available. You may need to modify environment dependencies and adjust device settings in the notebooks to run on CUDA GPUs or other architectures.
- `environment.yml` includes `checkmaite` and `maite` as pip packages as they are not available in a conda channel as of publication.  They are required for the evaluation notebook.

## Appendix - Versions

For ECE 5494 final project requirements - here are the specific package versions used to run the code for the report, as produced by `conda list`.

```
# packages in environment at /Users/x/miniconda3/envs/seaships-transfer-learning:
#
# Name                    Version                   Build  Channel
_openmp_mutex             4.5                  7_kmp_llvm    conda-forge
aiohappyeyeballs          2.6.1                    pypi_0    pypi
aiohttp                   3.13.5                   pypi_0    pypi
aiohttp-cors              0.8.1                    pypi_0    pypi
aiosignal                 1.4.0                    pypi_0    pypi
annotated-doc             0.0.4                    pypi_0    pypi
annotated-types           0.7.0                    pypi_0    pypi
anyio                     4.13.0             pyhcf101f3_0    conda-forge
aom                       3.9.1                h7bae524_0    conda-forge
appnope                   0.1.4              pyhd8ed1ab_1    conda-forge
argon2-cffi               25.1.0             pyhd8ed1ab_0    conda-forge
argon2-cffi-bindings      25.1.0          py311h9408147_2    conda-forge
arrow                     1.4.0              pyhcf101f3_0    conda-forge
asttokens                 3.0.1              pyhd8ed1ab_0    conda-forge
async-lru                 2.3.0              pyhcf101f3_0    conda-forge
attrs                     26.1.0             pyhcf101f3_0    conda-forge
babel                     2.18.0             pyhcf101f3_1    conda-forge
backports.zstd            1.4.0           py311h36d4fbb_0    conda-forge
beautifulsoup4            4.14.3             pyha770c72_0    conda-forge
bleach                    6.3.0              pyhcf101f3_1    conda-forge
bleach-with-css           6.3.0                hbca2aae_1    conda-forge
brotli                    1.2.0                h7d5ae5b_1    conda-forge
brotli-bin                1.2.0                hc919400_1    conda-forge
brotli-python             1.2.0           py311hdc60ec4_1    conda-forge
bzip2                     1.0.8                hd037594_9    conda-forge
ca-certificates           2026.4.22            hbd8a1cb_0    conda-forge
cached-property           1.5.2                hd8ed1ab_1    conda-forge
cached_property           1.5.2              pyha770c72_1    conda-forge
certifi                   2026.4.22          pyhd8ed1ab_0    conda-forge
cffi                      2.0.0           py311hd10dc20_1    conda-forge
charset-normalizer        3.4.7              pyhd8ed1ab_0    conda-forge
checkmaite                0.2.0                    pypi_0    pypi
click                     8.3.3                    pypi_0    pypi
colorful                  0.5.8                    pypi_0    pypi
comm                      0.2.3              pyhe01879c_0    conda-forge
contourpy                 1.3.3           py311h7d85929_4    conda-forge
cpython                   3.11.15         py311hd8ed1ab_0    conda-forge
cryptography              48.0.0                   pypi_0    pypi
cycler                    0.12.1             pyhcf101f3_2    conda-forge
dataeval                  1.0.3                    pypi_0    pypi
dataeval-plots            0.0.6                    pypi_0    pypi
dav1d                     1.2.1                hb547adb_0    conda-forge
debugpy                   1.8.20          py311h8948835_0    conda-forge
decorator                 5.2.1              pyhd8ed1ab_0    conda-forge
defusedxml                0.7.1              pyhd8ed1ab_0    conda-forge
distlib                   0.4.0                    pypi_0    pypi
exceptiongroup            1.3.1              pyhd8ed1ab_0    conda-forge
executing                 2.2.1              pyhd8ed1ab_0    conda-forge
fastapi                   0.136.1                  pypi_0    pypi
filelock                  3.29.0             pyhd8ed1ab_0    conda-forge
fmt                       12.1.0               h403dcb5_0    conda-forge
fonttools                 4.62.1          py311hc290fe0_0    conda-forge
fqdn                      1.5.1              pyhd8ed1ab_1    conda-forge
freetype                  2.14.3               hce30654_0    conda-forge
frozenlist                1.8.0                    pypi_0    pypi
fsspec                    2026.4.0           pyhd8ed1ab_0    conda-forge
giflib                    5.2.2                h93a5062_0    conda-forge
gmp                       6.3.0                h7bae524_2    conda-forge
gmpy2                     2.3.0           py311hafb79fe_1    conda-forge
google-api-core           2.30.3                   pypi_0    pypi
google-auth               2.52.0                   pypi_0    pypi
googleapis-common-protos  1.75.0                   pypi_0    pypi
grpcio                    1.80.0                   pypi_0    pypi
h11                       0.16.0             pyhcf101f3_1    conda-forge
h2                        4.3.0              pyhcf101f3_0    conda-forge
hf-xet                    1.5.0                    pypi_0    pypi
hpack                     4.1.0              pyhd8ed1ab_0    conda-forge
httpcore                  1.0.9              pyh29332c3_0    conda-forge
httptools                 0.7.1                    pypi_0    pypi
httpx                     0.28.1             pyhd8ed1ab_0    conda-forge
huggingface-hub           1.14.0                   pypi_0    pypi
hyperframe                6.1.0              pyhd8ed1ab_0    conda-forge
idna                      3.13               pyhcf101f3_0    conda-forge
imageio                   2.37.3                   pypi_0    pypi
importlib-metadata        8.7.1                    pypi_0    pypi
ipykernel                 7.2.0              pyh5552912_1    conda-forge
ipython                   8.39.0                   pypi_0    pypi
ipython_pygments_lexers   1.1.1              pyhd8ed1ab_0    conda-forge
isoduration               20.11.0            pyhd8ed1ab_1    conda-forge
jedi                      0.19.2             pyhd8ed1ab_1    conda-forge
jinja2                    3.1.6              pyhcf101f3_1    conda-forge
joblib                    1.5.3              pyhd8ed1ab_0    conda-forge
json5                     0.14.0             pyhd8ed1ab_0    conda-forge
jsonpointer               3.1.1              pyhcf101f3_0    conda-forge
jsonschema                4.26.0             pyhcf101f3_0    conda-forge
jsonschema-specifications 2025.9.1           pyhcf101f3_0    conda-forge
jsonschema-with-format-nongpl 4.26.0               hcf101f3_0    conda-forge
jupyter-lsp               2.3.1              pyhcf101f3_0    conda-forge
jupyter_client            8.8.0              pyhcf101f3_0    conda-forge
jupyter_core              5.9.1              pyhc90fa1f_0    conda-forge
jupyter_events            0.12.1             pyhcf101f3_0    conda-forge
jupyter_server            2.18.2             pyhcf101f3_0    conda-forge
jupyter_server_terminals  0.5.4              pyhcf101f3_0    conda-forge
jupyterlab                4.5.7              pyhd8ed1ab_0    conda-forge
jupyterlab_pygments       0.3.0              pyhd8ed1ab_2    conda-forge
jupyterlab_server         2.28.0             pyhcf101f3_0    conda-forge
kiwisolver                1.5.0           py311h7d85929_0    conda-forge
krb5                      1.22.2               h385eeb1_0    conda-forge
lark                      1.3.1              pyhd8ed1ab_0    conda-forge
lazy-loader               0.5                      pypi_0    pypi
lcms2                     2.19.1               hdfa7624_0    conda-forge
lerc                      4.1.0                h1eee2c3_0    conda-forge
libabseil                 20260107.1      cxx17_h2062a1b_0    conda-forge
libavif16                 1.4.1                hfce71f6_0    conda-forge
libblas                   3.11.0          6_h51639a9_openblas    conda-forge
libbrotlicommon           1.2.0                hc919400_1    conda-forge
libbrotlidec              1.2.0                hc919400_1    conda-forge
libbrotlienc              1.2.0                hc919400_1    conda-forge
libcblas                  3.11.0          6_hb0561ab_openblas    conda-forge
libcxx                    22.1.5               h55c6f16_1    conda-forge
libde265                  1.0.15               h2ffa867_0    conda-forge
libdeflate                1.25                 hc11a715_0    conda-forge
libedit                   3.1.20250104    pl5321hafb1f1b_0    conda-forge
libexpat                  2.8.0                hf6b4638_0    conda-forge
libffi                    3.5.2                hcf2aa1b_0    conda-forge
libfreetype               2.14.3               hce30654_0    conda-forge
libfreetype6              2.14.3               hdfa99f5_0    conda-forge
libgcc                    15.2.0              hcbb3090_19    conda-forge
libgfortran               15.2.0              h07b0088_19    conda-forge
libgfortran5              15.2.0              hdae7583_19    conda-forge
libheif                   1.19.7          gpl_h79e6334_100    conda-forge
libjpeg-turbo             3.1.4.1              h84a0fba_0    conda-forge
liblapack                 3.11.0          6_hd9741b5_openblas    conda-forge
liblzma                   5.8.3                h8088a28_0    conda-forge
libopenblas               0.3.32          openmp_he657e61_0    conda-forge
libpng                    1.6.58               h132b30e_0    conda-forge
libprotobuf               6.33.5               h4a5acfd_0    conda-forge
libsodium                 1.0.21               h1a92334_3    conda-forge
libsqlite                 3.53.1               h1b79a29_0    conda-forge
libtiff                   4.7.1                h4030677_1    conda-forge
libtorch                  2.9.1           cpu_generic_h176a8c4_5    conda-forge
libuv                     1.51.0               h6caf38d_1    conda-forge
libwebp-base              1.6.0                h07db88b_0    conda-forge
libxcb                    1.17.0               hdb1d25a_0    conda-forge
libzlib                   1.3.2                h8088a28_2    conda-forge
lightgbm                  4.6.0                    pypi_0    pypi
lightning-utilities       0.15.3                   pypi_0    pypi
llvm-openmp               22.1.4               hc7d1edf_0    conda-forge
llvmlite                  0.45.1                   pypi_0    pypi
maite                     0.9.2                    pypi_0    pypi
markdown-it-py            4.2.0                    pypi_0    pypi
markupsafe                3.0.3           py311hc290fe0_1    conda-forge
matplotlib                3.10.7          py311ha1ab1f8_0    conda-forge
matplotlib-base           3.10.7          py311h29553df_0    conda-forge
matplotlib-inline         0.2.2              pyhd8ed1ab_0    conda-forge
mdurl                     0.1.2                    pypi_0    pypi
mistune                   3.2.1              pyhcf101f3_0    conda-forge
mpc                       1.4.0                h169892a_0    conda-forge
mpfr                      4.2.2                h6bc93b0_0    conda-forge
mpmath                    1.4.1              pyhd8ed1ab_0    conda-forge
msgpack                   1.1.2                    pypi_0    pypi
multidict                 6.7.1                    pypi_0    pypi
munkres                   1.1.4              pyhd8ed1ab_1    conda-forge
nbclient                  0.10.4             pyhd8ed1ab_0    conda-forge
nbconvert-core            7.17.1             pyhcf101f3_0    conda-forge
nbformat                  5.10.4             pyhd8ed1ab_1    conda-forge
ncurses                   6.6                  h1d4f5a5_0    conda-forge
nest-asyncio              1.6.0              pyhd8ed1ab_1    conda-forge
networkx                  3.6.1              pyhcf101f3_0    conda-forge
nomkl                     1.0                  h5ca1d4c_0    conda-forge
notebook-shim             0.2.4              pyhd8ed1ab_1    conda-forge
nrtk                      0.27.1                   pypi_0    pypi
numba                     0.62.1                   pypi_0    pypi
numpy                     1.26.4          py311h7125741_0    conda-forge
opencensus                0.11.4                   pypi_0    pypi
opencensus-context        0.1.3                    pypi_0    pypi
opencv-python-headless    4.11.0.86                pypi_0    pypi
openjpeg                  2.5.4                hd9e9057_0    conda-forge
openssl                   3.6.2                hd24854e_0    conda-forge
opentelemetry-api         1.41.1                   pypi_0    pypi
opentelemetry-exporter-prometheus 0.62b1                   pypi_0    pypi
opentelemetry-proto       1.41.1                   pypi_0    pypi
opentelemetry-sdk         1.41.1                   pypi_0    pypi
opentelemetry-semantic-conventions 0.62b1                   pypi_0    pypi
optree                    0.19.1          py311h572238d_0    conda-forge
overrides                 7.7.0              pyhd8ed1ab_1    conda-forge
packaging                 26.2               pyhc364b38_0    conda-forge
pandas                    3.0.2                    pypi_0    pypi
pandocfilters             1.5.0              pyhd8ed1ab_0    conda-forge
parso                     0.8.7              pyhcf101f3_0    conda-forge
pathlib-abc               0.5.2                    pypi_0    pypi
pexpect                   4.9.0              pyhd8ed1ab_1    conda-forge
pillow                    12.1.1          py311hd37aea2_0    conda-forge
pip                       26.1.1             pyh8b19718_0    conda-forge
platformdirs              4.9.6              pyhcf101f3_0    conda-forge
polars                    1.40.1                   pypi_0    pypi
polars-runtime-32         1.40.1                   pypi_0    pypi
prometheus_client         0.25.0             pyhd8ed1ab_0    conda-forge
prompt-toolkit            3.0.52             pyha770c72_0    conda-forge
propcache                 0.5.2                    pypi_0    pypi
proto-plus                1.28.0                   pypi_0    pypi
protobuf                  6.33.6                   pypi_0    pypi
psutil                    7.2.2           py311he363849_0    conda-forge
pthread-stubs             0.4               hd74edd7_1002    conda-forge
ptyprocess                0.7.0              pyhd8ed1ab_1    conda-forge
pure_eval                 0.2.3              pyhd8ed1ab_1    conda-forge
py-spy                    0.4.2                    pypi_0    pypi
pyasn1                    0.6.3                    pypi_0    pypi
pyasn1-modules            0.4.2                    pypi_0    pypi
pybind11                  3.0.3              pyhfe8187e_0    conda-forge
pybind11-abi              11                   hc364b38_1    conda-forge
pybind11-global           3.0.3              pyh648e204_0    conda-forge
pybsm                     0.15.0                   pypi_0    pypi
pycocotools               2.0.11                   pypi_0    pypi
pycparser                 2.22               pyh29332c3_1    conda-forge
pydantic                  2.13.4                   pypi_0    pypi
pydantic-core             2.46.4                   pypi_0    pypi
pygments                  2.20.0             pyhd8ed1ab_0    conda-forge
pyobjc-core               12.1            py311hce6e4fa_0    conda-forge
pyobjc-framework-cocoa    12.1            py311h9049b8e_0    conda-forge
pyparsing                 3.3.2              pyhcf101f3_0    conda-forge
pysocks                   1.7.1              pyha55dd90_7    conda-forge
python                    3.11.15         h8561d8f_0_cpython    conda-forge
python-dateutil           2.9.0.post0        pyhe01879c_2    conda-forge
python-discovery          1.3.0                    pypi_0    pypi
python-dotenv             1.2.2                    pypi_0    pypi
python-fastjsonschema     2.21.2             pyhe01879c_0    conda-forge
python-json-logger        3.2.1              pyh332efcf_0    conda-forge
python-tzdata             2026.2             pyhd8ed1ab_0    conda-forge
python_abi                3.11                    8_cp311    conda-forge
pytorch                   2.9.1           cpu_generic_py311_h7bc63e8_5    conda-forge
pyyaml                    6.0.3           py311hc290fe0_1    conda-forge
pyzmq                     27.1.0          py311h745ac33_2    conda-forge
qhull                     2020.2               h420ef59_5    conda-forge
rav1e                     0.8.1                h8246384_0    conda-forge
ray                       2.55.1                   pypi_0    pypi
readline                  8.3                  h46df422_0    conda-forge
referencing               0.37.0             pyhcf101f3_0    conda-forge
regex                     2026.5.9                 pypi_0    pypi
requests                  2.33.1             pyhcf101f3_1    conda-forge
rfc3339-validator         0.1.4              pyhd8ed1ab_1    conda-forge
rfc3986-validator         0.1.1              pyh9f0ad1d_0    conda-forge
rfc3987-syntax            1.1.0              pyhe01879c_1    conda-forge
rich                      15.0.0                   pypi_0    pypi
rpds-py                   0.30.0          py311h71babbd_0    conda-forge
safetensors               0.7.0                    pypi_0    pypi
scikit-image              0.26.0                   pypi_0    pypi
scikit-learn              1.8.0           np2py311hf1dd2ad_1    conda-forge
scipy                     1.17.1          py311he9931d0_0    conda-forge
send2trash                2.1.0              pyh5552912_1    conda-forge
setuptools                81.0.0                   pypi_0    pypi
shellingham               1.5.4                    pypi_0    pypi
six                       1.17.0             pyhe01879c_1    conda-forge
sleef                     3.9.0                hb028509_0    conda-forge
smart-open                7.6.1                    pypi_0    pypi
smqtk-classifier          0.20.0                   pypi_0    pypi
smqtk-core                0.21.0                   pypi_0    pypi
smqtk-dataprovider        0.19.0                   pypi_0    pypi
smqtk-descriptors         0.20.0                   pypi_0    pypi
smqtk-detection           0.23.0                   pypi_0    pypi
smqtk-image-io            0.18.0                   pypi_0    pypi
sniffio                   1.3.1              pyhd8ed1ab_2    conda-forge
soupsieve                 2.8.3              pyhd8ed1ab_0    conda-forge
stack_data                0.6.3              pyhd8ed1ab_1    conda-forge
starlette                 1.0.0                    pypi_0    pypi
svt-av1                   4.0.1                h0cb729a_0    conda-forge
sympy                     1.14.0           pyh2585a3b_106    conda-forge
terminado                 0.18.1             pyhc90fa1f_1    conda-forge
threadpoolctl             3.6.0              pyhecae5ae_0    conda-forge
tifffile                  2026.3.3                 pypi_0    pypi
timm                      1.0.27                   pypi_0    pypi
tinycss2                  1.4.0              pyhd8ed1ab_0    conda-forge
tk                        8.6.13               h010d191_3    conda-forge
tokenizers                0.22.2                   pypi_0    pypi
tomli                     2.4.1              pyhcf101f3_0    conda-forge
torchmetrics              1.9.0                    pypi_0    pypi
torchvision               0.24.1          cpu_py311_h3fe4efe_1    conda-forge
torchvision-extra-decoders 0.0.2           py311hfc30881_5    conda-forge
tornado                   6.5.5           py311hc949640_0    conda-forge
tqdm                      4.67.3                   pypi_0    pypi
traitlets                 5.15.0             pyhcf101f3_0    conda-forge
transformers              5.8.0                    pypi_0    pypi
typer                     0.25.1                   pypi_0    pypi
typing-extensions         4.15.0               h396c80c_0    conda-forge
typing-inspection         0.4.2                    pypi_0    pypi
typing_extensions         4.15.0             pyhcf101f3_0    conda-forge
typing_utils              0.1.0              pyhd8ed1ab_1    conda-forge
tzdata                    2025c                hc9c84f9_1    conda-forge
unicodedata2              17.0.1          py311hc949640_0    conda-forge
universal-pathlib         0.3.10                   pypi_0    pypi
uri-template              1.3.0              pyhd8ed1ab_1    conda-forge
urllib3                   2.7.0              pyhd8ed1ab_0    conda-forge
uvicorn                   0.46.0                   pypi_0    pypi
uvloop                    0.22.1                   pypi_0    pypi
virtualenv                21.3.1                   pypi_0    pypi
watchfiles                1.1.1                    pypi_0    pypi
wcwidth                   0.7.0              pyhd8ed1ab_0    conda-forge
webcolors                 25.10.0            pyhd8ed1ab_0    conda-forge
webencodings              0.5.1              pyhd8ed1ab_3    conda-forge
websocket-client          1.9.0              pyhd8ed1ab_0    conda-forge
websockets                16.0                     pypi_0    pypi
wheel                     0.47.0             pyhd8ed1ab_0    conda-forge
wrapt                     2.1.2                    pypi_0    pypi
x265                      3.5                  hbc6ce65_3    conda-forge
xaitk-jatic               0.8.1                    pypi_0    pypi
xaitk-saliency            0.14.2                   pypi_0    pypi
xorg-libxau               1.0.12               hc919400_1    conda-forge
xorg-libxdmcp             1.1.5                hc919400_1    conda-forge
xxhash                    3.7.0                    pypi_0    pypi
yaml                      0.2.5                h925e9cb_3    conda-forge
yarl                      1.23.0                   pypi_0    pypi
zeromq                    4.3.5               h4818236_10    conda-forge
zipp                      3.23.1             pyhcf101f3_0    conda-forge
zlib-ng                   2.3.3                hed4e4f5_1    conda-forge
zstd                      1.5.7                hbf9d68e_6    conda-forge
```