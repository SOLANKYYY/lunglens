# LungLens

LungLens compares a three-block PyTorch convolutional neural network (CNN) with a kernel ridge classifier on lung CT images from the IQ-OTH/NCCD dataset. Both models used the same training, validation and test images. The classical baseline scored higher on the held-out set. The web app runs the CNN through ONNX Runtime and lets you inspect individual predictions.

**[Open LungLens](https://lunglens-seven.vercel.app/)** · [CNN results](models/cnn/evaluation.json) · [Baseline results](models/ct/evaluation.json) · [Dataset guide](docs/DATASETS.md)

## Try a test image

1. Open the demo and choose one of the six bundled CT images. You can also download a sample and submit it again to check the same prediction.
2. Run the model and compare its three scores for the dataset labels **normal**, **benign** and **malignant**. The gap between the two highest scores shows how closely the model ranked those classes.
3. Download the JSON report. The [sample manifest](web/real_samples/samples.json) records the source filenames and hashes for the bundled images.

The scores describe how the model ranks the three image labels. Estimating a patient’s cancer risk, stage or affected lung area would require separate clinical validation.

## How the two models performed

The source release used here contains 1,097 JPEGs. The split assigns 657 images to training, 220 to validation and 220 to testing. Model selection used the validation set. Both evaluations below use the same 220 test images.

| Model | Test accuracy | Macro F1 | Benign test images correctly classified |
| --- | ---: | ---: | ---: |
| Three-block CNN | 76.36% | 0.6397 | 7 of 24 |
| RBF kernel ridge classifier | 85.91% | 0.8125 | 18 of 24 |

The CNN has 285,699 parameters. Epoch 12 of 40 had the lowest validation loss. Both models use grayscale images, an 8% crop from each border and a 64 × 64 resize. The [CNN metadata](models/cnn/metadata.json) records the preprocessing and export settings. Each results file above includes a confusion matrix with actual classes in rows and predicted classes in columns.

The [split manifest](models/ct/manifest.json) groups exact duplicates and visually similar images before partitioning. Patient identifiers were unavailable, so related slices from a patient could still appear in different partitions. These results measure image-level performance on this collection. Patient-level generalisation remains untested.

## Run locally

From the repository root, activate a Python virtual environment and run the following commands.

```sh
python -m pip install -r requirements.txt
python -m backend.ct_server
```

Open [the local app](http://127.0.0.1:8000). The server restores the included [ONNX model](models/cnn/model.onnx). [CNN inference](backend/cnn_inference.py) and the [API handler](backend/ct_api.py) are shared by the local server and the hosted prediction endpoint.

### Reproduce the comparison

The project used the [dataset authors’ mirror](https://github.com/hamdalla93/The-IQ-OTHNCCD-lung-cancer-dataset) at commit `edcdd5a73e8e92377d2a47e69c0b9a551e1c5ce3`. Check out that revision in a sibling folder named `iqoth-source`. The training scripts write weights and evaluation files into the project, so use a fresh checkout if you want to keep the published artifacts for comparison.

```sh
python -m pip install -r requirements-train.txt
python -m scripts.train_ct --source ../iqoth-source
python -m pip install -r requirements-cnn-train.txt
python -m scripts.train_cnn --source ../iqoth-source --epochs 40
python -m unittest discover -s tests -v
```

The [classical training script](scripts/train_ct.py) prepares the baseline and split. The [CNN training script](scripts/train_cnn.py) uses that split, selects a checkpoint and exports it for inference. The older synthetic demonstration is documented separately in the dataset guide.

## Data, credits and staging reference

- **CT classification.** Hamdalla Alyasriy and Muayed AL-Huseiny, *The IQ-OTH/NCCD lung cancer dataset*, Mendeley Data V4 (2023), CC BY 4.0. The six bundled examples come from this dataset. [Publisher and licence](https://data.mendeley.com/datasets/bhmdr45bh2/4)
- **Historical staging.** The app has a separate lookup for the recorded overall stage in the NSCLC-Radiomics (Lung1) collection. Of 422 source records, 421 had a stage value. The lookup displays the recorded value for a selected case and operates independently of the image classifier. Aerts et al., *Data From NSCLC-Radiomics*, TCIA, CC BY-NC 3.0. [Source collection](https://doi.org/10.7937/K9/TCIA.2015.PF0M9REI) · [Lookup data](web/staging-reference.json)

The original project also cites H. F. Al-Yasriy et al., *Diagnosis of Lung Cancer Based on CT Scans Using CNN* (2020), and H. F. Kareem et al., *Evaluation of SVM performance in the detection of lung cancer in marked CT scan dataset* (2021). [Kareem et al., IJEECS](https://doi.org/10.11591/ijeecs.v21.i3.pp1731-1738)

Solanki Om Narendra led the project with Jayansh Jain, Jainish V Jain and Amin Heet Deepakkumar. The [project walkthrough](docs/FACULTY_GUIDE.md) covers the demonstration and team roles. The [verification notes](docs/VERIFICATION.md) document the checks performed.
