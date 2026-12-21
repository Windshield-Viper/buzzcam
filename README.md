# BuzzCam

BuzzCam is my attempt at tracking pollinators with cheap trail cameras and machine learning. The cameras sit at 4 sites in Rhode Island and record short clips; the code here turns those clips into frames and audio, then runs a few different models over them to see what shows up. The project is funded by a $5k Marjot research grant.

Right now it has three pieces: a bee species classifier, an animal detector (plus a motion detector for when the animal detector struggles), and a birdsong analysis that I added once I realized the clips had usable audio.

## Results so far

### Bee species classifier

The classifier is a ResNet-50 fine-tuned with fastai on 83,472 research-grade bee photos from iNaturalist (Rhode Island, Massachusetts and Connecticut). It predicts one of 11 classes: the 10 most common species in the data, plus "other". After 5 epochs it gets 86.1% accuracy on a random 20% validation split.

The first version only used Rhode Island photos (~4,743 images). Adding the two neighboring states brought accuracy up by ~20%.

The trained weights are on Hugging Face at `windshield-viper/buzzcam-bee-classifier`.

### Birdsong

`birdnet_analyze.py` runs BirdNET (the Cornell Lab of Ornithology's birdsong model) on the audio track of every clip. It also passes in the trailhead coordinates and each clip's date, so BirdNET only suggests species that are plausible for that place and time of year.

Across the clips in four camera folders (106MEDIA to 109MEDIA), BirdNET made 2,186 detections covering 74 species. 33 of those species show up at a confidence of 0.5 or higher. The most common ones at that threshold:

| Species | Detections |
|---|---|
| Song Sparrow | 181 |
| Northern Cardinal | 88 |
| Red-tailed Hawk | 73 |
| American Goldfinch | 60 |
| Blue Jay | 48 |
| Gray Catbird | 35 |
| American Robin | 28 |
| Fish Crow | 27 |
| Osprey | 21 |
| Eastern Bluebird | 13 |

I have not checked any of these by ear yet, so they are BirdNET's guesses and not confirmed sightings.

### Finding the animals

The detector is MegaDetectorV6 (the `MDV6-yolov9-c` model from PyTorch Wildlife). On 5,000 frames sampled from the potted-petunia camera, it flagged something in 85.8% of them at a 0.18 confidence threshold, which seems far too high to be mostly real pollinators.

So I started on a second approach in `motion_detect_sample.ipynb`: background subtraction (OpenCV's MOG2) to pick out small, compact blobs that move for a few frames, while ignoring wind-blown leaves, the tree line and the camera's timestamp overlay. On a first test of 8 clips it flagged 3,028 candidate blobs across 454 frames. I still need to go through those by hand to see how many are real insects (hopefully bees).

## What's in the repo

- `extract_media.py` - slices each clip into 10 evenly spaced frames and pulls out the audio track as a WAV
- `bee_data_script.py` - downloads the research-grade bee photos from iNaturalist
- `bee_classifier.ipynb` - trains the bee species classifier
- `detect_sample.ipynb`, `view_detections.ipynb` - run MegaDetectorV6 on a sample of frames and look through the hits
- `motion_detect_sample.ipynb`, `view_motion_candidates.ipynb` - the background-subtraction motion detector and a viewer for what it flags
- `birdnet_analyze.py`, `analyze_detections.ipynb` - run BirdNET on the audio and summarize what it heard
- `fetch_weather.py` - pulls hourly weather from Open-Meteo for every date that has camera data
- `app.py` - a small Streamlit app that runs the detector and the classifier on an uploaded image

## Running it

```
pip install -r requirements.txt
streamlit run app.py
```

`requirements.txt` only covers the Streamlit app. The scripts and notebooks also need `opencv-python`, `birdnetlib`, `ai-edge-litert`, `imageio-ffmpeg`, `pandas`, `matplotlib`, `ipywidgets`, `tqdm` and `requests`.

The camera footage and the iNaturalist images are not in the repo, as they are too large. The scripts expect raw clips under `data/` and write frames and audio to `data_extracted/`.

## Limits

The 86.1% is measured on iNaturalist photos, which people took on purpose. A bee in my trail-camera footage is tiny by comparison (the motion detector looks for blobs between 15 and 5,000 pixels in area), and I have not measured how the classifier does on those crops.

More broadly, none of the three pieces has been checked against hand-labelled footage from my own cameras yet.

## What's next

I am planning to quantize the classifier and get it running on a Raspberry Pi.

## Credits

- MegaDetectorV6 comes from PyTorch Wildlife (Microsoft's AI for Good Lab).
- BirdNET is run through `birdnetlib`. The BirdNET models are licensed CC BY-NC-SA 4.0.
- The bee photos are research-grade observations from iNaturalist.
- Weather data is from Open-Meteo.
