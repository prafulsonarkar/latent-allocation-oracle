# Interactive companion app (Paper 1)

Explore the oracle, equal-distortion and fixed allocations from the paper for every codec–dataset pair.
It runs on CPU from the per-image results in `../results/`; no models or images are needed.

```
pip install -r app/requirements.txt
python app/app.py
```
Then open http://127.0.0.1:7860.

Tabs: **Overview** (R–D curve and the table of rules at a chosen budget, with hardest-20% and easiest-80% PSNR),
**Where the tokens go** (size histograms and oracle size against per-image PSNR), **One image** (an image's R–D curve
with the size each rule picks and the oracle's slope), **Complexity scores** (c_norm or log JPEG size, with training
min–max or percentile scaling, against the oracle size), **Rate as KL (our VAE)** (the oracle with rate measured in
nats instead of dimensions).
