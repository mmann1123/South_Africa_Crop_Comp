# Remotely Sensed High-Resolution Global Cloud Dynamics for Predicting Ecosystem and Biodiversity Distributions

**Citation:** Wilson, A. M., & Jetz, W. (2016). Remotely Sensed High-Resolution Global Cloud Dynamics for Predicting Ecosystem and Biodiversity Distributions. *PLOS Biology*, 14(3), e1002415. DOI: 10.1371/journal.pbio.1002415 (verified via Crossref; returned title matches).
**Key:** `wilson2016cloud`
**DOI status:** verified
**PDF sha256:** 4788458bed1e5f6e
**Status:** full text read (20 pp; page numbers below are the printed "n / 20" PLOS pages, which equal PDF pages)
**PDF:** `Remotely Sensed High-Resolution Global Cloud Dynamics for Predicting Ecosystem and Biodiversity Distributions.pdf`
**PDF sha256:** `4788458bed1e5f6e`

## Objectives

The paper builds a near-global, 1 km, monthly cloud-frequency dataset from 15 years of twice-daily MODIS (Terra and Aqua) imagery, validates it against weather-station cloud reports, and shows that cloud metrics help delineate biomes, map cloud-stability refugia, model cloud forest distribution, and improve species distribution models relative to interpolated climate data. It is an ecology and biodiversity paper, not a crop-classification or observation-availability paper. For our manuscript its value is as a citable source for global and regional cloud frequency and its seasonality, which bears on how many usable optical observations exist.

## Methods

Daily cloud flags (bit 10 of the MOD09GA/MYD09GA "state 1 km" layer) were extracted for Feb 2000 to Mar 2014 on Google Earth Engine. Monthly cloud frequency is the proportion of days with a positive cloud flag, combining Terra (about 10:30 AM) and Aqua (about 1:30 PM). Orbital stripe artifacts were removed with VSNR image restoration, and high-albedo areas (salt flats) were gap-filled using MCD43B3 albedo. Climatological monthly means and SDs give inter-annual variability, intra-annual variability (SD of the 12 monthly means) and a "seasonal concentration" index. Validation used 5,388 weather stations (1971-2009), comparing station mean total cloud amount with the mean MODIS cloud frequency within 16 km of each station. Applications used infinitely weighted logistic regression (cloud forest, 529 sites, 10,000 background points) and Bayesian species distribution models for two species.

## Key Findings

The paper reports equatorial South America, the Congo basin and Southeast Asia as the cloudiest regions, with annual cloud frequency of at least 80% (p. 3). Median global cloud frequency is 51% (Fig 1 caption, p. 4). Tropical and subtropical forest biomes have 80.1% mean cloud frequency and very low intra-annual variability, whereas monsoonal India has the highest intra-annual variability (29.6%) (p. 4). South-western South Africa (winter-rainfall Mediterranean) and the summer-rainfall north-east differ in cloud seasonality, with a low-seasonality band between them (p. 5). The MODIS product explains 78% of the variance in station monthly cloud frequency (RMSE 7.99%), with known positive bias above 60 degrees latitude and negative bias over monsoonal India in JJA (pp. 12-13). Cloud metrics improved cloud forest and species models over interpolated climate (p. 7, p. 8). Exact quotes are in the Quotes section.

## Quotes

All quotes are verbatim from the PDF text. Each carries its printed page number.

### (1) How often cloud is present globally

The paper gives one global central figure, a median, not a mean. It does not give a global mean cloud frequency.

- p. 4 (Fig 1 caption): "Grey indicates the (A) median global cloud frequency (51%) and (B,D) median inter-annual variability (11%), blues indicate areas with below-median values, and reds indicate areas with higher-than-median values."
- p. 3: "The new 1 km dataset (see http://www.earthenv.org/cloud for online exploration) confirms equatorial South America, the Congo River basin in Africa, and Southeast Asia as the cloudiest regions of the world, with annual cloud frequencies (proportion of days with a positive cloud flag) ≥80% (Fig 1A)."
- p. 4 (Fig 1 caption, definition and period): "A. Mean annual cloud frequency (%) over 2000–2014."
- p. 11 (what is measured): "The combined product represents monthly mean midday cloud frequencies (proportion of days within each month with a positive cloud flag including both Terra and Aqua observations)."

Note: the 51% is a median of the pixel-level mean annual cloud frequency map (Fig 1A), for MODIS midday (Terra and Aqua daytime) flags over land tiles (the caption states data are only for MODIS land tiles). The paper does not state a land-area-weighted or ocean-inclusive global mean.

### (2) Variation by region, climate zone/biome and season or month

- p. 4: "Regions also vary strongly in the temporal variability of cloud cover, both within and between years (S3 Table and S6 Fig)."
- p. 4: "Away from the poles, the biomes with the highest mean annual cloud frequency are the tropical and subtropical forests (80.1% ± 9.5 mean and standard deviation of monthly cloud frequencies across the biomes; see [35], Fig 1, and S3 Table)."
- p. 4: "The same biomes also have extremely low intra-annual variability (defined here as the standard deviation of the 12 monthly mean cloud frequencies) of 5.6% ± 3.3 and 5.9% ± 2.4, respectively."
- p. 4: "Cloud intra-annual variability is highest over the monsoonal biomes of India (29.6% ± 3.1) as well as the Sahel and southern mid-latitudes (Fig 1D)."
- p. 4 to 5: "The largest inter-annual variability (defined here as the mean of the inter-annual standard deviations for each month) outside Antarctica occurs in the tropical and subtropical savannas and the shrublands of Oceania (14.4% ± 2.2) and Australasia (13.2% ± 1) (Fig 1B)."
- p. 5 (seasonality metric): "We quantify the often dramatic fine-scale spatiotemporal dynamics in cloud cover through a metric of cloud “seasonal concentration” [36] that combines the magnitude and timing of seasonal fluctuations in cloud frequency."
- p. 5 (South Africa, directly relevant to our Western Cape study area): "In another region, the gradient from the winter rainfall Mediterranean climate of southwestern South Africa (blue colors) to the summer rainfall region in the northeast (reds and yellows) is apparent, as well as the band of low seasonality (black) between them (Fig 2D)."
- p. 5 (Panama example): "a gradient from peak cloudiness in June–August in the west to December–February in the east (Fig 2C)."
- p. 12 (high-latitude winter gaps): "Due to the algorithm's use of tests based on reflectance data, the flag is only available for daytime scenes and, thus, high latitudes have no data during winter months (May–September in the Southern Hemisphere and November–February in the Northern Hemisphere)."
- p. 4 (spatial variability): "In many regions (often but not always mountainous), cloud cover varies starkly over very short distances (Fig 1C)" (sentence begins on p. 3 and continues on p. 4).

The paper gives no month-by-month global cloud frequency table in the main text and no numeric cloud frequency for the Western Cape or Mediterranean South Africa; those would be in S3 Table, S6 Fig or the online data, which are not in this PDF. The main text does not state specific numeric cloud frequencies for temperate or Mediterranean biomes.

### (3) Cloud as an obstacle for optical remote sensing / observation availability

The paper does not state that cloud is an obstacle to optical remote sensing, nor does it discuss clear-sky observation counts, compositing, gap-filling of optical time series, or crop monitoring. Its framing is that cloud cover is an ecological variable of interest. The nearest statements are:

- p. 2: "These effects are difficult to observe in other remotely sensed products including vegetation indices, which for many parts of the world do not show much change throughout the year [15]."
- p. 11 (observation gaps, orbit): "The MODIS orbit results in systematic gaps in the daily global coverage near the equator [62] that results in nearly longitudinal orbital artifacts (15° for Terra and 345° for Aqua) in the long-term cloud frequencies."
- p. 12 (high-latitude winter no-data): see the quote in (2) above.

Do not cite this paper for "cloud obstructs optical imagery". It supports only the quantitative claims above (median 51%, at least 80% in the wettest tropics, regional seasonality).

## Evaluation Caveats

This is not a classification study with a train/test split in our sense. The cloud product was validated against 5,388 weather stations (1971-2009), using stations with at least 20 observations per month: 1,558 stations for the 2000-2009 MODIS-era comparison and 4,679 for the full record (p. 12). The validation compares monthly means at station locations (R2 = 0.78 for 2000-2009, R2 = 0.74 for the full record), with no stated spatial hold-out of stations; whether any correction or gap-filling used station data is unclear (the VSNR and albedo corrections described use MODIS and MCD43B3 data only). The species and cloud-forest models were scored on the fitting data (AUC, DIC, BIC, point biserial correlation) with no stated independent held-out test set that I could identify, so those gains should not be read as out-of-sample accuracy. Cloud flags are daytime midday MODIS flags (about 10:30 and 13:30 local), so they do not represent other overpass times, and the product is a 1 km frequency, not a per-scene probability, so it cannot be transferred directly to Sentinel-2 revisit or scene-level cloud cover. The paper itself notes biases: positive at latitudes above 60 degrees and negative over monsoonal India in JJA (p. 13). The 51% median is a statistic of this particular masked, land-only product.
