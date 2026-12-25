# GlacierMonitor Part 1 – Decisions

Record of choices made while running the data-collection step locally, with reasons.
Open items still need a decision from the team (see bottom).

## Settled

### 1. Run as local scripts, not Colab
- Colab / Google Drive code removed. Everything runs from `./venv` (Python 3.12).
- Outputs go to `./GlacierMonitor/raw/{sentinel2,dem,landsat_thermal,previews}`.
- Code split into reusable scripts:
  - `config.py`: fixed settings (bbox, CRS, bands, season, paths) and shared helpers
  - `search.py`: steps 1–3 (scan dates, candidate table, previews, suggested picks)
  - `export.py`: steps 4–7 (S2 export, DEM, Landsat LST, scene log)
  - `verify.py`: final checks (CRS, resolution, identical grid, bands, offset, disk use)

### 2. One fixed output grid instead of `bbox=` on every load
- The notebook passed `bbox=` + `resolution=` on each load. `config.geobox()` now builds one
  explicit grid in EPSG:32645 from the bbox, and every load uses it.
- **Why:** it guarantees every S2 file has identical width, height and transform (a required check).
- 10 m grid: 3940 × 3220 px, origin (460600, 3110570).

### 3. Cloud / cover / snow % measured strictly inside the lon/lat bbox
- The bbox is reprojected to UTM, and pixels outside the original lon/lat rectangle are masked out
  before computing percentages.

### 4. BOA offset removed per processing baseline, not per date
- Some dates mix baselines on Planetary Computer. For example, 2022–2023 have both 04.00/05.09 and
  reprocessed 05.10 copies of the same tiles, and 2016-11-29 mixes 02.12 and 03.00.
- `config.load_s2_date()` groups a date's tiles by baseline, subtracts 1000 only from tiles with
  baseline >= 04.00 (clipped to a minimum of 1, 0 stays nodata, SCL untouched), then mosaics.
- **Why:** the notebook subtracted 1000 from the whole mosaic if *any* tile was >= 04.00, which
  would wrongly shift old-baseline tiles.
- Previews use the same corrected data, so brightness is comparable across years.

### 5. Resampling
- S2 bands and SCL: nearest neighbour (keeps original DNs and SCL classes).
- DEM: bilinear (continuous surface).
- Landsat thermal: nearest.

### 6. Output format
- S2: 7-band uint16 (B02, B03, B04, B08, B11, B12, SCL), band names stored as band descriptions,
  nodata 0, deflate + predictor, 512 px tiles.
- DEM: float32, nodata −32767. LST: float32 Kelvin, nodata NaN.
- Written with rasterio directly (full control over descriptions, nodata, compression).

### 7. Landsat valid-pixel test hardened
- Valid = fill bit 0 not set **and** qa_pixel ≠ 0, so that areas outside a scene's footprint can
  never count as valid. Cloud = bit 3 only (see 13; bit 4 is logged but not used).
- The chosen Landsat scene per year is logged to `landsat_thermal/landsat_log.csv`.

### 8. Picks are confirmed through a file
- `search.py` writes `chosen_dates.suggested.json`. After review, the team copies it to
  `chosen_dates.json` and edits it. `export.py` refuses to export S2 without `chosen_dates.json`.
- Notes per year can be added: `"2017": {"date": "2017-10-15", "notes": "haze SE"}`.
- `scene_log.csv` keeps any `fresh_snow` values already typed in when it is regenerated.

## Finding that affects the method

### SCL cloud classes are unreliable here before 2022
- On baselines 02.xx / 03.00 (2016–2021), Sen2Cor labels most **high-altitude snow/ice** and much
  **bright debris/rock** (e.g. the Ngozumpa tongue) as class 8/9 "cloud".
- Verified by eye: **2016-11-19** (SCL cloud 75.7%), **2017-10-15** (56.5%), **2020-10-24** (68.6%)
  and **2020-11-28** (78.2%) are all essentially cloud-free in both true colour and SWIR.
- As a result, **no date in 2016–2021 passes the specified rule**, not even the relaxed one
  (<30% cloud, >90% cover).
- From baseline 04.00 (from mid-Oct 2022) Sen2Cor behaves: clear dates score 3–10% cloud and snow is
  put in class 11. So **SCL cloud % and snow % are not comparable between pre-2022 and 2022+.**
- For the same reason, the `snow_%_hint` (class 11) is heavily underestimated for 2016–2021.

### Extra metric added (the specified rule is kept)
- `search.py` records both metrics for every date in `GlacierMonitor/raw/s2_scan.csv`:
  - `cloud_%`: the specified rule (SCL 3, 8, 9, 10). **Default for filtering.**
  - `cloud_ndsi_%`: the same, but SCL "cloud" pixels with NDSI = (B03−B11)/(B03+B11) > 0.4 are
    treated as snow. Chosen with `--metric scl_ndsi`.
- This correction removes the snow part of the false cloud but not the bright-debris part. Clear
  pre-2022 dates still score about 25–35%. It is useful for **ranking dates within a year**, not as
  an absolute threshold.
- A blue-band test (B02 > threshold) was tried and **rejected**: it did not separate a clear date
  (2017-10-15) from a partly cloudy one (2017-11-29).

### 9. "Big snow jump" is measured against the year's median
- A date counts as a likely fresh-snow date if its `snow_%_hint` is more than 10 points above the
  **median** of that year's candidates, and it is then skipped for the suggested pick.
- **Why:** the first version compared against the year's *minimum*. Snow cover naturally shrinks
  through Oct–Nov, so that rule pushed 2024 and 2025 to late-November picks. The median
  still catches real spikes (e.g. 2024-10-08 at 68.6% vs a median of about 41%).
- This is only the *suggestion*. The final call is made by eye on the SWIR preview.
- In practice the automatic suggestion was wrong for 4 of 10 years. Snow hidden under cloud makes
  cloudy dates look snow-free (2019-10-25), and pre-2022 SCL misses fresh snow (2018-10-05).
  All picks in `chosen_dates.suggested.json` were therefore **reviewed by eye**
  (see `updates.md`).

### 10. 2025 has unusually high snow cover all season
- SCL snow hint is 64–87% from 8 Oct 2025 onwards (2022–2024: about 30–50%). This is consistent
  with a heavy early-October snowfall. Whichever 2025 date is picked, it will probably
  show more snow than other years, so note it in `scene_log.csv`.

### 11. Cloud rule for 2016–2021: rank by `cloud_ndsi_%`, pick by eye (settled 2026-10-07)
- Option (a) from the former open list. Every pre-2022 date in `chosen_dates.json` was chosen by eye
  from the SWIR previews.

### 12. Final ten dates confirmed (settled 2026-10-07)
- 2022 = **2022-10-24** (the reviewed pick; replaces 10-29, which had been exported earlier).
- 2025 = **2025-11-22** is added (it was skipped before). It is the least-bad date in a heavy-snow season.

### 13. Landsat cloud rule: bit 3 only (settled 2026-10-07)
- The specified bits 3 + 4 rule rejected every year: bit 4 "cloud shadow" flags 26–39% of the AOI,
  which is mostly topographic shadow in this terrain. USGS scene cloud is only 2–20%.
- `cloud_%` now uses bit 3 only. The 30% maximum is unchanged, and `shadow_bit4_%` is still logged
  in `landsat_log.csv`.

## Part 2 – masks (approach A)

### 14. Cloud and cloud shadow from OmniCloudMask; SCL is only a second opinion (2026-10-10)
- `masks.py` runs OmniCloudMask (v1.7.1, pretrained, works on L2A) on B04, B03 and B08 for each scene.
  Thick + thin cloud become cloud (1) and its shadow class becomes cloud shadow (2).
- **Why:** SCL is unusable before 2022. On 2021-10-14 it calls 32% of the scene cloud (14% even after
  the NDSI snow correction), mostly snow and debris tongues. OmniCloudMask finds 2.6%, which matches
  the clouds visible by eye. One method for all 10 years keeps the years comparable.
- SCL + NDSI correction is kept as a **second opinion** in `compare_YYYYMMDD.tif`
  (1 OCM only, 2 SCL only, 3 both). Disagreements show where to look by eye; SCL does not change the mask.
- Each year is reviewed by eye; wrong areas get fixed by hand.

### 15. Terrain shadow is flagged, not removed (2026-10-10)
- Class 3 = slope facing away from the sun, or sun blocked by higher ground (ray march up to 10 km on
  the 30 m DEM), using each scene's mean sun zenith and azimuth from the STAC metadata.
- **Why flagged:** shadowed ice is still glacier. The flag lets errors in shadow be analysed separately.
- Checked on 2021: within each 500 m elevation band, shadow pixels are 30–55% darker in B08 than sunlit ones.

### 16. Mask file format
- `GlacierMonitor/masks/mask_YYYYMMDD.tif`: uint8 on the 10 m grid; 0 clear, 1 cloud, 2 cloud shadow,
  3 terrain shadow, 255 no data. Where classes overlap, cloud wins over cloud shadow, which wins over terrain shadow.

## Glacier inventory

### 17. glaciers.gpkg: shapes kept cut to the study area; `edge` set from the geometry (2026-10-14)
- Source: Snehi's inventory from RGI 7.0, Region 15 (G product; outlines dated 1992–2001), in EPSG:32645.
  Columns are `glacier_id` (RGI id), `glacier_name`, `rgi_area_km2`, `edge` and `debris`.
- The extract was run with "Clip features to extent" ticked, so the 29 glaciers crossing the boundary are cut.
  **Kept as is:** we only measure inside the study area, so the cut shape is the part the images cover.
  Redoing the extract would also have lost the names and debris values already entered.
  `rgi_area_km2` is still the **full** RGI area, so for edge glaciers it is larger than the shape.
- Corrections, made by Krish on a copy (Snehi's original is unchanged):
  - `edge` recomputed from the geometry: 1 if the shape was cut (shape area < 98% of RGI area), crosses
    the boundary or is within 20 m of it. 18 values changed; 32 glaciers are now edge = 1.
  - fid 148 deleted (a 710 m² sliver left by the cut).
  - "Ama dablam Glacier" renamed to "Ama Dablam Glacier".
- Names: Ngozumpa (RGI spells it "Ngojumba", renamed); Changri Nup and Changri Shar are **one** RGI
  outline, "Changri Shar/Nup Gl", and are reported as one glacier. Lobuche and Ama Dablam were named by hand.
- Result: 252 glaciers, 42 larger than 1 km², 0 invalid shapes, 0 overlaps. The outlines line up with S2_20221024.

## Part 3 – labels and training squares

### 18. Label 54 squares, split by glacier (2026-10-18, tongue ends added 2026-10-27)
- Labels are drawn only inside 54 squares of 256 × 256 px (2.56 km), not over the whole scene. Kavya's
  training reads squares from `tiles.csv`; everything outside them is 255 (ignore).
- **Split by glacier, so the model is tested on glaciers it never saw:**
  - test (17): all of Khumbu and Imja/Lhotse Shar, including both tongue ends, so the whole of each glacier is in the test set;
  - val (6): Changri Shar/Nup and Lobuche;
  - train (31): Ngozumpa (14, basin + whole debris tongue + tongue end), Ama Dablam (3), plus the squares with the most off-glacier snow,
    lakes, terrain shadow and debris, 2 rock/valley squares and 3 ordinary mixed squares.
  - No train square contains any part of a test or val glacier.
- The splits have a similar mix (glacier ~40–52%, debris ~29–40%).
- 2026-10-27: 6 squares added after a review found that the Khumbu and Ngozumpa tongue ends fell outside the
  first 48: the tips cover < 10% of their squares, which the first selection required. Tongue ends are where area
  change happens and where mapping is hardest, so test needs Khumbu's (8,7 / 8,8) and train needs Ngozumpa's
  (6,3 / 7,3 / 7,4 / 8,4). The other debris tongue ends (Imja, Changri, Lobuche, Ama Dablam) were already included.
- Squares with up to 1% S2 no-data pixels are allowed. The two Khumbu/Imja squares have only 4–8 such pixels,
  which the loader ignores.
- Drawing file `labels/labels_<year>.gpkg` starts from the corrected inventory outlines and has an `unsure` layer (→ 255).
  `make_labels.py build` also sets S2 no data and mask cloud / cloud shadow to 255. Terrain shadow stays labelled.
- 2016 (for the Siamese network) will be made by copying the finished 2022 drawing
  (`setup --year 2016 --from 2022`) and moving only edges that clearly changed. *Changed by item 19.*

### 19. 20 glaciers and 76 squares; labelling split between two people (2026-10-31)
- After the 28 Oct mentor meeting the study grows from 6 to **20 glaciers**. The 14 new ones were picked from the
  inventory (> ~0.4 km², not cut by the study-area edge) for villages or vegetation near or below them, so their
  surroundings can be tracked later: Nuptse, Lhotse (RGI spells it "Lothse"), Duwo, Ombigaichain, Amphu Laptse,
  Cholo, Cholotse, and the unnamed glaciers fid 48 (Gokyo), 49 (Na), 60 (Machhermo), 61 (Lungden),
  72 (Dzongla), 89 (Lobuche village) and 96 (Gorak Shep). Lhotse Nup was dropped: its main square (7,11) also holds
  part of Khumbu (test).
- **22 squares added, 76 in total: train 41, val 10, test 25.**
  - test: Khumbu, Imja/Lhotse Shar, Amphu Laptse, and fid 96, 48, 49, 60, 61 (small clean glaciers, so test is not
    only debris tongues);
  - val: Changri Shar/Nup, Lobuche, Cholo, Cholotse, fid 89;
  - train: Ngozumpa, Ama Dablam, Nuptse, Lhotse, Duwo, Ombigaichain, fid 72.
  - 6 of the new squares are villages / vegetation (NDVI > 0.3 on 24 Oct 2022): Machhermo and Lungden (test),
    Pheriche/Dingboche (val), Phortse and Pangboche (train). `PLACES` in `make_labels.py` lists the villages.
  - Still no train square contains any part of a test or val glacier. The other direction is not clean:
    test squares hold parts of Nuptse (22 % of it) and Lhotse (15 %), which are train, and 6,8 (test) holds part of
    Changri (val). Kavya leaves those glaciers' pixels out of test scoring; no squares are redrawn.
- **Labelling split** (`labeller()` in `make_labels.py`): Krisha draws the west (column ≤ 6) and all val squares (40),
  Kavya the rest (36). Siddhi reviews Krisha's squares, Snehi reviews Kavya's. `make_labels.py split` makes one
  drawing file per labeller (copies of `labels_2022.gpkg`, only their squares in the `squares` layer) and an empty
  `notes` file per reviewer, and rewrites `tiles.csv` with all 76 squares. `build` takes each square from its
  labeller's file. Progress is kept in the "Label Tracker 2022" sheet. Deadline Thu 5 Nov 2026.
- **Fresh snow** (agreed by Krisha and Kavya, 2026-11-03): the 24 Oct 2022 image has fresh snow on the high slopes, often
  1–2.5 km² per square outside the inventory outlines. Snow-covered ground is added to a glacier only where it shows
  crevasses or is a tongue joined to the glacier; smooth snow alone is not enough. When in doubt it is left out or drawn
  as unsure. Reviewers do not flag smooth snow left outside an outline.
- **2016 is drawn fresh on the 25 test squares**, not copied from 2022 (replaces the last point of item 18): a copy
  would carry the 2022 errors over, so we could not measure whether errors repeat between years.
- **Two-person agreement:** after the break, Siddhi redraws 8 of Kavya's test squares (5,10 6,11 7,8 8,7 8,8 8,13
  9,12 9,13) and Snehi 5 of Krisha's (7,2 8,2 9,2 9,3 10,2), blind (without seeing the first drawing).
  *Changed by item 20: Krisha redrew Kavya's 8 squares instead of Siddhi.*

### 20. Labelling rules from the 2022 review (agreed 2026-11-12, recorded 2026-11-19)
Agreed by Kavya and Krisha. Snehi is away for exams until 21 Dec, so they are recorded as agreed by 2 of 3.
They apply to both labellers' squares.
*Changed 2026-12-25: Siddhi and Snehi have left the team for good, so these rules are final and no longer wait for Snehi.*
1. **Steep faces.** Faces of 35° or more that are white in nearly every October and touch a glacier stay outside the
   outline (the inventory convention). The test squares are scored twice: as drawn, and with those pixels ignored.
   In Kavya's test squares they cover 8.0 km² (6.8 % of the test area).
2. **Kept-edge band.** Where an edge was moved, the glacier kept right next to the new edge is judged on the least-snow
   October image: cut, keep or unsure. The band is frozen before any edit, and the test squares are scored both ways
   (after the pass / band left out).
3. **White margins outside an outline.** Added only as a rock-free notch tip with glacier on 3 sides; otherwise left out
   or drawn as unsure (goes with the fresh-snow rule in item 19).
4. **Small inventory glaciers that may have vanished** (under 0.1 km²). The white share (NDSI > 0.4) of the
   polygon is measured in each of the 10 autumn images (2016–2025; 2024 and 2025 are November; clear pixels only).
   A year counts as "white" when at least half the polygon's clear pixels are white. Then, by the share of white years:
   - white in fewer than half the years AND under 25 % white in the least-snow year → not glacier;
   - white in 50–89 % of the years → unsure;
   - 90 % or more → stays.

   *Counting decided 2026-11-21 (Kavya, Krisha): share of white years, as above, not the white share averaged
   over the years. This is how the rule was applied on 12 Nov. The two readings differ only for Krisha's fid 58 and
   244, which stay as glacier.*

   Applied by script to whole polygons, not by eye. Applied: fid 95 and 121 removed (Kavya); fid 64 and 249
   removed, fid 53, 57, 63, 82 and 84 unsure (Krisha). Also applied: fid 122 unsure
   (10,12/11,12; Kavya, 21 Nov); fid 50 removed (8,2), fid 65 (10,2), 202 (5,7), 68 (10,3), 70 and 71 (8,5) unsure
   (Krisha's file, applied by Kavya 20 Dec, together with 12 small areas made unsure by the same checks as Kavya's file).
5. **Spillway Lake** (7,4) stays unsure.
6. **What the second TEST score ignores** (decided 2026-11-21 by Kavya, before any TEST scoring run). The headline
   score is always the one as drawn. The masks are built by script with the same definitions on both labellers' test
   squares. Pixels are 10 m. "White" means NDSI > 0.4 on 24 Oct 2022. "Always white" means white in at least 90 % of
   the clear Octobers 2016–2025.
   - **Rule 1, rebuilt.** Outside the label, connected pieces of white ground at 35° or more (at least 100 px, within
     20 m of the outline) that are always white, or that are clear in fewer than 3 Octobers. The second case covers
     shaded faces that were never seen clearly. The old set missed them because 0 clear years read as "never white".
     The 35°-or-more part of fid 146 is added too. In Kavya's test squares this grows from 8.2 km² to 11.6 km².
   - **Inside edge band.** Inside the label, steep always-white pixels within 20 m (2 px) of the outline and next to
     the outside set are ignored too, so the second score is not one-sided at the line. 20 m is one SWIR pixel, and
     NDSI depends on that band. Steep white ground deeper inside stays scored (icefalls; 16.3 km² in Kavya's test
     squares, a third of the test glacier). Rule 1 decides where the line stops on a face. It does not put icefalls
     in doubt. In Kavya's test squares the band adds 1.05 km², so 12.7 km² are ignored in total.
   - **Rule 1b, its own score line.** Outside the label, gentle (under 35°) always-white pieces of 100–799 px that
     touch the outline. These are margins that rule 3 does not add. They are reported as a separate line, not folded
     into rule 1. Pieces of 800 px or more are drawn as unsure in the label instead. In Kavya's test squares:
     0.41 km².
- **Blind redraw:** Krisha redrew Kavya's 8 test squares (agreement IoU 0.967). Snehi is away and Kavya reviewed
  Krisha's squares, so Krisha redraws her own 5 test squares (7,2 8,2 9,2 9,3 10,2) from the start file without
  opening her drawing (asked 21 Nov). Because it is the same person, this measures repeat consistency, not
  two-person agreement, and is reported separately from the 0.967.
  *Changed 2026-12-20 (Kavya): Snehi redraws these 5 squares blind instead, without opening Krisha's drawing or its review
  notes. Snehi did not review them, so this is two-person agreement again.*
  *Changed 2026-12-25: Snehi left the team before doing this redraw. Two-person agreement rests on Kavya's 8 squares.*

### 21. How we describe the labels and the AI help (set by Kavya, 2026-12-20)
Use the same words in the paper, decks, reports and notes.
- **Screening** is the name of the multi-agent check that Claude ran on doubtful label areas. Don't use a name that sounds
  like a group of people. In the paper, Claude is named next to it, and its calls are not counted as independent opinions.
- **Kavya's 36 squares (2022)** were produced by the researchers with assistance. They start from RGI 7.0 outlines; rule-based
  edits were drafted and uncertain areas screened with the assistance of Claude. Kavya checked every outline by hand,
  decided the uncertain cases and approved the final labels.
- **Krisha's 40 squares (2022):** Krisha drew the first outlines in QGIS. On 6 Nov, before review, Claude drafted edits in batches
  B2–B4, and Krisha checked them. After the review, the fixes were applied with the assistance of Claude (details in item 23).
  "Hand-drawn" is used only for the outlines before the 6 Nov drafts, not for the 76-square label as a whole.
  *Changed 2026-12-26: this item used to say that Claude only helped after the review.*
- **2016 labels** are described by how they are really made.
- **Credit and disclosure:** Claude is credited in the commit trailers, and in the paper's methods and acknowledgments.
  PR descriptions and Drive notes don't repeat it.
- **Agreement:** 0.967 is two-person agreement on Kavya's 8 test squares, redrawn by Krisha. That is
  the total. Krisha's 5 test squares have no two-person redraw (item 20, changed 2026-12-25).

### 22. 2016 test label: who draws what (even split agreed by Kavya and Krisha; square list and start set by Kavya, 2026-12-25)
- **15 squares each, 25 in total.** Both draw these 5, without seeing each other's drawing: 7,2 8,2 9,2 9,3 10,2.
  Krisha also draws 5,9 5,11 6,8 6,9 6,10 6,12 7,13 7,14 10,12 10,13. Kavya also draws 9,4 10,1 5,10 6,11 7,8 8,7 8,8 8,13
  9,12 9,13. Krisha has not drawn any of their 10 before. Kavya drew 8 of theirs for 2022.
- **Start:** the plain RGI outlines, no rule-based draft, for all 25. Nobody opens the 2022 drawings while drawing 2016.
  On the 5 shared squares, no help from Claude until both files are in.
- **Shared squares in the label:** Kavya's drawing is used, because Krisha drew those squares in 2022. Krisha's drawing gives
  the 2016 two-person agreement, reported separately from the 0.967 for 2022. (Proposed before anyone drew; merging this item confirms it.)

### 23. Record: reviews and Claude's part in the 2022 labels (Krisha, 2026-12-26)
The details behind item 21. Krisha's part comes from Claude's session notes, checked by Krisha. The review of Kavya's
squares is as Kavya described it. Kavya added the two points marked "added by Kavya" on 26 Dec.
- **Reviews.** Kavya reviewed Krisha's 40 squares on 12 Nov (16 OK, 24 needing fixes). Snehi reviewed Kavya's 36 on
  7–8 Nov (14 OK, 20 needing fixes, 2 pending). Snehi was away for the re-check, so Kavya did the final check of her own
  squares on 19 Nov, followed by the screening (item 21) on 21 Nov.
- **Claude's part in Kavya's review of Krisha's squares** (added by Kavya). Claude's checks, with rules written before looking, flagged
  51 places, and a screening proposed what to do with each. Kavya made every decision and overruled the screening twice.
- **Krisha's 40 squares, Claude's part.**
  - Krisha drew the first outlines in QGIS. Where she could not tell snow from cloud, Claude compared the spot across the
    images of all 10 years, 2016 included, and Krisha made the call.
  - 6 Nov, before review: with Krisha's OK, Claude drafted edits in batches B2–B4 (sunlit bare rock and lakes cut from
    outlines, 10-year snow checks, unsure areas), logged in `draft_changes_krisha.gpkg`. Krisha checked them in QGIS.
    This includes 7,2, 8,2, 9,2, 9,3 and 10,2, in 2022 only.
  - 12–13 Nov, after Kavya's review: Krisha went through each review note, then Claude applied the fixes (about 33 cuts,
    new unsure areas, the 9,7 fix) and filled the tracker's Fixed dates.
  - 20 Dec (added by Kavya): on Kavya's decision, a script made 12 small areas and fid 65, 68, 70, 71 and 202 unsure and
    removed fid 50 (item 20, rule 4). The 12 areas came from the same checks and screening as in Kavya's own file.
- **Krisha's blind redraw of Kavya's 8 squares.** Krisha drew these without Claude, except that at her request Claude
  merged a polygon she had drawn in 8,13 (0.50 km²) into the Imja outline and deleted a temporary unsure shape.
- **Code.** Claude helped write `make_labels.py` and `masks.py` (credited in commit trailers, item 21).

## Open – needs a team decision
1. **Fresh-snow judgement for each year** (scene log; was Snehi's, now Kavya's to settle). For 2016–2021 it has to come from the
   SWIR previews, not from `snow_%_hint`.
