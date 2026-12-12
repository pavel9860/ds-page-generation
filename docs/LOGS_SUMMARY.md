# Run log summary (logs deleted 2026-11-27)

Dates are 2026. The data these runs wrote lives in `UVTM/Layouts/info` (manifest, embeddings) and on Kaggle; the logs themselves were not needed.

## Dataset build and upload
- `build_ds` (11-24..25): the 100K dataset, 6 Kaggle datasets `pavel9860/dspages-100k-<n>` of npz shards (about 2 GB each). Last dataset sent after 27,438 s; whole run 27,479 s.
- `grid_*` (11-24..26): GridPages v2.0 crops from 4,167 photos (2.4 s each); `grid_compressed` 260 photos in 9 min (train 90 / test 30 kept); `grid_sam` and `grid_kaggle` ran as Kaggle kernels (SAM finished COMPLETE, `grid-train` was still RUNNING at the last line); `grid_sam_new` uploaded 209 photos (158 MB) as `grid-photos-v2`. `grid_gray_upload` stopped on one missing mask (`IMG_20261126_122034.png`).
- `real_detect2` / `build_maps2` (11-26): 457 photos, 14,400 nominal grid points each; 300 checked, 230 within 3 of nominal, median |count - nominal| 1; 367 kept, 90 dropped. `build_maps` (first try) died with a singular matrix; `chain` stopped at "FAILED maps". Both replaced by the `*2` runs.

## Layout selection
- `select_200k` / `pick_200k` (11-20, 11-25): 200,000 pages, 143 languages, no language under the minimum; distance of a scope page to the set: median 0.23, p99 0.41, max 0.47. Types: text 69K, tables 26K, forms 20K, books 18.5K.
- `select_gaps_200k` (11-25): 1,000 biggest gaps (distance 0.286..0.414, median 0.309): 605 hw, 113 filled, 282 none.
- `warp_build` / `warp_feats*` (11-21): warp classifier set (digital 1,000; distorted 3,997; wc1 935).
- `warped_sim` (11-25): 1,858,401 embedded pages against the warped ones: 7,623 pairs at 0.99+, 227 warped documents with matches.

## Ingest and Kaggle
- `ingest_*` (11-17..23): `lens2`, `local1-3`, `archive_all` pushes to Kaggle (embedding, boxes, fill / pic) and merges; the `ingest_finish_archive_all` run hit a Kaggle SSL error once and was repeated.
- `ingest_gaps200k` (11-27): 6,933 Lens images -> 1 shard; merge: 6,933 embeddings added (total 1,864,604 before the later drops), hw_det 6,933, scan_pct 6,933. Placed: handwritten 3,171, filled_forms 2,025, text 699, tables 479, bureaucracy 300, forms 254.
- `lens_worker` / `lens_serve` (11-25..26): Lens search over 2,000 seeds; 9,100 downloads for the new queue (none 4,587, hw 3,353, filled 1,160). The log is libpng / JPEG warnings only.
- `gt_lang_*` (11-25..27): language ground truth by a detector; the last run stopped on one page whose language could not be read (`23c121a72d12_my.pdf` p1: service blocked or down).
- `hw_det_*` (11-27): local box detection of 428 pages after the integrity repair (123 detected; 305 pages beyond the end of their PDF dropped).

## Older (11-09..20)
`sample100`, `pairs_*` (pairs plan / translate / embed), `regate`, `reread*`, `table_audit_*`, `refit_dvb_tt`, `garbled_google`, `decoded_pdf`, `fetch_gap*`, `wait_gap*`, `organize_moves.tsv` (26 MB move list), `cand_moves*.tsv`, `distorted_moved.tsv`: one-off runs of earlier stages, their results are in the corpus manifest. The distorted-document moves are recorded in `Layouts/distorted_moved_log_*.tsv` and `cleaned_trace`.

## Logs deleted 2026-12-12 (older than a week)
- `build_ds_100k` (12-01..02): 100 shards x 1,001 samples (uv-ds 3.1.0), the whole build 22,413 s; only MuPDF "No common ancestor in structure tree" and kaggle version warnings.
- `build_ds_100k_upload` (12-02): 7 Kaggle datasets `pavel9860/uv-ds-100k-3-1-0-<0..6>`, one per ~1,500 s (last sent at 10,253 s, 10 files listed, done 10,298 s); no errors. `build_ds.pid` held a dead PID.

## Stray logs deleted 2026-12-12 (UVTM data root)
- `release_v2.log` (11-02): `build_3250` ds3k_3250_v2, 3,394 jobs, then `pack_ds` failed (CalledProcessError).
- `labelset_pack.log` (11-05): 9,840 items (folder 9,040, notes_cand 800), 9,831 rendered, 1.66 GB, uploaded to Kaggle.
- `labelled-embed`, `labelset-emb3`, `labelset-emb-hw` (10-20..11-05): Kaggle SigLIP embedding kernels (2 GPUs; 696 and 4,199 pages in the two labelset runs); results are in `Labels/`.
- `grid-sam.log` (11-26): v2.0 SAM kernel, finished (~990 s).
- `ds100k/seeds/ext/run/hw/errors_0.log` (11-24): 118 pages failed in `table_block` (`min()` of an empty sequence).
- Also removed: zero-byte `cc_pdf_index/CC-MAIN-2026-17/*.tmp`, `__pycache__` dirs, empty dirs, empty `k.txt`.
