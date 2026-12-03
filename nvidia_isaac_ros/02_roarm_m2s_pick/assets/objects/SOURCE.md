# Objects for the "pick it up by name" task

- **YCB object set** (Calli et al., "The YCB Object and Model Set", ycbbenchmarks.com), Google 16k scans, licence
  **CC BY 4.0**. Downloaded from `http://ycb-benchmarks.s3-website-us-east-1.amazonaws.com/data/google/<id>_google_16k.tgz`.
  Converted by `tools/fetch_objects.py`: mesh moved into the object frame (bounding-box centre, z up, long axis = x),
  written as plain `object.usda`, texture downscaled to 512 px JPEG. Masses from the YCB paper.
- Cubes, the orange ball and the cans are procedural UsdGeom shapes (no files).

| name | YCB id | across the jaws |
|---|---|---|
| banana | 011_banana | 4.1 cm (middle slice; curved hull is 7.3 cm) |
| strawberry | 012_strawberry | 4.2 cm |
| lemon | 014_lemon | 5.3 cm |
| plum (held-out target) | 018_plum | 5.5 cm |
| marker | 040_large_marker | 1.8 cm |
| golf ball | 058_golf_ball | 4.3 cm |
| foam brick | 061_foam_brick | 5.1 cm (only when aligned with the arm) |
| dice (held-out target) | 062_dice | 2.2 cm |

Measured and dropped as wider than the claw: racquetball (5.6 cm), small cup (5.7 cm), padlock (6.2 cm). Too wide:
apple, orange, peach, pear, tennis ball, mug, cans. Too long for the tray: screwdriver.
