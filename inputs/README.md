# Required inputs

Place these files in this folder with the following names.

| File | Contents |
|---|---|
| `sdm_covariates_294x21.csv` | One row per city and year with the reconstructed covariates and sample flags. Required columns include `city`, `year`, `lncc`, `lnpk`, `lnur`, `lnjj`, `lnpop`, `reconstructed_4998_sample`, `cc_observed`, `ur_observed`, `jj_observed`, `pop_observed`, and `engel_observed`. |
| `GEE.xlsx`, `EC.xlsx`, `TC.xlsx` | One workbook per outcome. The first column contains city names and the remaining columns contain annual scores with year headers. |
| `China.shp` and associated shapefile components | City polygons, coordinate reference system, and the city name field `地名`. Include the matching `.shx`, `.dbf`, `.prj`, and `.cpg` files when available. |

City names must match across the panel, workbooks, and boundary records. Request the version used to produce the reference outputs from the corresponding author.
