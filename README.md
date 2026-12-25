# Causal Inference for Business Decision Making

Code and data for the course *Causal Inference for Business Decision Making*, Summer 2027, Professorship of Marketing & Technology, Technical University of Munich.

## What is here

| Folder | Contents |
|---|---|
| [`27S/`](27S/) | The weekly notebooks. Each week's folder is posted before its session, from Week 3 (April 28, 2027) on. |
| [`data/`](data/) | The final-project datasets (below). The data the notebooks read are added here together with the notebooks. |
| `26S/`, `data/archive/` | Material from Summer 2026. It is no longer maintained, and you do not need it for this course. |

Get everything with `git clone https://github.com/pasrakan/ci-in-business.git`, or with *Code → Download ZIP*. New material arrives every week, so run `git pull` (or download again) before each session.

[`27S/README.md`](27S/README.md) explains how to install the R or Python packages and how the notebooks work. You need only one of the two languages.

## Final-project datasets (Option A)

The questions, the variables and the core methods are described in the assessment document. Read it before you choose.

| # | Dataset | File in `data/` | Source and license |
|---|---|---|---|
| 1 | Matching Grants for Charity | `AER merged.dta` (Stata, 5 MB) | Karlan & List (2007), [Harvard Dataverse](https://doi.org/10.7910/DVN/27853), CC0 1.0 |
| 2 | Stack Overflow after ChatGPT | `weekly_counts.csv` and `time_series_from_2016-11-01.csv` (0.5 MB) | del Rio-Chanona, Laurentsyeva & Wachs (2024), [Zenodo](https://doi.org/10.5281/zenodo.12670482), CC BY 4.0; two files from the replication archive |
| 3 | NYC Taxi Default Tips | `yellow_tripdata_2009-01_7cols.parquet` (91 MB) | NYC Taxi & Limousine Commission, [trip record data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), January 2009; all trips, 7 of the 18 columns |
| 4 | Southwest Entry and Airfares | `consumer_airfare_table6_1996Q1-2026Q1.csv.gz` (37 MB) | U.S. Department of Transportation, [Consumer Airfare Report, Table 6](https://datahub.transportation.gov/d/yj5y-b2ir), public domain |
| 5 | Criteo Ad Incrementality | Download it yourself (310 MB compressed, 3.2 GB unpacked) | Criteo AI Lab, [Hugging Face](https://huggingface.co/datasets/criteo/criteo-uplift), CC BY-NC-SA 4.0 |

Reading the files:

| File type | R | Python |
|---|---|---|
| `.dta` | `haven::read_dta()` | `pandas.read_stata()` |
| `.csv`, `.csv.gz` | `readr::read_csv()` | `pandas.read_csv()` |
| `.parquet` | `arrow::read_parquet()` | `pandas.read_parquet()` |

Cite the source of the dataset you use in your report:

- Karlan, D., & List, J. A. (2007). Does price matter in charitable giving? Evidence from a large-scale natural field experiment. *American Economic Review, 97*(5), 1774–1793. https://doi.org/10.1257/aer.97.5.1774
- del Rio-Chanona, R. M., Laurentsyeva, N., & Wachs, J. (2024). Large language models reduce public knowledge sharing on online Q&A platforms. *PNAS Nexus, 3*(9), pgae400. https://doi.org/10.1093/pnasnexus/pgae400
- Haggag, K., & Paci, G. (2014). Default tips. *American Economic Journal: Applied Economics, 6*(3), 1–19. https://doi.org/10.1257/app.6.3.1
- Goolsbee, A., & Syverson, C. (2008). How do incumbents respond to the threat of entry? Evidence from the major airlines. *The Quarterly Journal of Economics, 123*(4), 1611–1633. https://doi.org/10.1162/qjec.2008.123.4.1611
- Diemert, E., Betlei, A., Renaudin, C., Amini, M.-R., Gregoir, T., & Rahier, T. (2021). A large scale benchmark for individual treatment effect prediction and uplift modeling. arXiv:2111.10106. https://doi.org/10.48550/arXiv.2111.10106

## License

The code is under the [MIT License](LICENSE). Each dataset keeps the license of its source.
