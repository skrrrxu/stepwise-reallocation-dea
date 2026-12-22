# Data

| File | Content |
|---|---|
| `ports_2022.csv` | The data of Algorithm 1: 34 ports with their allocation group (`region`) and six variables for 2022. |
| `imputed_cells.csv` | The ten cells of `ports_2022.csv` that are imputed, with the imputed value and the seven ports each value is averaged from. |

| Column | Role in the models | Unit |
|---|---|---|
| `berth_length_m` | input x1 | m |
| `cargo_capacity_10kt` | input x2 | 10,000 t |
| `container_capacity_10kTEU` | input x3 | 10,000 TEU |
| `cargo_throughput_10kt` | desirable output y1 | 10,000 t |
| `container_throughput_10kTEU` | desirable output y2 | 10,000 TEU |
| `co2_kt` | undesirable output b1 | 1,000 t |

Source: China Ports Yearbook 2023 (figures for 2022) at https://www.tjnjdata.com/Yearbook/zhongguo-gangkou-nianjian-2023.html, except for the following.

* The yearbook does not report ten input cells. They are imputed by the k-nearest-neighbours
  imputer with k = 7, uniform weights and the Euclidean distance over the observed variables in
  their yearbook units. The cells are listed in `imputed_cells.csv`.
* `co2_kt` is not a yearbook figure. It is the estimate of the authors by the formula of the paper:
  CO2 = cargo throughput × unit consumption of standard coal × 0.67 × 44/12
  (Li et al., 2020; Zhang et al., 2023).
